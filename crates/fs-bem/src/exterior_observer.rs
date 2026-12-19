//! Unified exterior-observer acoustic radiation service with content-addressed
//! operator caching, backend planning with recorded validity domains, exact KYP
//! passive state-space realization, and passivity-preserving pole order
//! reduction with an explicit error term (bead `frankensim-rc-1109-root-3gc12.12.6`).
//!
//! # Sign & Time Convention
//! - Frequency-domain BEM, Rayleigh, and analytic acoustic operators follow
//!   `fs-bem`'s pinned `e^{-i omega t}` convention (mass-like reactance has
//!   `Im Z < 0`, outgoing radiation resistance has `Re Z >= 0`).
//! - At the rational-fit boundary, impedance matrices are conjugated once to
//!   `fs-vfit`'s Laplace `s = +i omega` convention (`e^{+i omega t}`), fitted
//!   as a reciprocal shared-pole `MimoModel`, certified passive, and lifted to
//!   an exact KYP storage certificate `(P > 0, K(P) >= 0)` so time-domain
//!   components preserve exact First- and Second-Law accounting on every step.
//! - Compact-mode negative-power collocation artifacts are NEVER masked by
//!   fabricating artificial damping: raw sampled BEM rows must pass passivity
//!   admission (selecting `ClosedBodyReciprocalGalerkin` for compact low-`ka`
//!   closed bodies where variational Gram-positivity holds).

use core::f64::consts::{PI, TAU};
use core::fmt;
use std::collections::BTreeMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

use fs_blake3::{ContentHash, DomainHasher, hash_domain};
use fs_la::eigen::jacobi_eigh;
use fs_la::factor::{cholesky, lu};
use fs_math::c64::C64;
use fs_math::det;
use fs_vfit::mimo::{
    MimoModel, MimoStateSpace, check_mimo_passivity, mimo_vector_fit, repair_mimo_passivity,
};
use fs_vfit::model::PoleTerm;
use fs_vfit::passivity::PassivityError;
use fs_vfit::{FitOptions, VfError, WeightPreset};

use crate::helmholtz::rayleigh_modal::AreaSample;
use crate::helmholtz::{
    Formulation, HelmholtzError, Medium, exterior_pressure_at_points_integrated,
    solve_radiation_batch,
};
use crate::modal_loading::{
    LoadingRoute, ModalLoadingBake, ModalLoadingError, SurfaceModeTraces, modal_radiation_loading,
    modal_radiation_loading_reciprocal,
};
use crate::panel3d::SpherePanels;
use crate::reciprocal_radiation;

const BUNDLE_MAGIC: &[u8] = b"FS-BEM-EXT-OBS-V1\n";
const BUNDLE_MAC_DOMAIN: &str = "org.frankensim.fs-bem.exterior-observer.bundle.v1";
const KEY_DOMAIN: &str = "org.frankensim.fs-bem.exterior-observer.key.v1";
const KYP_PSD_TOL: f64 = 1.0e-9;

/// Typed refusals from exterior-observer planning, caching, fitting, KYP
/// certification, and pole reduction.
#[derive(Debug, Clone, PartialEq)]
pub enum ExteriorObserverError {
    /// Invalid parameter, geometry, frequency grid, listener set, or pole budget.
    Invalid {
        /// Diagnostic detail.
        what: &'static str,
    },
    /// Underlying Helmholtz BEM refusal.
    Helmholtz(HelmholtzError),
    /// Modal loading reciprocity or passivity refusal (never masked by artificial damping).
    ModalLoading(ModalLoadingError),
    /// Vector-fitting refusal.
    Vf(VfError),
    /// Passivity verification or repair refusal.
    Passivity(PassivityError),
    /// Sampled or fitted exterior load violated strict passivity.
    NonPassiveLoad {
        /// Diagnostic detail.
        detail: String,
    },
    /// Linear algebra / KYP Riccati solve refused.
    Factor {
        /// Diagnostic detail.
        what: &'static str,
    },
    /// Non-finite arithmetic value detected.
    NonFinite {
        /// Offending quantity.
        what: &'static str,
    },
    /// Cooperative cancellation triggered.
    Cancelled,
}

impl fmt::Display for ExteriorObserverError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Invalid { what } => write!(f, "exterior observer invalid: {what}"),
            Self::Helmholtz(e) => write!(f, "exterior observer Helmholtz refused: {e}"),
            Self::ModalLoading(e) => write!(f, "exterior observer modal loading refused: {e}"),
            Self::Vf(e) => write!(f, "exterior observer vector fit refused: {e:?}"),
            Self::Passivity(e) => write!(f, "exterior observer passivity refused: {e:?}"),
            Self::NonPassiveLoad { detail } => {
                write!(f, "exterior observer non-passive load refused: {detail}")
            }
            Self::Factor { what } => write!(f, "exterior observer factorization refused: {what}"),
            Self::NonFinite { what } => write!(f, "exterior observer non-finite: {what}"),
            Self::Cancelled => f.write_str("exterior observer cancelled"),
        }
    }
}

impl std::error::Error for ExteriorObserverError {}

impl From<HelmholtzError> for ExteriorObserverError {
    fn from(e: HelmholtzError) -> Self {
        Self::Helmholtz(e)
    }
}

impl From<ModalLoadingError> for ExteriorObserverError {
    fn from(e: ModalLoadingError) -> Self {
        Self::ModalLoading(e)
    }
}

impl From<VfError> for ExteriorObserverError {
    fn from(e: VfError) -> Self {
        Self::Vf(e)
    }
}

impl From<PassivityError> for ExteriorObserverError {
    fn from(e: PassivityError) -> Self {
        Self::Passivity(e)
    }
}

/// Exact analytical spherical radiator mode (`e^{-i omega t}` convention).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum AnalyticSphereMode {
    /// Uniform radial pulsation `v_n = 1` (`l = 0`, monopole).
    Monopole,
    /// Rigid-body axial oscillation `v_n(n) = n . axis` (`l = 1`, dipole).
    Dipole {
        /// Oscillation axis (normalized internally; must have positive norm).
        axis: [f64; 3],
    },
}

/// Radiating surface description passed to the unified exterior-observer service.
pub enum ExteriorSurfaceSpec<'a> {
    /// Exact analytical spherical radiator (monopole and/or orthogonal dipoles).
    AnalyticSphere {
        /// Sphere radius [m].
        radius_m: f64,
        /// Declared spherical velocity modes (ports).
        modes: Vec<AnalyticSphereMode>,
    },
    /// Planar radiator in an infinite rigid baffle (`z = 0`, radiating into `z >= 0`).
    PlanarBaffled {
        /// Positive-area quadrature cells retaining all modal normal-velocity traces.
        samples: &'a [AreaSample],
    },
    /// General closed 3D panelized radiating body with per-mode normal velocity traces.
    ClosedBody {
        /// Closed oriented triangle surface.
        surface: &'a SpherePanels,
        /// Per-mode outward normal velocity traces (each length `surface.areas().len()`).
        mode_shapes: &'a [Vec<f64>],
        /// Optional P1/P0 variational Galerkin budget (preferred for compact low-`ka` modes).
        reciprocal_budget: Option<reciprocal_radiation::Budget>,
    },
}

/// One exterior microphone / listener point in Cartesian SI metres.
#[derive(Debug, Clone, PartialEq)]
pub struct ListenerPoint {
    /// Caller-owned stable identifier (e.g. `"mic-front-1m"`).
    pub id: String,
    /// Position in metres.
    pub position_m: [f64; 3],
}

/// Ordered collection of exterior receiver points.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ListenerSet {
    /// Listener points in deterministic output order.
    pub points: Vec<ListenerPoint>,
}

/// Caller preference for selecting the acoustic radiation backend.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExteriorBackendPreference {
    /// Planner selects the optimal valid backend for the declared surface and band.
    Auto,
    /// Force exact closed-form spherical backend (only valid for `AnalyticSphere`).
    AnalyticSpherical,
    /// Force half-space Rayleigh backend (only valid for `PlanarBaffled`).
    PlanarBaffledRayleigh,
    /// Force variational P1/P0 reciprocal Galerkin BEM (guaranteed Gram-positive resistance).
    ClosedBodyReciprocalGalerkin,
    /// Force `GeometryPolicy` closed-body BEM (plain CBIE below interior resonance, Burton-Miller above).
    ClosedBodyBemGeometryPolicy,
    /// Force Burton-Miller combined-field BEM at all frequencies.
    ClosedBodyBemBurtonMiller,
}

/// Concrete backend chosen by the planner.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum ExteriorBackendChoice {
    /// Exact analytical spherical harmonics (`l = 0, 1`).
    AnalyticSpherical = 1,
    /// Power-consistent half-space Rayleigh integral in an infinite rigid baffle.
    PlanarBaffledRayleigh = 2,
    /// Variational P1/P0 reciprocal Galerkin BEM (Gram-positive outgoing flux).
    ClosedBodyReciprocalGalerkin = 3,
    /// Geometry-policy closed-body BEM (CBIE below 0.8 * interior Dirichlet bound, Burton-Miller above).
    ClosedBodyBemGeometryPolicy = 4,
    /// Burton-Miller combined-field BEM across the full band.
    ClosedBodyBemBurtonMiller = 5,
}

impl ExteriorBackendChoice {
    fn from_u8(tag: u8) -> Option<Self> {
        match tag {
            1 => Some(Self::AnalyticSpherical),
            2 => Some(Self::PlanarBaffledRayleigh),
            3 => Some(Self::ClosedBodyReciprocalGalerkin),
            4 => Some(Self::ClosedBodyBemGeometryPolicy),
            5 => Some(Self::ClosedBodyBemBurtonMiller),
            _ => None,
        }
    }

    /// Stable ASCII tag for provenance and cache keying.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::AnalyticSpherical => "analytic-spherical",
            Self::PlanarBaffledRayleigh => "planar-baffled-rayleigh",
            Self::ClosedBodyReciprocalGalerkin => "closed-body-reciprocal-galerkin",
            Self::ClosedBodyBemGeometryPolicy => "closed-body-bem-geometry-policy",
            Self::ClosedBodyBemBurtonMiller => "closed-body-bem-burton-miller",
        }
    }
}

/// Options governing backend planning, rational fitting, and work caps.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ExteriorObserverOptions {
    /// Backend selection policy.
    pub backend: ExteriorBackendPreference,
    /// Target rational pole order for the fitted passive exterior load.
    pub fit_order: usize,
    /// Maximum vector-fitting pole-relocation iterations.
    pub fit_iterations: usize,
    /// Maximum sampled matrix entries admitted for modal loading.
    pub max_matrix_entries: usize,
}

impl Default for ExteriorObserverOptions {
    fn default() -> Self {
        Self {
            backend: ExteriorBackendPreference::Auto,
            fit_order: 6,
            fit_iterations: 12,
            max_matrix_entries: 1_000_000,
        }
    }
}

/// Recorded validity, reciprocity, and passivity evidence for the chosen backend.
#[derive(Debug, Clone, PartialEq)]
pub struct ExteriorValidityRecord {
    /// Chosen acoustic backend.
    pub backend: ExteriorBackendChoice,
    /// Lowest declared angular frequency [rad/s].
    pub omega_min_rad_s: f64,
    /// Highest declared angular frequency [rad/s].
    pub omega_max_rad_s: f64,
    /// Characteristic acoustic size parameter `k_max * radius_or_span`.
    pub max_ka: f64,
    /// Worst relative reciprocity defect `||Z - Z^T||_F / ||Z||_F` across the grid.
    pub max_reciprocity_defect: f64,
    /// Smallest sampled resistance eigenvalue `min eig(Re Z)` across the grid.
    pub min_sampled_resistance_eig: f64,
    /// Maximum relative matrix error of the fitted passive rational load on the grid.
    pub fit_max_relative_error: f64,
    /// RMS relative matrix error of the fitted passive rational load on the grid.
    pub fit_rms_relative_error: f64,
    /// Number of passivity-repair rounds applied to the rational fit (`0` if already passive).
    pub passivity_repair_rounds: usize,
    /// Content hash of the radiating surface geometry and mode shapes.
    pub geometry_fingerprint: ContentHash,
    /// Content hash of the acoustic medium state.
    pub medium_state_hash: ContentHash,
}

/// Content-addressed key for an exterior-observer operator bundle, matching the
/// exact field taxonomy of `fs-ledger::operator_cache::OperatorCacheKey`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExteriorCacheKey {
    /// Canonical backend tag.
    pub backend: ExteriorBackendChoice,
    /// Schema version of the serialized operator bundle.
    pub operator_version: u32,
    /// Geometry and modal-trace content hash.
    pub geometry_fingerprint: ContentHash,
    /// Acoustic medium content hash.
    pub medium_state_hash: ContentHash,
    /// Frequency grid content hash.
    pub frequency_grid_hash: ContentHash,
    /// Listener coordinates content hash.
    pub receiver_set_hash: ContentHash,
    /// Fit options content hash.
    pub options_hash: ContentHash,
}

impl ExteriorCacheKey {
    /// Compute the domain-separated 32-byte BLAKE3 cache key digest.
    #[must_use]
    pub fn digest(&self) -> ContentHash {
        let mut h = DomainHasher::new(KEY_DOMAIN);
        h.update(self.backend.as_str().as_bytes());
        h.update(&[0u8]);
        h.update(&self.operator_version.to_le_bytes());
        h.update(self.geometry_fingerprint.as_bytes());
        h.update(self.medium_state_hash.as_bytes());
        h.update(self.frequency_grid_hash.as_bytes());
        h.update(self.receiver_set_hash.as_bytes());
        h.update(self.options_hash.as_bytes());
        h.finalize()
    }
}

/// Content-addressed byte store boundary for exterior-observer operators.
///
/// L3 callers can use [`InMemoryExteriorCache`], while L6 (`fs-ledger`) adapters
/// can back this directly with `Ledger::get_or_compute_operator`.
pub trait ExteriorCacheStore: Sync {
    /// Look up previously stored sealed bundle bytes under `key_digest`.
    fn load(&self, key_digest: &ContentHash) -> Option<Vec<u8>>;
    /// Persist sealed bundle bytes under `key_digest`.
    fn store(&self, key_digest: &ContentHash, payload: &[u8]);
}

/// Thread-safe in-memory content-addressed cache implementing [`ExteriorCacheStore`].
#[derive(Default)]
pub struct InMemoryExteriorCache {
    entries: Mutex<BTreeMap<ContentHash, Vec<u8>>>,
    hits: AtomicU64,
    misses: AtomicU64,
    corrupt_recomputes: AtomicU64,
}

impl InMemoryExteriorCache {
    /// Construct an empty cache.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Number of stored operator bundles.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.lock().map_or(0, |m| m.len())
    }

    /// Whether the cache has zero entries.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Total verified cache hits recorded.
    #[must_use]
    pub fn hit_count(&self) -> u64 {
        self.hits.load(Ordering::Relaxed)
    }

    /// Total cache misses recorded.
    #[must_use]
    pub fn miss_count(&self) -> u64 {
        self.misses.load(Ordering::Relaxed)
    }

    /// Total corrupt entries detected and recomputed.
    #[must_use]
    pub fn corrupt_recompute_count(&self) -> u64 {
        self.corrupt_recomputes.load(Ordering::Relaxed)
    }

    /// Inject raw bytes under a key (useful for corruption-recovery tests).
    pub fn put_raw_for_test(&self, key_digest: ContentHash, payload: Vec<u8>) {
        if let Ok(mut map) = self.entries.lock() {
            map.insert(key_digest, payload);
        }
    }

    fn record_hit(&self) {
        self.hits.fetch_add(1, Ordering::Relaxed);
    }

    fn record_miss(&self) {
        self.misses.fetch_add(1, Ordering::Relaxed);
    }

    fn record_corrupt(&self) {
        self.corrupt_recomputes.fetch_add(1, Ordering::Relaxed);
    }
}

impl ExteriorCacheStore for InMemoryExteriorCache {
    fn load(&self, key_digest: &ContentHash) -> Option<Vec<u8>> {
        self.entries.lock().ok()?.get(key_digest).cloned()
    }

    fn store(&self, key_digest: &ContentHash, payload: &[u8]) {
        if let Ok(mut map) = self.entries.lock() {
            map.insert(*key_digest, payload.to_vec());
        }
    }
}

/// Whether an [`ExteriorObserverBundle`] came from cache or fresh computation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExteriorCacheStatus {
    /// Served bit-identically from the content-addressed cache without recomputing.
    Hit,
    /// Cache miss; computed and stored (when a cache was supplied).
    MissComputed,
    /// Cached payload failed BLAKE3 integrity/decode check and was recomputed.
    CorruptRecomputed,
    /// No cache store was attached.
    Uncached,
}

/// Exact Kalman--Yakubovich--Popov (KYP) storage and dissipation certificate
/// for a continuous-time passive LTI state-space impedance `(A, B, C, D)`.
///
/// Guarantees:
/// - `P = P^T >= 0` (`n x n`, PSD): stored reactive near-field energy `H(x) = 1/2 x^T P x >= 0`
///   (shared-pole MIMO realizations with orthogonal ports legitimately have zero storage on
///   unobservable cross-port states).
/// - `K(P) = [-(A^T P + P A), C^T - P B; C - B^T P, D + D^T] >= 0` (`(n+p) x (n+p)`):
///   outgoing radiated/dissipated power `P_rad(x, u) = 1/2 [x; u]^T K(P) [x; u] >= 0`,
///   satisfying `dH/dt + P_rad == u^T y` identically on every trajectory and midpoint step!
#[derive(Debug, Clone, PartialEq)]
pub struct KypStorageCertificate {
    /// State dimension `n`.
    pub state_dim: usize,
    /// Port count `p`.
    pub port_dim: usize,
    /// Symmetric positive-semidefinite storage matrix `P` (`n x n`, row-major).
    pub storage_p: Vec<f64>,
    /// Symmetric positive-semidefinite KYP dissipation matrix `K(P)` (`(n+p) x (n+p)`, row-major).
    pub dissipation_k: Vec<f64>,
    /// Smallest eigenvalue of `P` (`>= 0`).
    pub min_storage_eig: f64,
    /// Smallest eigenvalue of `K(P)` relative to `||K(P)||_F` (`>= -KYP_PSD_TOL`).
    pub min_dissipation_rel_eig: f64,
}

/// Complete passive state-space exterior radiation load ready to lower onto a
/// drop-in `Component` with exact First- and Second-Law accounting.
#[derive(Debug, Clone, PartialEq)]
pub struct ExteriorLoadRealization {
    /// Certified passive reciprocal multiport rational impedance (`s = +i omega`).
    pub model: MimoModel,
    /// Real state-space realization `(A, B, C, D)` (`E == 0`).
    pub state_space: MimoStateSpace,
    /// Exact KYP storage and nonnegative radiation-power certificate.
    pub kyp: KypStorageCertificate,
}

impl ExteriorLoadRealization {
    /// A causal common exterior for signed surface velocities. Each supplied
    /// pair is a positive exterior Dirichlet-to-Neumann eigenvalue [1/m] and
    /// its real, area-orthonormal trace [1/m] in panel order. For a trace
    /// `t`, let `g_j = integral(t * shape_j dS)`. The first-order outgoing
    /// boundary condition contributes `rho c g g^T s/(s + c lambda)`.
    /// This is exact for spherical breathing, approximate for general shapes.
    ///
    /// Include solid and opening velocities in the SAME rows. If a coordinate
    /// is an opening's volume flow, its velocity shape is flow fraction / area.
    /// Its mechanical mass must exclude the exterior end represented here.
    /// This constructor does not estimate or remove a second end correction.
    ///
    /// # Errors
    /// Refuses nonphysical inputs, inconsistent grids, an exceeded dense
    /// state budget, cancellation or a failed storage/dissipation check.
    /// The caller owns spatial convergence and the exterior eigenproblem.
    pub fn from_exterior_modes(
        traces: SurfaceModeTraces<'_>,
        medium: Medium,
        modes: &[(f64, Vec<f64>)],
        max_states: usize,
        mut cancelled: impl FnMut() -> bool,
    ) -> Result<Self, ExteriorObserverError> {
        let invalid = || ExteriorObserverError::Invalid {
            what: "invalid exterior modes, surface quadrature or state budget",
        };
        let (cells, p) = match traces {
            SurfaceModeTraces::ClosedBody { surface, shapes } => {
                let n = surface.areas().len();
                if shapes.iter().any(|s| s.len() != n) {
                    return Err(invalid());
                }
                (n, shapes.len())
            }
            SurfaceModeTraces::PlanarBaffled { samples } => {
                let width = samples.first().ok_or_else(invalid)?.mode_shape.len();
                if samples.iter().any(|s| s.mode_shape.len() != width) {
                    return Err(invalid());
                }
                (samples.len(), width)
            }
        };
        let n = p.checked_mul(modes.len()).ok_or_else(invalid)?;
        let impedance = medium.density * medium.sound_speed;
        if cells == 0
            || n == 0
            || n > max_states.min(256)
            || !(impedance > 0.0 && impedance.is_finite() && medium.sound_speed > 0.0)
        {
            return Err(invalid());
        }
        let mut model = MimoModel {
            ports: p,
            poles: Vec::with_capacity(modes.len()),
            residues: Vec::with_capacity(modes.len()),
            d: vec![0.0; p * p],
            e: vec![0.0; p * p],
            reciprocal: true,
        };
        let mut storage = vec![0.0; n * n];
        for (k, (lambda, trace)) in modes.iter().enumerate() {
            let a = medium.sound_speed * lambda;
            if trace.len() != cells || !(a > 0.0 && a.is_finite()) {
                return Err(invalid());
            }
            let mut g = vec![crate::ComplexSum::default(); p];
            // Check the actual area Gram, including mutual terms. Two
            // copies of a normalized trace would charge the same air twice.
            let mut gram = vec![crate::ComplexSum::default(); k + 1];
            for (i, &t) in trace.iter().enumerate() {
                if i % 256 == 0 && cancelled() {
                    return Err(ExteriorObserverError::Cancelled);
                }
                let area = match traces {
                    SurfaceModeTraces::ClosedBody { surface, .. } => surface.areas()[i],
                    SurfaceModeTraces::PlanarBaffled { samples } => samples[i].area_m2,
                };
                if !(area > 0.0 && area.is_finite()) {
                    return Err(invalid());
                }
                let weight = C64::from_re(area * t);
                for (h, sum) in gram.iter_mut().enumerate() {
                    sum.add_product(weight, C64::from_re(modes[h].1[i]));
                }
                for (j, sum) in g.iter_mut().enumerate() {
                    let v = match traces {
                        SurfaceModeTraces::ClosedBody { shapes, .. } => shapes[j][i],
                        SurfaceModeTraces::PlanarBaffled { samples } => samples[i].mode_shape[j],
                    };
                    sum.add_product(weight, C64::from_re(v));
                }
            }
            for (h, sum) in gram.into_iter().enumerate() {
                let error = sum.finish().re - if k == h { 1.0 } else { 0.0 };
                if !error.is_finite() || error.abs() > 1e-6 {
                    return Err(invalid());
                }
            }
            let g: Vec<_> = g.into_iter().map(|s| s.finish().re).collect();
            let mut residue = vec![C64::from_re(0.0); p * p];
            for i in 0..p {
                for j in 0..p {
                    let d = impedance * (g[i] * g[j]);
                    model.d[i * p + j] += d;
                    residue[i * p + j] = C64::from_re(-a * d);
                    // In the shared-pole basis x' = u - a x. Each trace
                    // stores a rho c (g.x)^2/2 and loses rho c (g.x')^2.
                    storage[(k * p + i) * n + k * p + j] = a * d;
                }
            }
            model.poles.push(PoleTerm::Real {
                pole: -a,
                residue: 0.0,
            });
            model.residues.push(residue);
        }
        if !storage.iter().chain(&model.d).all(|v| v.is_finite()) {
            return Err(invalid());
        }
        if cancelled() {
            return Err(ExteriorObserverError::Cancelled);
        }
        // Opposed panels can make D singular. Use the analytical storage
        // instead of inverting D or adding an artificial resistance.
        let state_space = model.state_space();
        let kyp = certify_storage(&state_space, storage)?;
        Ok(Self {
            model,
            state_space,
            kyp,
        })
    }

    /// Bridge a validated `fs-bem` [`ModalLoadingBake`] (from either
    /// `modal_radiation_loading` or `modal_radiation_loading_reciprocal`) directly
    /// into a KYP-certified passive [`ExteriorLoadRealization`].
    ///
    /// Conjugates sampled `e^{-i omega t}` rows once onto `fs-vfit`'s `s = +i omega`
    /// Laplace axis and fits a reciprocal shared-pole passive model preserving all
    /// off-diagonal panel-to-panel, panel-to-port, and port-to-port pressure terms.
    ///
    /// # Errors
    /// Refuses empty/under-sampled bakes (< 3 rows), invalid frequencies or fit
    /// options, non-passive realizations, or cooperative cancellation.
    pub fn from_modal_loading_bake(
        bake: &ModalLoadingBake,
        fit_order: usize,
        fit_iterations: usize,
        mut cancelled: impl FnMut() -> bool,
    ) -> Result<Self, ExteriorObserverError> {
        if cancelled() {
            return Err(ExteriorObserverError::Cancelled);
        }
        let p = bake.modes();
        let rows = bake.rows();
        if p == 0 || rows.len() < 3 || fit_order == 0 || fit_iterations == 0 {
            return Err(ExteriorObserverError::Invalid {
                what: "modal loading bake needs >= 1 mode, >= 3 frequency rows, and positive fit options",
            });
        }
        let mut omegas = Vec::with_capacity(rows.len());
        let mut sampled_impedances = Vec::with_capacity(rows.len());
        let mut laplace_data = Vec::with_capacity(rows.len());
        for (idx, row) in rows.iter().enumerate() {
            if cancelled() {
                return Err(ExteriorObserverError::Cancelled);
            }
            let w = row.omega();
            if !w.is_finite() || w <= 0.0 || (idx > 0 && w <= omegas[idx - 1]) {
                return Err(ExteriorObserverError::Invalid {
                    what: "modal loading bake frequencies must be strictly increasing positive finite",
                });
            }
            let z = row.impedance();
            if z.len() != p * p || z.iter().any(|c| !c.re.is_finite() || !c.im.is_finite()) {
                return Err(ExteriorObserverError::Invalid {
                    what: "modal loading bake row impedance must be finite p x p",
                });
            }
            omegas.push(w);
            sampled_impedances.push(z.to_vec());
            laplace_data.push(z.iter().map(|c| c.conj()).collect());
        }
        let effective_order = fit_order.min(rows.len().saturating_sub(2)).max(1);
        let (load, _, _, _) = fit_best_passive_mimo_load(
            &omegas,
            &laplace_data,
            &sampled_impedances,
            p,
            effective_order,
            fit_iterations,
        )?;
        Ok(load)
    }

    /// Power- and KYP-preserving diagonal port scaling: `v_j = alpha_j * u'_j`,
    /// `y'_j = alpha_j * y_j` (`Z'[i,j] = alpha_i * alpha_j * Z[i,j]`).
    ///
    /// Use `alpha_j = 1.0` for mechanical panel velocity ports (`m/s -> N`) and
    /// `alpha_j = 1.0 / area_j` for open-port volume-flow coordinates (`m^3/s -> Pa`),
    /// preserving exact instantaneous power `u'^T y' == u^T y`, near-field storage `P`,
    /// and KYP passivity `K'(P) >= 0`.
    ///
    /// # Errors
    /// Refuses wrong length or non-positive/non-finite scale factors.
    pub fn scale_ports(&self, port_scales: &[f64]) -> Result<Self, ExteriorObserverError> {
        let p = self.port_dim();
        let n = self.state_dim();
        if port_scales.len() != p || port_scales.iter().any(|s| !s.is_finite() || *s <= 0.0) {
            return Err(ExteriorObserverError::Invalid {
                what: "port_scales must have length port_dim with positive finite entries",
            });
        }
        let mut model = self.model.clone();
        for res in &mut model.residues {
            for i in 0..p {
                for j in 0..p {
                    res[i * p + j] = res[i * p + j].scale(port_scales[i] * port_scales[j]);
                }
            }
        }
        for i in 0..p {
            for j in 0..p {
                let s = port_scales[i] * port_scales[j];
                model.d[i * p + j] *= s;
                model.e[i * p + j] *= s;
            }
        }
        let mut ss = self.state_space.clone();
        for r in 0..n {
            for c in 0..p {
                ss.b[r * p + c] *= port_scales[c];
            }
        }
        for r in 0..p {
            for c in 0..n {
                ss.c[r * n + c] *= port_scales[r];
            }
        }
        for i in 0..p {
            for j in 0..p {
                ss.d[i * p + j] *= port_scales[i] * port_scales[j];
            }
        }
        let mut kyp = self.kyp.clone();
        let np = n + p;
        for i in 0..np {
            let si = if i < n { 1.0 } else { port_scales[i - n] };
            for j in 0..np {
                let sj = if j < n { 1.0 } else { port_scales[j - n] };
                kyp.dissipation_k[i * np + j] *= si * sj;
            }
        }
        if ss
            .b
            .iter()
            .chain(&ss.c)
            .chain(&ss.d)
            .chain(&kyp.dissipation_k)
            .any(|v| !v.is_finite())
        {
            return Err(ExteriorObserverError::NonFinite {
                what: "scaled exterior realization",
            });
        }
        Ok(Self {
            model,
            state_space: ss,
            kyp,
        })
    }

    /// Low-frequency symmetric exterior added-mass matrix `Im(Z_laplace(i omega)) / omega`
    /// evaluated at `probe_omega_rad_s > 0` (`[kg]` for velocity ports, `[kg/m^4]` for
    /// area-scaled volume-flow ports, `[kg/m^2]` for panel-to-port cross mass).
    ///
    /// # Errors
    /// Refuses non-positive or non-finite probe frequency.
    pub fn low_frequency_added_mass(
        &self,
        probe_omega_rad_s: f64,
    ) -> Result<Vec<f64>, ExteriorObserverError> {
        if !probe_omega_rad_s.is_finite() || probe_omega_rad_s <= 0.0 {
            return Err(ExteriorObserverError::Invalid {
                what: "probe_omega_rad_s must be positive finite",
            });
        }
        let p = self.port_dim();
        let z = self.model.eval_iw(probe_omega_rad_s);
        let mut mass = vec![0.0; p * p];
        for i in 0..p {
            for j in i..p {
                let val = 0.5 * (z[i * p + j].im + z[j * p + i].im) / probe_omega_rad_s;
                if !val.is_finite() {
                    return Err(ExteriorObserverError::NonFinite {
                        what: "low-frequency exterior added mass",
                    });
                }
                mass[i * p + j] = val;
                mass[j * p + i] = val;
            }
        }
        Ok(mass)
    }

    /// Build and certify an [`ExteriorLoadRealization`] from a passive proper [`MimoModel`].
    ///
    /// # Errors
    /// Refuses unstable, improper (`E != 0`), or non-passive models that lack a
    /// positive-definite KYP storage certificate.
    pub fn from_passive_model(
        model: MimoModel,
        band_rad_s: (f64, f64),
    ) -> Result<Self, ExteriorObserverError> {
        if model.ports == 0 || !model.is_stable() {
            return Err(ExteriorObserverError::Invalid {
                what: "passive exterior load requires >= 1 port and stable poles",
            });
        }
        if model.e.iter().any(|&v| v != 0.0) {
            return Err(ExteriorObserverError::Invalid {
                what: "proper rational exterior load required (improper E term must be zero)",
            });
        }
        let passivity = check_mimo_passivity(&model, band_rad_s)?;
        if !passivity.passive {
            return Err(ExteriorObserverError::NonPassiveLoad {
                detail: format!(
                    "rational model failed passivity check: min Re Z = {:.3e} at {:.3e} rad/s",
                    passivity.worst.0, passivity.worst.1
                ),
            });
        }
        let state_space = model.state_space();
        let kyp = synthesize_kyp_certificate(&state_space)?;
        Ok(Self {
            model,
            state_space,
            kyp,
        })
    }

    /// Number of acoustic ports `p`.
    #[must_use]
    pub const fn port_dim(&self) -> usize {
        self.state_space.ports
    }

    /// Real state dimension `n = order * ports`.
    #[must_use]
    pub const fn state_dim(&self) -> usize {
        self.state_space.n
    }

    /// Shared rational pole order.
    #[must_use]
    pub fn pole_order(&self) -> usize {
        self.model.order()
    }

    /// Evaluate stored reactive near-field energy `H(x) = 1/2 x^T P x` [J].
    #[must_use]
    pub fn stored_energy_j(&self, x: &[f64]) -> f64 {
        let n = self.kyp.state_dim;
        let px = mat_vec(&self.kyp.storage_p, n, n, x);
        0.5 * dot(x, &px)
    }

    /// Evaluate outgoing radiated acoustic power `P_rad(x, u) = 1/2 [x; u]^T K(P) [x; u]` [W].
    #[must_use]
    pub fn radiated_power_w(&self, x: &[f64], u: &[f64]) -> f64 {
        let n = self.kyp.state_dim;
        let p = self.kyp.port_dim;
        let np = n + p;
        let mut xu = Vec::with_capacity(np);
        xu.extend_from_slice(x);
        xu.extend_from_slice(u);
        let kxu = mat_vec(&self.kyp.dissipation_k, np, np, &xu);
        (0.5 * dot(&xu, &kxu)).max(0.0)
    }
}

/// Measured error and step-cost speedup from passivity-preserving pole order reduction.
#[derive(Debug, Clone, PartialEq)]
pub struct OrderReductionReport {
    /// Pole order before reduction.
    pub original_order: usize,
    /// Pole order after reduction.
    pub reduced_order: usize,
    /// State count `n` before reduction.
    pub state_count_before: usize,
    /// State count `n` after reduction.
    pub state_count_after: usize,
    /// Estimated dense step-cost speedup factor `(n_before / n_after)^2`.
    pub estimated_step_cost_speedup: f64,
    /// Maximum relative impedance matrix error over the sampled frequency grid.
    pub max_relative_impedance_error: f64,
    /// RMS relative impedance matrix error over the sampled frequency grid.
    pub rms_relative_impedance_error: f64,
    /// Number of passivity repair rounds needed after pole truncation.
    pub repair_rounds: usize,
    /// Final passivity certificate of the reduced load.
    pub passive: bool,
}

/// Complete cached output of the unified exterior-observer service:
/// structural radiation load + receiver transfer matrices + validity record.
#[derive(Debug, Clone, PartialEq)]
pub struct ExteriorObserverBundle {
    /// Content-addressed key for this bundle.
    pub cache_key_digest: ContentHash,
    /// Cache resolution status (`Hit`, `MissComputed`, `CorruptRecomputed`, `Uncached`).
    pub cache_status: ExteriorCacheStatus,
    /// Validity, reciprocity, and passivity evidence of the chosen backend.
    pub validity: ExteriorValidityRecord,
    /// Acoustic medium state.
    pub medium: Medium,
    /// Declared angular frequency grid [rad/s] (strictly increasing).
    pub omegas_rad_s: Vec<f64>,
    /// Number of structural velocity ports (modes).
    pub port_count: usize,
    /// Listener definitions (order matches rows of `receiver_transfers`).
    pub listeners: ListenerSet,
    /// Sampled frequency-domain modal radiation impedance matrices `Z(omega_k)`
    /// (`e^{-i omega t}` convention, each row-major `port_count x port_count`).
    pub sampled_impedances: Vec<Vec<C64>>,
    /// Sampled structure-to-listener transfer matrices `H(omega_k)`
    /// (`e^{-i omega t}` convention, each row-major `listeners x port_count`, units Pa/(m/s)).
    pub receiver_transfers: Vec<Vec<C64>>,
    /// Certified passive state-space radiation load ready for time-domain composition.
    pub load: ExteriorLoadRealization,
}

impl ExteriorObserverBundle {
    /// Evaluate complex acoustic pressures [Pa] at all declared listeners at frequency
    /// index `freq_idx` for coherent modal velocities `modal_velocities` (length `port_count`).
    ///
    /// # Errors
    /// Refuses out-of-range frequency index, wrong velocity count, or non-finite inputs.
    pub fn receiver_pressures_at_freq(
        &self,
        freq_idx: usize,
        modal_velocities: &[C64],
    ) -> Result<Vec<C64>, ExteriorObserverError> {
        if freq_idx >= self.omegas_rad_s.len() {
            return Err(ExteriorObserverError::Invalid {
                what: "frequency index out of bounds",
            });
        }
        if modal_velocities.len() != self.port_count {
            return Err(ExteriorObserverError::Invalid {
                what: "modal velocity slice length must equal port_count",
            });
        }
        if modal_velocities
            .iter()
            .any(|v| !v.re.is_finite() || !v.im.is_finite())
        {
            return Err(ExteriorObserverError::NonFinite {
                what: "modal velocities",
            });
        }
        let nr = self.listeners.points.len();
        let np = self.port_count;
        let h = &self.receiver_transfers[freq_idx];
        let mut out = vec![C64::ZERO; nr];
        for r in 0..nr {
            let mut acc = C64::ZERO;
            for m in 0..np {
                acc = acc + h[r * np + m] * modal_velocities[m];
            }
            out[r] = acc;
        }
        Ok(out)
    }

    /// Passivity-preserving pole order reduction with an explicit error term.
    ///
    /// Evaluates both a direct passivity-certified rational fit at `target_order`
    /// and a Hankel-weighted pole truncation (`m_k * ||R_k||_F / |Re(p_k)|`),
    /// certifies/repairs passivity, synthesizes the exact KYP storage certificate
    /// for each valid candidate, selects the certified passive realization with
    /// smaller maximum relative impedance error across `self.omegas_rad_s`, and
    /// returns both the reduced load and the exact error/speedup report.
    ///
    /// # Errors
    /// Refuses `target_order == 0`, `target_order > self.load.pole_order()`, or
    /// if no reduced model of order `<= target_order` can be certified passive.
    pub fn reduce_load_order(
        &self,
        target_order: usize,
    ) -> Result<(ExteriorLoadRealization, OrderReductionReport), ExteriorObserverError> {
        let orig_order = self.load.pole_order();
        if target_order == 0 || target_order > orig_order {
            return Err(ExteriorObserverError::Invalid {
                what: "target_order must lie in 1..=original_order",
            });
        }
        let orig = &self.load.model;
        let band = (
            self.omegas_rad_s[0],
            self.omegas_rad_s[self.omegas_rad_s.len() - 1],
        );

        // Candidate 1: direct passivity-preserving vector fit at target_order
        // (avoids large-residue cancellation drift from naive pole dropping).
        let laplace_data: Vec<Vec<C64>> = self
            .sampled_impedances
            .iter()
            .map(|row| row.iter().map(|z| z.conj()).collect())
            .collect();
        let refit_candidate = if self.omegas_rad_s.len() >= target_order + 2 {
            fit_best_passive_mimo_load(
                &self.omegas_rad_s,
                &laplace_data,
                &self.sampled_impedances,
                orig.ports,
                target_order,
                15,
            )
            .ok()
        } else {
            None
        };

        // Candidate 2: Hankel-weighted pole truncation + passivity repair.
        let mut ranked: Vec<(usize, usize, f64)> = orig
            .poles
            .iter()
            .zip(&orig.residues)
            .enumerate()
            .map(|(idx, (term, res))| {
                let (dim, mult, decay) = match *term {
                    PoleTerm::Real { pole, .. } => (1usize, 1.0_f64, pole.abs().max(1.0e-30)),
                    PoleTerm::Pair { pole, .. } => (2usize, 2.0_f64, pole.re.abs().max(1.0e-30)),
                };
                let score = mult * frob_c64(res) / decay;
                (idx, dim, score)
            })
            .collect();
        ranked.sort_by(|a, b| b.2.total_cmp(&a.2).then(a.0.cmp(&b.0)));

        let mut kept_indices = Vec::new();
        let mut used_order = 0usize;
        for (idx, dim, _) in ranked {
            if used_order + dim <= target_order {
                kept_indices.push(idx);
                used_order += dim;
            }
        }
        let trunc_candidate = if !kept_indices.is_empty() {
            kept_indices.sort_unstable();
            let truncated = MimoModel {
                ports: orig.ports,
                poles: kept_indices.iter().map(|&i| orig.poles[i]).collect(),
                residues: kept_indices
                    .iter()
                    .map(|&i| orig.residues[i].clone())
                    .collect(),
                d: orig.d.clone(),
                e: orig.e.clone(),
                reciprocal: orig.reciprocal,
            };
            check_mimo_passivity(&truncated, band).ok().and_then(|chk| {
                let (m, rounds) = if chk.passive {
                    (truncated, 0usize)
                } else {
                    let (rep_m, rep) = repair_mimo_passivity(&truncated, band).ok()?;
                    (rep_m, rep.rounds)
                };
                let real = ExteriorLoadRealization::from_passive_model(m, band).ok()?;
                let (max_e, rms_e) = measure_rational_vs_sampled(
                    &real.model,
                    &self.omegas_rad_s,
                    &self.sampled_impedances,
                );
                Some((real, rounds, max_e, rms_e))
            })
        } else {
            None
        };

        // Pick the certified passive realization with the smaller max relative impedance error.
        let (realization, repair_rounds, max_rel_err, rms_rel_err) =
            match (refit_candidate, trunc_candidate) {
                (Some(a), Some(b)) => {
                    if a.2 <= b.2 {
                        a
                    } else {
                        b
                    }
                }
                (Some(a), None) => a,
                (None, Some(b)) => b,
                (None, None) => {
                    return Err(ExteriorObserverError::NonPassiveLoad {
                        detail: format!(
                            "could not construct a certified passive load of order <= {target_order}"
                        ),
                    });
                }
            };
        let actual_reduced_order = realization.pole_order();

        let n_before = self.load.state_dim();
        let n_after = realization.state_dim();
        let speedup = ((n_before as f64) / (n_after as f64)).powi(2);

        Ok((
            realization,
            OrderReductionReport {
                original_order: orig_order,
                reduced_order: actual_reduced_order,
                state_count_before: n_before,
                state_count_after: n_after,
                estimated_step_cost_speedup: speedup,
                max_relative_impedance_error: max_rel_err,
                rms_relative_impedance_error: rms_rel_err,
                repair_rounds,
                passive: true,
            },
        ))
    }

    /// Select the lowest passive pole order in `1..=self.load.pole_order()` whose
    /// impedance error against the sampled reference is `<= max_relative_error`.
    ///
    /// # Errors
    /// Refuses invalid tolerance or if no reduced order meets the tolerance.
    pub fn reduce_load_to_tolerance(
        &self,
        max_relative_error: f64,
    ) -> Result<(ExteriorLoadRealization, OrderReductionReport), ExteriorObserverError> {
        if !(max_relative_error.is_finite() && max_relative_error >= 0.0) {
            return Err(ExteriorObserverError::Invalid {
                what: "nonnegative finite max_relative_error required",
            });
        }
        let max_order = self.load.pole_order();
        for target in 1..=max_order {
            if let Ok((realization, report)) = self.reduce_load_order(target)
                && report.max_relative_impedance_error <= max_relative_error
            {
                return Ok((realization, report));
            }
        }
        Err(ExteriorObserverError::Invalid {
            what: "no reduced order met requested impedance error tolerance",
        })
    }

    /// Encode this bundle to deterministic, BLAKE3-sealed IEEE-754 little-endian bytes.
    #[must_use]
    pub fn to_sealed_bytes(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(BUNDLE_MAGIC);
        out.extend_from_slice(self.cache_key_digest.as_bytes());
        out.push(self.validity.backend as u8);
        put_f64(&mut out, self.validity.omega_min_rad_s);
        put_f64(&mut out, self.validity.omega_max_rad_s);
        put_f64(&mut out, self.validity.max_ka);
        put_f64(&mut out, self.validity.max_reciprocity_defect);
        put_f64(&mut out, self.validity.min_sampled_resistance_eig);
        put_f64(&mut out, self.validity.fit_max_relative_error);
        put_f64(&mut out, self.validity.fit_rms_relative_error);
        put_u64(&mut out, self.validity.passivity_repair_rounds as u64);
        out.extend_from_slice(self.validity.geometry_fingerprint.as_bytes());
        out.extend_from_slice(self.validity.medium_state_hash.as_bytes());

        put_f64(&mut out, self.medium.density);
        put_f64(&mut out, self.medium.sound_speed);

        put_u64(&mut out, self.omegas_rad_s.len() as u64);
        for &w in &self.omegas_rad_s {
            put_f64(&mut out, w);
        }
        put_u64(&mut out, self.port_count as u64);
        put_u64(&mut out, self.listeners.points.len() as u64);
        for pt in &self.listeners.points {
            put_str(&mut out, &pt.id);
            for coord in pt.position_m {
                put_f64(&mut out, coord);
            }
        }
        for row in &self.sampled_impedances {
            for z in row {
                put_f64(&mut out, z.re);
                put_f64(&mut out, z.im);
            }
        }
        for row in &self.receiver_transfers {
            for h in row {
                put_f64(&mut out, h.re);
                put_f64(&mut out, h.im);
            }
        }
        // Encode MimoModel.
        let m = &self.load.model;
        put_u64(&mut out, m.ports as u64);
        out.push(u8::from(m.reciprocal));
        put_u64(&mut out, m.poles.len() as u64);
        for term in &m.poles {
            match *term {
                PoleTerm::Real { pole, residue } => {
                    out.push(0);
                    put_f64(&mut out, pole);
                    put_f64(&mut out, residue);
                }
                PoleTerm::Pair { pole, residue } => {
                    out.push(1);
                    put_f64(&mut out, pole.re);
                    put_f64(&mut out, pole.im);
                    put_f64(&mut out, residue.re);
                    put_f64(&mut out, residue.im);
                }
            }
        }
        for rmat in &m.residues {
            for z in rmat {
                put_f64(&mut out, z.re);
                put_f64(&mut out, z.im);
            }
        }
        for &v in &m.d {
            put_f64(&mut out, v);
        }
        for &v in &m.e {
            put_f64(&mut out, v);
        }
        // Encode KYP certificate.
        let kyp = &self.load.kyp;
        put_u64(&mut out, kyp.state_dim as u64);
        put_u64(&mut out, kyp.port_dim as u64);
        put_f64(&mut out, kyp.min_storage_eig);
        put_f64(&mut out, kyp.min_dissipation_rel_eig);
        for &v in &kyp.storage_p {
            put_f64(&mut out, v);
        }
        for &v in &kyp.dissipation_k {
            put_f64(&mut out, v);
        }

        let mac = hash_domain(BUNDLE_MAC_DOMAIN, &out);
        out.extend_from_slice(mac.as_bytes());
        out
    }

    /// Decode and verify sealed bytes against `expected_key_digest`.
    /// Returns `None` on any truncation, MAC mismatch, or structural corruption.
    #[must_use]
    pub fn from_sealed_bytes(bytes: &[u8], expected_key_digest: ContentHash) -> Option<Self> {
        if bytes.len() < BUNDLE_MAGIC.len() + 32 {
            return None;
        }
        let (body, mac) = bytes.split_at(bytes.len() - 32);
        if hash_domain(BUNDLE_MAC_DOMAIN, body).as_bytes()[..] != *mac {
            return None;
        }
        let mut cur = ByteCursor::new(body);
        if cur.take_slice(BUNDLE_MAGIC.len())? != BUNDLE_MAGIC {
            return None;
        }
        let key_digest = ContentHash(cur.take_32()?);
        if key_digest != expected_key_digest {
            return None;
        }
        let backend = ExteriorBackendChoice::from_u8(cur.take_u8()?)?;
        let omega_min_rad_s = cur.take_f64()?;
        let omega_max_rad_s = cur.take_f64()?;
        let max_ka = cur.take_f64()?;
        let max_reciprocity_defect = cur.take_f64()?;
        let min_sampled_resistance_eig = cur.take_f64()?;
        let fit_max_relative_error = cur.take_f64()?;
        let fit_rms_relative_error = cur.take_f64()?;
        let passivity_repair_rounds = usize::try_from(cur.take_u64()?).ok()?;
        let geometry_fingerprint = ContentHash(cur.take_32()?);
        let medium_state_hash = ContentHash(cur.take_32()?);

        let medium = Medium {
            density: cur.take_f64()?,
            sound_speed: cur.take_f64()?,
        };
        if !(medium.density.is_finite()
            && medium.density > 0.0
            && medium.sound_speed.is_finite()
            && medium.sound_speed > 0.0)
        {
            return None;
        }
        let n_omega = usize::try_from(cur.take_u64()?).ok()?;
        if n_omega < 3 {
            return None;
        }
        let mut omegas_rad_s = Vec::with_capacity(n_omega);
        for _ in 0..n_omega {
            let w = cur.take_f64()?;
            if !(w.is_finite() && w > 0.0) {
                return None;
            }
            omegas_rad_s.push(w);
        }
        let port_count = usize::try_from(cur.take_u64()?).ok()?;
        let n_listeners = usize::try_from(cur.take_u64()?).ok()?;
        let port_sq = port_count.checked_mul(port_count)?;
        let listener_ports = n_listeners.checked_mul(port_count)?;
        if port_count == 0 {
            return None;
        }
        let mut points = Vec::with_capacity(n_listeners);
        for _ in 0..n_listeners {
            let id = cur.take_str()?;
            let position_m = [cur.take_f64()?, cur.take_f64()?, cur.take_f64()?];
            points.push(ListenerPoint { id, position_m });
        }
        let mut sampled_impedances = Vec::with_capacity(n_omega);
        for _ in 0..n_omega {
            let mut row = Vec::with_capacity(port_sq);
            for _ in 0..port_sq {
                row.push(C64::new(cur.take_f64()?, cur.take_f64()?));
            }
            sampled_impedances.push(row);
        }
        let mut receiver_transfers = Vec::with_capacity(n_omega);
        for _ in 0..n_omega {
            let mut row = Vec::with_capacity(listener_ports);
            for _ in 0..listener_ports {
                row.push(C64::new(cur.take_f64()?, cur.take_f64()?));
            }
            receiver_transfers.push(row);
        }
        let m_ports = usize::try_from(cur.take_u64()?).ok()?;
        if m_ports != port_count {
            return None;
        }
        let reciprocal = match cur.take_u8()? {
            0 => false,
            1 => true,
            _ => return None,
        };
        let n_terms = usize::try_from(cur.take_u64()?).ok()?;
        let mut poles = Vec::with_capacity(n_terms);
        for _ in 0..n_terms {
            match cur.take_u8()? {
                0 => poles.push(PoleTerm::Real {
                    pole: cur.take_f64()?,
                    residue: cur.take_f64()?,
                }),
                1 => poles.push(PoleTerm::Pair {
                    pole: C64::new(cur.take_f64()?, cur.take_f64()?),
                    residue: C64::new(cur.take_f64()?, cur.take_f64()?),
                }),
                _ => return None,
            }
        }
        let mut residues = Vec::with_capacity(n_terms);
        for _ in 0..n_terms {
            let mut rmat = Vec::with_capacity(port_sq);
            for _ in 0..port_sq {
                rmat.push(C64::new(cur.take_f64()?, cur.take_f64()?));
            }
            residues.push(rmat);
        }
        let mut d = Vec::with_capacity(port_sq);
        for _ in 0..port_sq {
            d.push(cur.take_f64()?);
        }
        let mut e = Vec::with_capacity(port_sq);
        for _ in 0..port_sq {
            e.push(cur.take_f64()?);
        }
        let state_dim = usize::try_from(cur.take_u64()?).ok()?;
        let port_dim = usize::try_from(cur.take_u64()?).ok()?;
        let state_sq = state_dim.checked_mul(state_dim)?;
        let np = state_dim.checked_add(port_dim)?;
        let np_sq = np.checked_mul(np)?;
        let min_storage_eig = cur.take_f64()?;
        let min_dissipation_rel_eig = cur.take_f64()?;
        let mut storage_p = Vec::with_capacity(state_sq);
        for _ in 0..state_sq {
            storage_p.push(cur.take_f64()?);
        }
        let mut dissipation_k = Vec::with_capacity(np_sq);
        for _ in 0..np_sq {
            dissipation_k.push(cur.take_f64()?);
        }
        if !cur.is_empty() {
            return None;
        }
        let model = MimoModel {
            ports: m_ports,
            poles,
            residues,
            d,
            e,
            reciprocal,
        };
        if !model.is_stable() || model.e.iter().any(|&v| v != 0.0) {
            return None;
        }
        let state_space = model.state_space();
        if state_space.n != state_dim || state_space.ports != port_dim || port_dim != port_count {
            return None;
        }
        Some(Self {
            cache_key_digest: key_digest,
            cache_status: ExteriorCacheStatus::Hit,
            validity: ExteriorValidityRecord {
                backend,
                omega_min_rad_s,
                omega_max_rad_s,
                max_ka,
                max_reciprocity_defect,
                min_sampled_resistance_eig,
                fit_max_relative_error,
                fit_rms_relative_error,
                passivity_repair_rounds,
                geometry_fingerprint,
                medium_state_hash,
            },
            medium,
            omegas_rad_s,
            port_count,
            listeners: ListenerSet { points },
            sampled_impedances,
            receiver_transfers,
            load: ExteriorLoadRealization {
                model,
                state_space,
                kyp: KypStorageCertificate {
                    state_dim,
                    port_dim,
                    storage_p,
                    dissipation_k,
                    min_storage_eig,
                    min_dissipation_rel_eig,
                },
            },
        })
    }
}

/// Unified exterior-observer acoustic radiation service.
pub struct ExteriorObserverService;

impl ExteriorObserverService {
    /// Plan backend, probe content-addressed cache, and materialize a passive
    /// structural radiation load plus exterior receiver transfer operators.
    ///
    /// # Errors
    /// Refuses invalid surfaces, media, frequency grids, listener coordinates,
    /// incompatible backend preferences, non-passive BEM collocation rows, or
    /// cooperative cancellation.
    #[allow(clippy::too_many_arguments)]
    pub fn prepare(
        surface: &ExteriorSurfaceSpec<'_>,
        medium: Medium,
        omegas_rad_s: &[f64],
        listeners: &ListenerSet,
        options: ExteriorObserverOptions,
        cache: Option<&dyn ExteriorCacheStore>,
        mut cancelled: impl FnMut() -> bool,
    ) -> Result<ExteriorObserverBundle, ExteriorObserverError> {
        if cancelled() {
            return Err(ExteriorObserverError::Cancelled);
        }
        validate_medium_and_grid(medium, omegas_rad_s, listeners, options)?;
        let (backend, port_count, char_radius_m, geometry_fingerprint) =
            plan_backend_and_fingerprint(surface, medium, omegas_rad_s, options.backend)?;
        let medium_state_hash = hash_medium(medium);
        let frequency_grid_hash = hash_f64_slice("fs-bem.ext.grid.v1", omegas_rad_s);
        let receiver_set_hash = hash_listeners(listeners);
        let quadrature_refinement: u32 = match (surface, backend) {
            (
                ExteriorSurfaceSpec::ClosedBody {
                    reciprocal_budget, ..
                },
                ExteriorBackendChoice::ClosedBodyReciprocalGalerkin,
            ) => reciprocal_budget.map_or(1u32, |b| b.angular_refinement),
            _ => 0u32,
        };
        let options_hash = hash_options(options, quadrature_refinement);

        let key = ExteriorCacheKey {
            backend,
            operator_version: 1,
            geometry_fingerprint,
            medium_state_hash,
            frequency_grid_hash,
            receiver_set_hash,
            options_hash,
        };
        let key_digest = key.digest();

        let mut corrupt_recovered = false;
        if let Some(store) = cache
            && let Some(cached_bytes) = store.load(&key_digest)
        {
            if let Some(bundle) = ExteriorObserverBundle::from_sealed_bytes(&cached_bytes, key_digest)
            {
                return Ok(bundle);
            }
            corrupt_recovered = true;
        }

        if cancelled() {
            return Err(ExteriorObserverError::Cancelled);
        }

        // Compute sampled modal radiation impedances Z(w) and receiver transfers H(w)
        // in fs-bem's e^{-i omega t} convention.
        let (sampled_impedances, receiver_transfers, max_reciprocity_defect, min_sampled_res_eig) =
            compute_frequency_operators(
                surface,
                backend,
                medium,
                omegas_rad_s,
                listeners,
                geometry_fingerprint,
                options.max_matrix_entries,
                &mut cancelled,
            )?;

        if cancelled() {
            return Err(ExteriorObserverError::Cancelled);
        }

        // Conjugate e^{-i omega t} samples once to fs-vfit's s = +i omega Laplace axis.
        let laplace_data: Vec<Vec<C64>> = sampled_impedances
            .iter()
            .map(|row| row.iter().map(|z| z.conj()).collect())
            .collect();

        // Choose a well-posed rational order bounded by sample count (mimo_vector_fit requires len >= order + 2).
        let effective_order = options
            .fit_order
            .min(omegas_rad_s.len().saturating_sub(2))
            .max(1);
        let (load, repair_rounds, fit_max_relative_error, fit_rms_relative_error) =
            fit_best_passive_mimo_load(
                omegas_rad_s,
                &laplace_data,
                &sampled_impedances,
                port_count,
                effective_order,
                options.fit_iterations,
            )?;

        let max_ka = (omegas_rad_s[omegas_rad_s.len() - 1] / medium.sound_speed) * char_radius_m;
        let cache_status = match (cache.is_some(), corrupt_recovered) {
            (true, true) => ExteriorCacheStatus::CorruptRecomputed,
            (true, false) => ExteriorCacheStatus::MissComputed,
            (false, _) => ExteriorCacheStatus::Uncached,
        };
        let bundle = ExteriorObserverBundle {
            cache_key_digest: key_digest,
            cache_status,
            validity: ExteriorValidityRecord {
                backend,
                omega_min_rad_s: omegas_rad_s[0],
                omega_max_rad_s: omegas_rad_s[omegas_rad_s.len() - 1],
                max_ka,
                max_reciprocity_defect,
                min_sampled_resistance_eig: min_sampled_res_eig,
                fit_max_relative_error,
                fit_rms_relative_error,
                passivity_repair_rounds: repair_rounds,
                geometry_fingerprint,
                medium_state_hash,
            },
            medium,
            omegas_rad_s: omegas_rad_s.to_vec(),
            port_count,
            listeners: listeners.clone(),
            sampled_impedances,
            receiver_transfers,
            load,
        };

        if let Some(store) = cache {
            let sealed = bundle.to_sealed_bytes();
            store.store(&key_digest, &sealed);
        }

        Ok(bundle)
    }

    /// Convenience wrapper over [`Self::prepare`] that also updates hit/miss/corrupt
    /// telemetry counters on an [`InMemoryExteriorCache`].
    ///
    /// # Errors
    /// Propagates [`Self::prepare`] refusals.
    #[allow(clippy::too_many_arguments)]
    pub fn prepare_cached(
        surface: &ExteriorSurfaceSpec<'_>,
        medium: Medium,
        omegas_rad_s: &[f64],
        listeners: &ListenerSet,
        options: ExteriorObserverOptions,
        cache: &InMemoryExteriorCache,
        cancelled: impl FnMut() -> bool,
    ) -> Result<ExteriorObserverBundle, ExteriorObserverError> {
        let bundle = Self::prepare(
            surface,
            medium,
            omegas_rad_s,
            listeners,
            options,
            Some(cache),
            cancelled,
        )?;
        match bundle.cache_status {
            ExteriorCacheStatus::Hit => cache.record_hit(),
            ExteriorCacheStatus::MissComputed => cache.record_miss(),
            ExteriorCacheStatus::CorruptRecomputed => cache.record_corrupt(),
            ExteriorCacheStatus::Uncached => {}
        }
        Ok(bundle)
    }
}

/// Exact analytical modal radiation impedance `Z_0(omega)` [N s/m] of a pulsating
/// sphere of radius `a` (`v_n = 1`, area `4 pi a^2`) in `fs-bem`'s `e^{-i omega t}` convention:
/// `Z_0 = 4 pi a^2 rho c * ((ka)^2 - i ka) / (1 + (ka)^2)`.
#[must_use]
pub fn analytic_pulsating_sphere_impedance(radius_m: f64, omega_rad_s: f64, medium: Medium) -> C64 {
    let k = omega_rad_s / medium.sound_speed;
    let ka = k * radius_m;
    let ka2 = ka * ka;
    let area = 4.0 * PI * radius_m * radius_m;
    let scale = area * medium.density * medium.sound_speed / (1.0 + ka2);
    C64::new(scale * ka2, -scale * ka)
}

/// Exact analytical exterior pressure transfer `H_0(x, omega) = p(x) / U` [Pa/(m/s)]
/// of a pulsating sphere of radius `a` at receiver position `x` (`|x| > a`, `e^{-i omega t}`):
/// `H_0 = rho c * (-i ka / (1 - i ka)) * (a / r) * exp(+i k (r - a))`.
#[must_use]
pub fn analytic_pulsating_sphere_transfer(
    radius_m: f64,
    receiver_m: [f64; 3],
    omega_rad_s: f64,
    medium: Medium,
) -> C64 {
    let r = norm3(receiver_m);
    let k = omega_rad_s / medium.sound_speed;
    let ka = k * radius_m;
    let ka2 = ka * ka;
    let scale = medium.density * medium.sound_speed / (1.0 + ka2);
    let z_spec = C64::new(scale * ka2, -scale * ka);
    let (sin_p, cos_p) = det::sin_cos(k * (r - radius_m));
    let prop = C64::new(cos_p, sin_p).scale(radius_m / r);
    z_spec * prop
}

/// Exact analytical modal radiation impedance `Z_1(omega)` [N s/m] of an oscillating
/// rigid sphere of radius `a` (`v_n = cos theta`, `int cos^2 dS = 4/3 pi a^2`, `e^{-i omega t}`):
/// `Z_1 = (4/3) pi a^2 rho c * ((ka)^4 - i ka (2 + (ka)^2)) / (4 + (ka)^4)`.
#[must_use]
pub fn analytic_oscillating_sphere_impedance(
    radius_m: f64,
    omega_rad_s: f64,
    medium: Medium,
) -> C64 {
    let k = omega_rad_s / medium.sound_speed;
    let ka = k * radius_m;
    let ka2 = ka * ka;
    let ka4 = ka2 * ka2;
    let modal_area = (4.0 / 3.0) * PI * radius_m * radius_m;
    let scale = modal_area * medium.density * medium.sound_speed / (4.0 + ka4);
    C64::new(scale * ka4, -scale * ka * (2.0 + ka2))
}

/// Exact analytical exterior pressure transfer `H_1(x, omega) = p(x) / U` [Pa/(m/s)]
/// of an oscillating sphere of radius `a` along unit `axis` at `receiver_m` (`|x| > a`, `e^{-i omega t}`):
/// `H_1 = z_1(ka) * cos(theta) * (a/r)^2 * ((1 - i kr) / (1 - i ka)) * exp(+i k (r - a))`.
#[must_use]
pub fn analytic_oscillating_sphere_transfer(
    radius_m: f64,
    axis: [f64; 3],
    receiver_m: [f64; 3],
    omega_rad_s: f64,
    medium: Medium,
) -> C64 {
    let r = norm3(receiver_m);
    let ax_n = norm3(axis);
    let cos_theta = (receiver_m[0] * axis[0] + receiver_m[1] * axis[1] + receiver_m[2] * axis[2])
        / (r * ax_n);
    let k = omega_rad_s / medium.sound_speed;
    let ka = k * radius_m;
    let kr = k * r;
    let ka2 = ka * ka;
    let ka4 = ka2 * ka2;
    let scale = medium.density * medium.sound_speed / (4.0 + ka4);
    let z1_spec = C64::new(scale * ka4, -scale * ka * (2.0 + ka2));
    let ratio = C64::new(1.0, -kr) / C64::new(1.0, -ka);
    let (sin_p, cos_p) = det::sin_cos(k * (r - radius_m));
    let geom = (radius_m / r) * (radius_m / r) * cos_theta;
    z1_spec * ratio * C64::new(cos_p, sin_p).scale(geom)
}

fn validate_medium_and_grid(
    medium: Medium,
    omegas_rad_s: &[f64],
    listeners: &ListenerSet,
    options: ExteriorObserverOptions,
) -> Result<(), ExteriorObserverError> {
    if !(medium.density.is_finite()
        && medium.density > 0.0
        && medium.sound_speed.is_finite()
        && medium.sound_speed > 0.0)
    {
        return Err(ExteriorObserverError::Invalid {
            what: "positive finite acoustic medium density and sound speed required",
        });
    }
    if omegas_rad_s.len() < 3
        || omegas_rad_s.iter().any(|&w| !w.is_finite() || w <= 0.0)
        || omegas_rad_s.windows(2).any(|w| w[0] >= w[1])
    {
        return Err(ExteriorObserverError::Invalid {
            what: "at least 3 strictly increasing positive finite angular frequencies required",
        });
    }
    if options.fit_order == 0 || options.max_matrix_entries == 0 {
        return Err(ExteriorObserverError::Invalid {
            what: "fit_order and max_matrix_entries must be positive",
        });
    }
    for pt in &listeners.points {
        if pt.id.is_empty() || pt.position_m.iter().any(|c| !c.is_finite()) {
            return Err(ExteriorObserverError::Invalid {
                what: "listener points require non-empty id and finite coordinates",
            });
        }
    }
    Ok(())
}

fn plan_backend_and_fingerprint(
    surface: &ExteriorSurfaceSpec<'_>,
    medium: Medium,
    omegas_rad_s: &[f64],
    pref: ExteriorBackendPreference,
) -> Result<(ExteriorBackendChoice, usize, f64, ContentHash), ExteriorObserverError> {
    match surface {
        ExteriorSurfaceSpec::AnalyticSphere { radius_m, modes } => {
            if !(*radius_m > 0.0 && radius_m.is_finite()) || modes.is_empty() {
                return Err(ExteriorObserverError::Invalid {
                    what: "analytic sphere requires positive finite radius and >= 1 mode",
                });
            }
            for mode in modes {
                if let AnalyticSphereMode::Dipole { axis } = mode {
                    let nrm = norm3(*axis);
                    if !(nrm.is_finite() && nrm > 0.0) {
                        return Err(ExteriorObserverError::Invalid {
                            what: "analytic sphere dipole axis must be finite and non-zero",
                        });
                    }
                }
            }
            let backend = match pref {
                ExteriorBackendPreference::Auto | ExteriorBackendPreference::AnalyticSpherical => {
                    ExteriorBackendChoice::AnalyticSpherical
                }
                _ => {
                    return Err(ExteriorObserverError::Invalid {
                        what: "requested backend is incompatible with AnalyticSphere surface",
                    });
                }
            };
            let mut h = DomainHasher::new("fs-bem.ext.geom.sphere.v1");
            h.update(&canonical_f64_bits(*radius_m).to_le_bytes());
            h.update(&(modes.len() as u64).to_le_bytes());
            for mode in modes {
                match *mode {
                    AnalyticSphereMode::Monopole => h.update(&[0u8]),
                    AnalyticSphereMode::Dipole { axis } => {
                        h.update(&[1u8]);
                        let inv = 1.0 / norm3(axis);
                        for c in axis {
                            h.update(&canonical_f64_bits(c * inv).to_le_bytes());
                        }
                    }
                }
            }
            Ok((backend, modes.len(), *radius_m, h.finalize()))
        }
        ExteriorSurfaceSpec::PlanarBaffled { samples } => {
            if samples.is_empty() || samples[0].mode_shape.is_empty() {
                return Err(ExteriorObserverError::Invalid {
                    what: "planar baffled surface requires non-empty samples and >= 1 mode",
                });
            }
            let modes = samples[0].mode_shape.len();
            let mut max_r = 0.0_f64;
            let mut h = DomainHasher::new("fs-bem.ext.geom.planar.v1");
            h.update(&(samples.len() as u64).to_le_bytes());
            h.update(&(modes as u64).to_le_bytes());
            for s in *samples {
                if s.mode_shape.len() != modes || !(s.area_m2.is_finite() && s.area_m2 > 0.0) {
                    return Err(ExteriorObserverError::Invalid {
                        what: "planar baffled samples have inconsistent mode counts or non-positive area",
                    });
                }
                max_r = max_r.max(det::hypot(s.position_m[0], s.position_m[1]));
                h.update(&canonical_f64_bits(s.position_m[0]).to_le_bytes());
                h.update(&canonical_f64_bits(s.position_m[1]).to_le_bytes());
                h.update(&canonical_f64_bits(s.area_m2).to_le_bytes());
                for &v in &s.mode_shape {
                    if !v.is_finite() {
                        return Err(ExteriorObserverError::NonFinite {
                            what: "planar baffled mode shape",
                        });
                    }
                    h.update(&canonical_f64_bits(v).to_le_bytes());
                }
            }
            let backend = match pref {
                ExteriorBackendPreference::Auto
                | ExteriorBackendPreference::PlanarBaffledRayleigh => {
                    ExteriorBackendChoice::PlanarBaffledRayleigh
                }
                _ => {
                    return Err(ExteriorObserverError::Invalid {
                        what: "requested backend is incompatible with PlanarBaffled surface",
                    });
                }
            };
            let char_r = max_r.max(samples[0].area_m2.sqrt());
            Ok((backend, modes, char_r, h.finalize()))
        }
        ExteriorSurfaceSpec::ClosedBody {
            surface,
            mode_shapes,
            reciprocal_budget,
        } => {
            let np = surface.areas().len();
            if np == 0 || mode_shapes.is_empty() {
                return Err(ExteriorObserverError::Invalid {
                    what: "closed body requires panels and >= 1 mode shape",
                });
            }
            if mode_shapes
                .iter()
                .any(|s| s.len() != np || s.iter().any(|v| !v.is_finite()))
            {
                return Err(ExteriorObserverError::Invalid {
                    what: "mode shapes must match panel count and be finite",
                });
            }
            // Characteristic radius from bounding-box half-diagonal.
            let mut min_c = [f64::INFINITY; 3];
            let mut max_c = [f64::NEG_INFINITY; 3];
            for c in surface.centroids() {
                for ax in 0..3 {
                    min_c[ax] = min_c[ax].min(c[ax]);
                    max_c[ax] = max_c[ax].max(c[ax]);
                }
            }
            let dx = max_c[0] - min_c[0];
            let dy = max_c[1] - min_c[1];
            let dz = max_c[2] - min_c[2];
            let char_r = 0.5 * (dx * dx + dy * dy + dz * dz).sqrt();
            let k_max = omegas_rad_s[omegas_rad_s.len() - 1] / medium.sound_speed;
            let min_slab = dx.min(dy).min(dz).max(1.0e-12);
            let below_slab_dirichlet = k_max < 0.75 * PI / min_slab;

            let backend = match pref {
                ExteriorBackendPreference::Auto => {
                    if reciprocal_budget.is_some() && below_slab_dirichlet {
                        ExteriorBackendChoice::ClosedBodyReciprocalGalerkin
                    } else {
                        ExteriorBackendChoice::ClosedBodyBemGeometryPolicy
                    }
                }
                ExteriorBackendPreference::ClosedBodyReciprocalGalerkin => {
                    ExteriorBackendChoice::ClosedBodyReciprocalGalerkin
                }
                ExteriorBackendPreference::ClosedBodyBemGeometryPolicy => {
                    ExteriorBackendChoice::ClosedBodyBemGeometryPolicy
                }
                ExteriorBackendPreference::ClosedBodyBemBurtonMiller => {
                    ExteriorBackendChoice::ClosedBodyBemBurtonMiller
                }
                _ => {
                    return Err(ExteriorObserverError::Invalid {
                        what: "requested backend is incompatible with ClosedBody surface",
                    });
                }
            };

            let mut h = DomainHasher::new("fs-bem.ext.geom.closed.v1");
            h.update(&(np as u64).to_le_bytes());
            for j in 0..np {
                for v in surface.centroids()[j]
                    .into_iter()
                    .chain(surface.normals()[j])
                    .chain([surface.areas()[j]])
                {
                    h.update(&canonical_f64_bits(v).to_le_bytes());
                }
                if let Some(tris) = surface.triangles() {
                    for v in tris[j].into_iter().flatten() {
                        h.update(&canonical_f64_bits(v).to_le_bytes());
                    }
                }
            }
            h.update(&(mode_shapes.len() as u64).to_le_bytes());
            for shape in *mode_shapes {
                for &v in shape {
                    h.update(&canonical_f64_bits(v).to_le_bytes());
                }
            }
            Ok((backend, mode_shapes.len(), char_r, h.finalize()))
        }
    }
}

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn compute_frequency_operators(
    surface: &ExteriorSurfaceSpec<'_>,
    backend: ExteriorBackendChoice,
    medium: Medium,
    omegas_rad_s: &[f64],
    listeners: &ListenerSet,
    geometry_fingerprint: ContentHash,
    max_matrix_entries: usize,
    cancelled: &mut impl FnMut() -> bool,
) -> Result<(Vec<Vec<C64>>, Vec<Vec<C64>>, f64, f64), ExteriorObserverError> {
    let nr = listeners.points.len();
    match (surface, backend) {
        (
            ExteriorSurfaceSpec::AnalyticSphere { radius_m, modes },
            ExteriorBackendChoice::AnalyticSpherical,
        ) => {
            for pt in &listeners.points {
                if norm3(pt.position_m) <= *radius_m {
                    return Err(ExteriorObserverError::Invalid {
                        what: "listener point lies on or inside analytic sphere",
                    });
                }
            }
            let p = modes.len();
            let mut z_rows = Vec::with_capacity(omegas_rad_s.len());
            let mut h_rows = Vec::with_capacity(omegas_rad_s.len());
            let mut min_res_eig = f64::INFINITY;
            for &w in omegas_rad_s {
                if cancelled() {
                    return Err(ExteriorObserverError::Cancelled);
                }
                let mut z = vec![C64::ZERO; p * p];
                for a in 0..p {
                    for b in a..p {
                        let val = analytic_sphere_pair_impedance(*radius_m, modes[a], modes[b], w, medium);
                        z[a * p + b] = val;
                        z[b * p + a] = val;
                    }
                }
                min_res_eig = min_res_eig.min(min_real_sym_eigenvalue(&z, p));
                z_rows.push(z);

                let mut h = vec![C64::ZERO; nr * p];
                for (r_idx, pt) in listeners.points.iter().enumerate() {
                    for (m_idx, &mode) in modes.iter().enumerate() {
                        h[r_idx * p + m_idx] = match mode {
                            AnalyticSphereMode::Monopole => {
                                analytic_pulsating_sphere_transfer(*radius_m, pt.position_m, w, medium)
                            }
                            AnalyticSphereMode::Dipole { axis } => {
                                analytic_oscillating_sphere_transfer(
                                    *radius_m,
                                    axis,
                                    pt.position_m,
                                    w,
                                    medium,
                                )
                            }
                        };
                    }
                }
                h_rows.push(h);
            }
            Ok((z_rows, h_rows, 0.0, min_res_eig))
        }
        (
            ExteriorSurfaceSpec::PlanarBaffled { samples },
            ExteriorBackendChoice::PlanarBaffledRayleigh,
        ) => {
            for pt in &listeners.points {
                if pt.position_m[2] <= 0.0 {
                    return Err(ExteriorObserverError::Invalid {
                        what: "planar baffled listener must lie in radiating half-space z > 0",
                    });
                }
            }
            let bake = modal_radiation_loading(
                SurfaceModeTraces::PlanarBaffled { samples },
                LoadingRoute::PlanarBaffledRayleigh,
                omegas_rad_s,
                medium,
                geometry_fingerprint,
                max_matrix_entries,
                &mut *cancelled,
            )?;
            let p = bake.modes();
            let mut z_rows = Vec::with_capacity(bake.rows().len());
            let mut h_rows = Vec::with_capacity(bake.rows().len());
            let mut max_recip = 0.0_f64;
            let mut min_res = f64::INFINITY;
            for row in bake.rows() {
                max_recip = max_recip.max(row.reciprocity_relative_defect());
                min_res = min_res.min(row.minimum_resistance_eigenvalue());
                z_rows.push(row.impedance().to_vec());

                // Exact Rayleigh first integral into baffled half-space z > 0:
                // p(x) = (-i omega rho / (2 pi)) * sum_j (exp(i k R_j) / R_j) * v_{m,j} * A_j.
                let k = row.omega() / medium.sound_speed;
                let pref = C64::new(0.0, -row.omega() * medium.density / TAU);
                let mut h = vec![C64::ZERO; nr * p];
                for (r_idx, pt) in listeners.points.iter().enumerate() {
                    for s in *samples {
                        let dx = pt.position_m[0] - s.position_m[0];
                        let dy = pt.position_m[1] - s.position_m[1];
                        let dz = pt.position_m[2];
                        let dist = (dx * dx + dy * dy + dz * dz).sqrt();
                        let (sn, cs) = det::sin_cos(k * dist);
                        let kernel = pref * C64::new(cs, sn).scale(s.area_m2 / dist);
                        for (m_idx, &vm) in s.mode_shape.iter().enumerate() {
                            h[r_idx * p + m_idx] = h[r_idx * p + m_idx] + kernel.scale(vm);
                        }
                    }
                }
                h_rows.push(h);
            }
            Ok((z_rows, h_rows, max_recip, min_res))
        }
        (
            ExteriorSurfaceSpec::ClosedBody {
                surface,
                mode_shapes,
                reciprocal_budget,
            },
            ExteriorBackendChoice::ClosedBodyReciprocalGalerkin,
        ) => {
            let budget = reciprocal_budget.unwrap_or(reciprocal_radiation::Budget {
                maximum_unknowns: reciprocal_radiation::MAX_RECIPROCAL_UNKNOWNS,
                maximum_cache_bytes: 256 * 1024 * 1024,
                maximum_work: 500_000_000,
                angular_refinement: 1,
            });
            let rec_bake = modal_radiation_loading_reciprocal(
                surface,
                mode_shapes,
                omegas_rad_s,
                medium,
                budget,
                geometry_fingerprint,
                max_matrix_entries,
                None,
                &mut *cancelled,
            )?;
            let mut z_rows = Vec::with_capacity(rec_bake.loading.rows().len());
            let mut max_recip = 0.0_f64;
            let mut min_res = f64::INFINITY;
            for row in rec_bake.loading.rows() {
                max_recip = max_recip.max(row.reciprocity_relative_defect());
                min_res = min_res.min(row.minimum_resistance_eigenvalue());
                z_rows.push(row.impedance().to_vec());
            }
            // Compute receiver transfers via Helmholtz exterior Green representation
            // on the exact same surface and mode shapes (skipped cleanly if 0 listeners).
            let h_rows = compute_closed_body_receiver_transfers(
                surface,
                mode_shapes,
                omegas_rad_s,
                medium,
                listeners,
                Formulation::BurtonMiller,
                cancelled,
            )?;
            Ok((z_rows, h_rows, max_recip, min_res))
        }
        (
            ExteriorSurfaceSpec::ClosedBody {
                surface,
                mode_shapes,
                ..
            },
            ExteriorBackendChoice::ClosedBodyBemGeometryPolicy
            | ExteriorBackendChoice::ClosedBodyBemBurtonMiller,
        ) => {
            let route = match backend {
                ExteriorBackendChoice::ClosedBodyBemGeometryPolicy => {
                    LoadingRoute::ClosedBodyGeometryPolicy
                }
                ExteriorBackendChoice::ClosedBodyBemBurtonMiller => {
                    LoadingRoute::ClosedBodyBem(Formulation::BurtonMiller)
                }
                _ => unreachable!(),
            };
            let bake = modal_radiation_loading(
                SurfaceModeTraces::ClosedBody {
                    surface,
                    shapes: mode_shapes,
                },
                route,
                omegas_rad_s,
                medium,
                geometry_fingerprint,
                max_matrix_entries,
                &mut *cancelled,
            )?;
            let mut z_rows = Vec::with_capacity(bake.rows().len());
            let mut max_recip = 0.0_f64;
            let mut min_res = f64::INFINITY;
            for row in bake.rows() {
                max_recip = max_recip.max(row.reciprocity_relative_defect());
                min_res = min_res.min(row.minimum_resistance_eigenvalue());
                z_rows.push(row.impedance().to_vec());
            }
            let h_rows = compute_closed_body_receiver_transfers(
                surface,
                mode_shapes,
                omegas_rad_s,
                medium,
                listeners,
                Formulation::BurtonMiller,
                cancelled,
            )?;
            Ok((z_rows, h_rows, max_recip, min_res))
        }
        _ => Err(ExteriorObserverError::Invalid {
            what: "mismatched surface spec and backend choice",
        }),
    }
}

fn compute_closed_body_receiver_transfers(
    surface: &SpherePanels,
    mode_shapes: &[Vec<f64>],
    omegas_rad_s: &[f64],
    medium: Medium,
    listeners: &ListenerSet,
    formulation: Formulation,
    cancelled: &mut impl FnMut() -> bool,
) -> Result<Vec<Vec<C64>>, ExteriorObserverError> {
    let nr = listeners.points.len();
    let p = mode_shapes.len();
    if nr == 0 {
        return Ok(vec![Vec::new(); omegas_rad_s.len()]);
    }
    let pts: Vec<[f64; 3]> = listeners.points.iter().map(|pt| pt.position_m).collect();
    let complex_modes: Vec<Vec<C64>> = mode_shapes
        .iter()
        .map(|s| s.iter().map(|&v| C64::from_re(v)).collect())
        .collect();
    let refs: Vec<&[C64]> = complex_modes.iter().map(Vec::as_slice).collect();
    let mut h_rows = Vec::with_capacity(omegas_rad_s.len());
    for &w in omegas_rad_s {
        if cancelled() {
            return Err(ExteriorObserverError::Cancelled);
        }
        let k = w / medium.sound_speed;
        let sols = solve_radiation_batch(surface, k, medium, &refs, formulation)?;
        let mut h = vec![C64::ZERO; nr * p];
        for (m_idx, sol) in sols.iter().enumerate() {
            let pressures = exterior_pressure_at_points_integrated(surface, sol, medium, &pts)?;
            for (r_idx, &pr) in pressures.iter().enumerate() {
                h[r_idx * p + m_idx] = pr;
            }
        }
        h_rows.push(h);
    }
    Ok(h_rows)
}

fn analytic_sphere_pair_impedance(
    radius_m: f64,
    a: AnalyticSphereMode,
    b: AnalyticSphereMode,
    omega_rad_s: f64,
    medium: Medium,
) -> C64 {
    match (a, b) {
        (AnalyticSphereMode::Monopole, AnalyticSphereMode::Monopole) => {
            analytic_pulsating_sphere_impedance(radius_m, omega_rad_s, medium)
        }
        (
            AnalyticSphereMode::Dipole { axis: ax_a },
            AnalyticSphereMode::Dipole { axis: ax_b },
        ) => {
            let na = norm3(ax_a);
            let nb = norm3(ax_b);
            let cos_angle =
                (ax_a[0] * ax_b[0] + ax_a[1] * ax_b[1] + ax_a[2] * ax_b[2]) / (na * nb);
            analytic_oscillating_sphere_impedance(radius_m, omega_rad_s, medium).scale(cos_angle)
        }
        // Spherical harmonics l = 0 and l = 1 are strictly orthogonal on S^2.
        _ => C64::ZERO,
    }
}

/// Synthesize exact KYP storage `P > 0` and dissipation `K(P) >= 0` for a
/// continuous-time passive state-space impedance `(A, B, C, D)` via Kleinman-Newton
/// on the Positive-Real Algebraic Riccati Equation, backed by Cayley-Smith
/// continuous Lyapunov solves.
fn synthesize_kyp_certificate(
    ss: &MimoStateSpace,
) -> Result<KypStorageCertificate, ExteriorObserverError> {
    let n = ss.n;
    let p = ss.ports;
    let r0 = sym_plus_transpose(&ss.d, p);
    let r0_chol = cholesky(&r0, p).map_err(|_| ExteriorObserverError::NonPassiveLoad {
        detail: "direct term D + D^T is not strictly positive definite for KYP synthesis".into(),
    })?;
    let r0_inv = invert_from_chol(&r0_chol, p);

    // F = A - B R0^{-1} C, G = B R0^{-1} B^T, Q = C^T R0^{-1} C.
    let br0 = mat_mul(&ss.b, n, p, &r0_inv, p); // n x p
    let br0_c = mat_mul(&br0, n, p, &ss.c, n); // n x n
    let f_mat: Vec<f64> = ss.a.iter().zip(&br0_c).map(|(a, b)| a - b).collect();
    let g_mat = symmetrize_copy(&mat_mul_bt(&br0, n, p, &ss.b, n), n);
    let r0_c = mat_mul(&r0_inv, p, p, &ss.c, n); // p x n
    let q_mat = symmetrize_copy(&mat_at_mul(&ss.c, p, n, &r0_c, n), n);

    // Kleinman-Newton iteration on R(P) = F^T P + P F + P G P + Q = 0:
    // (F + G P_k)^T P_{k+1} + P_{k+1} (F + G P_k) = -(Q - P_k G P_k).
    // Up to 80 iterations ensures even boundary-PR double roots (e.g. Z(0) = 0
    // for acoustic spheres) converge to full machine precision.
    let mut p_mat = vec![0.0; n * n];
    let q_norm = frob_f64(&q_mat).max(1.0e-30);
    for _iter in 0..80 {
        let gp = mat_mul(&g_mat, n, n, &p_mat, n);
        let f_k: Vec<f64> = f_mat.iter().zip(&gp).map(|(a, b)| a + b).collect();
        let pgp = symmetrize_copy(&mat_mul(&p_mat, n, n, &gp, n), n);
        let rhs: Vec<f64> = q_mat.iter().zip(&pgp).map(|(a, b)| a - b).collect();
        let p_next = match solve_continuous_lyapunov(&f_k, &rhs, n) {
            Ok(mat) => symmetrize_copy(&mat, n),
            Err(_) => break,
        };
        let diff = frob_diff(&p_next, &p_mat);
        p_mat = p_next;
        let res = pr_are_residual(&f_mat, &g_mat, &q_mat, &p_mat, n);
        if res <= 1.0e-13 * q_norm || diff <= 1.0e-15 * frob_f64(&p_mat).max(1.0) {
            break;
        }
    }

    certify_storage(ss, p_mat)
}

fn certify_storage(
    ss: &MimoStateSpace,
    mut p_mat: Vec<f64>,
) -> Result<KypStorageCertificate, ExteriorObserverError> {
    let n = ss.n;
    let p = ss.ports;
    // Verify P >= 0 (symmetric positive semidefinite; shared-pole MIMO realizations
    // with orthogonal ports legitimately have zero storage on unobservable states).
    let (p_eigs, p_vecs) = jacobi_eigh(&p_mat, n);
    let p_norm = frob_f64(&p_mat).max(1.0e-30);
    let min_storage_eig = p_eigs[0];
    if !(min_storage_eig.is_finite() && min_storage_eig >= -KYP_PSD_TOL * p_norm) {
        return Err(ExteriorObserverError::NonPassiveLoad {
            detail: format!(
                "KYP storage P is not PSD (min eig = {min_storage_eig:.3e}, norm = {p_norm:.3e})"
            ),
        });
    }
    // Project out sub-tolerance numerical negative noise on unobservable zero modes so H(x) >= 0 always.
    if min_storage_eig < 0.0 {
        let mut p_proj = vec![0.0; n * n];
        for k in 0..n {
            let lam = p_eigs[k].max(0.0);
            if lam == 0.0 {
                continue;
            }
            for i in 0..n {
                let vik = p_vecs[i * n + k];
                for j in i..n {
                    let v = lam * vik * p_vecs[j * n + k];
                    p_proj[i * n + j] += v;
                    if i != j {
                        p_proj[j * n + i] += v;
                    }
                }
            }
        }
        p_mat = p_proj;
    }
    let min_storage_eig = min_storage_eig.max(0.0);

    // Assemble symmetric KYP dissipation matrix K(P) = [-(A^T P + P A), C^T - P B; C - B^T P, D + D^T].
    let pa = mat_mul(&p_mat, n, n, &ss.a, n);
    let pb = mat_mul(&p_mat, n, n, &ss.b, p);
    let np = n + p;
    let mut k_mat = vec![0.0; np * np];
    for i in 0..n {
        for j in 0..n {
            k_mat[i * np + j] = -(pa[i * n + j] + pa[j * n + i]);
        }
        for j in 0..p {
            let val = ss.c[j * n + i] - pb[i * p + j];
            k_mat[i * np + (n + j)] = val;
            k_mat[(n + j) * np + i] = val;
        }
    }
    for i in 0..p {
        for j in 0..p {
            k_mat[(n + i) * np + (n + j)] = ss.d[i * p + j] + ss.d[j * p + i];
        }
    }
    let k_mat = symmetrize_copy(&k_mat, np);
    let (k_eigs, _) = jacobi_eigh(&k_mat, np);
    let k_norm = frob_f64(&k_mat).max(1.0e-30);
    let min_dissipation_rel_eig = k_eigs[0] / k_norm;
    if !(min_dissipation_rel_eig.is_finite() && min_dissipation_rel_eig >= -KYP_PSD_TOL) {
        return Err(ExteriorObserverError::NonPassiveLoad {
            detail: format!(
                "KYP dissipation block K(P) failed PSD certification (rel min eig = {min_dissipation_rel_eig:.3e})"
            ),
        });
    }

    Ok(KypStorageCertificate {
        state_dim: n,
        port_dim: p,
        storage_p: p_mat,
        dissipation_k: k_mat,
        min_storage_eig,
        min_dissipation_rel_eig,
    })
}

/// Solve continuous Lyapunov equation `F^T X + X F = -Y` for Hurwitz `F` (`n x n`).
///
/// For `n <= 28`, solves the exact symmetric Kronecker system of order `m = n(n+1)/2 <= 406`
/// directly via partial-pivoting LU so boundary-PR near-zero eigenvalues suffer zero
/// iterative stalling; for larger `n`, uses exact Cayley transform + Smith doubling.
fn solve_continuous_lyapunov(
    f_mat: &[f64],
    y_mat: &[f64],
    n: usize,
) -> Result<Vec<f64>, ExteriorObserverError> {
    if n <= 28 {
        return solve_lyapunov_symmetric_kronecker(f_mat, y_mat, n);
    }
    let alpha = (frob_f64(f_mat) / (n as f64).sqrt()).max(1.0e-12);
    // Form F - alpha I and F + alpha I.
    let mut f_minus = f_mat.to_vec();
    let mut f_plus = f_mat.to_vec();
    for i in 0..n {
        f_minus[i * n + i] -= alpha;
        f_plus[i * n + i] += alpha;
    }
    let lu_fm = lu(&f_minus, n).map_err(|_| ExteriorObserverError::Factor {
        what: "singular (F - alpha I) in Cayley-Smith Lyapunov solver",
    })?;
    // Cayley matrix C = (F - alpha I)^{-1} (F + alpha I).
    let mut c_mat = vec![0.0; n * n];
    let mut col_buf = vec![0.0; n];
    for col in 0..n {
        for row in 0..n {
            col_buf[row] = f_plus[row * n + col];
        }
        lu_fm.solve(&mut col_buf);
        for row in 0..n {
            c_mat[row * n + col] = col_buf[row];
        }
    }
    // Q_d = 2 alpha (F - alpha I)^{-T} Y (F - alpha I)^{-1}.
    // First compute W = Y (F - alpha I)^{-1} by solving (F - alpha I)^T w_row = y_row.
    let mut w_mat = vec![0.0; n * n];
    for row in 0..n {
        col_buf.copy_from_slice(&y_mat[row * n..(row + 1) * n]);
        lu_fm.solve_transpose(&mut col_buf);
        w_mat[row * n..(row + 1) * n].copy_from_slice(&col_buf);
    }
    // Then Q_d = 2 alpha (F - alpha I)^{-T} W.
    let mut x_mat = vec![0.0; n * n];
    for col in 0..n {
        for row in 0..n {
            col_buf[row] = w_mat[row * n + col];
        }
        lu_fm.solve_transpose(&mut col_buf);
        for row in 0..n {
            x_mat[row * n + col] = 2.0 * alpha * col_buf[row];
        }
    }
    x_mat = symmetrize_copy(&x_mat, n);

    // Smith doubling: X_{k+1} = X_k + M_k^T X_k M_k, M_{k+1} = M_k^2.
    let mut m_mat = c_mat;
    for _ in 0..40 {
        let xm = mat_mul(&x_mat, n, n, &m_mat, n);
        let mt_xm = mat_at_mul(&m_mat, n, n, &xm, n);
        let mut step_norm = 0.0_f64;
        for (x, &dx) in x_mat.iter_mut().zip(&mt_xm) {
            *x += dx;
            step_norm = dx.mul_add(dx, step_norm);
        }
        x_mat = symmetrize_copy(&x_mat, n);
        if !step_norm.is_finite() {
            return Err(ExteriorObserverError::NonFinite {
                what: "Lyapunov Smith doubling",
            });
        }
        let m_next = mat_mul(&m_mat, n, n, &m_mat, n);
        let m_norm = frob_f64(&m_next);
        m_mat = m_next;
        if m_norm < 1.0e-14 || step_norm.sqrt() <= 1.0e-15 * frob_f64(&x_mat).max(1.0) {
            return Ok(x_mat);
        }
    }
    Ok(x_mat)
}

/// Exact direct solve of symmetric continuous Lyapunov `F^T X + X F = -Y`
/// over the `m = n(n+1)/2` upper-triangular unknowns of `X = X^T`.
fn solve_lyapunov_symmetric_kronecker(
    f_mat: &[f64],
    y_mat: &[f64],
    n: usize,
) -> Result<Vec<f64>, ExteriorObserverError> {
    let mut pairs = Vec::with_capacity(n * (n + 1) / 2);
    let mut idx_map = vec![0usize; n * n];
    for i in 0..n {
        for j in i..n {
            let idx = pairs.len();
            pairs.push((i, j));
            idx_map[i * n + j] = idx;
            idx_map[j * n + i] = idx;
        }
    }
    let m = pairs.len();
    let mut sys = vec![0.0_f64; m * m];
    let mut rhs = vec![0.0_f64; m];
    // Row (i, j) represents (F^T X + X F)_{i,j} = sum_k (F_{k,i} X_{k,j} + X_{i,k} F_{k,j}) = -Y_{i,j}.
    for (row, &(i, j)) in pairs.iter().enumerate() {
        rhs[row] = -0.5 * (y_mat[i * n + j] + y_mat[j * n + i]);
        for k in 0..n {
            let col_kj = idx_map[k * n + j];
            sys[row * m + col_kj] += f_mat[k * n + i];
            let col_ik = idx_map[i * n + k];
            sys[row * m + col_ik] += f_mat[k * n + j];
        }
    }
    let factor = lu(&sys, m).map_err(|_| ExteriorObserverError::Factor {
        what: "singular symmetric Kronecker Lyapunov operator",
    })?;
    factor.solve(&mut rhs);
    if rhs.iter().any(|v| !v.is_finite()) {
        return Err(ExteriorObserverError::NonFinite {
            what: "symmetric Kronecker Lyapunov solution",
        });
    }
    let mut x = vec![0.0; n * n];
    for (idx, &(i, j)) in pairs.iter().enumerate() {
        let v = rhs[idx];
        x[i * n + j] = v;
        x[j * n + i] = v;
    }
    Ok(x)
}

fn pr_are_residual(f: &[f64], g: &[f64], q: &[f64], p: &[f64], n: usize) -> f64 {
    let pf = mat_mul(p, n, n, f, n);
    let gp = mat_mul(g, n, n, p, n);
    let pgp = mat_mul(p, n, n, &gp, n);
    let mut acc = 0.0_f64;
    for i in 0..n {
        for j in 0..n {
            let r = pf[i * n + j] + pf[j * n + i] + pgp[i * n + j] + q[i * n + j];
            acc = r.mul_add(r, acc);
        }
    }
    acc.sqrt()
}

fn measure_rational_vs_sampled(
    model: &MimoModel,
    omegas_rad_s: &[f64],
    sampled_e_minus_iwt: &[Vec<C64>],
) -> (f64, f64) {
    let mut max_rel = 0.0_f64;
    let mut sum_sq = 0.0_f64;
    for (&w, z_bem) in omegas_rad_s.iter().zip(sampled_e_minus_iwt) {
        let z_fit_laplace = model.eval_iw(w);
        let mut diff_sq = 0.0_f64;
        let mut ref_sq = 0.0_f64;
        for (a_lap, b_bem) in z_fit_laplace.iter().zip(z_bem) {
            // Conjugate Laplace evaluation back to e^{-i omega t} for direct comparison.
            let d = a_lap.conj() - *b_bem;
            diff_sq += d.re * d.re + d.im * d.im;
            ref_sq += b_bem.re * b_bem.re + b_bem.im * b_bem.im;
        }
        let rel = if ref_sq > 0.0 {
            (diff_sq / ref_sq).sqrt()
        } else {
            diff_sq.sqrt()
        };
        max_rel = max_rel.max(rel);
        sum_sq += rel * rel;
    }
    (max_rel, (sum_sq / (omegas_rad_s.len() as f64)).sqrt())
}

fn min_real_sym_eigenvalue(z: &[C64], n: usize) -> f64 {
    let mut r = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..n {
            r[i * n + j] = 0.5 * (z[i * n + j].re + z[j * n + i].re);
        }
    }
    let (eigs, _) = jacobi_eigh(&r, n);
    eigs[0]
}

/// Fit a reciprocal passive shared-pole MIMO model up to `order`, certify/repair passivity,
/// and synthesize its exact KYP storage certificate.
///
/// Tries `InverseMagnitude` weighting first; if passivity repair was needed or max relative
/// error exceeds 5%, also checks `Uniform` weighting at the same order. If passivity repair
/// severely distorts an over-parameterized fit (`max_rel_err > 0.15`), steps down through
/// lower orders `order - 1 ..= 1` and returns the certified passive realization with the
/// smallest max relative impedance error (never exceeding the requested `order`).
fn fit_best_passive_mimo_load(
    omegas_rad_s: &[f64],
    laplace_data: &[Vec<C64>],
    sampled_e_minus_iwt: &[Vec<C64>],
    port_count: usize,
    order: usize,
    iterations: usize,
) -> Result<(ExteriorLoadRealization, usize, f64, f64), ExteriorObserverError> {
    let band = (omegas_rad_s[0], omegas_rad_s[omegas_rad_s.len() - 1]);
    let try_one = |ord: usize,
                   weights: WeightPreset|
     -> Result<(ExteriorLoadRealization, usize, f64, f64), ExteriorObserverError> {
        let fit_opts = FitOptions {
            order: ord,
            iterations,
            fit_d: true,
            fit_e: false,
            weights,
        };
        let (raw_model, _) =
            mimo_vector_fit(omegas_rad_s, laplace_data, port_count, &fit_opts, true)?;
        let initial_passivity = check_mimo_passivity(&raw_model, band)?;
        let (passive_model, repair_rounds) = if initial_passivity.passive {
            (raw_model, 0usize)
        } else {
            let (repaired, rep) = repair_mimo_passivity(&raw_model, band)?;
            (repaired, rep.rounds)
        };
        let load = ExteriorLoadRealization::from_passive_model(passive_model, band)?;
        let (max_err, rms_err) =
            measure_rational_vs_sampled(&load.model, omegas_rad_s, sampled_e_minus_iwt);
        Ok((load, repair_rounds, max_err, rms_err))
    };
    let best_at_order = |ord: usize| -> Result<(ExteriorLoadRealization, usize, f64, f64), ExteriorObserverError> {
        let inv_res = try_one(ord, WeightPreset::InverseMagnitude);
        let need_uniform = match &inv_res {
            Ok((_, rounds, max_err, _)) => *rounds > 0 || *max_err > 0.05,
            Err(_) => true,
        };
        if !need_uniform {
            return inv_res;
        }
        let uni_res = try_one(ord, WeightPreset::Uniform);
        match (inv_res, uni_res) {
            (Ok(a), Ok(b)) => Ok(if a.2 <= b.2 { a } else { b }),
            (Ok(a), Err(_)) => Ok(a),
            (Err(_), Ok(b)) => Ok(b),
            (Err(e), Err(_)) => Err(e),
        }
    };

    let mut best = best_at_order(order);
    let overfit_distorted = match &best {
        Ok((_, _, max_err, _)) => *max_err > 0.15,
        Err(_) => true,
    };
    if overfit_distorted && order > 1 {
        for lower in (1..order).rev() {
            if let Ok(cand) = best_at_order(lower) {
                let better = match &best {
                    Ok(cur) => cand.2 < cur.2,
                    Err(_) => true,
                };
                if better {
                    let done = cand.2 <= 0.02;
                    best = Ok(cand);
                    if done {
                        break;
                    }
                }
            }
        }
    }
    best
}

fn canonical_f64_bits(v: f64) -> u64 {
    if v == 0.0 {
        0.0_f64.to_bits()
    } else {
        v.to_bits()
    }
}

fn hash_medium(medium: Medium) -> ContentHash {
    let mut h = DomainHasher::new("fs-bem.ext.medium.v1");
    h.update(&canonical_f64_bits(medium.density).to_le_bytes());
    h.update(&canonical_f64_bits(medium.sound_speed).to_le_bytes());
    h.finalize()
}

fn hash_f64_slice(domain: &str, values: &[f64]) -> ContentHash {
    let mut h = DomainHasher::new(domain);
    h.update(&(values.len() as u64).to_le_bytes());
    for &v in values {
        h.update(&canonical_f64_bits(v).to_le_bytes());
    }
    h.finalize()
}

fn hash_listeners(listeners: &ListenerSet) -> ContentHash {
    let mut h = DomainHasher::new("fs-bem.ext.listeners.v1");
    h.update(&(listeners.points.len() as u64).to_le_bytes());
    for pt in &listeners.points {
        h.update(&(pt.id.len() as u64).to_le_bytes());
        h.update(pt.id.as_bytes());
        for c in pt.position_m {
            h.update(&canonical_f64_bits(c).to_le_bytes());
        }
    }
    h.finalize()
}

fn hash_options(options: ExteriorObserverOptions, quadrature_refinement: u32) -> ContentHash {
    let mut h = DomainHasher::new("fs-bem.ext.options.v1");
    h.update(&(options.fit_order as u64).to_le_bytes());
    h.update(&(options.fit_iterations as u64).to_le_bytes());
    h.update(&u64::from(quadrature_refinement).to_le_bytes());
    h.finalize()
}

fn norm3(v: [f64; 3]) -> f64 {
    (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn frob_f64(a: &[f64]) -> f64 {
    a.iter().map(|v| v * v).sum::<f64>().sqrt()
}

fn frob_diff(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y) * (x - y))
        .sum::<f64>()
        .sqrt()
}

fn frob_c64(a: &[C64]) -> f64 {
    a.iter()
        .map(|z| z.re * z.re + z.im * z.im)
        .sum::<f64>()
        .sqrt()
}

fn sym_plus_transpose(a: &[f64], n: usize) -> Vec<f64> {
    let mut out = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..n {
            out[i * n + j] = a[i * n + j] + a[j * n + i];
        }
    }
    out
}

fn symmetrize_copy(a: &[f64], n: usize) -> Vec<f64> {
    let mut out = vec![0.0; n * n];
    for i in 0..n {
        for j in i..n {
            let v = 0.5 * (a[i * n + j] + a[j * n + i]);
            out[i * n + j] = v;
            out[j * n + i] = v;
        }
    }
    out
}

fn invert_from_chol(chol: &fs_la::factor::Cholesky, n: usize) -> Vec<f64> {
    let mut inv = vec![0.0; n * n];
    let mut rhs = vec![0.0; n];
    for col in 0..n {
        rhs.fill(0.0);
        rhs[col] = 1.0;
        chol.solve(&mut rhs);
        for row in 0..n {
            inv[row * n + col] = rhs[row];
        }
    }
    symmetrize_copy(&inv, n)
}

fn mat_vec(a: &[f64], nrows: usize, ncols: usize, x: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0; nrows];
    for i in 0..nrows {
        let mut acc = 0.0;
        for j in 0..ncols {
            acc = a[i * ncols + j].mul_add(x[j], acc);
        }
        out[i] = acc;
    }
    out
}

fn mat_mul(a: &[f64], m: usize, k: usize, b: &[f64], n: usize) -> Vec<f64> {
    let mut out = vec![0.0; m * n];
    for i in 0..m {
        for j in 0..n {
            let mut acc = 0.0;
            for p in 0..k {
                acc = a[i * k + p].mul_add(b[p * n + j], acc);
            }
            out[i * n + j] = acc;
        }
    }
    out
}

fn mat_mul_bt(a: &[f64], m: usize, k: usize, b: &[f64], n: usize) -> Vec<f64> {
    let mut out = vec![0.0; m * n];
    for i in 0..m {
        for j in 0..n {
            let mut acc = 0.0;
            for p in 0..k {
                acc = a[i * k + p].mul_add(b[j * k + p], acc);
            }
            out[i * n + j] = acc;
        }
    }
    out
}

fn mat_at_mul(a: &[f64], k: usize, m: usize, b: &[f64], n: usize) -> Vec<f64> {
    let mut out = vec![0.0; m * n];
    for i in 0..m {
        for j in 0..n {
            let mut acc = 0.0;
            for p in 0..k {
                acc = a[p * m + i].mul_add(b[p * n + j], acc);
            }
            out[i * n + j] = acc;
        }
    }
    out
}

fn put_u64(buf: &mut Vec<u8>, v: u64) {
    buf.extend_from_slice(&v.to_le_bytes());
}

fn put_f64(buf: &mut Vec<u8>, v: f64) {
    buf.extend_from_slice(&v.to_bits().to_le_bytes());
}

fn put_str(buf: &mut Vec<u8>, s: &str) {
    put_u64(buf, s.len() as u64);
    buf.extend_from_slice(s.as_bytes());
}

struct ByteCursor<'a> {
    data: &'a [u8],
}

impl<'a> ByteCursor<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data }
    }

    fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    fn take_slice(&mut self, len: usize) -> Option<&'a [u8]> {
        if self.data.len() < len {
            return None;
        }
        let (head, tail) = self.data.split_at(len);
        self.data = tail;
        Some(head)
    }

    fn take_u8(&mut self) -> Option<u8> {
        Some(self.take_slice(1)?[0])
    }

    fn take_u64(&mut self) -> Option<u64> {
        let arr: [u8; 8] = self.take_slice(8)?.try_into().ok()?;
        Some(u64::from_le_bytes(arr))
    }

    fn take_f64(&mut self) -> Option<f64> {
        Some(f64::from_bits(self.take_u64()?))
    }

    fn take_32(&mut self) -> Option<[u8; 32]> {
        self.take_slice(32)?.try_into().ok()
    }

    fn take_str(&mut self) -> Option<String> {
        let len = usize::try_from(self.take_u64()?).ok()?;
        let bytes = self.take_slice(len)?;
        std::str::from_utf8(bytes).ok().map(str::to_owned)
    }
}
