//! fs-contact — capability-routed body-to-body contact (bead tqag,
//! Stage 1 / increment 1).
//!
//! Layer: L3. Blocker B3's opening move: bodies are geometry bound to
//! CERTIFIED motion ([`fs_motion::CertifiedMotorTube`]), the broad
//! phase prunes with conservative spacetime supports (an AABB
//! containing the body's image over the WHOLE query window — no
//! sampled instants, no tunneling through the gaps between samples),
//! and the narrow phase is capability-routed: a pairing either
//! carries the query theorem it needs (convex support maps, exact
//! SDFs) or REFUSES with a typed error naming the missing capability.
//! Candidate management runs under an explicit budget (program risk
//! #2): exhaustion returns the unresolved pairs, never a truncated
//! set presented as complete.
//!
//! Increment boundary (recorded in CONTRACT no-claims): certified CCD
//! (feature-pair conservative advancement over tubes — deliberately
//! NOT a simple-root guard on a global separation function),
//! EPA-class penetration certificates, Rep Router error inflation,
//! and the tube-source-agnostic trajectory interface land in later
//! increments of this bead's staging plan.

use fs_exec::Cx;
use fs_geom::Aabb;
use fs_ivl::Interval;
use fs_motion::{CertifiedMotorTube, MotionError};
use fs_query::{ConvexSeparation, ConvexSupportMap, QueryError, convex_separation};

/// Analytic constant-acceleration contact timing for scalar plane gaps.
pub mod ballistic;
/// Metric-carried compliant deformable contact and lagged Coulomb friction (K6).
pub mod flex_passive_contact;
/// Source-backed liquid bridge forces, surface work and explicit topology rules.
pub mod capillary_bridge;
/// Shared conservative spatial sweep with explicit work budgets.
pub mod broad_phase;
/// Canonical symmetric narrowphase pair dispatcher unifying `primitives`,
/// `multiccd`, `heightfield` (incl. `ConvexHull`), and `sdf`.
pub mod dispatch;
/// Planar impulse/contact dynamics for lever escapements over `fs-contact` and `fs-tribo`.
pub mod escapement;
/// Penetration-spring + plastic-sink + regularized Coulomb skid/terrain contact.
pub mod skid;
/// Solver-independent finite-patch normal laws and their generic port embedding.
pub mod normal_patch;
/// Interval-certified continuous speed bounds for Hermite/SLERP rigid-body pose arcs.
pub mod pose_bounds;
/// Symmetric analytic primitive narrowphase (plane, sphere, capsule, ellipsoid,
/// cylinder, box) over the shared `fs-query` primitive kernels.
pub mod primitives;
/// Unified `condim` 1/3/4/6 primal proximal contact solver (associated cone,
/// 3-tier line search, Hager–Zhang CG, opt-in `primalnoslip`; bead `k6d9k.30`).
pub mod primal_proximal;
/// Heightfield terrain narrowphase with internal-edge normal-cone clamping and FPS cap reduction.
pub mod heightfield;
/// Symmetric general-convex narrowphase adapter (shrunk-core GJK/EPA + MultiCCD).
pub mod multiccd;
/// Strict prefix-ordered parallel narrowphase dispatcher (bit-identical across 1..=8 threads).
pub mod parallel_narrowphase;
/// SDF-vs-SDF/primitive (`mjc_SDF`) and mesh-vs-SDF (`mjc_MeshSDF`) narrowphase
/// (bead `frankensim-mujoco-robotics-k6d9k.41`).
pub mod sdf;
/// Opt-in `Estimate`-authority rotating-link speculative rigid-body CCD
/// (bead `frankensim-mujoco-robotics-k6d9k.21`).
pub mod speculative;
/// Analytic continuous contact timing for linearly moving sphere centres.
pub mod swept_sphere;
/// Continuous-time swept moving-solid BVH and analytic exponential-drag
/// Lagrangian particle-solid transport (`frankensim-physika-uplift-root-0vyf4.12`).
pub mod swept_solids;

/// Frictionless single-contact impulse laws with explicit admissibility and work.
pub mod impact;
/// MuJoCo-class contact impedance (`solref` / `solimp` / `diagApprox`), surface
/// material combination (`priority` / `solmix` / `<pair>`), manifold culling,
/// and deterministic constraint-island discovery.
pub mod impedance;

/// Simultaneous normal/Coulomb events with complete contact-space coupling.
pub mod frictional_multicontact;
/// Persistent contact manifold cache, witness migration, and parallel transport.
pub mod manifold_cache;
/// Simultaneous frictionless normal impacts with assembled passivity admission.
pub mod multicontact;

/// Ordered fs-matdb interface-card binding for generic contact consumers.
pub mod interface_binding;
/// Source-bound compliant elastomer pad contact and ordered rubber-interface owners (P12).
pub mod elastomer_contact;
/// Source-bound adhesive bonded-joint shear-lag and DMA harmonic dissipation owners (A03).
pub mod bonded_joint;
/// Sustained contact force laws against original mechanical displacement paths.
pub mod sustained;
/// Davis--Yin 3-operator splitting for statically indeterminate multi-bearing
/// support redistribution (`frankensim-physika-uplift-root-0vyf4.6`).
pub mod support_balance;
/// Solver-facing tangential contact adapters.
pub mod tangential;
/// Post-step leaf-center thin-sheet anti-tunneling sweep, multi-pass concave-corner
/// recovery, and moving-panel static-obstruction casting (`frankensim-physika-uplift-root-0vyf4.5`).
pub mod thin_sheet_recovery;
/// Opt-in `[M]` Moonshot barrier-free Augmented Lagrangian IPC for flexible
/// shells/cloth and circular 1D DER rods (explicit no-claim boundary; bead `k6d9k.39`).
#[cfg(feature = "ipc-al")]
pub mod ipc_al;
/// IPC-family smooth log-barrier contact lane for body-to-body interaction
/// with interval-checked CCD line search, conditional non-intersection
/// certificates, lagged smoothed Coulomb friction, local sensitivity scoping,
/// and explainable lane selection (bead `frankensim-ext-contact-ipc-lane-wmwt`).
pub mod ipc_barrier;

/// Hard bound on bodies per broad-phase call.
pub const MAX_CONTACT_BODIES: usize = broad_phase::MAX_SWEEP_ITEMS;

/// Teaching errors (P10): every refusal names the violated assumption.
#[derive(Debug)]
pub enum ContactError {
    /// A motion enclosure refused (domain, chart transition, budget…).
    Motion(MotionError),
    /// A geometry query refused (capability, evidence, budget…).
    Query(QueryError),
    /// Shared spatial broad-phase admission or range refusal.
    BroadPhase(broad_phase::SweepError),
    /// Too many bodies for the deterministic broad phase.
    TooManyBodies {
        /// Bodies supplied.
        bodies: usize,
        /// Public ceiling.
        max: usize,
    },
    /// A body's body-frame support box is non-finite or inverted.
    InvalidSupport {
        /// The offending body index.
        body: usize,
    },
    /// The query window is empty, inverted, non-finite, or out of required time order.
    InvalidWindow {
        /// Window low endpoint.
        lo: f64,
        /// Window high endpoint.
        hi: f64,
    },
    /// The candidate budget is exhausted. The resolved prefix is
    /// sound but INCOMPLETE; the unresolved pairs are listed so the
    /// caller can split the window or raise the budget — a truncated
    /// set is never presented as the full candidate set.
    CandidateBudgetExhausted {
        /// The caller's cap.
        max_pairs: usize,
        /// Overlapping pairs that no longer fit the budget.
        unresolved: Vec<(usize, usize)>,
    },
    /// The pairing's narrow-phase route needs a capability neither
    /// side declared. Refusal, not guessing, per the routing doctrine.
    MissingCapability {
        /// First body index of the pair.
        body_a: usize,
        /// Second body index of the pair.
        body_b: usize,
        /// The absent capability, by stable name.
        capability: &'static str,
    },
    /// The CCD subdivision budget is exhausted. The partial state is
    /// sound but INCOMPLETE: `pending` windows were never examined and
    /// `possible` windows were confirmed unresolved — neither is a
    /// clear verdict, and the caller must widen the budget, loosen the
    /// tolerance, or split the query window.
    CcdBudgetExhausted {
        /// The caller's cap on examined subwindows.
        max_windows: usize,
        /// Subwindows actually examined before exhaustion.
        examined: usize,
        /// Unexamined subwindows, ascending in time.
        pending: Vec<Interval>,
        /// Sub-tolerance windows already confirmed unresolved.
        possible: Vec<Interval>,
    },
    /// Cancelled mid-scan.
    Cancelled,
}

impl core::fmt::Display for ContactError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            ContactError::Motion(e) => write!(f, "contact motion enclosure refused: {e}"),
            ContactError::Query(e) => write!(f, "contact geometry query refused: {e}"),
            ContactError::BroadPhase(e) => write!(f, "contact spatial broad phase refused: {e}"),
            ContactError::TooManyBodies { bodies, max } => write!(
                f,
                "{bodies} bodies exceed the deterministic {max}-body broad-phase ceiling"
            ),
            ContactError::InvalidSupport { body } => write!(
                f,
                "body {body} has a non-finite or inverted body-frame support box"
            ),
            ContactError::InvalidWindow { lo, hi } => {
                write!(f, "contact window [{lo}, {hi}] must be finite with lo < hi")
            }
            ContactError::CandidateBudgetExhausted {
                max_pairs,
                unresolved,
            } => write!(
                f,
                "candidate budget {max_pairs} exhausted with {} unresolved pairs; split \
                 the window or raise the budget — the resolved prefix is not the full set",
                unresolved.len()
            ),
            ContactError::MissingCapability {
                body_a,
                body_b,
                capability,
            } => write!(
                f,
                "pair ({body_a}, {body_b}) needs the {capability:?} capability that neither \
                 side declares; refusing rather than guessing"
            ),
            ContactError::CcdBudgetExhausted {
                max_windows,
                examined,
                pending,
                possible,
            } => write!(
                f,
                "CCD window budget {max_windows} exhausted after {examined} enclosures with \
                 {} pending and {} unresolved windows; widen the budget, loosen the time \
                 tolerance, or split the query window — this is not a clear verdict",
                pending.len(),
                possible.len()
            ),
            ContactError::Cancelled => write!(f, "cancelled mid-contact-query"),
        }
    }
}

impl core::error::Error for ContactError {}

impl From<MotionError> for ContactError {
    fn from(e: MotionError) -> Self {
        ContactError::Motion(e)
    }
}

impl From<QueryError> for ContactError {
    fn from(e: QueryError) -> Self {
        ContactError::Query(e)
    }
}

/// One body in the broad phase: a body-frame support box bound to a
/// certified body-to-world motor tube.
pub struct SpacetimeBody<'a> {
    support: Aabb,
    tube: &'a CertifiedMotorTube,
}

impl<'a> SpacetimeBody<'a> {
    /// Bind a finite body-frame support box to a tube.
    ///
    /// # Errors
    /// [`ContactError::InvalidSupport`] (reported with body index 0;
    /// the broad phase re-reports with the true index) for non-finite
    /// or inverted boxes.
    pub fn new(support: Aabb, tube: &'a CertifiedMotorTube) -> Result<Self, ContactError> {
        let finite = [
            support.min.x,
            support.min.y,
            support.min.z,
            support.max.x,
            support.max.y,
            support.max.z,
        ]
        .iter()
        .all(|v| v.is_finite())
            && support.min.x <= support.max.x
            && support.min.y <= support.max.y
            && support.min.z <= support.max.z;
        if finite {
            Ok(SpacetimeBody { support, tube })
        } else {
            Err(ContactError::InvalidSupport { body: 0 })
        }
    }

    /// The body-frame support box.
    #[must_use]
    pub fn support(&self) -> &Aabb {
        &self.support
    }

    /// The bound tube.
    #[must_use]
    pub fn tube(&self) -> &CertifiedMotorTube {
        self.tube
    }
}

/// Broad-phase output: candidate pairs plus honest statistics.
#[derive(Debug, Clone, PartialEq)]
pub struct BroadPhaseReport {
    /// Lexicographically sorted candidate pairs `(i, j)` with `i < j`.
    pub pairs: Vec<(usize, usize)>,
    /// Pairs whose windowed boxes were compared.
    pub checked_pairs: usize,
    /// Pairs pruned by the sweep before any box comparison.
    pub pruned_pairs: usize,
    /// Worst versor-defect bound among the windowed enclosures — the
    /// motion-side quality signal consumers must carry forward.
    pub max_defect: f64,
}

/// Conservative spacetime broad phase over one shared window.
///
/// Each body's windowed world box comes from
/// [`CertifiedMotorTube::box_action_over`] — an enclosure of the
/// body's image for EVERY `t` in the window, so a pair whose boxes do
/// not overlap provably cannot touch inside the window (no sampling,
/// no tunneling). The shared spatial sweep chooses the axis with the
/// fewest closed-interval overlaps, breaking ties x/y/z and retaining
/// stable body indices — output is a pure function of the inputs.
///
/// # Errors
/// Window/support/body-count refusals; motion enclosure refusals;
/// [`ContactError::CandidateBudgetExhausted`] listing every
/// unresolved overlapping pair beyond `max_pairs`;
/// [`ContactError::Cancelled`] (checked per body and per sweep
/// stride).
pub fn spacetime_candidates(
    bodies: &[SpacetimeBody<'_>],
    window: Interval,
    max_pairs: usize,
    cx: &Cx<'_>,
) -> Result<BroadPhaseReport, ContactError> {
    if bodies.len() > MAX_CONTACT_BODIES {
        return Err(ContactError::TooManyBodies {
            bodies: bodies.len(),
            max: MAX_CONTACT_BODIES,
        });
    }
    if !(window.lo().is_finite() && window.hi().is_finite() && window.lo() < window.hi()) {
        return Err(ContactError::InvalidWindow {
            lo: window.lo(),
            hi: window.hi(),
        });
    }
    let mut boxes = Vec::with_capacity(bodies.len());
    let mut max_defect = 0.0f64;
    for body in bodies {
        if cx.checkpoint().is_err() {
            return Err(ContactError::Cancelled);
        }
        let enclosure = body.tube.box_action_over(&body.support, window, cx)?;
        max_defect = max_defect.max(enclosure.defect);
        boxes.push(enclosure.bounds);
    }
    let items: Vec<_> = boxes
        .into_iter()
        .enumerate()
        .map(|(index, bounds)| broad_phase::SweepItem {
            id: index as u64,
            bounds,
        })
        .collect();
    let mut pairs = Vec::new();
    let mut unresolved = Vec::new();
    let mut cancelled = || cx.checkpoint().is_err();
    let scan = broad_phase::visit_sweep(&items, usize::MAX, &mut cancelled, |candidate| {
        let pair = (candidate.index_a, candidate.index_b);
        if pairs.len() < max_pairs {
            pairs.push(pair);
        } else {
            unresolved.push(pair);
        }
        true
    })
    .map_err(|error| match error {
        broad_phase::SweepError::Cancelled => ContactError::Cancelled,
        other => ContactError::BroadPhase(other),
    })?;
    if !unresolved.is_empty() {
        unresolved.sort_unstable();
        if cx.checkpoint().is_err() {
            return Err(ContactError::Cancelled);
        }
        return Err(ContactError::CandidateBudgetExhausted {
            max_pairs,
            unresolved,
        });
    }
    pairs.sort_unstable();
    if cx.checkpoint().is_err() {
        return Err(ContactError::Cancelled);
    }
    Ok(BroadPhaseReport {
        pairs,
        checked_pairs: scan.checked_pairs,
        pruned_pairs: scan.pruned_pairs,
        max_defect,
    })
}

/// The narrow-phase capability a body declares for a frozen-time
/// query. Routing NEVER guesses: a pairing without a compatible
/// declared route refuses.
pub enum NarrowRoute<'a> {
    /// A world-frame convex support map valid at the query time.
    Convex(&'a dyn ConvexSupportMap),
    /// No narrow-phase capability declared.
    Undeclared,
}

/// One routed narrow-phase verdict.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum NarrowVerdict {
    /// Certified convex separation enclosure (fs-query semantics:
    /// `separation_proven ⇔ lo > 0`; overlap is never claimed).
    Convex(ConvexSeparation),
}

/// Route one candidate pair through its declared capabilities at a
/// frozen query time.
///
/// # Errors
/// [`ContactError::MissingCapability`] when either side is
/// [`NarrowRoute::Undeclared`] (stable name `"convex-support-map"` for
/// the only Stage-1 route); refusals from the underlying certified
/// query pass through typed.
pub fn narrow_phase(
    pair: (usize, usize),
    route_a: &NarrowRoute<'_>,
    route_b: &NarrowRoute<'_>,
    max_iterations: u32,
    cx: &Cx<'_>,
) -> Result<NarrowVerdict, ContactError> {
    match (route_a, route_b) {
        (NarrowRoute::Convex(a), NarrowRoute::Convex(b)) => {
            let separation = convex_separation(*a, *b, max_iterations, cx)?;
            Ok(NarrowVerdict::Convex(separation))
        }
        _ => Err(ContactError::MissingCapability {
            body_a: pair.0,
            body_b: pair.1,
            capability: "convex-support-map",
        }),
    }
}

// ── Certified continuous collision detection (bead tqag, increment 2) ──────

/// One pair's certified CCD verdict over a query window.
///
/// Soundness (the Sev-0 no-tunneling claim): every per-window test uses
/// [`CertifiedMotorTube::box_action_over`], an enclosure of the body's
/// image at EVERY instant of the subwindow. A subwindow is declared
/// clear only when the two enclosures are disjoint along a coordinate
/// axis — a proof that no contact exists anywhere inside it. Everything
/// not proven clear is subdivided down to the caller's time tolerance
/// and reported as a possible-contact window, so the union of reported
/// windows CONTAINS every true contact instant. Contact itself is never
/// claimed: box overlap is necessary, not sufficient. This is
/// deliberately NOT a sign-change root guard on a global separation
/// function — persistent or grazing contact has no sign change to find,
/// and the window report stays honest exactly there.
#[derive(Debug, Clone, PartialEq)]
pub enum CcdVerdict {
    /// PROVEN: no contact anywhere in the window.
    ClearWindow {
        /// Certified lower bound on the pair's axis-aligned gap over
        /// the whole window (the smallest separating-axis gap among
        /// the cleared subwindows).
        min_gap: f64,
    },
    /// Time-ordered, disjoint, tolerance-width windows that together
    /// contain every instant at which the pair COULD touch.
    PossibleContact {
        /// The unresolved windows, merged where adjacent.
        windows: Vec<Interval>,
    },
}

/// Certified CCD output: verdict plus honest work statistics.
#[derive(Debug, Clone, PartialEq)]
pub struct CcdReport {
    /// The verdict.
    pub verdict: CcdVerdict,
    /// Subwindows whose enclosures were computed.
    pub examined_windows: usize,
    /// Worst versor-defect bound among every enclosure consulted.
    pub max_defect: f64,
}

/// Outward-rounded lower bound on the separating gap between two closed
/// intervals on one coordinate axis. Ordinary endpoint subtraction can round
/// upward or overflow to positive infinity, neither of which is admissible in
/// a published lower-bound certificate.
fn axis_gap_lower(a_min: f64, a_max: f64, b_min: f64, b_max: f64) -> f64 {
    (b_min - a_max).next_down().max((a_min - b_max).next_down())
}

/// Certified pairwise CCD by conservative window bisection.
///
/// # Errors
/// Window/tolerance refusals ([`ContactError::InvalidWindow`]); motion
/// enclosure refusals; [`ContactError::CcdBudgetExhausted`] when more
/// than `max_windows` subwindows would be examined (the partial state
/// is returned, never presented as complete);
/// [`ContactError::Cancelled`] (checked per subwindow).
pub fn certified_ccd(
    a: &SpacetimeBody<'_>,
    b: &SpacetimeBody<'_>,
    window: Interval,
    time_tolerance: f64,
    max_windows: usize,
    cx: &Cx<'_>,
) -> Result<CcdReport, ContactError> {
    if !(window.lo().is_finite() && window.hi().is_finite() && window.lo() < window.hi()) {
        return Err(ContactError::InvalidWindow {
            lo: window.lo(),
            hi: window.hi(),
        });
    }
    if !(time_tolerance.is_finite() && time_tolerance > 0.0) {
        return Err(ContactError::InvalidWindow {
            lo: time_tolerance,
            hi: time_tolerance,
        });
    }
    // LIFO with the later half pushed first, so subwindows are examined
    // (and possible windows emitted) in ascending time order.
    let mut stack = vec![window];
    let mut possible: Vec<Interval> = Vec::new();
    let mut examined = 0usize;
    let mut max_defect = 0.0f64;
    let mut min_gap = f64::INFINITY;
    while let Some(w) = stack.pop() {
        if cx.checkpoint().is_err() {
            return Err(ContactError::Cancelled);
        }
        if examined >= max_windows {
            stack.push(w);
            stack.reverse(); // back to ascending time order for the report
            return Err(ContactError::CcdBudgetExhausted {
                max_windows,
                examined,
                pending: stack,
                possible,
            });
        }
        examined += 1;
        let ea = a.tube.box_action_over(&a.support, w, cx)?;
        let eb = b.tube.box_action_over(&b.support, w, cx)?;
        max_defect = max_defect.max(ea.defect).max(eb.defect);
        let (ba, bb) = (&ea.bounds, &eb.bounds);
        let axis_gaps = [
            axis_gap_lower(ba.min.x, ba.max.x, bb.min.x, bb.max.x),
            axis_gap_lower(ba.min.y, ba.max.y, bb.min.y, bb.max.y),
            axis_gap_lower(ba.min.z, ba.max.z, bb.min.z, bb.max.z),
        ];
        let gap = axis_gaps[0].max(axis_gaps[1]).max(axis_gaps[2]);
        if gap > 0.0 {
            // Disjoint along some axis for EVERY instant of `w`: proven
            // clear; the true distance in `w` is at least `gap`.
            min_gap = min_gap.min(gap);
            continue;
        }
        let mid = w.midpoint();
        if w.width() <= time_tolerance || !(mid > w.lo() && mid < w.hi()) {
            // Tolerance reached (or the window can no longer split in
            // f64): report, never claim.
            possible.push(w);
            continue;
        }
        stack.push(Interval::new(mid, w.hi()));
        stack.push(Interval::new(w.lo(), mid));
    }
    if possible.is_empty() {
        return Ok(CcdReport {
            verdict: CcdVerdict::ClearWindow { min_gap },
            examined_windows: examined,
            max_defect,
        });
    }
    // Merge windows that share an endpoint (they arrive time-ordered).
    let mut merged: Vec<Interval> = Vec::with_capacity(possible.len());
    for w in possible {
        match merged.last_mut() {
            Some(last) if last.hi() >= w.lo() => *last = Interval::new(last.lo(), w.hi()),
            _ => merged.push(w),
        }
    }
    Ok(CcdReport {
        verdict: CcdVerdict::PossibleContact { windows: merged },
        examined_windows: examined,
        max_defect,
    })
}

// ── Swept-vertex-hull refinement (bead tqag, increment 3) ──────────────────

use fs_geom::Vec3;

/// Hard bound on vertices per polytope body in the refinement route
/// (each vertex contributes eight trajectory-box corners per window).
pub const MAX_CCD_VERTICES: usize = 1 << 10;

/// The convex hull of a finite corner set, presented as a support map.
/// Corner selection is the trait's documented exact case
/// (`support_slack` = 0): the returned point is always a member corner.
struct SweptVertexHull {
    corners: Vec<fs_geom::Point3>,
}

impl ConvexSupportMap for SweptVertexHull {
    fn support_point(&self, direction: Vec3) -> fs_geom::Point3 {
        // First-strict-max selection: deterministic under permutation of
        // equal dots because corner order is itself deterministic
        // (vertex order × fixed corner order).
        let mut best = self.corners[0];
        let mut best_dot = Vec3::new(best.x, best.y, best.z).dot(direction);
        for corner in &self.corners[1..] {
            let dot = Vec3::new(corner.x, corner.y, corner.z).dot(direction);
            if dot > best_dot {
                best = *corner;
                best_dot = dot;
            }
        }
        best
    }

    fn interior_point(&self) -> fs_geom::Point3 {
        self.corners[0]
    }

    fn support_slack(&self) -> f64 {
        0.0
    }

    fn contained_ball_radius(&self, _center: fs_geom::Point3) -> Option<f64> {
        // A corner cloud proves no interior ball; refusal per the trait.
        None
    }

    fn name(&self) -> &'static str {
        "swept-vertex-hull"
    }
}

/// Build the swept hull of `vertices` under `tube` over `window`: every
/// vertex trajectory is enclosed by [`CertifiedMotorTube::point_action_over`]
/// and the hull of all box corners contains the body's image at every
/// instant (the image of a convex hull under a rigid motion is the hull
/// of the vertex images).
fn swept_vertex_hull(
    vertices: &[fs_geom::Point3],
    tube: &CertifiedMotorTube,
    window: Interval,
    cx: &Cx<'_>,
) -> Result<(SweptVertexHull, f64), ContactError> {
    let mut corners = Vec::with_capacity(vertices.len() * 8);
    let mut defect = 0.0f64;
    for v in vertices {
        if cx.checkpoint().is_err() {
            return Err(ContactError::Cancelled);
        }
        let enc = tube.point_action_over(*v, window, cx)?;
        defect = defect.max(enc.defect);
        let [x, y, z] = enc.coords;
        for &cx_ in &[x.lo(), x.hi()] {
            for &cy in &[y.lo(), y.hi()] {
                for &cz in &[z.lo(), z.hi()] {
                    corners.push(fs_geom::Point3::new(cx_, cy, cz));
                }
            }
        }
    }
    Ok((SweptVertexHull { corners }, defect))
}

/// One refined possible-contact window.
#[derive(Debug, Clone, PartialEq)]
pub enum RefinedWindow {
    /// The swept hulls are PROVEN disjoint over the whole window: the
    /// box verdict was a false alarm here.
    Pruned {
        /// The window.
        window: Interval,
        /// Certified lower bound on the pair's distance over it.
        gap: f64,
    },
    /// The tighter test could not clear the window either; it remains
    /// a possible-contact window.
    Retained {
        /// The window.
        window: Interval,
    },
}

/// Refinement output over a set of possible-contact windows.
#[derive(Debug, Clone, PartialEq)]
pub struct CcdRefinement {
    /// Time-ordered terminal subwindows. A refinement route may bisect an
    /// input window into several pruned or retained entries.
    pub windows: Vec<RefinedWindow>,
    /// Worst versor-defect bound among every enclosure consulted.
    pub max_defect: f64,
}

/// Feature-pair refinement of [`CcdVerdict::PossibleContact`] windows
/// for POLYTOPE bodies (finite vertex sets in body frame): each window
/// is re-tested with the certified separation of the two swept vertex
/// hulls — tight where per-instant axis-aligned boxes are structurally
/// loose (rotated or diagonally-moving bodies), so windows the box
/// verdict could NEVER clear are pruned with a certified gap.
///
/// Soundness: pruning uses `separation_proven` (a certified positive
/// lower bound between supersets of the two swept bodies); a window
/// containing a true contact can therefore never be pruned. Retention
/// claims nothing, exactly like the box verdict.
///
/// # Errors
/// [`ContactError::TooManyBodies`] reusing the vertex ceiling
/// ([`MAX_CCD_VERTICES`]); empty vertex sets refuse as
/// [`ContactError::InvalidSupport`]; non-finite or empty input windows
/// refuse as [`ContactError::InvalidWindow`];
/// [`ContactError::CcdBudgetExhausted`] returns the exact completed
/// retained and pending windows; motion/query refusals pass through
/// typed; [`ContactError::Cancelled`] per vertex and window.
pub fn refine_possible_windows(
    a_vertices: &[fs_geom::Point3],
    a_tube: &CertifiedMotorTube,
    b_vertices: &[fs_geom::Point3],
    b_tube: &CertifiedMotorTube,
    windows: &[Interval],
    max_windows: usize,
    max_iterations: u32,
    cx: &Cx<'_>,
) -> Result<CcdRefinement, ContactError> {
    for (index, vertices) in [(0usize, a_vertices), (1usize, b_vertices)] {
        if vertices.is_empty() {
            return Err(ContactError::InvalidSupport { body: index });
        }
        if vertices.len() > MAX_CCD_VERTICES {
            return Err(ContactError::TooManyBodies {
                bodies: vertices.len(),
                max: MAX_CCD_VERTICES,
            });
        }
    }
    let mut previous_lo = None;
    for &window in windows {
        if !(window.lo().is_finite() && window.hi().is_finite() && window.lo() < window.hi()) {
            return Err(ContactError::InvalidWindow {
                lo: window.lo(),
                hi: window.hi(),
            });
        }
        if previous_lo.is_some_and(|lo| window.lo() < lo) {
            return Err(ContactError::InvalidWindow {
                lo: window.lo(),
                hi: window.hi(),
            });
        }
        previous_lo = Some(window.lo());
        if cx.checkpoint().is_err() {
            return Err(ContactError::Cancelled);
        }
    }
    // Do not let an over-budget caller force an allocation proportional to
    // the entire hostile candidate set before the budget guard can run.
    let mut out = Vec::with_capacity(windows.len().min(max_windows));
    let mut max_defect = 0.0f64;
    for (examined, &window) in windows.iter().enumerate() {
        if cx.checkpoint().is_err() {
            return Err(ContactError::Cancelled);
        }
        if examined >= max_windows {
            let possible = out
                .iter()
                .filter_map(|refined| match refined {
                    RefinedWindow::Retained { window } => Some(*window),
                    RefinedWindow::Pruned { .. } => None,
                })
                .collect();
            return Err(ContactError::CcdBudgetExhausted {
                max_windows,
                examined,
                pending: windows[examined..].to_vec(),
                possible,
            });
        }
        let (hull_a, defect_a) = swept_vertex_hull(a_vertices, a_tube, window, cx)?;
        let (hull_b, defect_b) = swept_vertex_hull(b_vertices, b_tube, window, cx)?;
        max_defect = max_defect.max(defect_a).max(defect_b);
        let separation = convex_separation(&hull_a, &hull_b, max_iterations, cx)?;
        if separation.separation_proven {
            out.push(RefinedWindow::Pruned {
                window,
                gap: separation.lo,
            });
        } else {
            out.push(RefinedWindow::Retained { window });
        }
    }
    Ok(CcdRefinement {
        windows: out,
        max_defect,
    })
}

// ── SDF-obstacle window pruning (bead tqag, SDF route) ─────────────────────

use fs_geom::{Chart, TraceStepClaim};

/// A finite center and a certified upper bound for the distance from that
/// center to every corner. Because a Euclidean ball is convex, containing
/// every corner also contains their convex hull.
fn enclosing_corner_ball(corners: &[fs_geom::Point3]) -> Option<(fs_geom::Point3, f64)> {
    let first = *corners.first()?;
    if !first.x.is_finite() || !first.y.is_finite() || !first.z.is_finite() {
        return None;
    }
    let (mut lo, mut hi) = (first, first);
    for &corner in &corners[1..] {
        if !corner.x.is_finite() || !corner.y.is_finite() || !corner.z.is_finite() {
            return None;
        }
        lo.x = lo.x.min(corner.x);
        lo.y = lo.y.min(corner.y);
        lo.z = lo.z.min(corner.z);
        hi.x = hi.x.max(corner.x);
        hi.y = hi.y.max(corner.y);
        hi.z = hi.z.max(corner.z);
    }
    let center = fs_geom::Point3::new(
        f64::midpoint(lo.x, hi.x),
        f64::midpoint(lo.y, hi.y),
        f64::midpoint(lo.z, hi.z),
    );
    if !center.x.is_finite() || !center.y.is_finite() || !center.z.is_finite() {
        return None;
    }

    let mut radius = 0.0f64;
    for corner in corners {
        let dx = Interval::point(corner.x) - Interval::point(center.x);
        let dy = Interval::point(corner.y) - Interval::point(center.y);
        let dz = Interval::point(corner.z) - Interval::point(center.z);
        let distance_hi = (dx * dx + dy * dy + dz * dz).sqrt().hi();
        radius = radius.max(distance_hi);
    }
    Some((center, radius))
}

/// Run both chart producers with cancellation handoffs before their output can
/// participate in a pruning certificate.
fn checked_sdf_trace_value(
    obstacle: &dyn Chart,
    point: fs_geom::Point3,
    cx: &Cx<'_>,
) -> Result<fs_evidence::NumericalCertificate, ContactError> {
    let sample = obstacle.eval(point, cx);
    if cx.checkpoint().is_err() {
        return Err(ContactError::Cancelled);
    }
    let enclosure = obstacle.trace_value_enclosure(point, &sample, cx);
    if cx.checkpoint().is_err() {
        return Err(ContactError::Cancelled);
    }
    if !valid_sdf_trace_sample(sample.signed_distance, enclosure) {
        return Err(ContactError::Query(QueryError::InvalidPointSample {
            at: [point.x, point.y, point.z],
        }));
    }
    Ok(enclosure)
}

#[allow(clippy::float_cmp)] // Exact authority requires a matching singleton.
fn valid_sdf_trace_sample(nominal: f64, certificate: fs_evidence::NumericalCertificate) -> bool {
    nominal.is_finite()
        && matches!(
            certificate.kind,
            fs_evidence::NumericalKind::Exact | fs_evidence::NumericalKind::Enclosure
        )
        && certificate.lo.is_finite()
        && certificate.hi.is_finite()
        && certificate.lo <= nominal
        && nominal <= certificate.hi
        && (certificate.kind != fs_evidence::NumericalKind::Exact
            || (certificate.lo == certificate.hi && certificate.lo == nominal))
}

/// Refine possible-contact windows for a POLYTOPE body against a STATIC
/// exact-distance obstacle chart (the SDF route of this bead's staging
/// plan).
///
/// Soundness: an exact Euclidean signed-distance function is 1-Lipschitz
/// (the [`TraceStepClaim::ExactDistance`] theorem carried by the chart —
/// charts with weaker claims refuse at entry). The swept body over a
/// window is contained in the ball around any center `c` with radius
/// `r = max |corner − c|` over the swept-vertex-hull corners, so
/// `φ(q) ≥ φ_lo(c) − r` for every swept point `q`; when that bound is
/// positive the whole window is PROVEN clear of the obstacle with a
/// certified gap. Every radius operation uses outward-rounded intervals,
/// including subnormal underflow and overflow cases; an infinite upper bound
/// merely prevents pruning. The center choice affects tightness only, never
/// soundness.
///
/// # Errors
/// [`ContactError::MissingCapability`] (stable name
/// `"exact-distance-chart"`) when the obstacle's trace claim is weaker;
/// [`ContactError::InvalidSupport`]/[`ContactError::TooManyBodies`] on
/// vertex-set refusals; [`ContactError::InvalidWindow`] for empty,
/// non-finite, or out-of-order input windows; motion refusals pass through typed;
/// [`ContactError::Query`] wrapping non-finite swept corners or an unusable
/// chart enclosure;
/// [`ContactError::Cancelled`] per vertex, window, and chart-producer handoff.
#[allow(clippy::too_many_lines)] // One conservative bisection transaction, mirroring certified_ccd.
pub fn refine_windows_against_sdf(
    vertices: &[fs_geom::Point3],
    tube: &CertifiedMotorTube,
    obstacle: &dyn Chart,
    windows: &[Interval],
    time_tolerance: f64,
    max_windows: usize,
    cx: &Cx<'_>,
) -> Result<CcdRefinement, ContactError> {
    if obstacle.trace_step_claim() != TraceStepClaim::ExactDistance {
        return Err(ContactError::MissingCapability {
            body_a: 0,
            body_b: 1,
            capability: "exact-distance-chart",
        });
    }
    if vertices.is_empty() {
        return Err(ContactError::InvalidSupport { body: 0 });
    }
    if vertices.len() > MAX_CCD_VERTICES {
        return Err(ContactError::TooManyBodies {
            bodies: vertices.len(),
            max: MAX_CCD_VERTICES,
        });
    }
    if !(time_tolerance.is_finite() && time_tolerance > 0.0) {
        return Err(ContactError::InvalidWindow {
            lo: time_tolerance,
            hi: time_tolerance,
        });
    }
    let mut previous_lo = None;
    for &window in windows {
        if !(window.lo().is_finite() && window.hi().is_finite() && window.lo() < window.hi()) {
            return Err(ContactError::InvalidWindow {
                lo: window.lo(),
                hi: window.hi(),
            });
        }
        if previous_lo.is_some_and(|lo| window.lo() < lo) {
            return Err(ContactError::InvalidWindow {
                lo: window.lo(),
                hi: window.hi(),
            });
        }
        previous_lo = Some(window.lo());
        if cx.checkpoint().is_err() {
            return Err(ContactError::Cancelled);
        }
    }
    // The ball around a long sweep is hopelessly loose (the input windows
    // arrive MERGED from certified_ccd), so the route bisects internally:
    // LIFO with the later half pushed first keeps emission time-ordered.
    let mut stack: Vec<Interval> = windows.iter().rev().copied().collect();
    let mut out = Vec::new();
    let mut examined = 0usize;
    let mut max_defect = 0.0f64;
    while let Some(window) = stack.pop() {
        if cx.checkpoint().is_err() {
            return Err(ContactError::Cancelled);
        }
        if examined >= max_windows {
            stack.push(window);
            stack.reverse();
            let possible = out
                .iter()
                .filter_map(|w| match w {
                    RefinedWindow::Retained { window } => Some(*window),
                    RefinedWindow::Pruned { .. } => None,
                })
                .collect();
            return Err(ContactError::CcdBudgetExhausted {
                max_windows,
                examined,
                pending: stack,
                possible,
            });
        }
        examined += 1;
        let (hull, defect) = swept_vertex_hull(vertices, tube, window, cx)?;
        max_defect = max_defect.max(defect);
        let Some((center, radius)) = enclosing_corner_ball(&hull.corners) else {
            let corner = hull
                .corners
                .iter()
                .copied()
                .find(|corner| {
                    !corner.x.is_finite() || !corner.y.is_finite() || !corner.z.is_finite()
                })
                .unwrap_or(hull.corners[0]);
            return Err(ContactError::Query(QueryError::InvalidPointSample {
                at: [corner.x, corner.y, corner.z],
            }));
        };

        let enclosure = checked_sdf_trace_value(obstacle, center, cx)?;
        let gap = (enclosure.lo.next_down() - radius).next_down();
        if gap > 0.0 {
            out.push(RefinedWindow::Pruned { window, gap });
            continue;
        }
        let mid = window.midpoint();
        if window.width() <= time_tolerance || !(mid > window.lo() && mid < window.hi()) {
            out.push(RefinedWindow::Retained { window });
            continue;
        }
        stack.push(Interval::new(mid, window.hi()));
        stack.push(Interval::new(window.lo(), mid));
    }
    Ok(CcdRefinement {
        windows: out,
        max_defect,
    })
}

#[cfg(test)]
mod sdf_tests {
    use super::{ContactError, checked_sdf_trace_value, enclosing_corner_ball};
    use fs_evidence::NumericalCertificate;
    use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
    use fs_geom::{Aabb, Chart, ChartSample, Point3, TraceStepClaim, Vec3};
    use fs_query::QueryError;

    struct TestTraceChart<'a> {
        gate: Option<&'a CancelGate>,
        nominal: f64,
        certificate: NumericalCertificate,
    }

    impl Chart for TestTraceChart<'_> {
        fn eval(&self, _point: Point3, _cx: &Cx<'_>) -> ChartSample {
            ChartSample {
                signed_distance: self.nominal,
                gradient: Some(Vec3::new(1.0, 0.0, 0.0)),
                lipschitz: Some(1.0),
                error: NumericalCertificate::exact(self.nominal),
            }
        }

        fn support(&self) -> Aabb {
            Aabb::new(Point3::new(-1.0, -1.0, -1.0), Point3::new(1.0, 1.0, 1.0))
        }

        fn trace_step_claim(&self) -> TraceStepClaim {
            TraceStepClaim::ExactDistance
        }

        fn trace_value_enclosure(
            &self,
            _point: Point3,
            _sample: &ChartSample,
            _cx: &Cx<'_>,
        ) -> NumericalCertificate {
            if let Some(gate) = self.gate {
                gate.request();
            }
            self.certificate
        }

        fn name(&self) -> &'static str {
            "test/sdf-trace-producer"
        }
    }

    #[test]
    fn sdf_trace_value_observes_producer_cancellation_before_use() {
        let gate = CancelGate::new_clock_free();
        let chart = TestTraceChart {
            gate: Some(&gate),
            nominal: 1.0,
            certificate: NumericalCertificate::exact(1.0),
        };
        let pool = fs_alloc::ArenaPool::new(fs_alloc::ArenaConfig::default());
        pool.scope(|arena| {
            let cx = Cx::new(
                &gate,
                arena,
                StreamKey {
                    seed: 29,
                    kernel_id: 31,
                    tile: 0,
                    iteration: 0,
                },
                Budget::INFINITE,
                ExecMode::Deterministic,
            );
            assert!(matches!(
                checked_sdf_trace_value(&chart, Point3::new(0.0, 0.0, 0.0), &cx),
                Err(ContactError::Cancelled)
            ));
        });
    }

    #[test]
    fn sdf_trace_value_refuses_inconsistent_exact_evidence() {
        let gate = CancelGate::new_clock_free();
        let chart = TestTraceChart {
            gate: None,
            nominal: -1.0,
            certificate: NumericalCertificate::exact(1.0),
        };
        let pool = fs_alloc::ArenaPool::new(fs_alloc::ArenaConfig::default());
        pool.scope(|arena| {
            let cx = Cx::new(
                &gate,
                arena,
                StreamKey {
                    seed: 37,
                    kernel_id: 41,
                    tile: 0,
                    iteration: 0,
                },
                Budget::INFINITE,
                ExecMode::Deterministic,
            );
            assert!(matches!(
                checked_sdf_trace_value(&chart, Point3::new(0.0, 0.0, 0.0), &cx),
                Err(ContactError::Query(QueryError::InvalidPointSample { .. }))
            ));
        });
    }

    #[test]
    fn enclosing_corner_ball_survives_squared_distance_underflow() {
        // The direct expression `(1e-162_f64).powi(2).sqrt()` underflows to
        // zero. A certified radius must still enclose both endpoints.
        let delta = 2.0e-162;
        let corners = [Point3::new(0.0, 0.0, 0.0), Point3::new(delta, 0.0, 0.0)];
        let (center, radius) = enclosing_corner_ball(&corners).expect("finite corners");
        assert!(radius >= center.x);
        assert!(radius >= delta - center.x);
        assert!(radius > 0.0);
    }

    #[test]
    fn enclosing_corner_ball_encloses_three_axis_subnormal_deltas() {
        let delta = 2.0e-162;
        let corners = [Point3::new(0.0, 0.0, 0.0), Point3::new(delta, delta, delta)];
        let (center, radius) = enclosing_corner_ball(&corners).expect("finite corners");
        let half_diagonal = 3.0f64.sqrt() * center.x;
        assert!(radius >= half_diagonal);
    }

    #[test]
    fn enclosing_corner_ball_rejects_empty_or_nonfinite_corners() {
        assert_eq!(enclosing_corner_ball(&[]), None);
        assert_eq!(
            enclosing_corner_ball(&[Point3::new(f64::NAN, 0.0, 0.0)]),
            None
        );
        assert_eq!(
            enclosing_corner_ball(&[Point3::new(f64::INFINITY, 0.0, 0.0)]),
            None
        );
    }

    #[test]
    fn enclosing_corner_ball_handles_opposite_signed_zero() {
        let corners = [Point3::new(-0.0, 0.0, -0.0), Point3::new(0.0, -0.0, 0.0)];
        let (center, radius) = enclosing_corner_ball(&corners).expect("finite corners");
        assert_eq!(center.x.abs().to_bits(), 0.0f64.to_bits());
        assert_eq!(center.y.abs().to_bits(), 0.0f64.to_bits());
        assert_eq!(center.z.abs().to_bits(), 0.0f64.to_bits());
        assert!(radius.is_finite() && radius >= 0.0);
    }

    #[test]
    fn enclosing_corner_ball_degrades_overflow_to_no_prune_radius() {
        let corners = [
            Point3::new(-f64::MAX, 0.0, 0.0),
            Point3::new(f64::MAX, 0.0, 0.0),
        ];
        let (center, radius) = enclosing_corner_ball(&corners).expect("finite corners");
        assert_eq!(center.x.to_bits(), 0.0f64.to_bits());
        assert!(radius.is_infinite() && radius.is_sign_positive());
    }
}

#[cfg(test)]
mod ccd_gap_tests {
    use super::axis_gap_lower;

    #[test]
    fn axis_gap_rounds_down_when_nearest_subtraction_rounds_up() {
        let three_quarter_ulp = 0.75 * f64::EPSILON;
        let rounded_to_nearest = 1.0 - (-three_quarter_ulp);
        assert_eq!(rounded_to_nearest.to_bits(), (1.0 + f64::EPSILON).to_bits());

        let lower = axis_gap_lower(-three_quarter_ulp, -three_quarter_ulp, 1.0, 1.0);
        assert_eq!(lower.to_bits(), 1.0_f64.to_bits());
    }

    #[test]
    fn axis_gap_degrades_positive_overflow_and_does_not_clear_touching() {
        let overflowed = axis_gap_lower(-f64::MAX, -f64::MAX, f64::MAX, f64::MAX);
        assert_eq!(overflowed, f64::MAX);

        let touching = axis_gap_lower(0.0, 0.0, 0.0, 0.0);
        assert!(touching < 0.0);
    }
}
