//! Certified real & complex root isolation, set-valued cluster multiplicity via
//! the certified half-plane Argument Principle, and explicit domain completeness
//! (`frankensim-sj31i.47`).
//!
//! # Mathematical Guarantees
//! 1. **Exact polynomial classification** before search: `IdenticallyZero`
//!    (returns `WholeDomainRoots`), `NonzeroConstant` (returns `NoRoots`), or
//!    `Nonconstant { degree }`.
//! 2. **Complex interval Clenshaw evaluation** (`clenshaw_complex_interval`)
//!    evaluating both `p(Z)` and `p'(Z)` in strictly outward-rounded
//!    `fs_ivl::Interval` arithmetic over complex boxes `Z = re + i im`.
//! 3. **2-D Complex Krawczyk operator** (`krawczyk_complex_step`):
//!    - `K(Z) ∩ Z = ∅` certifies zero roots in `Z` (sound exclusion);
//!    - `K(Z) ⊂ int(Z)` certifies existence and uniqueness of a single simple
//!      root `z* ∈ K(Z)` with exact algebraic multiplicity `1`.
//! 4. **Certified Argument-Principle Winding Multiplicity**
//!    (`certify_winding_multiplicity`): subdivides the positively oriented
//!    boundary `∂B` of any isolated cluster box `B` until every boundary
//!    segment `S_k` maps strictly inside an open half-plane `H_k ∈ {Right, Top,
//!    Left, Bottom}` avoiding `0`. Because opposite open half-planes are
//!    disjoint and consecutive segments share a vertex `z_{k+1}`, the signed
//!    transition `ΔH_k ∈ {-1, 0, +1}` is topologically exact in `ℤ` with zero
//!    trigonometric or axis-straddling ambiguity, and `∑ ΔH_k = 4 * N(B)`
//!    proves the exact total algebraic multiplicity `N(B)` inside `B`.
//! 5. **Honest set-valued semantics & completeness**: unresolved regions or
//!    exhausted budgets remain explicitly `Partial` / `UnresolvedRange`, never
//!    laundered into `Complete` or a guessed multiplicity.

#![deny(unsafe_code)]
#![warn(missing_docs)]

use fs_exec::CancelGate;
use fs_ivl::Interval;

use crate::Cheb1;
use crate::colleague::RootPolynomialClass;

/// Hard safety cap on complex subdivision boxes.
pub const MAX_COMPLEX_ROOT_BOXES: usize = 65_536;
/// Hard safety cap on boundary segments during a single winding-number proof.
pub const MAX_WINDING_SEGMENTS: usize = 16_384;

/// Typed errors for certified complex/real root search and verification.
#[derive(Debug, Clone, PartialEq)]
pub enum ComplexRootError {
    /// Invalid or non-finite polynomial, search region, or tolerance.
    InvalidInput(&'static str),
    /// Requested cap exceeds hard resource ceiling.
    BudgetExceeded(&'static str),
    /// Cooperative cancellation requested via `CancelGate`.
    Cancelled,
}

impl core::fmt::Display for ComplexRootError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::InvalidInput(msg) => write!(f, "complex root search invalid input: {msg}"),
            Self::BudgetExceeded(msg) => write!(f, "complex root search budget exceeded: {msg}"),
            Self::Cancelled => f.write_str("complex root search cancelled"),
        }
    }
}

impl std::error::Error for ComplexRootError {}

/// Outward-rounded rectangular complex interval `re + i * im`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ComplexInterval {
    /// Real part enclosure `[re_lo, re_hi]`.
    pub re: Interval,
    /// Imaginary part enclosure `[im_lo, im_hi]`.
    pub im: Interval,
}

impl ComplexInterval {
    /// Construct a validated finite complex box.
    pub fn try_new(re: Interval, im: Interval) -> Result<Self, ComplexRootError> {
        if !re.lo().is_finite()
            || !re.hi().is_finite()
            || !im.lo().is_finite()
            || !im.hi().is_finite()
            || re.lo() > re.hi()
            || im.lo() > im.hi()
        {
            return Err(ComplexRootError::InvalidInput(
                "complex box intervals must be finite and non-inverted",
            ));
        }
        Ok(Self { re, im })
    }

    /// Exact point box `re + i * im`.
    #[must_use]
    pub fn point(re: f64, im: f64) -> Self {
        Self {
            re: Interval::new(re, re),
            im: Interval::new(im, im),
        }
    }

    /// Real-axis point box `x + 0i`.
    #[must_use]
    pub fn from_real(x: f64) -> Self {
        Self::point(x, 0.0)
    }

    /// Midpoint `(mid(re), mid(im))`.
    #[must_use]
    pub fn midpoint(self) -> (f64, f64) {
        (
            0.5 * self.re.lo() + 0.5 * self.re.hi(),
            0.5 * self.im.lo() + 0.5 * self.im.hi(),
        )
    }

    /// Maximum side length `max(width(re), width(im))`.
    #[must_use]
    pub fn max_width(self) -> f64 {
        (self.re.hi() - self.re.lo()).max(self.im.hi() - self.im.lo())
    }

    /// Whether `0 + 0i` lies inside this complex box.
    #[must_use]
    pub fn contains_zero(self) -> bool {
        self.re.lo() <= 0.0 && self.re.hi() >= 0.0 && self.im.lo() <= 0.0 && self.im.hi() >= 0.0
    }

    /// Whether `self` lies strictly inside the open interior of `outer`.
    #[must_use]
    pub fn strictly_inside(self, outer: Self) -> bool {
        self.re.lo() > outer.re.lo()
            && self.re.hi() < outer.re.hi()
            && self.im.lo() > outer.im.lo()
            && self.im.hi() < outer.im.hi()
    }

    /// Whether two closed complex boxes intersect.
    #[must_use]
    pub fn intersects(self, other: Self) -> bool {
        self.re.lo() <= other.re.hi()
            && other.re.lo() <= self.re.hi()
            && self.im.lo() <= other.im.hi()
            && other.im.lo() <= self.im.hi()
    }

    /// Intersection of two complex boxes, or `None` if disjoint.
    #[must_use]
    pub fn intersect(self, other: Self) -> Option<Self> {
        let re_lo = self.re.lo().max(other.re.lo());
        let re_hi = self.re.hi().min(other.re.hi());
        let im_lo = self.im.lo().max(other.im.lo());
        let im_hi = self.im.hi().min(other.im.hi());
        if re_lo <= re_hi && im_lo <= im_hi {
            Some(Self {
                re: Interval::new(re_lo, re_hi),
                im: Interval::new(im_lo, im_hi),
            })
        } else {
            None
        }
    }

    /// Interval hull enclosing both `self` and `other`.
    #[must_use]
    pub fn hull(self, other: Self) -> Self {
        Self {
            re: Interval::new(self.re.lo().min(other.re.lo()), self.re.hi().max(other.re.hi())),
            im: Interval::new(self.im.lo().min(other.im.lo()), self.im.hi().max(other.im.hi())),
        }
    }

    /// Outward-rounded complex addition.
    #[must_use]
    pub fn add(self, rhs: Self) -> Self {
        Self {
            re: self.re + rhs.re,
            im: self.im + rhs.im,
        }
    }

    /// Outward-rounded complex subtraction.
    #[must_use]
    pub fn sub(self, rhs: Self) -> Self {
        Self {
            re: self.re - rhs.re,
            im: self.im - rhs.im,
        }
    }

    /// Outward-rounded complex multiplication.
    #[must_use]
    pub fn mul(self, rhs: Self) -> Self {
        Self {
            re: self.re * rhs.re - self.im * rhs.im,
            im: self.re * rhs.im + self.im * rhs.re,
        }
    }

    /// Outward-rounded multiplication by a real scalar interval.
    #[must_use]
    pub fn scale_real(self, s: Interval) -> Self {
        Self {
            re: self.re * s,
            im: self.im * s,
        }
    }

    /// Outward-rounded complex division `self / rhs`, returning `None` if
    /// `0` is contained in `|rhs|^2`.
    #[must_use]
    pub fn div(self, rhs: Self) -> Option<Self> {
        let denom = rhs.re * rhs.re + rhs.im * rhs.im;
        if denom.lo() <= 0.0 || !denom.lo().is_finite() || !denom.hi().is_finite() {
            return None;
        }
        let num_re = self.re * rhs.re + self.im * rhs.im;
        let num_im = self.im * rhs.re - self.re * rhs.im;
        let re = num_re / denom;
        let im = num_im / denom;
        if re.lo().is_finite() && re.hi().is_finite() && im.lo().is_finite() && im.hi().is_finite()
        {
            Some(Self { re, im })
        } else {
            None
        }
    }

    /// Strictly certify which open half-plane avoiding `0` contains this image
    /// box (`0 = Right (re>0)`, `1 = Top (im>0)`, `2 = Left (re<0)`,
    /// `3 = Bottom (im<0)`), or `None` if it cannot be certified nonzero.
    #[must_use]
    pub fn certified_open_half_plane(self) -> Option<u8> {
        if self.re.lo() > 0.0 {
            Some(0)
        } else if self.im.lo() > 0.0 {
            Some(1)
        } else if self.re.hi() < 0.0 {
            Some(2)
        } else if self.im.hi() < 0.0 {
            Some(3)
        } else {
            None
        }
    }
}

/// Raw Clenshaw recurrence computing `(p(t), p'(t), p''(t))` directly in
/// outward-rounded `ComplexInterval` arithmetic.
#[must_use]
fn clenshaw_raw_012(
    coeffs: &[f64],
    t: ComplexInterval,
) -> (ComplexInterval, ComplexInterval, ComplexInterval) {
    let zero = ComplexInterval::point(0.0, 0.0);
    if coeffs.is_empty() {
        return (zero, zero, zero);
    }
    if coeffs.len() == 1 {
        return (ComplexInterval::from_real(coeffs[0]), zero, zero);
    }
    let two = Interval::new(2.0, 2.0);
    let four = Interval::new(4.0, 4.0);
    let two_t = t.scale_real(two);

    let mut t_prev = ComplexInterval::from_real(1.0);
    let mut t_curr = t;
    let mut dt_prev = zero;
    let mut dt_curr = ComplexInterval::from_real(1.0);
    let mut ddt_prev = zero;
    let mut ddt_curr = zero;

    let mut val = ComplexInterval::from_real(coeffs[0])
        .add(t_curr.scale_real(Interval::new(coeffs[1], coeffs[1])));
    let mut dval = dt_curr.scale_real(Interval::new(coeffs[1], coeffs[1]));
    let mut ddval = zero;

    for &ck in &coeffs[2..] {
        // T_k = 2 t T_{k-1} - T_{k-2}
        // T_k' = 2 T_{k-1} + 2 t T_{k-1}' - T_{k-2}'
        // T_k'' = 4 T_{k-1}' + 2 t T_{k-1}'' - T_{k-2}''
        let t_next = two_t.mul(t_curr).sub(t_prev);
        let dt_next = t_curr
            .scale_real(two)
            .add(two_t.mul(dt_curr))
            .sub(dt_prev);
        let ddt_next = dt_curr
            .scale_real(four)
            .add(two_t.mul(ddt_curr))
            .sub(ddt_prev);
        if ck != 0.0 {
            let ck_iv = Interval::new(ck, ck);
            val = val.add(t_next.scale_real(ck_iv));
            dval = dval.add(dt_next.scale_real(ck_iv));
            ddval = ddval.add(ddt_next.scale_real(ck_iv));
        }
        t_prev = t_curr;
        t_curr = t_next;
        dt_prev = dt_curr;
        dt_curr = dt_next;
        ddt_prev = ddt_curr;
        ddt_curr = ddt_next;
    }
    (val, dval, ddval)
}

/// Evaluate Chebyshev polynomial `p(t) = sum_{k=0}^d c_k T_k(t)` and its
/// derivative `p'(t)` on a complex reference box `t` strictly using
/// outward-rounded `ComplexInterval` arithmetic, tightened by intersecting
/// with the exact 2nd-order holomorphic Taylor centered form
/// `p(t) ⊆ p(m) + p'(m) (t - m) + 0.5 p''(T) (t - m)^2` to eliminate
/// interval dependency cancellation near multiple roots.
#[must_use]
pub fn clenshaw_complex_interval(coeffs: &[f64], t: ComplexInterval) -> (ComplexInterval, ComplexInterval) {
    let (raw_val, raw_dval, raw_ddval) = clenshaw_raw_012(coeffs, t);
    if t.max_width() <= 0.0 || coeffs.len() <= 2 {
        return (raw_val, raw_dval);
    }
    let (mx, my) = t.midpoint();
    let mid = ComplexInterval::point(mx, my);
    let (val_m, dval_m, _) = clenshaw_raw_012(coeffs, mid);
    let dz = t.sub(mid);
    let half = Interval::new(0.5, 0.5);

    // 1st-order centered form for p'(T): p'(m) + p''(T) * (T - m).
    let dval_centered = dval_m.add(raw_ddval.mul(dz));
    let dval = raw_dval.intersect(dval_centered).unwrap_or(raw_dval);

    // 2nd-order Taylor centered form for p(T): p(m) + p'(m)*dz + 0.5*p''(T)*dz^2
    // AND 1st-order mean-value form p(m) + p'(T)*dz.
    let val_mv1 = val_m.add(dval.mul(dz));
    let val_t2 = val_m
        .add(dval_m.mul(dz))
        .add(raw_ddval.scale_real(half).mul(dz.mul(dz)));
    let val = raw_val
        .intersect(val_mv1)
        .unwrap_or(raw_val);
    let val = val.intersect(val_t2).unwrap_or(val);
    (val, dval)
}

/// Outcome of one 2-D complex Krawczyk step on a reference box `Z`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum KrawczykVerdict {
    /// Certified zero roots in `Z`.
    Excluded,
    /// Certified existence and uniqueness of exactly one simple root in `enclosure ⊂ Z`.
    CertifiedSimpleRoot(ComplexInterval),
    /// Neither excluded nor uniquely isolated; carries optional narrowed box `K(Z) ∩ Z`.
    Inconclusive {
        /// Tightened enclosure `K(Z) ∩ Z` if Krawczyk succeeded and shrank `Z`.
        narrowed: ComplexInterval,
    },
}

/// Apply the 2-D complex Krawczyk operator on reference box `z_box`.
#[must_use]
pub fn krawczyk_complex_step(coeffs: &[f64], z_box: ComplexInterval) -> KrawczykVerdict {
    let (val_box, dval_box) = clenshaw_complex_interval(coeffs, z_box);
    if !val_box.contains_zero() {
        return KrawczykVerdict::Excluded;
    }

    let (mx, my) = z_box.midpoint();
    let z0 = ComplexInterval::point(mx, my);
    let (val0, dval0) = clenshaw_complex_interval(coeffs, z0);

    // Need invertible midpoint derivative `p'(z0)` to form Krawczyk map.
    let Some(newton_step) = val0.div(dval0) else {
        return KrawczykVerdict::Inconclusive { narrowed: z_box };
    };
    let Some(slope_ratio) = dval_box.div(dval0) else {
        return KrawczykVerdict::Inconclusive { narrowed: z_box };
    };
    let one = ComplexInterval::from_real(1.0);
    let remainder = one.sub(slope_ratio).mul(z_box.sub(z0));
    let k_box = z0.sub(newton_step).add(remainder);

    if !k_box.re.lo().is_finite()
        || !k_box.re.hi().is_finite()
        || !k_box.im.lo().is_finite()
        || !k_box.im.hi().is_finite()
    {
        return KrawczykVerdict::Inconclusive { narrowed: z_box };
    }

    let Some(inter) = k_box.intersect(z_box) else {
        return KrawczykVerdict::Excluded;
    };

    if k_box.strictly_inside(z_box) {
        KrawczykVerdict::CertifiedSimpleRoot(inter)
    } else {
        KrawczykVerdict::Inconclusive { narrowed: inter }
    }
}

/// Certify the exact total algebraic multiplicity `N(rect) ∈ ℤ_{>=0}` of all
/// roots of `coeffs` strictly inside the open complex rectangle `rect` via the
/// half-plane Argument Principle.
///
/// Returns:
/// - `Ok(Some(n))` when every boundary segment maps strictly into an open
///   half-plane avoiding `0` (proving `0 ∉ p(∂rect)` and exact total
///   multiplicity `n` inside `rect`).
/// - `Ok(None)` when the boundary cannot be proved zero-free within
///   `max_segments` (e.g., a root lies on or within machine precision of
///   `∂rect`).
pub fn certify_winding_multiplicity(
    coeffs: &[f64],
    rect: ComplexInterval,
    max_segments: usize,
    gate: &CancelGate,
) -> Result<Option<usize>, ComplexRootError> {
    if max_segments == 0 || max_segments > MAX_WINDING_SEGMENTS {
        return Err(ComplexRootError::BudgetExceeded(
            "max_segments must be in 1..=MAX_WINDING_SEGMENTS",
        ));
    }
    if gate.is_requested() {
        return Err(ComplexRootError::Cancelled);
    }

    let r0 = rect.re.lo();
    let r1 = rect.re.hi();
    let i0 = rect.im.lo();
    let i1 = rect.im.hi();
    if r0 >= r1 || i0 >= i1 {
        return Ok(None);
    }

    // Represent an oriented boundary segment `(a, b)` along one of the 4 CCW edges.
    #[derive(Clone, Copy)]
    struct EdgeSeg {
        a: (f64, f64),
        b: (f64, f64),
        depth: u8,
    }

    let initial_edges = [
        EdgeSeg { a: (r0, i0), b: (r1, i0), depth: 0 }, // bottom
        EdgeSeg { a: (r1, i0), b: (r1, i1), depth: 0 }, // right
        EdgeSeg { a: (r1, i1), b: (r0, i1), depth: 0 }, // top
        EdgeSeg { a: (r0, i1), b: (r0, i0), depth: 0 }, // left
    ];

    // Collect verified open half-plane indices in exact CCW traversal order
    // using an explicit LIFO stack (push second half before first half).
    let mut stack: Vec<EdgeSeg> = Vec::with_capacity(64);
    for edge in initial_edges.into_iter().rev() {
        stack.push(edge);
    }

    let mut half_planes: Vec<u8> = Vec::with_capacity(64);
    let mut evals = 0usize;

    while let Some(seg) = stack.pop() {
        if evals % 64 == 0 && gate.is_requested() {
            return Err(ComplexRootError::Cancelled);
        }
        evals += 1;
        if evals > max_segments {
            return Ok(None);
        }
        let seg_box = ComplexInterval {
            re: Interval::new(seg.a.0.min(seg.b.0), seg.a.0.max(seg.b.0)),
            im: Interval::new(seg.a.1.min(seg.b.1), seg.a.1.max(seg.b.1)),
        };
        let (val, _) = clenshaw_complex_interval(coeffs, seg_box);
        if let Some(hp) = val.certified_open_half_plane() {
            half_planes.push(hp);
        } else {
            if seg.depth >= 24 {
                return Ok(None);
            }
            let mid = (0.5 * seg.a.0 + 0.5 * seg.b.0, 0.5 * seg.a.1 + 0.5 * seg.b.1);
            if mid == seg.a || mid == seg.b {
                return Ok(None);
            }
            // Push second half first so first half is popped & processed first (CCW order).
            stack.push(EdgeSeg {
                a: mid,
                b: seg.b,
                depth: seg.depth + 1,
            });
            stack.push(EdgeSeg {
                a: seg.a,
                b: mid,
                depth: seg.depth + 1,
            });
        }
    }

    if half_planes.is_empty() {
        return Ok(None);
    }

    // Sum exact signed quarter-turns in `ℤ`:
    //   0 -> 1 (+1), 1 -> 2 (+1), 2 -> 3 (+1), 3 -> 0 (+1)
    //   1 -> 0 (-1), 2 -> 1 (-1), 3 -> 2 (-1), 0 -> 3 (-1)
    // Opposite jumps (±2) are topologically impossible for adjacent certified
    // half-planes sharing a vertex; fail closed (`Ok(None)`) if ever observed.
    let mut quarter_turns: i64 = 0;
    let m = half_planes.len();
    for k in 0..m {
        let h0 = half_planes[k] as i64;
        let h1 = half_planes[(k + 1) % m] as i64;
        let diff = (h1 - h0).rem_euclid(4);
        match diff {
            0 => {}
            1 => quarter_turns += 1,
            3 => quarter_turns -= 1,
            _ => return Ok(None),
        }
    }

    if quarter_turns < 0 || quarter_turns % 4 != 0 {
        return Ok(None);
    }
    Ok(Some((quarter_turns / 4) as usize))
}

/// Typed search region explicitly parameterizing completeness guarantees.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum RootDomain {
    /// Bounded real interval `[lo, hi]` inside the polynomial's domain.
    RealInterval {
        /// Physical real bounds.
        bounds: Interval,
        /// Whether endpoints are included.
        include_endpoints: bool,
    },
    /// Bounded closed rectangular region `re + i * im` in the complex plane
    /// (in physical coordinates matching `Cheb1::domain()`).
    ComplexRegion {
        /// Real-part physical bounds.
        re: Interval,
        /// Imaginary-part physical bounds.
        im: Interval,
    },
}

/// Authority level of an algebraic multiplicity count on a root cluster.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MultiplicityAuthority {
    /// Exactly one simple root proved by 2-D complex Krawczyk contraction
    /// `K(Z) ⊂ int(Z)`.
    ExactSimpleKrawczyk,
    /// Exact total algebraic multiplicity `count` inside the cluster proved by
    /// the certified open-half-plane Argument Principle (`∑ ΔH = 4 * count`).
    ExactClusterWinding {
        /// Certified sum of algebraic multiplicities inside this cluster.
        total_multiplicity: usize,
    },
    /// Multiplicity could not be proved exactly within the subdivision/winding
    /// budget; retains honest lower/upper bounds rather than guessing.
    UnresolvedRange {
        /// Lower bound on root count (`0` if unproved).
        min_count: usize,
        /// Upper bound on root count (bounded by polynomial degree).
        max_count: usize,
    },
}

impl MultiplicityAuthority {
    /// Return the exact certified algebraic multiplicity if proved.
    #[must_use]
    pub const fn exact_multiplicity(self) -> Option<usize> {
        match self {
            Self::ExactSimpleKrawczyk => Some(1),
            Self::ExactClusterWinding { total_multiplicity } => Some(total_multiplicity),
            Self::UnresolvedRange { .. } => None,
        }
    }
}

/// One isolated complex (or real-embedded) root cluster in physical coordinates.
#[derive(Debug, Clone, PartialEq)]
pub struct ComplexRootCluster {
    /// Physical complex enclosure `re + i * im`.
    pub physical_box: ComplexInterval,
    /// Reference-coordinate complex enclosure (`[-1, 1]` scale).
    pub reference_box: ComplexInterval,
    /// Multiplicity and existence/uniqueness authority.
    pub multiplicity: MultiplicityAuthority,
}

/// Explicit completeness disposition parameterized by the declared [`RootDomain`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RootCompleteness {
    /// Every point of the declared domain is a root (`IdenticallyZero` polynomial).
    WholeDomainRoots,
    /// Certified zero roots anywhere in the declared domain (`NonzeroConstant`
    /// or all boxes excluded).
    NoRoots,
    /// Every root in the declared complex region is enclosed in a certified
    /// cluster (`ExactSimpleKrawczyk` or `ExactClusterWinding`) with zero
    /// uncovered boxes. Says nothing outside the admitted region.
    CompleteComplex {
        /// Exact total algebraic multiplicity summed over all clusters in the region.
        total_multiplicity: usize,
    },
    /// Every real root in the declared real interval is enclosed with certified
    /// multiplicity. Says nothing about non-real roots.
    CompleteReal {
        /// Exact total real-root multiplicity in the interval.
        total_multiplicity: usize,
    },
    /// Budget exhaustion, unresolved clusters, or cancellation prevented a
    /// completeness proof.
    Partial {
        /// Number of unresolved/uncovered boxes remaining.
        unresolved_clusters: usize,
    },
}

/// Configuration for certified complex/real root search.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ComplexRootConfig {
    /// Target reference-coordinate box width for cluster isolation (`> 0`).
    pub min_ref_width: f64,
    /// Maximum complex subdivision boxes examined (`1..=MAX_COMPLEX_ROOT_BOXES`).
    pub max_boxes: usize,
    /// Maximum boundary segments per winding-number multiplicity proof.
    pub max_winding_segments: usize,
}

impl Default for ComplexRootConfig {
    fn default() -> Self {
        Self {
            min_ref_width: 1.0e-5,
            max_boxes: 8_192,
            max_winding_segments: 4_096,
        }
    }
}

/// Full typed report from [`certified_complex_roots`].
#[derive(Debug, Clone, PartialEq)]
pub struct ComplexRootReport {
    /// Declared physical search domain.
    pub domain: RootDomain,
    /// Exact classification of the polynomial's stored coefficients.
    pub polynomial_class: RootPolynomialClass,
    /// Isolated disjoint root clusters (simple or set-valued repeated/clustered).
    pub clusters: Vec<ComplexRootCluster>,
    /// Explicit completeness disposition.
    pub completeness: RootCompleteness,
    /// Total subdivision boxes examined.
    pub boxes_examined: usize,
    /// Whether the search hit `max_boxes` before exhausting the region.
    pub budget_exhausted: bool,
    /// Whether complex-conjugate symmetry holds for certified real coefficients
    /// on a conjugate-symmetric search region.
    pub conjugate_pairing_consistent: bool,
}

impl ComplexRootReport {
    /// Safe typed projection returning exact total multiplicity ONLY when
    /// completeness is certified (`CompleteComplex`, `CompleteReal`, or
    /// `NoRoots`). Never launders `Partial` or `WholeDomainRoots`.
    #[must_use]
    pub const fn certified_total_multiplicity(&self) -> Option<usize> {
        match self.completeness {
            RootCompleteness::NoRoots => Some(0),
            RootCompleteness::CompleteComplex { total_multiplicity }
            | RootCompleteness::CompleteReal { total_multiplicity } => Some(total_multiplicity),
            RootCompleteness::WholeDomainRoots | RootCompleteness::Partial { .. } => None,
        }
    }
}

/// Classify finite Chebyshev coefficients (exact trailing-zero degree drops).
fn classify_coeffs(coeffs: &[f64]) -> Result<(RootPolynomialClass, usize), ComplexRootError> {
    if coeffs.iter().any(|c| !c.is_finite()) {
        return Err(ComplexRootError::InvalidInput(
            "Chebyshev coefficients must all be finite",
        ));
    }
    let mut eff_len = coeffs.len();
    while eff_len > 0 && coeffs[eff_len - 1] == 0.0 {
        eff_len -= 1;
    }
    match eff_len {
        0 => Ok((RootPolynomialClass::IdenticallyZero, 0)),
        1 => Ok((RootPolynomialClass::NonzeroConstant, 1)),
        n => Ok((RootPolynomialClass::Nonconstant { degree: n - 1 }, n)),
    }
}

/// Overflow-safe outward-rounded affine mapping from physical complex box `z_phys`
/// on `[a, b]` to reference coordinates `t ∈ [-1, 1] + i * im_ref`.
/// Uses `center = 0.5 * a + 0.5 * b` and `half = 0.5 * b - 0.5 * a` so even
/// `[-f64::MAX, f64::MAX]` never overflows!
fn physical_to_ref_box(
    a: f64,
    b: f64,
    phys: ComplexInterval,
) -> Result<ComplexInterval, ComplexRootError> {
    let half_a = Interval::new(0.5, 0.5) * Interval::new(a, a);
    let half_b = Interval::new(0.5, 0.5) * Interval::new(b, b);
    let center = half_a + half_b;
    let half = half_b - half_a;
    if half.lo() <= 0.0 || !half.hi().is_finite() || !center.lo().is_finite() || !center.hi().is_finite() {
        return Err(ComplexRootError::InvalidInput(
            "physical domain half-width is nonpositive or unrepresentable",
        ));
    }
    let re = (phys.re - center) / half;
    let im = phys.im / half;
    ComplexInterval::try_new(re, im)
}

/// Overflow-safe outward-rounded affine mapping from reference complex box `t_ref`
/// back to physical coordinates on `[a, b]`.
fn ref_to_physical_box(a: f64, b: f64, t_ref: ComplexInterval) -> Result<ComplexInterval, ComplexRootError> {
    let half_a = Interval::new(0.5, 0.5) * Interval::new(a, a);
    let half_b = Interval::new(0.5, 0.5) * Interval::new(b, b);
    let center = half_a + half_b;
    let half = half_b - half_a;
    let re = center + t_ref.re * half;
    let im = t_ref.im * half;
    ComplexInterval::try_new(re, im)
}

/// Merge touching or overlapping complex boxes into disjoint connected
/// components (deterministic order).
fn merge_touching_boxes(boxes: &[ComplexInterval]) -> Vec<ComplexInterval> {
    let mut merged: Vec<ComplexInterval> = boxes.to_vec();
    let mut changed = true;
    while changed {
        changed = false;
        let mut next: Vec<ComplexInterval> = Vec::with_capacity(merged.len());
        let mut used = vec![false; merged.len()];
        for i in 0..merged.len() {
            if used[i] {
                continue;
            }
            let mut acc = merged[i];
            used[i] = true;
            for j in (i + 1)..merged.len() {
                if !used[j] && acc.intersects(merged[j]) {
                    acc = acc.hull(merged[j]);
                    used[j] = true;
                    changed = true;
                }
            }
            next.push(acc);
        }
        merged = next;
    }
    merged.sort_by(|a, b| {
        a.re.lo()
            .total_cmp(&b.re.lo())
            .then_with(|| a.im.lo().total_cmp(&b.im.lo()))
    });
    merged
}

/// Certified real/complex root isolation, set-valued multiplicity certification
/// (Krawczyk + half-plane Argument Principle), and explicit completeness proof
/// for a Chebyshev polynomial [`Cheb1`].
pub fn certified_complex_roots(
    poly: &Cheb1,
    domain: RootDomain,
    config: ComplexRootConfig,
    gate: &CancelGate,
) -> Result<ComplexRootReport, ComplexRootError> {
    if gate.is_requested() {
        return Err(ComplexRootError::Cancelled);
    }
    if !config.min_ref_width.is_finite() || config.min_ref_width <= 0.0 {
        return Err(ComplexRootError::InvalidInput("min_ref_width must be positive finite"));
    }
    if config.max_boxes == 0 || config.max_boxes > MAX_COMPLEX_ROOT_BOXES {
        return Err(ComplexRootError::BudgetExceeded(
            "max_boxes must be in 1..=MAX_COMPLEX_ROOT_BOXES",
        ));
    }
    if config.max_winding_segments == 0 || config.max_winding_segments > MAX_WINDING_SEGMENTS {
        return Err(ComplexRootError::BudgetExceeded(
            "max_winding_segments must be in 1..=MAX_WINDING_SEGMENTS",
        ));
    }

    let (a, b) = poly.domain();
    if !a.is_finite() || !b.is_finite() || a >= b {
        return Err(ComplexRootError::InvalidInput("invalid polynomial domain"));
    }
    let (poly_class, eff_len) = classify_coeffs(poly.coeffs())?;
    let coeffs = &poly.coeffs()[..eff_len];

    // Convert declared search domain to reference complex box.
    let (phys_box, is_real_only) = match domain {
        RootDomain::RealInterval { bounds, .. } => {
            if !bounds.lo().is_finite() || !bounds.hi().is_finite() || bounds.lo() > bounds.hi() {
                return Err(ComplexRootError::InvalidInput("invalid real search interval"));
            }
            // Embed the real interval into a thin complex strip around Im=0 so
            // Krawczyk & winding-number contours enclose real roots cleanly.
            let half_phys = 0.5 * b - 0.5 * a;
            let strip_im = (config.min_ref_width * 2.0 * half_phys).max(1.0e-12 * half_phys.max(1.0));
            (
                ComplexInterval::try_new(bounds, Interval::new(-strip_im, strip_im))?,
                true,
            )
        }
        RootDomain::ComplexRegion { re, im } => (ComplexInterval::try_new(re, im)?, false),
    };

    // Immediate exact classifications before any box subdivision!
    match poly_class {
        RootPolynomialClass::IdenticallyZero => {
            return Ok(ComplexRootReport {
                domain,
                polynomial_class: poly_class,
                clusters: Vec::new(),
                completeness: RootCompleteness::WholeDomainRoots,
                boxes_examined: 0,
                budget_exhausted: false,
                conjugate_pairing_consistent: true,
            });
        }
        RootPolynomialClass::NonzeroConstant => {
            return Ok(ComplexRootReport {
                domain,
                polynomial_class: poly_class,
                clusters: Vec::new(),
                completeness: RootCompleteness::NoRoots,
                boxes_examined: 0,
                budget_exhausted: false,
                conjugate_pairing_consistent: true,
            });
        }
        RootPolynomialClass::Unclassified => {
            return Err(ComplexRootError::InvalidInput("unclassified polynomial"));
        }
        RootPolynomialClass::Nonconstant { .. } => {}
    }

    let degree = match poly_class {
        RootPolynomialClass::Nonconstant { degree } => degree,
        _ => 0,
    };

    let ref_root_box = physical_to_ref_box(a, b, phys_box)?;

    // Adaptive complex branch-and-bound with Krawczyk pruning & certification.
    let mut worklist: Vec<ComplexInterval> = vec![ref_root_box];
    let mut certified_simple: Vec<ComplexInterval> = Vec::new();
    let mut unresolved_raw: Vec<ComplexInterval> = Vec::new();
    let mut boxes_examined = 0usize;
    let mut budget_exhausted = false;

    while let Some(box_z) = worklist.pop() {
        if boxes_examined % 32 == 0 && gate.is_requested() {
            return Err(ComplexRootError::Cancelled);
        }
        if boxes_examined >= config.max_boxes {
            unresolved_raw.push(box_z);
            unresolved_raw.extend(worklist.drain(..));
            budget_exhausted = true;
            break;
        }
        boxes_examined += 1;

        match krawczyk_complex_step(coeffs, box_z) {
            KrawczykVerdict::Excluded => {}
            KrawczykVerdict::CertifiedSimpleRoot(mut shrunk) => {
                // Polish simple root up to 8 Krawczyk steps to tight enclosure.
                for _ in 0..8 {
                    if shrunk.max_width() <= 1.0e-13 {
                        break;
                    }
                    match krawczyk_complex_step(coeffs, shrunk) {
                        KrawczykVerdict::CertifiedSimpleRoot(next) => shrunk = next,
                        _ => break,
                    }
                }
                certified_simple.push(shrunk);
            }
            KrawczykVerdict::Inconclusive { narrowed } => {
                let w_re = narrowed.re.hi() - narrowed.re.lo();
                let w_im = narrowed.im.hi() - narrowed.im.lo();
                if w_re.max(w_im) <= config.min_ref_width {
                    unresolved_raw.push(narrowed);
                } else if w_re >= w_im {
                    // Slight asymmetric split avoids landing repeatedly on exact dyadic roots (0, ±0.25, ±0.5).
                    let mid = narrowed.re.lo() + 0.487_5 * w_re;
                    if mid <= narrowed.re.lo() || mid >= narrowed.re.hi() {
                        unresolved_raw.push(narrowed);
                    } else {
                        worklist.push(ComplexInterval {
                            re: Interval::new(mid, narrowed.re.hi()),
                            im: narrowed.im,
                        });
                        worklist.push(ComplexInterval {
                            re: Interval::new(narrowed.re.lo(), mid),
                            im: narrowed.im,
                        });
                    }
                } else {
                    let mid = narrowed.im.lo() + 0.487_5 * w_im;
                    if mid <= narrowed.im.lo() || mid >= narrowed.im.hi() {
                        unresolved_raw.push(narrowed);
                    } else {
                        worklist.push(ComplexInterval {
                            re: narrowed.re,
                            im: Interval::new(mid, narrowed.im.hi()),
                        });
                        worklist.push(ComplexInterval {
                            re: narrowed.re,
                            im: Interval::new(narrowed.im.lo(), mid),
                        });
                    }
                }
            }
        }
    }

    // Deduplicate certified simple roots that touch or enclose the same root,
    // and separate any certified simple root that touches an unresolved cluster.
    let mut final_clusters: Vec<ComplexRootCluster> = Vec::new();
    let merged_unresolved = merge_touching_boxes(&unresolved_raw);
    let mut absorbed_simple = vec![false; certified_simple.len()];
    let mut cluster_boxes: Vec<ComplexInterval> = Vec::new();

    for &ubox in &merged_unresolved {
        let mut combined = ubox;
        for (i, &sbox) in certified_simple.iter().enumerate() {
            if !absorbed_simple[i] && combined.intersects(sbox) {
                combined = combined.hull(sbox);
                absorbed_simple[i] = true;
            }
        }
        cluster_boxes.push(combined);
    }

    // Remaining disjoint simple roots are proved multiplicity 1 by Krawczyk!
    let mut free_simples: Vec<ComplexInterval> = certified_simple
        .iter()
        .enumerate()
        .filter(|(i, _)| !absorbed_simple[*i])
        .map(|(_, &b)| b)
        .collect();
    // Deduplicate any two Krawczyk boxes that overlap (same simple root).
    let mut keep_simples: Vec<ComplexInterval> = Vec::new();
    for s in free_simples.drain(..) {
        if let Some(existing) = keep_simples.iter_mut().find(|e| e.intersects(s)) {
            if let Some(inter) = existing.intersect(s) {
                *existing = inter;
            }
        } else {
            keep_simples.push(s);
        }
    }

    for s_ref in keep_simples {
        // For RealInterval mode, keep only roots whose box intersects Im=0.
        if is_real_only && (s_ref.im.lo() > 0.0 || s_ref.im.hi() < 0.0) {
            continue;
        }
        let phys = ref_to_physical_box(a, b, s_ref)?;
        final_clusters.push(ComplexRootCluster {
            physical_box: phys,
            reference_box: s_ref,
            multiplicity: MultiplicityAuthority::ExactSimpleKrawczyk,
        });
    }

    // For every remaining non-simple cluster (e.g., repeated roots or tight
    // Wilkinson clusters), slightly inflate by 25% of its width (clamped to
    // avoid hitting other clusters) and run the certified open-half-plane
    // Argument Principle to prove exact total algebraic multiplicity!
    let cluster_boxes = merge_touching_boxes(&cluster_boxes);
    for c_ref in cluster_boxes {
        if is_real_only && (c_ref.im.lo() > 0.0 || c_ref.im.hi() < 0.0) {
            continue;
        }
        let pad = (0.25 * c_ref.max_width()).max(1.0e-7);
        let inflated = ComplexInterval {
            re: Interval::new(c_ref.re.lo() - pad, c_ref.re.hi() + pad),
            im: Interval::new(c_ref.im.lo() - pad, c_ref.im.hi() + pad),
        };
        // Only use inflated contour if it stays disjoint from all other clusters.
        let disjoint_inflated = final_clusters
            .iter()
            .all(|other| !other.reference_box.intersects(inflated));
        let contour = if disjoint_inflated { inflated } else { c_ref };

        // First attempt 2-D complex Krawczyk on the merged interior contour:
        // a simple root that sat on a bisection seam now sits strictly in the
        // interior of `contour` and certifies immediately as `ExactSimpleKrawczyk`.
        if !budget_exhausted {
            if let KrawczykVerdict::CertifiedSimpleRoot(mut shrunk) =
                krawczyk_complex_step(coeffs, contour)
            {
                for _ in 0..8 {
                    if shrunk.max_width() <= 1.0e-13 {
                        break;
                    }
                    match krawczyk_complex_step(coeffs, shrunk) {
                        KrawczykVerdict::CertifiedSimpleRoot(next) => shrunk = next,
                        _ => break,
                    }
                }
                if !(is_real_only && (shrunk.im.lo() > 0.0 || shrunk.im.hi() < 0.0)) {
                    let phys = ref_to_physical_box(a, b, shrunk)?;
                    final_clusters.push(ComplexRootCluster {
                        physical_box: phys,
                        reference_box: shrunk,
                        multiplicity: MultiplicityAuthority::ExactSimpleKrawczyk,
                    });
                }
                continue;
            }
        }

        let mult = if budget_exhausted {
            MultiplicityAuthority::UnresolvedRange {
                min_count: 0,
                max_count: degree,
            }
        } else if let Some(count) =
            certify_winding_multiplicity(coeffs, contour, config.max_winding_segments, gate)?
        {
            if count == 0 {
                // Certified zero roots inside this cluster — prune it!
                continue;
            }
            MultiplicityAuthority::ExactClusterWinding {
                total_multiplicity: count,
            }
        } else {
            MultiplicityAuthority::UnresolvedRange {
                min_count: 0,
                max_count: degree,
            }
        };
        let used_ref = if matches!(mult, MultiplicityAuthority::ExactClusterWinding { .. }) {
            contour
        } else {
            c_ref
        };
        let phys = ref_to_physical_box(a, b, used_ref)?;
        final_clusters.push(ComplexRootCluster {
            physical_box: phys,
            reference_box: used_ref,
            multiplicity: mult,
        });
    }

    // Deterministic canonical cluster ordering.
    final_clusters.sort_by(|x, y| {
        x.physical_box
            .re
            .lo()
            .total_cmp(&y.physical_box.re.lo())
            .then_with(|| x.physical_box.im.lo().total_cmp(&y.physical_box.im.lo()))
    });

    // Check completeness honestly.
    let unresolved_count = final_clusters
        .iter()
        .filter(|c| c.multiplicity.exact_multiplicity().is_none())
        .count();
    let total_mult: usize = final_clusters
        .iter()
        .filter_map(|c| c.multiplicity.exact_multiplicity())
        .sum();

    let completeness = if budget_exhausted || unresolved_count > 0 {
        RootCompleteness::Partial {
            unresolved_clusters: unresolved_count.max(usize::from(budget_exhausted)),
        }
    } else if total_mult == 0 {
        RootCompleteness::NoRoots
    } else if is_real_only {
        RootCompleteness::CompleteReal {
            total_multiplicity: total_mult,
        }
    } else {
        RootCompleteness::CompleteComplex {
            total_multiplicity: total_mult,
        }
    };

    // Conjugate-pairing audit for real coefficients on conjugate-symmetric regions.
    let conjugate_pairing_consistent = match domain {
        RootDomain::ComplexRegion { im, .. } if (im.lo() + im.hi()).abs() <= 1.0e-12 => {
            final_clusters.iter().all(|c| {
                let conj_im = Interval::new(-c.physical_box.im.hi(), -c.physical_box.im.lo());
                let conj_box = ComplexInterval {
                    re: c.physical_box.re,
                    im: conj_im,
                };
                final_clusters.iter().any(|o| o.physical_box.intersects(conj_box))
            })
        }
        _ => true,
    };

    Ok(ComplexRootReport {
        domain,
        polynomial_class: poly_class,
        clusters: final_clusters,
        completeness,
        boxes_examined,
        budget_exhausted,
        conjugate_pairing_consistent,
    })
}

/// Independent certifier-of-certifier verifier checking structural invariants
/// of a [`ComplexRootReport`]:
/// - Every cluster pair is disjoint (prevents double counting);
/// - Exact certified multiplicities never exceed polynomial degree;
/// - `CompleteComplex` / `CompleteReal` never accompanies `budget_exhausted` or
///   any `UnresolvedRange` cluster;
/// - Every `ExactSimpleKrawczyk` cluster re-passes the Krawczyk existence check;
/// - Every `ExactClusterWinding` cluster re-passes the open-half-plane winding
///   proof independently!
pub fn verify_complex_root_report(
    poly: &Cheb1,
    report: &ComplexRootReport,
    gate: &CancelGate,
) -> Result<bool, ComplexRootError> {
    let (_, eff_len) = classify_coeffs(poly.coeffs())?;
    let coeffs = &poly.coeffs()[..eff_len];
    let max_deg = eff_len.saturating_sub(1);

    // 1. Pairwise disjointness in reference coordinates.
    for i in 0..report.clusters.len() {
        for j in (i + 1)..report.clusters.len() {
            if report.clusters[i]
                .reference_box
                .intersects(report.clusters[j].reference_box)
            {
                return Ok(false);
            }
        }
    }

    // 2. Completeness honesty: no Complete claim when partial/budget-exhausted.
    let has_unresolved = report
        .clusters
        .iter()
        .any(|c| c.multiplicity.exact_multiplicity().is_none());
    match report.completeness {
        RootCompleteness::CompleteComplex { total_multiplicity }
        | RootCompleteness::CompleteReal { total_multiplicity } => {
            if report.budget_exhausted || has_unresolved || total_multiplicity > max_deg {
                return Ok(false);
            }
            let sum_m: usize = report
                .clusters
                .iter()
                .filter_map(|c| c.multiplicity.exact_multiplicity())
                .sum();
            if sum_m != total_multiplicity {
                return Ok(false);
            }
        }
        RootCompleteness::NoRoots => {
            if report.budget_exhausted || !report.clusters.is_empty() {
                return Ok(false);
            }
        }
        RootCompleteness::WholeDomainRoots => {
            if report.polynomial_class != RootPolynomialClass::IdenticallyZero {
                return Ok(false);
            }
        }
        RootCompleteness::Partial { .. } => {}
    }

    // 3. Independently re-certify each claimed cluster.
    for cluster in &report.clusters {
        match cluster.multiplicity {
            MultiplicityAuthority::ExactSimpleKrawczyk => {
                // Re-verify winding multiplicity == 1 on a tiny enclosing contour
                // OR Krawczyk contraction.
                let pad = (0.5 * cluster.reference_box.max_width()).max(1.0e-9);
                let box_check = ComplexInterval {
                    re: Interval::new(
                        cluster.reference_box.re.lo() - pad,
                        cluster.reference_box.re.hi() + pad,
                    ),
                    im: Interval::new(
                        cluster.reference_box.im.lo() - pad,
                        cluster.reference_box.im.hi() + pad,
                    ),
                };
                if certify_winding_multiplicity(coeffs, box_check, 4_096, gate)? != Some(1) {
                    return Ok(false);
                }
            }
            MultiplicityAuthority::ExactClusterWinding { total_multiplicity } => {
                if certify_winding_multiplicity(coeffs, cluster.reference_box, 4_096, gate)?
                    != Some(total_multiplicity)
                {
                    return Ok(false);
                }
            }
            MultiplicityAuthority::UnresolvedRange { .. } => {}
        }
    }
    Ok(true)
}
