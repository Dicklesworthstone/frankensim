//! Certified geometric moments (bead rjnd, E1 query upgrades, part 1).
//!
//! Rigorous enclosures of volume, first moments, and origin-referenced
//! second moments of the region presented by a chart, computed by
//! certified cell classification over the chart's exact-distance field
//! (the [`TraceStepClaim::ExactDistance`] capability). The pattern
//! generalizes fs-geocon's `volume_certified`: cells whose inflated
//! distance enclosure proves them inside contribute exact closed-form
//! box integrals with outward rounding; cells straddling the boundary
//! contribute conservative brackets; everything else contributes
//! nothing. A chart that cannot certify its field REFUSES instead of
//! guessing, per the capability-routing doctrine.
//!
//! Geometry never knows materials: these are unit-density geometric
//! integrals. Rigid-body mass properties are minted downstream by
//! combining [`GeometricMoments`] with a density receipt (fs-matdb),
//! and inertia about other frames follows from [`GeometricMoments::
//! translated`], whose covariance laws are outward-rounded exact
//! identities.

use crate::hull::ConvexHull;
use crate::{ContactInflation, QueryError};
use core::fmt;
use fs_evidence::{NumericalCertificate, NumericalKind};
use fs_exec::Cx;
use fs_geom::{Aabb, Chart, TraceStepClaim};
use fs_math::dd::Dd;
use fs_rep_mesh::Soup;

/// Hard bound on quadrature cells per moments call: refusal, not
/// truncation, beyond this (the caller owns coarsening or splitting).
pub const MAX_MOMENT_CELLS: u64 = 1 << 22;

/// Cancellation-poll stride in cells.
const CHECKPOINT_STRIDE: u64 = 256;

/// One outward-rounded scalar enclosure `[lo, hi]` of a real integral.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MomentEnclosure {
    /// Certified lower bound.
    pub lo: f64,
    /// Certified upper bound.
    pub hi: f64,
}

impl MomentEnclosure {
    const ZERO: MomentEnclosure = MomentEnclosure { lo: 0.0, hi: 0.0 };

    /// Whether the enclosure contains `value`.
    #[must_use]
    pub fn contains(&self, value: f64) -> bool {
        self.lo <= value && value <= self.hi
    }

    /// Enclosure width (`hi - lo`, rounded up).
    #[must_use]
    pub fn width(&self) -> f64 {
        (self.hi - self.lo).next_up()
    }

    /// Whether two enclosures of the same real value are consistent
    /// (a sound metamorphic: both contain the truth, so they overlap).
    #[must_use]
    pub fn overlaps(&self, other: &MomentEnclosure) -> bool {
        self.lo <= other.hi && other.lo <= self.hi
    }

    fn add(self, other: MomentEnclosure) -> MomentEnclosure {
        MomentEnclosure {
            lo: (self.lo + other.lo).next_down(),
            hi: (self.hi + other.hi).next_up(),
        }
    }

    /// Interval product, outward rounded (general signs).
    fn mul(self, other: MomentEnclosure) -> MomentEnclosure {
        let products = [
            self.lo * other.lo,
            self.lo * other.hi,
            self.hi * other.lo,
            self.hi * other.hi,
        ];
        let mut lo = f64::INFINITY;
        let mut hi = f64::NEG_INFINITY;
        for p in products {
            lo = lo.min(p);
            hi = hi.max(p);
        }
        MomentEnclosure {
            lo: lo.next_down(),
            hi: hi.next_up(),
        }
    }

    fn scalar(value: f64) -> MomentEnclosure {
        MomentEnclosure {
            lo: value.next_down().next_down(),
            hi: value.next_up().next_up(),
        }
    }
}

/// Origin-referenced second-moment enclosures (the inertia integrand
/// family `∫ x_i x_j dV`, NOT the inertia tensor itself).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SecondMoments {
    /// `∫ x² dV`.
    pub xx: MomentEnclosure,
    /// `∫ y² dV`.
    pub yy: MomentEnclosure,
    /// `∫ z² dV`.
    pub zz: MomentEnclosure,
    /// `∫ x·y dV`.
    pub xy: MomentEnclosure,
    /// `∫ x·z dV`.
    pub xz: MomentEnclosure,
    /// `∫ y·z dV`.
    pub yz: MomentEnclosure,
}

/// Certified unit-density geometric moments of a chart's region.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GeometricMoments {
    /// `∫ 1 dV` enclosure.
    pub volume: MomentEnclosure,
    /// `[∫x dV, ∫y dV, ∫z dV]` enclosures.
    pub first: [MomentEnclosure; 3],
    /// Origin-referenced second-moment enclosures.
    pub second: SecondMoments,
    /// Requested cell-spacing bound the grid honored.
    pub h: f64,
    /// Cells proven fully inside.
    pub sure_cells: u64,
    /// Boundary-straddling cells bracketed conservatively.
    pub band_cells: u64,
}

impl GeometricMoments {
    /// Center-of-mass enclosure `first / volume` per axis.
    ///
    /// # Errors
    /// [`QueryError::MomentsVolumeUnproven`] unless the certified
    /// volume lower bound is strictly positive (a region that may be
    /// empty has no certifiable center).
    pub fn com_enclosure(&self) -> Result<[MomentEnclosure; 3], QueryError> {
        if !(self.volume.lo.is_finite() && self.volume.lo > 0.0) {
            return Err(QueryError::MomentsVolumeUnproven {
                volume_lo: self.volume.lo,
            });
        }
        let inv = MomentEnclosure {
            lo: (1.0 / self.volume.hi).next_down(),
            hi: (1.0 / self.volume.lo).next_up(),
        };
        Ok([
            self.first[0].mul(inv),
            self.first[1].mul(inv),
            self.first[2].mul(inv),
        ])
    }

    /// Exact translation covariance, outward rounded: the moments of
    /// the same region shifted by `d` (equivalently, of the original
    /// region measured in a frame whose origin moved by `-d`). The
    /// parallel-axis law is the diagonal of this identity:
    /// `∫(x+dx)² = ∫x² + 2·dx·∫x + dx²·V`.
    #[must_use]
    pub fn translated(&self, d: [f64; 3]) -> GeometricMoments {
        let dx = MomentEnclosure::scalar(d[0]);
        let dy = MomentEnclosure::scalar(d[1]);
        let dz = MomentEnclosure::scalar(d[2]);
        let two = MomentEnclosure { lo: 2.0, hi: 2.0 };
        let first = [
            self.first[0].add(dx.mul(self.volume)),
            self.first[1].add(dy.mul(self.volume)),
            self.first[2].add(dz.mul(self.volume)),
        ];
        let diag = |m: MomentEnclosure, m1: MomentEnclosure, dd: MomentEnclosure| {
            m.add(two.mul(dd).mul(m1)).add(dd.mul(dd).mul(self.volume))
        };
        let cross = |m: MomentEnclosure,
                     ma: MomentEnclosure,
                     mb: MomentEnclosure,
                     da: MomentEnclosure,
                     db: MomentEnclosure| {
            m.add(da.mul(mb))
                .add(db.mul(ma))
                .add(da.mul(db).mul(self.volume))
        };
        GeometricMoments {
            volume: self.volume,
            first,
            second: SecondMoments {
                xx: diag(self.second.xx, self.first[0], dx),
                yy: diag(self.second.yy, self.first[1], dy),
                zz: diag(self.second.zz, self.first[2], dz),
                xy: cross(self.second.xy, self.first[0], self.first[1], dx, dy),
                xz: cross(self.second.xz, self.first[0], self.first[2], dx, dz),
                yz: cross(self.second.yz, self.first[1], self.first[2], dy, dz),
            },
            h: self.h,
            sure_cells: self.sure_cells,
            band_cells: self.band_cells,
        }
    }
}

struct MomentAccumulator {
    volume: MomentEnclosure,
    first: [MomentEnclosure; 3],
    diag: [MomentEnclosure; 3],
    cross: [MomentEnclosure; 3],
}

/// Certified geometric moments of `chart`'s region over `domain`.
///
/// `domain` must contain the chart's declared support box: moments are
/// claims about the WHOLE region, so a domain that could exclude part
/// of it refuses instead of silently integrating a subset. `h` bounds
/// the cell spacing; the grid uses `ceil(extent/h)` cells per axis.
///
/// # Errors
/// [`QueryError::MomentsUncertifiedChart`] unless the chart claims
/// `ExactDistance`; [`QueryError::MomentsInvalidDomain`] for
/// non-finite/inverted domains or a domain that does not contain the
/// chart support; [`QueryError::MomentsInvalidSpacing`] for a
/// non-finite or non-positive `h`; [`QueryError::MomentsExcessiveWork`]
/// beyond [`MAX_MOMENT_CELLS`]; [`QueryError::MomentsInvalidSample`]
/// when a sample's enclosure is missing, non-finite, inverted, or only
/// Estimate/NoClaim class; [`QueryError::Cancelled`] on cancellation.
pub fn geometric_moments(
    chart: &dyn Chart,
    domain: &Aabb,
    h: f64,
    cx: &Cx<'_>,
) -> Result<GeometricMoments, QueryError> {
    geometric_moments_with_inflation(chart, domain, h, cx, ContactInflation::exact_zero())
}

/// Certified moments with a proof-bearing absolute representation error added
/// to every cell's exact-distance classification radius.
///
/// The uncertainty can only turn sure inside/outside cells into conservative
/// boundary-band cells. It cannot tighten an integral enclosure. Exact zero
/// delegates with the original classification-radius bits unchanged.
///
/// # Errors
/// The refusals from [`geometric_moments`], plus
/// [`QueryError::InvalidContactInflation`] if the cell radius and retained
/// uncertainty cannot be combined in the finite domain.
pub fn geometric_moments_with_inflation(
    chart: &dyn Chart,
    domain: &Aabb,
    h: f64,
    cx: &Cx<'_>,
    inflation: ContactInflation,
) -> Result<GeometricMoments, QueryError> {
    geometric_moments_impl(chart, domain, h, cx, inflation)
}

fn geometric_moments_impl(
    chart: &dyn Chart,
    domain: &Aabb,
    h: f64,
    cx: &Cx<'_>,
    inflation: ContactInflation,
) -> Result<GeometricMoments, QueryError> {
    let claim = chart.trace_step_claim();
    if claim != TraceStepClaim::ExactDistance {
        return Err(QueryError::MomentsUncertifiedChart { claim });
    }
    if !h.is_finite() || h <= 0.0 {
        return Err(QueryError::MomentsInvalidSpacing {
            spacing_bits: h.to_bits(),
        });
    }
    let min = [domain.min.x, domain.min.y, domain.min.z];
    let max = [domain.max.x, domain.max.y, domain.max.z];
    for a in 0..3 {
        if !(min[a].is_finite() && max[a].is_finite() && min[a] < max[a]) {
            return Err(QueryError::MomentsInvalidDomain {
                detail: "domain must be finite with min strictly below max on every axis",
            });
        }
    }
    let support = chart.support();
    let smin = [support.min.x, support.min.y, support.min.z];
    let smax = [support.max.x, support.max.y, support.max.z];
    for a in 0..3 {
        if !(smin[a] >= min[a] && smax[a] <= max[a]) {
            return Err(QueryError::MomentsInvalidDomain {
                detail: "domain must contain the chart support box \
                         (moments are whole-region claims)",
            });
        }
    }
    let (dims, width, radius, cell_vol) = moment_grid(&min, &max, h)?;
    let classification_radius = inflation.inflate_nonnegative(radius)?;
    let mut acc = MomentAccumulator {
        volume: MomentEnclosure::ZERO,
        first: [MomentEnclosure::ZERO; 3],
        diag: [MomentEnclosure::ZERO; 3],
        cross: [MomentEnclosure::ZERO; 3],
    };
    let mut sure_cells = 0u64;
    let mut band_cells = 0u64;
    let mut completed = 0u64;
    for i in 0..dims[0] {
        for j in 0..dims[1] {
            for k in 0..dims[2] {
                if completed.is_multiple_of(CHECKPOINT_STRIDE) && cx.checkpoint().is_err() {
                    return Err(QueryError::Cancelled);
                }
                completed += 1;
                let index = [i, j, k];
                let mut center = [0f64; 3];
                let mut cell_lo = [0f64; 3];
                let mut cell_hi = [0f64; 3];
                for a in 0..3 {
                    #[allow(clippy::cast_precision_loss)]
                    let base = index[a] as f64;
                    cell_lo[a] = (min[a] + base * width[a]).next_down().next_down();
                    cell_hi[a] = (min[a] + (base + 1.0) * width[a]).next_up().next_up();
                    center[a] = min[a] + (base + 0.5) * width[a];
                }
                let p = fs_geom::Point3::new(center[0], center[1], center[2]);
                let sample = chart.eval(p, cx);
                let enclosure = chart.trace_value_enclosure(p, &sample, cx);
                validate_moment_enclosure(&enclosure, center)?;
                let field_hi = (enclosure.hi + classification_radius).next_up();
                let field_lo = (enclosure.lo - classification_radius).next_down();
                if field_hi <= 0.0 {
                    sure_cells += 1;
                    accumulate_sure(&mut acc, cell_vol, center, width);
                } else if field_lo < 0.0 {
                    band_cells += 1;
                    accumulate_band(&mut acc, cell_vol.hi, cell_lo, cell_hi);
                }
            }
        }
    }
    if cx.checkpoint().is_err() {
        return Err(QueryError::Cancelled);
    }
    Ok(GeometricMoments {
        volume: acc.volume,
        first: acc.first,
        second: SecondMoments {
            xx: acc.diag[0],
            yy: acc.diag[1],
            zz: acc.diag[2],
            xy: acc.cross[0],
            xz: acc.cross[1],
            yz: acc.cross[2],
        },
        h,
        sure_cells,
        band_cells,
    })
}

/// Grid sizing under the deterministic work ceiling, plus the L = 1
/// cell inflation radius (circumradius, rounded up) and outward-rounded
/// cell volume bounds.
#[allow(clippy::type_complexity)]
fn moment_grid(
    min: &[f64; 3],
    max: &[f64; 3],
    h: f64,
) -> Result<([u64; 3], [f64; 3], f64, MomentEnclosure), QueryError> {
    let mut dims = [0u64; 3];
    let mut width = [0f64; 3];
    let mut cells: u64 = 1;
    for a in 0..3 {
        let extent = max[a] - min[a];
        let n = (extent / h).ceil();
        if !n.is_finite() || n < 0.0 {
            return Err(QueryError::MomentsInvalidSpacing {
                spacing_bits: h.to_bits(),
            });
        }
        // Refuse before sizing anything: the total below can only grow,
        // so an early per-axis explosion is final.
        #[allow(clippy::cast_precision_loss)]
        if n > MAX_MOMENT_CELLS as f64 {
            return Err(QueryError::MomentsExcessiveWork {
                max_cells: MAX_MOMENT_CELLS,
            });
        }
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let n = (n as u64).max(1);
        dims[a] = n;
        #[allow(clippy::cast_precision_loss)]
        let w = extent / n as f64;
        width[a] = w;
        cells = cells.saturating_mul(n);
    }
    if cells > MAX_MOMENT_CELLS {
        return Err(QueryError::MomentsExcessiveWork {
            max_cells: MAX_MOMENT_CELLS,
        });
    }
    let radius = {
        let q = |w: f64| {
            let half = 0.5 * w;
            (half * half).next_up()
        };
        (q(width[0]) + q(width[1]) + q(width[2]))
            .next_up()
            .sqrt()
            .next_up()
    };
    let cell_vol = MomentEnclosure {
        lo: ((width[0] * width[1]).next_down() * width[2]).next_down(),
        hi: ((width[0] * width[1]).next_up() * width[2]).next_up(),
    };
    Ok((dims, width, radius, cell_vol))
}

fn validate_moment_enclosure(
    enclosure: &NumericalCertificate,
    at: [f64; 3],
) -> Result<(), QueryError> {
    let sound = matches!(
        enclosure.kind,
        NumericalKind::Exact | NumericalKind::Enclosure
    ) && enclosure.lo.is_finite()
        && enclosure.hi.is_finite()
        && enclosure.lo <= enclosure.hi;
    if sound {
        Ok(())
    } else {
        Err(QueryError::MomentsInvalidSample { at })
    }
}

/// Exact closed-form box integrals for a cell proven fully inside,
/// outward rounded: `∫1 = V`, `∫x = V·c_x`, `∫x² = V·(c_x² + w_x²/12)`,
/// `∫xy = V·c_x·c_y`.
fn accumulate_sure(
    acc: &mut MomentAccumulator,
    cell_vol: MomentEnclosure,
    center: [f64; 3],
    width: [f64; 3],
) {
    acc.volume = acc.volume.add(cell_vol);
    let c = [
        MomentEnclosure::scalar(center[0]),
        MomentEnclosure::scalar(center[1]),
        MomentEnclosure::scalar(center[2]),
    ];
    for a in 0..3 {
        acc.first[a] = acc.first[a].add(cell_vol.mul(c[a]));
        let w2_12 = MomentEnclosure::scalar(width[a] * width[a] / 12.0);
        acc.diag[a] = acc.diag[a].add(cell_vol.mul(c[a].mul(c[a]).add(w2_12)));
    }
    let pairs = [(0usize, 1usize), (0, 2), (1, 2)];
    for (slot, (a, b)) in pairs.into_iter().enumerate() {
        acc.cross[slot] = acc.cross[slot].add(cell_vol.mul(c[a].mul(c[b])));
    }
}

/// Conservative brackets for a boundary-straddling cell: the region
/// mass inside is between 0 and the full cell volume, and each
/// integrand ranges over its cell extremes, so every contribution is
/// bracketed by the worst signed combination (zero mass always being
/// admissible).
fn accumulate_band(acc: &mut MomentAccumulator, vol_hi: f64, cell_lo: [f64; 3], cell_hi: [f64; 3]) {
    acc.volume = acc.volume.add(MomentEnclosure {
        lo: 0.0,
        hi: vol_hi,
    });
    for a in 0..3 {
        acc.first[a] = acc.first[a].add(MomentEnclosure {
            lo: (vol_hi * cell_lo[a].min(0.0)).next_down(),
            hi: (vol_hi * cell_hi[a].max(0.0)).next_up(),
        });
        let q_max = (cell_lo[a] * cell_lo[a])
            .max(cell_hi[a] * cell_hi[a])
            .next_up();
        acc.diag[a] = acc.diag[a].add(MomentEnclosure {
            lo: 0.0,
            hi: (vol_hi * q_max).next_up(),
        });
    }
    let pairs = [(0usize, 1usize), (0, 2), (1, 2)];
    for (slot, (a, b)) in pairs.into_iter().enumerate() {
        let corners = [
            cell_lo[a] * cell_lo[b],
            cell_lo[a] * cell_hi[b],
            cell_hi[a] * cell_lo[b],
            cell_hi[a] * cell_hi[b],
        ];
        let mut p_min = 0.0f64;
        let mut p_max = 0.0f64;
        for p in corners {
            p_min = p_min.min(p);
            p_max = p_max.max(p);
        }
        acc.cross[slot] = acc.cross[slot].add(MomentEnclosure {
            lo: (vol_hi * p_min).next_down(),
            hi: (vol_hi * p_max).next_up(),
        });
    }
}

// ---------------------------------------------------------------------------
// Cancellation-free signed-tetrahedra unit-density mesh moments (`MeshMoments`)
// ---------------------------------------------------------------------------

/// Typed refusal for [`MeshMoments`] signed-tetrahedra mesh integration.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum MeshMomentsError {
    /// Input mesh had zero triangles.
    EmptyMesh,
    /// A triangle vertex had a `NaN` or infinite coordinate.
    NonFiniteVertex {
        /// Zero-based triangle index.
        triangle: usize,
        /// Corner within the triangle (`0..3`).
        corner: usize,
    },
    /// An indexed triangle referenced a vertex outside the position array.
    InvalidIndex {
        /// Zero-based triangle index.
        triangle: usize,
        /// Corner within the triangle (`0..3`).
        corner: usize,
        /// Out-of-bounds vertex index.
        index: u32,
        /// Available vertex count.
        positions: usize,
    },
    /// Integrated signed volume was non-positive (inverted or degenerate mesh).
    NonPositiveVolume {
        /// Integrated signed volume.
        signed_volume: f64,
    },
    /// Intermediate or final moment arithmetic went non-finite.
    NonFiniteResult {
        /// Machine-stable diagnostic reason.
        reason: &'static str,
    },
}

impl fmt::Display for MeshMomentsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyMesh => write!(f, "mesh moments require at least one triangle"),
            Self::NonFiniteVertex { triangle, corner } => write!(
                f,
                "mesh triangle {triangle} corner {corner} has non-finite coordinate"
            ),
            Self::InvalidIndex {
                triangle,
                corner,
                index,
                positions,
            } => write!(
                f,
                "mesh triangle {triangle} corner {corner} references vertex {index}, \
                 but only {positions} positions exist"
            ),
            Self::NonPositiveVolume { signed_volume } => write!(
                f,
                "mesh moments require strictly positive signed volume, got {signed_volume:.6e}"
            ),
            Self::NonFiniteResult { reason } => {
                write!(f, "mesh moments arithmetic became non-finite: {reason}")
            }
        }
    }
}

impl core::error::Error for MeshMomentsError {}

/// Cancellation-free unit-density geometric moments of a closed oriented
/// triangle mesh (volume, surface area, center of mass, central covariance,
/// unit-mass inertia, and unit-density inertia).
///
/// Computed by shifting all vertices relative to a local reference vertex `p0`
/// (never the world origin), integrating signed tetrahedra `(a - p0, b - p0, c - p0)`
/// with double-double ([`Dd`]) compensated summation over canonical face order,
/// and forming inertia diagonals strictly from transverse variances
/// `I_ii = C_jj + C_kk` (never `tr(C) - C_ii`) so slender rods and translated
/// parts never suffer catastrophic cancellation.
///
/// Follows `fs-query::moments`'s material-free geometry doctrine: multiply by
/// a cited `fs-matdb` density via [`Self::inertia_for_density`] or total mass
/// via [`Self::inertia_for_mass`] downstream.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MeshMoments {
    /// Enclosed solid volume `V = ∫ 1 dV > 0` (`m^3`).
    pub volume: f64,
    /// Total boundary surface area `A = ∫ dA >= 0` (`m^2`).
    pub surface_area: f64,
    /// Center of mass `p0 + m1 / V` (`m`).
    pub com: [f64; 3],
    /// Symmetric central covariance matrix `C_ij = (1/V) ∫ (x_i - c_i)(x_j - c_j) dV` (`m^2`).
    pub covariance: [[f64; 3]; 3],
    /// Symmetric unit-mass (`m = 1`) inertia tensor about COM (`m^2`), with
    /// `I_ii = C_jj + C_kk` and `I_ij = -C_ij`.
    pub unit_mass_inertia: [[f64; 3]; 3],
    /// Symmetric unit-density (`rho = 1`) inertia tensor about COM (`m^5`),
    /// equal to `V * unit_mass_inertia`.
    pub unit_density_inertia: [[f64; 3]; 3],
}

#[inline]
fn dd_vec3_sub_f64(p: [f64; 3], p0: [f64; 3], pow2_scale: f64) -> [Dd; 3] {
    let s = Dd::from_f64(pow2_scale);
    [
        (Dd::from_f64(p[0]) - Dd::from_f64(p0[0])) * s,
        (Dd::from_f64(p[1]) - Dd::from_f64(p0[1])) * s,
        (Dd::from_f64(p[2]) - Dd::from_f64(p0[2])) * s,
    ]
}

#[inline]
fn dd_cross(a: [Dd; 3], b: [Dd; 3]) -> [Dd; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn dd_dot(a: [Dd; 3], b: [Dd; 3]) -> Dd {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// Exact power-of-two scale factor bringing `span` into `[0.5, 2.0)` when
/// `span` is extreme (`< 1e-25` or `> 1e25`), or `1.0` in normal regimes.
/// Scaling by an exact power of two shifts only IEEE-754 exponents (0 ULP error).
fn moments_pow2_scale(span: f64) -> f64 {
    if !span.is_finite() || span <= 0.0 || (1.0e-25..=1.0e25).contains(&span) {
        return 1.0;
    }
    let exp = ((span.to_bits() >> 52) & 0x7ff) as i64 - 1023;
    let target_exp = (1023 - exp).clamp(1, 2046) as u64;
    f64::from_bits(target_exp << 52)
}

impl MeshMoments {
    /// Compute cancellation-free signed volume and unsigned surface area of a
    /// triangle slice using `p0`-shifted [`Dd`] compensated summation.
    ///
    /// Signed volume may be negative (e.g. for an inward-oriented cavity shell).
    ///
    /// # Errors
    /// Refuses empty input, non-finite coordinates, or non-finite accumulated totals.
    pub fn signed_volume_and_area(triangles: &[[[f64; 3]; 3]]) -> Result<(f64, f64), MeshMomentsError> {
        if triangles.is_empty() {
            return Err(MeshMomentsError::EmptyMesh);
        }
        let mut lo = [f64::INFINITY; 3];
        let mut hi = [f64::NEG_INFINITY; 3];
        for (ti, tri) in triangles.iter().enumerate() {
            for (ci, p) in tri.iter().enumerate() {
                if !(p[0].is_finite() && p[1].is_finite() && p[2].is_finite()) {
                    return Err(MeshMomentsError::NonFiniteVertex {
                        triangle: ti,
                        corner: ci,
                    });
                }
                for k in 0..3 {
                    lo[k] = lo[k].min(p[k]);
                    hi[k] = hi[k].max(p[k]);
                }
            }
        }
        let p0 = triangles[0][0];
        let span = (hi[0] - lo[0]).max(hi[1] - lo[1]).max(hi[2] - lo[2]);
        let sc = moments_pow2_scale(span);
        let sc2 = sc * sc;
        let sc3 = sc2 * sc;

        let mut vol6 = Dd::ZERO;
        let mut area2 = Dd::ZERO;
        for tri in triangles {
            let a = dd_vec3_sub_f64(tri[0], p0, sc);
            let b = dd_vec3_sub_f64(tri[1], p0, sc);
            let c = dd_vec3_sub_f64(tri[2], p0, sc);
            let det = dd_dot(a, dd_cross(b, c));
            vol6 = vol6 + det;

            let e1 = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
            let e2 = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
            let cr = dd_cross(e1, e2);
            let cr_len2 = dd_dot(cr, cr);
            if cr_len2.hi > 0.0 {
                area2 = area2 + cr_len2.sqrt();
            }
        }

        let volume = (vol6 / Dd::from_f64(6.0)).to_f64() / sc3;
        let surface_area = (area2 / Dd::from_f64(2.0)).to_f64() / sc2;
        if !(volume.is_finite() && surface_area.is_finite()) {
            return Err(MeshMomentsError::NonFiniteResult {
                reason: "signed volume or surface area overflowed",
            });
        }
        Ok((volume, surface_area))
    }

    /// Compute cancellation-free unit-density geometric moments from an explicit
    /// slice of oriented triangles `[a, b, c]`.
    ///
    /// Outward-oriented shells contribute positively and inward-oriented cavity
    /// shells contribute negatively; the combined net signed volume must be
    /// strictly positive.
    ///
    /// # Errors
    /// Refuses empty meshes, non-finite coordinates, non-positive net volume,
    /// or non-finite moment arithmetic.
    #[allow(clippy::too_many_lines)]
    pub fn from_triangles(triangles: &[[[f64; 3]; 3]]) -> Result<Self, MeshMomentsError> {
        if triangles.is_empty() {
            return Err(MeshMomentsError::EmptyMesh);
        }
        let mut lo = [f64::INFINITY; 3];
        let mut hi = [f64::NEG_INFINITY; 3];
        for (ti, tri) in triangles.iter().enumerate() {
            for (ci, p) in tri.iter().enumerate() {
                if !(p[0].is_finite() && p[1].is_finite() && p[2].is_finite()) {
                    return Err(MeshMomentsError::NonFiniteVertex {
                        triangle: ti,
                        corner: ci,
                    });
                }
                for k in 0..3 {
                    lo[k] = lo[k].min(p[k]);
                    hi[k] = hi[k].max(p[k]);
                }
            }
        }

        let p0 = triangles[0][0];
        let span = (hi[0] - lo[0]).max(hi[1] - lo[1]).max(hi[2] - lo[2]);
        let sc = moments_pow2_scale(span);
        let sc_dd = Dd::from_f64(sc);
        let sc2_dd = sc_dd * sc_dd;
        let sc3_dd = sc2_dd * sc_dd;
        let sc5_dd = sc3_dd * sc2_dd;

        let mut vol6 = Dd::ZERO;
        let mut area2 = Dd::ZERO;
        let mut m1_24 = [Dd::ZERO; 3];
        let mut m2_120 = [[Dd::ZERO; 3]; 3];

        for tri in triangles {
            let a = dd_vec3_sub_f64(tri[0], p0, sc);
            let b = dd_vec3_sub_f64(tri[1], p0, sc);
            let c = dd_vec3_sub_f64(tri[2], p0, sc);

            // det = 6 * v_t = a . (b x c)
            let det = dd_dot(a, dd_cross(b, c));
            vol6 = vol6 + det;

            // s = a + b + c; 24 * (v_t / 4) * s = det * s
            let s = [a[0] + b[0] + c[0], a[1] + b[1] + c[1], a[2] + b[2] + c[2]];
            for i in 0..3 {
                m1_24[i] = m1_24[i] + det * s[i];
            }

            // 120 * (v_t / 20) * (s_i s_j + a_i a_j + b_i b_j + c_i c_j)
            for i in 0..3 {
                for j in i..3 {
                    let term = s[i] * s[j] + a[i] * a[j] + b[i] * b[j] + c[i] * c[j];
                    m2_120[i][j] = m2_120[i][j] + det * term;
                }
            }

            let e1 = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
            let e2 = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
            let cr = dd_cross(e1, e2);
            let cr_len2 = dd_dot(cr, cr);
            if cr_len2.hi > 0.0 {
                area2 = area2 + cr_len2.sqrt();
            }
        }

        let vol_scaled = vol6 / Dd::from_f64(6.0);
        let volume = (vol_scaled / sc3_dd).to_f64();
        if !volume.is_finite() {
            return Err(MeshMomentsError::NonFiniteResult {
                reason: "volume overflowed",
            });
        }
        if volume <= 0.0 {
            return Err(MeshMomentsError::NonPositiveVolume {
                signed_volume: volume,
            });
        }

        let surface_area = ((area2 / Dd::from_f64(2.0)) / sc2_dd).to_f64();
        let denom_m1 = Dd::from_f64(4.0) * vol6;
        let denom_m2 = Dd::from_f64(20.0) * vol6;

        let mut bar_scaled = [Dd::ZERO; 3];
        let mut com = [0.0_f64; 3];
        for i in 0..3 {
            bar_scaled[i] = m1_24[i] / denom_m1;
            com[i] = (Dd::from_f64(p0[i]) + bar_scaled[i] / sc_dd).to_f64();
        }

        // Covariance in scaled coordinates: C_ij = M_ij / V - bar_i * bar_j.
        let mut cov_scaled = [[Dd::ZERO; 3]; 3];
        for i in 0..3 {
            for j in i..3 {
                let c_ij = (m2_120[i][j] / denom_m2) - bar_scaled[i] * bar_scaled[j];
                cov_scaled[i][j] = c_ij;
                cov_scaled[j][i] = c_ij;
            }
        }

        let mut covariance = [[0.0_f64; 3]; 3];
        for i in 0..3 {
            for j in 0..3 {
                covariance[i][j] = (cov_scaled[i][j] / sc2_dd).to_f64();
            }
        }

        // Transverse-variance-only diagonal inertia:
        // I_ii = C_jj + C_kk (NEVER tr(C) - C_ii!), I_ij = -C_ij.
        let mut unit_mass_inertia = [[0.0_f64; 3]; 3];
        let mut unit_density_inertia = [[0.0_f64; 3]; 3];
        for i in 0..3 {
            let j = (i + 1) % 3;
            let k = (i + 2) % 3;
            let diag_scaled = cov_scaled[j][j] + cov_scaled[k][k];
            unit_mass_inertia[i][i] = (diag_scaled / sc2_dd).to_f64();
            unit_density_inertia[i][i] = ((vol_scaled * diag_scaled) / sc5_dd).to_f64();
        }
        for i in 0..3 {
            for j in (i + 1)..3 {
                let off_u = (-(cov_scaled[i][j] / sc2_dd)).to_f64();
                let off_d = (-((vol_scaled * cov_scaled[i][j]) / sc5_dd)).to_f64();
                unit_mass_inertia[i][j] = off_u;
                unit_mass_inertia[j][i] = off_u;
                unit_density_inertia[i][j] = off_d;
                unit_density_inertia[j][i] = off_d;
            }
        }

        let all_finite = surface_area.is_finite()
            && com.iter().all(|v| v.is_finite())
            && covariance
                .iter()
                .all(|row| row.iter().all(|v| v.is_finite()))
            && unit_mass_inertia
                .iter()
                .all(|row| row.iter().all(|v| v.is_finite()))
            && unit_density_inertia
                .iter()
                .all(|row| row.iter().all(|v| v.is_finite()));
        if !all_finite {
            return Err(MeshMomentsError::NonFiniteResult {
                reason: "computed mesh moments contained non-finite entries",
            });
        }

        Ok(Self {
            volume,
            surface_area,
            com,
            covariance,
            unit_mass_inertia,
            unit_density_inertia,
        })
    }

    /// Compute cancellation-free unit-density geometric moments from an indexed
    /// triangle mesh.
    ///
    /// # Errors
    /// Refuses empty meshes, out-of-range indices, non-finite coordinates, or
    /// non-positive net volume.
    pub fn from_indexed(
        positions: &[[f64; 3]],
        triangles: &[[u32; 3]],
    ) -> Result<Self, MeshMomentsError> {
        if triangles.is_empty() {
            return Err(MeshMomentsError::EmptyMesh);
        }
        let mut explicit = Vec::with_capacity(triangles.len());
        for (ti, &[ia, ib, ic]) in triangles.iter().enumerate() {
            let mut corners = [[0.0_f64; 3]; 3];
            for (ci, idx) in [ia, ib, ic].into_iter().enumerate() {
                let Some(&p) = positions.get(idx as usize) else {
                    return Err(MeshMomentsError::InvalidIndex {
                        triangle: ti,
                        corner: ci,
                        index: idx,
                        positions: positions.len(),
                    });
                };
                corners[ci] = p;
            }
            explicit.push(corners);
        }
        Self::from_triangles(&explicit)
    }

    /// Compute cancellation-free unit-density geometric moments from a
    /// [`fs_rep_mesh::Soup`].
    ///
    /// # Errors
    /// Refuses empty soups, out-of-range indices, non-finite coordinates, or
    /// non-positive net volume.
    pub fn from_soup(soup: &Soup) -> Result<Self, MeshMomentsError> {
        let positions: Vec<[f64; 3]> = soup.positions.iter().map(|p| [p.x, p.y, p.z]).collect();
        Self::from_indexed(&positions, &soup.triangles)
    }

    /// Compute cancellation-free unit-density geometric moments of a validated
    /// [`ConvexHull`] in its local coordinate frame.
    ///
    /// # Errors
    /// Propagates any [`MeshMomentsError`] if hull volume is degenerate.
    pub fn from_hull(hull: &ConvexHull) -> Result<Self, MeshMomentsError> {
        Self::from_indexed(hull.vertices(), hull.triangles())
    }

    /// Scale [`Self::unit_density_inertia`] by a uniform physical density
    /// (`kg / m^3`) to obtain the rigid-body inertia tensor about COM (`kg * m^2`).
    #[must_use]
    pub fn inertia_for_density(&self, density: f64) -> [[f64; 3]; 3] {
        let mut out = [[0.0_f64; 3]; 3];
        for i in 0..3 {
            for j in 0..3 {
                out[i][j] = density * self.unit_density_inertia[i][j];
            }
        }
        out
    }

    /// Scale [`Self::unit_mass_inertia`] by total rigid-body mass (`kg`) to
    /// obtain the rigid-body inertia tensor about COM (`kg * m^2`).
    #[must_use]
    pub fn inertia_for_mass(&self, mass: f64) -> [[f64; 3]; 3] {
        let mut out = [[0.0_f64; 3]; 3];
        for i in 0..3 {
            for j in 0..3 {
                out[i][j] = mass * self.unit_mass_inertia[i][j];
            }
        }
        out
    }
}

#[cfg(test)]
mod mesh_moments_tests {
    use super::*;

    fn box_triangles(min: [f64; 3], max: [f64; 3], flip: bool) -> Vec<[[f64; 3]; 3]> {
        let [x0, y0, z0] = min;
        let [x1, y1, z1] = max;
        let v = [
            [x0, y0, z0],
            [x1, y0, z0],
            [x1, y1, z0],
            [x0, y1, z0],
            [x0, y0, z1],
            [x1, y0, z1],
            [x1, y1, z1],
            [x0, y1, z1],
        ];
        let raw = [
            [0, 2, 1],
            [0, 3, 2],
            [4, 5, 6],
            [4, 6, 7],
            [0, 1, 5],
            [0, 5, 4],
            [2, 3, 7],
            [2, 7, 6],
            [0, 4, 7],
            [0, 7, 3],
            [1, 2, 6],
            [1, 6, 5],
        ];
        raw.into_iter()
            .map(|[a, b, c]| {
                if flip {
                    [v[a], v[c], v[b]]
                } else {
                    [v[a], v[b], v[c]]
                }
            })
            .collect()
    }

    #[test]
    fn shifted_slender_rod_matches_closed_form_within_1e_11() {
        // 100:1 slender rod (100 m x 1 m x 1 m) shifted by (1e5, -2e5, 3e5) m.
        let shift = [1.0e5, -2.0e5, 3.0e5];
        let (lx, ly, lz) = (100.0, 1.0, 1.0);
        let min = [
            shift[0] - 0.5 * lx,
            shift[1] - 0.5 * ly,
            shift[2] - 0.5 * lz,
        ];
        let max = [
            shift[0] + 0.5 * lx,
            shift[1] + 0.5 * ly,
            shift[2] + 0.5 * lz,
        ];
        let tris = box_triangles(min, max, false);
        let m = MeshMoments::from_triangles(&tris).expect("slender rod moments");

        let true_vol = lx * ly * lz;
        let true_area = 2.0 * (lx * ly + ly * lz + lz * lx);
        let true_ixx = (ly * ly + lz * lz) / 12.0; // tiny axial unit-mass moment!
        let true_iyy = (lx * lx + lz * lz) / 12.0;
        let true_izz = (lx * lx + ly * ly) / 12.0;

        assert!((m.volume - true_vol).abs() / true_vol < 1.0e-14);
        assert!((m.surface_area - true_area).abs() / true_area < 1.0e-14);
        for k in 0..3 {
            assert!((m.com[k] - shift[k]).abs() / shift[k].abs() < 1.0e-14);
        }
        assert!(
            (m.unit_mass_inertia[0][0] - true_ixx).abs() / true_ixx < 1.0e-11,
            "axial I_xx={} vs {true_ixx}",
            m.unit_mass_inertia[0][0]
        );
        assert!((m.unit_mass_inertia[1][1] - true_iyy).abs() / true_iyy < 1.0e-14);
        assert!((m.unit_mass_inertia[2][2] - true_izz).abs() / true_izz < 1.0e-14);
        assert!(m.unit_mass_inertia[0][1].abs() < 1.0e-13);
        assert!(m.unit_mass_inertia[0][2].abs() < 1.0e-13);
        assert!(m.unit_mass_inertia[1][2].abs() < 1.0e-13);

        // Unit-density inertia check: V * I_unit_mass.
        let true_d_ixx = true_vol * true_ixx;
        assert!((m.unit_density_inertia[0][0] - true_d_ixx).abs() / true_d_ixx < 1.0e-11);
    }

    #[test]
    fn hollow_box_moments_match_outer_minus_inner_analytically() {
        let mut tris = box_triangles([-1.0, -1.0, -1.0], [1.0, 1.0, 1.0], false);
        tris.extend(box_triangles([-0.5, -0.5, -0.5], [0.5, 0.5, 0.5], true));
        let m = MeshMoments::from_triangles(&tris).expect("hollow box moments");

        let v_out = 8.0_f64;
        let v_in = 1.0_f64;
        let true_vol = v_out - v_in;
        let true_i_dens = v_out * (4.0 + 4.0) / 12.0 - v_in * (1.0 + 1.0) / 12.0;
        let true_i_mass = true_i_dens / true_vol;

        assert!((m.volume - true_vol).abs() < 1.0e-13);
        assert!((m.surface_area - (24.0 + 6.0)).abs() < 1.0e-13);
        for k in 0..3 {
            assert!(m.com[k].abs() < 1.0e-14);
            assert!((m.unit_density_inertia[k][k] - true_i_dens).abs() < 1.0e-13);
            assert!((m.unit_mass_inertia[k][k] - true_i_mass).abs() < 1.0e-13);
        }
    }

    #[test]
    fn inverted_or_empty_meshes_refuse() {
        assert_eq!(MeshMoments::from_triangles(&[]), Err(MeshMomentsError::EmptyMesh));
        let inverted = box_triangles([-1.0, -1.0, -1.0], [1.0, 1.0, 1.0], true);
        assert!(matches!(
            MeshMoments::from_triangles(&inverted),
            Err(MeshMomentsError::NonPositiveVolume { signed_volume }) if signed_volume < 0.0
        ));
    }
}
