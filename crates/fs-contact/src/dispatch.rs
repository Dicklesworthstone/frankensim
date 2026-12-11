//! Canonical symmetric narrowphase pair dispatcher unifying `primitives`,
//! `multiccd` (GJK/EPA + MultiCCD), `heightfield` (including `ConvexHull`!),
//! and `sdf` (`mjc_SDF` + `mjc_MeshSDF`) behind one zero-warm-allocation entry
//! point (`frankensim-lhv7v.3` / `T0-9`).
//!
//! Normal convention: emitted [`ContactPoint::normal`] always points **from `a`
//! toward `b`**; `distance < 0` denotes penetration; swapping `(a, b)` flips
//! `normal` and `tangent2` so `collide_geom_pair(a, b)` and
//! `collide_geom_pair(b, a)` are exact mirror images while keeping right-handed
//! frames (`normal x tangent1 == tangent2`).
#![forbid(unsafe_code)]

use core::fmt;

use fs_geom::heightfield::HeightFieldChart;
use fs_query::gjk_epa::{CcdWarmStart, GjkEpaScratch};
use fs_query::hull::ConvexHull;
use fs_query::primitives::{
    ColliderPose, ColliderShape, ContactPoint, ContactQuery, PosedPrimitive,
};
use fs_query::sdf::octree_sdf::TriangleBvh;
use fs_query::sdf::{ParametricSdf, PosedSdf, SdfGeometry};

use crate::heightfield::{
    DEFAULT_MAX_CONTACTS_PER_PAIR as DEFAULT_HF_MAX_CONTACTS, HeightFieldContactError,
    HeightFieldWorkspace, collide_heightfield, collide_heightfield_hull,
};
use crate::multiccd::{
    ConvexCollider, GeneralContactConfig, GeneralContactError, PosedConvexCollider, collide_convex,
};
use crate::primitives::{self, PairRoute, PrimitiveContactError};
use crate::sdf::{
    SdfCollisionConfig, SdfCollisionError, SdfContact, SdfContactScratch, build_frame_safe,
    collide_heightfield_sdf_into, collide_hull_sdf_into, collide_mesh_hull_into,
    collide_mesh_sdf_into, collide_sdf_into,
};

/// Any narrowphase collider shape supported by `fs-contact`.
#[derive(Clone, Copy, Debug)]
pub enum GeomCollider<'a> {
    /// Analytic primitive (`Plane`, `Sphere`, `Capsule`, `Ellipsoid`, `Cylinder`, `Box`).
    Primitive(ColliderShape),
    /// Validated 3D convex hull polytope with 4-wide SoA edge blocks.
    Hull(&'a ConvexHull),
    /// Single 6-vertex CCW triangular heightfield prism.
    HFieldPrism {
        /// Local prism vertices `[top0, top1, top2, bot0, bot1, bot2]`.
        vertices: [[f64; 3]; 6],
    },
    /// Heightfield terrain grid with min/max pyramid and internal-edge normal clamping.
    HeightField(&'a HeightFieldChart),
    /// Analytic or `C^0` octree signed distance field.
    Sdf(SdfGeometry<'a>),
    /// Indexed triangle mesh BVH (collidable against [`Self::Sdf`], [`Self::Primitive`],
    /// and [`Self::Hull`]).
    TriangleMesh(&'a TriangleBvh),
}

impl GeomCollider<'_> {
    /// Human-readable variant label for diagnostics and refusal messages.
    #[must_use]
    pub const fn kind_name(&self) -> &'static str {
        match self {
            Self::Primitive(s) => s.kind().name(),
            Self::Hull(_) => "convex_hull",
            Self::HFieldPrism { .. } => "hfield_prism",
            Self::HeightField(_) => "heightfield",
            Self::Sdf(_) => "sdf",
            Self::TriangleMesh(_) => "triangle_mesh",
        }
    }
}

/// A posed collider in world coordinates (`world = R * local + p`).
#[derive(Clone, Copy, Debug)]
pub struct PosedGeom<'a> {
    /// Local collider geometry.
    pub collider: GeomCollider<'a>,
    /// Rigid `SO(3)` world pose.
    pub pose: ColliderPose,
    /// Optional per-geom margin `[m]` (added onto [`ContactQuery::margin`] for convex pairs).
    pub margin: f64,
}

impl<'a> PosedGeom<'a> {
    /// Construct from a [`GeomCollider`] and [`ColliderPose`] with zero per-geom margin.
    #[must_use]
    pub const fn new(collider: GeomCollider<'a>, pose: ColliderPose) -> Self {
        Self {
            collider,
            pose,
            margin: 0.0,
        }
    }
}

/// Which underlying narrowphase kernel executed a pair query.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NarrowphaseRoute {
    /// Closed-form analytic kernel in [`crate::primitives`].
    AnalyticPrimitive,
    /// Shrunk-core GJK/EPA + MultiCCD in [`crate::multiccd`].
    GeneralConvex,
    /// Heightfield vs primitive (`crate::heightfield::collide_heightfield`).
    HeightFieldPrimitive,
    /// Heightfield vs convex hull (`crate::heightfield::collide_heightfield_hull`).
    HeightFieldHull,
    /// Heightfield vs SDF (`crate::sdf::collide_heightfield_sdf_into`).
    HeightFieldSdf,
    /// SDF vs SDF/primitive (`crate::sdf::collide_sdf_into`).
    SdfPair,
    /// Convex hull vs SDF (`crate::sdf::collide_hull_sdf_into`).
    HullSdf,
    /// Triangle mesh BVH vs SDF/primitive (`crate::sdf::collide_mesh_sdf_into`).
    MeshSdf,
    /// Triangle mesh BVH vs convex hull (`crate::sdf::collide_mesh_hull_into`).
    MeshHull,
}

/// Combined narrowphase tuning parameters for [`collide_geom_pair`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DispatchConfig {
    /// GJK/EPA + MultiCCD tuning parameters.
    pub convex: GeneralContactConfig,
    /// Per-pair contact cap for heightfield terrain pairs.
    pub heightfield_max_contacts: usize,
    /// SDF / mesh-SDF narrowphase tuning (`margin` is overridden by `query.margin` when larger).
    pub sdf: SdfCollisionConfig,
}

impl Default for DispatchConfig {
    fn default() -> Self {
        Self {
            convex: GeneralContactConfig::default(),
            heightfield_max_contacts: DEFAULT_HF_MAX_CONTACTS,
            sdf: SdfCollisionConfig::default(),
        }
    }
}

/// Caller-owned reusable scratch workspaces across all four narrowphase backends.
#[derive(Clone, Debug)]
pub struct NarrowphaseScratch {
    /// EPA + MultiCCD polygon clipping scratch.
    pub gjk: GjkEpaScratch,
    /// Heightfield seam-dedup and FPS reduction scratch.
    pub heightfield: HeightFieldWorkspace,
    /// SDF / mesh-SDF candidate pool and BVH traversal scratch.
    pub sdf: SdfContactScratch,
    /// Reusable staging vector for converting [`SdfContact`] into [`ContactPoint`].
    pub sdf_out: Vec<SdfContact>,
    /// Reusable contact staging buffer for [`geom_distance`] and [`object_distance`].
    pub distance_buf: Vec<ContactPoint>,
}

impl Default for NarrowphaseScratch {
    fn default() -> Self {
        Self::for_config(&DispatchConfig::default())
    }
}

impl NarrowphaseScratch {
    /// Pre-size every backend scratch buffer to match `config` cleanly (preventing
    /// `ScratchTooSmall` refusals against `config.convex.max_iterations`).
    #[must_use]
    pub fn for_config(config: &DispatchConfig) -> Self {
        let dist_cap = config
            .heightfield_max_contacts
            .max(config.sdf.max_contacts_per_pair)
            .max(32);
        Self {
            gjk: GjkEpaScratch::new(config.convex.max_iterations),
            heightfield: HeightFieldWorkspace::with_capacity(
                config.heightfield_max_contacts.saturating_mul(4),
                config.heightfield_max_contacts,
            ),
            sdf: SdfContactScratch::with_capacity(
                config.sdf.max_contacts_per_pair,
                config.sdf.effective_candidate_capacity(),
                128,
            ),
            sdf_out: Vec::with_capacity(config.sdf.max_contacts_per_pair),
            distance_buf: vec![
                ContactPoint {
                    position: [0.0; 3],
                    normal: [0.0, 0.0, 1.0],
                    tangent1: [1.0, 0.0, 0.0],
                    tangent2: [0.0, 1.0, 0.0],
                    distance: 0.0,
                };
                dist_cap
            ],
        }
    }
}

/// Summary receipt returned by [`collide_geom_pair`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DispatchReceipt {
    /// Number of contacts written into `out[..count]`.
    pub count: usize,
    /// Kernel selected for this pair.
    pub route: NarrowphaseRoute,
    /// `true` when `(a, b)` were internally swapped and emitted contact frames flipped.
    pub swapped: bool,
}

/// Typed refusal from [`collide_geom_pair`].
#[derive(Clone, Debug, PartialEq)]
pub enum DispatchError {
    /// Analytic primitive narrowphase refused.
    Primitive(PrimitiveContactError),
    /// General convex (GJK/EPA + MultiCCD) refused.
    Convex(GeneralContactError),
    /// Heightfield narrowphase refused.
    HeightField(HeightFieldContactError),
    /// SDF or mesh-SDF narrowphase refused.
    Sdf(SdfCollisionError),
    /// Output slice was smaller than the kernel's emitted contact count.
    OutputBufferTooSmall {
        /// Required slots.
        needed: usize,
        /// Supplied slots.
        available: usize,
    },
    /// No narrowphase contact model exists for `(first, second)` (e.g. plane–plane,
    /// heightfield–heightfield, or triangle-mesh–triangle-mesh).
    UnsupportedPair {
        /// First collider kind label.
        first: &'static str,
        /// Second collider kind label.
        second: &'static str,
    },
    /// Invalid signed-distance search cutoff `distmax` (must be finite and `>= 0.0`).
    InvalidDistanceCutoff {
        /// Rejected cutoff value `[m]`.
        distmax: f64,
    },
}

impl fmt::Display for DispatchError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Primitive(e) => write!(f, "narrowphase primitive error: {e}"),
            Self::Convex(e) => write!(f, "narrowphase convex error: {e}"),
            Self::HeightField(e) => write!(f, "narrowphase heightfield error: {e}"),
            Self::Sdf(e) => write!(f, "narrowphase sdf error: {e}"),
            Self::OutputBufferTooSmall { needed, available } => write!(
                f,
                "narrowphase output buffer holds {available} slots, need {needed}"
            ),
            Self::UnsupportedPair { first, second } => {
                write!(f, "no narrowphase contact model for {first}-{second}")
            }
            Self::InvalidDistanceCutoff { distmax } => {
                write!(f, "invalid distance cutoff distmax={distmax} (must be finite >= 0)")
            }
        }
    }
}

impl core::error::Error for DispatchError {}

#[inline]
fn flip_contacts(contacts: &mut [ContactPoint]) {
    for cp in contacts {
        cp.normal = [-cp.normal[0], -cp.normal[1], -cp.normal[2]];
        cp.tangent2 = [-cp.tangent2[0], -cp.tangent2[1], -cp.tangent2[2]];
    }
}

#[inline]
fn sdf_from_primitive(shape: ColliderShape) -> SdfGeometry<'static> {
    SdfGeometry::Primitive(shape)
}

#[inline]
fn combined_query_margin(query_margin: f64, margin_a: f64, margin_b: f64) -> f64 {
    if query_margin.is_finite()
        && query_margin >= 0.0
        && margin_a.is_finite()
        && margin_a >= 0.0
        && margin_b.is_finite()
        && margin_b >= 0.0
    {
        query_margin + margin_a + margin_b
    } else {
        f64::NAN
    }
}

#[inline]
fn max_margin_propagating_invalid(cfg_margin: f64, req_margin: f64) -> f64 {
    if !cfg_margin.is_finite() || cfg_margin < 0.0 {
        cfg_margin
    } else if !req_margin.is_finite() || req_margin < 0.0 {
        req_margin
    } else {
        cfg_margin.max(req_margin)
    }
}

#[inline]
fn effective_sdf_config(
    config: &DispatchConfig,
    query: &ContactQuery,
    margin_a: f64,
    margin_b: f64,
) -> SdfCollisionConfig {
    let mut sdf_cfg = config.sdf;
    sdf_cfg.margin = max_margin_propagating_invalid(
        sdf_cfg.margin,
        combined_query_margin(query.margin, margin_a, margin_b),
    );
    sdf_cfg.tangent_hint_world = query.tangent_hint_world.or(sdf_cfg.tangent_hint_world);
    sdf_cfg
}

#[inline]
fn copy_sdf_contacts(
    sdf_out: &[SdfContact],
    out: &mut [ContactPoint],
    route: NarrowphaseRoute,
) -> Result<DispatchReceipt, DispatchError> {
    let count = sdf_out.len();
    if count > out.len() {
        return Err(DispatchError::OutputBufferTooSmall {
            needed: count,
            available: out.len(),
        });
    }
    for (dst, src) in out.iter_mut().zip(sdf_out) {
        *dst = src.to_contact_point();
    }
    Ok(DispatchReceipt {
        count,
        route,
        swapped: false,
    })
}

/// Dispatch any supported collider pair `(a, b)` symmetrically into `out`.
///
/// Zero warm heap allocations when reusing `scratch`.
pub fn collide_geom_pair(
    a: &PosedGeom<'_>,
    b: &PosedGeom<'_>,
    query: &ContactQuery,
    config: &DispatchConfig,
    scratch: &mut NarrowphaseScratch,
    warm_start: Option<&mut CcdWarmStart>,
    out: &mut [ContactPoint],
) -> Result<DispatchReceipt, DispatchError> {
    use GeomCollider::{HFieldPrism, HeightField, Hull, Primitive, Sdf, TriangleMesh};

    match (a.collider, b.collider) {
        (Primitive(sa), Primitive(sb))
            if config.convex.prefer_analytic_primitives
                && a.margin == 0.0
                && b.margin == 0.0
                && matches!(primitives::route(sa.kind(), sb.kind()), PairRoute::Analytic { .. }) =>
        {
            let pa = PosedPrimitive::new(sa, a.pose)
                .map_err(|e| DispatchError::Primitive(PrimitiveContactError::Geometry(e)))?;
            let pb = PosedPrimitive::new(sb, b.pose)
                .map_err(|e| DispatchError::Primitive(PrimitiveContactError::Geometry(e)))?;
            let count = primitives::collide(&pa, &pb, query, out).map_err(DispatchError::Primitive)?;
            Ok(DispatchReceipt {
                count,
                route: NarrowphaseRoute::AnalyticPrimitive,
                swapped: false,
            })
        }
        (
            Primitive(_) | Hull(_) | HFieldPrism { .. },
            Primitive(_) | Hull(_) | HFieldPrism { .. },
        ) => {
            fn to_convex<'a>(g: &PosedGeom<'a>) -> PosedConvexCollider<'a> {
                use GeomCollider::{HFieldPrism, HeightField, Hull, Primitive, Sdf, TriangleMesh};
                PosedConvexCollider {
                    collider: match g.collider {
                        Primitive(s) => ConvexCollider::Primitive(s),
                        Hull(h) => ConvexCollider::Hull(h),
                        HFieldPrism { vertices } => ConvexCollider::HFieldPrism { vertices },
                        HeightField(_) | Sdf(_) | TriangleMesh(_) => unreachable!(),
                    },
                    pose: g.pose,
                    margin: g.margin,
                }
            }
            let ca = to_convex(a);
            let cb = to_convex(b);
            let rec = collide_convex(&ca, &cb, query, &config.convex, &mut scratch.gjk, warm_start, out)
                .map_err(DispatchError::Convex)?;
            Ok(DispatchReceipt {
                count: rec.count,
                route: if rec.used_analytic {
                    NarrowphaseRoute::AnalyticPrimitive
                } else {
                    NarrowphaseRoute::GeneralConvex
                },
                swapped: rec.swapped,
            })
        }
        (HeightField(chart), Primitive(shape)) => {
            if config.heightfield_max_contacts == 0 {
                return Err(DispatchError::HeightField(
                    HeightFieldContactError::InvalidContactCap,
                ));
            }
            let cap = config.heightfield_max_contacts.min(out.len());
            if cap == 0 {
                return Err(DispatchError::OutputBufferTooSmall {
                    needed: config.heightfield_max_contacts,
                    available: out.len(),
                });
            }
            let local_query = ContactQuery {
                margin: combined_query_margin(query.margin, a.margin, b.margin),
                tangent_hint_world: query.tangent_hint_world,
            };
            let prim = PosedPrimitive::new(shape, b.pose)
                .map_err(|e| DispatchError::Primitive(PrimitiveContactError::Geometry(e)))?;
            let rep = collide_heightfield(
                chart,
                &a.pose,
                &prim,
                &local_query,
                cap,
                out,
                &mut scratch.heightfield,
            )
            .map_err(DispatchError::HeightField)?;
            Ok(DispatchReceipt {
                count: rep.count,
                route: NarrowphaseRoute::HeightFieldPrimitive,
                swapped: false,
            })
        }
        (Primitive(_), HeightField(_)) => {
            let mut rec = collide_geom_pair(b, a, query, config, scratch, warm_start, out)?;
            flip_contacts(&mut out[..rec.count]);
            rec.swapped = !rec.swapped;
            Ok(rec)
        }
        (HeightField(chart), Hull(hull)) => {
            if config.heightfield_max_contacts == 0 {
                return Err(DispatchError::HeightField(
                    HeightFieldContactError::InvalidContactCap,
                ));
            }
            let cap = config.heightfield_max_contacts.min(out.len());
            if cap == 0 {
                return Err(DispatchError::OutputBufferTooSmall {
                    needed: config.heightfield_max_contacts,
                    available: out.len(),
                });
            }
            let local_query = ContactQuery {
                margin: combined_query_margin(query.margin, a.margin, b.margin),
                tangent_hint_world: query.tangent_hint_world,
            };
            let rep = collide_heightfield_hull(
                chart,
                &a.pose,
                hull,
                &b.pose,
                &local_query,
                &config.convex,
                cap,
                &mut scratch.gjk,
                out,
                &mut scratch.heightfield,
            )
            .map_err(DispatchError::HeightField)?;
            Ok(DispatchReceipt {
                count: rep.count,
                route: NarrowphaseRoute::HeightFieldHull,
                swapped: false,
            })
        }
        (Hull(_), HeightField(_)) => {
            let mut rec = collide_geom_pair(b, a, query, config, scratch, warm_start, out)?;
            flip_contacts(&mut out[..rec.count]);
            rec.swapped = !rec.swapped;
            Ok(rec)
        }
        (HeightField(chart), Sdf(sb)) => {
            let sdf_cfg = effective_sdf_config(config, query, a.margin, b.margin);
            let pb = PosedSdf::new(sb, b.pose)
                .map_err(|e| DispatchError::Primitive(PrimitiveContactError::Geometry(e)))?;
            collide_heightfield_sdf_into(
                chart,
                &a.pose,
                &pb,
                &sdf_cfg,
                &mut scratch.sdf,
                &mut scratch.sdf_out,
            )
            .map_err(DispatchError::Sdf)?;
            copy_sdf_contacts(&scratch.sdf_out, out, NarrowphaseRoute::HeightFieldSdf)
        }
        (Sdf(_), HeightField(_)) => {
            let mut rec = collide_geom_pair(b, a, query, config, scratch, warm_start, out)?;
            flip_contacts(&mut out[..rec.count]);
            rec.swapped = !rec.swapped;
            Ok(rec)
        }
        (Sdf(sa), Sdf(sb)) => {
            let sdf_cfg = effective_sdf_config(config, query, a.margin, b.margin);
            let pa = PosedSdf::new(sa, a.pose)
                .map_err(|e| DispatchError::Primitive(PrimitiveContactError::Geometry(e)))?;
            let pb = PosedSdf::new(sb, b.pose)
                .map_err(|e| DispatchError::Primitive(PrimitiveContactError::Geometry(e)))?;
            collide_sdf_into(&pa, &pb, &sdf_cfg, &mut scratch.sdf, &mut scratch.sdf_out)
                .map_err(DispatchError::Sdf)?;
            copy_sdf_contacts(&scratch.sdf_out, out, NarrowphaseRoute::SdfPair)
        }
        (Sdf(sa), Primitive(ColliderShape::Sphere { radius }))
            if sa.is_exact_signed_distance() =>
        {
            let sdf_cfg = effective_sdf_config(config, query, a.margin, b.margin);
            sdf_cfg.validate().map_err(DispatchError::Sdf)?;
            ColliderShape::Sphere { radius }
                .validate()
                .map_err(|e| DispatchError::Primitive(PrimitiveContactError::Geometry(e)))?;
            b.pose
                .validate()
                .map_err(|e| DispatchError::Primitive(PrimitiveContactError::Geometry(e)))?;
            let pa = PosedSdf::new(sa, a.pose)
                .map_err(|e| DispatchError::Primitive(PrimitiveContactError::Geometry(e)))?;
            let center = b.pose.position;
            let dist_center = pa.distance_world(center);
            let detect_threshold = sdf_cfg.detect_threshold();
            if dist_center.is_finite() {
                let contact_dist = dist_center - radius;
                if contact_dist > detect_threshold {
                    return Ok(DispatchReceipt {
                        count: 0,
                        route: NarrowphaseRoute::SdfPair,
                        swapped: false,
                    });
                }
                // Avoid rotational symmetry-axis tie-breaker bias on Torus (rho == 0)
                // and Bowl upper rim cone (rho == 0 above rim), where a full circular
                // ring of equidistant contact points exists and collide_sdf_into should
                // generate symmetric multi-point support instead of a single biased normal.
                let on_rotational_medial_axis = match sa {
                    SdfGeometry::Parametric(ParametricSdf::Torus { .. }) => {
                        let p_loc = a.pose.inverse_transform_point(center);
                        (p_loc[0] * p_loc[0] + p_loc[1] * p_loc[1]).sqrt() < 1.0e-6
                    }
                    SdfGeometry::Parametric(ParametricSdf::Bowl {
                        radius_m,
                        rim_height_m,
                        ..
                    }) => {
                        let p_loc = a.pose.inverse_transform_point(center);
                        let rho = (p_loc[0] * p_loc[0] + p_loc[1] * p_loc[1]).sqrt();
                        let pnorm = (rho * rho + p_loc[2] * p_loc[2]).sqrt();
                        let width = (radius_m * radius_m - rim_height_m * rim_height_m)
                            .max(0.0)
                            .sqrt();
                        pnorm < 1.0e-6 || (rho < 1.0e-6 && rim_height_m * rho < width * p_loc[2])
                    }
                    _ => false,
                };
                if !on_rotational_medial_axis {
                    let g = pa.gradient_world(center);
                    let gn = (g[0] * g[0] + g[1] * g[1] + g[2] * g[2]).sqrt();
                    if gn.is_finite() && gn > 0.5 {
                        if out.is_empty() {
                            return Err(DispatchError::OutputBufferTooSmall {
                                needed: 1,
                                available: 0,
                            });
                        }
                        let inv_gn = 1.0 / gn;
                        let n_unit = [g[0] * inv_gn, g[1] * inv_gn, g[2] * inv_gn];
                        let [normal, tangent1, tangent2] =
                            build_frame_safe(n_unit, sdf_cfg.tangent_hint_world);
                        let mid_offset = 0.5 * (dist_center + radius);
                        let position = [
                            center[0] - mid_offset * normal[0],
                            center[1] - mid_offset * normal[1],
                            center[2] - mid_offset * normal[2],
                        ];
                        out[0] = ContactPoint {
                            position,
                            normal,
                            tangent1,
                            tangent2,
                            distance: contact_dist,
                        };
                        return Ok(DispatchReceipt {
                            count: 1,
                            route: NarrowphaseRoute::SdfPair,
                            swapped: false,
                        });
                    }
                }
            }
            // Degenerate medial-axis fallback (e.g. sphere center on torus symmetry axis).
            let gb = PosedGeom {
                collider: Sdf(sdf_from_primitive(ColliderShape::Sphere { radius })),
                pose: b.pose,
                margin: b.margin,
            };
            collide_geom_pair(a, &gb, query, config, scratch, warm_start, out)
        }
        (Sdf(_), Primitive(sb)) => {
            let gb = PosedGeom {
                collider: Sdf(sdf_from_primitive(sb)),
                pose: b.pose,
                margin: b.margin,
            };
            collide_geom_pair(a, &gb, query, config, scratch, warm_start, out)
        }
        (Primitive(_), Sdf(_)) => {
            let mut rec = collide_geom_pair(b, a, query, config, scratch, warm_start, out)?;
            flip_contacts(&mut out[..rec.count]);
            rec.swapped = !rec.swapped;
            Ok(rec)
        }
        (Hull(hull), Sdf(sb)) => {
            let sdf_cfg = effective_sdf_config(config, query, a.margin, b.margin);
            let pb = PosedSdf::new(sb, b.pose)
                .map_err(|e| DispatchError::Primitive(PrimitiveContactError::Geometry(e)))?;
            collide_hull_sdf_into(
                hull,
                &a.pose,
                &pb,
                &sdf_cfg,
                &mut scratch.sdf,
                &mut scratch.sdf_out,
            )
            .map_err(DispatchError::Sdf)?;
            copy_sdf_contacts(&scratch.sdf_out, out, NarrowphaseRoute::HullSdf)
        }
        (Sdf(_), Hull(_)) => {
            let mut rec = collide_geom_pair(b, a, query, config, scratch, warm_start, out)?;
            flip_contacts(&mut out[..rec.count]);
            rec.swapped = !rec.swapped;
            Ok(rec)
        }
        (TriangleMesh(mesh), Sdf(sb)) => {
            let sdf_cfg = effective_sdf_config(config, query, a.margin, b.margin);
            let pb = PosedSdf::new(sb, b.pose)
                .map_err(|e| DispatchError::Primitive(PrimitiveContactError::Geometry(e)))?;
            collide_mesh_sdf_into(
                mesh,
                &a.pose,
                &pb,
                &sdf_cfg,
                &mut scratch.sdf,
                &mut scratch.sdf_out,
            )
            .map_err(DispatchError::Sdf)?;
            copy_sdf_contacts(&scratch.sdf_out, out, NarrowphaseRoute::MeshSdf)
        }
        (Sdf(_), TriangleMesh(_)) => {
            let mut rec = collide_geom_pair(b, a, query, config, scratch, warm_start, out)?;
            flip_contacts(&mut out[..rec.count]);
            rec.swapped = !rec.swapped;
            Ok(rec)
        }
        (TriangleMesh(_), Primitive(sb)) => {
            let gb = PosedGeom {
                collider: Sdf(sdf_from_primitive(sb)),
                pose: b.pose,
                margin: b.margin,
            };
            collide_geom_pair(a, &gb, query, config, scratch, warm_start, out)
        }
        (Primitive(_), TriangleMesh(_)) => {
            let mut rec = collide_geom_pair(b, a, query, config, scratch, warm_start, out)?;
            flip_contacts(&mut out[..rec.count]);
            rec.swapped = !rec.swapped;
            Ok(rec)
        }
        (TriangleMesh(mesh), Hull(hull)) => {
            let sdf_cfg = effective_sdf_config(config, query, a.margin, b.margin);
            collide_mesh_hull_into(
                mesh,
                &a.pose,
                hull,
                &b.pose,
                &sdf_cfg,
                &mut scratch.sdf,
                &mut scratch.sdf_out,
            )
            .map_err(DispatchError::Sdf)?;
            copy_sdf_contacts(&scratch.sdf_out, out, NarrowphaseRoute::MeshHull)
        }
        (Hull(_), TriangleMesh(_)) => {
            let mut rec = collide_geom_pair(b, a, query, config, scratch, warm_start, out)?;
            flip_contacts(&mut out[..rec.count]);
            rec.swapped = !rec.swapped;
            Ok(rec)
        }
        (lhs, rhs) => Err(DispatchError::UnsupportedPair {
            first: lhs.kind_name(),
            second: rhs.kind_name(),
        }),
    }
}

/// Closest-point signed surface distance outcome returned by [`geom_distance`]
/// (MuJoCo `mj_geomDistance` semantics).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GeomDistanceOutcome {
    /// Signed surface distance `[m]` (`< 0` penetrating, `0` touching, `> 0` separated).
    /// Equals `distmax` when [`Self::within_cutoff`] is `false`.
    pub distance_m: f64,
    /// `true` when the two geometries lie within `distmax` and witness points are valid.
    pub within_cutoff: bool,
    /// Closest surface witness point on geom `a` in world coordinates `[m]`
    /// (`[0.0; 3]` when `!within_cutoff`).
    pub from_a: [f64; 3],
    /// Closest surface witness point on geom `b` in world coordinates `[m]`
    /// (`[0.0; 3]` when `!within_cutoff`).
    pub to_b: [f64; 3],
    /// Unit normal pointing from `a` toward `b` (`[0.0; 3]` when `!within_cutoff`).
    pub normal_a_to_b: [f64; 3],
    /// Underlying narrowphase kernel executed for this pair.
    pub route: NarrowphaseRoute,
}

impl GeomDistanceOutcome {
    /// Pack `[from_a, to_b]` into MuJoCo's canonical `fromto[6]` layout.
    #[must_use]
    pub const fn fromto(&self) -> [f64; 6] {
        [
            self.from_a[0],
            self.from_a[1],
            self.from_a[2],
            self.to_b[0],
            self.to_b[1],
            self.to_b[2],
        ]
    }
}

/// Compute the exact signed surface distance and closest-point witness pair `fromto[6]`
/// between two posed geometries `(a, b)` up to search cutoff `distmax >= 0`
/// (MuJoCo `mj_geomDistance`, Round-2 L8).
///
/// Per-geom solver margins on `a` and `b` are stripped during evaluation so the returned
/// quantity is pure geometric surface distance `[m]`. Swapping `(a, b)` preserves
/// `distance_m`, flips `normal_a_to_b`, and swaps `(from_a, to_b)`.
///
/// # Errors
/// Refuses non-finite or negative `distmax`, unsupported collider pairs, or invalid poses.
pub fn geom_distance(
    a: &PosedGeom<'_>,
    b: &PosedGeom<'_>,
    distmax: f64,
    config: &DispatchConfig,
    scratch: &mut NarrowphaseScratch,
) -> Result<GeomDistanceOutcome, DispatchError> {
    if !distmax.is_finite() || distmax < 0.0 {
        return Err(DispatchError::InvalidDistanceCutoff { distmax });
    }
    let min_cap = config
        .heightfield_max_contacts
        .max(config.sdf.max_contacts_per_pair)
        .max(32);
    if scratch.distance_buf.len() < min_cap {
        scratch.distance_buf.resize(
            min_cap,
            ContactPoint {
                position: [0.0; 3],
                normal: [0.0, 0.0, 1.0],
                tangent1: [1.0, 0.0, 0.0],
                tangent2: [0.0, 1.0, 0.0],
                distance: 0.0,
            },
        );
    }

    // Strip solver margins so geom_distance measures pure surface separation/penetration.
    let pure_a = PosedGeom { margin: 0.0, ..*a };
    let pure_b = PosedGeom { margin: 0.0, ..*b };
    let query = ContactQuery::new(distmax);

    // Temporarily move distance_buf out of scratch to avoid aliasing `scratch` borrows.
    let mut buf = core::mem::take(&mut scratch.distance_buf);
    let res = collide_geom_pair(&pure_a, &pure_b, &query, config, scratch, None, &mut buf);
    let receipt = match res {
        Ok(r) => r,
        Err(e) => {
            scratch.distance_buf = buf;
            return Err(e);
        }
    };

    let mut best_idx: Option<usize> = None;
    let mut best_dist = distmax;
    for (idx, cp) in buf[..receipt.count].iter().enumerate() {
        if cp.distance.is_finite()
            && cp.distance <= distmax
            && (best_idx.is_none() || cp.distance < best_dist)
        {
            best_dist = cp.distance;
            best_idx = Some(idx);
        }
    }

    let outcome = if let Some(idx) = best_idx {
        let cp = buf[idx];
        let half = 0.5 * cp.distance;
        let from_a = [
            cp.position[0] - half * cp.normal[0],
            cp.position[1] - half * cp.normal[1],
            cp.position[2] - half * cp.normal[2],
        ];
        let to_b = [
            cp.position[0] + half * cp.normal[0],
            cp.position[1] + half * cp.normal[1],
            cp.position[2] + half * cp.normal[2],
        ];
        GeomDistanceOutcome {
            distance_m: cp.distance,
            within_cutoff: true,
            from_a,
            to_b,
            normal_a_to_b: cp.normal,
            route: receipt.route,
        }
    } else {
        GeomDistanceOutcome {
            distance_m: distmax,
            within_cutoff: false,
            from_a: [0.0; 3],
            to_b: [0.0; 3],
            normal_a_to_b: [0.0; 3],
            route: receipt.route,
        }
    };
    scratch.distance_buf = buf;
    Ok(outcome)
}

/// Minimum signed surface distance outcome across two multi-geom bodies/subtrees
/// returned by [`object_distance`] (MuJoCo `mj_objectDistance` / body-to-body semantics).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ObjectDistanceOutcome {
    /// Minimum signed surface distance `[m]` across all supported pairs (`== distmax` if none within cutoff).
    pub distance_m: f64,
    /// `true` when at least one pair lies within `distmax`.
    pub within_cutoff: bool,
    /// Index of the winning geom in `group_a` (`None` when `!within_cutoff`).
    pub geom_a_index: Option<usize>,
    /// Index of the winning geom in `group_b` (`None` when `!within_cutoff`).
    pub geom_b_index: Option<usize>,
    /// Closest witness point on `group_a[geom_a_index]` in world coordinates `[m]`.
    pub from_a: [f64; 3],
    /// Closest witness point on `group_b[geom_b_index]` in world coordinates `[m]`.
    pub to_b: [f64; 3],
    /// Unit normal pointing from `group_a` toward `group_b`.
    pub normal_a_to_b: [f64; 3],
    /// Underlying narrowphase route of the winning pair (`None` when `!within_cutoff`).
    pub route: Option<NarrowphaseRoute>,
}

impl ObjectDistanceOutcome {
    /// Pack `[from_a, to_b]` into MuJoCo's canonical `fromto[6]` layout.
    #[must_use]
    pub const fn fromto(&self) -> [f64; 6] {
        [
            self.from_a[0],
            self.from_a[1],
            self.from_a[2],
            self.to_b[0],
            self.to_b[1],
            self.to_b[2],
        ]
    }
}

/// Compute the minimum signed surface distance and closest-point witness pair between
/// two multi-geom bodies or subtrees (`group_a` × `group_b`) up to search cutoff
/// `distmax >= 0` (MuJoCo `mj_objectDistance` semantics).
///
/// Dynamically tightens the active positive search cutoff as closer pairs are found.
/// Non-collidable pair combinations (`DispatchError::UnsupportedPair`, e.g. plane–plane)
/// are skipped cleanly while invalid cutoffs or malformed poses still fail closed.
///
/// # Errors
/// Refuses non-finite or negative `distmax` or any non-`UnsupportedPair` narrowphase refusal.
pub fn object_distance(
    group_a: &[PosedGeom<'_>],
    group_b: &[PosedGeom<'_>],
    distmax: f64,
    config: &DispatchConfig,
    scratch: &mut NarrowphaseScratch,
) -> Result<ObjectDistanceOutcome, DispatchError> {
    if !distmax.is_finite() || distmax < 0.0 {
        return Err(DispatchError::InvalidDistanceCutoff { distmax });
    }
    let mut best = ObjectDistanceOutcome {
        distance_m: distmax,
        within_cutoff: false,
        geom_a_index: None,
        geom_b_index: None,
        from_a: [0.0; 3],
        to_b: [0.0; 3],
        normal_a_to_b: [0.0; 3],
        route: None,
    };

    for (ia, ga) in group_a.iter().enumerate() {
        for (ib, gb) in group_b.iter().enumerate() {
            // Tighten the positive search radius to the best separation found so far;
            // once penetration (`best.distance_m < 0`) is found, clamp query cutoff to `0.0`
            // so deeper penetrations are still detected without paying for separated queries.
            let cur_cutoff = if best.within_cutoff {
                best.distance_m.max(0.0)
            } else {
                distmax
            };
            let res = match geom_distance(ga, gb, cur_cutoff, config, scratch) {
                Ok(r) => r,
                Err(
                    DispatchError::UnsupportedPair { .. }
                    | DispatchError::Convex(GeneralContactError::NoContactModel)
                    | DispatchError::Primitive(PrimitiveContactError::NoContactModel { .. }),
                ) => continue,
                Err(e) => return Err(e),
            };
            if res.within_cutoff && (!best.within_cutoff || res.distance_m < best.distance_m) {
                best = ObjectDistanceOutcome {
                    distance_m: res.distance_m,
                    within_cutoff: true,
                    geom_a_index: Some(ia),
                    geom_b_index: Some(ib),
                    from_a: res.from_a,
                    to_b: res.to_b,
                    normal_a_to_b: res.normal_a_to_b,
                    route: Some(res.route),
                };
            }
        }
    }

    Ok(best)
}

#[cfg(test)]
mod tests {
    use super::*;
    use fs_geom::heightfield::{HeightFieldChart, HeightFieldExtent};

    fn zero_cp() -> ContactPoint {
        ContactPoint {
            position: [0.0; 3],
            normal: [0.0, 0.0, 1.0],
            tangent1: [1.0, 0.0, 0.0],
            tangent2: [0.0, 1.0, 0.0],
            distance: 0.0,
        }
    }

    #[test]
    fn dispatch_routes_analytic_convex_heightfield_hull_and_sdf_symmetrically() {
        let cfg = DispatchConfig::default();
        let mut scratch = NarrowphaseScratch::for_config(&cfg);
        let q = ContactQuery::new(0.0);
        let mut out_ab = [zero_cp(); 16];
        let mut out_ba = [zero_cp(); 16];

        // 1. Analytic primitive pair (sphere-box).
        let sphere = PosedGeom::new(
            GeomCollider::Primitive(ColliderShape::Sphere { radius: 0.5 }),
            ColliderPose::from_translation([0.0, 0.0, 0.9]),
        );
        let bx = PosedGeom::new(
            GeomCollider::Primitive(ColliderShape::Box {
                half_extents: [0.5, 0.5, 0.5],
            }),
            ColliderPose::IDENTITY,
        );
        let r_ab = collide_geom_pair(&sphere, &bx, &q, &cfg, &mut scratch, None, &mut out_ab)
            .expect("sphere-box");
        assert_eq!(r_ab.route, NarrowphaseRoute::AnalyticPrimitive);
        assert_eq!(r_ab.count, 1);

        // 2. General convex pair (cylinder-box) symmetry.
        let cyl = PosedGeom::new(
            GeomCollider::Primitive(ColliderShape::Cylinder {
                radius: 0.2,
                half_length: 0.3,
            }),
            ColliderPose::from_translation([0.0, 0.0, 0.75]),
        );
        let c_ab = collide_geom_pair(&cyl, &bx, &q, &cfg, &mut scratch, None, &mut out_ab)
            .expect("cyl-box");
        let c_ba = collide_geom_pair(&bx, &cyl, &q, &cfg, &mut scratch, None, &mut out_ba)
            .expect("box-cyl");
        assert_eq!(c_ab.route, NarrowphaseRoute::GeneralConvex);
        assert!(c_ab.count >= 1 && c_ab.count == c_ba.count);
        assert!((out_ab[0].normal[2] + out_ba[0].normal[2]).abs() <= 1.0e-12);

        // 3. HeightField vs ConvexHull (new capability!) + swap symmetry.
        let chart = HeightFieldChart::new(
            3,
            3,
            HeightFieldExtent {
                size_x_m: 2.0,
                size_y_m: 2.0,
                elev_scale_m: 1.0,
                base_thickness_m: 0.5,
            },
            vec![0.0; 9],
        )
        .expect("flat hf");
        let pts = [
            [-0.2, -0.2, -0.2],
            [0.2, -0.2, -0.2],
            [0.2, 0.2, -0.2],
            [-0.2, 0.2, -0.2],
            [-0.2, -0.2, 0.2],
            [0.2, -0.2, 0.2],
            [0.2, 0.2, 0.2],
            [-0.2, 0.2, 0.2],
        ];
        let hull = ConvexHull::from_points(&pts).expect("cube hull");
        let hf_geom = PosedGeom::new(GeomCollider::HeightField(&chart), ColliderPose::IDENTITY);
        let hull_geom = PosedGeom::new(
            GeomCollider::Hull(&hull),
            ColliderPose::from_translation([0.0, 0.0, 0.15]),
        );
        let h_ab = collide_geom_pair(&hf_geom, &hull_geom, &q, &cfg, &mut scratch, None, &mut out_ab)
            .expect("hf-hull");
        let h_ba = collide_geom_pair(&hull_geom, &hf_geom, &q, &cfg, &mut scratch, None, &mut out_ba)
            .expect("hull-hf");
        assert_eq!(h_ab.route, NarrowphaseRoute::HeightFieldHull);
        assert!(h_ab.count >= 1 && h_ab.count == h_ba.count);
        assert!(out_ab[0].normal[2] > 0.99);
        assert!((out_ab[0].normal[2] + out_ba[0].normal[2]).abs() <= 1.0e-12);

        // 4. SDF vs Primitive.
        let sdf_geom = PosedGeom::new(
            GeomCollider::Sdf(SdfGeometry::Primitive(ColliderShape::Sphere { radius: 0.5 })),
            ColliderPose::from_translation([0.0, 0.0, 0.9]),
        );
        let s_ab = collide_geom_pair(&sdf_geom, &bx, &q, &cfg, &mut scratch, None, &mut out_ab)
            .expect("sdf-box");
        assert_eq!(s_ab.route, NarrowphaseRoute::SdfPair);
        assert!(s_ab.count >= 1);

        // 5. HeightField respects zero cap (InvalidContactCap), additive per-geom
        //    margins, and refuses NaN/negative margins on HeightField & SDF pairs.
        let mut zero_cap_cfg = cfg;
        zero_cap_cfg.heightfield_max_contacts = 0;
        let err = collide_geom_pair(
            &hf_geom,
            &hull_geom,
            &q,
            &zero_cap_cfg,
            &mut scratch,
            None,
            &mut out_ab,
        )
        .expect_err("zero heightfield_max_contacts must refuse");
        assert_eq!(
            err,
            DispatchError::HeightField(HeightFieldContactError::InvalidContactCap)
        );

        let hovering_sphere = PosedGeom {
            collider: GeomCollider::Primitive(ColliderShape::Sphere { radius: 0.1 }),
            pose: ColliderPose::from_translation([0.0, 0.0, 0.12]),
            margin: 0.0,
        };
        let miss = collide_geom_pair(
            &hf_geom,
            &hovering_sphere,
            &q,
            &cfg,
            &mut scratch,
            None,
            &mut out_ab,
        )
        .expect("hovering sphere miss");
        assert_eq!(miss.count, 0);
        let padded_sphere = PosedGeom {
            margin: 0.03,
            ..hovering_sphere
        };
        let hit = collide_geom_pair(
            &hf_geom,
            &padded_sphere,
            &q,
            &cfg,
            &mut scratch,
            None,
            &mut out_ab,
        )
        .expect("hovering sphere with per-geom margin");
        assert!(hit.count >= 1);

        let nan_sphere = PosedGeom {
            margin: f64::NAN,
            ..hovering_sphere
        };
        assert!(
            collide_geom_pair(&hf_geom, &nan_sphere, &q, &cfg, &mut scratch, None, &mut out_ab)
                .is_err()
        );
        let neg_sdf = PosedGeom {
            margin: -0.01,
            ..sdf_geom
        };
        let nan_sdf = PosedGeom {
            margin: f64::NAN,
            ..sdf_geom
        };
        assert!(
            collide_geom_pair(&neg_sdf, &bx, &q, &cfg, &mut scratch, None, &mut out_ab).is_err()
        );
        assert!(
            collide_geom_pair(&nan_sdf, &bx, &q, &cfg, &mut scratch, None, &mut out_ab).is_err()
        );
    }

    #[test]
    fn geom_distance_and_object_distance_match_analytic_witnesses_and_swap_symmetry() {
        let cfg = DispatchConfig::default();
        let mut scratch = NarrowphaseScratch::for_config(&cfg);

        // 1. Separated sphere (center x=0, r=0.5) vs sphere (center x=2.0, r=0.3):
        //    true gap = 1.2 m, from_a = (0.5,0,0), to_b = (1.7,0,0), normal = (+1,0,0).
        let s_a = PosedGeom {
            collider: GeomCollider::Primitive(ColliderShape::Sphere { radius: 0.5 }),
            pose: ColliderPose::IDENTITY,
            margin: 0.25, // must be ignored by pure geom_distance!
        };
        let s_b = PosedGeom::new(
            GeomCollider::Primitive(ColliderShape::Sphere { radius: 0.3 }),
            ColliderPose::from_translation([2.0, 0.0, 0.0]),
        );

        let d_ab = geom_distance(&s_a, &s_b, 2.0, &cfg, &mut scratch).expect("sep ab");
        let d_ba = geom_distance(&s_b, &s_a, 2.0, &cfg, &mut scratch).expect("sep ba");
        assert!(d_ab.within_cutoff && d_ba.within_cutoff);
        assert!((d_ab.distance_m - 1.2).abs() < 1.0e-12);
        assert!((d_ba.distance_m - 1.2).abs() < 1.0e-12);
        assert!((d_ab.from_a[0] - 0.5).abs() < 1.0e-12);
        assert!((d_ab.to_b[0] - 1.7).abs() < 1.0e-12);
        assert!((d_ab.fromto()[0] - 0.5).abs() < 1.0e-12);
        assert!((d_ab.fromto()[3] - 1.7).abs() < 1.0e-12);
        // Swap symmetry: normal flips, from_a <-> to_b swap!
        assert!((d_ab.normal_a_to_b[0] + d_ba.normal_a_to_b[0]).abs() < 1.0e-12);
        assert!((d_ba.from_a[0] - d_ab.to_b[0]).abs() < 1.0e-12);
        assert!((d_ba.to_b[0] - d_ab.from_a[0]).abs() < 1.0e-12);

        // 2. Beyond cutoff (distmax = 1.0 < 1.2) -> within_cutoff == false, distance == distmax.
        let miss = geom_distance(&s_a, &s_b, 1.0, &cfg, &mut scratch).expect("beyond cutoff");
        assert!(!miss.within_cutoff);
        assert_eq!(miss.distance_m, 1.0);
        assert_eq!(miss.fromto(), [0.0; 6]);

        // 3. Penetrating cylinder vs box (GeneralConvex route) + swap symmetry.
        let bx = PosedGeom::new(
            GeomCollider::Primitive(ColliderShape::Box {
                half_extents: [0.5, 0.5, 0.5],
            }),
            ColliderPose::IDENTITY,
        );
        let cyl = PosedGeom::new(
            GeomCollider::Primitive(ColliderShape::Cylinder {
                radius: 0.2,
                half_length: 0.3,
            }),
            ColliderPose::from_translation([0.0, 0.0, 0.72]),
        );
        let p_ab = geom_distance(&bx, &cyl, 0.5, &cfg, &mut scratch).expect("pen bx-cyl");
        let p_ba = geom_distance(&cyl, &bx, 0.5, &cfg, &mut scratch).expect("pen cyl-bx");
        assert!(p_ab.within_cutoff && p_ba.within_cutoff);
        // Box top at z=0.5, cyl bottom at z=0.72-0.3=0.42 -> penetration = -0.08 m!
        assert!((p_ab.distance_m + 0.08).abs() < 1.0e-6, "got {}", p_ab.distance_m);
        assert!((p_ab.distance_m - p_ba.distance_m).abs() < 1.0e-12);
        assert!((p_ab.from_a[2] - 0.5).abs() < 1.0e-6);
        assert!((p_ab.to_b[2] - 0.42).abs() < 1.0e-6);
        assert!((p_ab.normal_a_to_b[2] + p_ba.normal_a_to_b[2]).abs() < 1.0e-12);

        // 4. Multi-geom object_distance with branch-and-bound tightening and Plane-Plane skip!
        let plane = PosedGeom::new(
            GeomCollider::Primitive(ColliderShape::Plane),
            ColliderPose::IDENTITY,
        );
        let far_sphere = PosedGeom::new(
            GeomCollider::Primitive(ColliderShape::Sphere { radius: 0.2 }),
            ColliderPose::from_translation([5.0, 0.0, 1.0]),
        );
        let near_sphere = PosedGeom::new(
            GeomCollider::Primitive(ColliderShape::Sphere { radius: 0.2 }),
            ColliderPose::from_translation([1.4, 0.0, 0.0]),
        );
        let group_a = [plane, s_a];
        let group_b = [plane, far_sphere, near_sphere];
        let obj = object_distance(&group_a, &group_b, 3.0, &cfg, &mut scratch).expect("obj dist");
        assert!(obj.within_cutoff);
        // `s_a` (r=0.5 at z=0) vs `plane` (z=0) penetrates by -0.5 m, beating `plane` vs `near_sphere` (-0.2 m)!
        assert_eq!(obj.geom_a_index, Some(1));
        assert_eq!(obj.geom_b_index, Some(0));
        assert!((obj.distance_m + 0.5).abs() < 1.0e-12);

        // Lifting s_a out of the plane makes `plane` (0) vs `near_sphere` (2) the global winner (-0.2 m).
        let s_a_lifted = PosedGeom::new(
            GeomCollider::Primitive(ColliderShape::Sphere { radius: 0.5 }),
            ColliderPose::from_translation([0.0, 0.0, 2.0]),
        );
        let obj_lifted = object_distance(&[plane, s_a_lifted], &group_b, 3.0, &cfg, &mut scratch)
            .expect("obj lifted dist");
        assert!(obj_lifted.within_cutoff);
        assert_eq!(obj_lifted.geom_a_index, Some(0));
        assert_eq!(obj_lifted.geom_b_index, Some(2));
        assert!((obj_lifted.distance_m + 0.2).abs() < 1.0e-12);

        // Also test separated positive distance branch-and-bound tightening (group_a = [s_a], group_b = [far_sphere, mid_sphere]).
        let mid_sphere = PosedGeom::new(
            GeomCollider::Primitive(ColliderShape::Sphere { radius: 0.2 }),
            ColliderPose::from_translation([1.4, 0.0, 0.0]),
        );
        let obj_sep = object_distance(&[s_a], &[far_sphere, mid_sphere], 10.0, &cfg, &mut scratch)
            .expect("obj sep dist");
        assert!(obj_sep.within_cutoff);
        assert_eq!(obj_sep.geom_a_index, Some(0));
        assert_eq!(obj_sep.geom_b_index, Some(1));
        assert!((obj_sep.distance_m - 0.7).abs() < 1.0e-12);

        // 5. Invalid distmax refusals.
        assert!(matches!(
            geom_distance(&s_a, &s_b, -0.1, &cfg, &mut scratch),
            Err(DispatchError::InvalidDistanceCutoff { .. })
        ));
        assert!(matches!(
            object_distance(&group_a, &group_b, f64::NAN, &cfg, &mut scratch),
            Err(DispatchError::InvalidDistanceCutoff { .. })
        ));
    }

    #[test]
    fn sphere_on_torus_symmetry_axis_uses_multicontact_ring_not_biased_single_normal() {
        let torus = ParametricSdf::Torus {
            major_radius_m: 0.20,
            minor_radius_m: 0.05,
        };
        let a = PosedGeom::new(
            GeomCollider::Sdf(SdfGeometry::Parametric(torus)),
            ColliderPose::from_translation([0.0, 0.0, 0.0]),
        );
        // Sphere centered directly on torus symmetry axis (rho == 0) resting in the torus hole:
        // dist from (0,0,0.12) to ring at rho=0.20, z=0 is sqrt(0.04 + 0.0144) - 0.05 = 0.18324 m.
        let b = PosedGeom::new(
            GeomCollider::Primitive(ColliderShape::Sphere { radius: 0.20 }),
            ColliderPose::from_translation([0.0, 0.0, 0.12]),
        );
        let cfg = DispatchConfig::default();
        let mut scratch = NarrowphaseScratch::for_config(&cfg);
        let zero_cp = ContactPoint {
            position: [0.0; 3],
            normal: [0.0, 0.0, 1.0],
            tangent1: [1.0, 0.0, 0.0],
            tangent2: [0.0, 1.0, 0.0],
            distance: 0.0,
        };
        let mut out = [zero_cp; 16];
        let rec = collide_geom_pair(
            &a,
            &b,
            &ContactQuery::new(0.0),
            &cfg,
            &mut scratch,
            None,
            &mut out,
        )
        .expect("torus-axis sphere contact");
        assert!(
            rec.count >= 2,
            "sphere on torus symmetry axis must fall back to multi-contact ring support, got count={}",
            rec.count
        );
        // Off-axis sphere touching torus wall uses exact 1-contact analytic path.
        let b_off = PosedGeom::new(
            GeomCollider::Primitive(ColliderShape::Sphere { radius: 0.06 }),
            ColliderPose::from_translation([0.20, 0.0, 0.10]),
        );
        let rec_off = collide_geom_pair(
            &a,
            &b_off,
            &ContactQuery::new(0.0),
            &cfg,
            &mut scratch,
            None,
            &mut out,
        )
        .expect("off-axis torus contact");
        assert_eq!(rec_off.count, 1);
        assert!((out[0].normal[2] - 1.0).abs() < 1e-12);
        assert!((out[0].distance - (0.05 - 0.06)).abs() < 1e-12);

        // Sphere centered directly at a Bowl's spherical cavity center `(0, 0, 0)` must
        // fall back to multi-contact hemisphere support (not a single biased normal!).
        let bowl = PosedGeom::new(
            GeomCollider::Sdf(SdfGeometry::Parametric(ParametricSdf::Bowl {
                radius_m: 0.22,
                wall_half_thickness_m: 0.02,
                rim_height_m: 0.0,
            })),
            ColliderPose::from_translation([0.0, 0.0, 0.0]),
        );
        let sphere_center = PosedGeom::new(
            GeomCollider::Primitive(ColliderShape::Sphere { radius: 0.21 }),
            ColliderPose::from_translation([0.0, 0.0, 0.0]),
        );
        let rec_bowl = collide_geom_pair(
            &bowl,
            &sphere_center,
            &ContactQuery::new(0.0),
            &cfg,
            &mut scratch,
            None,
            &mut out,
        )
        .expect("bowl cavity-center sphere contact");
        assert!(
            rec_bowl.count >= 2,
            "sphere at bowl cavity center must use multi-contact fallback, got count={}",
            rec_bowl.count
        );
    }

    #[test]
    fn wave105_mesh_primitive_hull_sdf_mesh_hull_and_heightfield_sdf_full_coverage() {
        use crate::sdf::{
            SdfContactAuthority, SdfContactScratch, collide_heightfield_sdf_into,
            collide_hull_sdf_into, collide_mesh_hull_into, hull_signed_distance_and_gradient,
        };

        let cfg = DispatchConfig::default();
        let mut scratch = NarrowphaseScratch::for_config(&cfg);
        let q = ContactQuery::new(0.0);
        let mut out_ab = [zero_cp(); 32];
        let mut out_ba = [zero_cp(); 32];

        // 0. Exact oracle check for `hull_signed_distance_and_gradient` on a box hull.
        let box_hull = ConvexHull::box_hull([0.20, 0.20, 0.20]).expect("box hull");
        let (d_in, g_in) = hull_signed_distance_and_gradient(&box_hull, [0.0, 0.0, -0.18]);
        assert!((d_in + 0.02).abs() < 1.0e-12, "interior dist got {d_in}");
        assert!((g_in[2] + 1.0).abs() < 1.0e-12, "interior grad got {g_in:?}");
        let (d_face, g_face) = hull_signed_distance_and_gradient(&box_hull, [0.05, -0.05, 0.25]);
        assert!((d_face - 0.05).abs() < 1.0e-12, "face ext dist got {d_face}");
        assert!((g_face[2] - 1.0).abs() < 1.0e-12, "face ext grad got {g_face:?}");
        let (d_corner, g_corner) =
            hull_signed_distance_and_gradient(&box_hull, [0.50, 0.60, 0.20]);
        assert!(
            (d_corner - 0.50).abs() < 1.0e-12,
            "edge ext dist got {d_corner}"
        );
        assert!((g_corner[0] - 0.6).abs() < 1.0e-12 && (g_corner[1] - 0.8).abs() < 1.0e-12);

        // Large 4m x 4m 2-triangle floor TriangleMesh at z = 0.
        let floor_verts = vec![
            [-2.0, -2.0, 0.0],
            [2.0, -2.0, 0.0],
            [2.0, 2.0, 0.0],
            [-2.0, 2.0, 0.0],
        ];
        let floor_tris = vec![[0usize, 1, 2], [0, 2, 3]];
        let floor_bvh = TriangleBvh::from_mesh(&floor_verts, &floor_tris).expect("floor bvh");
        let floor_geom = PosedGeom::new(
            GeomCollider::TriangleMesh(&floor_bvh),
            ColliderPose::IDENTITY,
        );

        // 1. TriangleMesh vs Primitive (Sphere, Box, Capsule) + swap symmetry + geom_distance.
        let sphere_pen = PosedGeom::new(
            GeomCollider::Primitive(ColliderShape::Sphere { radius: 0.15 }),
            ColliderPose::from_translation([0.4, -0.3, 0.12]),
        );
        let mp_ab = collide_geom_pair(
            &floor_geom,
            &sphere_pen,
            &q,
            &cfg,
            &mut scratch,
            None,
            &mut out_ab,
        )
        .expect("mesh-sphere");
        let mp_ba = collide_geom_pair(
            &sphere_pen,
            &floor_geom,
            &q,
            &cfg,
            &mut scratch,
            None,
            &mut out_ba,
        )
        .expect("sphere-mesh");
        assert_eq!(mp_ab.route, NarrowphaseRoute::MeshSdf);
        assert_eq!(mp_ba.route, NarrowphaseRoute::MeshSdf);
        assert!(mp_ba.swapped && !mp_ab.swapped);
        assert!(mp_ab.count >= 1 && mp_ab.count == mp_ba.count);
        assert!(
            (out_ab[0].distance + 0.03).abs() < 1.0e-12,
            "mesh-sphere depth got {}",
            out_ab[0].distance
        );
        assert!((out_ab[0].normal[2] - 1.0).abs() < 1.0e-12);
        assert!((out_ab[0].normal[2] + out_ba[0].normal[2]).abs() < 1.0e-12);

        let sphere_sep = PosedGeom::new(
            GeomCollider::Primitive(ColliderShape::Sphere { radius: 0.15 }),
            ColliderPose::from_translation([0.4, -0.3, 0.25]),
        );
        let d_ms_ab = geom_distance(&floor_geom, &sphere_sep, 0.30, &cfg, &mut scratch)
            .expect("geom_distance mesh-sphere");
        let d_ms_ba = geom_distance(&sphere_sep, &floor_geom, 0.30, &cfg, &mut scratch)
            .expect("geom_distance sphere-mesh");
        assert!(d_ms_ab.within_cutoff && d_ms_ba.within_cutoff);
        assert!(
            (d_ms_ab.distance_m - 0.10).abs() < 1.0e-12,
            "got {}",
            d_ms_ab.distance_m
        );
        assert!((d_ms_ab.distance_m - d_ms_ba.distance_m).abs() < 1.0e-12);
        assert!((d_ms_ab.from_a[2] - 0.0).abs() < 1.0e-12);
        assert!((d_ms_ab.to_b[2] - 0.10).abs() < 1.0e-12);
        assert!((d_ms_ab.normal_a_to_b[2] + d_ms_ba.normal_a_to_b[2]).abs() < 1.0e-12);

        // Flat Box resting on giant 4m floor TriangleMesh (shifted strictly inside Triangle 0!)
        // must get full multi-corner support with ZERO phantom sideways-normal contacts.
        let box_pen = PosedGeom::new(
            GeomCollider::Primitive(ColliderShape::Box {
                half_extents: [0.20, 0.20, 0.20],
            }),
            ColliderPose::from_translation([0.70, -0.50, 0.18]),
        );
        let mb_rec = collide_geom_pair(
            &floor_geom,
            &box_pen,
            &q,
            &cfg,
            &mut scratch,
            None,
            &mut out_ab,
        )
        .expect("mesh-box");
        assert!(mb_rec.count >= 4, "expected >=4 corners, got {}", mb_rec.count);
        let (mut min_x, mut max_x, mut min_y, mut max_y) =
            (f64::INFINITY, f64::NEG_INFINITY, f64::INFINITY, f64::NEG_INFINITY);
        for cp in &out_ab[..mb_rec.count] {
            assert!(
                cp.normal[2] > 0.999,
                "flat mesh-box emitted phantom non-vertical normal {:?}",
                cp.normal
            );
            assert!(
                (cp.distance + 0.02).abs() < 1.0e-6,
                "flat mesh-box depth mismatch: {}",
                cp.distance
            );
            min_x = min_x.min(cp.position[0]);
            max_x = max_x.max(cp.position[0]);
            min_y = min_y.min(cp.position[1]);
            max_y = max_y.max(cp.position[1]);
        }
        assert!(
            (max_x - min_x) >= 0.30 && (max_y - min_y) >= 0.30,
            "mesh-box flat resting support too narrow: span_x={}, span_y={}",
            max_x - min_x,
            max_y - min_y
        );

        // Horizontal Capsule resting on floor TriangleMesh gets both endpoints.
        let cap_horiz = PosedGeom::new(
            GeomCollider::Primitive(ColliderShape::Capsule {
                radius: 0.10,
                half_length: 0.25,
            }),
            ColliderPose::from_axis_angle(
                [0.0, 0.0, 0.08],
                [0.0, 1.0, 0.0],
                core::f64::consts::FRAC_PI_2,
            )
            .expect("cap rot"),
        );
        let mc_rec = collide_geom_pair(
            &floor_geom,
            &cap_horiz,
            &q,
            &cfg,
            &mut scratch,
            None,
            &mut out_ab,
        )
        .expect("mesh-capsule");
        assert!(mc_rec.count >= 2);
        assert!((out_ab[0].distance + 0.02).abs() < 1.0e-9);
        assert!(out_ab[0].normal[2] > 0.999);

        // 2. TriangleMesh vs ConvexHull: flat 4-corner support, exact geom_distance, swap symmetry.
        let hull_pen = PosedGeom::new(
            GeomCollider::Hull(&box_hull),
            ColliderPose::from_translation([0.0, 0.0, 0.18]),
        );
        let mh_ab = collide_geom_pair(
            &floor_geom,
            &hull_pen,
            &q,
            &cfg,
            &mut scratch,
            None,
            &mut out_ab,
        )
        .expect("mesh-hull");
        let mh_ba = collide_geom_pair(
            &hull_pen,
            &floor_geom,
            &q,
            &cfg,
            &mut scratch,
            None,
            &mut out_ba,
        )
        .expect("hull-mesh");
        assert_eq!(mh_ab.route, NarrowphaseRoute::MeshHull);
        assert_eq!(mh_ba.route, NarrowphaseRoute::MeshHull);
        assert!(mh_ba.swapped && !mh_ab.swapped);
        assert!(mh_ab.count >= 4 && mh_ab.count == mh_ba.count);
        assert!(
            (out_ab[0].distance + 0.02).abs() < 1.0e-12,
            "mesh-hull depth got {}",
            out_ab[0].distance
        );
        assert!((out_ab[0].normal[2] - 1.0).abs() < 1.0e-12);
        assert!((out_ab[0].normal[2] + out_ba[0].normal[2]).abs() < 1.0e-12);
        let (mut hmin_x, mut hmax_x, mut hmin_y, mut hmax_y) =
            (f64::INFINITY, f64::NEG_INFINITY, f64::INFINITY, f64::NEG_INFINITY);
        for cp in &out_ab[..mh_ab.count] {
            assert!(
                cp.normal[2] > 0.999,
                "flat mesh-hull emitted phantom non-vertical normal {:?}",
                cp.normal
            );
            assert!(
                (cp.distance + 0.02).abs() < 1.0e-6,
                "flat mesh-hull depth mismatch: {}",
                cp.distance
            );
            hmin_x = hmin_x.min(cp.position[0]);
            hmax_x = hmax_x.max(cp.position[0]);
            hmin_y = hmin_y.min(cp.position[1]);
            hmax_y = hmax_y.max(cp.position[1]);
        }
        assert!(
            (hmax_x - hmin_x) >= 0.30 && (hmax_y - hmin_y) >= 0.30,
            "mesh-hull flat resting support too narrow: span_x={}, span_y={}",
            hmax_x - hmin_x,
            hmax_y - hmin_y
        );

        let hull_sep = PosedGeom::new(
            GeomCollider::Hull(&box_hull),
            ColliderPose::from_translation([0.0, 0.0, 0.27]),
        );
        let d_mh_ab = geom_distance(&floor_geom, &hull_sep, 0.25, &cfg, &mut scratch)
            .expect("geom_distance mesh-hull");
        let d_mh_ba = geom_distance(&hull_sep, &floor_geom, 0.25, &cfg, &mut scratch)
            .expect("geom_distance hull-mesh");
        assert!(d_mh_ab.within_cutoff && d_mh_ba.within_cutoff);
        assert!((d_mh_ab.distance_m - 0.07).abs() < 1.0e-12);
        assert!((d_mh_ab.distance_m - d_mh_ba.distance_m).abs() < 1.0e-12);
        assert!((d_mh_ab.from_a[2] - 0.0).abs() < 1.0e-12);
        assert!((d_mh_ab.to_b[2] - 0.07).abs() < 1.0e-12);
        assert!((d_mh_ab.normal_a_to_b[2] + d_mh_ba.normal_a_to_b[2]).abs() < 1.0e-12);

        // 3. ConvexHull vs ParametricSdf (Bowl cavity + inner wall + Torus) + swap symmetry.
        let small_hull = ConvexHull::box_hull([0.08, 0.08, 0.08]).expect("small hull");
        let bowl_geom = PosedGeom::new(
            GeomCollider::Sdf(SdfGeometry::Parametric(ParametricSdf::Bowl {
                radius_m: 0.30,
                wall_half_thickness_m: 0.02,
                rim_height_m: 0.0,
            })),
            ColliderPose::IDENTITY,
        );
        // Inside cavity at (0, 0, -0.05): farthest corner radius is sqrt(0.08^2+0.08^2+0.13^2)=0.172 < 0.28 -> clear!
        let hull_in_cavity = PosedGeom::new(
            GeomCollider::Hull(&small_hull),
            ColliderPose::from_translation([0.0, 0.0, -0.05]),
        );
        let hb_clear = collide_geom_pair(
            &hull_in_cavity,
            &bowl_geom,
            &q,
            &cfg,
            &mut scratch,
            None,
            &mut out_ab,
        )
        .expect("hull inside bowl cavity");
        assert_eq!(hb_clear.route, NarrowphaseRoute::HullSdf);
        assert_eq!(hb_clear.count, 0, "cube inside concave bowl cavity must not collide");

        // Pushed into inner bowl wall: bottom corners at (±0.08, ±0.08, -0.27) -> r = 0.292746
        // lies strictly inside inner wall half [0.28, 0.30], so true depth = 0.28 - 0.292746 = -0.012746 m
        // and outward normal from cube (A) into bowl floor (B) points downward (normal[2] < -0.85).
        let hull_on_bowl = PosedGeom::new(
            GeomCollider::Hull(&small_hull),
            ColliderPose::from_translation([0.0, 0.0, -0.19]),
        );
        let hb_ab = collide_geom_pair(
            &hull_on_bowl,
            &bowl_geom,
            &q,
            &cfg,
            &mut scratch,
            None,
            &mut out_ab,
        )
        .expect("hull-bowl hit");
        let hb_ba = collide_geom_pair(
            &bowl_geom,
            &hull_on_bowl,
            &q,
            &cfg,
            &mut scratch,
            None,
            &mut out_ba,
        )
        .expect("bowl-hull hit");
        assert_eq!(hb_ab.route, NarrowphaseRoute::HullSdf);
        assert_eq!(hb_ba.route, NarrowphaseRoute::HullSdf);
        assert!(hb_ba.swapped && !hb_ab.swapped);
        assert!(hb_ab.count >= 4 && hb_ab.count == hb_ba.count);
        let expected_r = (0.08_f64 * 0.08 + 0.08 * 0.08 + 0.27 * 0.27).sqrt();
        let expected_depth = 0.28 - expected_r;
        assert!(
            (out_ab[0].distance - expected_depth).abs() < 1.0e-4,
            "hull-bowl inner-wall depth mismatch: got {}, expected {expected_depth}",
            out_ab[0].distance
        );
        assert!(
            out_ab[0].normal[2] < -0.85,
            "hull-bowl normal must point downward into inner bowl floor, got {:?}",
            out_ab[0].normal
        );
        assert!((out_ab[0].normal[2] + out_ba[0].normal[2]).abs() < 1.0e-12);

        // 4. HeightField (9x9 grid, exercises min/max pyramid!) vs ParametricSdf::Torus + Plane SDF.
        let hf_9x9 = HeightFieldChart::new(
            9,
            9,
            HeightFieldExtent {
                size_x_m: 2.0,
                size_y_m: 2.0,
                elev_scale_m: 1.0,
                base_thickness_m: 0.5,
            },
            vec![0.0; 81],
        )
        .expect("9x9 flat hf");
        let hf_geom = PosedGeom::new(GeomCollider::HeightField(&hf_9x9), ColliderPose::IDENTITY);
        let torus_pen = PosedGeom::new(
            GeomCollider::Sdf(SdfGeometry::Parametric(ParametricSdf::Torus {
                major_radius_m: 0.25,
                minor_radius_m: 0.05,
            })),
            ColliderPose::from_translation([0.0, 0.0, 0.03]),
        );
        let ht_ab = collide_geom_pair(
            &hf_geom,
            &torus_pen,
            &q,
            &cfg,
            &mut scratch,
            None,
            &mut out_ab,
        )
        .expect("hf-torus");
        let ht_ba = collide_geom_pair(
            &torus_pen,
            &hf_geom,
            &q,
            &cfg,
            &mut scratch,
            None,
            &mut out_ba,
        )
        .expect("torus-hf");
        assert_eq!(ht_ab.route, NarrowphaseRoute::HeightFieldSdf);
        assert_eq!(ht_ba.route, NarrowphaseRoute::HeightFieldSdf);
        assert!(ht_ba.swapped && !ht_ab.swapped);
        assert!(ht_ab.count >= 4 && ht_ab.count == ht_ba.count);
        assert!(
            (out_ab[0].distance + 0.02).abs() < 1.0e-6,
            "hf-torus depth got {}",
            out_ab[0].distance
        );
        assert!(out_ab[0].normal[2] > 0.999);
        assert!((out_ab[0].normal[2] + out_ba[0].normal[2]).abs() < 1.0e-12);
        let (mut tmin_x, mut tmax_x, mut tmin_y, mut tmax_y) =
            (f64::INFINITY, f64::NEG_INFINITY, f64::INFINITY, f64::NEG_INFINITY);
        for cp in &out_ab[..ht_ab.count] {
            tmin_x = tmin_x.min(cp.position[0]);
            tmax_x = tmax_x.max(cp.position[0]);
            tmin_y = tmin_y.min(cp.position[1]);
            tmax_y = tmax_y.max(cp.position[1]);
        }
        assert!(
            (tmax_x - tmin_x) >= 0.40 && (tmax_y - tmin_y) >= 0.40,
            "hf-torus ring support too narrow: span_x={}, span_y={}",
            tmax_x - tmin_x,
            tmax_y - tmin_y
        );

        let torus_sep = PosedGeom::new(
            GeomCollider::Sdf(SdfGeometry::Parametric(ParametricSdf::Torus {
                major_radius_m: 0.25,
                minor_radius_m: 0.05,
            })),
            ColliderPose::from_translation([0.0, 0.0, 0.12]),
        );
        let d_ht_ab = geom_distance(&hf_geom, &torus_sep, 0.20, &cfg, &mut scratch)
            .expect("geom_distance hf-torus");
        let d_ht_ba = geom_distance(&torus_sep, &hf_geom, 0.20, &cfg, &mut scratch)
            .expect("geom_distance torus-hf");
        assert!(d_ht_ab.within_cutoff && d_ht_ba.within_cutoff);
        assert!(
            (d_ht_ab.distance_m - 0.07).abs() < 1.0e-6,
            "hf-torus sep got {}",
            d_ht_ab.distance_m
        );
        assert!((d_ht_ab.distance_m - d_ht_ba.distance_m).abs() < 1.0e-12);
        assert!((d_ht_ab.normal_a_to_b[2] + d_ht_ba.normal_a_to_b[2]).abs() < 1.0e-12);

        // Unbounded Plane passed as Sdf against HeightField must work cleanly when penetrating and separated.
        let plane_overlapping = PosedGeom::new(
            GeomCollider::Sdf(SdfGeometry::Primitive(ColliderShape::Plane)),
            ColliderPose::from_translation([0.0, 0.0, 0.02]),
        );
        let hp_hit = collide_geom_pair(
            &hf_geom,
            &plane_overlapping,
            &q,
            &cfg,
            &mut scratch,
            None,
            &mut out_ab,
        )
        .expect("hf-plane-sdf hit");
        assert_eq!(hp_hit.route, NarrowphaseRoute::HeightFieldSdf);
        assert!(hp_hit.count >= 4);
        assert!((out_ab[0].distance + 0.02).abs() < 1.0e-12);
        let plane_below_clear = PosedGeom::new(
            GeomCollider::Sdf(SdfGeometry::Primitive(ColliderShape::Plane)),
            ColliderPose::from_translation([0.0, 0.0, -1.0]),
        );
        let hp_clear = collide_geom_pair(
            &hf_geom,
            &plane_below_clear,
            &q,
            &cfg,
            &mut scratch,
            None,
            &mut out_ab,
        )
        .expect("hf-plane-sdf clear");
        assert_eq!(hp_clear.count, 0);

        // 5. Warm zero-allocation invariance + Verified separation certificate for all 3 new _into kernels.
        let mut s_scratch = SdfContactScratch::default();
        let mut s_out = Vec::new();
        let torus_sdf = PosedSdf::from_parametric(
            ParametricSdf::Torus {
                major_radius_m: 0.25,
                minor_radius_m: 0.05,
            },
            ColliderPose::from_translation([0.0, 0.0, 0.03]),
        )
        .expect("torus posed");
        let r_hs1 = collide_hull_sdf_into(
            &small_hull,
            &ColliderPose::from_translation([0.25, 0.0, 0.14]),
            &torus_sdf,
            &cfg.sdf,
            &mut s_scratch,
            &mut s_out,
        )
        .expect("hull-sdf warm 1");
        assert!(r_hs1.emitted_contacts >= 1);
        let r_mh1 = collide_mesh_hull_into(
            &floor_bvh,
            &ColliderPose::IDENTITY,
            &box_hull,
            &ColliderPose::from_translation([0.0, 0.0, 0.18]),
            &cfg.sdf,
            &mut s_scratch,
            &mut s_out,
        )
        .expect("mesh-hull warm 1");
        assert!(r_mh1.emitted_contacts >= 4);
        let r_hf1 = collide_heightfield_sdf_into(
            &hf_9x9,
            &ColliderPose::IDENTITY,
            &torus_sdf,
            &cfg.sdf,
            &mut s_scratch,
            &mut s_out,
        )
        .expect("hf-sdf warm 1");
        assert!(r_hf1.emitted_contacts >= 4);

        let snap = s_scratch.snapshot();
        let out_ptr = s_out.as_ptr();
        let out_cap = s_out.capacity();
        let r_hs2 = collide_hull_sdf_into(
            &small_hull,
            &ColliderPose::from_translation([0.25, 0.0, 0.14]),
            &torus_sdf,
            &cfg.sdf,
            &mut s_scratch,
            &mut s_out,
        )
        .expect("hull-sdf warm 2");
        assert_eq!(r_hs1, r_hs2);
        assert_eq!(s_scratch.snapshot(), snap);
        assert_eq!(s_out.as_ptr(), out_ptr);
        assert_eq!(s_out.capacity(), out_cap);

        let r_mh2 = collide_mesh_hull_into(
            &floor_bvh,
            &ColliderPose::IDENTITY,
            &box_hull,
            &ColliderPose::from_translation([0.0, 0.0, 0.18]),
            &cfg.sdf,
            &mut s_scratch,
            &mut s_out,
        )
        .expect("mesh-hull warm 2");
        assert_eq!(r_mh1, r_mh2);
        assert_eq!(s_scratch.snapshot(), snap);

        let r_hf2 = collide_heightfield_sdf_into(
            &hf_9x9,
            &ColliderPose::IDENTITY,
            &torus_sdf,
            &cfg.sdf,
            &mut s_scratch,
            &mut s_out,
        )
        .expect("hf-sdf warm 2");
        assert_eq!(r_hf1, r_hf2);
        assert_eq!(s_scratch.snapshot(), snap);

        // Verified separation certificate when mesh bounding sphere clears hull strictly.
        let r_mh_far = collide_mesh_hull_into(
            &floor_bvh,
            &ColliderPose::IDENTITY,
            &box_hull,
            &ColliderPose::from_translation([0.0, 0.0, 5.0]),
            &cfg.sdf,
            &mut s_scratch,
            &mut s_out,
        )
        .expect("mesh-hull far");
        assert_eq!(r_mh_far.emitted_contacts, 0);
        let cert = r_mh_far.separation.expect("verified sep cert");
        assert_eq!(cert.authority, SdfContactAuthority::Verified);
        assert!(cert.lower_bound_m > 1.5);

        // 6. Fail-closed checks: NaN margin, non-finite tangent hint, OutputBufferTooSmall.
        let bad_margin = PosedGeom {
            margin: f64::NAN,
            ..hull_pen
        };
        assert!(
            collide_geom_pair(&floor_geom, &bad_margin, &q, &cfg, &mut scratch, None, &mut out_ab)
                .is_err()
        );
        let bad_hint_q = ContactQuery {
            margin: 0.0,
            tangent_hint_world: Some([f64::NAN, 0.0, 0.0]),
        };
        assert!(
            collide_geom_pair(
                &hf_geom,
                &torus_pen,
                &bad_hint_q,
                &cfg,
                &mut scratch,
                None,
                &mut out_ab,
            )
            .is_err()
        );
        let mut tiny = [zero_cp(); 1];
        assert!(matches!(
            collide_geom_pair(&floor_geom, &hull_pen, &q, &cfg, &mut scratch, None, &mut tiny),
            Err(DispatchError::OutputBufferTooSmall { .. })
        ));

        // 7. Fresh-eyes regressions:
        //    (a) Non-exact ParametricSdf::Bolt vs ConvexHull (conservative AABB pre-cull, never false-culls);
        //    (b) Skinny 12:1 bar Box & tiny 1mm steady-state resting Box on large TriangleMesh floor
        //        must emit ONLY upward vertical normals (zero phantom side-wall normals).
        let bolt_geom = PosedGeom::new(
            GeomCollider::Sdf(SdfGeometry::Parametric(ParametricSdf::Bolt {
                pitch_radius_m: 0.04,
                shank_length_m: 0.12,
                thread_depth_m: 0.008,
                thread_pitch_m: 0.02,
                head_apothem_m: 0.06,
                head_height_m: 0.03,
                chamfer_m: 0.004,
                right_handed: true,
            })),
            ColliderPose::IDENTITY,
        );
        let hull_on_bolt = PosedGeom::new(
            GeomCollider::Hull(&small_hull),
            ColliderPose::from_translation([0.115, 0.0, 0.06]),
        );
        let bolt_ab = collide_geom_pair(
            &hull_on_bolt,
            &bolt_geom,
            &q,
            &cfg,
            &mut scratch,
            None,
            &mut out_ab,
        )
        .expect("hull-bolt hit");
        let bolt_ba = collide_geom_pair(
            &bolt_geom,
            &hull_on_bolt,
            &q,
            &cfg,
            &mut scratch,
            None,
            &mut out_ba,
        )
        .expect("bolt-hull hit");
        assert_eq!(bolt_ab.route, NarrowphaseRoute::HullSdf);
        assert!(bolt_ab.count >= 1 && bolt_ab.count == bolt_ba.count);
        assert!(out_ab[0].distance < 0.0);
        assert!((out_ab[0].normal[0] + out_ba[0].normal[0]).abs() < 1.0e-12);

        let hull_far_bolt = PosedGeom::new(
            GeomCollider::Hull(&small_hull),
            ColliderPose::from_translation([0.50, 0.0, 0.0]),
        );
        let bolt_clear = collide_geom_pair(
            &hull_far_bolt,
            &bolt_geom,
            &q,
            &cfg,
            &mut scratch,
            None,
            &mut out_ab,
        )
        .expect("hull-bolt clear");
        assert_eq!(bolt_clear.count, 0);

        let skinny_bar = PosedGeom::new(
            GeomCollider::Primitive(ColliderShape::Box {
                half_extents: [0.50, 0.04, 0.04],
            }),
            ColliderPose::from_translation([0.30, -0.30, 0.02]), // penetrating 0.02 m into z=0
        );
        let bar_rec = collide_geom_pair(
            &floor_geom,
            &skinny_bar,
            &q,
            &cfg,
            &mut scratch,
            None,
            &mut out_ab,
        )
        .expect("mesh-skinny-bar");
        assert!(bar_rec.count >= 2);
        for cp in &out_ab[..bar_rec.count] {
            assert!(
                cp.normal[2] > 0.999,
                "skinny bar emitted phantom non-vertical normal {:?}",
                cp.normal
            );
            assert!((cp.distance + 0.02).abs() < 1.0e-6);
        }

        let box_1mm = PosedGeom::new(
            GeomCollider::Primitive(ColliderShape::Box {
                half_extents: [0.20, 0.20, 0.20],
            }),
            ColliderPose::from_translation([0.70, -0.50, 0.199]), // 1 mm steady-state resting depth
        );
        let b1_rec = collide_geom_pair(
            &floor_geom,
            &box_1mm,
            &q,
            &cfg,
            &mut scratch,
            None,
            &mut out_ab,
        )
        .expect("mesh-box-1mm");
        assert!(b1_rec.count >= 4);
        for cp in &out_ab[..b1_rec.count] {
            assert!(
                cp.normal[2] > 0.999,
                "1mm resting box emitted phantom non-vertical normal {:?}",
                cp.normal
            );
            assert!((cp.distance + 0.001).abs() < 1.0e-6);
        }
    }
}
