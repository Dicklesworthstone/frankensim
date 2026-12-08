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
use fs_query::sdf::{PosedSdf, SdfGeometry};

use crate::heightfield::{
    DEFAULT_MAX_CONTACTS_PER_PAIR as DEFAULT_HF_MAX_CONTACTS, HeightFieldContactError,
    HeightFieldWorkspace, collide_heightfield, collide_heightfield_hull,
};
use crate::multiccd::{
    ConvexCollider, GeneralContactConfig, GeneralContactError, PosedConvexCollider, collide_convex,
};
use crate::primitives::{self, PairRoute, PrimitiveContactError};
use crate::sdf::{
    SdfCollisionConfig, SdfCollisionError, SdfContact, SdfContactScratch, collide_mesh_sdf_into,
    collide_sdf_into,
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
    /// Indexed triangle mesh BVH (collidable against [`Self::Sdf`]).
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
    /// SDF vs SDF/primitive (`crate::sdf::collide_sdf_into`).
    SdfPair,
    /// Triangle mesh BVH vs SDF (`crate::sdf::collide_mesh_sdf_into`).
    MeshSdf,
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
        (Sdf(sa), Sdf(sb)) => {
            let mut sdf_cfg = config.sdf;
            sdf_cfg.margin = max_margin_propagating_invalid(
                sdf_cfg.margin,
                combined_query_margin(query.margin, a.margin, b.margin),
            );
            let pa = PosedSdf::new(sa, a.pose)
                .map_err(|e| DispatchError::Primitive(PrimitiveContactError::Geometry(e)))?;
            let pb = PosedSdf::new(sb, b.pose)
                .map_err(|e| DispatchError::Primitive(PrimitiveContactError::Geometry(e)))?;
            collide_sdf_into(&pa, &pb, &sdf_cfg, &mut scratch.sdf, &mut scratch.sdf_out)
                .map_err(DispatchError::Sdf)?;
            let count = scratch.sdf_out.len();
            if count > out.len() {
                return Err(DispatchError::OutputBufferTooSmall {
                    needed: count,
                    available: out.len(),
                });
            }
            for (dst, src) in out.iter_mut().zip(&scratch.sdf_out) {
                *dst = src.to_contact_point();
            }
            Ok(DispatchReceipt {
                count,
                route: NarrowphaseRoute::SdfPair,
                swapped: false,
            })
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
        (TriangleMesh(mesh), Sdf(sb)) => {
            let mut sdf_cfg = config.sdf;
            sdf_cfg.margin = max_margin_propagating_invalid(
                sdf_cfg.margin,
                combined_query_margin(query.margin, a.margin, b.margin),
            );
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
            let count = scratch.sdf_out.len();
            if count > out.len() {
                return Err(DispatchError::OutputBufferTooSmall {
                    needed: count,
                    available: out.len(),
                });
            }
            for (dst, src) in out.iter_mut().zip(&scratch.sdf_out) {
                *dst = src.to_contact_point();
            }
            Ok(DispatchReceipt {
                count,
                route: NarrowphaseRoute::MeshSdf,
                swapped: false,
            })
        }
        (Sdf(_), TriangleMesh(_)) => {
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
}
