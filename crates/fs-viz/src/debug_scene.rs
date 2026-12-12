//! Backend-neutral headless physics debug overlay scene protocol (MuJoCo
//! `mjvScene` / `engine_vis_visualize.c` analog + 3D friction cones & stress
//! heatmaps, M4).
//!
//! Produces deterministic, renderer-agnostic geometric primitives (`Sphere`,
//! `Capsule`, `Box`, `Cylinder`, `Arrow`, `Disc`, `Line`, `FrictionCone3d`,
//! `StressTriangle`) with explicit RGBA colors and semantic [`DebugCategory`]
//! tags so any downstream backend (`fs-render`, `fs-runtime-wasm`,
//! `kitchen_world_wasm`, WebGPU, Three.js, headless SVG/PNG tools) can render
//! rich physics diagnostics without coupling to simulation internals.
//!
//! # Key Capabilities
//!
//! - **Deterministic Halton island coloring** with automatic desaturation/dimming
//!   for sleeping islands (`island_rgba`).
//! - **Water-density equivalent inertia boxes** (`add_inertia_box`): derives exact
//!   rectangular prism half-extents `[hx, hy, hz]` from principal inertias
//!   `(Ix, Iy, Iz)` and mass `m` (with optional water-density reference scaling
//!   `rho = 1000 kg/m^3` for instant visual mass intuition).
//! - **Contact overlays + 3D friction cones** (`add_contact_overlay`): contact
//!   disc, split normal & tangential force arrows, and an explicit 3D Coulomb
//!   friction cone (opening half-angle `atan(mu)`) oriented along the contact frame.
//! - **Joint limit impedance indicator**, **tendon polyline segments**,
//!   **tactile pressure heatmap patches**, **camera frustum wireframes**, and
//!   **deformable Von Mises stress triangles** (viridis-inspired perceptual ramp).
//! - **Zero `unsafe`**, zero FMA, bounded primitive capacity (`max_primitives`),
//!   fail-closed on non-finite coordinates or invalid geometry dimensions.

#![forbid(unsafe_code)]

use core::fmt;

/// Reference liquid-water density `[kg/m^3]` used for equivalent-density inertia boxes.
pub const WATER_DENSITY_KG_PER_M3: f64 = 1000.0_f64;

/// Default hard primitive budget protecting browser/WASM visualizers from runaway scenes.
pub const DEFAULT_MAX_DEBUG_PRIMITIVES: usize = 65_536;

/// Typed fail-closed errors for [`DebugScene`] construction.
#[derive(Debug, Clone, PartialEq)]
pub enum DebugSceneError {
    /// Scene primitive capacity `max_primitives` was exceeded.
    CapacityExceeded {
        /// Current primitive count.
        current: usize,
        /// Primitives requested by this builder call.
        requested: usize,
        /// Configured hard ceiling.
        max_primitives: usize,
    },
    /// Non-finite scalar or vector entry encountered.
    NonFinite {
        /// Diagnostic field name.
        field: &'static str,
    },
    /// Invalid physical or geometric parameter (e.g. non-positive mass, radius, or inertia).
    InvalidParameter {
        /// Diagnostic field name.
        field: &'static str,
        /// Rejected value.
        value: f64,
    },
    /// Principal inertias violated the rigid-body triangle inequality `I_a + I_b >= I_c`.
    NonPhysicalInertia {
        /// Supplied principal inertias `[Ix, Iy, Iz]`.
        principal: [f64; 3],
    },
}

impl fmt::Display for DebugSceneError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::CapacityExceeded {
                current,
                requested,
                max_primitives,
            } => write!(
                f,
                "debug scene capacity exceeded: current {current} + requested {requested} > max {max_primitives}"
            ),
            Self::NonFinite { field } => write!(f, "debug scene non-finite value in {field}"),
            Self::InvalidParameter { field, value } => {
                write!(f, "debug scene invalid parameter {field}={value}")
            }
            Self::NonPhysicalInertia { principal } => write!(
                f,
                "debug scene principal inertias {:?} violate triangle inequality",
                principal
            ),
        }
    }
}

impl std::error::Error for DebugSceneError {}

/// Linear RGBA color in `[0.0, 1.0]^4`.
pub type Rgba = [f32; 4];

/// Semantic overlay layer for selective toggle filtering in frontends.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum DebugCategory {
    /// Contact points, split normal/tangent force arrows, and 3D friction cones.
    Contact,
    /// Rigid-body equivalent inertia boxes and CoM frames.
    Inertia,
    /// Constraint island membership and sleep state tinting.
    Island,
    /// Joint axes and impedance-blended limit gauges.
    JointLimit,
    /// Fixed or spatial tendon wrap paths.
    Tendon,
    /// Tactile taxel pressure heatmap tiles.
    Tactile,
    /// Synthetic camera frustum wireframes.
    CameraFrustum,
    /// Deformable solid/shell stress heatmap triangles.
    SolidStress,
    /// Joint axis arrows (`R5`).
    JointAxis,
    /// Whole-body / subtree center-of-mass plumb lines & floor projections (`R5`).
    ComPlumb,
    /// Actuator load/effort gauges (`R5`).
    ActuatorGauge,
    /// Interactive 3D pick/drag perturbation spring line (`R5`).
    PerturbSpring,
    /// Bilateral equality constraint anchor markers & connecting lines (`R5`).
    EqualityAnchor,
    /// Rangefinder ray segments & hit markers (`R5`).
    RangefinderRay,
    /// Broad-phase / static BVH bounding-box wireframes (`R5`).
    BvhBounds,
    /// K2/K4 deformable plastic-yield heatmaps (`R5`).
    PlasticYield,
    /// RGB coordinate frame triads (`R5`).
    FrameAxes,
    /// 3D anchor labels (`R5`).
    Label3d,
}

/// Renderer-agnostic 3D debug primitive geometry.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum DebugPrimitiveKind {
    /// Solid sphere centered at `center` with `radius > 0`.
    Sphere {
        /// World-space center [m].
        center: [f64; 3],
        /// Sphere radius [m].
        radius: f64,
    },
    /// Oriented box centered at `center` with orthonormal row-major `axes` (`[ex, ey, ez]`)
    /// and positive `half_extents`.
    Box {
        /// World-space center [m].
        center: [f64; 3],
        /// Local orthonormal unit basis `[ex, ey, ez]` in world frame.
        axes: [[f64; 3]; 3],
        /// Half-extents `[hx, hy, hz]` [m].
        half_extents: [f64; 3],
    },
    /// Capsule swept from `start` to `end` with `radius > 0`.
    Capsule {
        /// Segment start [m].
        start: [f64; 3],
        /// Segment end [m].
        end: [f64; 3],
        /// Capsule radius [m].
        radius: f64,
    },
    /// Directed vector arrow from `origin` to `tip` with shaft `radius > 0`.
    Arrow {
        /// Tail world position [m].
        origin: [f64; 3],
        /// Tip world position [m].
        tip: [f64; 3],
        /// Shaft radius [m].
        radius: f64,
    },
    /// Thin contact disc at `center` oriented with unit `normal` and `radius > 0`.
    Disc {
        /// World-space disc center [m].
        center: [f64; 3],
        /// Outward unit normal.
        normal: [f64; 3],
        /// Disc radius [m].
        radius: f64,
    },
    /// Wireframe line segment from `start` to `end`.
    Line {
        /// Start point [m].
        start: [f64; 3],
        /// End point [m].
        end: [f64; 3],
    },
    /// 3D Coulomb friction cone apex at `apex`, axis along unit `normal`,
    /// axial `height > 0`, and base radius `mu * height` (beyond MuJoCo!).
    FrictionCone3d {
        /// Contact point apex [m].
        apex: [f64; 3],
        /// Unit contact normal along cone axis.
        normal: [f64; 3],
        /// Axial height [m].
        height: f64,
        /// Base radius `mu * height` [m].
        base_radius: f64,
    },
    /// Colored triangle for deformable shell/solid stress heatmaps (beyond MuJoCo!).
    StressTriangle {
        /// World-space triangle vertices `[a, b, c]` [m].
        vertices: [[f64; 3]; 3],
        /// Normalized scalar stress intensity in `[0.0, 1.0]` for legend/tooltip readback.
        normalized_stress: f64,
    },
    /// Finite cylinder centered at `center` aligned with unit `axis`, `radius > 0`, `half_length > 0`.
    Cylinder {
        /// World-space center `[m]`.
        center: [f64; 3],
        /// Unit symmetry axis in world frame.
        axis: [f64; 3],
        /// Cylinder radius `[m]`.
        radius: f64,
        /// Half-length along `axis` `[m]`.
        half_length: f64,
    },
    /// 3D label anchor at `position` referencing caller-side symbol code `code` (`R5`).
    Label3d {
        /// World-space anchor position `[m]`.
        position: [f64; 3],
        /// Caller-defined label / body / site code.
        code: u32,
    },
}

/// One emitted primitive in a [`DebugScene`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DebugPrimitive {
    /// Semantic overlay category.
    pub category: DebugCategory,
    /// Optional caller object/body/island identifier for click-to-inspect picking.
    pub object_id: Option<u32>,
    /// Linear RGBA color in `[0, 1]^4`.
    pub color: Rgba,
    /// Geometry payload.
    pub kind: DebugPrimitiveKind,
}

/// Deterministic base-`b` radical-inverse Halton sequence element for `index >= 1`.
#[must_use]
pub fn halton(mut index: usize, base: usize) -> f64 {
    if base < 2 || index == 0 {
        return 0.0;
    }
    let mut f = 1.0_f64;
    let mut r = 0.0_f64;
    let bf = base as f64;
    while index > 0 {
        f /= bf;
        r += f * ((index % base) as f64);
        index /= base;
    }
    r
}

/// Deterministic island RGBA palette via 3D Halton sampling, desaturated & dimmed when
/// `is_sleeping == true` (matching MuJoCo island visualization conventions).
#[must_use]
pub fn island_rgba(island_id: usize, is_sleeping: bool, alpha: f32) -> Rgba {
    let idx = island_id.saturating_add(1);
    let mut r = (0.20 + 0.72 * halton(idx, 2)) as f32;
    let mut g = (0.20 + 0.72 * halton(idx, 3)) as f32;
    let mut b = (0.20 + 0.72 * halton(idx, 5)) as f32;
    if is_sleeping {
        // Desaturate toward cool slate gray so sleeping islands stand out immediately.
        let lum = 0.299 * r + 0.587 * g + 0.114 * b;
        r = 0.35 * r + 0.65 * lum * 0.65;
        g = 0.35 * g + 0.65 * lum * 0.70;
        b = 0.35 * b + 0.65 * lum * 0.80;
    }
    [
        r.clamp(0.0, 1.0),
        g.clamp(0.0, 1.0),
        b.clamp(0.0, 1.0),
        alpha.clamp(0.0, 1.0),
    ]
}

/// Perceptual dark-blue → teal → amber → bright-yellow stress/pressure heatmap ramp
/// for normalized `t in [0.0, 1.0]`.
#[must_use]
pub fn perceptual_heatmap_rgba(t: f64, alpha: f32) -> Rgba {
    let x = if t.is_finite() {
        t.clamp(0.0, 1.0)
    } else {
        0.0
    };
    const STOPS: [[f64; 3]; 5] = [
        [0.12, 0.16, 0.42], // 0.00: deep indigo
        [0.10, 0.52, 0.64], // 0.25: teal
        [0.24, 0.75, 0.45], // 0.50: emerald
        [0.95, 0.68, 0.15], // 0.75: amber
        [0.99, 0.94, 0.30], // 1.00: bright yellow
    ];
    let scaled = x * 4.0;
    let seg = (scaled.floor() as usize).min(3);
    let frac = scaled - (seg as f64);
    let a = STOPS[seg];
    let b = STOPS[seg + 1];
    [
        (a[0] + frac * (b[0] - a[0])) as f32,
        (a[1] + frac * (b[1] - a[1])) as f32,
        (a[2] + frac * (b[2] - a[2])) as f32,
        alpha.clamp(0.0, 1.0),
    ]
}

/// Compute exact equivalent rectangular-prism half-extents `[hx, hy, hz]` [m] matching
/// uniform-density rigid-body principal inertias `(Ix, Iy, Iz)` and mass `m`:
///
/// ```text
/// Ix = (m / 3) (hy^2 + hz^2)  =>  hx = sqrt(1.5 * (Iy + Iz - Ix) / m)
/// ```
///
/// When `scale_by_water_density` is `true`, scales the box isotropically so its volume
/// equals `m / WATER_DENSITY_KG_PER_M3` while preserving exact inertia aspect ratios.
///
/// # Errors
/// Fails closed on non-positive/non-finite mass or inertias, or violation of the
/// triangle inequality `Iy + Iz >= Ix` (and cyclic permutations).
pub fn equivalent_inertia_box_half_extents(
    mass_kg: f64,
    principal_inertia: [f64; 3],
    scale_by_water_density: bool,
) -> Result<[f64; 3], DebugSceneError> {
    if !(mass_kg.is_finite() && mass_kg > 0.0) {
        return Err(DebugSceneError::InvalidParameter {
            field: "mass_kg",
            value: mass_kg,
        });
    }
    for &i_val in &principal_inertia {
        if !(i_val.is_finite() && i_val > 0.0) {
            return Err(DebugSceneError::InvalidParameter {
                field: "principal_inertia",
                value: i_val,
            });
        }
    }
    let [ix, iy, iz] = principal_inertia;
    let sx = iy + iz - ix;
    let sy = ix + iz - iy;
    let sz = ix + iy - iz;
    if sx < -1.0e-12 * (iy + iz) || sy < -1.0e-12 * (ix + iz) || sz < -1.0e-12 * (ix + iy) {
        return Err(DebugSceneError::NonPhysicalInertia {
            principal: principal_inertia,
        });
    }
    let mut hx = (1.5_f64 * sx.max(0.0) / mass_kg).sqrt();
    let mut hy = (1.5_f64 * sy.max(0.0) / mass_kg).sqrt();
    let mut hz = (1.5_f64 * sz.max(0.0) / mass_kg).sqrt();

    if scale_by_water_density {
        let vol = 8.0_f64 * hx * hy * hz;
        if vol > 0.0 {
            let target_vol = mass_kg / WATER_DENSITY_KG_PER_M3;
            let s = (target_vol / vol).cbrt();
            hx *= s;
            hy *= s;
            hz *= s;
        }
    }
    Ok([hx, hy, hz])
}

/// Reusable, capacity-bounded headless debug overlay scene.
#[derive(Debug, Clone, PartialEq)]
pub struct DebugScene {
    max_primitives: usize,
    primitives: Vec<DebugPrimitive>,
}

impl Default for DebugScene {
    fn default() -> Self {
        Self::with_capacity(DEFAULT_MAX_DEBUG_PRIMITIVES)
    }
}

impl DebugScene {
    /// Construct an empty scene enforcing a hard primitive budget `max_primitives`.
    #[must_use]
    pub fn with_capacity(max_primitives: usize) -> Self {
        Self {
            max_primitives,
            primitives: Vec::new(),
        }
    }

    /// Clear all emitted primitives while retaining allocated storage for reuse.
    pub fn clear(&mut self) {
        self.primitives.clear();
    }

    /// Configured hard primitive limit.
    #[must_use]
    pub const fn max_primitives(&self) -> usize {
        self.max_primitives
    }

    /// Borrow all emitted primitives in deterministic emission order.
    #[must_use]
    pub fn primitives(&self) -> &[DebugPrimitive] {
        &self.primitives
    }

    /// Count emitted primitives belonging to `category`.
    #[must_use]
    pub fn count_by_category(&self, category: DebugCategory) -> usize {
        self.primitives
            .iter()
            .filter(|p| p.category == category)
            .count()
    }

    /// Reserve room for `additional` primitives atomically (all-or-nothing refusal).
    fn check_room(&self, additional: usize) -> Result<(), DebugSceneError> {
        let req = self.primitives.len().saturating_add(additional);
        if req > self.max_primitives {
            return Err(DebugSceneError::CapacityExceeded {
                current: self.primitives.len(),
                requested: additional,
                max_primitives: self.max_primitives,
            });
        }
        Ok(())
    }

    /// Emit a single validated primitive.
    pub fn push(&mut self, primitive: DebugPrimitive) -> Result<(), DebugSceneError> {
        self.check_room(1)?;
        self.primitives.push(primitive);
        Ok(())
    }

    /// Emit a complete contact diagnostic bundle:
    /// 1. Contact disc at `point` oriented by unit `normal`,
    /// 2. Normal force arrow (`normal_force_n * force_scale_m_per_n`),
    /// 3. Optional tangential friction force arrow (when `||tangent_force_world|| > 1e-12`),
    /// 4. Optional 3D Coulomb friction cone (`base_radius = mu * height`, when `mu > 0`).
    ///
    /// # Errors
    /// Fails closed on non-finite inputs, degenerate normal, negative `mu`/`disc_radius`, or capacity overflow.
    #[allow(clippy::too_many_arguments)]
    pub fn add_contact_overlay(
        &mut self,
        point: [f64; 3],
        normal: [f64; 3],
        normal_force_n: f64,
        tangent_force_world: [f64; 3],
        friction_mu: f64,
        disc_radius_m: f64,
        force_scale_m_per_n: f64,
        object_id: Option<u32>,
    ) -> Result<(), DebugSceneError> {
        check_vec3("contact.point", point)?;
        check_vec3("contact.normal", normal)?;
        check_vec3("contact.tangent_force_world", tangent_force_world)?;
        if !normal_force_n.is_finite() {
            return Err(DebugSceneError::NonFinite {
                field: "contact.normal_force_n",
            });
        }
        if !(friction_mu.is_finite() && friction_mu >= 0.0) {
            return Err(DebugSceneError::InvalidParameter {
                field: "contact.friction_mu",
                value: friction_mu,
            });
        }
        if !(disc_radius_m.is_finite() && disc_radius_m > 0.0) {
            return Err(DebugSceneError::InvalidParameter {
                field: "contact.disc_radius_m",
                value: disc_radius_m,
            });
        }
        if !(force_scale_m_per_n.is_finite() && force_scale_m_per_n > 0.0) {
            return Err(DebugSceneError::InvalidParameter {
                field: "contact.force_scale_m_per_n",
                value: force_scale_m_per_n,
            });
        }
        let n_unit = normalize3("contact.normal", normal)?;
        let tan_norm = norm3(tangent_force_world);
        let has_normal_arrow = normal_force_n.abs() * force_scale_m_per_n > 1.0e-9;
        let has_tan_arrow = tan_norm * force_scale_m_per_n > 1.0e-9;
        let has_cone = friction_mu > 0.0 && has_normal_arrow && normal_force_n > 0.0;
        let needed = 1
            + usize::from(has_normal_arrow)
            + usize::from(has_tan_arrow)
            + usize::from(has_cone);
        self.check_room(needed)?;

        // 1. Contact disc (amber for compression, cyan for adhesive tension).
        let disc_color = if normal_force_n < 0.0 {
            [0.15, 0.85, 0.95, 0.85]
        } else {
            [0.95, 0.55, 0.15, 0.85]
        };
        self.primitives.push(DebugPrimitive {
            category: DebugCategory::Contact,
            object_id,
            color: disc_color,
            kind: DebugPrimitiveKind::Disc {
                center: point,
                normal: n_unit,
                radius: disc_radius_m,
            },
        });

        let shaft_r = (0.18 * disc_radius_m).max(1.0e-4);
        // 2. Normal force arrow.
        if has_normal_arrow {
            let len = normal_force_n * force_scale_m_per_n;
            let tip = [
                point[0] + n_unit[0] * len,
                point[1] + n_unit[1] * len,
                point[2] + n_unit[2] * len,
            ];
            self.primitives.push(DebugPrimitive {
                category: DebugCategory::Contact,
                object_id,
                color: [0.95, 0.25, 0.20, 0.95],
                kind: DebugPrimitiveKind::Arrow {
                    origin: point,
                    tip,
                    radius: shaft_r,
                },
            });
        }

        // 3. Tangential friction force arrow.
        if has_tan_arrow {
            let tip = [
                point[0] + tangent_force_world[0] * force_scale_m_per_n,
                point[1] + tangent_force_world[1] * force_scale_m_per_n,
                point[2] + tangent_force_world[2] * force_scale_m_per_n,
            ];
            self.primitives.push(DebugPrimitive {
                category: DebugCategory::Contact,
                object_id,
                color: [0.20, 0.82, 0.38, 0.95],
                kind: DebugPrimitiveKind::Arrow {
                    origin: point,
                    tip,
                    radius: 0.85 * shaft_r,
                },
            });
        }

        // 4. 3D Coulomb friction cone.
        if has_cone {
            let height = normal_force_n * force_scale_m_per_n;
            self.primitives.push(DebugPrimitive {
                category: DebugCategory::Contact,
                object_id,
                color: [0.98, 0.85, 0.25, 0.28],
                kind: DebugPrimitiveKind::FrictionCone3d {
                    apex: point,
                    normal: n_unit,
                    height,
                    base_radius: friction_mu * height,
                },
            });
        }
        Ok(())
    }

    /// Emit an equivalent rigid-body inertia box colored by island membership & sleep state.
    #[allow(clippy::too_many_arguments)]
    pub fn add_inertia_box(
        &mut self,
        com_world: [f64; 3],
        principal_axes_world: [[f64; 3]; 3],
        mass_kg: f64,
        principal_inertia: [f64; 3],
        scale_by_water_density: bool,
        island_id: usize,
        is_sleeping: bool,
        object_id: Option<u32>,
    ) -> Result<(), DebugSceneError> {
        check_vec3("inertia.com_world", com_world)?;
        for axis in principal_axes_world {
            check_vec3("inertia.principal_axes_world", axis)?;
        }
        let half_extents = equivalent_inertia_box_half_extents(
            mass_kg,
            principal_inertia,
            scale_by_water_density,
        )?;
        self.check_room(1)?;
        self.primitives.push(DebugPrimitive {
            category: DebugCategory::Inertia,
            object_id,
            color: island_rgba(island_id, is_sleeping, 0.45),
            kind: DebugPrimitiveKind::Box {
                center: com_world,
                axes: principal_axes_world,
                half_extents,
            },
        });
        Ok(())
    }

    /// Emit a polyline tendon path as capsule segments between consecutive wrap points.
    pub fn add_tendon_polyline(
        &mut self,
        points: &[[f64; 3]],
        radius_m: f64,
        tension_ratio: f64,
        object_id: Option<u32>,
    ) -> Result<(), DebugSceneError> {
        if !(radius_m.is_finite() && radius_m > 0.0) {
            return Err(DebugSceneError::InvalidParameter {
                field: "tendon.radius_m",
                value: radius_m,
            });
        }
        if !tension_ratio.is_finite() {
            return Err(DebugSceneError::NonFinite {
                field: "tendon.tension_ratio",
            });
        }
        for &p in points {
            check_vec3("tendon.point", p)?;
        }
        if points.len() < 2 {
            return Ok(());
        }
        let n_seg = points.len() - 1;
        self.check_room(n_seg)?;
        let color = perceptual_heatmap_rgba(tension_ratio, 0.92);
        for w in points.windows(2) {
            self.primitives.push(DebugPrimitive {
                category: DebugCategory::Tendon,
                object_id,
                color,
                kind: DebugPrimitiveKind::Capsule {
                    start: w[0],
                    end: w[1],
                    radius: radius_m,
                },
            });
        }
        Ok(())
    }

    /// Emit a 12-edge camera frustum wireframe from camera world pose, vertical FoV [rad],
    /// aspect ratio (`width / height`), and `[near, far]` clip distances [m].
    #[allow(clippy::too_many_arguments)]
    pub fn add_camera_frustum(
        &mut self,
        origin: [f64; 3],
        right: [f64; 3],
        up: [f64; 3],
        forward: [f64; 3],
        fovy_rad: f64,
        aspect: f64,
        near_m: f64,
        far_m: f64,
        color: Rgba,
        object_id: Option<u32>,
    ) -> Result<(), DebugSceneError> {
        check_vec3("frustum.origin", origin)?;
        let r = normalize3("frustum.right", right)?;
        let u = normalize3("frustum.up", up)?;
        let f = normalize3("frustum.forward", forward)?;
        if !(fovy_rad.is_finite() && fovy_rad > 0.0 && fovy_rad < core::f64::consts::PI) {
            return Err(DebugSceneError::InvalidParameter {
                field: "frustum.fovy_rad",
                value: fovy_rad,
            });
        }
        if !(aspect.is_finite() && aspect > 0.0) {
            return Err(DebugSceneError::InvalidParameter {
                field: "frustum.aspect",
                value: aspect,
            });
        }
        if !(near_m.is_finite() && far_m.is_finite() && near_m > 0.0 && far_m > near_m) {
            return Err(DebugSceneError::InvalidParameter {
                field: "frustum.near_far",
                value: near_m,
            });
        }
        self.check_room(12)?;

        let tan_half = (0.5_f64 * fovy_rad).tan();
        let corners_at = |dist: f64| -> [[f64; 3]; 4] {
            let hh = dist * tan_half;
            let hw = hh * aspect;
            let c = [
                origin[0] + f[0] * dist,
                origin[1] + f[1] * dist,
                origin[2] + f[2] * dist,
            ];
            let signs = [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)];
            core::array::from_fn(|k| {
                let (sx, sy) = signs[k];
                [
                    c[0] + sx * hw * r[0] + sy * hh * u[0],
                    c[1] + sx * hw * r[1] + sy * hh * u[1],
                    c[2] + sx * hw * r[2] + sy * hh * u[2],
                ]
            })
        };
        let nc = corners_at(near_m);
        let fc = corners_at(far_m);
        for k in 0..4 {
            let next = (k + 1) % 4;
            for (start, end) in [(nc[k], nc[next]), (fc[k], fc[next]), (nc[k], fc[k])] {
                self.primitives.push(DebugPrimitive {
                    category: DebugCategory::CameraFrustum,
                    object_id,
                    color,
                    kind: DebugPrimitiveKind::Line { start, end },
                });
            }
        }
        Ok(())
    }

    /// Emit a solid/shell Von Mises stress triangle colored by perceptual heatmap.
    pub fn add_stress_triangle(
        &mut self,
        vertices: [[f64; 3]; 3],
        normalized_stress: f64,
        alpha: f32,
        object_id: Option<u32>,
    ) -> Result<(), DebugSceneError> {
        for v in vertices {
            check_vec3("stress_triangle.vertex", v)?;
        }
        if !normalized_stress.is_finite() {
            return Err(DebugSceneError::NonFinite {
                field: "stress_triangle.normalized_stress",
            });
        }
        let clamped = normalized_stress.clamp(0.0, 1.0);
        self.check_room(1)?;
        self.primitives.push(DebugPrimitive {
            category: DebugCategory::SolidStress,
            object_id,
            color: perceptual_heatmap_rgba(clamped, alpha),
            kind: DebugPrimitiveKind::StressTriangle {
                vertices,
                normalized_stress: clamped,
            },
        });
        Ok(())
    }

    /// Emit an RGB coordinate frame triad (3 arrows along `[ex, ey, ez]`, `R5`).
    pub fn add_frame_axes(
        &mut self,
        origin: [f64; 3],
        axes: [[f64; 3]; 3],
        length: f64,
        radius: f64,
        object_id: Option<u32>,
    ) -> Result<(), DebugSceneError> {
        check_vec3("frame_axes.origin", origin)?;
        if !(length.is_finite() && length > 0.0) {
            return Err(DebugSceneError::InvalidParameter {
                field: "frame_axes.length",
                value: length,
            });
        }
        if !(radius.is_finite() && radius > 0.0) {
            return Err(DebugSceneError::InvalidParameter {
                field: "frame_axes.radius",
                value: radius,
            });
        }
        self.check_room(3)?;
        let colors: [Rgba; 3] = [
            [0.95, 0.20, 0.20, 0.95],
            [0.20, 0.90, 0.25, 0.95],
            [0.20, 0.45, 0.98, 0.95],
        ];
        for (k, ax) in axes.iter().enumerate() {
            let u = normalize3("frame_axes.axis", *ax)?;
            let tip = [
                origin[0] + u[0] * length,
                origin[1] + u[1] * length,
                origin[2] + u[2] * length,
            ];
            self.primitives.push(DebugPrimitive {
                category: DebugCategory::FrameAxes,
                object_id,
                color: colors[k],
                kind: DebugPrimitiveKind::Arrow {
                    origin,
                    tip,
                    radius,
                },
            });
        }
        Ok(())
    }

    /// Emit 12 wireframe [`DebugPrimitiveKind::Line`] edges for an axis-aligned bounding box (`R5`).
    pub fn add_aabb_wireframe(
        &mut self,
        min: [f64; 3],
        max: [f64; 3],
        color: Rgba,
        category: DebugCategory,
        object_id: Option<u32>,
    ) -> Result<(), DebugSceneError> {
        check_vec3("aabb.min", min)?;
        check_vec3("aabb.max", max)?;
        self.check_room(12)?;
        let c = [
            [min[0], min[1], min[2]],
            [max[0], min[1], min[2]],
            [max[0], max[1], min[2]],
            [min[0], max[1], min[2]],
            [min[0], min[1], max[2]],
            [max[0], min[1], max[2]],
            [max[0], max[1], max[2]],
            [min[0], max[1], max[2]],
        ];
        const EDGES: [(usize, usize); 12] = [
            (0, 1),
            (1, 2),
            (2, 3),
            (3, 0),
            (4, 5),
            (5, 6),
            (6, 7),
            (7, 4),
            (0, 4),
            (1, 5),
            (2, 6),
            (3, 7),
        ];
        for &(i, j) in &EDGES {
            self.primitives.push(DebugPrimitive {
                category,
                object_id,
                color,
                kind: DebugPrimitiveKind::Line {
                    start: c[i],
                    end: c[j],
                },
            });
        }
        Ok(())
    }

    /// Emit a CoM sphere, vertical plumb line down to `floor_z`, and floor projection disc (`R5`).
    pub fn add_com_plumb(
        &mut self,
        com_world: [f64; 3],
        floor_z: f64,
        radius: f64,
        object_id: Option<u32>,
    ) -> Result<(), DebugSceneError> {
        check_vec3("com_plumb.com_world", com_world)?;
        if !floor_z.is_finite() {
            return Err(DebugSceneError::NonFinite {
                field: "com_plumb.floor_z",
            });
        }
        if !(radius.is_finite() && radius > 0.0) {
            return Err(DebugSceneError::InvalidParameter {
                field: "com_plumb.radius",
                value: radius,
            });
        }
        self.check_room(3)?;
        let proj = [com_world[0], com_world[1], floor_z];
        let gold: Rgba = [0.98, 0.80, 0.15, 0.95];
        self.primitives.push(DebugPrimitive {
            category: DebugCategory::ComPlumb,
            object_id,
            color: gold,
            kind: DebugPrimitiveKind::Sphere {
                center: com_world,
                radius,
            },
        });
        self.primitives.push(DebugPrimitive {
            category: DebugCategory::ComPlumb,
            object_id,
            color: [0.98, 0.80, 0.15, 0.70],
            kind: DebugPrimitiveKind::Line {
                start: com_world,
                end: proj,
            },
        });
        self.primitives.push(DebugPrimitive {
            category: DebugCategory::ComPlumb,
            object_id,
            color: [0.98, 0.55, 0.10, 0.90],
            kind: DebugPrimitiveKind::Disc {
                center: proj,
                normal: [0.0, 0.0, 1.0],
                radius: radius * 1.4,
            },
        });
        Ok(())
    }

    /// Emit a plastic-yield stress/strain heatmap triangle (`DebugCategory::PlasticYield`, `R5`).
    pub fn add_plastic_yield_triangle(
        &mut self,
        vertices: [[f64; 3]; 3],
        normalized_yield: f64,
        alpha: f32,
        object_id: Option<u32>,
    ) -> Result<(), DebugSceneError> {
        for v in vertices {
            check_vec3("plastic_yield.vertex", v)?;
        }
        if !normalized_yield.is_finite() {
            return Err(DebugSceneError::NonFinite {
                field: "plastic_yield.normalized_yield",
            });
        }
        let clamped = normalized_yield.clamp(0.0, 1.0);
        self.check_room(1)?;
        self.primitives.push(DebugPrimitive {
            category: DebugCategory::PlasticYield,
            object_id,
            color: perceptual_heatmap_rgba(clamped, alpha),
            kind: DebugPrimitiveKind::StressTriangle {
                vertices,
                normalized_stress: clamped,
            },
        });
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Backend-Neutral Interactive `ViewportCamera` + `orthographic_eye` (`R5`)
// ---------------------------------------------------------------------------

/// Minimum fly camera speed (MuJoCo Studio `camera_control.h` `kMinFlySpeed`).
pub const MIN_FLY_SPEED: f64 = 0.001_f64;

/// Interactive viewport camera mode (MuJoCo `mjvCamera` / Studio `camera_control`, `R5`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ViewportCameraMode {
    /// Free orbit camera revolving around `lookat`.
    Free,
    /// Orbit camera whose `lookat` tracks a designated body/subtree CoM.
    Tracking {
        /// Tracked body index.
        body_id: usize,
    },
    /// Fixed camera referencing an authored scene camera index.
    Fixed {
        /// Authored scene camera index.
        camera_id: usize,
    },
    /// First-person fly camera moving forward/right/up freely.
    Fly,
}

/// One frame of backend-neutral pointer/wheel/touch/keyboard input (`R5`).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct CameraInput {
    /// Normalized pointer horizontal delta (fraction of viewport width).
    pub mouse_dx: f64,
    /// Normalized pointer vertical delta (fraction of viewport height).
    pub mouse_dy: f64,
    /// Viewport aspect ratio (`width / height`).
    pub aspect_ratio: f64,
    /// Scroll wheel delta (`> 0` zooms in).
    pub mouse_wheel: f64,
    /// Multi-touch pinch log-scale `ln(span_curr / span_prev)` (`> 0` zooms in).
    pub pinch_zoom: f64,
    /// Two-finger midpoint pan delta (fraction of viewport width/height).
    pub pan_dx: f64,
    /// Two-finger vertical pan delta (fraction of viewport height).
    pub pan_dy: f64,
    /// Two-finger clockwise twist angle `[rad]`.
    pub twist_angle_rad: f64,
    /// Left button held.
    pub left_pressed: bool,
    /// Right button held.
    pub right_pressed: bool,
    /// Middle button held.
    pub middle_pressed: bool,
    /// Ctrl held (reserved for 3D perturbation — suppresses camera motion).
    pub ctrl: bool,
    /// Shift held (switches pan to horizontal plane / boosts fly speed).
    pub shift: bool,
    /// Fly direction along right axis (`-1 | 0 | 1`).
    pub fly_right: i8,
    /// Fly direction along forward axis (`-1 | 0 | 1`).
    pub fly_forward: i8,
    /// Fly direction along up axis (`-1 | 0 | 1`).
    pub fly_up: i8,
    /// Viewport has pointer focus.
    pub mouse_focus: bool,
    /// Viewport has keyboard focus.
    pub keyboard_focus: bool,
}

/// Resolved orthonormal world camera frame (`R5`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ViewportCameraFrame {
    /// Eye / head position in world frame `[m]`.
    pub eye: [f64; 3],
    /// Unit forward viewing axis in world frame.
    pub forward: [f64; 3],
    /// Unit camera up axis in world frame.
    pub up: [f64; 3],
    /// Unit camera right axis in world frame.
    pub right: [f64; 3],
    /// Adjusted clip planes `[znear, zfar]` `[m]`.
    pub zclip: [f64; 2],
}

/// Backend-neutral interactive 3D viewport camera controller (`R5`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ViewportCamera {
    /// Active camera mode.
    pub mode: ViewportCameraMode,
    /// Orbit look-at point `[m]`.
    pub lookat: [f64; 3],
    /// Orbit distance `[m]` (`> 0`).
    pub distance: f64,
    /// Horizontal azimuth angle `[deg]`.
    pub azimuth_deg: f64,
    /// Vertical elevation angle `[deg]` clamped to `[-89.0, 89.0]`.
    pub elevation_deg: f64,
    /// Orthographic projection toggle.
    pub orthographic: bool,
    /// Vertical perspective FOV `[deg]` (default `45.0`).
    pub fovy_deg: f64,
    /// Current fly speed `[m/frame]`.
    pub fly_speed: f64,
}

impl Default for ViewportCamera {
    fn default() -> Self {
        Self {
            mode: ViewportCameraMode::Free,
            lookat: [0.0, 0.0, 0.0],
            distance: 3.0,
            azimuth_deg: 90.0,
            elevation_deg: -20.0,
            orthographic: false,
            fovy_deg: 45.0,
            fly_speed: MIN_FLY_SPEED,
        }
    }
}

/// Compute the orthographic eye backoff position and extended `zfar` clip plane
/// matching MuJoCo `mjv_orthographicEye` (`engine_vis_camera.c:181-194`, `R5`).
///
/// Places the eye `||lookat - stat_center|| + 2 * stat_extent` behind `lookat` along
/// `-forward`, guaranteeing that zooming in `100x` never near-clips geometry inside
/// the model bounding sphere.
#[must_use]
pub fn orthographic_eye(
    lookat: [f64; 3],
    forward: [f64; 3],
    stat_center: [f64; 3],
    stat_extent: f64,
    zfar: f64,
) -> ([f64; 3], f64) {
    let off = [
        lookat[0] - stat_center[0],
        lookat[1] - stat_center[1],
        lookat[2] - stat_center[2],
    ];
    let extent = stat_extent.abs().max(1.0e-6);
    let eye_distance = norm3(off) + 2.0 * extent;
    let eye = [
        lookat[0] - forward[0] * eye_distance,
        lookat[1] - forward[1] * eye_distance,
        lookat[2] - forward[2] * eye_distance,
    ];
    let zfar_out = zfar.max(2.0 * eye_distance);
    (eye, zfar_out)
}

impl ViewportCamera {
    /// Compute world-space `(eye, forward, up, right, zclip)` frame (applying
    /// [`orthographic_eye`] backoff when `self.orthographic` is enabled).
    #[must_use]
    pub fn camera_frame(
        &self,
        stat_center: [f64; 3],
        stat_extent: f64,
        znear_ratio: f64,
        zfar_ratio: f64,
    ) -> ViewportCameraFrame {
        let az = self.azimuth_deg.to_radians();
        let el = self.elevation_deg.clamp(-89.0, 89.0).to_radians();
        let (sa, ca) = (az.sin(), az.cos());
        let (se, ce) = (el.sin(), el.cos());
        let forward = [ce * ca, ce * sa, se];
        let up = [-se * ca, -se * sa, ce];
        let right = [sa, -ca, 0.0];
        let ext = stat_extent.abs().max(1.0e-3);
        let znear = (znear_ratio.max(1.0e-4)) * ext;
        let mut zfar = (zfar_ratio.max(2.0)) * ext;
        let eye = if self.orthographic && !matches!(self.mode, ViewportCameraMode::Fixed { .. }) {
            let (e, zf) = orthographic_eye(self.lookat, forward, stat_center, ext, zfar);
            zfar = zf;
            e
        } else {
            let d = self.distance.max(1.0e-5);
            [
                self.lookat[0] - forward[0] * d,
                self.lookat[1] - forward[1] * d,
                self.lookat[2] - forward[2] * d,
            ]
        };
        ViewportCameraFrame {
            eye,
            forward,
            up,
            right,
            zclip: [znear, zfar],
        }
    }

    /// Apply one frame of mouse/wheel/touch input (MuJoCo Studio `MoveCameraWithMouse`).
    /// Returns `true` iff camera state changed.
    pub fn move_with_mouse(&mut self, input: &CameraInput, model_extent: f64) -> bool {
        if !input.mouse_focus || input.ctrl {
            return false;
        }
        let mut moved = false;
        let ext = model_extent.abs().max(1.0e-3);
        let is_fly = matches!(self.mode, ViewportCameraMode::Fly);
        if input.left_pressed && (input.mouse_dx != 0.0 || input.mouse_dy != 0.0) {
            self.azimuth_deg -= 180.0 * input.mouse_dx;
            self.elevation_deg = (self.elevation_deg - 180.0 * input.mouse_dy).clamp(-89.0, 89.0);
            moved = true;
        }
        if input.right_pressed && (input.mouse_dx != 0.0 || input.mouse_dy != 0.0) {
            let frame = self.camera_frame([0.0; 3], ext, 0.01, 50.0);
            let scale = self.distance.max(0.05);
            let pan_axis_y = if input.shift {
                frame.forward
            } else {
                frame.up
            };
            for k in 0..3 {
                self.lookat[k] += (-input.mouse_dx * frame.right[k]
                    + input.mouse_dy * pan_axis_y[k])
                    * scale;
            }
            moved = true;
        }
        if input.pan_dx != 0.0 || input.pan_dy != 0.0 {
            let frame = self.camera_frame([0.0; 3], ext, 0.01, 50.0);
            let scale = self.distance.max(0.05);
            let pan_axis_y = if input.shift {
                frame.forward
            } else {
                frame.up
            };
            for k in 0..3 {
                self.lookat[k] +=
                    (-input.pan_dx * frame.right[k] + input.pan_dy * pan_axis_y[k]) * scale;
            }
            moved = true;
        }
        if !is_fly && (input.middle_pressed && input.mouse_dy != 0.0) {
            let factor = (-2.0 * input.mouse_dy).exp();
            self.distance = (self.distance * factor).clamp(1.0e-4 * ext, 1.0e3 * ext);
            moved = true;
        }
        if !is_fly && input.mouse_wheel != 0.0 {
            let factor = (-0.1 * input.mouse_wheel).exp();
            self.distance = (self.distance * factor).clamp(1.0e-4 * ext, 1.0e3 * ext);
            moved = true;
        }
        if input.pinch_zoom != 0.0 {
            if is_fly {
                let frame = self.camera_frame([0.0; 3], ext, 0.01, 50.0);
                let step = input.pinch_zoom * ext * 0.5;
                for k in 0..3 {
                    self.lookat[k] += frame.forward[k] * step;
                }
            } else {
                let factor = (-input.pinch_zoom).exp();
                self.distance = (self.distance * factor).clamp(1.0e-4 * ext, 1.0e3 * ext);
            }
            moved = true;
        }
        if input.twist_angle_rad != 0.0 {
            let weight = -self.elevation_deg.to_radians().sin();
            self.azimuth_deg += input.twist_angle_rad.to_degrees() * weight;
            moved = true;
        }
        moved
    }

    /// Apply WASD/QE fly-camera keyboard motion (MuJoCo Studio `MoveCameraWithKeys`).
    /// Returns `true` iff camera state changed.
    pub fn move_with_keys(&mut self, input: &CameraInput, model_extent: f64) -> bool {
        if !input.keyboard_focus || !matches!(self.mode, ViewportCameraMode::Fly) {
            return false;
        }
        if input.fly_right == 0 && input.fly_forward == 0 && input.fly_up == 0 {
            self.fly_speed = MIN_FLY_SPEED;
            return false;
        }
        let cap = if input.shift { 0.25 } else { 0.05 } * model_extent.abs().max(1.0e-3);
        self.fly_speed = (self.fly_speed * 1.15).min(cap).max(MIN_FLY_SPEED);
        let frame = self.camera_frame([0.0; 3], model_extent, 0.01, 50.0);
        let fr = f64::from(input.fly_right);
        let ff = f64::from(input.fly_forward);
        let fu = f64::from(input.fly_up);
        for k in 0..3 {
            self.lookat[k] +=
                (fr * frame.right[k] + ff * frame.forward[k] + fu * frame.up[k]) * self.fly_speed;
        }
        true
    }
}

// ---------------------------------------------------------------------------
// Multi-Env Dirty-Skipping `BatchedSceneDiff` (MuJoCo Studio `BatchedModelScene`, `R5`)
// ---------------------------------------------------------------------------

/// Cached multi-env visual synchronization diff tracker (MuJoCo Studio
/// `BatchedModelScene::BatchInputs`, `R5`).
///
/// Tracks per-world state digests and active selection so multi-env grid viewers
/// skip re-posing `N - 1` unchanged/paused worlds on paused frames.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct BatchedSceneDiff {
    last_active_sim: Option<usize>,
    last_state_sig: u64,
    last_world_hashes: Vec<fs_blake3::ContentHash>,
}

impl BatchedSceneDiff {
    /// Construct an empty diff tracker (first sync marks all worlds dirty).
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Reset cached state so the next [`Self::diff_dirty_worlds`] syncs every world.
    pub fn invalidate(&mut self) {
        self.last_active_sim = None;
        self.last_state_sig = 0;
        self.last_world_hashes.clear();
    }

    /// Compute the sorted list of non-active (and optionally active) world indices
    /// whose visual transforms/decorations must be updated this frame.
    ///
    /// When `paused == true` and neither `state_sig`, `active_sim`, nor any non-active
    /// world hash changed, returns an empty `Vec` (`0` dirty non-active worlds!).
    pub fn diff_dirty_non_active_worlds(
        &mut self,
        active_sim: usize,
        state_sig: u64,
        paused: bool,
        world_hashes: &[fs_blake3::ContentHash],
    ) -> Vec<usize> {
        let nsim = world_hashes.len();
        let layout_changed = self.last_world_hashes.len() != nsim
            || self.last_active_sim != Some(active_sim)
            || self.last_state_sig != state_sig;
        let mut dirty = Vec::new();
        if layout_changed {
            for idx in 0..nsim {
                if idx != active_sim {
                    dirty.push(idx);
                }
            }
        } else {
            for (idx, h) in world_hashes.iter().enumerate() {
                if idx == active_sim {
                    continue;
                }
                if self.last_world_hashes[idx] != *h {
                    dirty.push(idx);
                }
            }
            if paused && dirty.is_empty() {
                return dirty;
            }
        }
        self.last_active_sim = Some(active_sim);
        self.last_state_sig = state_sig;
        self.last_world_hashes.clear();
        self.last_world_hashes.extend_from_slice(world_hashes);
        dirty
    }
}

fn check_vec3(field: &'static str, v: [f64; 3]) -> Result<(), DebugSceneError> {
    if v[0].is_finite() && v[1].is_finite() && v[2].is_finite() {
        Ok(())
    } else {
        Err(DebugSceneError::NonFinite { field })
    }
}

fn norm3(v: [f64; 3]) -> f64 {
    (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
}

fn normalize3(field: &'static str, v: [f64; 3]) -> Result<[f64; 3], DebugSceneError> {
    let n = norm3(v);
    if !n.is_finite() || n <= 1.0e-15 {
        return Err(DebugSceneError::InvalidParameter { field, value: n });
    }
    let inv = 1.0_f64 / n;
    Ok([v[0] * inv, v[1] * inv, v[2] * inv])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn equivalent_inertia_box_recovers_exact_box_dimensions_and_water_volume() {
        // Uniform box of mass 6 kg and half-extents (0.1, 0.2, 0.3):
        // Ix = (m/3)(hy^2 + hz^2) = 2 * (0.04 + 0.09) = 0.26, etc.
        let m = 6.0_f64;
        let (hx, hy, hz) = (0.1_f64, 0.2_f64, 0.3_f64);
        let principal = [
            (m / 3.0) * (hy * hy + hz * hz),
            (m / 3.0) * (hx * hx + hz * hz),
            (m / 3.0) * (hx * hx + hy * hy),
        ];
        let got = equivalent_inertia_box_half_extents(m, principal, false).expect("exact box");
        assert!((got[0] - hx).abs() <= 1e-14);
        assert!((got[1] - hy).abs() <= 1e-14);
        assert!((got[2] - hz).abs() <= 1e-14);

        // Water-density scaled version preserves exact volume = m / 1000 and aspect ratios!
        let scaled = equivalent_inertia_box_half_extents(m, principal, true).expect("water box");
        let vol = 8.0 * scaled[0] * scaled[1] * scaled[2];
        assert!((vol - m / WATER_DENSITY_KG_PER_M3).abs() <= 1e-14);
        assert!((scaled[1] / scaled[0] - 2.0).abs() <= 1e-13);
        assert!((scaled[2] / scaled[0] - 3.0).abs() <= 1e-13);

        // Non-physical inertia violating triangle inequality fails closed.
        assert!(matches!(
            equivalent_inertia_box_half_extents(1.0, [10.0, 1.0, 1.0], false),
            Err(DebugSceneError::NonPhysicalInertia { .. })
        ));
    }

    #[test]
    fn debug_scene_emits_contact_cone_frustum_tendon_stress_and_enforces_budget() {
        let mut scene = DebugScene::with_capacity(32);
        // Contact with normal + tangent + friction cone => 4 primitives.
        scene
            .add_contact_overlay(
                [0.0, 0.0, 0.0],
                [0.0, 0.0, 1.0],
                20.0,
                [4.0, -3.0, 0.0],
                0.6,
                0.02,
                0.01,
                Some(7),
            )
            .expect("contact overlay");
        assert_eq!(scene.count_by_category(DebugCategory::Contact), 4);
        // Verify 3D friction cone base_radius == mu * height!
        let cone = scene
            .primitives()
            .iter()
            .find_map(|p| match p.kind {
                DebugPrimitiveKind::FrictionCone3d {
                    height,
                    base_radius,
                    ..
                } => Some((height, base_radius)),
                _ => None,
            })
            .expect("3D friction cone emitted");
        assert!((cone.0 - 0.2).abs() <= 1e-14);
        assert!((cone.1 - 0.12).abs() <= 1e-14);

        // Camera frustum => 12 edges.
        scene
            .add_camera_frustum(
                [0.0, 0.0, 1.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, -1.0],
                core::f64::consts::FRAC_PI_3,
                16.0 / 9.0,
                0.1,
                5.0,
                [0.8, 0.9, 1.0, 1.0],
                Some(9),
            )
            .expect("frustum");
        assert_eq!(scene.count_by_category(DebugCategory::CameraFrustum), 12);

        // Tendon (3 points => 2 segments) + inertia box (1) + stress triangle (1) = 20 total.
        scene
            .add_tendon_polyline(
                &[[0.0, 0.0, 0.0], [0.2, 0.0, 0.1], [0.4, 0.1, 0.0]],
                0.004,
                0.75,
                Some(3),
            )
            .expect("tendon");
        scene
            .add_inertia_box(
                [0.0, 0.0, 0.5],
                [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
                2.0,
                [0.02, 0.03, 0.04],
                true,
                1,
                true,
                Some(1),
            )
            .expect("inertia box");
        scene
            .add_stress_triangle(
                [[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.0, 0.1, 0.0]],
                0.85,
                0.9,
                Some(5),
            )
            .expect("stress tri");
        assert_eq!(scene.primitives().len(), 20);

        // Island sleep tinting is strictly distinct from awake color.
        assert_ne!(island_rgba(2, false, 1.0), island_rgba(2, true, 1.0));

        // Hard capacity enforcement is atomic (refusing 12 more edges when only 12 fit? 20+12=32 fits; 20+12+1 fails!).
        let mut tiny = DebugScene::with_capacity(5);
        assert!(matches!(
            tiny.add_camera_frustum(
                [0.0; 3],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, -1.0],
                1.0,
                1.0,
                0.1,
                1.0,
                [1.0; 4],
                None
            ),
            Err(DebugSceneError::CapacityExceeded { .. })
        ));
        assert!(tiny.primitives().is_empty());
    }
}
