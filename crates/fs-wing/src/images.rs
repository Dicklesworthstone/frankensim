//! FlatPlaneVortexImageExact (bead wf-root-guzez.5.10, E4.4a). Plan
//! §5.2/§4: ground effect enters through an EXACT vortex-image system
//! across the certified flat plane — every horseshoe gains a mirror
//! (corners reflected in z, a/b SWAPPED so the image circulation opposes,
//! trailing legs along the MIRRORED stream), which enforces zero normal
//! flow through the plane analytically; the battery measures the residual
//! at the plane at machine precision (V-06a exactness clause).
//!
//! CERTIFICATE GATE: the image model is only admissible over a plane
//! carrying FlatnessCertificate numbers inside the declared bands (the
//! same bands fs-flyer::prelaunch issues under; cross-linked constants).
//! An uncertified plane is a typed refusal — the image model may never
//! silently pretend a dune is flat.

use crate::{MAX_PANELS, Panel, Refusal, SolveReport, SurfaceId};

/// Certificate bands (MUST match fs-flyer::prelaunch's issuance bands;
/// the battery cross-checks the values).
pub const CERT_MAX_SLOPE: f64 = 0.005;
/// RMS band [m] (same source).
pub const CERT_MAX_RMS_M: f64 = 1.2;

fn refuse(code: &'static str, message: String, repair: &str) -> Refusal {
    Refusal {
        code,
        message,
        ranked_repairs: vec![repair.into()],
    }
}

/// The certified ground plane the image system reflects across.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CertifiedGround {
    /// Plane height z (frd/NED: positive DOWN; aircraft z < z_plane).
    pub z_m: f64,
    /// The FlatnessCertificate's fitted slope magnitude.
    pub certificate_slope: f64,
    /// The certificate's RMS residual [m].
    pub certificate_rms_m: f64,
}

impl CertifiedGround {
    /// Admit the plane: certificate numbers inside the bands.
    ///
    /// # Errors
    /// `ground-uncertified` naming the violated band (slope or RMS,
    /// tested at band AND the next float).
    pub fn admit(&self) -> Result<(), Refusal> {
        if !self.z_m.is_finite()
            || !self.certificate_slope.is_finite()
            || !self.certificate_rms_m.is_finite()
        {
            return Err(refuse(
                "ground-uncertified",
                "non-finite".into(),
                "real certificate",
            ));
        }
        if self.certificate_slope > CERT_MAX_SLOPE {
            return Err(refuse(
                "ground-uncertified",
                format!("slope {} beyond {CERT_MAX_SLOPE}", self.certificate_slope),
                "the flat-plane image model may not be used over uncertified terrain",
            ));
        }
        if self.certificate_rms_m > CERT_MAX_RMS_M {
            return Err(refuse(
                "ground-uncertified",
                format!("RMS {} m beyond {CERT_MAX_RMS_M}", self.certificate_rms_m),
                "dune texture too strong for the certified plane",
            ));
        }
        Ok(())
    }
}

fn mirror_point(p: [f64; 3], zg: f64) -> [f64; 3] {
    [p[0], p[1], 2.0 * zg - p[2]]
}

/// Combined induced velocity of horseshoe j AND its exact image at `p`.
pub(crate) fn horseshoe_with_image(
    p: [f64; 3],
    a: [f64; 3],
    b: [f64; 3],
    stream: [f64; 3],
    zg: f64,
) -> [f64; 3] {
    let v = crate::horseshoe_velocity_pub(p, a, b, stream);
    // Image: mirrored corners, a/b swapped (opposite circulation),
    // trailing legs along the MIRRORED stream.
    let ms = [stream[0], stream[1], -stream[2]];
    let vi = crate::horseshoe_velocity_pub(p, mirror_point(b, zg), mirror_point(a, zg), ms);
    [v[0] + vi[0], v[1] + vi[1], v[2] + vi[2]]
}

/// The ground-effect Weissinger solve: identical to the free-air solve
/// except every influence entry carries the exact image term. The
/// free-air function is untouched (its pinned goldens stand).
///
/// # Errors
/// Free-air refusal set plus `ground-uncertified` and
/// `aircraft-below-ground`; `aerodynamic-load-unrepresentable` if the supplied
/// density produces nonfinite physical forces.
pub fn solve_weissinger_ground(
    panels: &[Panel],
    freestream_mps: [f64; 3],
    rho_kg_m3: f64,
    ground: &CertifiedGround,
) -> Result<SolveReport, Refusal> {
    ground.admit()?;
    let n = panels.len();
    if n == 0 || n > MAX_PANELS {
        return Err(refuse("panel-count-invalid", format!("{n}"), "cap"));
    }
    for p in panels {
        // frd z-down: the aircraft must be ABOVE the plane (z < z_ground).
        if p.ctrl[2] >= ground.z_m || p.a[2] >= ground.z_m || p.b[2] >= ground.z_m {
            return Err(refuse(
                "aircraft-below-ground",
                format!("{:?} panel at/below the certified plane", p.surface),
                "contact and crash regimes belong to fs-flyer, not the image model",
            ));
        }
    }
    let vmag = (freestream_mps.iter().map(|v| v * v).sum::<f64>()).sqrt();
    if !freestream_mps.iter().all(|v| v.is_finite())
        || !vmag.is_finite()
        || vmag < 1.0e-6
        || !rho_kg_m3.is_finite()
        || rho_kg_m3 <= 0.0
    {
        return Err(refuse(
            "freestream-invalid",
            format!("V {freestream_mps:?}, rho {rho_kg_m3}"),
            "finite non-zero freestream; positive finite density",
        ));
    }
    let stream = [
        freestream_mps[0] / vmag,
        freestream_mps[1] / vmag,
        freestream_mps[2] / vmag,
    ];
    let dotn = |v: [f64; 3], w: [f64; 3]| v[0] * w[0] + v[1] * w[1] + v[2] * w[2];
    let mut a = vec![0.0f64; n * n];
    let mut rhs = vec![0.0f64; n];
    for i in 0..n {
        for j in 0..n {
            let v =
                horseshoe_with_image(panels[i].ctrl, panels[j].a, panels[j].b, stream, ground.z_m);
            a[i * n + j] = dotn(v, panels[i].normal);
        }
        rhs[i] = -dotn(freestream_mps, panels[i].normal);
    }
    // Deterministic LU (same fixed tie rule as the free-air path).
    let mut lu = a.clone();
    let mut perm: Vec<usize> = (0..n).collect();
    for k in 0..n {
        let mut piv = k;
        let mut best = lu[perm[k] * n + k].abs();
        for r in (k + 1)..n {
            let m = lu[perm[r] * n + k].abs();
            if m > best {
                best = m;
                piv = r;
            }
        }
        if best == 0.0 {
            return Err(refuse(
                "influence-singular",
                format!("column {k}"),
                "degenerate geometry",
            ));
        }
        perm.swap(k, piv);
        let pk = perm[k];
        for r in (k + 1)..n {
            let pr = perm[r];
            let f = lu[pr * n + k] / lu[pk * n + k];
            lu[pr * n + k] = f;
            for c in (k + 1)..n {
                lu[pr * n + c] -= f * lu[pk * n + c];
            }
        }
    }
    let mut gamma = vec![0.0f64; n];
    {
        let mut y = vec![0.0f64; n];
        for r in 0..n {
            let mut s = rhs[perm[r]];
            for c in 0..r {
                s -= lu[perm[r] * n + c] * y[c];
            }
            y[r] = s;
        }
        for r in (0..n).rev() {
            let mut s = y[r];
            for c in (r + 1)..n {
                s -= lu[perm[r] * n + c] * gamma[c];
            }
            gamma[r] = s / lu[perm[r] * n + r];
        }
    }
    // Forces (identical Kutta–Joukowsky reduction to the free-air path).
    let mut per: Vec<(SurfaceId, f64)> = Vec::new();
    let mut total = 0.0;
    let mut total_force_n = [0.0; 3];
    for (j, p) in panels.iter().enumerate() {
        let seg = [p.b[0] - p.a[0], p.b[1] - p.a[1], p.b[2] - p.a[2]];
        let f = [
            freestream_mps[1] * seg[2] - freestream_mps[2] * seg[1],
            freestream_mps[2] * seg[0] - freestream_mps[0] * seg[2],
            freestream_mps[0] * seg[1] - freestream_mps[1] * seg[0],
        ];
        let lift = -rho_kg_m3 * gamma[j] * f[2];
        total += lift;
        let force_scale = rho_kg_m3 * gamma[j];
        let force_x = force_scale * f[0];
        let force_y = force_scale * f[1];
        total_force_n[0] += force_x;
        total_force_n[1] += force_y;
        match per.iter_mut().find(|(s, _)| *s == p.surface) {
            Some((_, acc)) => *acc += lift,
            None => per.push((p.surface, lift)),
        }
    }
    // Preserve the existing lift accumulation and its exact z projection.
    total_force_n[2] = -total;
    if total_force_n.iter().any(|force| !force.is_finite())
        || per.iter().any(|(_, lift)| !lift.is_finite())
    {
        return Err(refuse(
            "aerodynamic-load-unrepresentable",
            "density-scaled ground-image forces are not finite".into(),
            "supply a density, velocity and geometry with representable SI loads",
        ));
    }
    Ok(SolveReport {
        gamma,
        condition_est: 0.0,
        surface_lift_n: per,
        total_lift_n: total,
        total_force_n,
    })
}

/// Total induced velocity of the SOLVED system (real + images) at any
/// point — the battery's plane-residual probe.
#[must_use]
pub fn induced_velocity_with_images(
    p: [f64; 3],
    panels: &[Panel],
    gamma: &[f64],
    freestream_mps: [f64; 3],
    zg: f64,
) -> [f64; 3] {
    let vmag = (freestream_mps.iter().map(|v| v * v).sum::<f64>()).sqrt();
    let stream = [
        freestream_mps[0] / vmag,
        freestream_mps[1] / vmag,
        freestream_mps[2] / vmag,
    ];
    let mut out = [0.0f64; 3];
    for (j, panel) in panels.iter().enumerate() {
        let v = horseshoe_with_image(p, panel.a, panel.b, stream, zg);
        for k in 0..3 {
            out[k] += gamma[j] * v[k];
        }
    }
    out
}

/// Certified flat ground plane in the panel/body frame: `dot(normal, p) = offset_m`,
/// where `normal` is a unit vector pointing INTO the ground (matching
/// [`CertifiedGround`], where level flight has `normal = [0, 0, 1]` and aircraft
/// points above the plane satisfy `dot(normal, p) < offset_m`).
///
/// Supports arbitrary 3-D aircraft pitch/roll attitude over a flat certified
/// world ground plane without rotating panels out of body coordinates.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GroundPlane {
    /// Unit normal pointing into the ground in the panel frame.
    pub normal: [f64; 3],
    /// Plane offset `d` in `dot(normal, p) = d` [m].
    pub offset_m: f64,
    /// The FlatnessCertificate's fitted slope magnitude.
    pub certificate_slope: f64,
    /// The certificate's RMS residual [m].
    pub certificate_rms_m: f64,
}

impl GroundPlane {
    /// Construct a horizontal plane `z = z_m` (`normal = [0, 0, 1]`).
    #[must_use]
    pub const fn horizontal(z_m: f64, certificate_slope: f64, certificate_rms_m: f64) -> Self {
        Self {
            normal: [0.0, 0.0, 1.0],
            offset_m: z_m,
            certificate_slope,
            certificate_rms_m,
        }
    }

    /// Lift an existing horizontal [`CertifiedGround`] into [`GroundPlane`].
    #[must_use]
    pub const fn from_certified(ground: CertifiedGround) -> Self {
        Self::horizontal(
            ground.z_m,
            ground.certificate_slope,
            ground.certificate_rms_m,
        )
    }

    /// Admit the plane: finite unit normal, finite offset, and certificate
    /// numbers inside the declared bands.
    ///
    /// # Errors
    /// `ground-plane-invalid` for non-finite geometry or non-unit normal;
    /// `ground-uncertified` for out-of-band certificate numbers.
    pub fn admit(&self) -> Result<(), Refusal> {
        if !self.normal.iter().all(|v| v.is_finite()) || !self.offset_m.is_finite() {
            return Err(refuse(
                "ground-plane-invalid",
                format!("non-finite normal {:?} or offset {}", self.normal, self.offset_m),
                "supply a finite unit ground-plane normal and offset",
            ));
        }
        let n2 = crate::dot(self.normal, self.normal);
        if !n2.is_finite() || (n2 - 1.0).abs() > 1.0e-9 {
            return Err(refuse(
                "ground-plane-invalid",
                format!("ground plane normal {:?} is not unit (norm^2 = {n2})", self.normal),
                "supply a unit ground-plane normal in the panel frame",
            ));
        }
        if !self.certificate_slope.is_finite() || !self.certificate_rms_m.is_finite() {
            return Err(refuse(
                "ground-uncertified",
                "non-finite".into(),
                "real certificate",
            ));
        }
        if self.certificate_slope < 0.0 || self.certificate_slope > CERT_MAX_SLOPE {
            return Err(refuse(
                "ground-uncertified",
                format!("slope {} outside [0, {CERT_MAX_SLOPE}]", self.certificate_slope),
                "the flat-plane image model may not be used over uncertified terrain",
            ));
        }
        if self.certificate_rms_m < 0.0 || self.certificate_rms_m > CERT_MAX_RMS_M {
            return Err(refuse(
                "ground-uncertified",
                format!("RMS {} m outside [0, {CERT_MAX_RMS_M}]", self.certificate_rms_m),
                "dune texture too strong for the certified plane",
            ));
        }
        Ok(())
    }

    /// Signed clearance of point `p` above the ground plane [m]
    /// (`> 0` above ground, `0` on ground, `< 0` below ground).
    #[must_use]
    pub fn clearance_m(&self, p: [f64; 3]) -> f64 {
        let proj = crate::dot(self.normal, p);
        self.offset_m - proj
    }

    /// Admit the plane and verify that every panel endpoint and control point
    /// lies strictly above it (`clearance_m > 0`).
    ///
    /// # Errors
    /// [`Self::admit`] refusals plus `aircraft-below-ground`.
    pub fn admit_panels(&self, panels: &[Panel]) -> Result<(), Refusal> {
        self.admit()?;
        for p in panels {
            if self.clearance_m(p.ctrl) <= 0.0
                || self.clearance_m(p.a) <= 0.0
                || self.clearance_m(p.b) <= 0.0
            {
                return Err(refuse(
                    "aircraft-below-ground",
                    format!("{:?} panel at/below the certified ground plane", p.surface),
                    "contact and crash regimes belong to fs-flyer, not the image model",
                ));
            }
        }
        Ok(())
    }

    /// Exact reflection of point `p` across `dot(normal, x) = offset_m`
    /// (statement-split for cross-lane FMA determinism).
    #[must_use]
    pub fn mirror_point(&self, p: [f64; 3]) -> [f64; 3] {
        let signed = crate::dot(self.normal, p) - self.offset_m;
        let two_s = 2.0 * signed;
        let dx = two_s * self.normal[0];
        let dy = two_s * self.normal[1];
        let dz = two_s * self.normal[2];
        [p[0] - dx, p[1] - dy, p[2] - dz]
    }

    /// Exact reflection of free vector `v` across the plane's normal
    /// (`v - 2 (n · v) n`, statement-split for cross-lane FMA determinism).
    #[must_use]
    pub fn mirror_vector(&self, v: [f64; 3]) -> [f64; 3] {
        let proj = crate::dot(self.normal, v);
        let two_p = 2.0 * proj;
        let dx = two_p * self.normal[0];
        let dy = two_p * self.normal[1];
        let dz = two_p * self.normal[2];
        [v[0] - dx, v[1] - dy, v[2] - dz]
    }

    /// Induced velocity at `p` of the unit-strength IMAGE horseshoe alone
    /// (mirrored corners with `a`/`b` swapped for opposite circulation and
    /// trailing legs along the mirrored stream).
    #[must_use]
    pub(crate) fn image_horseshoe_velocity(
        &self,
        p: [f64; 3],
        a: [f64; 3],
        b: [f64; 3],
        stream: [f64; 3],
    ) -> [f64; 3] {
        let ms = self.mirror_vector(stream);
        crate::horseshoe_velocity_pub(p, self.mirror_point(b), self.mirror_point(a), ms)
    }

    /// Combined induced velocity at `p` of the unit-strength real horseshoe
    /// and its exact mirror image across `self`.
    #[must_use]
    pub(crate) fn horseshoe_with_image(
        &self,
        p: [f64; 3],
        a: [f64; 3],
        b: [f64; 3],
        stream: [f64; 3],
    ) -> [f64; 3] {
        let v = crate::horseshoe_velocity_pub(p, a, b, stream);
        let vi = self.image_horseshoe_velocity(p, a, b, stream);
        [v[0] + vi[0], v[1] + vi[1], v[2] + vi[2]]
    }
}

/// Total induced velocity of a solved system (real + exact image horseshoes
/// across an arbitrarily oriented certified [`GroundPlane`]) at point `p`.
#[must_use]
pub fn induced_velocity_with_ground_plane(
    p: [f64; 3],
    panels: &[Panel],
    gamma: &[f64],
    freestream_mps: [f64; 3],
    ground: &GroundPlane,
) -> [f64; 3] {
    let vmag = crate::norm(freestream_mps);
    let stream = [
        freestream_mps[0] / vmag,
        freestream_mps[1] / vmag,
        freestream_mps[2] / vmag,
    ];
    let mut out = [0.0f64; 3];
    for (j, panel) in panels.iter().enumerate() {
        let v = ground.horseshoe_with_image(p, panel.a, panel.b, stream);
        for k in 0..3 {
            let term = gamma[j] * v[k];
            out[k] += term;
        }
    }
    out
}

#[cfg(test)]
mod ground_plane_tests {
    use super::*;
    use crate::nonlinear::{InfluenceOperator, StripRegime, StripSpec, solve_nonlinear};
    use crate::{SurfaceId, flat_surface};

    #[test]
    fn tilted_ground_plane_enforces_exact_zero_normal_flow() {
        let panels = flat_surface(SurfaceId::WingLower, 12.0, 2.0, 0.0, 0.0, 6, 2).unwrap();
        // Pitched +8 deg, rolled +12 deg over a flat world ground plane.
        let n_raw = [-0.14_f64, 0.21, 0.9675];
        let n_len = crate::norm(n_raw);
        let normal = [n_raw[0] / n_len, n_raw[1] / n_len, n_raw[2] / n_len];
        let ground = GroundPlane {
            normal,
            offset_m: 3.0,
            certificate_slope: 0.001,
            certificate_rms_m: 0.1,
        };
        let freestream = [15.0, 0.5, 1.2];
        let op = InfluenceOperator::build_with_ground(&panels, freestream, 1.294, ground).unwrap();
        // Sample points directly ON the tilted ground plane (dot(normal, p) == offset_m).
        for (px, py) in [(0.0, 0.0), (-2.0, 3.0), (1.5, -4.0), (-5.0, 0.0)] {
            let pz = (ground.offset_m - normal[0] * px - normal[1] * py) / normal[2];
            let p_on_plane = [px, py, pz];
            assert!(ground.clearance_m(p_on_plane).abs() < 1.0e-14);
            let v_ind = induced_velocity_with_ground_plane(
                p_on_plane,
                &panels,
                &op.linear().gamma,
                freestream,
                &ground,
            );
            let v_normal = crate::dot(v_ind, normal);
            assert!(
                v_normal.abs() < 1.0e-12,
                "tilted GroundPlane must cancel normal induced velocity to machine precision, got {v_normal:e}"
            );
        }
    }

    #[test]
    fn horizontal_ground_plane_matches_certified_ground_solve() {
        let panels = flat_surface(SurfaceId::WingLower, 12.29, 1.981, 0.0, 0.0, 8, 2).unwrap();
        let freestream = [15.0, 0.0, 1.2];
        let cg = CertifiedGround {
            z_m: 2.4,
            certificate_slope: 0.002,
            certificate_rms_m: 0.3,
        };
        let legacy = solve_weissinger_ground(&panels, freestream, 1.294, &cg).unwrap();
        let gp = GroundPlane::from_certified(cg);
        let op = InfluenceOperator::build_with_ground(&panels, freestream, 1.294, gp).unwrap();
        assert_eq!(legacy.gamma.len(), op.linear().gamma.len());
        for (a, b) in legacy.gamma.iter().zip(&op.linear().gamma) {
            assert!((a - b).abs() < 1.0e-12, "mismatch: {a} vs {b}");
        }
        assert!((legacy.total_lift_n - op.linear().total_lift_n).abs() < 1.0e-10);
    }

    #[test]
    fn ground_plane_admission_refuses_uncertified_nonunit_and_below_ground() {
        let panels = flat_surface(SurfaceId::WingLower, 12.0, 2.0, 0.0, 0.0, 4, 1).unwrap();
        let bad_norm = GroundPlane {
            normal: [0.0, 0.0, 2.0],
            offset_m: 3.0,
            certificate_slope: 0.0,
            certificate_rms_m: 0.0,
        };
        assert_eq!(bad_norm.admit().unwrap_err().code, "ground-plane-invalid");

        let bad_slope = GroundPlane::horizontal(3.0, CERT_MAX_SLOPE + 1.0e-6, 0.0);
        assert_eq!(bad_slope.admit().unwrap_err().code, "ground-uncertified");

        let bad_rms = GroundPlane::horizontal(3.0, 0.0, CERT_MAX_RMS_M + 1.0e-6);
        assert_eq!(bad_rms.admit().unwrap_err().code, "ground-uncertified");

        let below = GroundPlane::horizontal(0.0, 0.0, 0.0);
        assert_eq!(
            InfluenceOperator::build_with_ground(&panels, [15.0, 0.0, 1.0], 1.294, below)
                .unwrap_err()
                .code,
            "aircraft-below-ground"
        );
    }

    #[test]
    fn nonlinear_wing_gains_lift_in_ground_effect_and_converges_to_free_air_at_altitude() {
        let panels = flat_surface(SurfaceId::WingLower, 12.29, 1.981, 0.0, 0.0, 8, 2).unwrap();
        let strips: Vec<StripSpec> = (0..8)
            .map(|s| StripSpec {
                panel_indices: vec![s, s + 8],
                chord_m: 1.981,
                twist_rad: 0.0,
            })
            .collect();
        let freestream = [15.0, 0.0, 0.9];
        let rho = 1.294;
        let closure = |_s: usize, alpha: f64| {
            (
                2.0 * core::f64::consts::PI * (alpha + 0.05),
                StripRegime::Attached,
            )
        };
        let op_free = InfluenceOperator::build(&panels, freestream, rho).unwrap();
        let rep_free =
            solve_nonlinear(&op_free, &panels, &strips, freestream, rho, &closure, None, None)
                .unwrap();

        let op_low = InfluenceOperator::build_with_ground(
            &panels,
            freestream,
            rho,
            GroundPlane::horizontal(2.4, 0.0, 0.0),
        )
        .unwrap();
        let rep_low =
            solve_nonlinear(&op_low, &panels, &strips, freestream, rho, &closure, None, None)
                .unwrap();

        let op_high = InfluenceOperator::build_with_ground(
            &panels,
            freestream,
            rho,
            GroundPlane::horizontal(1000.0, 0.0, 0.0),
        )
        .unwrap();
        let rep_high =
            solve_nonlinear(&op_high, &panels, &strips, freestream, rho, &closure, None, None)
                .unwrap();

        assert!(
            rep_low.total_lift_n > rep_free.total_lift_n * 1.05,
            "ground effect at h=2.4 m must meaningfully raise lift: low={:.1} N vs free={:.1} N",
            rep_low.total_lift_n,
            rep_free.total_lift_n
        );
        assert!(
            (rep_high.total_lift_n - rep_free.total_lift_n).abs() < 1.0e-3 * rep_free.total_lift_n,
            "ground effect must vanish as h->1000 m: high={:.3} N vs free={:.3} N",
            rep_high.total_lift_n,
            rep_free.total_lift_n
        );
    }

    #[test]
    fn biplane_canard_ground_effect_linear_vs_nonlinear_check() {
        // Exact wright_openloop_v1 geometry at rail height h_cg = 2.4 m (cg_z = -0.6 -> ground z_m = +1.8 m).
        let mut panels = flat_surface(SurfaceId::WingLower, 12.29, 1.981, 0.0, 0.0, 8, 2).unwrap();
        let w_u = flat_surface(SurfaceId::WingUpper, 12.29, 1.981, 0.0, -1.89, 8, 2).unwrap();
        let c_l = flat_surface(SurfaceId::CanardLower, 3.66, 0.61, 2.9, 1.05, 4, 1).unwrap();
        let c_u = flat_surface(SurfaceId::CanardUpper, 3.66, 0.61, 2.9, 0.35, 4, 1).unwrap();
        panels.extend(w_u);
        panels.extend(c_l);
        panels.extend(c_u);
        let mut strips = Vec::new();
        for s in 0..8 {
            strips.push(StripSpec { panel_indices: vec![s, s + 8], chord_m: 1.981, twist_rad: 0.0 });
        }
        for s in 0..8 {
            strips.push(StripSpec { panel_indices: vec![16 + s, 16 + s + 8], chord_m: 1.981, twist_rad: 0.0 });
        }
        for s in 0..4 {
            strips.push(StripSpec { panel_indices: vec![32 + s], chord_m: 0.61, twist_rad: 0.135 });
        }
        for s in 0..4 {
            strips.push(StripSpec { panel_indices: vec![36 + s], chord_m: 0.61, twist_rad: 0.135 });
        }
        let freestream = [15.0 * 0.055_f64.cos(), 0.0, 15.0 * 0.055_f64.sin()];
        let rho = 1.294;
        let ground = GroundPlane::horizontal(1.8, 0.0, 0.0);
        let lin_free = crate::solve_weissinger_linear(&panels, freestream, rho).unwrap();
        let lin_gnd = solve_weissinger_ground(
            &panels,
            freestream,
            rho,
            &CertifiedGround { z_m: 1.8, certificate_slope: 0.0, certificate_rms_m: 0.0 },
        )
        .unwrap();
        let closure = |_s: usize, alpha: f64| {
            (2.0 * core::f64::consts::PI * (alpha + 0.10), StripRegime::Attached)
        };
        let op_free = InfluenceOperator::build(&panels, freestream, rho).unwrap();
        let nl_free = solve_nonlinear(&op_free, &panels, &strips, freestream, rho, &closure, None, None).unwrap();
        let op_gnd = InfluenceOperator::build_with_ground(&panels, freestream, rho, ground).unwrap();
        let nl_gnd = solve_nonlinear(&op_gnd, &panels, &strips, freestream, rho, &closure, None, None).unwrap();
        eprintln!(
            "BIPLANE+CANARD h_cg=2.4m (z_gnd=1.8m): LINEAR L_free={:.1} L_gnd={:.1} ({:+.2}%), \
             NONLINEAR(full img) L_free={:.1} ({} it) L_gnd={:.1} ({} it) ({:+.2}%)",
            lin_free.total_lift_n,
            lin_gnd.total_lift_n,
            100.0 * (lin_gnd.total_lift_n / lin_free.total_lift_n - 1.0),
            nl_free.total_lift_n,
            nl_free.iterations,
            nl_gnd.total_lift_n,
            nl_gnd.iterations,
            100.0 * (nl_gnd.total_lift_n / nl_free.total_lift_n - 1.0),
        );
        assert!(nl_gnd.total_lift_n > nl_free.total_lift_n);
        assert!(lin_gnd.total_lift_n > lin_free.total_lift_n);

        // Also test with the twin vertical rudders at sideslip beta = -0.1082 rad.
        let rudder_chord = 0.4572;
        let rudder_span = (0.5 * 1.86) / rudder_chord;
        let x_le = -3.35 + 0.5 * rudder_chord;
        let x_qc = x_le - 0.25 * rudder_chord;
        let x_cp = x_le - 0.75 * rudder_chord;
        let dz = rudder_span / 2.0;
        let z_bottom = -0.945 + 0.5 * rudder_span;
        for y_vane in [-0.20, 0.20] {
            for s in 0..2 {
                let z_a = z_bottom - (s as f64) * dz;
                let z_b = z_bottom - ((s + 1) as f64) * dz;
                let idx = panels.len();
                panels.push(Panel {
                    surface: SurfaceId::Vertical,
                    a: [x_qc, y_vane, z_a],
                    b: [x_qc, y_vane, z_b],
                    ctrl: [x_cp, y_vane, 0.5 * (z_a + z_b)],
                    normal: [0.0, -1.0, 0.0],
                    width_m: dz,
                });
                strips.push(StripSpec { panel_indices: vec![idx], chord_m: rudder_chord, twist_rad: 0.0 });
            }
        }
        let frames: Vec<crate::nonlinear::SectionFrame> = strips
            .iter()
            .map(|st| crate::nonlinear::SectionFrame::from_panel(&panels[st.panel_indices[0]]).unwrap())
            .collect();
        let fs_gust = [11.435, -1.243, 0.377];
        let inc = vec![fs_gust; strips.len()];
        let cl_rud = |s: usize, alpha: f64| {
            let camber = if s < 24 { 0.05 } else { 0.0 };
            (2.0 * core::f64::consts::PI * (alpha + 2.0 * camber), StripRegime::Attached)
        };
        let op_f = InfluenceOperator::build(&panels, fs_gust, rho).unwrap();
        let r_f = crate::nonlinear::solve_nonlinear_with_section_frames(
            &op_f, &panels, &strips, fs_gust, rho, &cl_rud, &frames, &inc, None,
        );
        let g_386 = GroundPlane::horizontal(3.856 - 0.6, 0.0, 0.0);
        let op_g = InfluenceOperator::build_with_ground(&panels, fs_gust, rho, g_386).unwrap();
        let r_g = crate::nonlinear::solve_nonlinear_with_section_frames(
            &op_g, &panels, &strips, fs_gust, rho, &cl_rud, &frames, &inc, None,
        );
        eprintln!(
            "RUDDER+SIDESLIP (beta=-0.108, h=3.86m): free={:?}, gnd={:?}",
            r_f.as_ref().map(|r| (r.iterations, r.residual, r.total_lift_n)),
            r_g.as_ref().map(|r| (r.iterations, r.residual, r.total_lift_n)),
        );
    }
}
