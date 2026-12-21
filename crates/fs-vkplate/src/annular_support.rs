//! A circular bearing on the reference plane of a sheet.

use crate::Body;

/// Physical radii of an annular support, in metres. The footprint may
/// widen on a coarse grid. Integrate material data over the physical ring.
#[derive(Clone, Copy, Debug)]
pub struct AnnularSupport {
    pub inner_m: f64,
    pub outer_m: f64,
}

impl AnnularSupport {
    /// Nominal bearing area in m².
    pub fn area_m2(self) -> f64 {
        std::f64::consts::PI * (self.outer_m.powi(2) - self.inner_m.powi(2))
    }

    /// Angular stiffness about either diameter [N m/rad] for a uniform
    /// elastic line on the mid-circle. Integrating x² ds gives π r³.
    pub fn tilt_stiffness(self, line_n_per_m2: f64) -> f64 {
        let r = 0.5 * (self.inner_m + self.outer_m);
        std::f64::consts::PI * line_n_per_m2 * r.powi(3)
    }

    /// Equal tributary weights for [`crate::Link::affine_mount`], which
    /// normalizes them and checks that the points span a plane. Resolve
    /// each sheet separately, even on matching grids with different masks.
    /// The centre is in sheet-local metres. Extend the outer edge by at
    /// most one grid pitch, in quarter-cell steps, to cover four nodes.
    pub fn nodes(self, body: &Body, center_m: [f64; 2]) -> Result<Vec<(usize, f64)>, String> {
        if !(self.inner_m >= 0.0
            && self.inner_m < self.outer_m
            && self.outer_m.is_finite()
            && body.h > 0.0
            && body.h.is_finite()
            && body.xy.len() == body.n
            && center_m.iter().all(|x| x.is_finite()))
        {
            return Err("invalid annular support or grid".into());
        }
        let mut nodes = Vec::new();
        let mut outer = self.outer_m;
        for _ in 0..=4 {
            nodes.clear();
            for (i, &[x, y]) in body.xy.iter().enumerate() {
                let r = ((x - center_m[0]).powi(2) + (y - center_m[1]).powi(2)).sqrt();
                if r >= self.inner_m && r <= outer + 1e-12 {
                    nodes.push((i, 1.0));
                }
            }
            if nodes.len() >= 4 {
                return Ok(nodes);
            }
            outer += 0.25 * body.h;
        }
        Err(format!(
            "{}: grid does not resolve annular support",
            body.name
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Edge, Link, Nonlinear, PlateSpec};

    #[test]
    fn g3_bearing_on_different_sheet_masks_preserves_reaction_and_tilt() {
        let seat = AnnularSupport {
            inner_m: 0.002,
            outer_m: 0.008,
        };
        let mut ids = Vec::new();
        for radius in [0.035, 0.055] {
            let spec = PlateSpec {
                radius,
                hole: 0.0,
                grid: 0.01,
                edge: Edge::Clamped,
                thickness: &|_| 0.001,
                rest_height: &|_| 0.0,
                young: 2.2e9,
                poisson: 0.35,
                density: 1200.0,
                tension: 0.0,
                bending: true,
                nonlinear: Nonlinear::None,
                t60: [(0.0, 0.0); 2],
                support: None,
                muffle: None,
            };
            let sheet = Body::plate_without_surface_loss("diaphragm", &spec).unwrap();
            let nodes = seat.nodes(&sheet, [0.01, 0.0]).unwrap();
            assert_eq!(nodes.len(), 4);
            for &(i, _) in &nodes {
                let [x, y] = sheet.xy[i];
                assert!(((x - 0.01).hypot(y) - 0.01).abs() < 1e-15);
            }
            let k = seat.area_m2() * 1e6;
            let tilt = seat.tilt_stiffness(2e5);
            let links =
                Link::affine_mount(0, &sheet, &nodes, None, [k, 0.], [tilt, 0., tilt], [0.; 3])
                    .unwrap();
            let w = |i: usize| 0.001 + 0.1 * (sheet.xy[i][0] - 0.01);
            let twice_work: f64 = links
                .iter()
                .map(|l| l.k * (w(l.a.1) - l.b.map_or(0., |(_, i)| w(i))).powi(2))
                .sum();
            let expected = std::f64::consts::PI * (60e-6 + 2e5 * 0.005_f64.powi(3) * 0.01);
            assert!((twice_work - expected).abs() < 1e-16);
            assert!(seat.nodes(&sheet, [1.0, 0.0]).is_err());
            ids.push(nodes);
        }
        assert_ne!(ids[0], ids[1]);
    }
}
