//! Polar end caps welded to a cylindrical wall at bit-identical rim vertices.
//! The end faces lie at z = 0 and z = −depth. Each panel carries its region
//! so a caller can apply its own outward velocity or admittance on any face.

use crate::{BemError, panel3d::MAX_SURFACE_PANELS};
use fs_math::det;
use std::f64::consts::TAU;

/// Region of the closed boundary in the local cylinder frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Region {
    PositiveCap,
    NegativeCap,
    Wall,
}

/// A tagged triangle with outward vertex order.
#[derive(Clone, Copy, Debug)]
pub struct Panel {
    pub vertices: [[f64; 3]; 3],
    pub region: Region,
}

fn ring(count: usize) -> impl Iterator<Item = (f64, f64)> {
    (0..count).map(move |j| {
        let (s, c) = det::sin_cos(TAU * j as f64 / count as f64);
        (c, s)
    })
}

/// Triangulate a polar annulus in increasing azimuth. The inner ring can
/// degenerate to a single point. Reverse the negative cap's vertex order.
fn annulus(out: &mut Vec<Panel>, inner: &[[f64; 3]], outer: &[[f64; 3]], region: Region) {
    let (p, q) = (inner.len(), outer.len());
    let mut push = |mut vertices: [[f64; 3]; 3]| {
        if region == Region::NegativeCap {
            vertices.swap(1, 2);
        }
        out.push(Panel { vertices, region });
    };
    if p == 1 {
        for o in 0..q {
            push([inner[0], outer[o], outer[(o + 1) % q]]);
        }
        return;
    }
    let (mut i, mut o) = (0, 0);
    while i < p || o < q {
        if o < q && (i >= p || (o + 1) * p <= (i + 1) * q) {
            push([inner[i % p], outer[o % q], outer[(o + 1) % q]]);
            o += 1;
        } else {
            push([inner[i % p], outer[o % q], inner[(i + 1) % p]]);
            i += 1;
        }
    }
}

/// Mesh the complete boundary in metres. The maximum axial wall step is
/// `wall_aspect` times a rim arc. The cap sector count grows linearly with
/// radius. The receiver owner checks the emitted facets and topology.
///
/// # Errors
/// Nonphysical dimensions, a discretization beyond the surface work limit,
/// or a polar mesh with a collapsed or reversed face.
pub fn panels(
    radius: f64,
    depth: f64,
    sectors: usize,
    cap_rings: usize,
    wall_aspect: f64,
) -> Result<Vec<Panel>, BemError> {
    for (name, value) in [
        ("radius", radius),
        ("depth", depth),
        ("wall_aspect", wall_aspect),
    ] {
        if !value.is_finite() || value <= 0.0 {
            return Err(BemError::InvalidScalar {
                name,
                value,
                requirement: "positive and finite",
            });
        }
    }
    let check = |count: usize, min: usize| {
        if !(min..=MAX_SURFACE_PANELS).contains(&count) {
            Err(BemError::InvalidPanelCount {
                count,
                min,
                max: MAX_SURFACE_PANELS,
                even_required: false,
            })
        } else {
            Ok(())
        }
    };
    check(sectors, 3)?;
    check(cap_rings, 1)?;
    let pitch = wall_aspect * (TAU * radius / sectors as f64);
    if !pitch.is_finite() || pitch <= 0.0 {
        return Err(BemError::InvalidScalar {
            name: "wall pitch",
            value: pitch,
            requirement: "positive and finite",
        });
    }
    let rings = (depth / pitch).ceil().max(1.0) as usize;
    // Count the exact panel budget before constructing a single vertex.
    let sector_count = |i| ((sectors as f64 * i as f64 / cap_rings as f64).round() as usize).max(3);
    let mut count = sectors
        .saturating_mul(2)
        .saturating_mul(rings.saturating_add(1));
    check(count, 1)?;
    for i in 1..cap_rings {
        count = count.saturating_add(4 * sector_count(i));
        check(count, 1)?;
    }
    let rim: Vec<_> = ring(sectors).collect();
    let mut out = Vec::with_capacity(count);
    for (z, region) in [(0.0, Region::PositiveCap), (-depth, Region::NegativeCap)] {
        let mut inner = vec![[0.0, 0.0, z]];
        for i in 1..=cap_rings {
            let outer: Vec<_> = if i == cap_rings {
                rim.iter()
                    .map(|&(c, s)| [radius * c, radius * s, z])
                    .collect()
            } else {
                let r = radius * i as f64 / cap_rings as f64;
                ring(sector_count(i))
                    .map(|(c, s)| [r * c, r * s, z])
                    .collect()
            };
            annulus(&mut out, &inner, &outer, region);
            inner = outer;
        }
    }
    let height = |k: usize| {
        if k == 0 {
            0.0
        } else if k == rings {
            -depth
        } else {
            -depth * k as f64 / rings as f64
        }
    };
    for k in 0..rings {
        let (z0, z1) = (height(k), height(k + 1));
        for j in 0..sectors {
            let (c0, s0) = rim[j];
            let (c1, s1) = rim[(j + 1) % sectors];
            let a = [radius * c0, radius * s0, z0];
            let b = [radius * c1, radius * s1, z0];
            let c = [radius * c1, radius * s1, z1];
            let d = [radius * c0, radius * s0, z1];
            for vertices in [[a, c, b], [a, d, c]] {
                out.push(Panel {
                    vertices,
                    region: Region::Wall,
                });
            }
        }
    }
    debug_assert_eq!(out.len(), count);
    // An inner polygon can protrude through its neighbour when there are
    // many radial rings but too few sectors. Reorienting individual panels
    // would conceal the fold and leave overlapping triangles.
    for (index, panel) in out.iter().enumerate() {
        let [a, b, c] = panel.vertices;
        let signed = match panel.region {
            Region::Wall => {
                (a[0] * b[1] - a[1] * b[0]) * (c[2] - a[2])
                    - (a[0] * c[1] - a[1] * c[0]) * (b[2] - a[2])
            }
            cap => {
                let z = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
                if cap == Region::PositiveCap { z } else { -z }
            }
        };
        if !signed.is_finite() || signed <= 0.0 {
            return Err(BemError::InvalidSurfacePanel {
                index,
                field: "outward cylinder triangle",
            });
        }
    }
    Ok(out)
}
