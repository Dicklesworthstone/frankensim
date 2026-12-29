//! A planar region mesh extruded by one layer into conforming tetrahedra, so a
//! solver for solids can solve a cross-section.
//!
//! Each prism over a triangle becomes three tetrahedra. The diagonal of a side
//! face runs from its lower-numbered bottom vertex to its higher-numbered top
//! vertex. That choice depends on the shared edge alone, so the two prisms on
//! either side of a face always split it alike.
//!
//! With the two end faces adiabatic the continuous solution does not vary along
//! the thickness. The discrete one does slightly, because a tetrahedron does not
//! treat the top and bottom of an edge alike. The effect falls with the ratio of
//! thickness to edge length; about the shortest edge is a good thickness.

#[allow(clippy::wildcard_imports)] // This module extends planar's own types and helpers.
use super::*;
use fs_rep_mesh::TetComplex;

/// Where a face of the layer lies.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum LayerFace {
    /// The end face at zero.
    Start,
    /// The end face at the full thickness.
    End,
    /// On the wall over an edge of a curve. A wall over an interface has
    /// material on both sides and is no boundary of the layer.
    Side(CurveSegment),
}

/// One layer of tetrahedra over a [`RegionMesh`].
#[derive(Debug, Clone)]
pub struct ExtrudedLayer {
    /// The tetrahedra.
    pub complex: TetComplex,
    /// The section's vertices at zero, then the same at the full thickness [m].
    pub positions: Vec<[f64; 3]>,
    /// The label of each tetrahedron.
    pub region_of_tet: Vec<u32>,
    /// The layer's thickness [m].
    pub thickness_m: f64,
    curves: BTreeMap<(usize, usize), CurveSegment>,
}

impl RegionMesh {
    /// Extrude the section by `thickness_m` along the third axis.
    ///
    /// # Errors
    /// A thickness that is not positive and finite, more vertices than a `u32`
    /// can number, or a receipt whose loops and chains disagree.
    pub fn extrude(&self, thickness_m: f64, cx: &Cx<'_>) -> Result<ExtrudedLayer, PlanarError> {
        checkpoint(cx)?;
        if !(thickness_m.is_finite() && thickness_m > 0.0) {
            return Err(PlanarError::InvalidInput(
                "layer thickness must be positive and finite",
            ));
        }
        let section = &self.mesh.vertices;
        let n = u32::try_from(section.len())
            .ok()
            .filter(|n| n.checked_mul(2).is_some())
            .ok_or(PlanarError::InvalidInput("too many vertices for one layer"))?;
        let positions = [0.0, thickness_m]
            .into_iter()
            .flat_map(|z| section.iter().map(move |p| [p[0], p[1], z]))
            .collect::<Vec<_>>();
        let mut tets = Vec::with_capacity(3 * self.mesh.triangles.len());
        let mut region_of_tet = Vec::with_capacity(tets.capacity());
        for (t, &label) in self.mesh.triangles.iter().zip(&self.region_of_triangle) {
            // Lossless: every index is below `n`.
            #[allow(clippy::cast_possible_truncation)]
            let t = t.map(|i| i as u32);
            tets.extend(split(t, n));
            region_of_tet.extend([label; 3]);
        }
        Ok(ExtrudedLayer {
            complex: TetComplex::from_tets(positions.len(), tets),
            positions,
            region_of_tet,
            thickness_m,
            curves: self.curve_edges()?,
        })
    }
}

/// The three tetrahedra over a counter-clockwise triangle, all of positive
/// orientation. `top` is the distance from a bottom vertex to the one above it.
fn split(t: [u32; 3], top: u32) -> [[u32; 4]; 3] {
    let mut s = t;
    s.sort_unstable();
    let [a, b, c] = s;
    let mut tets = [
        [a, b, c, c + top],
        [a, b, c + top, b + top],
        [a, b + top, c + top, a + top],
    ];
    // Sorting an odd permutation reversed the triangle, and so each tetrahedron.
    if ![t, [t[1], t[2], t[0]], [t[2], t[0], t[1]]].contains(&s) {
        for tet in &mut tets {
            tet.swap(2, 3);
        }
    }
    tets
}

impl ExtrudedLayer {
    /// Where a face with these three vertices lies, or `None` for a face inside
    /// the layer that is on no curve.
    #[must_use]
    pub fn face(&self, vertices: [u32; 3]) -> Option<LayerFace> {
        let n = self.positions.len() / 2;
        let v = vertices.map(|i| i as usize);
        if v.iter().all(|&i| i < n) {
            return Some(LayerFace::Start);
        }
        if v.iter().all(|&i| i >= n) {
            return Some(LayerFace::End);
        }
        // Three vertices over one edge: two of them stand above one another.
        let below: BTreeSet<_> = v.iter().map(|i| i % n).collect();
        match below.into_iter().collect::<Vec<_>>()[..] {
            [a, b] => self.curves.get(&(a, b)).copied().map(LayerFace::Side),
            _ => None,
        }
    }

    /// The tetrahedra of every region with this label.
    #[must_use]
    pub fn elements(&self, label: u32) -> Vec<usize> {
        (0..self.region_of_tet.len())
            .filter(|&e| self.region_of_tet[e] == label)
            .collect()
    }
}
