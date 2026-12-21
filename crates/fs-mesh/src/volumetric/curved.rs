//! Geometry-preserving h refinement. Projection never inherits the input audit.
use super::*;

impl LabeledTetComplex {
    /// Project boundary vertices using incident source-facet ordinals. These
    /// ordinals refer to the sorted unique input PLC facets, and survive red
    /// refinement. Interior vertices and all connectivity remain unchanged.
    /// A new winding/volume audit is required before returning authority.
    ///
    /// # Errors
    /// Refuses invalid seed, projection, orientation, budget, quality or
    /// winding evidence and propagates cancellation.
    pub fn project_boundary(
        &self,
        project: &dyn Fn([f64; 3], &[u32]) -> Result<[f64; 3], VolumetricError>,
        seeds: &[(RegionId, [f64; 3])],
        minimum_dihedral_deg: f64,
        policy: &VolumetricPolicy,
        cx: &Cx<'_>,
    ) -> Result<AuditedLabeledTetComplex, VolumetricError> {
        cx.checkpoint().map_err(MeshError::from)?;
        if self.length_unit != policy.length_unit {
            return Err(VolumetricError::Audit {
                reason: "projection units differ from the mesh",
            });
        }
        if !minimum_dihedral_deg.is_finite() || minimum_dihedral_deg <= 0.0 {
            return Err(VolumetricError::Audit {
                reason: "positive finite dihedral floor required",
            });
        }
        for (what, requested, maximum) in [
            (
                "projected vertices",
                self.positions.len(),
                policy.max_vertices,
            ),
            ("projected tetrahedra", self.tets.len(), policy.max_tets),
        ] {
            if requested > maximum {
                return Err(VolumetricError::Budget {
                    what,
                    requested,
                    maximum,
                });
            }
        }
        let mut incident = BTreeMap::<u32, BTreeSet<u32>>::new();
        for &(face, source) in &self.source_faces {
            cx.checkpoint().map_err(MeshError::from)?;
            for v in face {
                incident.entry(v).or_default().insert(source);
            }
        }
        let mut mapped = self.clone();
        for (v, sources) in incident {
            cx.checkpoint().map_err(MeshError::from)?;
            let sources: Vec<_> = sources.into_iter().collect();
            let p = project(self.positions[v as usize], &sources)?;
            if p.iter().any(|x| !x.is_finite()) {
                return Err(VolumetricError::NonFinite {
                    what: "boundary projection",
                });
            }
            mapped.positions[v as usize] = p;
        }
        // Find outward boundary faces from the actual cells, not stale input
        // triangles. FACET points outward for the exact predicate convention.
        let mut faces = BTreeMap::<[u32; 3], Vec<([u32; 3], RegionId)>>::new();
        for (&tet, &region) in mapped.tets.iter().zip(&mapped.region_of_tet) {
            cx.checkpoint().map_err(MeshError::from)?;
            if tet_orient(&mapped.positions, tet) != Sign::Positive {
                return Err(VolumetricError::Audit {
                    reason: "projection inverted a tetrahedron",
                });
            }
            for slots in FACET {
                let face = slots.map(|i| tet[i]);
                let mut key = face;
                key.sort_unstable();
                faces.entry(key).or_default().push((face, region));
            }
        }
        let mut by_region = BTreeMap::<RegionId, Vec<[u32; 3]>>::new();
        for entries in faces.values() {
            if entries.len() > 2 {
                return Err(VolumetricError::Audit {
                    reason: "nonmanifold projected face",
                });
            }
            if entries.len() == 1 || entries[0].1 != entries[1].1 {
                for &(face, region) in entries {
                    by_region.entry(region).or_default().push(face);
                }
            }
        }
        if seeds.len() != by_region.len()
            || seeds.iter().any(|(_, p)| p.iter().any(|x| !x.is_finite()))
        {
            return Err(VolumetricError::Audit {
                reason: "one finite seed per projected region required",
            });
        }
        let mut regions = Vec::new();
        for (id, triangles) in by_region {
            let candidates: Vec<_> = seeds.iter().filter(|(r, _)| *r == id).collect();
            if candidates.len() != 1 {
                return Err(VolumetricError::Audit {
                    reason: "one explicit seed per projected region required",
                });
            }
            let region = RegionSpec {
                id,
                kind: RegionKind::Solid,
                seed: candidates[0].1,
                triangles,
            };
            check_closed_manifold(&mapped.positions, &region)?;
            regions.push(region);
        }
        let minimum = mapped.quality().min_dihedral_deg;
        if !minimum.is_finite() || minimum < minimum_dihedral_deg {
            return Err(VolumetricError::Audit {
                reason: "projection violates the declared dihedral floor",
            });
        }
        mapped.audit(&regions, 0.0, 0.0, cx)
    }

    /// Budgeted version of the existing 1→8 split. Check the exact edge count
    /// before the split. Projection and its fresh audit are a separate step.
    ///
    /// # Errors
    /// Refuses excess vertices or tetrahedra, mismatched units and cancellation.
    pub fn refine_uniform_with_policy(
        &self,
        policy: &VolumetricPolicy,
        cx: &Cx<'_>,
    ) -> Result<Self, VolumetricError> {
        cx.checkpoint().map_err(MeshError::from)?;
        if self.length_unit != policy.length_unit {
            return Err(VolumetricError::Audit {
                reason: "refinement units differ from the mesh",
            });
        }
        let tets = self.tets.len().saturating_mul(8);
        if tets > policy.max_tets {
            return Err(VolumetricError::Budget {
                what: "refined tetrahedra",
                requested: tets,
                maximum: policy.max_tets,
            });
        }
        let mut edges = BTreeSet::new();
        for tet in &self.tets {
            cx.checkpoint().map_err(MeshError::from)?;
            for [a, b] in [[0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3]] {
                edges.insert(sorted2(tet[a], tet[b]));
            }
        }
        let vertices = self.positions.len().saturating_add(edges.len());
        if vertices > policy.max_vertices || vertices > u32::MAX as usize {
            return Err(VolumetricError::Budget {
                what: "refined vertices",
                requested: vertices,
                maximum: policy.max_vertices.min(u32::MAX as usize),
            });
        }
        drop(edges);
        cx.checkpoint().map_err(MeshError::from)?;
        let split = crate::uniform::split_uniform_cancellable(
            &self.positions,
            &self.tets,
            &self.source_faces,
            || cx.checkpoint().map_err(MeshError::from),
        )?;
        Ok(Self {
            positions: split.positions,
            tets: split.tets,
            source_faces: split.source_faces,
            region_of_tet: self
                .region_of_tet
                .iter()
                .flat_map(|&r| std::iter::repeat_n(r, 8))
                .collect(),
            length_unit: self.length_unit.clone(),
            recovery: self.recovery,
            flat_repair: self.flat_repair,
        })
    }
}
