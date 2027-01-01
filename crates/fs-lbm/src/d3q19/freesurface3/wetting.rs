//! Planar contact geometry and spatial angle ghosts for the native VOF owner.

use super::*;

#[derive(Clone)]
pub(super) struct PlanarContactField3 {
    wall: PlanarWall3,
    angles: BTreeMap<[usize; 3], PlanarContactAngle3>,
    // A height graph can explicitly close the two perpendicular end walls
    // with the existing neutral boundary condition. Ordinary planar wetting
    // retains its original ghost stencil unless that owner enables this.
    neutral_transverse_axis: Option<usize>,
}

/// Tangentially smoothed physical VOF geometry, independent of angle ghosts.
/// Gradients use lattice cell coordinates.
/// This is a first-cell contact-line estimate, not a subcell wall intersection.
#[derive(Clone, Copy, Debug)]
pub(crate) struct WallFill3 {
    pub fill: f64,
    pub tangent_gradient: f64,
    pub angle_radians: f64,
}

impl FreeSurface3 {
    /// The single planar angle owner, whether homogeneous or source-resolved.
    pub(super) fn planar_contact_wall(&self) -> Option<PlanarWall3> {
        self.planar_contact_field.as_ref().map(|field| field.wall)
            .or_else(|| self.planar_contact.map(|contact| contact.wall))
    }

    pub(crate) fn admits_dynamic_planar_wetting(&self) -> bool {
        self.contact == ContactModel3::Neutral && self.planar_contact.is_none()
    }

    /// The complete wall-adjacent fill history includes gas cells. A later
    /// activated tile was gas, so a missing history coordinate means zero fill.
    pub(crate) fn planar_wall_fill(
        &self,
        wall: PlanarWall3,
        maximum_cells: usize,
        gate: &CancelGate,
    ) -> Result<BTreeMap<[usize; 3], WallFill3>, FreeSurfaceError3> {
        check_cancel(gate)?;
        let axis = wall.axis();
        let dims = self.grid.tile_dims();
        let extents = [dims.0 * TILE, dims.1 * TILE, dims.2 * TILE];
        let edge = if wall.upper() { extents[axis] - 1 } else { 0 };
        let mut result = BTreeMap::new();
        // Contact history measures physical fill, not the prescribed-angle
        // curvature cache: changing a ghost must not manufacture line motion.
        // The same sparse geometry owner supplies inactive interior gas as
        // zero, keeping the stencil invariant under empty-halo activation.
        let physical = |p: [i64; 3]| -> Option<f64> {
            if self.planar_piston_contains(p) {
                return None;
            }
            if let Some((slot, lane)) = self.grid.resolve_source(p[0], p[1], p[2]) {
                Some(self.fill(self.grid.active_keys()[slot], lane))
            } else {
                self.local_geometric_fill(p).map(|(fill, _)| fill)
            }
        };
        let tangents: [usize; 2] = match axis {
            0 => [1, 2],
            1 => [0, 2],
            _ => [0, 1],
        };
        let mut cache = BTreeMap::new();
        // Return `(mean_fill, centroid_offset_t0, centroid_offset_t1)` relative
        // to `position` over all in-domain physical neighbors in the 3x3
        // wall-plane neighborhood. Keeping the 3x3 mean for `fill` preserves
        // mass balance across newly activated corner cells (preventing spurious
        // contact-line speed blowups on sharp contact rings), while dividing
        // finite differences by the actual centroid separation restores exact
        // affine-plane tangent gradients and contact angles at row 1, beside
        // transverse walls, and in corners (frankensim-ob74b).
        let mut sample = |position: [i64; 3]| -> Option<(f64, [f64; 2])> {
            if let Some(&value) = cache.get(&position) {
                return Some(value);
            }
            let center = physical(position)?;
            let mut sum = center;
            let mut offset = [0.0_f64; 2];
            let mut count = 1.0;
            for d0 in -1_i64..=1 {
                for d1 in -1_i64..=1 {
                    if d0 == 0 && d1 == 0 {
                        continue;
                    }
                    let mut neighbor = position;
                    neighbor[tangents[0]] += d0;
                    neighbor[tangents[1]] += d1;
                    if let Some(v) = physical(neighbor) {
                        sum += v;
                        offset[0] += d0 as f64;
                        offset[1] += d1 as f64;
                        count += 1.0;
                    }
                }
            }
            let value = (sum / count, [offset[0] / count, offset[1] / count]);
            cache.insert(position, value);
            Some(value)
        };
        for &key in self.tiles.keys() {
            check_cancel(gate)?;
            let (x, y, z) = Self::global_of(key, 0);
            if [x, y, z][axis] != (edge / TILE * TILE) as i64 {
                continue;
            }
            for lane in 0..TILE_CELLS {
                let (x, y, z) = Self::global_of(key, lane);
                let p = [x, y, z];
                if p[axis] != edge as i64 {
                    continue;
                }
                if result.len() == maximum_cells {
                    return Err(FreeSurfaceError3::Transport(
                        "planar wetting exceeds its wall-cell budget",
                    ));
                }
                let (fill, center_offset) = sample(p).ok_or(FreeSurfaceError3::Transport(
                    "planar wetting requires physical wall-adjacent fill",
                ))?;
                // Build exact 2x2 displacement matrix between smoothed stencil
                // centroids for the two tangent axes. Away from pistons the
                // matrix is diagonal (2.0 in the interior, 1.5 at row 1, 0.5 at
                // transverse walls and corners); near a blocking piston the 2x2
                // solve also cancels cross-axis centroid shift.
                let mut rows = [[0.0_f64; 2]; 2];
                let mut rhs = [0.0_f64; 2];
                for (ti, &tangent) in tangents.iter().enumerate() {
                    let mut plus = p;
                    let mut minus = p;
                    plus[tangent] += 1;
                    minus[tangent] -= 1;
                    let mut step = [0.0_f64; 2];
                    step[ti] = 1.0;
                    match (sample(plus), sample(minus)) {
                        (Some((a, ca)), Some((b, cb))) => {
                            rows[ti] = [
                                2.0 * step[0] + ca[0] - cb[0],
                                2.0 * step[1] + ca[1] - cb[1],
                            ];
                            rhs[ti] = a - b;
                        }
                        (Some((a, ca)), None) => {
                            rows[ti] = [
                                step[0] + ca[0] - center_offset[0],
                                step[1] + ca[1] - center_offset[1],
                            ];
                            rhs[ti] = a - fill;
                        }
                        (None, Some((b, cb))) => {
                            rows[ti] = [
                                step[0] + center_offset[0] - cb[0],
                                step[1] + center_offset[1] - cb[1],
                            ];
                            rhs[ti] = fill - b;
                        }
                        (None, None) => {}
                    }
                }
                let det = rows[0][0] * rows[1][1] - rows[0][1] * rows[1][0];
                let grad = if det.abs() > 1e-12 {
                    [
                        (rows[1][1] * rhs[0] - rows[0][1] * rhs[1]) / det,
                        (rows[0][0] * rhs[1] - rows[1][0] * rhs[0]) / det,
                    ]
                } else {
                    [
                        if rows[0][0].abs() > 1e-12 { rhs[0] / rows[0][0] } else { 0.0 },
                        if rows[1][1].abs() > 1e-12 { rhs[1] / rows[1][1] } else { 0.0 },
                    ]
                };
                let tangent_gradient = (grad[0] * grad[0] + grad[1] * grad[1]).sqrt();
                let mut inward = p;
                inward[axis] += if wall.upper() { -1 } else { 1 };
                let (inward_fill, inward_offset) = sample(inward).ok_or(
                    FreeSurfaceError3::Transport(
                        "planar wetting requires its inward first-cell stencil",
                    ),
                )?;
                let normal_gradient = (inward_fill - fill)
                    - grad[0] * (inward_offset[0] - center_offset[0])
                    - grad[1] * (inward_offset[1] - center_offset[1]);
                // With n = -grad(phi)/|grad(phi)| and n_w into the domain,
                // cos(theta) = -d(phi)/d(n_w) / |grad(phi)|. atan2 avoids
                // division by a vanishing total gradient. A zero tangent has
                // no resolved contact line. Its stationary source point is
                // retained so a collapsed bracket reproduces a uniform wall.
                let angle_radians = if tangent_gradient == 0.0 {
                    core::f64::consts::FRAC_PI_2
                } else {
                    fs_math::det::atan2(tangent_gradient, -normal_gradient)
                };
                if !fill.is_finite() || !tangent_gradient.is_finite() || !angle_radians.is_finite()
                {
                    return Err(FreeSurfaceError3::Transport(
                        "nonfinite planar contact geometry",
                    ));
                }
                result.insert(
                    p.map(|v| v as usize),
                    WallFill3 {
                        fill,
                        tangent_gradient,
                        angle_radians,
                    },
                );
            }
        }
        Ok(result)
    }

    /// Install only a complete validated angle field. The existing ghost,
    /// curvature, pressure reconstruction, collision and mass routes consume it.
    pub(crate) fn set_planar_contact_field(
        &mut self,
        wall: PlanarWall3,
        angles: BTreeMap<[usize; 3], f64>,
        gate: &CancelGate,
    ) -> Result<(), FreeSurfaceError3> {
        if !self.admits_dynamic_planar_wetting() {
            return Err(FreeSurfaceError3::InvalidContactAngle);
        }
        let axis = wall.axis();
        let dims = self.grid.tile_dims();
        let extents = [dims.0 * TILE, dims.1 * TILE, dims.2 * TILE];
        let edge = if wall.upper() { extents[axis] - 1 } else { 0 };
        let mut admitted = BTreeMap::new();
        for (p, angle_radians) in angles {
            check_cancel(gate)?;
            if p[axis] != edge
                || (0..3).any(|d| p[d] >= extents[d])
                || !angle_radians.is_finite()
                || angle_radians <= 0.0
                || angle_radians >= core::f64::consts::PI
            {
                return Err(FreeSurfaceError3::InvalidContactAngle);
            }
            let cotangent = if angle_radians == core::f64::consts::FRAC_PI_2 {
                0.0
            } else {
                let (sin, cos) = fs_math::det::sin_cos(angle_radians);
                cos / sin
            };
            let bound = 4.0 * cotangent;
            if !bound.is_finite() || !(bound * bound).is_finite() {
                return Err(FreeSurfaceError3::InvalidContactAngle);
            }
            admitted.insert(
                p,
                PlanarContactAngle3 {
                    wall,
                    angle_radians,
                    cotangent,
                },
            );
        }
        check_cancel(gate)?;
        let neutral_transverse_axis = self.planar_contact_field.as_ref()
            .filter(|field| field.wall == wall)
            .and_then(|field| field.neutral_transverse_axis);
        self.planar_contact_field = Some(PlanarContactField3 {
            wall,
            angles: admitted,
            neutral_transverse_axis,
        });
        Ok(())
    }

    /// Couple one sourced side wall to the tank's explicitly neutral transverse
    /// walls. Their angle is fixed by ContactModel3::Neutral, not inferred from
    /// the sourced substrate. The graph axis remains free of wall reflection.
    pub(crate) fn enable_planar_neutral_corners(
        &mut self,
        graph_axis: usize,
        gate: &CancelGate,
    ) -> Result<(), FreeSurfaceError3> {
        check_cancel(gate)?;
        let field = self.planar_contact_field.as_mut().ok_or(
            FreeSurfaceError3::Transport("graph corners require an original planar angle field"),
        )?;
        if graph_axis >= 3 || graph_axis == field.wall.axis()
            || self.contact != ContactModel3::Neutral
            || self.planar_contact.is_some() || self.planar_piston.is_some()
            || !self.solid.is_empty()
        {
            return Err(FreeSurfaceError3::Transport(
                "graph corners require one side wall and stationary neutral transverse walls",
            ));
        }
        field.neutral_transverse_axis = Some(3 - graph_axis - field.wall.axis());
        Ok(())
    }

    pub(super) fn planar_neutral_transverse_axis(&self) -> Option<usize> {
        self.planar_contact_field.as_ref()
            .and_then(|field| field.neutral_transverse_axis)
    }

    pub(super) fn planar_contact_at(&self, mut position: [i64; 3]) -> Option<PlanarContactAngle3> {
        let Some(field) = &self.planar_contact_field else {
            return self.planar_contact;
        };
        let axis = field.wall.axis();
        let dims = self.grid.tile_dims();
        let extents = [dims.0 * TILE, dims.1 * TILE, dims.2 * TILE];
        let edge = if field.wall.upper() {
            extents[axis] as i64 - 1
        } else {
            0
        };
        if field.wall.upper() && position[axis] <= edge
            || !field.wall.upper() && position[axis] >= 0
        {
            return None;
        }
        position[axis] = edge;
        let p = [
            usize::try_from(position[0]).ok()?,
            usize::try_from(position[1]).ok()?,
            usize::try_from(position[2]).ok()?,
        ];
        field.angles.get(&p).copied()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn g1_g3_physical_wall_history_and_angle_ghosts_follow_all_six_normal_conventions() {
        for wall in [
            PlanarWall3::XMin,
            PlanarWall3::XMax,
            PlanarWall3::YMin,
            PlanarWall3::YMax,
            PlanarWall3::ZMin,
            PlanarWall3::ZMax,
        ] {
            for angle in [
                core::f64::consts::PI / 3.0,
                2.0 * core::f64::consts::PI / 3.0,
            ] {
                for sign in [-1.0, 1.0] {
                    let mut surface = FreeSurface3::new(
                        8,
                        8,
                        8,
                        0.8,
                        [0.0; 3],
                        0.001,
                        ContactModel3::Neutral,
                        |_, _, _| true,
                    )
                    .unwrap();
                    let axis = wall.axis();
                    let tangent = (axis + 1) % 3;
                    let slope: f64 = 0.03;
                    for &key in surface.grid.active_keys() {
                        let values = core::array::from_fn(|lane| {
                                let (x, y, z) = FreeSurface3::global_of(key, lane);
                                let p = [x, y, z];
                                let inward = if wall.upper() { 7 - p[axis] } else { p[axis] };
                                0.5 - sign * slope * p[tangent] as f64
                                    - slope * (angle.cos() / angle.sin()) * inward as f64
                            });
                        // Actual interface mass/populations supply the history.
                        // Retain an independent affine curvature-cache oracle
                        // for the existing normal/ghost/pressure checks below.
                        surface.fill_smooth.insert(key, values);
                        let slot = surface.grid.slot_of(key).unwrap();
                        let tile = surface.tiles.get_mut(&key).unwrap();
                        for lane in 0..TILE_CELLS {
                            tile.cells[lane] = Cell3::Interface;
                            tile.mass[lane] = values[lane]
                                * surface.grid.populations(slot, lane).iter().sum::<f64>();
                        }
                    }
                    let gate = CancelGate::new_clock_free();
                    let geometry = surface
                        .planar_wall_fill(wall, 64, &gate)
                        .unwrap();
                    let mut p = [3; 3];
                    p[axis] = if wall.upper() { 7 } else { 0 };
                    let actual = geometry[&p];
                    assert!((actual.tangent_gradient - slope).abs() < 1e-14);
                    assert!(
                        (actual.angle_radians - angle).abs() < 2e-12,
                        "{wall:?} {sign}"
                    );
                    surface
                        .set_planar_contact_field(
                            wall, geometry.keys().map(|&p| (p, angle)).collect(), &gate,
                        )
                        .unwrap();
                    let mut ghost = p.map(|v| v as i64);
                    ghost[axis] += if wall.upper() { 1 } else { -1 };
                    let value = surface.planar_angle_ghost(ghost).unwrap();
                    assert!(
                        (value - actual.fill - slope * angle.cos() / angle.sin()).abs() < 2e-12
                    );
                    let (slot, lane) = surface.grid.resolve_source(
                        p[0] as i64, p[1] as i64, p[2] as i64,
                    ).unwrap();
                    let key = surface.grid.active_keys()[slot];
                    assert!(surface.curvature(key, lane).abs() < 2e-12);
                    assert!((surface.reference_density(key, lane) - 1.0).abs() < 2e-14);
                    let populations = surface.grid.state_bits();
                    let mass = surface.ledger_mass();
                    let mut pressure = Vec::new();
                    for imposed in [core::f64::consts::PI / 6.0, 5.0 * core::f64::consts::PI / 6.0] {
                        surface.set_planar_contact_field(
                            wall, geometry.keys().map(|&p| (p, imposed)).collect(), &gate,
                        ).unwrap();
                        surface.refresh_fill(&gate).unwrap();
                        pressure.push(surface.reference_density(key, lane));
                        let measured = surface.planar_wall_fill(wall, 64, &gate).unwrap();
                        for (position, before) in &geometry {
                            let after = measured[position];
                            assert_eq!(before.fill.to_bits(), after.fill.to_bits());
                            assert_eq!(before.tangent_gradient.to_bits(), after.tangent_gradient.to_bits());
                            assert_eq!(before.angle_radians.to_bits(), after.angle_radians.to_bits());
                        }
                        assert_eq!(surface.grid.state_bits(), populations);
                        assert_eq!(surface.ledger_mass(), mass);
                    }
                    assert!((pressure[0] - pressure[1]).abs() > 1e-8,
                        "angle ghosts must still change native pressure while physical history is fixed");
                }
            }
        }
    }

    /// Regression test for `frankensim-ob74b`: a flat tilted liquid surface
    /// meeting all four transverse walls and corners must recover the exact
    /// interior tangent gradient and contact angle at every wall cell (interior,
    /// row 1, edges, and corners), while keeping `fill` equal to the 3x3 mean.
    #[test]
    fn g1_tilted_plane_keeps_its_angle_beside_transverse_walls_and_in_corners() {
        for wall in [
            PlanarWall3::XMin,
            PlanarWall3::XMax,
            PlanarWall3::YMin,
            PlanarWall3::YMax,
            PlanarWall3::ZMin,
            PlanarWall3::ZMax,
        ] {
            let axis = wall.axis();
            let tangents = match axis {
                0 => [1, 2],
                1 => [0, 2],
                _ => [0, 1],
            };
            let g0 = 0.05_f64;
            let g1 = 0.02_f64;
            let expected_tg = g0.hypot(g1);
            for angle in [
                core::f64::consts::PI / 3.0,
                2.0 * core::f64::consts::PI / 3.0,
            ] {
                let gn = -expected_tg * (angle.cos() / angle.sin());
                let mut surface = FreeSurface3::new(
                    8,
                    8,
                    8,
                    0.8,
                    [0.0; 3],
                    0.001,
                    ContactModel3::Neutral,
                    |_, _, _| true,
                )
                .unwrap();
                for &key in surface.grid.active_keys() {
                    let values = core::array::from_fn(|lane| {
                        let (x, y, z) = FreeSurface3::global_of(key, lane);
                        let p = [x, y, z];
                        let inward = if wall.upper() { 7 - p[axis] } else { p[axis] };
                        0.4 + g0 * p[tangents[0]] as f64
                            + g1 * p[tangents[1]] as f64
                            + gn * inward as f64
                    });
                    surface.fill_smooth.insert(key, values);
                    let slot = surface.grid.slot_of(key).unwrap();
                    let tile = surface.tiles.get_mut(&key).unwrap();
                    for lane in 0..TILE_CELLS {
                        tile.cells[lane] = Cell3::Interface;
                        tile.mass[lane] = values[lane]
                            * surface.grid.populations(slot, lane).iter().sum::<f64>();
                    }
                }
                let gate = CancelGate::new_clock_free();
                let geometry = surface.planar_wall_fill(wall, 64, &gate).unwrap();
                assert_eq!(geometry.len(), 64);
                for (&pos, cell) in &geometry {
                    assert!(
                        (cell.tangent_gradient - expected_tg).abs() < 1e-13,
                        "{wall:?} angle={angle:.4} pos={pos:?}: tangent_gradient={} expected={expected_tg}",
                        cell.tangent_gradient
                    );
                    assert!(
                        (cell.angle_radians - angle).abs() < 1e-12,
                        "{wall:?} angle={angle:.4} pos={pos:?}: angle_radians={} expected={angle}",
                        cell.angle_radians
                    );
                }
            }
        }
    }
}
