//! Shear-flexible beams glued to the face of a shear-flexible shell.
//!
//! The shell's reference surface stretches, bends and shears; the beam does the same about its OWN
//! centroid, held at a distance by the section between them. Each beam end follows its shell node as a
//! rigid cross-section: `u_c = u + theta x r`, `theta_c = theta`. Nothing else is assumed. In particular
//! no neutral axis is prescribed: a bonded pair bends about whatever surface leaves no net axial force,
//! which is the shell's mid-surface only for a shell that cannot stretch. Adding `E*A*e^2` to a flat
//! plate's bending stiffness prescribes exactly that, and is too stiff by the panel's in-plane give.
//!
//! The segment is `stiffened::timoshenko` unchanged, so `BeamKind::EulerBernoulli` recovers the
//! shear-rigid beam. The bond is perfect: no glue compliance, slip, peel or contact.

use super::MitcShellModel;
use crate::PlateError;
use crate::shell::cross;
use crate::shell::stiffened::timoshenko::{BeamKind, segment_matrices_with_mass};
use crate::shell::stiffened::{BeamMass, ShellBeam};
use fs_sparse::Coo;

/// One straight beam segment bonded between two shell nodes.
#[derive(Debug, Clone, Copy)]
pub struct BondedBeam {
    /// Shell nodes, centroid offsets from them [m], section direction and section.
    pub beam: ShellBeam,
    /// Shear-rigid, or shear-flexible with the cross-section's shear areas.
    pub kind: BeamKind,
}

fn invalid(what: &'static str) -> PlateError {
    PlateError::BadStiffener { what }
}

/// `R^T A R` for the rigid arms `u_c = u + theta x r` at both ends, in global axes.
fn on_shell_nodes(a: &[f64; 144], offsets_m: [[f64; 3]; 2]) -> [f64; 144] {
    // arm[node][row][column]: displacement `row` of the centroid per unit shell rotation `column`.
    let arm = offsets_m.map(|r| {
        let columns: [[f64; 3]; 3] = std::array::from_fn(|c| {
            let mut spin = [0.0; 3];
            spin[c] = 1.0;
            cross(spin, r)
        });
        std::array::from_fn::<[f64; 3], 3, _>(|row| std::array::from_fn(|c| columns[c][row]))
    });
    let mut right = *a;
    for i in 0..12 {
        for node in 0..2 {
            for c in 0..3 {
                right[12 * i + 6 * node + 3 + c] +=
                    (0..3).map(|k| a[12 * i + 6 * node + k] * arm[node][k][c]).sum::<f64>();
            }
        }
    }
    let mut out = right;
    for j in 0..12 {
        for node in 0..2 {
            for c in 0..3 {
                out[12 * (6 * node + 3 + c) + j] +=
                    (0..3).map(|k| arm[node][k][c] * right[12 * (6 * node + k) + j]).sum::<f64>();
            }
        }
    }
    out
}

impl MitcShellModel {
    /// This shell with `beams` glued on, in the same free and support coordinates.
    ///
    /// Stiffness, inertia and the uniform-acceleration load all gain the beams through one rigid-arm
    /// map. List each physical segment once; segments that share a node are welded there. Constitutive
    /// owners that later replace the shell's own elasticity (viscous, harmonic, thermal) keep the beams
    /// as fixed elastic members, exactly as they keep authored springs.
    ///
    /// # Errors
    /// Unknown or repeated nodes, non-finite offsets, an invalid section, shear area or direction,
    /// cancellation, or numeric overflow. No partly reinforced model is returned.
    pub fn bond_beams(
        &self,
        beams: &[BondedBeam],
        mass: BeamMass,
        mut cancelled: impl FnMut() -> bool,
    ) -> Result<Self, PlateError> {
        if cancelled() {
            return Err(PlateError::Cancelled);
        }
        if beams.is_empty() {
            return Ok(self.clone());
        }
        let free = self.pencil.free;
        let [mut k, mut fixed, mut m] = [&self.pencil.k, &self.fixed_stiffness, &self.pencil.m].map(|source| {
            let mut copy = Coo::new(free, free);
            for i in 0..free {
                let (columns, values) = source.row(i);
                for (&j, &value) in columns.iter().zip(values) {
                    copy.push(i, j, value);
                }
            }
            copy
        });
        let mut out = self.clone();
        for (index, bonded) in beams.iter().enumerate() {
            if index % 64 == 0 && cancelled() {
                return Err(PlateError::Cancelled);
            }
            let beam = &bonded.beam;
            if beam.nodes[0] == beam.nodes[1] || beam.nodes.iter().any(|&n| n >= self.mesh.nodes.len()) {
                return Err(invalid("a bonded beam needs two different shell nodes"));
            }
            if beam.offsets_m.iter().flatten().any(|x| !x.is_finite()) {
                return Err(invalid("a bonded beam needs finite centroid offsets"));
            }
            let end: [[f64; 3]; 2] = std::array::from_fn(|e| {
                std::array::from_fn(|c| self.mesh.nodes[beam.nodes[e]][c] + beam.offsets_m[e][c])
            });
            let (ke, me) =
                segment_matrices_with_mass(end[0], end[1], beam.section_z, beam.section, bonded.kind, mass)?;
            let [ke, me] = [ke, me].map(|a| on_shell_nodes(&a, beam.offsets_m));
            if ke.iter().chain(&me).any(|x| !x.is_finite()) {
                return Err(invalid("bonded beam stiffness or inertia overflows"));
            }
            let global = |i: usize| 6 * beam.nodes[i / 6] + i % 6;
            for i in 0..12 {
                for j in i..12 {
                    if me[12 * i + j] != 0.0 {
                        out.body_acceleration.accumulate_symmetric(global(i), global(j), me[12 * i + j])?;
                    }
                }
            }
            // Row i of the support frame is a unit vector in global axes: x_support = frame * x_global.
            let supported = |a: &[f64; 144], i: usize, j: usize| -> f64 {
                let (p, q) = (&self.frames[beam.nodes[i / 6]][i % 3], &self.frames[beam.nodes[j / 6]][j % 3]);
                let (i0, j0) = (i - i % 3, j - j % 3);
                (0..3).map(|s| p[s] * (0..3).map(|t| a[12 * (i0 + s) + j0 + t] * q[t]).sum::<f64>()).sum()
            };
            for i in 0..12 {
                let Some(row) = self.pencil.dof_map[global(i)] else { continue };
                for j in 0..12 {
                    let Some(column) = self.pencil.dof_map[global(j)] else { continue };
                    let (stiffness, inertia) = (supported(&ke, i, j), supported(&me, i, j));
                    if stiffness != 0.0 {
                        k.push(row, column, stiffness);
                        fixed.push(row, column, stiffness);
                    }
                    if inertia != 0.0 {
                        m.push(row, column, inertia);
                    }
                }
            }
        }
        out.pencil.k = k.assemble();
        out.pencil.m = m.assemble();
        out.fixed_stiffness = fixed.assemble();
        for i in 0..free {
            let rows = [&out.pencil.k, &out.pencil.m, &out.fixed_stiffness].map(|a| a.row(i).1);
            if rows.iter().any(|row| row.iter().any(|x| !x.is_finite())) {
                return Err(invalid("bonded shell accumulation overflows"));
            }
        }
        if cancelled() {
            return Err(PlateError::Cancelled);
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests;
