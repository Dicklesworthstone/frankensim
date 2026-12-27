//! One prismatic member: local stiffness, end releases and equivalent loads.
//!
//! The 12x12 stiffness is the original `fs_plate` Timoshenko kernel evaluated
//! in the member's own axes. This file adds what a frame needs around it.
//!
//! # End releases
//!
//! An end DOF is rigid, released or sprung. Released and sprung DOFs become
//! internal coordinates `c`, related to the node-side DOFs `n` by the energy
//! minimizer `d_e = T d_n + d_0`. The stiffness, the load vector and (when a
//! caller asks for a condensed pencil) the geometric stiffness all use the same
//! `T`.
//!
//! The kernel's section axes are principal, so axial force, torsion and the two
//! bending planes do not couple. The null directions of the released block are
//! then the member's rigid motions that vanish at every restrained end DOF, and
//! they follow from the release pattern alone. No numerical rank decision is
//! made here. Each null direction gives up one coordinate (its gauge), which
//! leaves an invertible block and adds no stiffness. A load that does work on a
//! null direction has no static equilibrium and is reported as such.

use super::{DofRef, EndDof, LoadAxes, Member, MemberLoad, SolidError, invalid};
use fs_plate::shell::stiffened::timoshenko::{
    BeamKind, prestressed_segment_matrices, segment_matrices,
};

pub(super) type M12 = [f64; 144];
pub(super) type V12 = [f64; 12];

/// The four uncoupled DOF groups of a principal-axis member, with the lever
/// that turns a rotation about end i into each DOF (`x` stands for the length).
struct Group {
    dofs: &'static [usize],
    /// Rigid modes: `(coefficient, multiply by length)` per DOF.
    modes: &'static [&'static [(f64, bool)]],
}

const GROUPS: [Group; 4] = [
    Group {
        dofs: &[0, 6],
        modes: &[&[(1.0, false), (1.0, false)]],
    },
    Group {
        dofs: &[3, 9],
        modes: &[&[(1.0, false), (1.0, false)]],
    },
    // v and theta_z: v = a + b x, theta_z = b.
    Group {
        dofs: &[1, 5, 7, 11],
        modes: &[
            &[(1.0, false), (0.0, false), (1.0, false), (0.0, false)],
            &[(0.0, false), (1.0, false), (1.0, true), (1.0, false)],
        ],
    },
    // w and theta_y: w = a - b x, theta_y = b.
    Group {
        dofs: &[2, 4, 8, 10],
        modes: &[
            &[(1.0, false), (0.0, false), (1.0, false), (0.0, false)],
            &[(0.0, false), (1.0, false), (-1.0, true), (1.0, false)],
        ],
    },
];

/// One rigid motion of a released member that no end restraint resists.
#[derive(Debug, Clone, PartialEq)]
pub struct ReleasedNullDirection {
    /// Member-end DOFs moved, with their amplitudes (metres and radians).
    pub motion: Vec<(DofRef, f64)>,
    /// The coordinate given up to remove the direction.
    pub gauge: DofRef,
    /// Work of the applied member load on this direction.
    pub load_work: f64,
    /// The work scale that `load_work` was compared with.
    pub load_scale: f64,
}

pub(super) struct NullDirection {
    pub vector: V12,
    pub gauge: usize,
}

pub(super) struct Element {
    pub length: f64,
    /// Rows are the local x, y and z axes in global components.
    pub axes: [[f64; 3]; 3],
    /// Deformable-axis start point (node plus rigid offset).
    pub start: [f64; 3],
    /// Global node DOFs to local node-side end DOFs, through the rigid offsets.
    pub kinematic: M12,
    pub stiffness: M12,
    /// `d_e = transform * d_n` for the homogeneous part.
    pub transform: M12,
    pub springs: V12,
    pub internal: Vec<usize>,
    pub null: Vec<NullDirection>,
    /// Inverse of the internal block (`internal.len()` square).
    internal_inverse: Vec<f64>,
    /// Condensed stiffness on the node-side DOFs.
    pub condensed: M12,
}

pub(super) fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

pub(super) fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

pub(super) fn norm(a: [f64; 3]) -> f64 {
    dot(a, a).sqrt()
}

pub(super) fn mat_vec(m: &M12, v: &V12) -> V12 {
    core::array::from_fn(|i| (0..12).map(|j| m[12 * i + j] * v[j]).sum())
}

pub(super) fn transpose_vec(m: &M12, v: &V12) -> V12 {
    core::array::from_fn(|j| (0..12).map(|i| m[12 * i + j] * v[i]).sum())
}

/// `T^T A T`, symmetrized by construction.
pub(super) fn congruence(a: &M12, t: &M12) -> M12 {
    let mut at = [0.0; 144];
    for i in 0..12 {
        for j in 0..12 {
            at[12 * i + j] = (0..12).map(|k| a[12 * i + k] * t[12 * k + j]).sum();
        }
    }
    let mut out = [0.0; 144];
    for i in 0..12 {
        for j in i..12 {
            let value: f64 = (0..12).map(|k| t[12 * k + i] * at[12 * k + j]).sum();
            out[12 * i + j] = value;
            out[12 * j + i] = value;
        }
    }
    out
}

const LOCAL_START: [f64; 3] = [0.0; 3];
const LOCAL_Z: [f64; 3] = [0.0, 0.0, 1.0];

impl Element {
    pub fn new(member: &Member, nodes: &[[f64; 3]]) -> Result<Self, SolidError> {
        let ends: [[f64; 3]; 2] = core::array::from_fn(|e| {
            core::array::from_fn(|a| nodes[member.nodes[e]][a] + member.offsets_m[e][a])
        });
        let chord: [f64; 3] = core::array::from_fn(|a| ends[1][a] - ends[0][a]);
        let length = norm(chord);
        if !(length.is_finite() && length > 0.0) {
            return Err(invalid("a frame member has zero or non-finite length"));
        }
        let x = chord.map(|c| c / length);
        let hint = norm(member.section_z);
        if !(hint.is_finite() && hint > 0.0) {
            return Err(invalid(
                "a frame member needs a nonzero section z direction",
            ));
        }
        let hint = member.section_z.map(|c| c / hint);
        let along = dot(hint, x);
        let normal: [f64; 3] = core::array::from_fn(|a| hint[a] - along * x[a]);
        let size = norm(normal);
        // The same direction within roundoff leaves no roll information.
        if !(size > 1e-9) {
            return Err(invalid(
                "a frame member's section z direction is parallel to its axis",
            ));
        }
        let z = normal.map(|c| c / size);
        let axes = [x, cross(z, x), z];
        let (stiffness, _) = segment_matrices(
            LOCAL_START,
            [length, 0.0, 0.0],
            LOCAL_Z,
            member.section,
            member.kind,
        )
        .map_err(|error| invalid(&format!("frame member section: {error:?}")))?;

        let mut kinematic = [0.0; 144];
        for end in 0..2 {
            let base = 6 * end;
            for (a, axis) in axes.iter().enumerate() {
                // u_end = u_node + theta x r, so a . u_end = a . u + (r x a) . theta
                let lever = cross(member.offsets_m[end], *axis);
                for b in 0..3 {
                    kinematic[12 * (base + a) + base + b] = axis[b];
                    kinematic[12 * (base + a) + base + 3 + b] = lever[b];
                    kinematic[12 * (base + 3 + a) + base + 3 + b] = axis[b];
                }
            }
        }

        let mut springs = [0.0; 12];
        let mut free = [false; 12];
        for (dof, slot) in springs.iter_mut().enumerate() {
            match member.ends[dof / 6][dof % 6] {
                EndDof::Rigid => {}
                EndDof::Released => free[dof] = true,
                EndDof::Spring(k) => {
                    if !(k.is_finite() && k > 0.0) {
                        return Err(invalid(
                            "a member end spring needs a finite positive stiffness; use Released for zero",
                        ));
                    }
                    free[dof] = true;
                    *slot = k;
                }
            }
        }
        let null = null_directions(&free, &springs, length);
        let internal: Vec<usize> = (0..12)
            .filter(|&dof| free[dof] && null.iter().all(|n| n.gauge != dof))
            .collect();
        let internal_inverse = invert_internal(&stiffness, &springs, &internal)?;

        let mut transform = [0.0; 144];
        for dof in 0..12 {
            if !free[dof] {
                transform[13 * dof] = 1.0;
            }
        }
        let n = internal.len();
        for (row, &c) in internal.iter().enumerate() {
            for node_dof in 0..12 {
                transform[12 * c + node_dof] = (0..n)
                    .map(|k| {
                        let e = internal[k];
                        let coupling = if free[node_dof] {
                            if e == node_dof { -springs[e] } else { 0.0 }
                        } else {
                            stiffness[12 * e + node_dof]
                        };
                        -internal_inverse[n * row + k] * coupling
                    })
                    .sum();
            }
        }
        let mut element = Self {
            length,
            axes,
            start: ends[0],
            kinematic,
            stiffness,
            transform,
            springs,
            internal,
            null,
            internal_inverse,
            condensed: [0.0; 144],
        };
        element.condensed = element.condense(&stiffness, true);
        Ok(element)
    }

    /// `T^T A T`, plus the end-spring energy when `A` is the elastic stiffness.
    pub fn condense(&self, a: &M12, elastic: bool) -> M12 {
        let mut out = congruence(a, &self.transform);
        if elastic {
            for (dof, &k) in self.springs.iter().enumerate() {
                if k == 0.0 {
                    continue;
                }
                let slip: V12 = core::array::from_fn(|j| {
                    self.transform[12 * dof + j] - if dof == j { 1.0 } else { 0.0 }
                });
                for i in 0..12 {
                    for j in 0..12 {
                        out[12 * i + j] += k * slip[i] * slip[j];
                    }
                }
            }
        }
        out
    }

    /// Internal coordinates produced by the element load alone.
    pub fn particular(&self, load: &V12) -> V12 {
        let n = self.internal.len();
        let mut out = [0.0; 12];
        for (row, &c) in self.internal.iter().enumerate() {
            out[c] = (0..n)
                .map(|k| self.internal_inverse[n * row + k] * load[self.internal[k]])
                .sum();
        }
        out
    }

    /// Rotate global member-load components to the member axes.
    pub fn to_local(&self, axes: LoadAxes, v: [f64; 3]) -> [f64; 3] {
        match axes {
            LoadAxes::Member => v,
            LoadAxes::Global => self.axes.map(|axis| dot(axis, v)),
        }
    }

    pub fn to_global(&self, v: [f64; 3]) -> [f64; 3] {
        core::array::from_fn(|b| (0..3).map(|a| self.axes[a][b] * v[a]).sum())
    }

    /// Geometric stiffness in member axes for a constant axial force (tension
    /// positive). The kernel's tangent is exactly linear in the force, so it is
    /// sampled at a force that dominates the elastic terms and scaled back.
    /// Differencing at a small force would lose the digits that matter.
    pub fn geometric(&self, member: &Member, axial_n: f64) -> Result<M12, SolidError> {
        let bending = member.section.young_pa * member.section.iy_m4.max(member.section.iz_m4);
        let probe = 1024.0 * 12.0 * bending / (self.length * self.length);
        let (loaded, _) = prestressed_segment_matrices(
            LOCAL_START,
            [self.length, 0.0, 0.0],
            LOCAL_Z,
            member.section,
            member.kind,
            probe,
        )
        .map_err(|error| invalid(&format!("frame member geometric stiffness: {error:?}")))?;
        let scale = axial_n / probe;
        Ok(core::array::from_fn(|i| {
            (loaded[i] - self.stiffness[i]) * scale
        }))
    }
}

/// Rigid motions of the member that vanish at every restrained end DOF.
fn null_directions(free: &[bool; 12], springs: &V12, length: f64) -> Vec<NullDirection> {
    let mut out = Vec::new();
    for group in &GROUPS {
        let amplitude = |mode: usize, slot: usize| {
            let (c, lever) = group.modes[mode][slot];
            if lever { c * length } else { c }
        };
        let held = |slot: usize| {
            let dof = group.dofs[slot];
            !free[dof] || springs[dof] > 0.0
        };
        let mut push = |a: f64, b: f64, gauge_slot: usize| {
            let mut vector = [0.0; 12];
            for (slot, &dof) in group.dofs.iter().enumerate() {
                vector[dof] = a * amplitude(0, slot)
                    + if group.modes.len() > 1 {
                        b * amplitude(1, slot)
                    } else {
                        0.0
                    };
                // The rotation about end j has an exact zero there.
                if held(slot) {
                    vector[dof] = 0.0;
                }
            }
            out.push(NullDirection {
                vector,
                gauge: group.dofs[gauge_slot],
            });
        };
        if group.modes.len() == 1 {
            if !held(0) && !held(1) {
                push(1.0, 0.0, 0);
            }
            continue;
        }
        let (start, end, turn) = (held(0), held(2), held(1) || held(3));
        match (start, turn, end) {
            (false, false, false) => {
                push(1.0, 0.0, 0);
                push(0.0, 1.0, 1);
            }
            // Only rotations are held: the member can still translate.
            (false, true, false) => push(1.0, 0.0, 0),
            // One transverse end is held: the member can swing about it.
            (true, false, false) => push(0.0, 1.0, 1),
            (false, false, true) => push(-amplitude(1, 2), 1.0, 1),
            _ => {}
        }
    }
    out
}

/// Dense inverse of the released block, equilibrated before Cholesky.
fn invert_internal(k: &M12, springs: &V12, internal: &[usize]) -> Result<Vec<f64>, SolidError> {
    let n = internal.len();
    let diagonal: Vec<f64> = internal
        .iter()
        .map(|&c| (k[13 * c] + springs[c]).sqrt().recip())
        .collect();
    let mut l = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..=i {
            let mut value = k[12 * internal[i] + internal[j]];
            if i == j {
                value += springs[internal[i]];
            }
            value *= diagonal[i] * diagonal[j];
            for m in 0..j {
                value -= l[n * i + m] * l[n * j + m];
            }
            if i == j {
                if !(value > 0.0) {
                    return Err(SolidError::InternalInvariant {
                        what: "a released member block stayed singular after its rigid motions were removed".into(),
                    });
                }
                l[n * i + i] = value.sqrt();
            } else {
                l[n * i + j] = value / l[n * j + j];
            }
        }
    }
    let mut inverse = vec![0.0; n * n];
    for column in 0..n {
        let mut x = vec![0.0; n];
        x[column] = 1.0;
        for i in 0..n {
            for m in 0..i {
                x[i] -= l[n * i + m] * x[m];
            }
            x[i] /= l[n * i + i];
        }
        for i in (0..n).rev() {
            for m in i + 1..n {
                x[i] -= l[n * m + i] * x[m];
            }
            x[i] /= l[n * i + i];
        }
        for i in 0..n {
            inverse[n * i + column] = diagonal[i] * x[i] * diagonal[column];
        }
    }
    Ok(inverse)
}

/// Shear-to-bending ratios `[Phi_y (x-y plane), Phi_z (x-z plane)]`.
fn shear_ratios(member: &Member, length: f64) -> [f64; 2] {
    let s = member.section;
    match member.kind {
        BeamKind::EulerBernoulli => [0.0; 2],
        BeamKind::Timoshenko(area) => {
            let ratio = |inertia: f64, a: f64| {
                12.0 * s.young_pa * inertia / (s.shear_pa * a * length * length)
            };
            [ratio(s.iz_m4, area.y_m2), ratio(s.iy_m4, area.z_m2)]
        }
    }
}

/// Exact static displacement and rotation shapes for `(v1, t1, v2, t2)`.
fn shapes(t: f64, l: f64, phi: f64) -> ([f64; 4], [f64; 4]) {
    let r = 1.0 / (1.0 + phi);
    let (t2, t3) = (t * t, t * t * t);
    let half = 0.5 * phi * (t - t2);
    let turn = 6.0 * r * (t2 - t) / l;
    (
        [
            r * (1.0 - 3.0 * t2 + 2.0 * t3 + phi * (1.0 - t)),
            l * r * (t - 2.0 * t2 + t3 + half),
            r * (3.0 * t2 - 2.0 * t3 + phi * t),
            l * r * (t3 - t2 - half),
        ],
        [
            turn,
            r * (1.0 - 4.0 * t + 3.0 * t2 + phi * (1.0 - t)),
            -turn,
            r * (3.0 * t2 - 2.0 * t + phi * t),
        ],
    )
}

/// Antiderivative in `t` of the displacement shapes.
fn shape_integrals(t: f64, l: f64, phi: f64) -> [f64; 4] {
    let r = 1.0 / (1.0 + phi);
    let (t2, t3, t4) = (t * t, t * t * t, t * t * t * t);
    let half = 0.5 * phi * (0.5 * t2 - t3 / 3.0);
    [
        r * (t - t3 + 0.5 * t4 + phi * (t - 0.5 * t2)),
        l * r * (0.5 * t2 - 2.0 * t3 / 3.0 + 0.25 * t4 + half),
        r * (t3 - 0.5 * t4 + 0.5 * phi * t2),
        l * r * (0.25 * t4 - t3 / 3.0 - half),
    ]
}

/// A member load in member axes, ready for assembly and recovery.
#[derive(Debug, Clone, Copy)]
pub(super) enum LocalLoad {
    Point {
        at: f64,
        force: [f64; 3],
        moment: [f64; 3],
    },
    Uniform {
        from: f64,
        to: f64,
        force: [f64; 3],
    },
}

/// Uniform free strains: axial, and the free curvatures `theta_y'`, `theta_z'`.
#[derive(Debug, Clone, Copy, Default)]
pub(super) struct FreeStrain {
    pub axial: f64,
    pub curvature: [f64; 2],
}

/// Positions two callers computed separately may differ by some roundings.
pub(super) const POSITION_ROUNDING: f64 = 64.0 * f64::EPSILON;

/// The part of a member of this length that a load covers; a point load covers
/// one position, given twice. A position a rounding past the end is the end.
pub(super) fn located(length: f64, load: &MemberLoad) -> Result<[f64; 2], SolidError> {
    let snapped = |x: f64| {
        let past = x - length;
        if past > 0.0 && past <= POSITION_ROUNDING * length {
            length
        } else {
            x
        }
    };
    let inside = |x: f64| x.is_finite() && (0.0..=length).contains(&x);
    let finite = |v: &[f64; 3]| v.iter().all(|c| c.is_finite());
    match *load {
        MemberLoad::Point {
            at_m,
            force_n,
            moment_nm,
            ..
        } => {
            let at = snapped(at_m);
            if !inside(at) || !finite(&force_n) || !finite(&moment_nm) {
                return Err(invalid(
                    "a member point load must be finite and lie on the member",
                ));
            }
            Ok([at; 2])
        }
        MemberLoad::Uniform {
            from_m,
            to_m,
            force_n_per_m,
            ..
        } => {
            let to = to_m.map_or(length, snapped);
            if !inside(from_m) || !inside(to) || !(from_m < to) || !finite(&force_n_per_m) {
                return Err(invalid(
                    "a member distributed load must be finite, with from < to on the member",
                ));
            }
            Ok([from_m, to])
        }
    }
}

impl Element {
    pub fn local_load(&self, load: &MemberLoad) -> Result<LocalLoad, SolidError> {
        let [from, to] = located(self.length, load)?;
        Ok(match *load {
            MemberLoad::Point {
                axes,
                force_n,
                moment_nm,
                ..
            } => LocalLoad::Point {
                at: from,
                force: self.to_local(axes, force_n),
                moment: self.to_local(axes, moment_nm),
            },
            MemberLoad::Uniform {
                axes,
                force_n_per_m,
                ..
            } => LocalLoad::Uniform {
                from,
                to,
                force: self.to_local(axes, force_n_per_m),
            },
        })
    }

    /// Work-equivalent end loads over the element's own static fields, which
    /// include shear deformation. Nodal results are therefore exact.
    pub fn equivalent_load(&self, member: &Member, loads: &[LocalLoad], free: FreeStrain) -> V12 {
        let l = self.length;
        let phi = shear_ratios(member, l);
        let mut f = [0.0; 12];
        // (transverse force, moment on the slope) to the DOFs of each plane.
        // theta_y is minus the slope of w, hence the signs of the second plane.
        let planes = [
            ([1, 5, 7, 11], [1.0; 4]),
            ([2, 4, 8, 10], [1.0, -1.0, 1.0, -1.0]),
        ];
        for load in loads {
            match *load {
                LocalLoad::Point { at, force, moment } => {
                    let t = at / l;
                    f[0] += force[0] * (1.0 - t);
                    f[6] += force[0] * t;
                    f[3] += moment[0] * (1.0 - t);
                    f[9] += moment[0] * t;
                    let slope_moment = [moment[2], -moment[1]];
                    for (plane, (dofs, signs)) in planes.iter().enumerate() {
                        let (n, m) = shapes(t, l, phi[plane]);
                        for i in 0..4 {
                            f[dofs[i]] +=
                                signs[i] * (force[1 + plane] * n[i] + slope_moment[plane] * m[i]);
                        }
                    }
                }
                LocalLoad::Uniform { from, to, force } => {
                    let (a, b) = (from / l, to / l);
                    let centre = 0.5 * (a + b);
                    let total = force[0] * (to - from);
                    f[0] += total * (1.0 - centre);
                    f[6] += total * centre;
                    for (plane, (dofs, signs)) in planes.iter().enumerate() {
                        let (lo, hi) = (
                            shape_integrals(a, l, phi[plane]),
                            shape_integrals(b, l, phi[plane]),
                        );
                        for i in 0..4 {
                            f[dofs[i]] += signs[i] * force[1 + plane] * l * (hi[i] - lo[i]);
                        }
                    }
                }
            }
        }
        let s = member.section;
        let ends = [
            (0, s.young_pa * s.area_m2 * free.axial),
            (4, s.young_pa * s.iy_m4 * free.curvature[0]),
            (5, s.young_pa * s.iz_m4 * free.curvature[1]),
        ];
        for (dof, value) in ends {
            f[dof] -= value;
            f[dof + 6] += value;
        }
        f
    }

    /// Work of the member load on each released null direction, with the scale
    /// that separates a real load from projection roundoff.
    pub fn null_work(&self, loads: &[LocalLoad], equivalent: &V12) -> Vec<(f64, f64)> {
        let (mut force_scale, mut moment_scale) = (0.0, 0.0);
        for load in loads {
            match *load {
                LocalLoad::Point { force, moment, .. } => {
                    force_scale += norm(force);
                    moment_scale += norm(moment);
                }
                LocalLoad::Uniform { from, to, force } => force_scale += norm(force) * (to - from),
            }
        }
        moment_scale += force_scale * self.length;
        self.null
            .iter()
            .map(|direction| {
                let work: f64 = (0..12).map(|i| direction.vector[i] * equivalent[i]).sum();
                let scale: f64 = (0..12)
                    .map(|i| {
                        direction.vector[i].abs()
                            * if i % 6 < 3 { force_scale } else { moment_scale }
                    })
                    .sum();
                (work, scale)
            })
            .collect()
    }
}
