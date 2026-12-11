//! Composite rigid-body mass and reverse-elimination LDLᵀ.
//!
//! Rows are root-first. Each lower CSR row contains its exact ancestor chain
//! followed by its diagonal. An ancestor's row is a prefix of every descendant
//! row, so reverse elimination updates only entries already in the pattern.
//! Fixed links transmit inertia and contribute no coordinates. A free base adds
//! a six-coordinate prefix in `[omega_base, v_base, joint_rate]` order.

use super::{
    ArticulatedError, ArticulatedModel, ArticulatedWorkspace, Link, mat6_add, mat6_apply_twist,
    require_len, validate_mat6, validate_slice,
};
use fs_ga::Mat6;
use std::ops::Range;
use std::sync::{Arc, OnceLock};

/// Absolute pivot floor in the mass matrix's generalized coordinate units.
/// A non-finite or smaller pivot refuses factorization without regularization.
pub const MIN_PIVOT: f64 = 1.0e-15;

/// Coordinates included in the mass operator.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TreeBoundary {
    /// Only compact scalar joints, with the base motion prescribed.
    Prescribed,
    /// Six free base coordinates followed by compact scalar joints.
    FreeFloating,
}

/// Linear symbolic topology. CSR is compiled once per boundary on first use,
/// after the caller admits its entry count. Plain ABA stays linear in storage.
#[derive(Debug)]
pub(super) struct TreeTopology {
    joint_parent: Vec<Option<usize>>,
    joint_entries: Option<usize>,
    prescribed: OnceLock<Arc<TreeSparsityPattern>>,
    floating: OnceLock<Arc<TreeSparsityPattern>>,
}

impl PartialEq for TreeTopology {
    fn eq(&self, other: &Self) -> bool {
        self.joint_parent == other.joint_parent
    }
}

impl TreeTopology {
    pub(super) fn new(links: &[Link], dof_index: &[Option<usize>], dofs: usize) -> Self {
        let mut nearest_joint: Vec<Option<usize>> = Vec::with_capacity(links.len());
        let mut joint_parent = Vec::with_capacity(dofs);
        let mut depth = Vec::with_capacity(dofs);
        let mut joint_entries = Some(0usize);
        for (link, &dof) in links.iter().zip(dof_index) {
            let mut parent = link.parent().and_then(|parent| nearest_joint[parent]);
            let nv = link.joint().dof_count();
            if let Some(start) = dof {
                for local in 0..nv {
                    let count = parent.map_or(1, |parent| depth[parent] + 1);
                    depth.push(count);
                    joint_parent.push(parent);
                    joint_entries = joint_entries.and_then(|total| total.checked_add(count));
                    parent = Some(start + local);
                }
            }
            nearest_joint.push(parent);
        }
        Self {
            joint_parent,
            joint_entries,
            prescribed: OnceLock::new(),
            floating: OnceLock::new(),
        }
    }

    fn cache(&self, boundary: TreeBoundary) -> &OnceLock<Arc<TreeSparsityPattern>> {
        match boundary {
            TreeBoundary::Prescribed => &self.prescribed,
            TreeBoundary::FreeFloating => &self.floating,
        }
    }
}

impl ArticulatedModel {
    /// Return the model's shared lower CSR pattern within the caller's entry budget.
    ///
    /// Each entry uses one index in the shared pattern and one scalar in each
    /// separately allocated matrix or factor. Free-floating mode requires a
    /// fixed root. Repeated calls (including on clones) share the compiled pattern.
    pub fn tree_sparsity(
        &self,
        boundary: TreeBoundary,
        max_entries: usize,
    ) -> Result<Arc<TreeSparsityPattern>, ArticulatedError> {
        let topology = &self.topology;
        let required = match boundary {
            TreeBoundary::Prescribed => topology.joint_entries,
            TreeBoundary::FreeFloating => {
                self.free_floating_complexity()?;
                self.dof_count()
                    .checked_mul(6)
                    .and_then(|extra| extra.checked_add(21))
                    .and_then(|extra| topology.joint_entries?.checked_add(extra))
            }
        };
        let entry_bytes = size_of::<usize>().max(size_of::<f64>());
        let limit = max_entries.min(isize::MAX as usize / entry_bytes);
        let required = required.filter(|&entries| entries <= limit).ok_or(
            ArticulatedError::SparseEntryBudget {
                required: required.unwrap_or(usize::MAX),
                limit,
            },
        )?;
        Ok(Arc::clone(topology.cache(boundary).get_or_init(|| {
            Arc::new(TreeSparsityPattern::compile(
                boundary,
                &topology.joint_parent,
                required,
            ))
        })))
    }
}

/// Immutable lower-triangle CSR. Each row's diagonal is its last entry.
#[derive(Debug)]
pub struct TreeSparsityPattern {
    boundary: TreeBoundary,
    row_adr: Vec<usize>,
    row_nnz: Vec<usize>,
    col_ind: Vec<usize>,
}

impl TreeSparsityPattern {
    fn compile(boundary: TreeBoundary, joint_parent: &[Option<usize>], entries: usize) -> Self {
        let base = match boundary {
            TreeBoundary::Prescribed => 0,
            TreeBoundary::FreeFloating => 6,
        };
        let mut pattern = Self {
            boundary,
            row_adr: Vec::with_capacity(base + joint_parent.len()),
            row_nnz: Vec::with_capacity(base + joint_parent.len()),
            col_ind: Vec::with_capacity(entries),
        };
        for row in 0..base + joint_parent.len() {
            let start = pattern.col_ind.len();
            let parent = if row < base {
                row.checked_sub(1)
            } else {
                joint_parent[row - base]
                    .map(|parent| base + parent)
                    .or_else(|| base.checked_sub(1))
            };
            if let Some(parent) = parent {
                pattern.col_ind.extend_from_within(pattern.row(parent));
            }
            pattern.col_ind.push(row);
            pattern.row_adr.push(start);
            pattern.row_nnz.push(pattern.col_ind.len() - start);
            // Copying the immediate parent's full row establishes exact prefix
            // identity transitively. Check the positional invariant as well.
            assert!(
                pattern.col_ind[pattern.row(row)]
                    .iter()
                    .enumerate()
                    .all(|(p, &i)| pattern.row_nnz[i] == p + 1)
            );
        }
        assert_eq!(pattern.col_ind.len(), entries);
        pattern
    }

    /// Number of generalized coordinates.
    #[must_use]
    pub fn dof_count(&self) -> usize {
        self.row_adr.len()
    }

    /// CSR row addresses.
    #[must_use]
    pub fn row_adr(&self) -> &[usize] {
        &self.row_adr
    }

    /// CSR row lengths, including the diagonal.
    #[must_use]
    pub fn row_nnz(&self) -> &[usize] {
        &self.row_nnz
    }

    /// Lower-triangle column indices.
    #[must_use]
    pub fn col_ind(&self) -> &[usize] {
        &self.col_ind
    }

    fn row(&self, i: usize) -> Range<usize> {
        let start = self.row_adr[i];
        start..start + self.row_nnz[i]
    }
}

/// Symmetric mass stored in lower CSR over a compiled pattern.
pub struct TreeSparseMatrix {
    pattern: Arc<TreeSparsityPattern>,
    values: Vec<f64>,
}

impl TreeSparseMatrix {
    /// Allocate a zero matrix over the supplied pattern.
    #[must_use]
    pub fn new(pattern: &Arc<TreeSparsityPattern>) -> Self {
        Self {
            pattern: Arc::clone(pattern),
            values: vec![0.0; pattern.col_ind.len()],
        }
    }

    /// Borrow lower CSR values.
    #[must_use]
    pub fn values(&self) -> &[f64] {
        &self.values
    }

    /// Edit values for a caller-supplied symmetric operator with this same sparsity.
    pub fn values_mut(&mut self) -> &mut [f64] {
        &mut self.values
    }

    /// Read a symmetric mass entry. Structurally absent entries are zero.
    #[must_use]
    pub fn entry(&self, row: usize, column: usize) -> f64 {
        let (row, column) = (row.max(column), row.min(column));
        let span = self.pattern.row(row);
        self.pattern.col_ind[span.clone()]
            .binary_search(&column)
            .map_or(0.0, |i| self.values[span.start + i])
    }

    /// Multiply the full symmetric matrix by `input` into distinct storage.
    pub fn mul_vec_into(&self, input: &[f64], output: &mut [f64]) -> Result<(), ArticulatedError> {
        let pattern = &self.pattern;
        check_vectors(pattern.dof_count(), input, output)?;
        output.fill(0.0);
        for (i, &x_i) in input.iter().enumerate() {
            let row = pattern.row(i);
            let diag = row.end - 1;
            output[i] += self.values[diag] * x_i;
            for address in row.start..diag {
                let j = pattern.col_ind[address];
                let value = self.values[address];
                output[i] += value * input[j];
                output[j] += value * x_i;
            }
        }
        validate_slice(output, "tree_sparse.product")
    }

    /// Expand the symmetric packed tree-sparse matrix into a full row-major
    /// `nv × nv` dense buffer `dense_out` (MuJoCo `mj_fullM`). Zero allocations.
    pub fn full_m_into(&self, dense_out: &mut [f64]) -> Result<(), ArticulatedError> {
        let nv = self.pattern.dof_count();
        let expected = nv.checked_mul(nv).ok_or(ArticulatedError::SparseEntryBudget {
            required: usize::MAX,
            limit: isize::MAX as usize,
        })?;
        require_len("tree_sparse.full_m_out", dense_out.len(), expected)?;
        dense_out.fill(0.0);
        for i in 0..nv {
            let row = self.pattern.row(i);
            let diag = row.end - 1;
            dense_out[i * nv + i] = self.values[diag];
            for address in row.start..diag {
                let j = self.pattern.col_ind[address];
                let value = self.values[address];
                dense_out[i * nv + j] = value;
                dense_out[j * nv + i] = value;
            }
        }
        Ok(())
    }

    /// Accumulate `self += scale * other` for two matrices sharing an identical
    /// [`TreeSparsityPattern`] (MuJoCo `mj_addM`). Zero allocations.
    pub fn add_scaled_into(
        &mut self,
        other: &Self,
        scale: f64,
    ) -> Result<(), ArticulatedError> {
        if !scale.is_finite() {
            return Err(ArticulatedError::NonFinite {
                field: "tree_sparse.add_scaled.scale",
                index: 0,
            });
        }
        let same_pattern = Arc::ptr_eq(&self.pattern, &other.pattern)
            || (self.pattern.dof_count() == other.pattern.dof_count()
                && self.pattern.row_adr == other.pattern.row_adr
                && self.pattern.row_nnz == other.pattern.row_nnz
                && self.pattern.col_ind == other.pattern.col_ind);
        if !same_pattern {
            return Err(ArticulatedError::WorkspaceModelMismatch);
        }
        for (dst, &src) in self.values.iter_mut().zip(&other.values) {
            *dst += scale * src;
        }
        validate_slice(&self.values, "tree_sparse.add_scaled.values")
    }
}

/// Assemble the fixed- or free-base composite rigid-body mass at `position`,
/// skipping links belonging to sleeping trees when `tree_awake` is `Some`.
///
/// Because kinematic trees in a prescribed-base forest occupy disjoint diagonal
/// blocks of [`TreeSparseMatrix`], sleeping trees preserve their previously
/// stored entries untouched (`O(nlink_awake)` work). Under a free-floating root
/// (`TreeBoundary::FreeFloating`) or when all trees are awake, delegates to
/// [`crba_into`].
pub fn crba_into_masked(
    model: &ArticulatedModel,
    position: &[f64],
    tree_awake: Option<&[bool]>,
    workspace: &mut ArticulatedWorkspace,
    output: &mut TreeSparseMatrix,
) -> Result<(), ArticulatedError> {
    let Some(awake) = tree_awake else {
        return crba_into(model, position, workspace, output);
    };
    require_len("crba.tree_awake", awake.len(), model.tree_count())?;
    if output.pattern.boundary == TreeBoundary::FreeFloating || awake.iter().all(|&a| a) {
        return crba_into(model, position, workspace, output);
    }
    workspace.check_model(model)?;
    if !model
        .topology
        .cache(output.pattern.boundary)
        .get()
        .is_some_and(|pattern| Arc::ptr_eq(pattern, &output.pattern))
    {
        return Err(ArticulatedError::WorkspaceModelMismatch);
    }
    require_len("crba.position", position.len(), model.qpos_count())?;
    let (x_up, composite) = workspace.composite_scratch();
    for (i, link) in model.links().iter().enumerate() {
        let is_awake = model.tree_id(i).is_some_and(|tid| awake[tid]);
        if !is_awake {
            continue;
        }
        let transform = if link.joint().dof_count() <= 1 {
            let coordinate = model.qpos_adr(i).map_or(0.0, |adr| position[adr]);
            validate_slice(&[coordinate], "crba.position")?;
            link.parent_from_child_zero()
                .compose(link.joint().motion(coordinate)?)?
        } else {
            let q_slice = model.link_qpos(i, position);
            validate_slice(q_slice, "crba.position")?;
            let (joint_motion, _) = link.joint().eval_pose_and_subspace(i, q_slice)?;
            link.parent_from_child_zero().compose(joint_motion)?
        };
        x_up[i] = transform.inverse()?.adjoint();
        composite[i] = link.inertia().matrix()?;
    }
    let pattern = &output.pattern;
    for i in (0..model.link_count()).rev() {
        let is_awake = model.tree_id(i).is_some_and(|tid| awake[tid]);
        if !is_awake {
            continue;
        }
        let link = &model.links()[i];
        if let Some(dof) = model.dof_index(i) {
            if link.joint().is_scalar() {
                let subspace = link.joint().motion_subspace();
                let mut force = mat6_apply_twist(&composite[i], subspace);
                let row = pattern.row(dof);
                let mut address = row.end - 1;
                let mut diag = force.pairing(subspace);
                let armature = link.joint().effective_armature();
                if armature > 0.0 {
                    diag += armature;
                }
                output.values[address] = diag;
                let mut current = i;
                while let Some(parent) = model.links()[current].parent() {
                    force = x_up[current].transpose().apply_wrench(force);
                    let parent_joint = model.links()[parent].joint();
                    if parent_joint.is_scalar() {
                        address -= 1;
                        output.values[address] = force.pairing(parent_joint.motion_subspace());
                    } else if parent_joint.dof_count() > 1 {
                        let parent_sub = parent_joint
                            .subspace_at(parent, model.link_qpos(parent, position))?;
                        for kp in (0..parent_sub.nv).rev() {
                            address -= 1;
                            output.values[address] = force.pairing(parent_sub.cols[kp]);
                        }
                    }
                    current = parent;
                }
            } else {
                let subspace = link.joint().subspace_at(i, model.link_qpos(i, position))?;
                let armature = link.joint().effective_armature();
                for k in 0..subspace.nv {
                    let row = pattern.row(dof + k);
                    let mut force = mat6_apply_twist(&composite[i], subspace.cols[k]);
                    let mut address = row.end;
                    for k2 in (0..=k).rev() {
                        address -= 1;
                        let mut entry = force.pairing(subspace.cols[k2]);
                        if k2 == k && armature > 0.0 {
                            entry += armature;
                        }
                        output.values[address] = entry;
                    }
                    let mut current = i;
                    while let Some(parent) = model.links()[current].parent() {
                        force = x_up[current].transpose().apply_wrench(force);
                        let parent_joint = model.links()[parent].joint();
                        if parent_joint.is_scalar() {
                            address -= 1;
                            output.values[address] = force.pairing(parent_joint.motion_subspace());
                        } else if parent_joint.dof_count() > 1 {
                            let parent_sub = parent_joint
                                .subspace_at(parent, model.link_qpos(parent, position))?;
                            for kp in (0..parent_sub.nv).rev() {
                                address -= 1;
                                output.values[address] = force.pairing(parent_sub.cols[kp]);
                            }
                        }
                        current = parent;
                    }
                }
            }
            for k in 0..link.joint().dof_count() {
                let row = pattern.row(dof + k);
                validate_slice(&output.values[row], "generalized.mass")?;
            }
        }
        if let Some(parent) = link.parent() {
            let transformed = x_up[i].transpose().compose(composite[i]).compose(x_up[i]);
            validate_mat6(&transformed, "generalized.composite_inertia")?;
            composite[parent] = mat6_add(&composite[parent], &transformed);
            validate_mat6(&composite[parent], "generalized.composite_sum")?;
        }
    }
    Ok(())
}

/// Assemble the fixed- or free-base composite rigid-body mass at `position`.
///
/// The destination may be reused after failure, but its entries are only
/// published as a mass matrix on success. Position limits apply.
pub fn crba_into(
    model: &ArticulatedModel,
    position: &[f64],
    workspace: &mut ArticulatedWorkspace,
    output: &mut TreeSparseMatrix,
) -> Result<(), ArticulatedError> {
    workspace.check_model(model)?;
    if !model
        .topology
        .cache(output.pattern.boundary)
        .get()
        .is_some_and(|pattern| Arc::ptr_eq(pattern, &output.pattern))
    {
        return Err(ArticulatedError::WorkspaceModelMismatch);
    }
    model.validate_configuration(position)?;
    let (x_up, composite) = workspace.composite_scratch();
    for (i, link) in model.links().iter().enumerate() {
        let transform = if link.joint().dof_count() <= 1 {
            let coordinate = model.qpos_adr(i).map_or(0.0, |adr| position[adr]);
            link.parent_from_child_zero()
                .compose(link.joint().motion(coordinate)?)?
        } else {
            let (joint_motion, _) = link
                .joint()
                .eval_pose_and_subspace(i, model.link_qpos(i, position))?;
            link.parent_from_child_zero().compose(joint_motion)?
        };
        x_up[i] = transform.inverse()?.adjoint();
        composite[i] = link.inertia().matrix()?;
    }
    crba_from_transforms(model, position, x_up, composite, output, || Ok(()))
}

pub(super) fn crba_from_transforms<E: From<ArticulatedError>>(
    model: &ArticulatedModel,
    position: &[f64],
    x_up: &[Mat6],
    composite: &mut [Mat6],
    output: &mut TreeSparseMatrix,
    mut poll: impl FnMut() -> Result<(), E>,
) -> Result<(), E> {
    let pattern = &output.pattern;
    let base = match pattern.boundary {
        TreeBoundary::Prescribed => 0,
        TreeBoundary::FreeFloating => 6,
    };
    for i in (0..model.link_count()).rev() {
        if i % 64 == 0 {
            poll()?;
        }
        let link = &model.links()[i];
        if let Some(dof) = model.dof_index(i) {
            if link.joint().is_scalar() {
                let row = pattern.row(base + dof);
                let subspace = link.joint().motion_subspace();
                let mut force = mat6_apply_twist(&composite[i], subspace);
                let mut address = row.end - 1;
                let armature = link.joint().effective_armature();
                let diag = force.pairing(subspace);
                output.values[address] = if armature > 0.0 {
                    diag + armature
                } else {
                    diag
                };
                let mut current = i;
                while let Some(parent) = model.links()[current].parent() {
                    force = x_up[current].transpose().apply_wrench(force);
                    let parent_joint = model.links()[parent].joint();
                    if parent_joint.is_scalar() {
                        address -= 1;
                        output.values[address] = force.pairing(parent_joint.motion_subspace());
                    } else if parent_joint.dof_count() > 1 {
                        let parent_sub = parent_joint
                            .subspace_at(parent, model.link_qpos(parent, position))
                            .map_err(E::from)?;
                        for kp in (0..parent_sub.nv).rev() {
                            address -= 1;
                            output.values[address] = force.pairing(parent_sub.cols[kp]);
                        }
                    }
                    current = parent;
                }
                if base != 0 {
                    let base_force = x_up[current].transpose().apply_wrench(force);
                    output.values[row.start..row.start + base]
                        .copy_from_slice(&base_force.to_array());
                }
            } else {
                let subspace = link
                    .joint()
                    .subspace_at(i, model.link_qpos(i, position))
                    .map_err(E::from)?;
                let armature = link.joint().effective_armature();
                for k in 0..subspace.nv {
                    let row = pattern.row(base + dof + k);
                    let mut force = mat6_apply_twist(&composite[i], subspace.cols[k]);
                    let mut address = row.end;
                    for k2 in (0..=k).rev() {
                        address -= 1;
                        let mut entry = force.pairing(subspace.cols[k2]);
                        if k2 == k && armature > 0.0 {
                            entry += armature;
                        }
                        output.values[address] = entry;
                    }
                    let mut current = i;
                    while let Some(parent) = model.links()[current].parent() {
                        force = x_up[current].transpose().apply_wrench(force);
                        let parent_joint = model.links()[parent].joint();
                        if parent_joint.is_scalar() {
                            address -= 1;
                            output.values[address] = force.pairing(parent_joint.motion_subspace());
                        } else if parent_joint.dof_count() > 1 {
                            let parent_sub = parent_joint
                                .subspace_at(parent, model.link_qpos(parent, position))
                                .map_err(E::from)?;
                            for kp in (0..parent_sub.nv).rev() {
                                address -= 1;
                                output.values[address] = force.pairing(parent_sub.cols[kp]);
                            }
                        }
                        current = parent;
                    }
                    if base != 0 {
                        let base_force = x_up[current].transpose().apply_wrench(force);
                        output.values[row.start..row.start + base]
                            .copy_from_slice(&base_force.to_array());
                    }
                }
            }
        }
        if let Some(parent) = link.parent() {
            let transformed = x_up[i].transpose().compose(composite[i]).compose(x_up[i]);
            validate_mat6(&transformed, "generalized.composite_inertia")?;
            composite[parent] = mat6_add(&composite[parent], &transformed);
            validate_mat6(&composite[parent], "generalized.composite_sum")?;
        } else if base != 0 {
            let transformed = x_up[i].transpose().compose(composite[i]).compose(x_up[i]);
            validate_mat6(&transformed, "generalized.composite_inertia")?;
            for row in 0..base {
                for (column, address) in pattern.row(row).enumerate() {
                    output.values[address] = 0.5 * transformed.m[6 * row + column]
                        + 0.5 * transformed.m[6 * column + row];
                }
            }
        }
    }
    validate_slice(&output.values, "generalized.mass")?;
    Ok(())
}

/// Reusable numeric factor of a tree-sparse mass matrix, `M = Lᵀ D L`.
///
/// The strict lower entries store the unit-lower factor `L`. Each diagonal
/// slot stores the corresponding pivot of `D`. Failed factorizations invalidate
/// the previous factor.
pub struct TreeSparseFactor {
    pattern: Arc<TreeSparsityPattern>,
    values: Vec<f64>,
    diag_inv: Vec<f64>,
    diag_inv_sqrt: Vec<f64>,
    factored: bool,
}

impl TreeSparseFactor {
    /// Allocate numeric storage over the supplied immutable CSR pattern.
    #[must_use]
    pub fn new(pattern: &Arc<TreeSparsityPattern>) -> Self {
        Self {
            pattern: Arc::clone(pattern),
            values: vec![0.0; pattern.col_ind.len()],
            diag_inv: vec![0.0; pattern.dof_count()],
            diag_inv_sqrt: vec![0.0; pattern.dof_count()],
            factored: false,
        }
    }

    /// Factor `mass` from the last coordinate to the first without allocating.
    pub fn factor_into(&mut self, mass: &TreeSparseMatrix) -> Result<(), ArticulatedError> {
        self.factor_into_with_ops(mass, fs_simd::wide4::wide4_ops())
    }

    /// Factor `mass` using an explicit deterministic FMA-off 4-wide SIMD
    /// [`fs_simd::wide4::Wide4Ops`] table without allocating.
    ///
    /// Passing [`fs_simd::wide4::scalar_wide4_ops`] produces bit-for-bit
    /// identical `L^T D L` values, inverse pivots, and square-root pivots to
    /// [`fs_simd::wide4::wide4_ops`] across all supported architectures.
    pub fn factor_into_with_ops(
        &mut self,
        mass: &TreeSparseMatrix,
        ops: &fs_simd::wide4::Wide4Ops,
    ) -> Result<(), ArticulatedError> {
        self.factored = false;
        if !Arc::ptr_eq(&self.pattern, &mass.pattern) {
            return Err(ArticulatedError::WorkspaceModelMismatch);
        }
        self.values.copy_from_slice(&mass.values);
        let pattern = &self.pattern;
        let mut remaining = pattern.dof_count();
        while remaining > 0 {
            let k = remaining - 1;
            let row = pattern.row(k);
            let off = row.len() - 1;
            if off == 0 {
                // Consecutive diagonal rows are contiguous in CSR and touch no
                // ancestor blocks. Validate pivots descending (preserving the
                // highest failing DOF on singularity) and invert 4-wide.
                let run_end = remaining;
                while remaining > 0 && pattern.row_nnz[remaining - 1] == 1 {
                    remaining -= 1;
                    let pivot = self.values[pattern.row_adr[remaining]];
                    if !pivot.is_finite() || pivot < MIN_PIVOT {
                        return Err(ArticulatedError::SingularInertia {
                            dof: remaining,
                            pivot,
                        });
                    }
                }
                let run_len = run_end - remaining;
                let first_adr = pattern.row_adr[remaining];
                if run_len >= 4 && pattern.row_adr[run_end - 1] == first_adr + run_len - 1 {
                    (ops.batch_recip_f64)(
                        &self.values[first_adr..first_adr + run_len],
                        &mut self.diag_inv[remaining..run_end],
                    );
                } else {
                    for r in remaining..run_end {
                        self.diag_inv[r] = 1.0 / self.values[pattern.row_adr[r]];
                    }
                }
                continue;
            }
            let inv = inverse_pivot(k, self.values[row.end - 1])?;
            self.diag_inv[k] = inv;
            if off >= 5 && pattern.col_ind[row.end - 2] == k - 1 {
                // Fuse only an actual immediate parent with its child. The
                // compile-time prefix invariant establishes all shared columns.
                self.diag_inv[k - 1] =
                    eliminate_chain_pair(pattern, k, &mut self.values, inv, ops)?;
                remaining -= 2;
            } else {
                eliminate_row(pattern, row, &mut self.values, inv, ops);
                remaining -= 1;
            }
        }
        validate_slice(&self.values, "tree_sparse.factor")?;
        (ops.batch_sqrt_f64)(&self.diag_inv, &mut self.diag_inv_sqrt);
        self.factored = true;
        Ok(())
    }

    /// Factor only awake tree rows (`dof_awake[k] == true`) from the last
    /// coordinate to the first without allocating.
    ///
    /// Caller must ensure `dof_awake` is constant across each connected tree in
    /// `self.pattern` (true whenever built from per-tree sleep flags on a
    /// prescribed-base forest). Sleeping rows leave their inverse pivots set to
    /// `0.0` and skip all elimination and `sqrt` work (`O(nv_awake)`).
    pub fn factor_into_masked(
        &mut self,
        mass: &TreeSparseMatrix,
        dof_awake: &[bool],
    ) -> Result<(), ArticulatedError> {
        let nv = self.pattern.dof_count();
        require_len("tree_sparse.dof_awake", dof_awake.len(), nv)?;
        if dof_awake.iter().all(|&a| a) {
            return self.factor_into(mass);
        }
        self.factored = false;
        if !Arc::ptr_eq(&self.pattern, &mass.pattern) {
            return Err(ArticulatedError::WorkspaceModelMismatch);
        }
        let ops = fs_simd::wide4::wide4_ops();
        let pattern = &self.pattern;
        for (k, &awake) in dof_awake.iter().enumerate() {
            if awake {
                let row = pattern.row(k);
                self.values[row.clone()].copy_from_slice(&mass.values[row]);
            } else {
                self.diag_inv[k] = 0.0;
                self.diag_inv_sqrt[k] = 0.0;
            }
        }
        for k in (0..nv).rev() {
            if !dof_awake[k] {
                continue;
            }
            let row = pattern.row(k);
            let inv = inverse_pivot(k, self.values[row.end - 1])?;
            self.diag_inv[k] = inv;
            self.diag_inv_sqrt[k] = fs_math::det::sqrt(inv);
            if row.len() > 1 {
                eliminate_row(pattern, row.clone(), &mut self.values, inv, ops);
            }
            validate_slice(&self.values[row], "tree_sparse.factor")?;
        }
        self.factored = true;
        Ok(())
    }

    /// Solve `M x = rhs` across awake rows (`dof_awake[i] == true`), setting
    /// sleeping entries `output[i] = 0.0` without touching sleeping CSR rows.
    pub fn solve_into_masked(
        &self,
        rhs: &[f64],
        dof_awake: &[bool],
        output: &mut [f64],
    ) -> Result<(), ArticulatedError> {
        let nv = self.pattern.dof_count();
        require_len("tree_sparse.dof_awake", dof_awake.len(), nv)?;
        if dof_awake.iter().all(|&a| a) {
            return self.solve_into(rhs, output);
        }
        self.require_factor()?;
        require_len("tree_sparse.input", rhs.len(), nv)?;
        require_len("tree_sparse.output", output.len(), nv)?;
        for i in 0..nv {
            if dof_awake[i] {
                let v = rhs[i];
                validate_slice(&[v], "tree_sparse.input")?;
                output[i] = v;
            } else {
                output[i] = 0.0;
            }
        }
        for i in (0..nv).rev() {
            if !dof_awake[i] {
                continue;
            }
            let row = self.pattern.row(i);
            let x_i = output[i];
            let cols = &self.pattern.col_ind[row.start..row.end - 1];
            let vals = &self.values[row.start..row.end - 1];
            for (&col, &val) in cols.iter().zip(vals.iter()) {
                output[col] -= val * x_i;
            }
        }
        for i in 0..nv {
            if dof_awake[i] {
                output[i] *= self.diag_inv[i];
            }
        }
        for i in 0..nv {
            if !dof_awake[i] {
                continue;
            }
            let row = self.pattern.row(i);
            let mut x_i = output[i];
            let cols = &self.pattern.col_ind[row.start..row.end - 1];
            let vals = &self.values[row.start..row.end - 1];
            for (&col, &val) in cols.iter().zip(vals.iter()) {
                x_i -= val * output[col];
            }
            validate_slice(&[x_i], "tree_sparse.solution")?;
            output[i] = x_i;
        }
        Ok(())
    }

    /// Borrow lower CSR with strict-lower `L` entries and diagonal `D` pivots.
    pub fn ldlt_values(&self) -> Result<&[f64], ArticulatedError> {
        self.require_factor()?;
        Ok(&self.values)
    }

    /// Solve `M x = rhs` into preallocated output.
    pub fn solve_into(&self, rhs: &[f64], output: &mut [f64]) -> Result<(), ArticulatedError> {
        self.require_factor()?;
        check_vectors(self.pattern.dof_count(), rhs, output)?;
        output.copy_from_slice(rhs);
        self.solve_in_place_unchecked(output)
    }

    /// Overwrite an existing right-hand side with the solution of `M x = rhs`.
    pub fn solve_in_place(&self, rhs: &mut [f64]) -> Result<(), ArticulatedError> {
        self.require_factor()?;
        require_len("tree_sparse.rhs", rhs.len(), self.pattern.dof_count())?;
        validate_slice(rhs, "tree_sparse.rhs")?;
        self.solve_in_place_unchecked(rhs)
    }

    /// Apply `D⁻¹/² L⁻ᵀ` to a column vector. Dot products of the resulting
    /// columns give the corresponding bilinear forms of `M⁻¹`.
    pub fn solve_half_into(&self, rhs: &[f64], output: &mut [f64]) -> Result<(), ArticulatedError> {
        self.require_factor()?;
        check_vectors(self.pattern.dof_count(), rhs, output)?;
        output.copy_from_slice(rhs);
        self.backward(output);
        for (x, scale) in output.iter_mut().zip(&self.diag_inv_sqrt) {
            *x *= scale;
        }
        validate_slice(output, "tree_sparse.half_solution")
    }

    /// Borrow the compiled [`TreeSparsityPattern`] bound to this factorization.
    #[must_use]
    pub fn pattern(&self) -> &TreeSparsityPattern {
        &self.pattern
    }

    fn require_factor(&self) -> Result<(), ArticulatedError> {
        if self.factored {
            Ok(())
        } else {
            Err(ArticulatedError::UnfactoredInertia)
        }
    }

    fn backward(&self, x: &mut [f64]) {
        // Without a −0 in `x`, a zero `x_i` changes nothing: each `value · x_i` is ±0 (a factor's
        // values are finite), and subtracting ±0 leaves a nonzero entry, and a +0 one, as it is.
        // Nor can an update make a −0 (a difference rounds to −0 only as −0 − (+0)), so that holds
        // throughout, and the rows a sparse right-hand side (a constraint row's Jacobian) leaves at
        // zero are skipped.
        let skip_zero_rows = !x.iter().any(|v| v.to_bits() == (-0.0_f64).to_bits());
        for i in (0..x.len()).rev() {
            let row = self.pattern.row(i);
            let x_i = x[i];
            if skip_zero_rows && x_i == 0.0 {
                continue;
            }
            let cols = &self.pattern.col_ind[row.start..row.end - 1];
            let vals = &self.values[row.start..row.end - 1];
            for (&col, &val) in cols.iter().zip(vals.iter()) {
                x[col] -= val * x_i;
            }
        }
    }

    fn solve_in_place_unchecked(&self, x: &mut [f64]) -> Result<(), ArticulatedError> {
        self.backward(x);
        for (value, scale) in x.iter_mut().zip(&self.diag_inv) {
            *value *= scale;
        }
        for i in 0..x.len() {
            let row = self.pattern.row(i);
            let mut x_i = x[i];
            let cols = &self.pattern.col_ind[row.start..row.end - 1];
            let vals = &self.values[row.start..row.end - 1];
            for (&col, &val) in cols.iter().zip(vals.iter()) {
                x_i -= val * x[col];
            }
            x[i] = x_i;
        }
        validate_slice(x, "tree_sparse.solution")
    }
}

fn check_vectors(n: usize, input: &[f64], output: &[f64]) -> Result<(), ArticulatedError> {
    require_len("tree_sparse.input", input.len(), n)?;
    require_len("tree_sparse.output", output.len(), n)?;
    validate_slice(input, "tree_sparse.input")
}

fn inverse_pivot(dof: usize, pivot: f64) -> Result<f64, ArticulatedError> {
    if !pivot.is_finite() || pivot < MIN_PIVOT {
        Err(ArticulatedError::SingularInertia { dof, pivot })
    } else {
        Ok(pivot.recip())
    }
}

fn eliminate_row(
    pattern: &TreeSparsityPattern,
    row: Range<usize>,
    values: &mut [f64],
    inv: f64,
    ops: &fs_simd::wide4::Wide4Ops,
) {
    let off = row.len() - 1;
    let (ancestors, source) = values.split_at_mut(row.start);
    let columns = &pattern.col_ind[row.start..row.end - 1];
    // Descend so source[..p+1] is still the original Schur row at each update.
    match off {
        1 => eliminate_prefix::<1>(ancestors, source, pattern.row_adr[columns[0]], inv),
        2 => {
            eliminate_prefix::<2>(ancestors, source, pattern.row_adr[columns[1]], inv);
            eliminate_prefix::<1>(ancestors, source, pattern.row_adr[columns[0]], inv);
        }
        3 => {
            eliminate_prefix::<3>(ancestors, source, pattern.row_adr[columns[2]], inv);
            eliminate_prefix::<2>(ancestors, source, pattern.row_adr[columns[1]], inv);
            eliminate_prefix::<1>(ancestors, source, pattern.row_adr[columns[0]], inv);
        }
        _ => {
            let sub_scaled = ops.sub_scaled_f64;
            for (p, &ancestor) in columns.iter().enumerate().rev() {
                let start = pattern.row_adr[ancestor];
                let l = source[p] * inv;
                let len = p + 1;
                if len >= 4 {
                    sub_scaled(&mut ancestors[start..start + len], &source[..len], l);
                } else {
                    subtract_scaled(&mut ancestors[start..start + len], &source[..len], l);
                }
                source[p] = l;
            }
        }
    }
}

fn eliminate_prefix<const N: usize>(
    ancestors: &mut [f64],
    source: &mut [f64],
    start: usize,
    inv: f64,
) {
    let l = source[N - 1] * inv;
    subtract_scaled(&mut ancestors[start..start + N], &source[..N], l);
    source[N - 1] = l;
}

fn subtract_scaled(target: &mut [f64], source: &[f64], scale: f64) {
    for (entry, &value) in target.iter_mut().zip(source) {
        *entry -= value * scale;
    }
}

fn eliminate_chain_pair(
    pattern: &TreeSparsityPattern,
    child_index: usize,
    values: &mut [f64],
    child_inv: f64,
    ops: &fs_simd::wide4::Wide4Ops,
) -> Result<f64, ArticulatedError> {
    let child_row = pattern.row(child_index);
    let parent_index = child_index - 1;
    let parent_row = pattern.row(parent_index);
    let (ancestors, pair) = values.split_at_mut(parent_row.start);
    let (parent, child) = pair.split_at_mut(parent_row.len());
    let parent_diag = parent.len() - 1;
    let child_to_parent = child[parent_diag] * child_inv;
    (ops.sub_scaled_f64)(parent, &child[..parent.len()], child_to_parent);
    child[parent_diag] = child_to_parent;
    let parent_inv = inverse_pivot(parent_index, parent[parent_diag])?;

    let columns = &pattern.col_ind[child_row.start..child_row.start + parent_diag];
    let sub_pair = ops.sub_scaled_pair_f64;
    for (p, &ancestor) in columns.iter().enumerate().rev() {
        let start = pattern.row_adr[ancestor];
        let l_child = child[p] * child_inv;
        let l_parent = parent[p] * parent_inv;
        let len = p + 1;
        if len >= 4 {
            sub_pair(
                &mut ancestors[start..start + len],
                &child[..len],
                l_child,
                &parent[..len],
                l_parent,
            );
        } else {
            for q in 0..len {
                let entry = &mut ancestors[start + q];
                *entry = (*entry - child[q] * l_child) - parent[q] * l_parent;
            }
        }
        child[p] = l_child;
        parent[p] = l_parent;
    }
    Ok(parent_inv)
}

/// Immutable full unsymmetric CSR pattern `S ∪ Sᵀ` compiled from a lower-triangle
/// [`TreeSparsityPattern`].
///
/// Every row `i` holds its strict ancestors (`col < i`), its diagonal (`col == i`),
/// and its strict descendants (`col > i`), all in strictly ascending column order.
/// Eliminating in reverse tree order (`i = n - 1` down to `0`) produces the exact
/// factorization `A = (U + I) * L` with **zero fill-in** (MuJoCo `mju_factorLUSparse`),
/// enabling O(nnz) full unsymmetric implicit solves `(M - h * qDeriv) * a = f`.
#[derive(Debug)]
pub struct TreeUnsymSparsityPattern {
    lower_pattern: Arc<TreeSparsityPattern>,
    row_adr: Vec<usize>,
    row_nnz: Vec<usize>,
    col_ind: Vec<usize>,
    diag_pos: Vec<usize>,
    // CSC index of strict upper-triangle entries: for each column `i`, the ascending
    // list of ancestor rows `j < i` where `(j, i)` is in the pattern.
    upper_col_adr: Vec<usize>,
    upper_col_len: Vec<usize>,
    upper_rows: Vec<usize>,
    // Direct scatter maps from `lower_pattern` value slots into unsymmetric value slots.
    lower_to_unsym_lo: Vec<usize>,
    lower_to_unsym_hi: Vec<usize>,
}

impl TreeUnsymSparsityPattern {
    /// Compile the symmetric-sparsity unsymmetric pattern `S ∪ Sᵀ` from a lower
    /// tree pattern in `O(nnz)` time.
    #[must_use]
    pub fn from_lower(lower_pattern: &Arc<TreeSparsityPattern>) -> Arc<Self> {
        let n = lower_pattern.dof_count();
        let lower_nnz = lower_pattern.col_ind.len();

        // Count strict upper entries per row (= number of descendants whose lower row contains `j`).
        let mut upper_count = vec![0usize; n];
        for i in 0..n {
            let row = lower_pattern.row(i);
            for &j in &lower_pattern.col_ind[row.start..row.end - 1] {
                upper_count[j] += 1;
            }
        }

        let mut row_adr = Vec::with_capacity(n);
        let mut row_nnz = Vec::with_capacity(n);
        let mut diag_pos = Vec::with_capacity(n);
        let mut total_nnz = 0usize;
        for i in 0..n {
            let lower_len = lower_pattern.row_nnz[i];
            let nnz = lower_len + upper_count[i];
            row_adr.push(total_nnz);
            row_nnz.push(nnz);
            diag_pos.push(total_nnz + lower_len - 1);
            total_nnz += nnz;
        }

        let mut col_ind = vec![0usize; total_nnz];
        let mut lower_to_unsym_lo = vec![0usize; lower_nnz];
        let mut lower_to_unsym_hi = vec![0usize; lower_nnz];
        let mut upper_cursor: Vec<usize> = diag_pos.iter().map(|&d| d + 1).collect();

        // Build CSC for strict upper entries: column `i` receives all strict lower
        // entries `j < i` of row `i` in ascending order.
        let mut upper_col_adr = Vec::with_capacity(n);
        let mut upper_col_len = Vec::with_capacity(n);
        let mut upper_rows = Vec::with_capacity(lower_nnz.saturating_sub(n));

        for i in 0..n {
            let lower_row = lower_pattern.row(i);
            let dst_base = row_adr[i];
            let off_count = lower_row.len() - 1;
            upper_col_adr.push(upper_rows.len());
            upper_col_len.push(off_count);

            for (offset, lower_slot) in lower_row.enumerate() {
                let col = lower_pattern.col_ind[lower_slot];
                let lo_dst = dst_base + offset;
                col_ind[lo_dst] = col;
                lower_to_unsym_lo[lower_slot] = lo_dst;
                if col < i {
                    let hi_dst = upper_cursor[col];
                    upper_cursor[col] = hi_dst + 1;
                    col_ind[hi_dst] = i;
                    lower_to_unsym_hi[lower_slot] = hi_dst;
                    upper_rows.push(col);
                } else {
                    // Diagonal entry maps identically to itself.
                    lower_to_unsym_hi[lower_slot] = lo_dst;
                }
            }
        }

        Arc::new(Self {
            lower_pattern: Arc::clone(lower_pattern),
            row_adr,
            row_nnz,
            col_ind,
            diag_pos,
            upper_col_adr,
            upper_col_len,
            upper_rows,
            lower_to_unsym_lo,
            lower_to_unsym_hi,
        })
    }

    /// Number of generalized coordinates.
    #[must_use]
    pub fn dof_count(&self) -> usize {
        self.row_adr.len()
    }

    /// Total structural nonzero count across lower, diagonal, and upper entries.
    #[must_use]
    pub fn nnz(&self) -> usize {
        self.col_ind.len()
    }

    /// Underlying lower-triangle tree sparsity pattern.
    #[must_use]
    pub fn lower_pattern(&self) -> &Arc<TreeSparsityPattern> {
        &self.lower_pattern
    }

    /// CSR row start addresses (length `n`).
    #[must_use]
    pub fn row_adr(&self) -> &[usize] {
        &self.row_adr
    }

    /// CSR row nonzero counts (length `n`).
    #[must_use]
    pub fn row_nnz(&self) -> &[usize] {
        &self.row_nnz
    }

    /// Sorted column indices across all rows (length `nnz`).
    #[must_use]
    pub fn col_ind(&self) -> &[usize] {
        &self.col_ind
    }

    /// Flat index of diagonal entry `(i, i)` for every row `i`.
    #[must_use]
    pub fn diag_pos(&self) -> &[usize] {
        &self.diag_pos
    }

    /// Locate the flat CSR value slot for `(row, col)`, or `None` if absent.
    #[must_use]
    pub fn find_slot(&self, row: usize, col: usize) -> Option<usize> {
        if row >= self.row_adr.len() || col >= self.row_adr.len() {
            return None;
        }
        let start = self.row_adr[row];
        let end = start + self.row_nnz[row];
        self.col_ind[start..end]
            .binary_search(&col)
            .ok()
            .map(|offset| start + offset)
    }

    fn row(&self, i: usize) -> Range<usize> {
        let start = self.row_adr[i];
        start..start + self.row_nnz[i]
    }
}

/// Unsymmetric tree-sparse matrix `A` stored in full row-major CSR over a
/// compiled [`TreeUnsymSparsityPattern`] (e.g. `A = M - h * qDeriv`).
pub struct TreeUnsymMatrix {
    pattern: Arc<TreeUnsymSparsityPattern>,
    values: Vec<f64>,
}

impl TreeUnsymMatrix {
    /// Allocate a zero unsymmetric matrix over `pattern`.
    #[must_use]
    pub fn new(pattern: &Arc<TreeUnsymSparsityPattern>) -> Self {
        Self {
            pattern: Arc::clone(pattern),
            values: vec![0.0; pattern.col_ind.len()],
        }
    }

    /// Borrow the compiled unsymmetric sparsity pattern.
    #[must_use]
    pub fn pattern(&self) -> &Arc<TreeUnsymSparsityPattern> {
        &self.pattern
    }

    /// Borrow all CSR values.
    #[must_use]
    pub fn values(&self) -> &[f64] {
        &self.values
    }

    /// Mutably borrow all CSR values.
    pub fn values_mut(&mut self) -> &mut [f64] {
        &mut self.values
    }

    /// Zero all entries without allocating.
    pub fn zero(&mut self) {
        self.values.fill(0.0);
    }

    /// Read entry `(row, col)`. Structurally absent entries are zero.
    #[must_use]
    pub fn entry(&self, row: usize, col: usize) -> f64 {
        self.pattern
            .find_slot(row, col)
            .map_or(0.0, |slot| self.values[slot])
    }

    /// Accumulate `delta` into structural entry `(row, col)`.
    ///
    /// # Errors
    /// Refuses non-finite `delta` or any `(row, col)` outside the compiled pattern.
    pub fn add_entry(
        &mut self,
        row: usize,
        col: usize,
        delta: f64,
    ) -> Result<(), ArticulatedError> {
        if !delta.is_finite() {
            return Err(ArticulatedError::NonFinite {
                field: "tree_sparse.unsym_delta",
                index: row,
            });
        }
        let Some(slot) = self.pattern.find_slot(row, col) else {
            return Err(ArticulatedError::WorkspaceModelMismatch);
        };
        self.values[slot] += delta;
        Ok(())
    }

    /// Populate this unsymmetric matrix from a symmetric lower-CSR [`TreeSparseMatrix`]
    /// over the matching lower pattern in `O(nnz)` time without allocating.
    ///
    /// # Errors
    /// Refuses pattern mismatch or non-finite entries in `mass`.
    pub fn set_from_symmetric(&mut self, mass: &TreeSparseMatrix) -> Result<(), ArticulatedError> {
        if !Arc::ptr_eq(&self.pattern.lower_pattern, &mass.pattern) {
            return Err(ArticulatedError::WorkspaceModelMismatch);
        }
        validate_slice(&mass.values, "tree_sparse.mass")?;
        for (slot, &val) in mass.values.iter().enumerate() {
            self.values[self.pattern.lower_to_unsym_lo[slot]] = val;
            self.values[self.pattern.lower_to_unsym_hi[slot]] = val;
        }
        Ok(())
    }

    /// Accumulate `scale * B` from any sorted row-major CSR matrix `B` whose nonzero
    /// sparsity is a subset of `self.pattern` (for example `-h * qDeriv` from
    /// [`crate::articulated::derivatives::VelocityJacobianMatrix`]), in `O(nnz)` with
    /// zero heap allocations.
    ///
    /// # Errors
    /// Refuses dimension mismatches, non-finite inputs, or any nonzero entry of `B`
    /// that falls outside `self.pattern`.
    pub fn add_scaled_csr(
        &mut self,
        scale: f64,
        row_adr: &[usize],
        row_nnz: &[usize],
        col_ind: &[usize],
        values: &[f64],
    ) -> Result<(), ArticulatedError> {
        if !scale.is_finite() {
            return Err(ArticulatedError::NonFinite {
                field: "tree_sparse.csr_scale",
                index: 0,
            });
        }
        let n = self.pattern.dof_count();
        require_len("tree_sparse.csr_row_adr", row_adr.len(), n)?;
        require_len("tree_sparse.csr_row_nnz", row_nnz.len(), n)?;
        require_len("tree_sparse.csr_values", values.len(), col_ind.len())?;
        validate_slice(values, "tree_sparse.csr_values")?;

        for row in 0..n {
            let src_start = row_adr[row];
            let src_end = src_start
                .checked_add(row_nnz[row])
                .filter(|&end| end <= col_ind.len())
                .ok_or(ArticulatedError::WorkspaceModelMismatch)?;
            let dst_range = self.pattern.row(row);
            let mut dst = dst_range.start;
            let dst_end = dst_range.end;

            for src in src_start..src_end {
                let col = col_ind[src];
                while dst < dst_end && self.pattern.col_ind[dst] < col {
                    dst += 1;
                }
                if dst < dst_end && self.pattern.col_ind[dst] == col {
                    self.values[dst] += scale * values[src];
                    dst += 1;
                } else if values[src] != 0.0 {
                    return Err(ArticulatedError::WorkspaceModelMismatch);
                }
            }
        }
        validate_slice(&self.values, "tree_sparse.unsym_matrix")
    }

    /// Multiply `output = A * input` in `O(nnz)` time without allocating.
    ///
    /// # Errors
    /// Refuses length mismatches or non-finite inputs/outputs.
    pub fn mul_vec_into(&self, input: &[f64], output: &mut [f64]) -> Result<(), ArticulatedError> {
        let n = self.pattern.dof_count();
        check_vectors(n, input, output)?;
        for (i, out_i) in output.iter_mut().enumerate() {
            let mut sum = 0.0;
            for slot in self.pattern.row(i) {
                sum += self.values[slot] * input[self.pattern.col_ind[slot]];
            }
            *out_i = sum;
        }
        validate_slice(output, "tree_sparse.unsym_product")
    }
}

/// Reusable zero-fill-in reverse-order tree-sparse LU factor `A = (U + I) * L`
/// (MuJoCo `mju_factorLUSparse` / `mju_solveLUSparse`).
///
/// Pre-allocates all CSR value storage and row-remaining scratch once at construction;
/// repeated [`Self::factor_into`], [`Self::solve_into`], and [`Self::solve_in_place`]
/// calls perform zero heap allocations.
pub struct TreeSparseLuFactor {
    pattern: Arc<TreeUnsymSparsityPattern>,
    values: Vec<f64>,
    remaining: Vec<usize>,
    factored: bool,
}

impl TreeSparseLuFactor {
    /// Allocate reusable unsymmetric LU storage for `pattern`.
    #[must_use]
    pub fn new(pattern: &Arc<TreeUnsymSparsityPattern>) -> Self {
        Self {
            pattern: Arc::clone(pattern),
            values: vec![0.0; pattern.col_ind.len()],
            remaining: vec![0usize; pattern.dof_count()],
            factored: false,
        }
    }

    /// Borrow packed `LU = L + U` values from the last successful factorization.
    ///
    /// # Errors
    /// Refuses if [`Self::factor_into`] has not yet succeeded.
    pub fn lu_values(&self) -> Result<&[f64], ArticulatedError> {
        self.require_factor()?;
        Ok(&self.values)
    }

    /// Factor `matrix` in reverse tree order (`A = (U + I) * L`) with zero fill-in
    /// and zero heap allocations.
    ///
    /// # Errors
    /// Refuses pattern mismatches, non-finite inputs/outputs, or any pivot with
    /// `|pivot| < MIN_PIVOT` (never silently clamps near-singular pivots).
    pub fn factor_into(&mut self, matrix: &TreeUnsymMatrix) -> Result<(), ArticulatedError> {
        self.factored = false;
        if !Arc::ptr_eq(&self.pattern, &matrix.pattern) {
            return Err(ArticulatedError::WorkspaceModelMismatch);
        }
        validate_slice(&matrix.values, "tree_sparse.unsym_matrix")?;
        self.values.copy_from_slice(&matrix.values);
        self.remaining.copy_from_slice(&self.pattern.row_nnz);

        let n = self.pattern.dof_count();
        let pattern = &self.pattern;

        for i in (0..n).rev() {
            let rem_i = self.remaining[i];
            if rem_i == 0 {
                return Err(ArticulatedError::WorkspaceModelMismatch);
            }
            let ii = pattern.row_adr[i] + rem_i - 1;
            self.remaining[i] = rem_i - 1;
            if pattern.col_ind[ii] != i {
                return Err(ArticulatedError::WorkspaceModelMismatch);
            }

            let pivot = self.values[ii];
            if !pivot.is_finite() || pivot.abs() < MIN_PIVOT {
                return Err(ArticulatedError::SingularInertia { dof: i, pivot });
            }
            let inv_pivot = pivot.recip();

            let i_start = pattern.row_adr[i];
            let i_end = i_start + self.remaining[i];
            let u_start = pattern.upper_col_adr[i];
            let u_end = u_start + pattern.upper_col_len[i];

            for &j in pattern.upper_rows[u_start..u_end].iter().rev() {
                let rem_j = self.remaining[j];
                if rem_j == 0 {
                    return Err(ArticulatedError::WorkspaceModelMismatch);
                }
                let ji = pattern.row_adr[j] + rem_j - 1;
                if pattern.col_ind[ji] != i {
                    return Err(ArticulatedError::WorkspaceModelMismatch);
                }
                self.remaining[j] = rem_j - 1;

                let lu_ji = self.values[ji] * inv_pivot;
                self.values[ji] = lu_ji;

                let mut icnt = i_start;
                let mut jcnt = pattern.row_adr[j];
                let j_end = jcnt + self.remaining[j];
                while icnt < i_end && jcnt < j_end {
                    let ci = pattern.col_ind[icnt];
                    let cj = pattern.col_ind[jcnt];
                    if ci == cj {
                        self.values[jcnt] -= self.values[icnt] * lu_ji;
                        icnt += 1;
                        jcnt += 1;
                    } else if ci > cj {
                        jcnt += 1;
                    } else {
                        return Err(ArticulatedError::WorkspaceModelMismatch);
                    }
                }
                if icnt != i_end {
                    return Err(ArticulatedError::WorkspaceModelMismatch);
                }
            }
        }

        validate_slice(&self.values, "tree_sparse.lu_factor")?;
        self.factored = true;
        Ok(())
    }

    /// Solve `A * output = rhs` using the factored `(U + I) * L` decomposition
    /// without allocating.
    ///
    /// # Errors
    /// Refuses if unfactored, on length mismatches, or on non-finite inputs/outputs.
    pub fn solve_into(&self, rhs: &[f64], output: &mut [f64]) -> Result<(), ArticulatedError> {
        self.require_factor()?;
        check_vectors(self.pattern.dof_count(), rhs, output)?;
        output.copy_from_slice(rhs);
        self.solve_in_place_unchecked(output)
    }

    /// Solve `A * x = b` in place without allocating.
    ///
    /// # Errors
    /// Refuses if unfactored, on length mismatch, or on non-finite inputs/outputs.
    pub fn solve_in_place(&self, x: &mut [f64]) -> Result<(), ArticulatedError> {
        self.require_factor()?;
        require_len("tree_sparse.lu_rhs", x.len(), self.pattern.dof_count())?;
        validate_slice(x, "tree_sparse.lu_rhs")?;
        self.solve_in_place_unchecked(x)
    }

    fn require_factor(&self) -> Result<(), ArticulatedError> {
        if self.factored {
            Ok(())
        } else {
            Err(ArticulatedError::UnfactoredInertia)
        }
    }

    fn solve_in_place_unchecked(&self, x: &mut [f64]) -> Result<(), ArticulatedError> {
        let n = x.len();
        let pattern = &self.pattern;

        // 1. Backward substitution: solve (U + I) * y = b.
        for i in (0..n).rev() {
            let diag = pattern.diag_pos[i];
            let end = pattern.row_adr[i] + pattern.row_nnz[i];
            let mut sum = x[i];
            for slot in (diag + 1)..end {
                sum -= self.values[slot] * x[pattern.col_ind[slot]];
            }
            x[i] = sum;
        }

        // 2. Forward substitution: solve L * x = y.
        for i in 0..n {
            let start = pattern.row_adr[i];
            let diag = pattern.diag_pos[i];
            let mut sum = x[i];
            for slot in start..diag {
                sum -= self.values[slot] * x[pattern.col_ind[slot]];
            }
            x[i] = sum / self.values[diag];
        }

        validate_slice(x, "tree_sparse.lu_solution")
    }
}
