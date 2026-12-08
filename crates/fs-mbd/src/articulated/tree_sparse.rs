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
            for address in row.start..row.end - 1 {
                output[self.pattern.col_ind[address]] -= self.values[address] * x_i;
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
            for address in row.start..row.end - 1 {
                x_i -= self.values[address] * output[self.pattern.col_ind[address]];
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

    fn require_factor(&self) -> Result<(), ArticulatedError> {
        if self.factored {
            Ok(())
        } else {
            Err(ArticulatedError::UnfactoredInertia)
        }
    }

    fn backward(&self, x: &mut [f64]) {
        for i in (0..x.len()).rev() {
            let row = self.pattern.row(i);
            let x_i = x[i];
            for address in row.start..row.end - 1 {
                x[self.pattern.col_ind[address]] -= self.values[address] * x_i;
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
            for address in row.start..row.end - 1 {
                x_i -= self.values[address] * x[self.pattern.col_ind[address]];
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
