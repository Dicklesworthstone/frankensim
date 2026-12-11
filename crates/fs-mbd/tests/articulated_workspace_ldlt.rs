//! Gauntlet G0/G1/G5 oracles for prepared articulated dynamics and mass solves.

use fs_ga::{Mat3, Se3, So3, So3Tangent, Twist, Vec3, Wrench};
use fs_mbd::articulated::com_frame::ComFrameWorkspace;
use fs_mbd::articulated::derivatives::{
    SmoothVelInputs, SmoothVelWorkspace, SparseVelocityJacobian, VelocityJacobianPattern,
    smooth_vel_jacobian_into,
};
use fs_mbd::articulated::generalized::free_floating_terms;
use fs_mbd::articulated::tree_sparse::{
    MIN_PIVOT, TreeBoundary, TreeSparseFactor, TreeSparseLuFactor, TreeSparseMatrix,
    TreeUnsymMatrix, TreeUnsymSparsityPattern, crba_into,
};
use fs_mbd::articulated::{
    ArticulatedError, ArticulatedModel, ArticulatedWorkspace, BaseState, FreeFloatingBaseState,
    JointModel, Link, SpatialInertia, forward_dynamics, forward_dynamics_into, forward_kinematics,
    forward_kinematics_into, free_floating_forward_dynamics, free_floating_forward_dynamics_into,
    inverse_dynamics, inverse_dynamics_into,
};
use fs_mbd::robot_models::unitree_g1_29dof;
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::sync::Arc;

struct Counting;

thread_local! {
    static COUNT: Cell<Option<usize>> = const { Cell::new(None) };
}

fn count_allocation() {
    let _ = COUNT.try_with(|count| {
        if let Some(n) = count.get() {
            count.set(Some(n + 1));
        }
    });
}

// SAFETY: this test-only wrapper forwards each allocation operation unchanged.
// The thread-local counter does not allocate and isolates parallel tests.
#[allow(unsafe_code)]
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        count_allocation();
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        count_allocation();
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        count_allocation();
        unsafe { System.realloc(ptr, layout, size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

fn zero_alloc(mut operation: impl FnMut()) {
    operation();
    COUNT.with(|count| count.set(Some(0)));
    operation();
    assert_eq!(COUNT.with(|count| count.replace(None)), Some(0));
}

fn close(actual: f64, expected: f64, tolerance: f64) {
    let limit = tolerance * expected.abs().max(actual.abs()).max(1.0);
    assert!(
        (actual - expected).abs() <= limit,
        "{actual:.17e} != {expected:.17e}, tolerance = {limit:e}"
    );
}

fn sample(i: usize) -> f64 {
    ((i * 17 % 23) as f64 - 11.0) / 23.0
}

fn fixture(parents: impl IntoIterator<Item = usize>, moving_root: bool) -> ArticulatedModel {
    let mut links = Vec::new();
    for (i, parent) in std::iter::once(None)
        .chain(parents.into_iter().map(Some))
        .enumerate()
    {
        let axis = Vec3::new(1.0, sample(i + 1), sample(i + 2));
        let joint = if (i == 0 && !moving_root) || (i != 0 && i % 13 == 0) {
            JointModel::FIXED
        } else if i % 3 == 0 {
            JointModel::prismatic(axis, None).unwrap()
        } else {
            JointModel::revolute(axis, None).unwrap()
        };
        let center = Vec3::new(0.01, -0.02, 0.035);
        let moment = 0.15 + 0.03 * sample(i);
        let inertia = SpatialInertia::new(
            0.19 + 0.02 * sample(i + 5),
            center,
            Mat3 {
                m: [moment, 0.002, 0.0, 0.002, moment, 0.0, 0.0, 0.0, moment],
            },
        )
        .unwrap();
        let pose = Se3::from_parts(
            So3::exp(So3Tangent::new(Vec3::new(0.006, 0.01 * sample(i), 0.009))).unwrap(),
            Vec3::new(0.02, 0.015 * sample(i), 0.013),
        )
        .unwrap();
        links.push(Link::new(format!("link-{i}"), parent, pose, joint, inertia));
    }
    ArticulatedModel::new(links).unwrap()
}

fn position(model: &ArticulatedModel) -> Vec<f64> {
    (0..model.dof_count()).map(|i| 0.04 * sample(i)).collect()
}

// Independent dense mass oracle: propagate each link's motion Jacobian and sum
// J_iᵀ I_i J_i. This uses the kinetic bilinear form without sparse rows, wrench
// ascent, composite inertia, or the sparse factorization's elimination order.
fn dense_mass(model: &ArticulatedModel, q: &[f64], base: usize) -> Vec<Vec<f64>> {
    let n = model.dof_count() + base;
    let mut dense = vec![vec![0.0; n]; n];
    let mut jacobians: Vec<Vec<Twist>> = Vec::with_capacity(model.link_count());
    for (i, link) in model.links().iter().enumerate() {
        let dof = model.dof_index(i);
        let pose = link
            .parent_from_child_zero()
            .compose(
                Se3::exp(
                    link.joint()
                        .motion_subspace()
                        .scale(dof.map_or(0.0, |dof| q[dof])),
                )
                .unwrap(),
            )
            .unwrap();
        let x = pose.inverse().unwrap().adjoint();
        let mut jacobian = vec![Twist::zero(); n];
        if let Some(parent) = link.parent() {
            for (velocity, &parent_velocity) in jacobian.iter_mut().zip(&jacobians[parent]) {
                *velocity = x.apply_twist(parent_velocity);
            }
        } else {
            for (column, velocity) in jacobian[..base].iter_mut().enumerate() {
                let mut axes = [0.0; 6];
                axes[column] = 1.0;
                *velocity = x.apply_twist(Twist::new(
                    Vec3::new(axes[0], axes[1], axes[2]),
                    Vec3::new(axes[3], axes[4], axes[5]),
                ));
            }
        }
        if let Some(dof) = dof {
            jacobian[base + dof] = link.joint().motion_subspace();
        }
        for (i, &velocity) in jacobian.iter().enumerate() {
            if velocity == Twist::zero() {
                continue;
            }
            let wrench = link.inertia().momentum(velocity).unwrap();
            for (j, &rhs) in jacobian.iter().enumerate().take(i + 1) {
                let value = wrench.pairing(rhs);
                dense[i][j] += value;
                if i != j {
                    dense[j][i] += value;
                }
            }
        }
        jacobians.push(jacobian);
    }
    dense
}

fn dense_cholesky_solve(mass: &[Vec<f64>], rhs: &[f64]) -> Vec<f64> {
    let mut lower = vec![vec![0.0; rhs.len()]; rhs.len()];
    for (i, row) in mass.iter().enumerate() {
        for j in 0..=i {
            let dot: f64 = (0..j).map(|k| lower[i][k] * lower[j][k]).sum();
            let remainder = row[j] - dot;
            lower[i][j] = if i == j {
                assert!(remainder > 0.0, "Cholesky refused row {i}");
                remainder.sqrt()
            } else {
                remainder / lower[j][j]
            };
        }
    }
    let mut x = rhs.to_vec();
    for i in 0..rhs.len() {
        x[i] = (x[i] - (0..i).map(|j| lower[i][j] * x[j]).sum::<f64>()) / lower[i][i];
    }
    for i in (0..rhs.len()).rev() {
        x[i] = (x[i] - (i + 1..rhs.len()).map(|j| lower[j][i] * x[j]).sum::<f64>()) / lower[i][i];
    }
    x
}

fn check_numeric_oracles(model: &ArticulatedModel, boundary: TreeBoundary, q: &[f64]) {
    let (base_count, fixed) = match boundary {
        TreeBoundary::Prescribed => (0, true),
        TreeBoundary::FreeFloating => (6, false),
    };
    let n = base_count + model.dof_count();
    let pattern = model.tree_sparsity(boundary, n * (n + 1) / 2).unwrap();
    assert_eq!(pattern.dof_count(), n);
    let mut work = ArticulatedWorkspace::new(model);
    let mut mass = TreeSparseMatrix::new(&pattern);
    let mut factor = TreeSparseFactor::new(&pattern);
    let dense = dense_mass(model, q, base_count);
    crba_into(model, q, &mut work, &mut mass).unwrap();
    factor.factor_into(&mass).unwrap();
    let mut lower = vec![vec![0.0; n]; n];
    let mut diag = vec![0.0; n];
    for (i, &start) in pattern.row_adr().iter().enumerate() {
        let row = start..start + pattern.row_nnz()[i];
        let end = row.end - 1;
        assert_eq!(pattern.col_ind()[end], i);
        lower[i][i] = 1.0;
        diag[i] = factor.ldlt_values().unwrap()[end];
        for (p, &j) in pattern.col_ind()[row].iter().enumerate() {
            let ancestor_start = pattern.row_adr()[j];
            assert_eq!(pattern.row_nnz()[j], p + 1);
            assert_eq!(
                pattern.col_ind()[ancestor_start..ancestor_start + p + 1],
                pattern.col_ind()[start..start + p + 1]
            );
            if j != i {
                lower[i][j] = factor.ldlt_values().unwrap()[start + p];
            }
        }
    }
    for (i, dense_row) in dense.iter().enumerate() {
        for (j, &value) in dense_row.iter().enumerate() {
            close(mass.entry(i, j), value, 1e-13);
            let reconstructed: f64 = (i.max(j)..n)
                .map(|k| lower[k][i] * diag[k] * lower[k][j])
                .sum();
            close(reconstructed, mass.entry(i, j), 1e-13);
        }
    }

    let mut rhs: Vec<f64> = (0..n).map(|i| 0.001 * sample(i + 3)).collect();
    rhs[..base_count].fill(0.0);
    let mut solution = vec![f64::NAN; n];
    factor.solve_into(&rhs, &mut solution).unwrap();
    let mut in_place = rhs.clone();
    factor.solve_in_place(&mut in_place).unwrap();
    assert_eq!(solution, in_place);
    let mut product = vec![f64::NAN; n];
    mass.mul_vec_into(&solution, &mut product).unwrap();
    for (&a, b) in solution.iter().zip(dense_cholesky_solve(&dense, &rhs)) {
        close(a, b, 1e-12);
    }
    for (&a, &b) in product.iter().zip(&rhs) {
        close(a, b, 1e-12);
    }

    let zeros = vec![0.0; model.dof_count()];
    let wrenches = vec![Wrench::default(); model.link_count()];
    let world = Se3::identity();
    let aba = if fixed {
        forward_dynamics(
            model,
            BaseState::stationary(world),
            q,
            &zeros,
            &rhs,
            Vec3::default(),
            &wrenches,
        )
        .unwrap()
        .generalized_acceleration
    } else {
        let base = FreeFloatingBaseState::stationary(world);
        if n <= 70 {
            let terms = free_floating_terms(model, base, q, &zeros, || false).unwrap();
            for (i, row) in terms.mass.iter().enumerate() {
                for (j, &value) in row.iter().enumerate() {
                    close(mass.entry(i, j), value, 1e-13);
                }
            }
        }
        let aba = free_floating_forward_dynamics(
            model,
            base,
            q,
            &zeros,
            &rhs[6..],
            Vec3::default(),
            &wrenches,
        )
        .unwrap();
        let mut all = aba.base_spatial_acceleration_body.to_array().to_vec();
        all.extend(aba.generalized_acceleration);
        all
    };
    for (&a, &b) in solution.iter().zip(&aba) {
        close(a, b, 1e-12);
    }

    let mut half = vec![vec![f64::NAN; n]; n];
    let mut inverse = vec![vec![f64::NAN; n]; n];
    rhs.fill(0.0);
    for i in 0..n {
        rhs[i] = 1.0;
        factor.solve_half_into(&rhs, &mut half[i]).unwrap();
        factor.solve_into(&rhs, &mut inverse[i]).unwrap();
        rhs[i] = 0.0;
    }
    for i in 0..n {
        for j in 0..n {
            let gram: f64 = half[i].iter().zip(&half[j]).map(|(a, b)| a * b).sum();
            close(gram, inverse[i][j], 1e-12);
        }
    }
}

#[test]
fn chain_and_star_match_dense_oracles() {
    for model in [fixture(0..12, true), fixture([0; 12], false)] {
        check_numeric_oracles(&model, TreeBoundary::Prescribed, &position(&model));
    }
    let model = fixture([0, 0, 1, 2, 3, 4, 3, 5, 5], false);
    check_numeric_oracles(&model, TreeBoundary::FreeFloating, &position(&model));
}

#[test]
fn deep_branching_256_dof_matches_dense_oracles() {
    // A 34-link spine with later interleaved side branches. Fixed joint links
    // collapse into ancestors, and adjacent sibling rows have distinct chains.
    let parents = (1..=277).map(|i| if i <= 34 { i - 1 } else { 1 + (i * 17) % 35 });
    let model = fixture(parents, false);
    assert_eq!(model.dof_count(), 256);
    check_numeric_oracles(&model, TreeBoundary::Prescribed, &position(&model));
}

#[test]
fn unitree_g1_free_base_35_dof_matches_dense_oracles() {
    let g1 = unitree_g1_29dof().unwrap();
    assert_eq!(g1.model().dof_count() + 6, 35);
    let q: Vec<_> = position(g1.model())
        .into_iter()
        .zip(g1.joints())
        .map(|(q, joint)| q.clamp(joint.lower_position_rad, joint.upper_position_rad))
        .collect();
    check_numeric_oracles(g1.model(), TreeBoundary::FreeFloating, &q);
}

#[test]
fn warm_fk_rnea_aba_crba_factor_and_solve_allocate_nothing() {
    fn send_sync<T: Send + Sync>() {}
    send_sync::<ArticulatedWorkspace>();

    let model = fixture([0, 1, 0, 2, 1], false);
    let q = position(&model);
    let qd: Vec<_> = (0..q.len()).map(sample).collect();
    let effort: Vec<_> = (0..q.len()).map(|i| sample(i + 4)).collect();
    let free = FreeFloatingBaseState::new(
        Se3::identity(),
        Twist::new(Vec3::new(0.1, 0.2, 0.3), Vec3::new(0.4, 0.5, 0.6)),
    );
    let base = BaseState::prescribed(free.world_from_base, free.twist_body, free.twist_body);
    let gravity = Vec3::new(0.1, -9.81, 0.2);
    let wrench = vec![Wrench::new(gravity.scale(0.3), gravity.scale(0.1)); model.link_count()];
    let fk = forward_kinematics(&model, base, &q, &qd).unwrap();
    let inverse = inverse_dynamics(&model, base, &q, &qd, &effort, gravity, &wrench).unwrap();
    let prescribed = forward_dynamics(&model, base, &q, &qd, &effort, gravity, &wrench).unwrap();
    let floating =
        free_floating_forward_dynamics(&model, free, &q, &qd, &effort, gravity, &wrench).unwrap();
    let pattern = model
        .tree_sparsity(TreeBoundary::FreeFloating, 100)
        .unwrap();
    let mut work = ArticulatedWorkspace::new(&model);
    let mut mass = TreeSparseMatrix::new(&pattern);
    let mut factor = TreeSparseFactor::new(&pattern);
    let rhs = vec![1.0; pattern.dof_count()];
    let mut output = vec![0.0; rhs.len()];
    zero_alloc(|| {
        let receipt = forward_kinematics_into(&model, base, &q, &qd, &mut work).unwrap();
        assert_eq!(receipt.world_from_link, fk.world_from_link);
        assert_eq!(receipt.body_twist, fk.body_twist);
        let receipt =
            inverse_dynamics_into(&model, base, &q, &qd, &effort, gravity, &wrench, &mut work)
                .unwrap();
        assert_eq!(receipt.generalized_force, inverse.generalized_force);
        assert_eq!(receipt.body_acceleration, inverse.body_acceleration);
        assert_eq!(receipt.body_wrench, inverse.body_wrench);
        let receipt =
            forward_dynamics_into(&model, base, &q, &qd, &effort, gravity, &wrench, &mut work)
                .unwrap();
        assert_eq!(
            receipt.generalized_acceleration,
            prescribed.generalized_acceleration
        );
        assert_eq!(receipt.body_acceleration, prescribed.body_acceleration);
        let receipt = free_floating_forward_dynamics_into(
            &model, free, &q, &qd, &effort, gravity, &wrench, &mut work,
        )
        .unwrap();
        assert_eq!(
            receipt.base_spatial_acceleration_body,
            floating.base_spatial_acceleration_body
        );
        assert_eq!(
            receipt.generalized_acceleration,
            floating.generalized_acceleration
        );
        assert_eq!(
            receipt.body_spatial_acceleration,
            floating.body_spatial_acceleration
        );
        crba_into(&model, &q, &mut work, &mut mass).unwrap();
        factor.factor_into(&mass).unwrap();
        factor.solve_into(&rhs, &mut output).unwrap();
        factor.solve_half_into(&rhs, &mut output).unwrap();
        mass.mul_vec_into(&rhs, &mut output).unwrap();
        std::hint::black_box(&output);
    });
}

#[test]
fn empty_single_and_refusals_preserve_reusability() {
    let model = fixture([], false);
    let pattern = model.tree_sparsity(TreeBoundary::Prescribed, 0).unwrap();
    let mut matrix = TreeSparseMatrix::new(&pattern);
    let mut factor = TreeSparseFactor::new(&pattern);
    let mut work = ArticulatedWorkspace::new(&model);
    crba_into(&model, &[], &mut work, &mut matrix).unwrap();
    factor.factor_into(&matrix).unwrap();
    factor.solve_into(&[], &mut []).unwrap();
    factor.solve_half_into(&[], &mut []).unwrap();
    matrix.mul_vec_into(&[], &mut []).unwrap();
    assert!(factor.ldlt_values().unwrap().is_empty());
    assert!(matches!(
        ArticulatedModel::new(vec![]),
        Err(ArticulatedError::EmptyModel)
    ));

    let model = fixture([], true);
    let other = fixture([], true);
    let pattern = model.tree_sparsity(TreeBoundary::Prescribed, 1).unwrap();
    let clone = model.clone();
    assert!(Arc::ptr_eq(
        &pattern,
        &clone.tree_sparsity(TreeBoundary::Prescribed, 1).unwrap()
    ));
    assert!(matches!(
        model.tree_sparsity(TreeBoundary::Prescribed, 0),
        Err(ArticulatedError::SparseEntryBudget {
            required: 1,
            limit: 0
        })
    ));
    assert!(matches!(
        model.tree_sparsity(TreeBoundary::FreeFloating, 100),
        Err(ArticulatedError::FloatingBaseRootJointNotFixed)
    ));
    let mut matrix = TreeSparseMatrix::new(&pattern);
    let mut factor = TreeSparseFactor::new(&pattern);
    let mut work = ArticulatedWorkspace::new(&model);
    assert!(matches!(
        forward_kinematics_into(
            &other,
            BaseState::stationary(Se3::identity()),
            &[0.0],
            &[0.0],
            &mut work
        ),
        Err(ArticulatedError::WorkspaceModelMismatch)
    ));
    assert!(matches!(
        crba_into(
            &other,
            &[0.0],
            &mut ArticulatedWorkspace::new(&other),
            &mut matrix
        ),
        Err(ArticulatedError::WorkspaceModelMismatch)
    ));
    let other_pattern = other.tree_sparsity(TreeBoundary::Prescribed, 1).unwrap();
    assert!(matches!(
        factor.factor_into(&TreeSparseMatrix::new(&other_pattern)),
        Err(ArticulatedError::WorkspaceModelMismatch)
    ));
    crba_into(&clone, &[0.0], &mut work, &mut matrix).unwrap();
    let positive = matrix.values()[0];
    let mut output = [f64::NAN];
    factor.factor_into(&matrix).unwrap();
    factor.solve_into(&[2.0], &mut output).unwrap();
    close(output[0], 2.0 / positive, 1e-14);
    for pivot in [0.0, -1.0, MIN_PIVOT / 2.0, f64::NAN, f64::INFINITY] {
        matrix.values_mut()[0] = pivot;
        assert!(matches!(
            factor.factor_into(&matrix),
            Err(ArticulatedError::SingularInertia { dof: 0, pivot: observed })
                if observed.to_bits() == pivot.to_bits()
        ));
        assert_eq!(
            factor.solve_into(&[2.0], &mut output),
            Err(ArticulatedError::UnfactoredInertia)
        );
    }
    matrix.values_mut()[0] = MIN_PIVOT;
    factor.factor_into(&matrix).unwrap();
    assert!(matches!(
        factor.solve_into(&[], &mut output),
        Err(ArticulatedError::LengthMismatch { .. })
    ));
}

#[test]
fn fused_chain_refuses_parent_pivot_after_child_elimination() {
    let model = fixture(0..5, true);
    let pattern = model.tree_sparsity(TreeBoundary::Prescribed, 21).unwrap();
    let mut matrix = TreeSparseMatrix::new(&pattern);
    let mut factor = TreeSparseFactor::new(&pattern);
    for (&start, &count) in pattern.row_adr().iter().zip(pattern.row_nnz()) {
        matrix.values_mut()[start + count - 1] = 1.0;
    }
    let last = matrix.values().len() - 1;
    matrix.values_mut()[last - 1] = 2.0;
    assert_eq!(
        factor.factor_into(&matrix),
        Err(ArticulatedError::SingularInertia {
            dof: 4,
            pivot: -3.0
        })
    );
}

#[test]
fn repeated_sparse_calls_overwrite_nan_and_failed_factor_storage_bitwise() {
    let model = fixture([0, 1, 0, 2, 3, 5], false);
    let q = position(&model);
    let pattern = model
        .tree_sparsity(TreeBoundary::FreeFloating, 100)
        .unwrap();
    let mut matrix = TreeSparseMatrix::new(&pattern);
    let mut factor = TreeSparseFactor::new(&pattern);
    let mut work = ArticulatedWorkspace::new(&model);
    let rhs = vec![0.125; pattern.dof_count()];
    let mut output = vec![0.0; rhs.len()];
    let snapshot = |data: &[f64]| data.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    crba_into(&model, &q, &mut work, &mut matrix).unwrap();
    factor.factor_into(&matrix).unwrap();
    factor.solve_into(&rhs, &mut output).unwrap();
    let expected_mass = snapshot(matrix.values());
    let expected_factor = snapshot(factor.ldlt_values().unwrap());
    let expected_solution = snapshot(&output);
    factor.solve_half_into(&rhs, &mut output).unwrap();
    let expected_half = snapshot(&output);
    let mut alternate = q.clone();
    for _ in 0..3 {
        alternate[0] += 0.3;
        crba_into(&model, &alternate, &mut work, &mut matrix).unwrap();
        assert_ne!(snapshot(matrix.values()), expected_mass);
        factor.factor_into(&matrix).unwrap();
        matrix.values_mut().fill(f64::NAN);
        assert!(matches!(
            factor.factor_into(&matrix),
            Err(ArticulatedError::SingularInertia { .. })
        ));
        crba_into(&model, &q, &mut work, &mut matrix).unwrap();
        factor.factor_into(&matrix).unwrap();
        output.fill(f64::NAN);
        factor.solve_into(&rhs, &mut output).unwrap();
        assert_eq!(snapshot(matrix.values()), expected_mass);
        assert_eq!(snapshot(factor.ldlt_values().unwrap()), expected_factor);
        assert_eq!(snapshot(&output), expected_solution);
        output.fill(f64::NAN);
        factor.solve_half_into(&rhs, &mut output).unwrap();
        assert_eq!(snapshot(&output), expected_half);
    }
}

fn dense_solve_gepp(mut a: Vec<Vec<f64>>, mut b: Vec<f64>) -> Vec<f64> {
    let n = b.len();
    for k in 0..n {
        let mut piv_row = k;
        let mut piv_abs = a[k][k].abs();
        for r in (k + 1)..n {
            if a[r][k].abs() > piv_abs {
                piv_abs = a[r][k].abs();
                piv_row = r;
            }
        }
        assert!(piv_abs > 1.0e-12, "singular dense oracle at col {k}");
        a.swap(k, piv_row);
        b.swap(k, piv_row);
        let piv = a[k][k];
        for r in (k + 1)..n {
            let f = a[r][k] / piv;
            if f != 0.0 {
                for c in (k + 1)..n {
                    a[r][c] -= f * a[k][c];
                }
                b[r] -= f * b[k];
            }
        }
    }
    let mut x = vec![0.0; n];
    for k in (0..n).rev() {
        let mut s = b[k];
        for c in (k + 1)..n {
            s -= a[k][c] * x[c];
        }
        x[k] = s / a[k][k];
    }
    x
}

#[test]
fn tree_sparse_unsym_lu_matches_dense_oracle_and_is_zero_alloc_on_g1_implicit_operator() {
    // 1. Branching articulated tree with strong Coriolis/centrifugal unsymmetry in M - h * qDeriv.
    let model = fixture([0, 1, 0, 2, 3, 5, 1, 7], true);
    let nv = model.dof_count();
    let q = position(&model);
    let qvel: Vec<f64> = (0..nv).map(|i| 3.5 * sample(i + 3) + 1.2).collect();
    let lower_pat = model.tree_sparsity(TreeBoundary::Prescribed, 1024).unwrap();
    let unsym_pat = TreeUnsymSparsityPattern::from_lower(&lower_pat);

    let mut work = ArticulatedWorkspace::new(&model);
    let mut mass = TreeSparseMatrix::new(&lower_pat);
    crba_into(&model, &q, &mut work, &mut mass).unwrap();

    let deriv_pat = VelocityJacobianPattern::from_model(&model);
    let mut com_ws = ComFrameWorkspace::new(&model);
    let mut vel_ws = SmoothVelWorkspace::new(&deriv_pat);
    let mut qderiv = SparseVelocityJacobian::new(&deriv_pat);
    let inputs = SmoothVelInputs::stationary(true);
    smooth_vel_jacobian_into(
        &model,
        &q,
        &qvel,
        &inputs,
        &mut com_ws,
        &mut vel_ws,
        &mut qderiv,
    )
    .unwrap();

    let dt = 0.05;
    let mut a_mat = TreeUnsymMatrix::new(&unsym_pat);
    a_mat.set_from_symmetric(&mass).unwrap();
    a_mat
        .add_scaled_csr(
            -dt,
            deriv_pat.row_adr(),
            deriv_pat.row_nnz(),
            deriv_pat.col_ind(),
            qderiv.values(),
        )
        .unwrap();

    // Verify genuine unsymmetry from Coriolis/gyroscopic velocity derivatives.
    let mut max_asym = 0.0_f64;
    let mut dense = vec![vec![0.0; nv]; nv];
    for i in 0..nv {
        for j in 0..nv {
            let aij = a_mat.entry(i, j);
            let aji = a_mat.entry(j, i);
            dense[i][j] = aij;
            max_asym = max_asym.max((aij - aji).abs());
        }
    }
    assert!(
        max_asym > 1.0e-3,
        "expected genuinely unsymmetric M - h*qDeriv, got max_asym = {max_asym:e}"
    );

    let rhs: Vec<f64> = (0..nv).map(|i| 0.7 * sample(i + 1) - 0.3).collect();
    let x_dense = dense_solve_gepp(dense, rhs.clone());

    let mut lu = TreeSparseLuFactor::new(&unsym_pat);
    lu.factor_into(&a_mat).unwrap();
    let mut x_sparse = vec![0.0; nv];
    lu.solve_into(&rhs, &mut x_sparse).unwrap();

    let mut check_rhs = vec![0.0; nv];
    a_mat.mul_vec_into(&x_sparse, &mut check_rhs).unwrap();
    for i in 0..nv {
        close(x_sparse[i], x_dense[i], 1.0e-11);
        close(check_rhs[i], rhs[i], 1.0e-11);
    }

    // In-place solve must be bitwise identical to solve_into.
    let mut x_inplace = rhs.clone();
    lu.solve_in_place(&mut x_inplace).unwrap();
    for i in 0..nv {
        assert_eq!(x_inplace[i].to_bits(), x_sparse[i].to_bits());
    }

    // Refuses singular pivot instead of silently clamping.
    let mut singular = TreeUnsymMatrix::new(&unsym_pat);
    singular.set_from_symmetric(&mass).unwrap();
    let diag_last = unsym_pat.diag_pos()[nv - 1];
    singular.values_mut()[diag_last] = 0.0;
    assert_eq!(
        lu.factor_into(&singular),
        Err(ArticulatedError::SingularInertia {
            dof: nv - 1,
            pivot: 0.0
        })
    );

    // 2. Full 29-DoF Unitree G1 humanoid: zero heap allocations on warm implicit LU solve!
    let g1_robot = unitree_g1_29dof().unwrap();
    let g1 = g1_robot.model();
    let g1_nv = g1.dof_count();
    let g1_q: Vec<f64> = position(g1)
        .into_iter()
        .zip(g1_robot.joints())
        .map(|(qi, joint)| qi.clamp(joint.lower_position_rad, joint.upper_position_rad))
        .collect();
    let g1_v: Vec<f64> = (0..g1_nv).map(|i| 2.0 * sample(i + 4)).collect();
    let g1_lower = g1.tree_sparsity(TreeBoundary::Prescribed, 4096).unwrap();
    let g1_unsym = TreeUnsymSparsityPattern::from_lower(&g1_lower);
    let g1_dpat = VelocityJacobianPattern::from_model(g1);

    let mut g1_work = ArticulatedWorkspace::new(g1);
    let mut g1_mass = TreeSparseMatrix::new(&g1_lower);
    let mut g1_com_ws = ComFrameWorkspace::new(g1);
    let mut g1_vel_ws = SmoothVelWorkspace::new(&g1_dpat);
    let mut g1_qderiv = SparseVelocityJacobian::new(&g1_dpat);
    let mut g1_a = TreeUnsymMatrix::new(&g1_unsym);
    let mut g1_lu = TreeSparseLuFactor::new(&g1_unsym);
    let g1_rhs: Vec<f64> = (0..g1_nv).map(|i| sample(i + 2)).collect();
    let mut g1_x = vec![0.0; g1_nv];
    let mut g1_verify = vec![0.0; g1_nv];

    crba_into(g1, &g1_q, &mut g1_work, &mut g1_mass).unwrap();
    smooth_vel_jacobian_into(
        g1,
        &g1_q,
        &g1_v,
        &inputs,
        &mut g1_com_ws,
        &mut g1_vel_ws,
        &mut g1_qderiv,
    )
    .unwrap();

    zero_alloc(|| {
        g1_a.set_from_symmetric(&g1_mass).unwrap();
        g1_a.add_scaled_csr(
            -0.01,
            g1_dpat.row_adr(),
            g1_dpat.row_nnz(),
            g1_dpat.col_ind(),
            g1_qderiv.values(),
        )
        .unwrap();
        g1_lu.factor_into(&g1_a).unwrap();
        g1_lu.solve_into(&g1_rhs, &mut g1_x).unwrap();
    });

    g1_a.mul_vec_into(&g1_x, &mut g1_verify).unwrap();
    for i in 0..g1_nv {
        close(g1_verify[i], g1_rhs[i], 1.0e-11);
    }
}

/// The backward pass skips the rows a sparse right-hand side leaves at zero (when it holds no −0):
/// every solution is the full substitution's bit for bit, with and without a −0 in the right-hand
/// side.
#[test]
fn sparse_right_hand_sides_solve_bit_for_bit() {
    let model = fixture([0, 0, 1, 2, 3, 4, 3, 5, 5], false);
    let q = position(&model);
    let n = 6 + model.dof_count();
    let pattern = model
        .tree_sparsity(TreeBoundary::FreeFloating, n * (n + 1) / 2)
        .unwrap();
    let mut work = ArticulatedWorkspace::new(&model);
    let mut mass = TreeSparseMatrix::new(&pattern);
    let mut factor = TreeSparseFactor::new(&pattern);
    crba_into(&model, &q, &mut work, &mut mass).unwrap();
    factor.factor_into(&mass).unwrap();
    let values = factor.ldlt_values().unwrap();
    let rows = |i: usize| {
        let start = pattern.row_adr()[i];
        start..start + pattern.row_nnz()[i] - 1
    };
    let full = |rhs: &[f64]| {
        let mut x = rhs.to_vec();
        for i in (0..n).rev() {
            let x_i = x[i];
            for a in rows(i) {
                x[pattern.col_ind()[a]] -= values[a] * x_i;
            }
        }
        for i in 0..n {
            x[i] *= 1.0 / values[rows(i).end];
        }
        for i in 0..n {
            let mut x_i = x[i];
            for a in rows(i) {
                x_i -= values[a] * x[pattern.col_ind()[a]];
            }
            x[i] = x_i;
        }
        x
    };
    for support in 0..n {
        for negative_zero in [false, true] {
            let mut rhs = vec![0.0; n];
            rhs[support] = 0.37 * (support as f64 + 1.0);
            rhs[(support * 7) % n] -= 1.25;
            if negative_zero {
                rhs[(support + 3) % n] = -0.0;
            }
            let mut got = vec![f64::NAN; n];
            factor.solve_into(&rhs, &mut got).unwrap();
            for (i, (a, b)) in got.iter().zip(full(&rhs)).enumerate() {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "support {support} -0 {negative_zero} dof {i}: {a:e} vs {b:e}"
                );
            }
        }
    }
}
