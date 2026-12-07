//! Gauntlet G0/G1/G5 oracles for prepared articulated dynamics and mass solves.

use fs_ga::{Mat3, Se3, So3, So3Tangent, Twist, Vec3, Wrench};
use fs_mbd::articulated::generalized::free_floating_terms;
use fs_mbd::articulated::tree_sparse::{
    MIN_PIVOT, TreeBoundary, TreeSparseFactor, TreeSparseMatrix, crba_into,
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
