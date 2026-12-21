//! Discrete unilateral travel stops and ideal joint speed governors.
//! The closest feasible velocity in the kinetic metric transmits a reaction
//! through the articulated body while leaving unbounded momenta unchanged.
//! A step may use the remaining travel. At the stop, outward speed is zero.

use fs_exec::Cx;
use fs_mbd::articulated::tree_sparse::{TreeBoundary, TreeSparseMatrix, crba_into};
use fs_mbd::articulated::{ArticulatedError, ArticulatedWorkspace};
use fs_mbd::robot_models::CatalogRobotModel;
use fs_solver::box_qp::{BoxQpOptions, BoxQpWorkspace, solve_box_qp_with_cx};

pub(super) struct JointStops<'a, const N: usize> {
    catalog: &'a CatalogRobotModel,
    mass: TreeSparseMatrix,
    dense: Vec<f64>,
    qp: BoxQpWorkspace,
    pub(super) dissipated_j: f64,
    pub(super) peak_impulse_n_m_s: f64,
}

impl<'a, const N: usize> JointStops<'a, N> {
    pub(super) fn new(
        catalog: &'a CatalogRobotModel,
        boundary: TreeBoundary,
    ) -> Result<Self, ArticulatedError> {
        let pattern = catalog.model().tree_sparsity(boundary, N * (N + 1) / 2)?;
        if N != pattern.dof_count() {
            return Err(ArticulatedError::LengthMismatch {
                field: "joint_stops.velocity",
                expected: pattern.dof_count(),
                got: N,
            });
        }
        Ok(Self {
            catalog,
            mass: TreeSparseMatrix::new(&pattern),
            dense: vec![0.0; N * N],
            qp: BoxQpWorkspace::new(N),
            dissipated_j: 0.0,
            peak_impulse_n_m_s: 0.0,
        })
    }

    /// `travel_dt` also constrains the position at the end of this step.
    /// Leave it absent when a task refuses travel outside the catalog.
    /// Free-floating CRBA puts the six body-frame twist coordinates first.
    pub(super) fn resolve(
        &mut self,
        position: &[f64],
        velocity: &mut [f64; N],
        travel_dt: Option<f64>,
        workspace: &mut ArticulatedWorkspace,
        cx: &Cx<'_>,
    ) -> Result<f64, String> {
        if velocity.iter().chain(position).any(|v| !v.is_finite()) {
            return Err("non-finite joint stop state".into());
        }
        let mut lower = [f64::NEG_INFINITY; N];
        let mut upper = [f64::INFINITY; N];
        let mut excess = 0.0;
        let mut active = false;
        let base = N - self.catalog.joints().len();
        for (i, joint) in self.catalog.joints().iter().enumerate() {
            let j = base + i;
            lower[j] = -joint.velocity_rad_per_second;
            upper[j] = joint.velocity_rad_per_second;
            if let Some(dt) = travel_dt {
                // Keep the original score: travel excess after the rate cap.
                // The dynamics still solve both constraints simultaneously.
                let proposed = position[i] + dt * velocity[j].clamp(lower[j], upper[j]);
                excess += (proposed
                    - proposed.clamp(joint.lower_position_rad, joint.upper_position_rad))
                .abs();
                let lo = joint.lower_position_rad - position[i];
                let hi = joint.upper_position_rad - position[i];
                lower[j] = (lo / dt).max(lower[j]);
                upper[j] = (hi / dt).min(upper[j]);
            }
            active |= velocity[j] < lower[j] || velocity[j] > upper[j];
        }
        if !active {
            return Ok(excess);
        }
        let refused = |error: ArticulatedError| error.to_string();
        crba_into(self.catalog.model(), position, workspace, &mut self.mass).map_err(refused)?;
        self.mass.full_m_into(&mut self.dense).map_err(refused)?;
        let free = *velocity;
        let mut momentum = [0.0; N];
        self.mass
            .mul_vec_into(&free, &mut momentum)
            .map_err(refused)?;
        let mut next = free;
        let report = solve_box_qp_with_cx(
            &self.dense,
            &momentum.map(|p| -p),
            Some(&lower),
            Some(&upper),
            // Here the free gradient is an unbalanced generalized impulse.
            // Resolve small stops below the default 1e-8 impulse threshold.
            BoxQpOptions {
                min_grad_sq: 1.0e-22,
                ..BoxQpOptions::default()
            },
            &mut next,
            &mut self.qp,
            cx,
        )
        .map_err(|e| e.to_string())?;
        if !report.status.is_converged() {
            return Err(format!("joint stop: {:?}", report.status));
        }
        // Polarized kinetic energy difference at the same configuration.
        let delta: [f64; N] = core::array::from_fn(|i| next[i] - free[i]);
        let mut impulse = [0.0; N];
        self.mass
            .mul_vec_into(&delta, &mut impulse)
            .map_err(refused)?;
        let mut lost = 0.0;
        for i in 0..N {
            lost -= 0.5 * (next[i] + free[i]) * impulse[i];
        }
        for p in &impulse[base..] {
            self.peak_impulse_n_m_s = self.peak_impulse_n_m_s.max(p.abs());
        }
        self.dissipated_j += lost;
        *velocity = next;
        Ok(excess)
    }
}
