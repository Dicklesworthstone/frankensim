//! Nonlinear kinematic configuration graph (`ConfigurationConstraintGraph`),
//! stable SHA-256 configuration identity, non-commutative `SE(3)`/`SE(2)` holonomy
//! (`HolonomyReport`), Jacobian rank/singularity diagnostics with explicit
//! no-false-global-mobility stamping (`ConstraintRankReport`), planar four-bar
//! closed-form & Newton loop-closure branch continuation, and exact monodromy
//! permutation auditing.

use std::collections::{BTreeMap, BTreeSet};

use crate::{det, sha256_bytes};
use fs_ga::{Motor, Se3, So3, So3Tangent, Vec3, motor_log};

use crate::joints::{JointEvaluation, JointSpec, evaluate_joint};
use crate::{
    KinematicsError, KinematicsFrameSpec, MAX_BODIES, MAX_CONTINUATION_STEPS, MAX_JOINTS,
    MAX_LOOPS, Se2Pose, matrix_rank_and_pivots, solve_dense_linear, wrap_angle_pi,
};

/// One rigid body node in a [`ConfigurationConstraintGraph`].
#[derive(Debug, Clone, PartialEq)]
pub struct BodyNode {
    /// Stable body identifier.
    pub id: String,
    /// True if this body is fixed to ground (0 mobile DOFs).
    pub grounded: bool,
    /// Current rigid pose in the graph's declared reference frame.
    pub pose: Se3,
}

/// Nonlinear kinematic configuration graph on `SE(3)` (with `SE(2)` embedded cleanly).
/// Strictly kinematic: carries NO inertia, NO forces of motion, and NO elasticity.
#[derive(Debug, Clone, PartialEq)]
pub struct ConfigurationConstraintGraph {
    /// Declared reference frame and length/angle units.
    pub frame: KinematicsFrameSpec,
    /// Declared bodies (at least one grounded body is typical for mechanism assembly).
    pub bodies: Vec<BodyNode>,
    /// Declared kinematic joints connecting pairs of bodies.
    pub joints: Vec<JointSpec>,
}

/// Instantaneous constraint rank, singularity margin, and explicit no-claim mobility report.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ConstraintRankReport {
    /// Number of mobile (non-grounded) bodies.
    pub mobile_bodies: usize,
    /// Ambient mobile tangent dimension `6 * mobile_bodies`.
    pub ambient_dof: usize,
    /// Total scalar bilateral constraint equations `sum_e m_e`.
    pub total_constraints: usize,
    /// Naive Grübler–Kutzbach count `ambient_dof - total_constraints` (signed; NOT a certificate!).
    pub grubler_kutzbach_count: isize,
    /// Observed instantaneous rank of the global constraint Jacobian `J(q)`.
    pub jacobian_rank: usize,
    /// Instantaneous local tangent nullity `ambient_dof - jacobian_rank`.
    pub instantaneous_nullity: usize,
    /// Number of locally redundant / dependent constraint rows `total_constraints - jacobian_rank`.
    pub redundant_constraints: usize,
    /// Maximum pivot norm of `J(q)`.
    pub max_pivot: f64,
    /// Minimum nonzero pivot norm of `J(q)` (`0.0` if rank is zero).
    pub min_nonzero_pivot: f64,
    /// True when `redundant_constraints > 0` or conditioning drops below singularity threshold.
    pub singular_or_dependent: bool,
    /// Always FALSE: local Jacobian nullity and Grübler count NEVER certify global mobility.
    pub global_mobility_certified: bool,
}

/// Global system evaluation at the current poses in [`ConfigurationConstraintGraph`].
#[derive(Debug, Clone, PartialEq)]
pub struct SystemConstraintEval {
    /// Stable BLAKE3 hex identity of the canonicalized configuration graph.
    pub configuration_id: String,
    /// Concatenated residual vector `C(q)`.
    pub residual: Vec<f64>,
    /// Euclidean norm `||C(q)||_2`.
    pub residual_norm: f64,
    /// Per-joint evaluations in canonical sorted joint-ID order.
    pub joint_evals: Vec<(String, JointEvaluation)>,
    /// Rank, redundancy, and explicit no-false-global-mobility diagnostics.
    pub rank_report: ConstraintRankReport,
}

/// Holonomy diagnostics for one independent fundamental cycle of a kinematic graph.
#[derive(Debug, Clone, PartialEq)]
pub struct LoopHolonomyEntry {
    /// Canonical ordered cycle of body IDs `[b_0, b_1, ..., b_0]`.
    pub body_cycle: Vec<String>,
    /// Ordered joint IDs traversed along the cycle.
    pub joint_cycle: Vec<String>,
    /// Exact non-commutative `SE(3)` loop product `H_loop = prod_e T_e^{sigma_e}`.
    pub holonomy_pose: Se3,
    /// Exact PGA `Motor` product corresponding to `holonomy_pose`.
    pub holonomy_motor: Motor,
    /// Rotation angle magnitude `|theta(H_loop)|` in `[0, pi]` [rad].
    pub rotation_angle_rad: f64,
    /// Translation defect norm `||t(H_loop)||_2` [length unit].
    pub translation_norm: f64,
    /// True iff `rotation_angle_rad < pi - log_reach_margin_rad` so `motor_log` is in chart reach.
    pub within_log_chart_reach: bool,
    /// Local `motor_log` bivector residual ONLY when `within_log_chart_reach` is true (`None` near cut locus!).
    pub motor_log_bivector_norm: Option<f64>,
    /// Discrepancy between non-commutative `H_loop` angle and naive additive twist-sum angle [rad],
    /// demonstrating why finite `SE(3)` closure is non-commutative holonomy rather than an additive cocycle.
    pub noncommutative_vs_additive_angle_gap_rad: f64,
}

/// Complete holonomy report across all fundamental kinematic loops in a graph.
#[derive(Debug, Clone, PartialEq)]
pub struct HolonomyReport {
    /// Stable BLAKE3 hex configuration identity.
    pub configuration_id: String,
    /// Number of independent fundamental cycles (`E - V + C`).
    pub loop_count: usize,
    /// Per-loop non-commutative holonomy diagnostics.
    pub loops: Vec<LoopHolonomyEntry>,
    /// True iff every loop closed within `(rot_tol, trans_tol)`.
    pub all_loops_closed: bool,
}

/// One prescribed local edge transform `T_e` for explicit non-commutative holonomy composition
/// along a closed loop of edges (e.g. spherical triangle or misaligned closed chain).
#[derive(Debug, Clone, PartialEq)]
pub struct PrescribedLoopEdge {
    /// Edge label.
    pub edge_id: String,
    /// Start body ID.
    pub from_body: String,
    /// End body ID.
    pub to_body: String,
    /// Local relative `SE(3)` transform along this directed edge.
    pub relative_pose: Se3,
}

impl ConfigurationConstraintGraph {
    /// Validate topology, bounds, non-empty trimmed identifiers, and joint parameters.
    pub fn validate(&self) -> Result<(), KinematicsError> {
        if self.frame.frame_id.trim().is_empty() {
            return Err(KinematicsError::InvalidInput(
                "KinematicsFrameSpec::frame_id must be non-empty",
            ));
        }
        if self.bodies.len() > MAX_BODIES {
            return Err(KinematicsError::BoundExceeded {
                what: "bodies",
                offered: self.bodies.len(),
                limit: MAX_BODIES,
            });
        }
        if self.joints.len() > MAX_JOINTS {
            return Err(KinematicsError::BoundExceeded {
                what: "joints",
                offered: self.joints.len(),
                limit: MAX_JOINTS,
            });
        }
        let mut body_ids = BTreeSet::new();
        for b in &self.bodies {
            let key = b.id.trim();
            if key.is_empty() {
                return Err(KinematicsError::InvalidInput("body id must be non-empty"));
            }
            if !body_ids.insert(key.to_string()) {
                return Err(KinematicsError::DuplicateId(key.to_string()));
            }
        }
        let mut joint_ids = BTreeSet::new();
        for j in &self.joints {
            let key = j.id.trim();
            if key.is_empty() {
                return Err(KinematicsError::InvalidInput("joint id must be non-empty"));
            }
            if !joint_ids.insert(key.to_string()) {
                return Err(KinematicsError::DuplicateId(key.to_string()));
            }
            let bi = j.body_i.trim();
            let bj = j.body_j.trim();
            if !body_ids.contains(bi) {
                return Err(KinematicsError::UnknownBody(bi.to_string()));
            }
            if !body_ids.contains(bj) {
                return Err(KinematicsError::UnknownBody(bj.to_string()));
            }
            if bi == bj {
                return Err(KinematicsError::InvalidInput(
                    "joint cannot connect a body to itself",
                ));
            }
            j.kind.validate()?;
        }
        Ok(())
    }

    /// Compute a stable, permutation-invariant BLAKE3 hex configuration identity over the
    /// canonical sorted bodies, poses, joints, and frame/unit metadata.
    pub fn configuration_identity_hex(&self) -> Result<String, KinematicsError> {
        self.validate()?;
        let mut buf = Vec::with_capacity(512);
        buf.extend_from_slice(b"fs-kinematics.config-graph.v1\0");
        buf.extend_from_slice(self.frame.frame_id.trim().as_bytes());
        buf.push(0);
        buf.extend_from_slice(self.frame.length_unit.as_str().as_bytes());
        buf.push(0);

        let mut bodies_sorted: Vec<&BodyNode> = self.bodies.iter().collect();
        bodies_sorted.sort_by(|a, b| a.id.trim().cmp(b.id.trim()));
        for b in bodies_sorted {
            buf.extend_from_slice(b.id.trim().as_bytes());
            buf.push(u8::from(b.grounded));
            let t = b.pose.translation();
            let r = b.pose.rotation().matrix().m;
            for v in [t.x, t.y, t.z] {
                buf.extend_from_slice(&canonical_f64_bits(v).to_le_bytes());
            }
            for v in r {
                buf.extend_from_slice(&canonical_f64_bits(v).to_le_bytes());
            }
        }

        let mut joints_sorted: Vec<&JointSpec> = self.joints.iter().collect();
        joints_sorted.sort_by(|a, b| a.id.trim().cmp(b.id.trim()));
        for j in joints_sorted {
            buf.extend_from_slice(j.id.trim().as_bytes());
            buf.push(0);
            buf.extend_from_slice(j.body_i.trim().as_bytes());
            buf.push(0);
            buf.extend_from_slice(j.body_j.trim().as_bytes());
            buf.push(0);
            buf.extend_from_slice(&(j.kind.constraint_dim_se3() as u32).to_le_bytes());
            let tag = format!("{:?}", j.kind);
            buf.extend_from_slice(tag.as_bytes());
            for frame in [&j.frame_i, &j.frame_j] {
                let t = frame.translation();
                for v in [t.x, t.y, t.z] {
                    buf.extend_from_slice(&canonical_f64_bits(v).to_le_bytes());
                }
                for v in frame.rotation().matrix().m {
                    buf.extend_from_slice(&canonical_f64_bits(v).to_le_bytes());
                }
            }
        }

        let digest = sha256_bytes(&buf);
        let mut hex = String::with_capacity(64);
        for byte in digest {
            use core::fmt::Write;
            let _ = write!(&mut hex, "{byte:02x}");
        }
        Ok(hex)
    }

    /// Check frame and unit compatibility against another graph or expected frame spec.
    pub fn require_frame_matches(
        &self,
        expected: &KinematicsFrameSpec,
    ) -> Result<(), KinematicsError> {
        if self.frame.frame_id.trim() != expected.frame_id.trim()
            || self.frame.length_unit != expected.length_unit
            || self.frame.angle_unit != expected.angle_unit
        {
            return Err(KinematicsError::FrameOrUnitMismatch {
                expected: format!(
                    "{} ({}, {})",
                    expected.frame_id,
                    expected.length_unit.as_str(),
                    expected.angle_unit
                ),
                found: format!(
                    "{} ({}, {})",
                    self.frame.frame_id,
                    self.frame.length_unit.as_str(),
                    self.frame.angle_unit
                ),
            });
        }
        Ok(())
    }

    /// Evaluate all joint constraints, assemble the global mobile-body Jacobian `J(q)`,
    /// and compute instantaneous rank, redundancy, and no-false-global-mobility diagnostics.
    pub fn evaluate_system(
        &self,
        cancelled: &mut impl FnMut() -> bool,
    ) -> Result<SystemConstraintEval, KinematicsError> {
        if cancelled() {
            return Err(KinematicsError::Cancelled);
        }
        let config_id = self.configuration_identity_hex()?;

        let mut bodies_sorted: Vec<&BodyNode> = self.bodies.iter().collect();
        bodies_sorted.sort_by(|a, b| a.id.trim().cmp(b.id.trim()));
        let mut pose_by_id: BTreeMap<&str, &BodyNode> = BTreeMap::new();
        let mut mobile_col_by_id: BTreeMap<&str, usize> = BTreeMap::new();
        let mut mobile_count = 0usize;
        for b in &bodies_sorted {
            let key = b.id.trim();
            pose_by_id.insert(key, b);
            if !b.grounded {
                mobile_col_by_id.insert(key, mobile_count);
                mobile_count += 1;
            }
        }

        let mut joints_sorted: Vec<&JointSpec> = self.joints.iter().collect();
        joints_sorted.sort_by(|a, b| a.id.trim().cmp(b.id.trim()));

        let total_rows: usize = joints_sorted
            .iter()
            .map(|j| j.kind.constraint_dim_se3())
            .sum();
        let ambient_dof = 6 * mobile_count;
        let mut residual = Vec::with_capacity(total_rows);
        let mut jac = vec![0.0_f64; total_rows * ambient_dof];
        let mut joint_evals = Vec::with_capacity(joints_sorted.len());

        let mut row_cursor = 0usize;
        for j in &joints_sorted {
            if cancelled() {
                return Err(KinematicsError::Cancelled);
            }
            let bi = pose_by_id[j.body_i.trim()];
            let bj = pose_by_id[j.body_j.trim()];
            let ev = evaluate_joint(j, &bi.pose, &bj.pose)?;
            let m = ev.residual.len();
            for r in 0..m {
                residual.push(ev.residual[r]);
                if let Some(&ci) = mobile_col_by_id.get(j.body_i.trim()) {
                    for k in 0..6 {
                        jac[(row_cursor + r) * ambient_dof + ci * 6 + k] += ev.jacobian_i[r * 6 + k];
                    }
                }
                if let Some(&cj) = mobile_col_by_id.get(j.body_j.trim()) {
                    for k in 0..6 {
                        jac[(row_cursor + r) * ambient_dof + cj * 6 + k] += ev.jacobian_j[r * 6 + k];
                    }
                }
            }
            row_cursor += m;
            joint_evals.push((j.id.clone(), ev));
        }

        let residual_norm = det::sqrt(residual.iter().map(|v| v * v).sum::<f64>());
        let (rank, max_piv, min_piv) = matrix_rank_and_pivots(&jac, total_rows, ambient_dof, 1.0e-10);
        let redundant = total_rows.saturating_sub(rank);
        let singular_or_dependent =
            redundant > 0 || (rank > 0 && max_piv > 0.0 && min_piv / max_piv < 1.0e-8);

        Ok(SystemConstraintEval {
            configuration_id: config_id,
            residual,
            residual_norm,
            joint_evals,
            rank_report: ConstraintRankReport {
                mobile_bodies: mobile_count,
                ambient_dof,
                total_constraints: total_rows,
                grubler_kutzbach_count: (ambient_dof as isize) - (total_rows as isize),
                jacobian_rank: rank,
                instantaneous_nullity: ambient_dof.saturating_sub(rank),
                redundant_constraints: redundant,
                max_pivot: max_piv,
                min_nonzero_pivot: min_piv,
                singular_or_dependent,
                global_mobility_certified: false,
            },
        })
    }

    /// Assemble the canonical global constraint residual `C(q)`, mobile-body Jacobian `J(q)`
    /// (`total_rows x ambient_dof`, row-major), per-row physical length-scaling exponents,
    /// mobile body IDs in canonical order, and number of ungrounded connected components
    /// (each floating 3-D component carries 6 rigid-body gauge DOFs).
    #[allow(clippy::type_complexity)]
    pub(crate) fn assemble_global_jacobian(
        &self,
        cancelled: &mut impl FnMut() -> bool,
    ) -> Result<(String, Vec<String>, Vec<f64>, Vec<f64>, Vec<u8>, usize), KinematicsError> {
        if cancelled() {
            return Err(KinematicsError::Cancelled);
        }
        let config_id = self.configuration_identity_hex()?;

        let mut bodies_sorted: Vec<&BodyNode> = self.bodies.iter().collect();
        bodies_sorted.sort_by(|a, b| a.id.trim().cmp(b.id.trim()));
        let mut pose_by_id: BTreeMap<&str, &BodyNode> = BTreeMap::new();
        let mut mobile_col_by_id: BTreeMap<&str, usize> = BTreeMap::new();
        let mut mobile_ids: Vec<String> = Vec::new();
        for b in &bodies_sorted {
            let key = b.id.trim();
            pose_by_id.insert(key, b);
            if !b.grounded {
                mobile_col_by_id.insert(key, mobile_ids.len());
                mobile_ids.push(key.to_string());
            }
        }

        let mut joints_sorted: Vec<&JointSpec> = self.joints.iter().collect();
        joints_sorted.sort_by(|a, b| a.id.trim().cmp(b.id.trim()));

        // Count connected components containing NO grounded body (each has 6 SE(3) rigid gauge DOFs):
        let mut adj: BTreeMap<&str, Vec<&str>> = bodies_sorted
            .iter()
            .map(|b| (b.id.trim(), Vec::new()))
            .collect();
        for j in &joints_sorted {
            let u = j.body_i.trim();
            let v = j.body_j.trim();
            adj.get_mut(u).unwrap().push(v);
            adj.get_mut(v).unwrap().push(u);
        }
        let mut visited: BTreeSet<&str> = BTreeSet::new();
        let mut free_components = 0usize;
        for b in &bodies_sorted {
            let start = b.id.trim();
            if !visited.insert(start) {
                continue;
            }
            let mut has_ground = b.grounded;
            let mut stack = vec![start];
            while let Some(u) = stack.pop() {
                for &v in &adj[u] {
                    if visited.insert(v) {
                        if pose_by_id[v].grounded {
                            has_ground = true;
                        }
                        stack.push(v);
                    }
                }
            }
            if !has_ground {
                free_components += 1;
            }
        }

        let total_rows: usize = joints_sorted
            .iter()
            .map(|j| j.kind.constraint_dim_se3())
            .sum();
        let ambient_dof = 6 * mobile_ids.len();
        let mut residual = Vec::with_capacity(total_rows);
        let mut jac = vec![0.0_f64; total_rows * ambient_dof];
        let mut row_exps = Vec::with_capacity(total_rows);

        let mut row_cursor = 0usize;
        for j in &joints_sorted {
            if cancelled() {
                return Err(KinematicsError::Cancelled);
            }
            let bi = pose_by_id[j.body_i.trim()];
            let bj = pose_by_id[j.body_j.trim()];
            let ev = evaluate_joint(j, &bi.pose, &bj.pose)?;
            let m = ev.residual.len();
            row_exps.extend_from_slice(j.kind.row_length_exponents());
            for r in 0..m {
                residual.push(ev.residual[r]);
                if let Some(&ci) = mobile_col_by_id.get(j.body_i.trim()) {
                    for k in 0..6 {
                        jac[(row_cursor + r) * ambient_dof + ci * 6 + k] += ev.jacobian_i[r * 6 + k];
                    }
                }
                if let Some(&cj) = mobile_col_by_id.get(j.body_j.trim()) {
                    for k in 0..6 {
                        jac[(row_cursor + r) * ambient_dof + cj * 6 + k] += ev.jacobian_j[r * 6 + k];
                    }
                }
            }
            row_cursor += m;
        }

        Ok((
            config_id,
            mobile_ids,
            residual,
            jac,
            row_exps,
            free_components,
        ))
    }

    /// Audit non-commutative `SE(3)` loop holonomy across all fundamental cycles of the graph
    /// using the relative body poses `M_i^{-1} M_j` (closed iff poses are globally consistent).
    pub fn audit_graph_holonomy(
        &self,
        log_reach_margin_rad: f64,
        rot_tol_rad: f64,
        trans_tol: f64,
        cancelled: &mut impl FnMut() -> bool,
    ) -> Result<HolonomyReport, KinematicsError> {
        if cancelled() {
            return Err(KinematicsError::Cancelled);
        }
        if !log_reach_margin_rad.is_finite()
            || log_reach_margin_rad <= 0.0
            || log_reach_margin_rad >= 1.0
            || !rot_tol_rad.is_finite()
            || rot_tol_rad < 0.0
            || !trans_tol.is_finite()
            || trans_tol < 0.0
        {
            return Err(KinematicsError::InvalidInput("invalid holonomy tolerances"));
        }
        let config_id = self.configuration_identity_hex()?;
        let body_map: BTreeMap<&str, &BodyNode> =
            self.bodies.iter().map(|b| (b.id.trim(), b)).collect();
        let mut joints_sorted: Vec<&JointSpec> = self.joints.iter().collect();
        joints_sorted.sort_by(|a, b| a.id.trim().cmp(b.id.trim()));

        // Spanning forest by deterministic BFS/union-find over sorted joints:
        let mut tree_adj: BTreeMap<&str, Vec<(&str, &JointSpec, bool)>> = self
            .bodies
            .iter()
            .map(|b| (b.id.trim(), Vec::new()))
            .collect();
        let mut parent_uf: BTreeMap<&str, &str> = self
            .bodies
            .iter()
            .map(|b| (b.id.trim(), b.id.trim()))
            .collect();

        fn find_root<'a>(uf: &mut BTreeMap<&'a str, &'a str>, mut x: &'a str) -> &'a str {
            while uf[x] != x {
                x = uf[x];
            }
            x
        }

        let mut chords: Vec<&JointSpec> = Vec::new();
        for &j in &joints_sorted {
            let u = j.body_i.trim();
            let v = j.body_j.trim();
            let ru = find_root(&mut parent_uf, u);
            let rv = find_root(&mut parent_uf, v);
            if ru != rv {
                parent_uf.insert(rv, ru);
                tree_adj.get_mut(u).unwrap().push((v, j, true));
                tree_adj.get_mut(v).unwrap().push((u, j, false));
            } else {
                chords.push(j);
            }
        }
        if chords.len() > MAX_LOOPS {
            return Err(KinematicsError::BoundExceeded {
                what: "fundamental_loops",
                offered: chords.len(),
                limit: MAX_LOOPS,
            });
        }

        let mut loops = Vec::with_capacity(chords.len());
        let mut all_closed = true;
        for chord in chords {
            if cancelled() {
                return Err(KinematicsError::Cancelled);
            }
            // Find unique tree path from chord.body_j -> chord.body_i:
            let start = chord.body_j.trim();
            let goal = chord.body_i.trim();
            let mut visited = BTreeSet::from([start]);
            let mut prev: BTreeMap<&str, (&str, &JointSpec)> = BTreeMap::new();
            let mut queue = std::collections::VecDeque::from([start]);
            while let Some(curr) = queue.pop_front() {
                if curr == goal {
                    break;
                }
                for &(nxt, j, _) in &tree_adj[curr] {
                    if visited.insert(nxt) {
                        prev.insert(nxt, (curr, j));
                        queue.push_back(nxt);
                    }
                }
            }
            let mut path_steps: Vec<(&str, &str, &str)> = Vec::new();
            let mut cur = goal;
            while cur != start {
                let (p, j) = prev[cur];
                path_steps.push((p, cur, j.id.trim()));
                cur = p;
            }
            path_steps.reverse();
            // Prepend chord edge body_i -> body_j to close loop starting at body_i:
            let mut edges_seq = Vec::with_capacity(path_steps.len() + 1);
            edges_seq.push((chord.body_i.trim(), chord.body_j.trim(), chord.id.trim()));
            edges_seq.extend(path_steps);

            let mut prescribed = Vec::with_capacity(edges_seq.len());
            for (u, v, jid) in edges_seq {
                let rel = body_map[u].pose.inverse()?.compose(body_map[v].pose)?;
                prescribed.push(PrescribedLoopEdge {
                    edge_id: jid.to_string(),
                    from_body: u.to_string(),
                    to_body: v.to_string(),
                    relative_pose: rel,
                });
            }
            let entry = compute_loop_holonomy(&prescribed, log_reach_margin_rad)?;
            if entry.rotation_angle_rad > rot_tol_rad || entry.translation_norm > trans_tol {
                all_closed = false;
            }
            loops.push(entry);
        }

        Ok(HolonomyReport {
            configuration_id: config_id,
            loop_count: loops.len(),
            loops,
            all_loops_closed: all_closed,
        })
    }
}

/// Compute exact non-commutative `SE(3)` / PGA `Motor` loop holonomy along an ordered sequence
/// of prescribed local edge transformations `T_0, T_1, ..., T_{k-1}` forming a closed cycle,
/// gating `motor_log` strictly inside its principal chart reach (`|theta| < pi - margin`).
pub fn compute_loop_holonomy(
    edges: &[PrescribedLoopEdge],
    log_reach_margin_rad: f64,
) -> Result<LoopHolonomyEntry, KinematicsError> {
    if edges.is_empty()
        || !log_reach_margin_rad.is_finite()
        || log_reach_margin_rad <= 0.0
        || log_reach_margin_rad >= 1.0
    {
        return Err(KinematicsError::InvalidInput(
            "compute_loop_holonomy requires non-empty loop and valid margin",
        ));
    }
    for win in edges.windows(2) {
        if win[0].to_body.trim() != win[1].from_body.trim() {
            return Err(KinematicsError::InvalidInput(
                "prescribed loop edges are not head-to-tail contiguous",
            ));
        }
    }
    if edges.last().unwrap().to_body.trim() != edges[0].from_body.trim() {
        return Err(KinematicsError::InvalidInput(
            "prescribed edges do not form a closed cycle",
        ));
    }

    let mut prod_se3 = Se3::identity();
    let mut prod_motor = Motor::identity();
    let mut additive_omega = Vec3::new(0.0, 0.0, 0.0);
    let mut body_cycle = Vec::with_capacity(edges.len() + 1);
    let mut joint_cycle = Vec::with_capacity(edges.len());

    for e in edges {
        body_cycle.push(e.from_body.trim().to_string());
        joint_cycle.push(e.edge_id.trim().to_string());
        prod_se3 = prod_se3.compose(e.relative_pose)?;
        let edge_m = se3_to_pga_motor(&e.relative_pose);
        prod_motor = prod_motor.compose(&edge_m);
        let tw = e.relative_pose.log();
        additive_omega = additive_omega + tw.angular;
    }
    body_cycle.push(edges[0].from_body.trim().to_string());

    let rot_ang = so3_angle_rad(prod_se3.rotation());
    let t = prod_se3.translation();
    let trans_norm = det::sqrt(t.x * t.x + t.y * t.y + t.z * t.z);
    let max_reach = core::f64::consts::PI - log_reach_margin_rad;
    let within_reach = rot_ang < max_reach;
    let log_norm = if within_reach {
        let biv = motor_log(&prod_motor);
        let sq: f64 = biv.0.iter().map(|v| v * v).sum();
        Some(det::sqrt(sq))
    } else {
        None
    };
    let add_ang = det::sqrt(
        additive_omega.x * additive_omega.x
            + additive_omega.y * additive_omega.y
            + additive_omega.z * additive_omega.z,
    );
    let gap = (rot_ang - add_ang).abs();

    Ok(LoopHolonomyEntry {
        body_cycle,
        joint_cycle,
        holonomy_pose: prod_se3,
        holonomy_motor: prod_motor,
        rotation_angle_rad: rot_ang,
        translation_norm: trans_norm,
        within_log_chart_reach: within_reach,
        motor_log_bivector_norm: log_norm,
        noncommutative_vs_additive_angle_gap_rad: gap,
    })
}

fn canonical_f64_bits(v: f64) -> u64 {
    if v == 0.0 {
        0.0_f64.to_bits()
    } else {
        v.to_bits()
    }
}

fn so3_angle_rad(rot: So3) -> f64 {
    let m = rot.matrix().m;
    let tr = (m[0] + m[4] + m[8]).clamp(-1.0, 3.0);
    let c = ((tr - 1.0) * 0.5).clamp(-1.0, 1.0);
    det::acos(c)
}

fn se3_to_pga_motor(pose: &Se3) -> Motor {
    *pose.as_motor()
}

// ---------------------------------------------------------------------------
// Planar Four-Bar Exact Closed-Form Oracle, Newton Continuation & Branch Tracking
// ---------------------------------------------------------------------------

/// Assembly branch sign for a planar four-bar linkage (elbow-up vs elbow-down).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BranchSign {
    /// Positive (`+1`) radical branch.
    Plus,
    /// Negative (`-1`) radical branch.
    Minus,
}

/// Planar four-bar linkage `O2-A-B-O4` with ground `l1`, crank `l2`, coupler `l3`, rocker `l4`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PlanarFourBar {
    /// Ground link length `O2-O4 > 0` [m].
    pub l1_ground: f64,
    /// Input crank length `O2-A > 0` [m].
    pub l2_crank: f64,
    /// Coupler link length `A-B > 0` [m].
    pub l3_coupler: f64,
    /// Output rocker length `O4-B > 0` [m].
    pub l4_rocker: f64,
}

/// Assembled four-bar configuration at input crank angle `theta2_rad`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FourBarAssembly {
    /// Input crank angle [rad].
    pub theta2_rad: f64,
    /// Coupler angle [rad].
    pub theta3_rad: f64,
    /// Rocker angle [rad].
    pub theta4_rad: f64,
    /// Coupler rigid planar pose (origin at crank pin `A`, orientation `theta3`).
    pub coupler_pose: Se2Pose,
    /// Rocker rigid planar pose (origin at ground pivot `O4`, orientation `theta4`).
    pub rocker_pose: Se2Pose,
    /// Loop-closure Euclidean position residual `||A + l3 e^{i th3} - (O4 + l4 e^{i th4})||_2` [m].
    pub loop_residual_m: f64,
    /// Transmission angle sine `|sin(theta3 - theta4)|` (`0` at toggle / dead-center singularity).
    pub transmission_sin: f64,
}

/// Continuation trace along one finite assembly branch of a [`PlanarFourBar`].
#[derive(Debug, Clone, PartialEq)]
pub struct FourBarContinuationReceipt {
    /// Branch tracked.
    pub branch: BranchSign,
    /// Tracked assemblies along the parameter sweep.
    pub points: Vec<FourBarAssembly>,
    /// Maximum loop-closure residual across all continuation steps [m].
    pub max_loop_residual_m: f64,
    /// Minimum transmission angle sine observed (near `0` warns of approaching toggle singularity).
    pub min_transmission_sin: f64,
    /// Maximum discrepancy vs independent closed-form analytical Freudenstein oracle [rad].
    pub max_analytic_angle_error_rad: f64,
}

impl PlanarFourBar {
    /// Validate positive finite link lengths.
    pub fn validate(&self) -> Result<(), KinematicsError> {
        if !self.l1_ground.is_finite()
            || self.l1_ground <= 0.0
            || !self.l2_crank.is_finite()
            || self.l2_crank <= 0.0
            || !self.l3_coupler.is_finite()
            || self.l3_coupler <= 0.0
            || !self.l4_rocker.is_finite()
            || self.l4_rocker <= 0.0
        {
            return Err(KinematicsError::InvalidInput(
                "PlanarFourBar requires finite positive link lengths",
            ));
        }
        Ok(())
    }

    /// Exact closed-form law-of-cosines assembly of the four-bar on the requested branch.
    pub fn assemble_analytic(
        &self,
        theta2_rad: f64,
        branch: BranchSign,
    ) -> Result<FourBarAssembly, KinematicsError> {
        self.validate()?;
        if !theta2_rad.is_finite() {
            return Err(KinematicsError::InvalidInput("theta2_rad must be finite"));
        }
        let ax = self.l2_crank * det::cos(theta2_rad);
        let ay = self.l2_crank * det::sin(theta2_rad);
        // Vector from A to O4 = (l1 - ax, -ay), distance d = |O4 - A|:
        let dx = self.l1_ground - ax;
        let dy = -ay;
        let d2 = dx * dx + dy * dy;
        let d = det::sqrt(d2);
        if d < 1.0e-12
            || d > self.l3_coupler + self.l4_rocker + 1.0e-12
            || d < (self.l3_coupler - self.l4_rocker).abs() - 1.0e-12
        {
            return Err(KinematicsError::InfeasibleAssembly(
                "four-bar coupler/rocker cannot close triangle at this crank angle",
            ));
        }
        let base_ang = det::atan2(dy, dx);
        let cos_alpha = ((self.l3_coupler * self.l3_coupler + d2 - self.l4_rocker * self.l4_rocker)
            / (2.0 * self.l3_coupler * d))
            .clamp(-1.0, 1.0);
        let alpha = det::acos(cos_alpha);
        let sgn = match branch {
            BranchSign::Plus => 1.0,
            BranchSign::Minus => -1.0,
        };
        let th3 = wrap_angle_pi(base_ang + sgn * alpha);
        let bx = ax + self.l3_coupler * det::cos(th3);
        let by = ay + self.l3_coupler * det::sin(th3);
        let th4 = wrap_angle_pi(det::atan2(by, bx - self.l1_ground));

        let rx = ax + self.l3_coupler * det::cos(th3) - (self.l1_ground + self.l4_rocker * det::cos(th4));
        let ry = ay + self.l3_coupler * det::sin(th3) - self.l4_rocker * det::sin(th4);
        let res = det::sqrt(rx * rx + ry * ry);

        Ok(FourBarAssembly {
            theta2_rad,
            theta3_rad: th3,
            theta4_rad: th4,
            coupler_pose: Se2Pose {
                x: ax,
                y: ay,
                theta: th3,
            },
            rocker_pose: Se2Pose {
                x: self.l1_ground,
                y: 0.0,
                theta: th4,
            },
            loop_residual_m: res,
            transmission_sin: det::sin(th3 - th4).abs(),
        })
    }

    /// Solve loop closure `(theta3, theta4)` via damped Newton-Raphson from an initial guess,
    /// refusing singular toggle points where `det(J) = l3 * l4 * sin(th3 - th4) -> 0`.
    pub fn solve_loop_closure_newton(
        &self,
        theta2_rad: f64,
        init_theta3: f64,
        init_theta4: f64,
        tol: f64,
        max_iters: usize,
        cancelled: &mut impl FnMut() -> bool,
    ) -> Result<FourBarAssembly, KinematicsError> {
        if cancelled() {
            return Err(KinematicsError::Cancelled);
        }
        self.validate()?;
        if !theta2_rad.is_finite()
            || !init_theta3.is_finite()
            || !init_theta4.is_finite()
            || !tol.is_finite()
            || tol <= 0.0
            || max_iters == 0
        {
            return Err(KinematicsError::InvalidInput(
                "invalid solve_loop_closure_newton parameters",
            ));
        }
        let ax = self.l2_crank * det::cos(theta2_rad);
        let ay = self.l2_crank * det::sin(theta2_rad);
        let mut th3 = init_theta3;
        let mut th4 = init_theta4;

        for _ in 0..max_iters {
            if cancelled() {
                return Err(KinematicsError::Cancelled);
            }
            let fx = ax + self.l3_coupler * det::cos(th3)
                - self.l4_rocker * det::cos(th4)
                - self.l1_ground;
            let fy = ay + self.l3_coupler * det::sin(th3) - self.l4_rocker * det::sin(th4);
            let res = det::sqrt(fx * fx + fy * fy);
            if res <= tol {
                return Ok(FourBarAssembly {
                    theta2_rad,
                    theta3_rad: wrap_angle_pi(th3),
                    theta4_rad: wrap_angle_pi(th4),
                    coupler_pose: Se2Pose {
                        x: ax,
                        y: ay,
                        theta: wrap_angle_pi(th3),
                    },
                    rocker_pose: Se2Pose {
                        x: self.l1_ground,
                        y: 0.0,
                        theta: wrap_angle_pi(th4),
                    },
                    loop_residual_m: res,
                    transmission_sin: det::sin(th3 - th4).abs(),
                });
            }
            let jac = vec![
                -self.l3_coupler * det::sin(th3),
                self.l4_rocker * det::sin(th4),
                self.l3_coupler * det::cos(th3),
                -self.l4_rocker * det::cos(th4),
            ];
            let step = solve_dense_linear(jac, vec![-fx, -fy], 2)?;
            th3 += step[0];
            th4 += step[1];
        }
        let fx = ax + self.l3_coupler * det::cos(th3)
            - self.l4_rocker * det::cos(th4)
            - self.l1_ground;
        let fy = ay + self.l3_coupler * det::sin(th3) - self.l4_rocker * det::sin(th4);
        Err(KinematicsError::SingularOrUnconverged {
            reason: "four_bar_newton_exceeded_max_iters",
            residual_norm: det::sqrt(fx * fx + fy * fy),
            min_pivot: det::sin(th3 - th4).abs(),
        })
    }

    /// Predictor-corrector branch continuation over `theta2 in [start_rad, end_rad]` with `n_steps`
    /// steps, keeping tangent-predicted branch identity and cross-checking against closed form.
    #[allow(clippy::too_many_arguments)]
    pub fn continue_branch(
        &self,
        branch: BranchSign,
        start_rad: f64,
        end_rad: f64,
        n_steps: usize,
        tol: f64,
        cancelled: &mut impl FnMut() -> bool,
    ) -> Result<FourBarContinuationReceipt, KinematicsError> {
        if cancelled() {
            return Err(KinematicsError::Cancelled);
        }
        self.validate()?;
        if !start_rad.is_finite() || !end_rad.is_finite() || !tol.is_finite() || tol <= 0.0 {
            return Err(KinematicsError::InvalidInput("invalid continuation range or tol"));
        }
        if n_steps == 0 || n_steps > MAX_CONTINUATION_STEPS {
            return Err(KinematicsError::BoundExceeded {
                what: "continuation_steps",
                offered: n_steps,
                limit: MAX_CONTINUATION_STEPS,
            });
        }
        let first = self.assemble_analytic(start_rad, branch)?;
        let mut points = Vec::with_capacity(n_steps + 1);
        points.push(first);
        let mut max_res = first.loop_residual_m;
        let mut min_sin = first.transmission_sin;
        let mut max_ang_err = 0.0_f64;

        let dth2 = (end_rad - start_rad) / (n_steps as f64);
        for k in 1..=n_steps {
            if cancelled() {
                return Err(KinematicsError::Cancelled);
            }
            let prev = *points.last().unwrap();
            let th2 = start_rad + (k as f64) * dth2;
            // First-order implicit-function tangent predictor:
            // J_q dq/dth2 = -dF/dth2 = [l2 sin(th2), -l2 cos(th2)]^T
            let jac = vec![
                -self.l3_coupler * det::sin(prev.theta3_rad),
                self.l4_rocker * det::sin(prev.theta4_rad),
                self.l3_coupler * det::cos(prev.theta3_rad),
                -self.l4_rocker * det::cos(prev.theta4_rad),
            ];
            let rhs = vec![
                self.l2_crank * det::sin(prev.theta2_rad),
                -self.l2_crank * det::cos(prev.theta2_rad),
            ];
            let (pred_th3, pred_th4) = match solve_dense_linear(jac, rhs, 2) {
                Ok(dq) => (prev.theta3_rad + dq[0] * dth2, prev.theta4_rad + dq[1] * dth2),
                Err(_) => (prev.theta3_rad, prev.theta4_rad),
            };
            let solved =
                self.solve_loop_closure_newton(th2, pred_th3, pred_th4, tol, 32, cancelled)?;
            let exact = self.assemble_analytic(th2, branch)?;
            let e3 = wrap_angle_pi(solved.theta3_rad - exact.theta3_rad).abs();
            let e4 = wrap_angle_pi(solved.theta4_rad - exact.theta4_rad).abs();
            max_ang_err = max_ang_err.max(e3).max(e4);
            max_res = max_res.max(solved.loop_residual_m);
            min_sin = min_sin.min(solved.transmission_sin);
            points.push(solved);
        }

        Ok(FourBarContinuationReceipt {
            branch,
            points,
            max_loop_residual_m: max_res,
            min_transmission_sin: min_sin,
            max_analytic_angle_error_rad: max_ang_err,
        })
    }
}

// ---------------------------------------------------------------------------
// Non-Trivial Singularity-Free Monodromy Audit (Covering Fiber Permutation)
// ---------------------------------------------------------------------------

/// Receipt proving non-trivial branch monodromy over a singularity-free closed parameter loop.
#[derive(Debug, Clone, PartialEq)]
pub struct MonodromyReport {
    /// Number of covering sheets (`k >= 2`, e.g. `2` for a 2:1 gear cover or `Spin(3)` double cover).
    pub sheet_count: usize,
    /// Permutation induced by one closed revolution of the base parameter: `sheet i -> permutation[i]`.
    pub single_loop_permutation: Vec<usize>,
    /// True iff `single_loop_permutation != identity` (non-trivial monodromy detected!).
    pub nontrivial_monodromy: bool,
    /// Minimum Jacobian magnitude `|dC/dq|` observed along the entire closed loop (`> 0` proves singularity-free!).
    pub min_jacobian_abs: f64,
    /// Maximum constraint residual along the entire continuation loop.
    pub max_residual: f64,
    /// Double-cover PGA motor dot product `M(0) · M(2*pi)` on `SO(3)` (`-1.0` after 1 revolution, `+1.0` after 2!).
    pub spin3_one_turn_motor_dot: f64,
    /// Double-cover PGA motor dot product `M(0) · M(4*pi)` (`+1.0`).
    pub spin3_two_turn_motor_dot: f64,
}

/// Audit exact non-trivial branch monodromy on a singularity-free `k:1` covering constraint
/// `C(q, phi) = sin(k*q/2 - phi/2)` (realized by a `k:1` cyclic kinematic drive on `S^1`,
/// where `phi in [0, 2*pi]` is a closed loop in base `SO(2)` with `k` distinct assembly sheets
/// `q_j = 2*pi*j/k` permuted cyclically `j -> (j + 1) mod k` without ever touching a singularity!),
/// paired with `Spin(3)` / PGA `Motor` double-cover sign monodromy around `SO(3)`.
pub fn audit_covering_monodromy(
    sheet_count: usize,
    n_steps: usize,
    cancelled: &mut impl FnMut() -> bool,
) -> Result<MonodromyReport, KinematicsError> {
    if cancelled() {
        return Err(KinematicsError::Cancelled);
    }
    if !(2..=8).contains(&sheet_count) {
        return Err(KinematicsError::InvalidInput(
            "audit_covering_monodromy requires sheet_count in 2..=8",
        ));
    }
    if n_steps < 16 || n_steps > MAX_CONTINUATION_STEPS {
        return Err(KinematicsError::BoundExceeded {
            what: "monodromy_steps",
            offered: n_steps,
            limit: MAX_CONTINUATION_STEPS,
        });
    }
    let kf = sheet_count as f64;
    let tau = core::f64::consts::TAU;
    let dphi = tau / (n_steps as f64);
    let mut perm = vec![0usize; sheet_count];
    let mut min_jac = f64::INFINITY;
    let mut max_res = 0.0_f64;

    // Constraint on S^1 x S^1: C(q, phi) = sin(k * q - phi) = 0, with sheet sign cos(k * q - phi) = +1
    // (equivalently k*q = phi mod 2*pi, giving `k` distinct sheets q_j = (phi + 2*pi*j)/k on S^1!).
    for start_sheet in 0..sheet_count {
        let mut q = tau * (start_sheet as f64) / kf;
        for step in 1..=n_steps {
            if cancelled() {
                return Err(KinematicsError::Cancelled);
            }
            let phi = (step as f64) * dphi;
            // Predictor dq = dphi / k, then Newton corrector on C(q, phi) = sin(k*q - phi) = 0:
            q += dphi / kf;
            for _ in 0..8 {
                let ang = kf * q - phi;
                let f = det::sin(ang);
                let df = kf * det::cos(ang);
                min_jac = min_jac.min(df.abs());
                if f.abs() < 1.0e-14 {
                    max_res = max_res.max(f.abs());
                    break;
                }
                q -= f / df;
            }
            max_res = max_res.max(det::sin(kf * q - phi).abs());
        }
        // Identify landing sheet on S^1 (`q mod 2*pi` matched to `2*pi*j/k`):
        let q_mod = q.rem_euclid(tau);
        let mut best_j = 0usize;
        let mut best_dist = f64::INFINITY;
        for j in 0..sheet_count {
            let target = tau * (j as f64) / kf;
            let dist = wrap_angle_pi(q_mod - target).abs();
            if dist < best_dist {
                best_dist = dist;
                best_j = j;
            }
        }
        perm[start_sheet] = best_j;
    }

    // Also audit exact Spin(3) / PGA Motor double-cover monodromy along R_z(0 -> 2*pi -> 4*pi):
    let m0 = Motor::identity();
    let step_m = Motor::rotor([0.0, 0.0, 1.0], tau / (n_steps as f64));
    let mut m_cur = m0;
    for _ in 0..n_steps {
        m_cur = m_cur.compose(&step_m);
    }
    let dot_one_turn: f64 = m0.0.0.iter().zip(&m_cur.0.0).map(|(a, b)| a * b).sum();
    for _ in 0..n_steps {
        m_cur = m_cur.compose(&step_m);
    }
    let dot_two_turns: f64 = m0.0.0.iter().zip(&m_cur.0.0).map(|(a, b)| a * b).sum();

    let nontrivial = perm.iter().enumerate().any(|(i, &p)| i != p);
    Ok(MonodromyReport {
        sheet_count,
        single_loop_permutation: perm,
        nontrivial_monodromy: nontrivial,
        min_jacobian_abs: min_jac,
        max_residual: max_res,
        spin3_one_turn_motor_dot: dot_one_turn,
        spin3_two_turn_motor_dot: dot_two_turns,
    })
}

/// Build an `SO(3)` rotation about an axis for holonomy fixtures.
pub fn so3_axis_angle(axis: [f64; 3], angle_rad: f64) -> Result<Se3, KinematicsError> {
    let norm = det::sqrt(axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]);
    if norm <= 1.0e-15 || !angle_rad.is_finite() {
        return Err(KinematicsError::InvalidInput("invalid axis-angle"));
    }
    let rot = So3::exp(So3Tangent::new(Vec3::new(
        axis[0] * angle_rad / norm,
        axis[1] * angle_rad / norm,
        axis[2] * angle_rad / norm,
    )))?;
    Ok(Se3::from_parts(rot, Vec3::new(0.0, 0.0, 0.0))?)
}
