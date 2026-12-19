//! Drop-in `Component` + `PortTangent` + `StageResidual` adapter for passive
//! exterior acoustic radiation loads (`fs_bem::exterior_observer::ExteriorLoadRealization`,
//! bead `frankensim-rc-1109-root-3gc12.12.6`).
//!
//! Exposes `p` scalar `PortRole::FlowIn` mechanical power ports (or one field
//! port of width `p`) plus the mandatory `heat` port carrying exact nonnegative
//! outgoing radiated acoustic power certified by the KYP dissipation matrix `K(P)`.

use core::num::NonZeroUsize;

use crate::cavity_modal::multi_opening::EndInertiaOwner;
use fs_bem::exterior_observer::{ExteriorLoadRealization, ExteriorObserverError};
use fs_bem::modal_loading::ModalLoadingBake;
use fs_exec::Cx;
use fs_la::factor::lu;
use fs_phs::arithmetic_rounding_floor;
use fs_ports::component::{
    Class, Component, EndOfStep, PortRole, PortSpec, PortTangent, Proposal, Receipt, StageResidual,
};
use fs_ports::{PortKind, StableId};

/// Declaration of an open chamber port (vent, f-hole, mouth) sharing exterior
/// near-field storage with moving structural panels.
///
/// Requires `outer_end == EndInertiaOwner::SolvedExterior` so the aperture's
/// outer end mass is owned strictly by the exterior BEM realization and is
/// never double-counted inside duct or chamber inertia.
#[derive(Debug, Clone, PartialEq)]
pub struct OpenPortBinding {
    /// Unique port identifier on [`ExteriorRadiationComponent`].
    pub id: String,
    /// Open cross-sectional area `S_a` [m^2] relating outward volume flow `Q_a`
    /// (`FluidPressureFlux`) to mean outward velocity `v_a = Q_a / S_a`.
    pub area_m2: f64,
    /// Explicit outer-end ownership; must be [`EndInertiaOwner::SolvedExterior`].
    pub outer_end: EndInertiaOwner,
}

impl OpenPortBinding {
    /// Bind an open port whose outer end inertia is owned strictly by this exterior load.
    #[must_use]
    pub fn solved_exterior(id: impl Into<String>, area_m2: f64) -> Self {
        Self {
            id: id.into(),
            area_m2,
            outer_end: EndInertiaOwner::SolvedExterior,
        }
    }
}

/// Structurally passive multiport acoustic radiation load component backed by
/// an exact KYP-certified [`ExteriorLoadRealization`].
///
/// Integrates `x' = A x + B u`, `y = C x + D u` with the implicit midpoint rule:
/// - Stored energy: `H(x) = 1/2 x^T P x >= 0` (near-field reactive acoustic energy).
/// - Outgoing radiated power: `P_rad = 1/2 [x_mid; u]^T K(P) [x_mid; u] >= 0`,
///   routed out the `heat` port (`outputs[p] = -P_rad`) so First and Second Laws
///   close to machine roundoff on every step.
#[derive(Debug, Clone)]
pub struct ExteriorRadiationComponent {
    load: ExteriorLoadRealization,
    ports: Vec<PortSpec>,
    power_width: usize,
}

impl ExteriorRadiationComponent {
    /// Construct a passive exterior radiation component exposing `power_ports`
    /// (`PortRole::FlowIn`, total scalar width == `load.port_dim()`) plus the
    /// mandatory `heat` outlet.
    ///
    /// # Errors
    /// Refuses invalid port widths, non-`FlowIn` power roles, duplicate port IDs,
    /// or a reserved `"heat"` power port name.
    pub fn new(
        load: ExteriorLoadRealization,
        power_ports: Vec<PortSpec>,
    ) -> Result<Self, ExteriorObserverError> {
        let p = load.port_dim();
        if load.state_dim() == 0 {
            return Err(ExteriorObserverError::Invalid {
                what: "exterior load realization requires positive state_dim",
            });
        }
        let total_width: usize = power_ports.iter().map(PortSpec::width).sum();
        if power_ports.is_empty() || total_width != p {
            return Err(ExteriorObserverError::Invalid {
                what: "power port total width must equal exterior load port_dim",
            });
        }
        for (idx, spec) in power_ports.iter().enumerate() {
            if spec.role() != PortRole::FlowIn || spec.id().as_str() == "heat" {
                return Err(ExteriorObserverError::Invalid {
                    what: "exterior radiation power ports must be FlowIn and not named 'heat'",
                });
            }
            if power_ports[..idx]
                .iter()
                .any(|prev| prev.id().as_str() == spec.id().as_str())
            {
                return Err(ExteriorObserverError::Invalid {
                    what: "duplicate exterior radiation power port id",
                });
            }
        }
        let mut ports = power_ports;
        let heat = PortSpec::heat(
            StableId::new("heat").map_err(|_| ExteriorObserverError::Invalid {
                what: "heat port stable id",
            })?,
            PortRole::EffortIn,
        )
        .map_err(|_| ExteriorObserverError::Invalid {
            what: "heat port spec",
        })?;
        ports.push(heat);
        Ok(Self {
            load,
            ports,
            power_width: p,
        })
    }

    /// Convenience constructor exposing one field-width (`width = port_dim`)
    /// `MechanicalForceVelocity` `FlowIn` port named `port_name` plus `heat`.
    ///
    /// # Errors
    /// Propagates [`Self::new`] refusals.
    pub fn single_field_port(
        load: ExteriorLoadRealization,
        port_name: &str,
    ) -> Result<Self, ExteriorObserverError> {
        let width = NonZeroUsize::new(load.port_dim()).ok_or(ExteriorObserverError::Invalid {
            what: "port_dim must be positive",
        })?;
        let spec = PortSpec::power(
            StableId::new(port_name).map_err(|_| ExteriorObserverError::Invalid {
                what: "invalid field port name",
            })?,
            PortKind::MechanicalForceVelocity,
            PortRole::FlowIn,
            width,
        )
        .map_err(|_| ExteriorObserverError::Invalid {
            what: "invalid field port spec",
        })?;
        Self::new(load, vec![spec])
    }

    /// Share ONE passive exterior near-field storage across signed moving panel
    /// velocity ports (`MechanicalForceVelocity`) and open chamber volume-flow
    /// ports (`FluidPressureFlux`), counting aperture outer end mass exactly once.
    ///
    /// Panel ports keep velocity/force units (`alpha = 1.0`); each open port of
    /// area `S_a` is pulled back by `alpha = 1.0 / S_a` so its flow is physical
    /// outward volume flux `Q_a` [m^3/s] and its effort is acoustic pressure `P_a`
    /// [Pa], preserving off-diagonal panel-to-port pressure reactions and the
    /// exact KYP storage certificate.
    ///
    /// # Errors
    /// Refuses mismatched port counts, non-positive port areas, or any open port
    /// whose `outer_end` is not [`EndInertiaOwner::SolvedExterior`] (preventing
    /// double-counting outer end mass).
    pub fn panel_and_open_ports(
        load: ExteriorLoadRealization,
        panel_port_ids: &[&str],
        open_ports: &[OpenPortBinding],
    ) -> Result<Self, ExteriorObserverError> {
        let total = panel_port_ids.len() + open_ports.len();
        if total == 0 || total != load.port_dim() {
            return Err(ExteriorObserverError::Invalid {
                what: "panel_port_ids + open_ports count must equal exterior load port_dim",
            });
        }
        let mut scales = Vec::with_capacity(total);
        let mut specs = Vec::with_capacity(total);
        for &id in panel_port_ids {
            scales.push(1.0);
            specs.push(
                PortSpec::power(
                    StableId::new(id).map_err(|_| ExteriorObserverError::Invalid {
                        what: "invalid panel port name",
                    })?,
                    PortKind::MechanicalForceVelocity,
                    PortRole::FlowIn,
                    NonZeroUsize::MIN,
                )
                .map_err(|_| ExteriorObserverError::Invalid {
                    what: "invalid panel port spec",
                })?,
            );
        }
        for open in open_ports {
            if !open.area_m2.is_finite() || open.area_m2 <= 0.0 {
                return Err(ExteriorObserverError::Invalid {
                    what: "open port area_m2 must be positive finite",
                });
            }
            if !matches!(open.outer_end, EndInertiaOwner::SolvedExterior) {
                return Err(ExteriorObserverError::Invalid {
                    what: "open port requires EndInertiaOwner::SolvedExterior so outer end mass is counted once",
                });
            }
            scales.push(1.0 / open.area_m2);
            specs.push(
                PortSpec::power(
                    StableId::new(&open.id).map_err(|_| ExteriorObserverError::Invalid {
                        what: "invalid open port name",
                    })?,
                    PortKind::FluidPressureFlux,
                    PortRole::FlowIn,
                    NonZeroUsize::MIN,
                )
                .map_err(|_| ExteriorObserverError::Invalid {
                    what: "invalid open port spec",
                })?,
            );
        }
        let scaled = load.scale_ports(&scales)?;
        Self::new(scaled, specs)
    }

    /// Direct bridge from a validated `fs-bem` [`ModalLoadingBake`] into a passive
    /// [`ExteriorRadiationComponent`] sharing near-field storage across signed
    /// moving panel velocities and open-port volume flows.
    ///
    /// # Errors
    /// Propagates [`ExteriorLoadRealization::from_modal_loading_bake`] and
    /// [`Self::panel_and_open_ports`] refusals.
    pub fn from_modal_loading_bake(
        bake: &ModalLoadingBake,
        fit_order: usize,
        fit_iterations: usize,
        panel_port_ids: &[&str],
        open_ports: &[OpenPortBinding],
        cancelled: impl FnMut() -> bool,
    ) -> Result<Self, ExteriorObserverError> {
        let load = ExteriorLoadRealization::from_modal_loading_bake(
            bake,
            fit_order,
            fit_iterations,
            cancelled,
        )?;
        Self::panel_and_open_ports(load, panel_port_ids, open_ports)
    }

    /// Borrow the underlying KYP-certified [`ExteriorLoadRealization`].
    #[must_use]
    pub fn load(&self) -> &ExteriorLoadRealization {
        &self.load
    }

    /// Zero initial state vector (length `state_dim()`).
    #[must_use]
    pub fn zero_state(&self) -> Vec<f64> {
        vec![0.0; self.load.state_dim()]
    }

    fn validate_call(
        &self,
        state: &[f64],
        dt_s: f64,
        inputs: &[f64],
    ) -> Result<(), ExteriorObserverError> {
        let n = self.load.state_dim();
        let p = self.power_width;
        if state.len() != n {
            return Err(ExteriorObserverError::Invalid {
                what: "state length mismatch",
            });
        }
        if inputs.len() != p + 1 {
            return Err(ExteriorObserverError::Invalid {
                what: "inputs length must equal port_dim + 1 (heat)",
            });
        }
        if !(dt_s.is_finite() && dt_s > 0.0) {
            return Err(ExteriorObserverError::Invalid {
                what: "positive finite dt_s required",
            });
        }
        if state.iter().chain(inputs).any(|v| !v.is_finite()) {
            return Err(ExteriorObserverError::NonFinite {
                what: "state or inputs",
            });
        }
        if !(inputs[p] > 0.0) {
            return Err(ExteriorObserverError::Invalid {
                what: "ambient temperature on heat port must be positive",
            });
        }
        Ok(())
    }

    /// Factor `M(dt) = I - (dt/2) A`.
    fn factor_midpoint(&self, dt_s: f64) -> Result<fs_la::factor::Lu, ExteriorObserverError> {
        let n = self.load.state_dim();
        let a = &self.load.state_space.a;
        let half_dt = 0.5 * dt_s;
        let mut m = vec![0.0; n * n];
        for i in 0..n {
            for j in 0..n {
                let diag = if i == j { 1.0 } else { 0.0 };
                m[i * n + j] = diag - half_dt * a[i * n + j];
            }
        }
        lu(&m, n).map_err(|_| ExteriorObserverError::Factor {
            what: "midpoint operator (I - dt/2 A) is singular",
        })
    }

    /// Solve exact midpoint step `x_next` given `(old, dt_s, u_power)`.
    fn solve_midpoint_state(
        &self,
        old: &[f64],
        dt_s: f64,
        u_power: &[f64],
    ) -> Result<Vec<f64>, ExteriorObserverError> {
        let ss = &self.load.state_space;
        let n = ss.n;
        let p = ss.ports;
        let half_dt = 0.5 * dt_s;
        let a_old = mat_vec(&ss.a, n, n, old);
        let b_u = mat_vec(&ss.b, n, p, u_power);
        let mut rhs = vec![0.0; n];
        for i in 0..n {
            rhs[i] = old[i] + half_dt * a_old[i] + dt_s * b_u[i];
        }
        let fac = self.factor_midpoint(dt_s)?;
        fac.solve(&mut rhs);
        if rhs.iter().any(|v| !v.is_finite()) {
            return Err(ExteriorObserverError::NonFinite {
                what: "midpoint next state",
            });
        }
        Ok(rhs)
    }

    fn eval_outputs_and_receipt(
        &self,
        old: &[f64],
        next: &[f64],
        dt_s: f64,
        inputs: &[f64],
    ) -> Result<(Vec<f64>, Receipt), ExteriorObserverError> {
        let ss = &self.load.state_space;
        let kyp = &self.load.kyp;
        let n = ss.n;
        let p = ss.ports;
        let u_power = &inputs[..p];
        let temp_k = inputs[p];

        let mid: Vec<f64> = old.iter().zip(next).map(|(&a, &b)| 0.5 * (a + b)).collect();
        let c_mid = mat_vec(&ss.c, p, n, &mid);
        let d_u = mat_vec(&ss.d, p, p, u_power);
        let mut outputs = vec![0.0; p + 1];
        for i in 0..p {
            outputs[i] = c_mid[i] + d_u[i];
        }

        // Exact KYP radiated acoustic power >= 0.
        let p_rad = self.load.radiated_power_w(&mid, u_power);
        outputs[p] = -p_rad;

        // Polarized stored energy change: 1/2 (next - old)^T P (next + old).
        let dx: Vec<f64> = next.iter().zip(old).map(|(&a, &b)| a - b).collect();
        let sum: Vec<f64> = next.iter().zip(old).map(|(&a, &b)| a + b).collect();
        let p_sum = mat_vec(&kyp.storage_p, n, n, &sum);
        let delta_h = 0.5 * dot(&dx, &p_sum);
        let h_old = self.load.stored_energy_j(old);
        let h_new = self.load.stored_energy_j(next);
        let quad_mag_old = abs_quad_dense(&kyp.storage_p, n, old);
        let quad_mag_new = abs_quad_dense(&kyp.storage_p, n, next);

        let dissipated_j = dt_s * p_rad;
        let supplied_j: f64 = u_power
            .iter()
            .zip(&outputs[..p])
            .map(|(&u, &y)| dt_s * u * y)
            .sum();
        let work_mag: f64 = u_power
            .iter()
            .zip(&outputs[..p])
            .map(|(&u, &y)| (dt_s * u * y).abs())
            .sum();

        // Midpoint residual norm.
        let a_mid = mat_vec(&ss.a, n, n, &mid);
        let b_u = mat_vec(&ss.b, n, p, u_power);
        let mut res_sq = 0.0_f64;
        let mut scale_sq = 0.0_f64;
        for i in 0..n {
            let r = (next[i] - old[i]) - dt_s * (a_mid[i] + b_u[i]);
            res_sq = r.mul_add(r, res_sq);
            let s = old[i].abs().max(next[i].abs()).max((dt_s * b_u[i]).abs());
            scale_sq = s.mul_add(s, scale_sq);
        }
        let residual_norm = res_sq.sqrt();
        let residual_tol = 64.0 * f64::EPSILON * scale_sq.sqrt().max(1.0);

        let magnitude = h_old.abs()
            + h_new.abs()
            + quad_mag_old
            + quad_mag_new
            + delta_h.abs()
            + supplied_j.abs()
            + dissipated_j.abs()
            + work_mag;
        let rounding = arithmetic_rounding_floor(
            64_usize
                .saturating_add(n.saturating_mul(16))
                .saturating_add(p.saturating_mul(16)),
            magnitude,
        );
        let numerical_loss = supplied_j - dissipated_j - delta_h;
        let entropy = dissipated_j / temp_k;

        if ![
            delta_h,
            dissipated_j,
            supplied_j,
            numerical_loss,
            entropy,
            residual_norm,
            rounding,
        ]
        .iter()
        .all(|v| v.is_finite())
            || dissipated_j < 0.0
        {
            return Err(ExteriorObserverError::NonFinite {
                what: "exterior radiation receipt",
            });
        }
        let receipt = Receipt {
            stored_change_j: delta_h,
            dissipated_j,
            numerical_loss_j: numerical_loss,
            entropy_generated_j_per_k: entropy,
            energy_tolerance_j: rounding,
            residual: residual_norm,
            tolerance: residual_tol,
        };
        Ok((outputs, receipt))
    }

    /// Compute `[g_x; g_u] = K(P) * [x_mid; u_power]` (gradient of `P_rad`).
    fn kyp_gradient(&self, x_mid: &[f64], u_power: &[f64]) -> (Vec<f64>, Vec<f64>) {
        let n = self.load.kyp.state_dim;
        let p = self.load.kyp.port_dim;
        let np = n + p;
        let mut xu = Vec::with_capacity(np);
        xu.extend_from_slice(x_mid);
        xu.extend_from_slice(u_power);
        let grad = mat_vec(&self.load.kyp.dissipation_k, np, np, &xu);
        (grad[..n].to_vec(), grad[n..].to_vec())
    }
}

impl Component for ExteriorRadiationComponent {
    type State = Vec<f64>;
    type Error = ExteriorObserverError;

    fn ports(&self) -> &[PortSpec] {
        &self.ports
    }

    fn class(&self) -> Class {
        // Mechanical force-velocity ports are exact-linear in (x, u), while the
        // mandatory heat outlet carries quadratic radiated acoustic power -P_rad.
        Class::Smooth
    }

    fn end_of_step(&self, _port: usize) -> EndOfStep {
        EndOfStep::Midpoint
    }

    fn stored_energy_j(&self, state: &Vec<f64>) -> Result<f64, ExteriorObserverError> {
        if state.len() != self.load.state_dim() {
            return Err(ExteriorObserverError::Invalid {
                what: "state length mismatch in stored_energy_j",
            });
        }
        if state.iter().any(|v| !v.is_finite()) {
            return Err(ExteriorObserverError::NonFinite {
                what: "state in stored_energy_j",
            });
        }
        Ok(self.load.stored_energy_j(state))
    }

    fn propose(
        &self,
        old: &Vec<f64>,
        dt_s: f64,
        inputs: &[f64],
        new: &mut Vec<f64>,
        outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<Proposal, ExteriorObserverError> {
        cx.checkpoint().map_err(|_| ExteriorObserverError::Cancelled)?;
        self.validate_call(old, dt_s, inputs)?;
        let p = self.power_width;
        if outputs.len() != p + 1 {
            return Err(ExteriorObserverError::Invalid {
                what: "outputs slice length mismatch",
            });
        }
        let next = self.solve_midpoint_state(old, dt_s, &inputs[..p])?;
        let (out_vals, receipt) = self.eval_outputs_and_receipt(old, &next, dt_s, inputs)?;
        cx.checkpoint().map_err(|_| ExteriorObserverError::Cancelled)?;
        new.clear();
        new.extend_from_slice(&next);
        outputs.copy_from_slice(&out_vals);
        Ok(Proposal::Step(receipt))
    }

    fn encode_state(&self, state: &Vec<f64>, words: &mut Vec<u64>) -> bool {
        if state.len() != self.load.state_dim() || state.iter().any(|v| !v.is_finite()) {
            return false;
        }
        for &v in state {
            words.push(v.to_bits());
        }
        true
    }

    fn decode_state(&self, words: &[u64]) -> Option<Vec<f64>> {
        if words.len() != self.load.state_dim() {
            return None;
        }
        let out: Vec<f64> = words.iter().map(|&w| f64::from_bits(w)).collect();
        if out.iter().any(|v| !v.is_finite()) {
            return None;
        }
        Some(out)
    }

    fn identity_words(&self, words: &mut Vec<u64>) {
        let ss = &self.load.state_space;
        words.push(ss.n as u64);
        words.push(ss.ports as u64);
        for &v in ss
            .a
            .iter()
            .chain(&ss.b)
            .chain(&ss.c)
            .chain(&ss.d)
            .chain(&self.load.kyp.storage_p)
        {
            words.push(v.to_bits());
        }
    }
}

impl PortTangent for ExteriorRadiationComponent {
    fn jvp(
        &self,
        old: &Vec<f64>,
        dt_s: f64,
        inputs: &[f64],
        d_inputs: &[f64],
        d_outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), ExteriorObserverError> {
        cx.checkpoint().map_err(|_| ExteriorObserverError::Cancelled)?;
        self.validate_call(old, dt_s, inputs)?;
        let p = self.power_width;
        if d_inputs.len() != p + 1 || d_outputs.len() != p + 1 {
            return Err(ExteriorObserverError::Invalid {
                what: "jvp tangent slice length mismatch",
            });
        }
        if d_inputs.iter().any(|v| !v.is_finite()) {
            return Err(ExteriorObserverError::NonFinite {
                what: "d_inputs in jvp",
            });
        }
        let ss = &self.load.state_space;
        let n = ss.n;
        let next = self.solve_midpoint_state(old, dt_s, &inputs[..p])?;
        let mid: Vec<f64> = old.iter().zip(&next).map(|(&a, &b)| 0.5 * (a + b)).collect();

        // dx_mid = (dt/2) * (I - dt/2 A)^{-1} B * du_power.
        let du_power = &d_inputs[..p];
        let mut rhs = mat_vec(&ss.b, n, p, du_power);
        for v in &mut rhs {
            *v *= 0.5 * dt_s;
        }
        let fac = self.factor_midpoint(dt_s)?;
        fac.solve(&mut rhs);
        let dx_mid = rhs;

        let c_dx = mat_vec(&ss.c, p, n, &dx_mid);
        let d_du = mat_vec(&ss.d, p, p, du_power);
        let mut staged = vec![0.0; p + 1];
        for i in 0..p {
            staged[i] = c_dx[i] + d_du[i];
        }
        // d(-P_rad) = -(grad_x . dx_mid + grad_u . du_power).
        let (grad_x, grad_u) = self.kyp_gradient(&mid, &inputs[..p]);
        staged[p] = -(dot(&grad_x, &dx_mid) + dot(&grad_u, du_power));
        if staged.iter().any(|v| !v.is_finite()) {
            return Err(ExteriorObserverError::NonFinite {
                what: "jvp output",
            });
        }
        d_outputs.copy_from_slice(&staged);
        Ok(())
    }

    fn vjp(
        &self,
        old: &Vec<f64>,
        dt_s: f64,
        inputs: &[f64],
        bar_outputs: &[f64],
        bar_inputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), ExteriorObserverError> {
        cx.checkpoint().map_err(|_| ExteriorObserverError::Cancelled)?;
        self.validate_call(old, dt_s, inputs)?;
        let p = self.power_width;
        if bar_outputs.len() != p + 1 || bar_inputs.len() != p + 1 {
            return Err(ExteriorObserverError::Invalid {
                what: "vjp cotangent slice length mismatch",
            });
        }
        if bar_outputs.iter().any(|v| !v.is_finite()) {
            return Err(ExteriorObserverError::NonFinite {
                what: "bar_outputs in vjp",
            });
        }
        let ss = &self.load.state_space;
        let n = ss.n;
        let next = self.solve_midpoint_state(old, dt_s, &inputs[..p])?;
        let mid: Vec<f64> = old.iter().zip(&next).map(|(&a, &b)| 0.5 * (a + b)).collect();
        let (grad_x, grad_u) = self.kyp_gradient(&mid, &inputs[..p]);
        let bar_y = &bar_outputs[..p];
        let bar_heat = bar_outputs[p];

        // g_x = C^T bar_y - bar_heat * grad_x.
        let ct_by = mat_t_vec(&ss.c, p, n, bar_y);
        let mut adj_rhs: Vec<f64> = ct_by
            .iter()
            .zip(&grad_x)
            .map(|(&a, &gx)| 0.5 * dt_s * (a - bar_heat * gx))
            .collect();
        let fac = self.factor_midpoint(dt_s)?;
        fac.solve_transpose(&mut adj_rhs);

        let bt_w = mat_t_vec(&ss.b, n, p, &adj_rhs);
        let dt_by = mat_t_vec(&ss.d, p, p, bar_y);
        let mut staged = vec![0.0; p + 1];
        for i in 0..p {
            staged[i] = dt_by[i] - bar_heat * grad_u[i] + bt_w[i];
        }
        staged[p] = 0.0; // temperature does not affect outputs
        if staged.iter().any(|v| !v.is_finite()) {
            return Err(ExteriorObserverError::NonFinite {
                what: "vjp output",
            });
        }
        bar_inputs.copy_from_slice(&staged);
        Ok(())
    }
}

impl StageResidual for ExteriorRadiationComponent {
    fn unknowns(&self) -> usize {
        self.load.state_dim()
    }

    fn initial_guess(
        &self,
        old: &Vec<f64>,
        _dt_s: f64,
        _inputs: &[f64],
        z: &mut [f64],
    ) -> Result<(), ExteriorObserverError> {
        if old.len() != z.len() {
            return Err(ExteriorObserverError::Invalid {
                what: "initial_guess length mismatch",
            });
        }
        z.copy_from_slice(old);
        Ok(())
    }

    fn residual(
        &self,
        old: &Vec<f64>,
        dt_s: f64,
        inputs: &[f64],
        z: &[f64],
        residual: &mut [f64],
        outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), ExteriorObserverError> {
        cx.checkpoint().map_err(|_| ExteriorObserverError::Cancelled)?;
        self.validate_call(old, dt_s, inputs)?;
        let n = self.load.state_dim();
        let p = self.power_width;
        if z.len() != n || residual.len() != n || outputs.len() != p + 1 {
            return Err(ExteriorObserverError::Invalid {
                what: "stage residual slice length mismatch",
            });
        }
        if z.iter().any(|v| !v.is_finite()) {
            return Err(ExteriorObserverError::NonFinite {
                what: "stage z",
            });
        }
        let ss = &self.load.state_space;
        let u_power = &inputs[..p];
        let mid: Vec<f64> = old.iter().zip(z).map(|(&a, &b)| 0.5 * (a + b)).collect();
        let a_mid = mat_vec(&ss.a, n, n, &mid);
        let b_u = mat_vec(&ss.b, n, p, u_power);
        for i in 0..n {
            residual[i] = (z[i] - old[i]) - dt_s * (a_mid[i] + b_u[i]);
        }
        let c_mid = mat_vec(&ss.c, p, n, &mid);
        let d_u = mat_vec(&ss.d, p, p, u_power);
        for i in 0..p {
            outputs[i] = c_mid[i] + d_u[i];
        }
        outputs[p] = -self.load.radiated_power_w(&mid, u_power);
        Ok(())
    }

    fn jvp_z(
        &self,
        old: &Vec<f64>,
        dt_s: f64,
        inputs: &[f64],
        z: &[f64],
        dz: &[f64],
        d_residual: &mut [f64],
        d_outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), ExteriorObserverError> {
        cx.checkpoint().map_err(|_| ExteriorObserverError::Cancelled)?;
        self.validate_call(old, dt_s, inputs)?;
        let n = self.load.state_dim();
        let p = self.power_width;
        if z.len() != n || dz.len() != n || d_residual.len() != n || d_outputs.len() != p + 1 {
            return Err(ExteriorObserverError::Invalid {
                what: "stage jvp_z slice length mismatch",
            });
        }
        if z.iter().chain(dz).any(|v| !v.is_finite()) {
            return Err(ExteriorObserverError::NonFinite {
                what: "stage jvp_z inputs",
            });
        }
        let ss = &self.load.state_space;
        let a_dz = mat_vec(&ss.a, n, n, dz);
        let half_dt = 0.5 * dt_s;
        for i in 0..n {
            d_residual[i] = dz[i] - half_dt * a_dz[i];
        }
        let c_dz = mat_vec(&ss.c, p, n, dz);
        for i in 0..p {
            d_outputs[i] = 0.5 * c_dz[i];
        }
        let mid: Vec<f64> = old.iter().zip(z).map(|(&a, &b)| 0.5 * (a + b)).collect();
        let (grad_x, _) = self.kyp_gradient(&mid, &inputs[..p]);
        d_outputs[p] = -0.5 * dot(&grad_x, dz);
        Ok(())
    }

    fn vjp_z(
        &self,
        old: &Vec<f64>,
        dt_s: f64,
        inputs: &[f64],
        z: &[f64],
        bar_residual: &[f64],
        bar_outputs: &[f64],
        bar_z: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), ExteriorObserverError> {
        cx.checkpoint().map_err(|_| ExteriorObserverError::Cancelled)?;
        self.validate_call(old, dt_s, inputs)?;
        let n = self.load.state_dim();
        let p = self.power_width;
        if z.len() != n
            || bar_residual.len() != n
            || bar_outputs.len() != p + 1
            || bar_z.len() != n
        {
            return Err(ExteriorObserverError::Invalid {
                what: "stage vjp_z slice length mismatch",
            });
        }
        if z.iter()
            .chain(bar_residual)
            .chain(bar_outputs)
            .any(|v| !v.is_finite())
        {
            return Err(ExteriorObserverError::NonFinite {
                what: "stage vjp_z inputs",
            });
        }
        let ss = &self.load.state_space;
        let at_br = mat_t_vec(&ss.a, n, n, bar_residual);
        let ct_by = mat_t_vec(&ss.c, p, n, &bar_outputs[..p]);
        let mid: Vec<f64> = old.iter().zip(z).map(|(&a, &b)| 0.5 * (a + b)).collect();
        let (grad_x, _) = self.kyp_gradient(&mid, &inputs[..p]);
        let half_dt = 0.5 * dt_s;
        let bar_heat = bar_outputs[p];
        for i in 0..n {
            bar_z[i] =
                bar_residual[i] - half_dt * at_br[i] + 0.5 * ct_by[i] - 0.5 * bar_heat * grad_x[i];
        }
        Ok(())
    }

    fn accept(
        &self,
        old: &Vec<f64>,
        dt_s: f64,
        inputs: &[f64],
        z: &[f64],
        new: &mut Vec<f64>,
        _cx: &Cx<'_>,
    ) -> Result<Receipt, ExteriorObserverError> {
        self.validate_call(old, dt_s, inputs)?;
        if z.len() != self.load.state_dim() || z.iter().any(|v| !v.is_finite()) {
            return Err(ExteriorObserverError::Invalid {
                what: "invalid stage z in accept",
            });
        }
        let (_, receipt) = self.eval_outputs_and_receipt(old, z, dt_s, inputs)?;
        if receipt.residual > receipt.tolerance {
            return Err(ExteriorObserverError::Invalid {
                what: "stage z residual exceeds tolerance in accept",
            });
        }
        new.clear();
        new.extend_from_slice(z);
        Ok(receipt)
    }
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn mat_vec(a: &[f64], nrows: usize, ncols: usize, x: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0; nrows];
    for i in 0..nrows {
        let mut acc = 0.0;
        for j in 0..ncols {
            acc = a[i * ncols + j].mul_add(x[j], acc);
        }
        out[i] = acc;
    }
    out
}

fn mat_t_vec(a: &[f64], nrows: usize, ncols: usize, y: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0; ncols];
    for i in 0..nrows {
        let yi = y[i];
        for j in 0..ncols {
            out[j] = a[i * ncols + j].mul_add(yi, out[j]);
        }
    }
    out
}

fn abs_quad_dense(p_mat: &[f64], n: usize, x: &[f64]) -> f64 {
    let mut total = 0.0_f64;
    for i in 0..n {
        let xi = x[i].abs();
        if xi == 0.0 {
            continue;
        }
        let mut row_abs = 0.0_f64;
        for j in 0..n {
            row_abs = p_mat[i * n + j].abs().mul_add(x[j].abs(), row_abs);
        }
        total = xi.mul_add(row_abs, total);
    }
    0.5 * total
}
