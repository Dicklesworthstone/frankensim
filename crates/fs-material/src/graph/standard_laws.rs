//! Standard constitutive-law registry factories for [`LawRegistry`].
//!
//! Registers all core component constitutive families requested by bead
//! `frankensim-rc-1109-root-3gc12.11.4` (Do 1):
//! 1. Hyperelastic solids (`neo-hookean-log`, `mooney-rivlin-decoupled`,
//!    `gent-decoupled`, `ogden-decoupled`, `hgo-dispersed` via
//!    [`crate::hyper::cards::register_hyperelastic_laws`])
//! 2. Linear isotropic elastic solid (`isotropic-linear-elastic`)
//! 3. Viscoelastic Generalized-Maxwell / Prony solid (`prony-viscoelastic-1d`)
//! 4. Thermal conductivity (`fourier-thermal-conduction`)
//! 5. Thermal heat capacity (`sensible-heat-capacity`)
//! 6. VFT liquid viscosity (`vft-viscosity`)
//! 7. Stribeck friction curve (`stribeck-friction`)
//! 8. Pressure-dependent thermal contact conductance (`thermal-contact-conductance`)
//! 9. Temperature-dependent electrical resistivity (`linear-ohmic-resistivity`)
//! 10. Anhysteretic Langevin magnetisation (`langevin-magnetization`)
//! 11. Calorically perfect ideal gas (`ideal-gas-eos`)
//! 12. Piecewise enthalpy phase change (`enthalpy-phase-change`)
//!
//! Every node validates its [`ConstitutiveModelCard`] strictly, rejects
//! unknown or misdimensioned parameters, enforces `card.validity` on live
//! state evaluation (typed [`GraphError`] refusal rather than extrapolation),
//! and provides an analytic consistent tangent verified against finite
//! differences.

use std::collections::BTreeSet;

use fs_matdb::{ConstitutiveModelCard, InitialStatePolicy, LawId};
use fs_math::det;
use fs_qty::Dims;

use crate::elastic::{IsotropicElastic, bulk_shear_stiffness};
use crate::graph::{
    Differentiability, EnergyBehavior, GraphError, LawNode, LawRegistry, NodeDeclaration,
    NodeOutput, NodeRole, Port, TimeParity,
};
use crate::visco::PronyRamp;

const ONE: Dims = Dims([0, 0, 0, 0, 0, 0]);
const PA: Dims = Dims([-1, 1, -2, 0, 0, 0]);
const SEC: Dims = Dims([0, 0, 1, 0, 0, 0]);
const INV_SEC: Dims = Dims([0, 0, -1, 0, 0, 0]);
const KELVIN: Dims = Dims([0, 0, 0, 1, 0, 0]);
const INV_KELVIN: Dims = Dims([0, 0, 0, -1, 0, 0]);
const K_PER_M: Dims = Dims([-1, 0, 0, 1, 0, 0]);
const W_PER_M_K: Dims = Dims([1, 1, -3, -1, 0, 0]);
const W_PER_M_K2: Dims = Dims([1, 1, -3, -2, 0, 0]);
const W_PER_M2: Dims = Dims([0, 1, -3, 0, 0, 0]);
const W_PER_M2_K: Dims = Dims([0, 1, -3, -1, 0, 0]);
const KG_PER_M3: Dims = Dims([-3, 1, 0, 0, 0, 0]);
const J_PER_KG: Dims = Dims([2, 0, -2, 0, 0, 0]);
const J_PER_KG_K: Dims = Dims([2, 0, -2, -1, 0, 0]);
const J_PER_KG_K2: Dims = Dims([2, 0, -2, -2, 0, 0]);
const J_PER_M3: Dims = Dims([-1, 1, -2, 0, 0, 0]);
const PA_S: Dims = Dims([-1, 1, -1, 0, 0, 0]);
const M_PER_S: Dims = Dims([1, 0, -1, 0, 0, 0]);
const OHM_M: Dims = Dims([3, 1, -3, 0, -2, 0]);
const V_PER_M: Dims = Dims([1, 1, -3, 0, -1, 0]);
const A_PER_M2: Dims = Dims([-2, 0, 0, 0, 1, 0]);
const A_PER_M: Dims = Dims([-1, 0, 0, 0, 1, 0]);
const TESLA: Dims = Dims([0, 1, -2, 0, -1, 0]);

const MU_0: f64 = 4.0 * std::f64::consts::PI * 1e-7;
const MAX_PRONY_BRANCHES: usize = 8;

/// All sixteen version-1 law identifiers registered by [`register_standard_laws`].
pub const STANDARD_LAW_IDS: [&str; 16] = [
    "neo-hookean-log",
    "mooney-rivlin-decoupled",
    "gent-decoupled",
    "ogden-decoupled",
    "hgo-dispersed",
    "isotropic-linear-elastic",
    "prony-viscoelastic-1d",
    "fourier-thermal-conduction",
    "sensible-heat-capacity",
    "vft-viscosity",
    "stribeck-friction",
    "thermal-contact-conductance",
    "linear-ohmic-resistivity",
    "langevin-magnetization",
    "ideal-gas-eos",
    "enthalpy-phase-change",
];

/// Register all standard v1 constitutive laws (hyperelastic, linear elastic,
/// viscoelastic Prony, Fourier thermal conduction, sensible heat capacity, VFT
/// viscosity, Stribeck friction, thermal contact conductance, linear Ohmic
/// resistivity, Langevin magnetisation, ideal gas EOS, and enthalpy phase
/// change) into `registry`.
pub fn register_standard_laws(registry: &mut LawRegistry) {
    crate::hyper::cards::register_hyperelastic_laws(registry);
    let entries: [(&str, crate::graph::NodeFactory); 11] = [
        ("isotropic-linear-elastic", LinearElasticNode::from_card),
        ("prony-viscoelastic-1d", PronyViscoelasticNode::from_card),
        (
            "fourier-thermal-conduction",
            FourierConductionNode::from_card,
        ),
        ("sensible-heat-capacity", SensibleHeatNode::from_card),
        ("vft-viscosity", VftViscosityNode::from_card),
        ("stribeck-friction", StribeckFrictionNode::from_card),
        (
            "thermal-contact-conductance",
            ContactConductanceNode::from_card,
        ),
        ("linear-ohmic-resistivity", OhmicResistivityNode::from_card),
        (
            "langevin-magnetization",
            LangevinMagnetizationNode::from_card,
        ),
        ("ideal-gas-eos", IdealGasEosNode::from_card),
        ("enthalpy-phase-change", EnthalpyPhaseChangeNode::from_card),
    ];
    for (name, factory) in entries {
        registry.register(&LawId(name.to_string()), 1, factory);
    }
}

/// Build a [`LawRegistry`] pre-populated via [`register_standard_laws`].
#[must_use]
pub fn standard_law_registry() -> LawRegistry {
    let mut registry = LawRegistry::new();
    register_standard_laws(&mut registry);
    registry
}

struct CardParams<'a> {
    card: &'a ConstitutiveModelCard,
    consumed: BTreeSet<String>,
}

impl<'a> CardParams<'a> {
    fn open(card: &'a ConstitutiveModelCard, expected_law: &str) -> Result<Self, GraphError> {
        card.validate()?;
        if card.law.0 != expected_law {
            return Err(card_mismatch(
                expected_law,
                "card law id does not match factory",
            ));
        }
        if card.law_version != 1
            || card.state_schema_version != 1
            || card.initial_state != InitialStatePolicy::ZeroInternalState
        {
            return Err(card_mismatch(
                expected_law,
                "standard laws require law_version=1, state_schema_version=1 and ZeroInternalState",
            ));
        }
        Ok(Self {
            card,
            consumed: BTreeSet::new(),
        })
    }

    fn req(&mut self, name: &str, dims: Dims) -> Result<f64, GraphError> {
        let param = self
            .card
            .parameters
            .get(name)
            .ok_or_else(|| GraphError::MissingParameter {
                law: self.card.law.0.clone(),
                parameter: name.to_string(),
            })?;
        if param.dims != dims || !param.value.is_finite() {
            return Err(card_mismatch(
                &self.card.law.0,
                "parameter dimension mismatch or nonfinite value",
            ));
        }
        self.consumed.insert(name.to_string());
        Ok(param.value)
    }

    fn req_pos(&mut self, name: &str, dims: Dims) -> Result<f64, GraphError> {
        let value = self.req(name, dims)?;
        if value <= 0.0 {
            return Err(card_mismatch(
                &self.card.law.0,
                "parameter must be strictly positive",
            ));
        }
        Ok(value)
    }

    fn req_nonneg(&mut self, name: &str, dims: Dims) -> Result<f64, GraphError> {
        let value = self.req(name, dims)?;
        if value < 0.0 {
            return Err(card_mismatch(
                &self.card.law.0,
                "parameter must be nonnegative",
            ));
        }
        Ok(value)
    }

    fn finish(self) -> Result<(), GraphError> {
        if self.consumed.len() != self.card.parameters.len() {
            return Err(card_mismatch(
                &self.card.law.0,
                "unrecognized card parameters are refused",
            ));
        }
        Ok(())
    }
}

fn card_mismatch(law: &str, obligation: &'static str) -> GraphError {
    GraphError::CardMismatch {
        law: law.to_string(),
        obligation,
    }
}

fn port(name: &str, dims: Dims, parity: TimeParity) -> Port {
    Port {
        name: name.to_string(),
        dims,
        parity,
    }
}

fn check_arity(
    law: &str,
    state: &[f64],
    exp_state: usize,
    inputs: &[f64],
    exp_inputs: usize,
) -> Result<(), GraphError> {
    if state.len() != exp_state {
        return Err(GraphError::ArityMismatch {
            node: law.to_string(),
            which: "state",
            expected: exp_state,
            found: state.len(),
        });
    }
    if inputs.len() != exp_inputs {
        return Err(GraphError::ArityMismatch {
            node: law.to_string(),
            which: "inputs",
            expected: exp_inputs,
            found: inputs.len(),
        });
    }
    for &v in state.iter().chain(inputs.iter()) {
        if !v.is_finite() {
            return Err(GraphError::NonFinite {
                node: law.to_string(),
                field: "state or input",
                bits: v.to_bits(),
            });
        }
    }
    Ok(())
}

fn require_bound(
    card: &ConstitutiveModelCard,
    axis: &str,
    ref_val: f64,
) -> Result<(f64, f64), GraphError> {
    let Some((lo, hi)) = card.validity.bound(axis) else {
        return Err(card_mismatch(
            &card.law.0,
            "card validity is missing required axis bound",
        ));
    };
    if !(lo.is_finite() && hi.is_finite() && lo <= hi && ref_val >= lo && ref_val <= hi) {
        return Err(card_mismatch(
            &card.law.0,
            "reference state lies outside declared validity bounds",
        ));
    }
    Ok((lo, hi))
}

fn check_in_bounds(law: &str, value: f64, bounds: (f64, f64)) -> Result<(), GraphError> {
    if !value.is_finite() || value < bounds.0 || value > bounds.1 {
        return Err(card_mismatch(
            law,
            "live state left declared card validity domain",
        ));
    }
    Ok(())
}

/* -------------------------------------------------------------------------- */
/* 1. Linear isotropic elastic solid (Mandel 6-vector, symmetric SPD C)       */
/* -------------------------------------------------------------------------- */

struct LinearElasticNode {
    declaration: NodeDeclaration,
    stiffness: [[f64; 6]; 6],
    strain_limit: f64,
}

impl LinearElasticNode {
    const LAW: &'static str = "isotropic-linear-elastic";

    fn from_card(card: &ConstitutiveModelCard) -> Result<Box<dyn LawNode>, GraphError> {
        let mut p = CardParams::open(card, Self::LAW)?;
        let youngs = p.req_pos("young_modulus", PA)?;
        let poisson = p.req("poisson_ratio", ONE)?;
        let strain_limit = p.req_pos("strain_limit", ONE)?;
        p.finish()?;
        let iso = IsotropicElastic::new(youngs, poisson, strain_limit)
            .map_err(|_| card_mismatch(Self::LAW, "inadmissible isotropic elastic parameters"))?;
        let (lambda, mu) = iso.lame();
        let bulk = lambda + (2.0 / 3.0) * mu;
        let stiffness = bulk_shear_stiffness(bulk, mu);
        let names = ["xx", "yy", "zz", "xy", "yz", "zx"];
        Ok(Box::new(Self {
            declaration: NodeDeclaration {
                law: card.law.clone(),
                law_version: 1,
                role: NodeRole::InternalMemory,
                inputs: names
                    .iter()
                    .map(|c| port(&format!("eps_{c}"), ONE, TimeParity::Even))
                    .collect(),
                outputs: names
                    .iter()
                    .map(|c| port(&format!("sigma_{c}"), PA, TimeParity::Even))
                    .collect(),
                state_slots: Vec::new(),
                state_schema_version: 1,
                calibration: card.validity.clone(),
                differentiability: Differentiability::Smooth,
                energy: EnergyBehavior::FreeEnergyStorage,
                tangent_claimed: true,
            },
            stiffness,
            strain_limit,
        }))
    }

    fn check_strain(&self, state: &[f64], inputs: &[f64]) -> Result<(), GraphError> {
        check_arity(Self::LAW, state, 0, inputs, 6)?;
        let norm2: f64 = inputs.iter().map(|v| v * v).sum();
        if norm2.sqrt() > self.strain_limit {
            return Err(card_mismatch(
                Self::LAW,
                "strain magnitude exceeds strain_limit",
            ));
        }
        Ok(())
    }
}

impl LawNode for LinearElasticNode {
    fn declaration(&self) -> &NodeDeclaration {
        &self.declaration
    }

    fn evaluate(&self, state: &[f64], inputs: &[f64]) -> Result<NodeOutput, GraphError> {
        self.check_strain(state, inputs)?;
        let outputs: Vec<f64> = self
            .stiffness
            .iter()
            .map(|row| row.iter().zip(inputs).map(|(&c, &e)| c * e).sum())
            .collect();
        Ok(NodeOutput {
            outputs,
            next_state: Vec::new(),
            dissipation_rate: None,
        })
    }

    fn tangent(&self, state: &[f64], inputs: &[f64]) -> Option<Vec<f64>> {
        self.check_strain(state, inputs).ok()?;
        Some(self.stiffness.iter().flatten().copied().collect())
    }

    fn free_energy(&self, state: &[f64], inputs: &[f64]) -> Option<f64> {
        self.check_strain(state, inputs).ok()?;
        let energy: f64 = self
            .stiffness
            .iter()
            .zip(inputs)
            .map(|(row, &ei)| {
                let row_dot: f64 = row.iter().zip(inputs).map(|(&c, &ej)| c * ej).sum();
                0.5 * ei * row_dot
            })
            .sum();
        energy.is_finite().then_some(energy)
    }
}

/* -------------------------------------------------------------------------- */
/* 2. 1-D Generalized Maxwell / Prony viscoelastic solid                      */
/* -------------------------------------------------------------------------- */

struct PronyViscoelasticNode {
    declaration: NodeDeclaration,
    e_inf: f64,
    dt: f64,
    strain_limit: f64,
    branches: Vec<(f64, PronyRamp)>,
    tangent_modulus: f64,
}

impl PronyViscoelasticNode {
    const LAW: &'static str = "prony-viscoelastic-1d";

    fn from_card(card: &ConstitutiveModelCard) -> Result<Box<dyn LawNode>, GraphError> {
        let mut p = CardParams::open(card, Self::LAW)?;
        let e_inf = p.req_nonneg("e_inf", PA)?;
        let dt = p.req_pos("dt", SEC)?;
        let strain_limit = p.req_pos("strain_limit", ONE)?;
        let count_f = p.req("term_count", ONE)?;
        if count_f < 1.0 || count_f > MAX_PRONY_BRANCHES as f64 || count_f.fract() != 0.0 {
            return Err(card_mismatch(
                Self::LAW,
                "term_count must be an integer in 1..=8",
            ));
        }
        let count = count_f as usize;
        let mut branches = Vec::with_capacity(count);
        let mut tangent_modulus = e_inf;
        for i in 0..count {
            let e_i = p.req_pos(&format!("e_{i}"), PA)?;
            let tau_i = p.req_pos(&format!("tau_{i}"), SEC)?;
            let ramp = PronyRamp::new(dt / tau_i);
            let (q_unit, _, _) = ramp.apply(0.0, 1.0);
            tangent_modulus += e_i * q_unit;
            branches.push((e_i, ramp));
        }
        p.finish()?;
        let mut state_slots = Vec::with_capacity(1 + count);
        state_slots.push("eps_prev".to_string());
        for i in 0..count {
            state_slots.push(format!("q_{i}"));
        }
        Ok(Box::new(Self {
            declaration: NodeDeclaration {
                law: card.law.clone(),
                law_version: 1,
                role: NodeRole::InternalMemory,
                inputs: vec![port("eps", ONE, TimeParity::Even)],
                outputs: vec![port("sigma", PA, TimeParity::Even)],
                state_slots,
                state_schema_version: 1,
                calibration: card.validity.clone(),
                differentiability: Differentiability::Smooth,
                energy: EnergyBehavior::StorageAndDissipation,
                tangent_claimed: true,
            },
            e_inf,
            dt,
            strain_limit,
            branches,
            tangent_modulus,
        }))
    }

    fn step(&self, state: &[f64], inputs: &[f64]) -> Result<(f64, Vec<f64>, f64, f64), GraphError> {
        check_arity(Self::LAW, state, 1 + self.branches.len(), inputs, 1)?;
        let eps = inputs[0];
        if eps.abs() > self.strain_limit {
            return Err(card_mismatch(
                Self::LAW,
                "strain exceeds declared strain_limit",
            ));
        }
        let delta = eps - state[0];
        let mut next_state = Vec::with_capacity(state.len());
        next_state.push(eps);
        let mut sigma = self.e_inf * eps;
        let mut psi = 0.5 * self.e_inf * eps * eps;
        let mut loss_energy = 0.0;
        for (i, &(e_i, ref ramp)) in self.branches.iter().enumerate() {
            let (q_end, _, loss) = ramp.apply(state[1 + i], delta);
            next_state.push(q_end);
            sigma += e_i * q_end;
            psi += 0.5 * e_i * q_end * q_end;
            loss_energy += e_i * loss;
        }
        let dissipation_rate = (loss_energy / self.dt).max(0.0);
        Ok((sigma, next_state, psi, dissipation_rate))
    }
}

impl LawNode for PronyViscoelasticNode {
    fn declaration(&self) -> &NodeDeclaration {
        &self.declaration
    }

    fn evaluate(&self, state: &[f64], inputs: &[f64]) -> Result<NodeOutput, GraphError> {
        let (sigma, next_state, _, dissipation_rate) = self.step(state, inputs)?;
        Ok(NodeOutput {
            outputs: vec![sigma],
            next_state,
            dissipation_rate: Some(dissipation_rate),
        })
    }

    fn tangent(&self, state: &[f64], inputs: &[f64]) -> Option<Vec<f64>> {
        self.step(state, inputs).ok()?;
        Some(vec![self.tangent_modulus])
    }

    fn free_energy(&self, state: &[f64], inputs: &[f64]) -> Option<f64> {
        let (_, _, psi, _) = self.step(state, inputs).ok()?;
        psi.is_finite().then_some(psi)
    }
}

/* -------------------------------------------------------------------------- */
/* 3. Fourier thermal conduction with linear temperature dependence k(T)      */
/* -------------------------------------------------------------------------- */

struct FourierConductionNode {
    declaration: NodeDeclaration,
    k_ref: f64,
    dk_dt: f64,
    t_ref: f64,
    t_bounds: (f64, f64),
}

impl FourierConductionNode {
    const LAW: &'static str = "fourier-thermal-conduction";

    fn from_card(card: &ConstitutiveModelCard) -> Result<Box<dyn LawNode>, GraphError> {
        let mut p = CardParams::open(card, Self::LAW)?;
        let k_ref = p.req_pos("k_ref", W_PER_M_K)?;
        let dk_dt = p.req("dk_dT", W_PER_M_K2)?;
        let t_ref = p.req_pos("T_ref", KELVIN)?;
        p.finish()?;
        let t_bounds = require_bound(card, "T", t_ref)?;
        if t_bounds.0 <= 0.0
            || k_ref + dk_dt * (t_bounds.0 - t_ref) <= 0.0
            || k_ref + dk_dt * (t_bounds.1 - t_ref) <= 0.0
        {
            return Err(card_mismatch(
                Self::LAW,
                "conductivity must stay strictly positive over the entire T domain",
            ));
        }
        Ok(Box::new(Self {
            declaration: NodeDeclaration {
                law: card.law.clone(),
                law_version: 1,
                role: NodeRole::BulkTransport,
                inputs: vec![
                    port("delta_T", KELVIN, TimeParity::Even),
                    port("grad_T_x", K_PER_M, TimeParity::Even),
                    port("grad_T_y", K_PER_M, TimeParity::Even),
                    port("grad_T_z", K_PER_M, TimeParity::Even),
                ],
                outputs: vec![
                    port("q_x", W_PER_M2, TimeParity::Odd),
                    port("q_y", W_PER_M2, TimeParity::Odd),
                    port("q_z", W_PER_M2, TimeParity::Odd),
                    port("k", W_PER_M_K, TimeParity::Even),
                ],
                state_slots: Vec::new(),
                state_schema_version: 1,
                calibration: card.validity.clone(),
                differentiability: Differentiability::Smooth,
                energy: EnergyBehavior::NonNegativeDissipation,
                tangent_claimed: true,
            },
            k_ref,
            dk_dt,
            t_ref,
            t_bounds,
        }))
    }

    fn eval_k(&self, state: &[f64], inputs: &[f64]) -> Result<f64, GraphError> {
        check_arity(Self::LAW, state, 0, inputs, 4)?;
        let temp = self.t_ref + inputs[0];
        check_in_bounds(Self::LAW, temp, self.t_bounds)?;
        Ok(self.k_ref + self.dk_dt * inputs[0])
    }
}

impl LawNode for FourierConductionNode {
    fn declaration(&self) -> &NodeDeclaration {
        &self.declaration
    }

    fn evaluate(&self, state: &[f64], inputs: &[f64]) -> Result<NodeOutput, GraphError> {
        let k = self.eval_k(state, inputs)?;
        let (gx, gy, gz) = (inputs[1], inputs[2], inputs[3]);
        let dissipation = k * (gx * gx + gy * gy + gz * gz);
        Ok(NodeOutput {
            outputs: vec![-k * gx, -k * gy, -k * gz, k],
            next_state: Vec::new(),
            dissipation_rate: Some(dissipation),
        })
    }

    fn tangent(&self, state: &[f64], inputs: &[f64]) -> Option<Vec<f64>> {
        let k = self.eval_k(state, inputs).ok()?;
        let (gx, gy, gz) = (inputs[1], inputs[2], inputs[3]);
        Some(vec![
            -self.dk_dt * gx,
            -k,
            0.0,
            0.0,
            -self.dk_dt * gy,
            0.0,
            -k,
            0.0,
            -self.dk_dt * gz,
            0.0,
            0.0,
            -k,
            self.dk_dt,
            0.0,
            0.0,
            0.0,
        ])
    }
}

/* -------------------------------------------------------------------------- */
/* 4. Sensible heat capacity / volumetric caloric storage                     */
/* -------------------------------------------------------------------------- */

struct SensibleHeatNode {
    declaration: NodeDeclaration,
    rho: f64,
    cp_ref: f64,
    dcp_dt: f64,
    t_ref: f64,
    t_bounds: (f64, f64),
}

impl SensibleHeatNode {
    const LAW: &'static str = "sensible-heat-capacity";

    fn from_card(card: &ConstitutiveModelCard) -> Result<Box<dyn LawNode>, GraphError> {
        let mut p = CardParams::open(card, Self::LAW)?;
        let rho = p.req_pos("density", KG_PER_M3)?;
        let cp_ref = p.req_pos("cp_ref", J_PER_KG_K)?;
        let dcp_dt = p.req("dcp_dT", J_PER_KG_K2)?;
        let t_ref = p.req_pos("T_ref", KELVIN)?;
        p.finish()?;
        let t_bounds = require_bound(card, "T", t_ref)?;
        if t_bounds.0 <= 0.0
            || cp_ref + dcp_dt * (t_bounds.0 - t_ref) <= 0.0
            || cp_ref + dcp_dt * (t_bounds.1 - t_ref) <= 0.0
        {
            return Err(card_mismatch(
                Self::LAW,
                "specific heat capacity must remain strictly positive over T domain",
            ));
        }
        Ok(Box::new(Self {
            declaration: NodeDeclaration {
                law: card.law.clone(),
                law_version: 1,
                role: NodeRole::InternalMemory,
                inputs: vec![port("delta_T", KELVIN, TimeParity::Even)],
                outputs: vec![port("delta_h_vol", J_PER_M3, TimeParity::Even)],
                state_slots: Vec::new(),
                state_schema_version: 1,
                calibration: card.validity.clone(),
                differentiability: Differentiability::Smooth,
                energy: EnergyBehavior::FreeEnergyStorage,
                tangent_claimed: true,
            },
            rho,
            cp_ref,
            dcp_dt,
            t_ref,
            t_bounds,
        }))
    }

    fn check_temp(&self, state: &[f64], inputs: &[f64]) -> Result<f64, GraphError> {
        check_arity(Self::LAW, state, 0, inputs, 1)?;
        check_in_bounds(Self::LAW, self.t_ref + inputs[0], self.t_bounds)?;
        Ok(inputs[0])
    }
}

impl LawNode for SensibleHeatNode {
    fn declaration(&self) -> &NodeDeclaration {
        &self.declaration
    }

    fn evaluate(&self, state: &[f64], inputs: &[f64]) -> Result<NodeOutput, GraphError> {
        let dt = self.check_temp(state, inputs)?;
        let h_vol = self.rho * (self.cp_ref * dt + 0.5 * self.dcp_dt * dt * dt);
        Ok(NodeOutput {
            outputs: vec![h_vol],
            next_state: Vec::new(),
            dissipation_rate: None,
        })
    }

    fn tangent(&self, state: &[f64], inputs: &[f64]) -> Option<Vec<f64>> {
        let dt = self.check_temp(state, inputs).ok()?;
        Some(vec![self.rho * (self.cp_ref + self.dcp_dt * dt)])
    }

    fn free_energy(&self, state: &[f64], inputs: &[f64]) -> Option<f64> {
        let dt = self.check_temp(state, inputs).ok()?;
        let psi =
            self.rho * (0.5 * self.cp_ref * dt * dt + (1.0 / 6.0) * self.dcp_dt * dt * dt * dt);
        psi.is_finite().then_some(psi)
    }
}

/* -------------------------------------------------------------------------- */
/* 5. Vogel-Fulcher-Tammann (VFT) dynamic viscosity                           */
/* -------------------------------------------------------------------------- */

struct VftViscosityNode {
    declaration: NodeDeclaration,
    mu_0: f64,
    b_kelvin: f64,
    t_0: f64,
    t_ref: f64,
    t_bounds: (f64, f64),
}

impl VftViscosityNode {
    const LAW: &'static str = "vft-viscosity";

    fn from_card(card: &ConstitutiveModelCard) -> Result<Box<dyn LawNode>, GraphError> {
        let mut p = CardParams::open(card, Self::LAW)?;
        let mu_0 = p.req_pos("mu_0", PA_S)?;
        let b_kelvin = p.req_pos("B", KELVIN)?;
        let t_0 = p.req_nonneg("T_0", KELVIN)?;
        let t_ref = p.req_pos("T_ref", KELVIN)?;
        p.finish()?;
        let t_bounds = require_bound(card, "T", t_ref)?;
        if t_bounds.0 <= t_0 {
            return Err(card_mismatch(
                Self::LAW,
                "lower temperature bound must strictly exceed VFT singularity T_0",
            ));
        }
        Ok(Box::new(Self {
            declaration: NodeDeclaration {
                law: card.law.clone(),
                law_version: 1,
                role: NodeRole::BulkTransport,
                inputs: vec![
                    port("delta_T", KELVIN, TimeParity::Even),
                    port("shear_rate", INV_SEC, TimeParity::Odd),
                ],
                outputs: vec![
                    port("shear_stress", PA, TimeParity::Odd),
                    port("viscosity", PA_S, TimeParity::Even),
                ],
                state_slots: Vec::new(),
                state_schema_version: 1,
                calibration: card.validity.clone(),
                differentiability: Differentiability::Smooth,
                energy: EnergyBehavior::NonNegativeDissipation,
                tangent_claimed: true,
            },
            mu_0,
            b_kelvin,
            t_0,
            t_ref,
            t_bounds,
        }))
    }

    fn eval_mu(&self, state: &[f64], inputs: &[f64]) -> Result<(f64, f64), GraphError> {
        check_arity(Self::LAW, state, 0, inputs, 2)?;
        let temp = self.t_ref + inputs[0];
        check_in_bounds(Self::LAW, temp, self.t_bounds)?;
        let denom = temp - self.t_0;
        let mu = self.mu_0 * det::exp(self.b_kelvin / denom);
        let dmu_dt = -mu * self.b_kelvin / (denom * denom);
        if !(mu.is_finite() && dmu_dt.is_finite()) {
            return Err(card_mismatch(Self::LAW, "VFT viscosity overflowed f64"));
        }
        Ok((mu, dmu_dt))
    }
}

impl LawNode for VftViscosityNode {
    fn declaration(&self) -> &NodeDeclaration {
        &self.declaration
    }

    fn evaluate(&self, state: &[f64], inputs: &[f64]) -> Result<NodeOutput, GraphError> {
        let (mu, _) = self.eval_mu(state, inputs)?;
        let gdot = inputs[1];
        let tau = mu * gdot;
        Ok(NodeOutput {
            outputs: vec![tau, mu],
            next_state: Vec::new(),
            dissipation_rate: Some(tau * gdot),
        })
    }

    fn tangent(&self, state: &[f64], inputs: &[f64]) -> Option<Vec<f64>> {
        let (mu, dmu_dt) = self.eval_mu(state, inputs).ok()?;
        let gdot = inputs[1];
        Some(vec![dmu_dt * gdot, mu, dmu_dt, 0.0])
    }
}

/* -------------------------------------------------------------------------- */
/* 6. Smooth Stribeck / Coulomb friction interface curve                      */
/* -------------------------------------------------------------------------- */

struct StribeckFrictionNode {
    declaration: NodeDeclaration,
    mu_k: f64,
    mu_s: f64,
    v_stribeck: f64,
    v_reg: f64,
    p_ref: f64,
    p_bounds: (f64, f64),
    v_bounds: (f64, f64),
}

impl StribeckFrictionNode {
    const LAW: &'static str = "stribeck-friction";

    fn from_card(card: &ConstitutiveModelCard) -> Result<Box<dyn LawNode>, GraphError> {
        let mut p = CardParams::open(card, Self::LAW)?;
        let mu_k = p.req_pos("mu_k", ONE)?;
        let mu_s = p.req_pos("mu_s", ONE)?;
        if mu_s < mu_k {
            return Err(card_mismatch(
                Self::LAW,
                "static friction mu_s must be >= mu_k",
            ));
        }
        let v_stribeck = p.req_pos("v_stribeck", M_PER_S)?;
        let v_reg = p.req_pos("v_reg", M_PER_S)?;
        let p_ref = p.req_pos("p_ref", PA)?;
        p.finish()?;
        let p_bounds = require_bound(card, "normal_pressure", p_ref)?;
        if p_bounds.0 < 0.0 {
            return Err(card_mismatch(
                Self::LAW,
                "normal_pressure lower bound must be >= 0",
            ));
        }
        let v_bounds = require_bound(card, "sliding_speed", 0.0)?;
        Ok(Box::new(Self {
            declaration: NodeDeclaration {
                law: card.law.clone(),
                law_version: 1,
                role: NodeRole::InterfaceLaw,
                inputs: vec![
                    port("delta_p", PA, TimeParity::Even),
                    port("sliding_velocity", M_PER_S, TimeParity::Odd),
                ],
                outputs: vec![
                    port("shear_traction", PA, TimeParity::Odd),
                    port("friction_coefficient", ONE, TimeParity::Even),
                ],
                state_slots: Vec::new(),
                state_schema_version: 1,
                calibration: card.validity.clone(),
                differentiability: Differentiability::Smooth,
                energy: EnergyBehavior::NonNegativeDissipation,
                tangent_claimed: true,
            },
            mu_k,
            mu_s,
            v_stribeck,
            v_reg,
            p_ref,
            p_bounds,
            v_bounds,
        }))
    }

    fn eval_state(
        &self,
        state: &[f64],
        inputs: &[f64],
    ) -> Result<(f64, f64, f64, f64, f64), GraphError> {
        check_arity(Self::LAW, state, 0, inputs, 2)?;
        let p_n = self.p_ref + inputs[0];
        let v = inputs[1];
        check_in_bounds(Self::LAW, p_n, self.p_bounds)?;
        check_in_bounds(Self::LAW, v.abs(), self.v_bounds)?;
        let ratio = v / self.v_stribeck;
        let exp_term = det::exp(-(ratio * ratio));
        let delta_mu = self.mu_s - self.mu_k;
        let mu = self.mu_k + delta_mu * exp_term;
        let dmu_dv = -2.0 * delta_mu * exp_term * v / (self.v_stribeck * self.v_stribeck);
        let denom2 = v * v + self.v_reg * self.v_reg;
        let denom = denom2.sqrt();
        let sgn = v / denom;
        let dsgn_dv = (self.v_reg * self.v_reg) / (denom2 * denom);
        Ok((p_n, mu, dmu_dv, sgn, dsgn_dv))
    }
}

impl LawNode for StribeckFrictionNode {
    fn declaration(&self) -> &NodeDeclaration {
        &self.declaration
    }

    fn evaluate(&self, state: &[f64], inputs: &[f64]) -> Result<NodeOutput, GraphError> {
        let (p_n, mu, _, sgn, _) = self.eval_state(state, inputs)?;
        let tau = mu * p_n * sgn;
        Ok(NodeOutput {
            outputs: vec![tau, mu],
            next_state: Vec::new(),
            dissipation_rate: Some((tau * inputs[1]).max(0.0)),
        })
    }

    fn tangent(&self, state: &[f64], inputs: &[f64]) -> Option<Vec<f64>> {
        let (p_n, mu, dmu_dv, sgn, dsgn_dv) = self.eval_state(state, inputs).ok()?;
        let dtau_dp = mu * sgn;
        let dtau_dv = p_n * (dmu_dv * sgn + mu * dsgn_dv);
        Some(vec![dtau_dp, dtau_dv, 0.0, dmu_dv])
    }
}

/* -------------------------------------------------------------------------- */
/* 7. Pressure-dependent thermal contact conductance h_c(p)                   */
/* -------------------------------------------------------------------------- */

struct ContactConductanceNode {
    declaration: NodeDeclaration,
    h_ref: f64,
    p_ref: f64,
    exponent: f64,
    p_bounds: (f64, f64),
}

impl ContactConductanceNode {
    const LAW: &'static str = "thermal-contact-conductance";

    fn from_card(card: &ConstitutiveModelCard) -> Result<Box<dyn LawNode>, GraphError> {
        let mut p = CardParams::open(card, Self::LAW)?;
        let h_ref = p.req_pos("h_ref", W_PER_M2_K)?;
        let p_ref = p.req_pos("p_ref", PA)?;
        let exponent = p.req_nonneg("pressure_exponent", ONE)?;
        p.finish()?;
        let p_bounds = require_bound(card, "normal_pressure", p_ref)?;
        if p_bounds.0 <= 0.0 {
            return Err(card_mismatch(
                Self::LAW,
                "normal_pressure lower bound must be strictly positive",
            ));
        }
        Ok(Box::new(Self {
            declaration: NodeDeclaration {
                law: card.law.clone(),
                law_version: 1,
                role: NodeRole::InterfaceLaw,
                inputs: vec![
                    port("delta_p", PA, TimeParity::Even),
                    port("temperature_jump", KELVIN, TimeParity::Even),
                ],
                outputs: vec![
                    port("heat_flux", W_PER_M2, TimeParity::Odd),
                    port("conductance", W_PER_M2_K, TimeParity::Even),
                ],
                state_slots: Vec::new(),
                state_schema_version: 1,
                calibration: card.validity.clone(),
                differentiability: Differentiability::Smooth,
                energy: EnergyBehavior::NonNegativeDissipation,
                tangent_claimed: true,
            },
            h_ref,
            p_ref,
            exponent,
            p_bounds,
        }))
    }

    fn eval_h(&self, state: &[f64], inputs: &[f64]) -> Result<(f64, f64), GraphError> {
        check_arity(Self::LAW, state, 0, inputs, 2)?;
        let p = self.p_ref + inputs[0];
        check_in_bounds(Self::LAW, p, self.p_bounds)?;
        let ratio = p / self.p_ref;
        let h_c = self.h_ref * det::pow(ratio, self.exponent);
        let dh_dp = h_c * self.exponent / p;
        Ok((h_c, dh_dp))
    }
}

impl LawNode for ContactConductanceNode {
    fn declaration(&self) -> &NodeDeclaration {
        &self.declaration
    }

    fn evaluate(&self, state: &[f64], inputs: &[f64]) -> Result<NodeOutput, GraphError> {
        let (h_c, _) = self.eval_h(state, inputs)?;
        let dt_jump = inputs[1];
        let q = h_c * dt_jump;
        Ok(NodeOutput {
            outputs: vec![q, h_c],
            next_state: Vec::new(),
            dissipation_rate: Some(q * dt_jump),
        })
    }

    fn tangent(&self, state: &[f64], inputs: &[f64]) -> Option<Vec<f64>> {
        let (h_c, dh_dp) = self.eval_h(state, inputs).ok()?;
        let dt_jump = inputs[1];
        Some(vec![dh_dp * dt_jump, h_c, dh_dp, 0.0])
    }
}

/* -------------------------------------------------------------------------- */
/* 8. Linear-TCR electrical resistivity / Ohmic conduction                    */
/* -------------------------------------------------------------------------- */

struct OhmicResistivityNode {
    declaration: NodeDeclaration,
    rho_ref: f64,
    alpha_tcr: f64,
    t_ref: f64,
    t_bounds: (f64, f64),
}

impl OhmicResistivityNode {
    const LAW: &'static str = "linear-ohmic-resistivity";

    fn from_card(card: &ConstitutiveModelCard) -> Result<Box<dyn LawNode>, GraphError> {
        let mut p = CardParams::open(card, Self::LAW)?;
        let rho_ref = p.req_pos("rho_ref", OHM_M)?;
        let alpha_tcr = p.req("alpha_tcr", INV_KELVIN)?;
        let t_ref = p.req_pos("T_ref", KELVIN)?;
        p.finish()?;
        let t_bounds = require_bound(card, "T", t_ref)?;
        if t_bounds.0 <= 0.0
            || 1.0 + alpha_tcr * (t_bounds.0 - t_ref) <= 0.0
            || 1.0 + alpha_tcr * (t_bounds.1 - t_ref) <= 0.0
        {
            return Err(card_mismatch(
                Self::LAW,
                "resistivity must stay strictly positive over the entire T domain",
            ));
        }
        Ok(Box::new(Self {
            declaration: NodeDeclaration {
                law: card.law.clone(),
                law_version: 1,
                role: NodeRole::BulkTransport,
                inputs: vec![
                    port("delta_T", KELVIN, TimeParity::Even),
                    port("E_x", V_PER_M, TimeParity::Even),
                    port("E_y", V_PER_M, TimeParity::Even),
                    port("E_z", V_PER_M, TimeParity::Even),
                ],
                outputs: vec![
                    port("J_x", A_PER_M2, TimeParity::Odd),
                    port("J_y", A_PER_M2, TimeParity::Odd),
                    port("J_z", A_PER_M2, TimeParity::Odd),
                    port("resistivity", OHM_M, TimeParity::Even),
                ],
                state_slots: Vec::new(),
                state_schema_version: 1,
                calibration: card.validity.clone(),
                differentiability: Differentiability::Smooth,
                energy: EnergyBehavior::NonNegativeDissipation,
                tangent_claimed: true,
            },
            rho_ref,
            alpha_tcr,
            t_ref,
            t_bounds,
        }))
    }

    fn eval_rho(&self, state: &[f64], inputs: &[f64]) -> Result<(f64, f64), GraphError> {
        check_arity(Self::LAW, state, 0, inputs, 4)?;
        let temp = self.t_ref + inputs[0];
        check_in_bounds(Self::LAW, temp, self.t_bounds)?;
        let rho = self.rho_ref * (1.0 + self.alpha_tcr * inputs[0]);
        let drho_dt = self.rho_ref * self.alpha_tcr;
        Ok((rho, drho_dt))
    }
}

impl LawNode for OhmicResistivityNode {
    fn declaration(&self) -> &NodeDeclaration {
        &self.declaration
    }

    fn evaluate(&self, state: &[f64], inputs: &[f64]) -> Result<NodeOutput, GraphError> {
        let (rho, _) = self.eval_rho(state, inputs)?;
        let inv_rho = 1.0 / rho;
        let (ex, ey, ez) = (inputs[1], inputs[2], inputs[3]);
        let (jx, jy, jz) = (ex * inv_rho, ey * inv_rho, ez * inv_rho);
        Ok(NodeOutput {
            outputs: vec![jx, jy, jz, rho],
            next_state: Vec::new(),
            dissipation_rate: Some((ex * ex + ey * ey + ez * ez) * inv_rho),
        })
    }

    fn tangent(&self, state: &[f64], inputs: &[f64]) -> Option<Vec<f64>> {
        let (rho, drho_dt) = self.eval_rho(state, inputs).ok()?;
        let sigma = 1.0 / rho;
        let dsigma_dt = -drho_dt / (rho * rho);
        let (ex, ey, ez) = (inputs[1], inputs[2], inputs[3]);
        Some(vec![
            dsigma_dt * ex,
            sigma,
            0.0,
            0.0,
            dsigma_dt * ey,
            0.0,
            sigma,
            0.0,
            dsigma_dt * ez,
            0.0,
            0.0,
            sigma,
            drho_dt,
            0.0,
            0.0,
            0.0,
        ])
    }
}

/* -------------------------------------------------------------------------- */
/* 9. Anhysteretic Langevin magnetisation B(H) = mu_0 * (H + M_s * L(H/a))    */
/* -------------------------------------------------------------------------- */

struct LangevinMagnetizationNode {
    declaration: NodeDeclaration,
    m_sat: f64,
    a_scale: f64,
    h_bounds: (f64, f64),
}

impl LangevinMagnetizationNode {
    const LAW: &'static str = "langevin-magnetization";

    fn from_card(card: &ConstitutiveModelCard) -> Result<Box<dyn LawNode>, GraphError> {
        let mut p = CardParams::open(card, Self::LAW)?;
        let m_sat = p.req_pos("m_sat", A_PER_M)?;
        let a_scale = p.req_pos("a_scale", A_PER_M)?;
        p.finish()?;
        let h_bounds = require_bound(card, "H", 0.0)?;
        Ok(Box::new(Self {
            declaration: NodeDeclaration {
                law: card.law.clone(),
                law_version: 1,
                role: NodeRole::InternalMemory,
                inputs: vec![port("H", A_PER_M, TimeParity::Odd)],
                outputs: vec![port("B", TESLA, TimeParity::Odd)],
                state_slots: Vec::new(),
                state_schema_version: 1,
                calibration: card.validity.clone(),
                differentiability: Differentiability::Smooth,
                energy: EnergyBehavior::FreeEnergyStorage,
                tangent_claimed: true,
            },
            m_sat,
            a_scale,
            h_bounds,
        }))
    }

    /// Returns `(L(x), L'(x), ln(sinh(x)/x))` cleanly across the `x = 0` removable singularity.
    fn langevin(x: f64) -> (f64, f64, f64) {
        let ax = x.abs();
        if ax < 1e-4 {
            let x2 = x * x;
            let l = x * (1.0 / 3.0 - x2 * (1.0 / 45.0 - (2.0 / 945.0) * x2));
            let dl = 1.0 / 3.0 - x2 * (1.0 / 15.0 - (2.0 / 189.0) * x2);
            let antideriv = x2 * (1.0 / 6.0 - x2 * (1.0 / 180.0 - (1.0 / 2835.0) * x2));
            return (l, dl, antideriv);
        }
        let e_neg2 = det::exp(-2.0 * ax);
        let coth_abs = (1.0 + e_neg2) / (1.0 - e_neg2);
        let l_abs = coth_abs - 1.0 / ax;
        let csch_abs = 2.0 * det::exp(-ax) / (1.0 - e_neg2);
        let dl = 1.0 / (ax * ax) - csch_abs * csch_abs;
        let ln_sinh_over_x = ax + det::ln((1.0 - e_neg2) / (2.0 * ax));
        (if x >= 0.0 { l_abs } else { -l_abs }, dl, ln_sinh_over_x)
    }

    fn check_h(&self, state: &[f64], inputs: &[f64]) -> Result<f64, GraphError> {
        check_arity(Self::LAW, state, 0, inputs, 1)?;
        check_in_bounds(Self::LAW, inputs[0], self.h_bounds)?;
        Ok(inputs[0])
    }
}

impl LawNode for LangevinMagnetizationNode {
    fn declaration(&self) -> &NodeDeclaration {
        &self.declaration
    }

    fn evaluate(&self, state: &[f64], inputs: &[f64]) -> Result<NodeOutput, GraphError> {
        let h = self.check_h(state, inputs)?;
        let (l, _, _) = Self::langevin(h / self.a_scale);
        let b = MU_0 * (h + self.m_sat * l);
        Ok(NodeOutput {
            outputs: vec![b],
            next_state: Vec::new(),
            dissipation_rate: None,
        })
    }

    fn tangent(&self, state: &[f64], inputs: &[f64]) -> Option<Vec<f64>> {
        let h = self.check_h(state, inputs).ok()?;
        let (_, dl, _) = Self::langevin(h / self.a_scale);
        Some(vec![MU_0 * (1.0 + (self.m_sat / self.a_scale) * dl)])
    }

    fn free_energy(&self, state: &[f64], inputs: &[f64]) -> Option<f64> {
        let h = self.check_h(state, inputs).ok()?;
        let (_, _, log_term) = Self::langevin(h / self.a_scale);
        let coenergy = MU_0 * (0.5 * h * h + self.m_sat * self.a_scale * log_term);
        coenergy.is_finite().then_some(coenergy)
    }
}

/* -------------------------------------------------------------------------- */
/* 10. Calorically perfect ideal gas EOS                                      */
/* -------------------------------------------------------------------------- */

struct IdealGasEosNode {
    declaration: NodeDeclaration,
    r_spec: f64,
    c_v: f64,
    gamma: f64,
    rho_ref: f64,
    t_ref: f64,
    rho_bounds: (f64, f64),
    t_bounds: (f64, f64),
}

impl IdealGasEosNode {
    const LAW: &'static str = "ideal-gas-eos";

    fn from_card(card: &ConstitutiveModelCard) -> Result<Box<dyn LawNode>, GraphError> {
        let mut p = CardParams::open(card, Self::LAW)?;
        let r_spec = p.req_pos("r_specific", J_PER_KG_K)?;
        let c_v = p.req_pos("c_v", J_PER_KG_K)?;
        let rho_ref = p.req_pos("rho_ref", KG_PER_M3)?;
        let t_ref = p.req_pos("T_ref", KELVIN)?;
        p.finish()?;
        let rho_bounds = require_bound(card, "density", rho_ref)?;
        let t_bounds = require_bound(card, "T", t_ref)?;
        if rho_bounds.0 <= 0.0 || t_bounds.0 <= 0.0 {
            return Err(card_mismatch(
                Self::LAW,
                "ideal gas density and temperature lower bounds must be strictly positive",
            ));
        }
        Ok(Box::new(Self {
            declaration: NodeDeclaration {
                law: card.law.clone(),
                law_version: 1,
                role: NodeRole::InternalMemory,
                inputs: vec![
                    port("delta_rho", KG_PER_M3, TimeParity::Even),
                    port("delta_T", KELVIN, TimeParity::Even),
                ],
                outputs: vec![
                    port("pressure", PA, TimeParity::Even),
                    port("internal_energy", J_PER_KG, TimeParity::Even),
                    port("sound_speed", M_PER_S, TimeParity::Even),
                ],
                state_slots: Vec::new(),
                state_schema_version: 1,
                calibration: card.validity.clone(),
                differentiability: Differentiability::Smooth,
                energy: EnergyBehavior::FreeEnergyStorage,
                tangent_claimed: true,
            },
            r_spec,
            c_v,
            gamma: 1.0 + r_spec / c_v,
            rho_ref,
            t_ref,
            rho_bounds,
            t_bounds,
        }))
    }

    fn state_pair(&self, state: &[f64], inputs: &[f64]) -> Result<(f64, f64), GraphError> {
        check_arity(Self::LAW, state, 0, inputs, 2)?;
        let rho = self.rho_ref + inputs[0];
        let temp = self.t_ref + inputs[1];
        check_in_bounds(Self::LAW, rho, self.rho_bounds)?;
        check_in_bounds(Self::LAW, temp, self.t_bounds)?;
        Ok((rho, temp))
    }
}

impl LawNode for IdealGasEosNode {
    fn declaration(&self) -> &NodeDeclaration {
        &self.declaration
    }

    fn evaluate(&self, state: &[f64], inputs: &[f64]) -> Result<NodeOutput, GraphError> {
        let (rho, temp) = self.state_pair(state, inputs)?;
        let pressure = rho * self.r_spec * temp;
        let u = self.c_v * (temp - self.t_ref);
        let c = (self.gamma * self.r_spec * temp).sqrt();
        Ok(NodeOutput {
            outputs: vec![pressure, u, c],
            next_state: Vec::new(),
            dissipation_rate: None,
        })
    }

    fn tangent(&self, state: &[f64], inputs: &[f64]) -> Option<Vec<f64>> {
        let (rho, temp) = self.state_pair(state, inputs).ok()?;
        let c = (self.gamma * self.r_spec * temp).sqrt();
        let dc_dt = (self.gamma * self.r_spec) / (2.0 * c);
        Some(vec![
            self.r_spec * temp,
            rho * self.r_spec,
            0.0,
            self.c_v,
            0.0,
            dc_dt,
        ])
    }

    fn free_energy(&self, state: &[f64], inputs: &[f64]) -> Option<f64> {
        let (rho, temp) = self.state_pair(state, inputs).ok()?;
        let helmholtz = self.c_v * ((temp - self.t_ref) - temp * det::ln(temp / self.t_ref))
            + self.r_spec * temp * det::ln(rho / self.rho_ref);
        helmholtz.is_finite().then_some(helmholtz)
    }
}

/* -------------------------------------------------------------------------- */
/* 11. Piecewise enthalpy solid/latent-plateau/liquid phase change            */
/* -------------------------------------------------------------------------- */

struct EnthalpyPhaseChangeNode {
    declaration: NodeDeclaration,
    t_melt: f64,
    l_fusion: f64,
    cp_solid: f64,
    cp_liquid: f64,
    h_solidus: f64,
    h_ref: f64,
    h_bounds: (f64, f64),
}

impl EnthalpyPhaseChangeNode {
    const LAW: &'static str = "enthalpy-phase-change";

    fn from_card(card: &ConstitutiveModelCard) -> Result<Box<dyn LawNode>, GraphError> {
        let mut p = CardParams::open(card, Self::LAW)?;
        let t_melt = p.req_pos("T_melt", KELVIN)?;
        let l_fusion = p.req_pos("L_fusion", J_PER_KG)?;
        let cp_solid = p.req_pos("cp_solid", J_PER_KG_K)?;
        let cp_liquid = p.req_pos("cp_liquid", J_PER_KG_K)?;
        let h_solidus = p.req("h_solidus", J_PER_KG)?;
        let h_ref = p.req("h_ref", J_PER_KG)?;
        p.finish()?;
        let h_bounds = require_bound(card, "specific_enthalpy", h_ref)?;
        let t_min = t_melt + (h_bounds.0 - h_solidus).min(0.0) / cp_solid;
        if t_min <= 0.0 {
            return Err(card_mismatch(
                Self::LAW,
                "solid enthalpy lower bound implies nonpositive absolute temperature",
            ));
        }
        Ok(Box::new(Self {
            declaration: NodeDeclaration {
                law: card.law.clone(),
                law_version: 1,
                role: NodeRole::InternalMemory,
                inputs: vec![port("delta_h", J_PER_KG, TimeParity::Even)],
                outputs: vec![
                    port("temperature", KELVIN, TimeParity::Even),
                    port("liquid_fraction", ONE, TimeParity::Even),
                ],
                state_slots: Vec::new(),
                state_schema_version: 1,
                calibration: card.validity.clone(),
                differentiability: Differentiability::PiecewiseSmooth,
                energy: EnergyBehavior::FreeEnergyStorage,
                tangent_claimed: true,
            },
            t_melt,
            l_fusion,
            cp_solid,
            cp_liquid,
            h_solidus,
            h_ref,
            h_bounds,
        }))
    }

    fn eval_phase(
        &self,
        state: &[f64],
        inputs: &[f64],
    ) -> Result<(f64, f64, f64, f64, f64), GraphError> {
        check_arity(Self::LAW, state, 0, inputs, 1)?;
        let h = self.h_ref + inputs[0];
        check_in_bounds(Self::LAW, h, self.h_bounds)?;
        let h_liq = self.h_solidus + self.l_fusion;
        if h <= self.h_solidus {
            let t = self.t_melt + (h - self.h_solidus) / self.cp_solid;
            let s = self.cp_solid * det::ln(t / self.t_melt);
            Ok((t, 0.0, 1.0 / self.cp_solid, 0.0, s))
        } else if h < h_liq {
            let phi = (h - self.h_solidus) / self.l_fusion;
            let s = (h - self.h_solidus) / self.t_melt;
            Ok((self.t_melt, phi, 0.0, 1.0 / self.l_fusion, s))
        } else {
            let t = self.t_melt + (h - h_liq) / self.cp_liquid;
            let s = self.l_fusion / self.t_melt + self.cp_liquid * det::ln(t / self.t_melt);
            Ok((t, 1.0, 1.0 / self.cp_liquid, 0.0, s))
        }
    }
}

impl LawNode for EnthalpyPhaseChangeNode {
    fn declaration(&self) -> &NodeDeclaration {
        &self.declaration
    }

    fn evaluate(&self, state: &[f64], inputs: &[f64]) -> Result<NodeOutput, GraphError> {
        let (t, phi, _, _, _) = self.eval_phase(state, inputs)?;
        Ok(NodeOutput {
            outputs: vec![t, phi],
            next_state: Vec::new(),
            dissipation_rate: None,
        })
    }

    fn tangent(&self, state: &[f64], inputs: &[f64]) -> Option<Vec<f64>> {
        let (_, _, dt_dh, dphi_dh, _) = self.eval_phase(state, inputs).ok()?;
        Some(vec![dt_dh, dphi_dh])
    }

    fn free_energy(&self, state: &[f64], inputs: &[f64]) -> Option<f64> {
        let (t, _, _, _, s) = self.eval_phase(state, inputs).ok()?;
        let h = self.h_ref + inputs[0];
        let gibbs = (h - self.h_solidus) - t * s;
        gibbs.is_finite().then_some(gibbs)
    }
}
