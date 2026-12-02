//! Live card-backed [`Component`] adapters driven by
//! [`ComponentParameterBlock`] and [`crate::graph::standard_law_registry`]
//! (bead `frankensim-rc-1109-root-3gc12.11.4`, Do 3).
//!
//! Every proposal re-evaluates the source [`MaterialCard`] at the live port
//! state through [`ComponentParameterBlock::refresh_material`] without freezing
//! properties at initialization or extrapolating past the card's declared
//! validity domain.

use core::num::NonZeroUsize;
use std::collections::BTreeMap;
use std::sync::Arc;

use fs_exec::Cx;
use fs_exec::solver::snapshot_v2::StateIdentityCharterV2;
use fs_matdb::{LawId, LawParameter, MaterialCard, Provenance, QueryPoint};
use fs_ports::component::{
    Class, Component, EndOfStep, PortRole, PortSpec, PortTangent, Proposal, Receipt,
};
use fs_ports::{PortKind, StableId};
use fs_qty::Dims;

use crate::graph::{ComponentParameterBlock, GraphError, standard_law_registry};
use crate::liquid::{DYNAMIC_VISCOSITY_DIMS, DYNAMIC_VISCOSITY_PROPERTY};
use crate::state_point::{
    MaterialPropertySelection, MaterialStatePointError, ScalarAdmissibility,
    ScalarPropertyRequirement,
};

const KELVIN: Dims = Dims([0, 0, 0, 1, 0, 0]);
const PA_S: Dims = Dims([-1, 1, -1, 0, 0, 0]);

const DAMPER_LAW: &str = "card-viscous-damper";
const VFT_LAW: &str = "vft-viscosity";

const VFT_MU0_PROPERTY: &str = "vft_mu_0";
const VFT_B_PROPERTY: &str = "vft_B";
const VFT_T0_PROPERTY: &str = "vft_T_0";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ViscosityMode {
    /// Tabulated or scalar `dynamic_viscosity` claim refreshed from the card.
    DynamicViscosityCard,
    /// Vogel-Fulcher-Tammann (`vft-viscosity`) law instantiated from card claims.
    VftLaw,
}

/// A Couette-film viscous damper whose viscosity is evaluated live at its heat
/// port's temperature from an immutable [`MaterialCard`] via
/// [`ComponentParameterBlock`].
///
/// Ports, in order:
/// - `a`: translational force/velocity port (`FlowIn`: receives velocity
///   `v_a` [m/s], outputs force `+F` [N]);
/// - `b`: translational force/velocity port (`FlowIn`: receives velocity
///   `v_b` [m/s], outputs force `-F` [N]);
/// - `heat`: thermal port (`EffortIn`: receives live temperature `T` [K],
///   outputs `-P` [W], delivering all viscous dissipation into the connected
///   thermal owner).
///
/// The constitutive law is planar Couette shear over declared geometry
/// `(area_m2, gap_m)`: `F = mu(T) * (A / h) * (v_a - v_b)` and
/// `P = F * (v_a - v_b) >= 0`. No physical constant is hardcoded: all material
/// constants come from `card` through `ComponentParameterBlock`, and leaving
/// the card's validity domain returns a typed [`GraphError`] refusal without
/// mutating outputs.
#[derive(Clone, Debug)]
pub struct CardViscousDamper {
    card: Arc<MaterialCard>,
    block: ComponentParameterBlock,
    temperature_axis: String,
    reference_temp_k: f64,
    area_m2: f64,
    gap_m: f64,
    selection: MaterialPropertySelection,
    mode: ViscosityMode,
    ports: [PortSpec; 3],
}

fn map_state_point_error(law: &str, err: MaterialStatePointError) -> GraphError {
    match err {
        MaterialStatePointError::Query { source, .. } => GraphError::Card(source),
        _ => GraphError::CardMismatch {
            law: law.to_owned(),
            obligation: "material state-point resolution refused",
        },
    }
}

fn check_geometry(area_m2: f64, gap_m: f64, reference_temp_k: f64) -> Result<(), GraphError> {
    if !(area_m2.is_finite() && area_m2 > 0.0) {
        return Err(GraphError::CardMismatch {
            law: DAMPER_LAW.to_owned(),
            obligation: "area_m2 must be positive and finite",
        });
    }
    if !(gap_m.is_finite() && gap_m > 0.0) {
        return Err(GraphError::CardMismatch {
            law: DAMPER_LAW.to_owned(),
            obligation: "gap_m must be positive and finite",
        });
    }
    if !(reference_temp_k.is_finite() && reference_temp_k > 0.0) {
        return Err(GraphError::CardMismatch {
            law: DAMPER_LAW.to_owned(),
            obligation: "reference_temp_k must be positive and finite",
        });
    }
    Ok(())
}

fn damper_ports() -> [PortSpec; 3] {
    let mech = |name| {
        PortSpec::power(
            StableId::new(name).expect("static port name"),
            PortKind::MechanicalForceVelocity,
            PortRole::FlowIn,
            NonZeroUsize::MIN,
        )
        .expect("scalar mechanical power port")
    };
    [
        mech("a"),
        mech("b"),
        PortSpec::heat(
            StableId::new("heat").expect("static port name"),
            PortRole::EffortIn,
        )
        .expect("thermal outlet"),
    ]
}

fn poll(cx: &Cx<'_>) -> Result<(), GraphError> {
    cx.checkpoint().map_err(|_| GraphError::Cancelled)
}

fn triple(node: &str, which: &'static str, values: &[f64]) -> Result<[f64; 3], GraphError> {
    if values.len() != 3 {
        return Err(GraphError::ArityMismatch {
            node: node.to_owned(),
            which,
            expected: 3,
            found: values.len(),
        });
    }
    for &value in values {
        if !value.is_finite() {
            return Err(GraphError::NonFinite {
                node: node.to_owned(),
                field: which,
                bits: value.to_bits(),
            });
        }
    }
    Ok([values[0], values[1], values[2]])
}

impl CardViscousDamper {
    /// Build a viscous damper backed by a `dynamic_viscosity` claim (scalar or
    /// tabulated curve over `temperature_axis`) on `card`.
    ///
    /// # Errors
    /// Returns [`GraphError`] if geometry is non-positive/non-finite or if the
    /// initial [`ComponentParameterBlock`] resolution fails at `reference_point`.
    pub fn from_viscosity_card(
        component_id: impl Into<String>,
        card: Arc<MaterialCard>,
        reference_point: &QueryPoint,
        temperature_axis: impl Into<String>,
        area_m2: f64,
        gap_m: f64,
        selection: MaterialPropertySelection,
    ) -> Result<Self, GraphError> {
        let temperature_axis = temperature_axis.into();
        let reference_temp_k = reference_point
            .axes()
            .get(&temperature_axis)
            .copied()
            .ok_or_else(|| GraphError::CardMismatch {
                law: DAMPER_LAW.to_owned(),
                obligation: "reference_point must specify temperature_axis",
            })?;
        check_geometry(area_m2, gap_m, reference_temp_k)?;
        let req = ScalarPropertyRequirement::try_new(
            DYNAMIC_VISCOSITY_PROPERTY,
            DYNAMIC_VISCOSITY_DIMS,
            ScalarAdmissibility::StrictlyPositive,
        )
        .map_err(|e| map_state_point_error(DAMPER_LAW, e))?;
        let block = ComponentParameterBlock::from_material_card(
            component_id,
            &card,
            reference_point,
            &[req],
            selection.clone(),
        )
        .map_err(|e| map_state_point_error(DAMPER_LAW, e))?;
        Ok(Self {
            card,
            block,
            temperature_axis,
            reference_temp_k,
            area_m2,
            gap_m,
            selection,
            mode: ViscosityMode::DynamicViscosityCard,
            ports: damper_ports(),
        })
    }

    /// Build a viscous damper whose viscosity is computed live by the
    /// `vft-viscosity` factory in [`standard_law_registry`] from card claims
    /// `vft_mu_0` [Pa*s], `vft_B` [K], and `vft_T_0` [K] over temperature axis
    /// `"T"`.
    ///
    /// # Errors
    /// Returns [`GraphError`] if geometry is invalid, if card resolution fails,
    /// if any VFT parameter is non-scalar, or if `vft-viscosity` rejects the
    /// lowered model card.
    pub fn from_vft_card(
        component_id: impl Into<String>,
        card: Arc<MaterialCard>,
        reference_point: &QueryPoint,
        area_m2: f64,
        gap_m: f64,
        selection: MaterialPropertySelection,
    ) -> Result<Self, GraphError> {
        let reference_temp_k =
            reference_point
                .axes()
                .get("T")
                .copied()
                .ok_or_else(|| GraphError::CardMismatch {
                    law: VFT_LAW.to_owned(),
                    obligation: "reference_point must specify temperature axis 'T'",
                })?;
        check_geometry(area_m2, gap_m, reference_temp_k)?;
        let reqs = [
            ScalarPropertyRequirement::try_new(
                VFT_MU0_PROPERTY,
                PA_S,
                ScalarAdmissibility::StrictlyPositive,
            )
            .map_err(|e| map_state_point_error(VFT_LAW, e))?,
            ScalarPropertyRequirement::try_new(
                VFT_B_PROPERTY,
                KELVIN,
                ScalarAdmissibility::StrictlyPositive,
            )
            .map_err(|e| map_state_point_error(VFT_LAW, e))?,
            ScalarPropertyRequirement::try_new(
                VFT_T0_PROPERTY,
                KELVIN,
                ScalarAdmissibility::NonNegative,
            )
            .map_err(|e| map_state_point_error(VFT_LAW, e))?,
        ];
        let block = ComponentParameterBlock::from_material_card(
            component_id,
            &card,
            reference_point,
            &reqs,
            selection.clone(),
        )
        .map_err(|e| map_state_point_error(VFT_LAW, e))?;
        for name in [VFT_MU0_PROPERTY, VFT_B_PROPERTY, VFT_T0_PROPERTY] {
            if block
                .parameter(name)
                .is_some_and(|param| param.curve_knots.is_some())
            {
                return Err(GraphError::CardMismatch {
                    law: VFT_LAW.to_owned(),
                    obligation: "VFT card parameters must be scalar within validity",
                });
            }
        }
        let damper = Self {
            card,
            block,
            temperature_axis: "T".to_owned(),
            reference_temp_k,
            area_m2,
            gap_m,
            selection,
            mode: ViscosityMode::VftLaw,
            ports: damper_ports(),
        };
        // Validate the VFT model card and factory admission up front.
        let _ = damper.viscosity_and_slope(reference_temp_k, 0.0)?;
        Ok(damper)
    }

    /// The lowered parameter block, including claim receipts, validity domain,
    /// and explicit uncertainty reporting.
    #[must_use]
    pub const fn parameter_block(&self) -> &ComponentParameterBlock {
        &self.block
    }

    /// Source material card bound to this component.
    #[must_use]
    pub fn card(&self) -> &MaterialCard {
        &self.card
    }

    /// Declared shear area [m^2].
    #[must_use]
    pub const fn area_m2(&self) -> f64 {
        self.area_m2
    }

    /// Declared Couette film thickness [m].
    #[must_use]
    pub const fn gap_m(&self) -> f64 {
        self.gap_m
    }

    fn viscosity_and_slope(&self, kelvin: f64, shear_rate: f64) -> Result<(f64, f64), GraphError> {
        if !(kelvin.is_finite() && kelvin > 0.0) {
            return Err(GraphError::CardMismatch {
                law: DAMPER_LAW.to_owned(),
                obligation: "heat port temperature must be positive and finite",
            });
        }
        let live_point = self
            .block
            .query_point
            .clone()
            .with(&self.temperature_axis, kelvin)
            .map_err(GraphError::Card)?;
        let refreshed = self
            .block
            .refresh_material(&self.card, &live_point, self.selection.clone())
            .map_err(|e| map_state_point_error(DAMPER_LAW, e))?;

        match self.mode {
            ViscosityMode::DynamicViscosityCard => {
                let param = refreshed
                    .parameter(DYNAMIC_VISCOSITY_PROPERTY)
                    .ok_or_else(|| GraphError::MissingParameter {
                        law: DAMPER_LAW.to_owned(),
                        parameter: DYNAMIC_VISCOSITY_PROPERTY.to_owned(),
                    })?;
                let mu = param.value_si;
                let dmu_dt = param
                    .axis_sensitivity
                    .get(&self.temperature_axis)
                    .copied()
                    .unwrap_or(0.0);
                if !(mu.is_finite() && mu > 0.0 && dmu_dt.is_finite()) {
                    return Err(GraphError::CardMismatch {
                        law: DAMPER_LAW.to_owned(),
                        obligation: "resolved viscosity and temperature slope must be finite",
                    });
                }
                Ok((mu, dmu_dt))
            }
            ViscosityMode::VftLaw => {
                let mut extra = BTreeMap::new();
                extra.insert(
                    "T_ref".to_owned(),
                    LawParameter {
                        value: self.reference_temp_k,
                        dims: KELVIN,
                    },
                );
                let model_card = refreshed.build_model_card(
                    LawId(VFT_LAW.to_owned()),
                    1,
                    &[
                        (VFT_MU0_PROPERTY, "mu_0"),
                        (VFT_B_PROPERTY, "B"),
                        (VFT_T0_PROPERTY, "T_0"),
                    ],
                    extra,
                    Provenance {
                        source: format!("lowered from material card {}", self.card.content_hash()),
                        license: "inherited-from-source-card".to_owned(),
                        artifact: Some(self.card.content_hash()),
                    },
                )?;
                let registry = standard_law_registry();
                let node = registry.instantiate(&self.block.component_id, &model_card)?;
                let law_inputs = [kelvin - self.reference_temp_k, shear_rate];
                let out = node.evaluate(&[], &law_inputs)?;
                let tan = node.tangent(&[], &law_inputs).ok_or_else(|| {
                    GraphError::TangentClaimUnmet {
                        node: self.block.component_id.clone(),
                        law: VFT_LAW.to_owned(),
                    }
                })?;
                if out.outputs.len() != 2 || tan.len() != 4 {
                    return Err(GraphError::TangentClaimUnmet {
                        node: self.block.component_id.clone(),
                        law: VFT_LAW.to_owned(),
                    });
                }
                let mu = out.outputs[1];
                let dmu_dt = tan[2];
                if !(mu.is_finite() && mu > 0.0 && dmu_dt.is_finite()) {
                    return Err(GraphError::CardMismatch {
                        law: VFT_LAW.to_owned(),
                        obligation: "VFT viscosity and temperature slope must be finite",
                    });
                }
                Ok((mu, dmu_dt))
            }
        }
    }

    fn jacobian(&self, inputs: &[f64]) -> Result<[[f64; 3]; 3], GraphError> {
        let [v_a, v_b, kelvin] = triple(&self.block.component_id, "inputs", inputs)?;
        let dv = v_a - v_b;
        let shear_rate = dv / self.gap_m;
        let (mu, dmu_dt) = self.viscosity_and_slope(kelvin, shear_rate)?;
        let geom = self.area_m2 / self.gap_m;
        let c = mu * geom;
        let dc_dt = dmu_dt * geom;
        let matrix = [
            [c, -c, dc_dt * dv],
            [-c, c, -dc_dt * dv],
            [-2.0 * c * dv, 2.0 * c * dv, -dc_dt * dv * dv],
        ];
        if matrix.iter().flatten().any(|v| !v.is_finite()) {
            return Err(GraphError::NonFinite {
                node: self.block.component_id.clone(),
                field: "jacobian",
                bits: f64::NAN.to_bits(),
            });
        }
        Ok(matrix)
    }
}

impl Component for CardViscousDamper {
    type State = ();
    type Error = GraphError;

    const STATE_CHARTER: Option<StateIdentityCharterV2> = Some(StateIdentityCharterV2 {
        owner: "fs-material::graph::component::CardViscousDamper",
        state_family: "stateless-card-viscous-damper",
        schema_grammar: "unit state on pinned MaterialCard parameter block and Couette geometry",
        codec_grammar: "zero u64 words",
        codec_version: 1,
    });

    fn ports(&self) -> &[PortSpec] {
        &self.ports
    }

    fn class(&self) -> Class {
        Class::Smooth
    }

    fn stored_energy_j(&self, _state: &()) -> Result<f64, GraphError> {
        Ok(0.0)
    }

    fn encode_state(&self, _state: &(), _words: &mut Vec<u64>) -> bool {
        true
    }

    fn decode_state(&self, words: &[u64]) -> Option<()> {
        words.is_empty().then_some(())
    }

    fn identity_words(&self, words: &mut Vec<u64>) {
        let push_hash = |words: &mut Vec<u64>, bytes: &[u8; 32]| {
            for chunk in bytes.as_chunks::<8>().0 {
                words.push(u64::from_le_bytes(*chunk));
            }
        };
        push_hash(words, self.block.source_card_hash.as_bytes());
        let receipts = self.block.receipt_hashes();
        words.push(receipts.len() as u64);
        for hash in &receipts {
            push_hash(words, hash.as_bytes());
        }
        let axis = self.temperature_axis.as_bytes();
        words.push(axis.len() as u64);
        words.extend(axis.iter().map(|&b| u64::from(b)));
        words.extend([
            self.reference_temp_k.to_bits(),
            self.area_m2.to_bits(),
            self.gap_m.to_bits(),
            match self.mode {
                ViscosityMode::DynamicViscosityCard => 0,
                ViscosityMode::VftLaw => 1,
            },
        ]);
    }

    fn end_of_step(&self, _port: usize) -> EndOfStep {
        EndOfStep::Untold
    }

    fn propose(
        &self,
        _old: &(),
        dt_s: f64,
        inputs: &[f64],
        new: &mut (),
        outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<Proposal, GraphError> {
        poll(cx)?;
        if outputs.len() != 3 {
            return Err(GraphError::ArityMismatch {
                node: self.block.component_id.clone(),
                which: "outputs",
                expected: 3,
                found: outputs.len(),
            });
        }
        if !(dt_s.is_finite() && dt_s > 0.0) {
            return Err(GraphError::CardMismatch {
                law: DAMPER_LAW.to_owned(),
                obligation: "timestep must be positive and finite",
            });
        }
        let [v_a, v_b, kelvin] = triple(&self.block.component_id, "inputs", inputs)?;
        let dv = v_a - v_b;
        let shear_rate = dv / self.gap_m;
        let (mu, _) = self.viscosity_and_slope(kelvin, shear_rate)?;
        let force = mu * (self.area_m2 / self.gap_m) * dv;
        let power = force * dv;
        let dissipated_j = dt_s * power;
        let energy_tolerance_j = 64.0
            * f64::EPSILON
            * (dt_s * (force * v_a).abs() + dt_s * (force * v_b).abs() + dissipated_j);
        let entropy = dissipated_j / kelvin;
        if ![force, power, dissipated_j, energy_tolerance_j, entropy]
            .into_iter()
            .all(f64::is_finite)
        {
            return Err(GraphError::NonFinite {
                node: self.block.component_id.clone(),
                field: "energy_account",
                bits: f64::NAN.to_bits(),
            });
        }
        poll(cx)?;
        *new = ();
        outputs.copy_from_slice(&[force, -force, -power]);
        Ok(Proposal::Step(Receipt {
            stored_change_j: 0.0,
            dissipated_j,
            numerical_loss_j: 0.0,
            entropy_generated_j_per_k: entropy,
            energy_tolerance_j,
            residual: 0.0,
            tolerance: 0.0,
        }))
    }
}

impl PortTangent for CardViscousDamper {
    fn jvp(
        &self,
        _old: &(),
        _dt_s: f64,
        inputs: &[f64],
        d_inputs: &[f64],
        d_outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), GraphError> {
        poll(cx)?;
        if d_outputs.len() != 3 {
            return Err(GraphError::ArityMismatch {
                node: self.block.component_id.clone(),
                which: "d_outputs",
                expected: 3,
                found: d_outputs.len(),
            });
        }
        let direction = triple(&self.block.component_id, "d_inputs", d_inputs)?;
        let matrix = self.jacobian(inputs)?;
        let mut next = [0.0; 3];
        for (value, row) in next.iter_mut().zip(matrix) {
            *value = row.iter().zip(direction).map(|(j, d)| j * d).sum();
        }
        d_outputs.copy_from_slice(&next);
        Ok(())
    }

    fn vjp(
        &self,
        _old: &(),
        _dt_s: f64,
        inputs: &[f64],
        bar_outputs: &[f64],
        bar_inputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), GraphError> {
        poll(cx)?;
        if bar_inputs.len() != 3 {
            return Err(GraphError::ArityMismatch {
                node: self.block.component_id.clone(),
                which: "bar_inputs",
                expected: 3,
                found: bar_inputs.len(),
            });
        }
        let direction = triple(&self.block.component_id, "bar_outputs", bar_outputs)?;
        let matrix = self.jacobian(inputs)?;
        let mut next = [0.0; 3];
        for (col, value) in next.iter_mut().enumerate() {
            *value = matrix
                .iter()
                .zip(direction)
                .map(|(row, d)| row[col] * d)
                .sum();
        }
        bar_inputs.copy_from_slice(&next);
        Ok(())
    }
}
