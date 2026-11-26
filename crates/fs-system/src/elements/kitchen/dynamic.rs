//! T1/T2 dynamic interface elements: [`ModulatedConductance`], [`PourValve`],
//! [`StreamBasisEmbedder`], and [`EnthalpyDatumAdapter`].

use fs_exec::Cx;
use fs_exec::solver::snapshot_v2::StateIdentityCharterV2;
use fs_ports::StableId;
use fs_ports::component::{
    Carrier, Class, Component, ContractViolation, ENTHALPY_REF_JANAF_298K_FORMATION, EndOfStep,
    PortLayout, PortRole, PortSpec, PortTangent, Proposal, Receipt, STREAM_CARRIED,
    STREAM_ENTHALPY_RATE, STREAM_MASS_RATE, STREAM_PRESSURE, STREAM_SPECIFIC_ENTHALPY, StreamBasis,
};

use super::{
    KitchenElementError, check_len, finite, heat_port, inputs_finite, positive, roundoff,
    signal_in_port, signal_out_port, stable_id, temperature, unit_interval,
};

/// Exact constant specific enthalpy offset [J/kg] shifting liquid water from
/// `"iapws-if97-273.16K"` (`h_IF97(298.15 K, 101.325 kPa) = 104,890 J/kg`) to
/// `"janaf-298.15K-formation"` (`h_f0(H2O, l, 298.15 K) / M_H2O = -285,830 / 0.01801528 J/kg`).
pub const H2O_IF97_TO_JANAF_298K_J_KG: f64 = -285_830.0 / 0.018_015_28 - 104_890.0;

// ===========================================================================
// 1. ModulatedConductance (T1)
// ===========================================================================

/// Signal-modulated thermal conductance connecting two `Carrier::Heat` ports
/// `a` and `b` via a dimensionless gate signal `u in [0, 1]`.
///
/// Law: `Q_a = u * G_max * (T_a - T_b)`, `Q_b = -Q_a`, with exact non-negative
/// entropy generation `S_gen = dt * u * G_max * (T_a - T_b)^2 / (T_a * T_b)`.
/// Smooth and non-singular even at `u = 0` (pan lifted off burner, oven door
/// closed, lid open/closed).
#[derive(Debug, Clone)]
pub struct ModulatedConductance {
    max_conductance_w_k: f64,
    ports: [PortSpec; 3],
}

impl ModulatedConductance {
    /// Create a modulated thermal conductance with maximum conductance
    /// `max_conductance_w_k` [W/K] (`> 0`).
    ///
    /// Ports in order: `a` (`Heat`, `EffortIn`), `b` (`Heat`, `EffortIn`),
    /// `u` (`SignalIn`, width 1, admitted on `[0, 1]`).
    pub fn new(max_conductance_w_k: f64) -> Result<Self, KitchenElementError> {
        Ok(Self {
            max_conductance_w_k: positive("max_conductance_w_k [W/K]", max_conductance_w_k)?,
            ports: [
                heat_port("a", PortRole::EffortIn)?,
                heat_port("b", PortRole::EffortIn)?,
                signal_in_port("u", 1)?,
            ],
        })
    }

    /// Maximum conductance `G_max` [W/K].
    #[must_use]
    pub fn max_conductance_w_k(&self) -> f64 {
        self.max_conductance_w_k
    }

    fn validate_inputs(inputs: &[f64]) -> Result<(f64, f64, f64), KitchenElementError> {
        check_len("inputs", inputs.len(), 3)?;
        let t_a = temperature("T_a [K]", inputs[0])?;
        let t_b = temperature("T_b [K]", inputs[1])?;
        let u = unit_interval("modulation u", inputs[2])?;
        Ok((t_a, t_b, u))
    }
}

impl Component for ModulatedConductance {
    type State = ();
    type Error = KitchenElementError;

    const STATE_CHARTER: Option<StateIdentityCharterV2> = Some(StateIdentityCharterV2 {
        owner: "fs-system::elements::kitchen::ModulatedConductance",
        state_family: "stateless",
        schema_grammar: "(): signal-modulated thermal conductance stores no state",
        codec_grammar: "no words",
        codec_version: 1,
    });

    fn encode_state(&self, (): &(), _words: &mut Vec<u64>) -> bool {
        true
    }

    fn decode_state(&self, words: &[u64]) -> Option<()> {
        words.is_empty().then_some(())
    }

    fn identity_words(&self, words: &mut Vec<u64>) {
        words.push(self.max_conductance_w_k.to_bits());
    }

    fn ports(&self) -> &[PortSpec] {
        &self.ports
    }

    fn class(&self) -> Class {
        Class::Smooth
    }

    fn stored_energy_j(&self, (): &()) -> Result<f64, KitchenElementError> {
        Ok(0.0)
    }

    fn end_of_step(&self, _port: usize) -> EndOfStep {
        EndOfStep::Untold
    }

    fn propose(
        &self,
        (): &(),
        dt_s: f64,
        inputs: &[f64],
        (): &mut (),
        outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<Proposal, KitchenElementError> {
        cx.checkpoint()?;
        positive("dt_s [s]", dt_s)?;
        check_len("outputs", outputs.len(), 2)?;
        let (t_a, t_b, u) = Self::validate_inputs(inputs)?;
        let diff = t_a - t_b;
        let q_w = finite("heat_rate [W]", u * self.max_conductance_w_k * diff)?;
        let s_gen = finite(
            "entropy_generated [J/K]",
            dt_s * u * self.max_conductance_w_k * (diff * diff) / (t_a * t_b),
        )?;
        let tol_j = finite("energy_tolerance [J]", roundoff(dt_s * q_w.abs()))?;
        outputs[0] = q_w;
        outputs[1] = -q_w;
        Ok(Proposal::Step(Receipt {
            stored_change_j: 0.0,
            dissipated_j: 0.0,
            numerical_loss_j: 0.0,
            entropy_generated_j_per_k: s_gen.max(0.0),
            energy_tolerance_j: tol_j,
            residual: 0.0,
            tolerance: 0.0,
        }))
    }
}

impl PortTangent for ModulatedConductance {
    fn jvp(
        &self,
        (): &(),
        dt_s: f64,
        inputs: &[f64],
        d_inputs: &[f64],
        d_outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), KitchenElementError> {
        cx.checkpoint()?;
        positive("dt_s [s]", dt_s)?;
        let (t_a, t_b, u) = Self::validate_inputs(inputs)?;
        check_len("d_inputs", d_inputs.len(), 3)?;
        check_len("d_outputs", d_outputs.len(), 2)?;
        inputs_finite(d_inputs)?;
        let dq = finite(
            "dQ [W]",
            self.max_conductance_w_k
                * (u * (d_inputs[0] - d_inputs[1]) + (t_a - t_b) * d_inputs[2]),
        )?;
        d_outputs[0] = dq;
        d_outputs[1] = -dq;
        Ok(())
    }

    fn vjp(
        &self,
        (): &(),
        dt_s: f64,
        inputs: &[f64],
        bar_outputs: &[f64],
        bar_inputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), KitchenElementError> {
        cx.checkpoint()?;
        positive("dt_s [s]", dt_s)?;
        let (t_a, t_b, u) = Self::validate_inputs(inputs)?;
        check_len("bar_outputs", bar_outputs.len(), 2)?;
        check_len("bar_inputs", bar_inputs.len(), 3)?;
        inputs_finite(bar_outputs)?;
        let bar_q = bar_outputs[0] - bar_outputs[1];
        bar_inputs[0] = finite("bar T_a", self.max_conductance_w_k * u * bar_q)?;
        bar_inputs[1] = finite("bar T_b", -self.max_conductance_w_k * u * bar_q)?;
        bar_inputs[2] = finite("bar u", self.max_conductance_w_k * (t_a - t_b) * bar_q)?;
        Ok(())
    }
}

// ===========================================================================
// 2. PourValve (T2)
// ===========================================================================

/// Signal-gated stream transport valve connecting two `Carrier::Stream` ports
/// `a` and `b` via dimensionless opening `u in [0, 1]` (wine deglazing, oil
/// top-offs, booster-heater hot-water draw, steam injection).
///
/// Upwind mass/enthalpy/species conservation holds identically:
/// `m_dot = u * K_max * (p_a - p_b)`, with enthalpy and carried quantities
/// convected at the upstream side's intensive values.
#[derive(Debug, Clone)]
pub struct PourValve {
    max_conductance_kg_s_pa: f64,
    carried: usize,
    ports: [PortSpec; 3],
}

impl PourValve {
    /// Create a pour valve on an identified [`StreamBasis`] (for example
    /// `kitchen_liquid_v1` or `kitchen_gas_v1`).
    pub fn identified(
        max_conductance_kg_s_pa: f64,
        basis: StreamBasis,
    ) -> Result<Self, KitchenElementError> {
        let k = positive(
            "max_conductance_kg_s_pa [kg/(s Pa)]",
            max_conductance_kg_s_pa,
        )?;
        let carried = basis.quantities().len();
        let port_a =
            PortSpec::identified_stream(stable_id("a")?, PortRole::EffortIn, basis.clone())
                .map_err(KitchenElementError::StreamBasis)?;
        let port_b = PortSpec::identified_stream(stable_id("b")?, PortRole::EffortIn, basis)
            .map_err(KitchenElementError::StreamBasis)?;
        let port_u = signal_in_port("u", 1)?;
        Ok(Self {
            max_conductance_kg_s_pa: k,
            carried,
            ports: [port_a, port_b, port_u],
        })
    }

    /// Create an unidentified pour valve carrying `carried` scalar quantities.
    pub fn new(max_conductance_kg_s_pa: f64, carried: usize) -> Result<Self, KitchenElementError> {
        let k = positive(
            "max_conductance_kg_s_pa [kg/(s Pa)]",
            max_conductance_kg_s_pa,
        )?;
        let port_a = PortSpec::stream(stable_id("a")?, PortRole::EffortIn, carried)
            .map_err(KitchenElementError::StreamBasis)?;
        let port_b = PortSpec::stream(stable_id("b")?, PortRole::EffortIn, carried)
            .map_err(KitchenElementError::StreamBasis)?;
        let port_u = signal_in_port("u", 1)?;
        Ok(Self {
            max_conductance_kg_s_pa: k,
            carried,
            ports: [port_a, port_b, port_u],
        })
    }

    /// Maximum flow conductance `K_max` [kg/(s Pa)].
    #[must_use]
    pub fn max_conductance_kg_s_pa(&self) -> f64 {
        self.max_conductance_kg_s_pa
    }

    fn stream_width(&self) -> usize {
        STREAM_CARRIED + self.carried
    }

    fn validate_and_flow(&self, inputs: &[f64]) -> Result<(f64, usize, f64), KitchenElementError> {
        let w = self.stream_width();
        check_len("inputs", inputs.len(), 2 * w + 1)?;
        inputs_finite(inputs)?;
        let u = unit_interval("valve opening u", inputs[2 * w])?;
        let dp = inputs[STREAM_PRESSURE] - inputs[w + STREAM_PRESSURE];
        let m_dot = finite("mass_rate [kg/s]", u * self.max_conductance_kg_s_pa * dp)?;
        let upstream = if dp >= 0.0 { 0 } else { w };
        Ok((m_dot, upstream, u))
    }
}

impl Component for PourValve {
    type State = ();
    type Error = KitchenElementError;

    const STATE_CHARTER: Option<StateIdentityCharterV2> = Some(StateIdentityCharterV2 {
        owner: "fs-system::elements::kitchen::PourValve",
        state_family: "stateless",
        schema_grammar: "(): signal-gated stream pour valve stores no state",
        codec_grammar: "no words",
        codec_version: 1,
    });

    fn encode_state(&self, (): &(), _words: &mut Vec<u64>) -> bool {
        true
    }

    fn decode_state(&self, words: &[u64]) -> Option<()> {
        words.is_empty().then_some(())
    }

    fn identity_words(&self, words: &mut Vec<u64>) {
        words.extend([self.max_conductance_kg_s_pa.to_bits(), self.carried as u64]);
    }

    fn ports(&self) -> &[PortSpec] {
        &self.ports
    }

    fn class(&self) -> Class {
        Class::Smooth
    }

    fn stored_energy_j(&self, (): &()) -> Result<f64, KitchenElementError> {
        Ok(0.0)
    }

    fn stored_mass_kg(&self, (): &()) -> Result<Option<f64>, KitchenElementError> {
        Ok(Some(0.0))
    }

    fn stored_carried_quantity(
        &self,
        (): &(),
        carried: usize,
    ) -> Result<Option<f64>, KitchenElementError> {
        Ok((carried < self.carried).then_some(0.0))
    }

    fn end_of_step(&self, _port: usize) -> EndOfStep {
        EndOfStep::Untold
    }

    fn propose(
        &self,
        (): &(),
        dt_s: f64,
        inputs: &[f64],
        (): &mut (),
        outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<Proposal, KitchenElementError> {
        cx.checkpoint()?;
        positive("dt_s [s]", dt_s)?;
        let w = self.stream_width();
        check_len("outputs", outputs.len(), 2 * w)?;
        let (m_dot, upstream, _u) = self.validate_and_flow(inputs)?;
        outputs[STREAM_MASS_RATE] = m_dot;
        outputs[w + STREAM_MASS_RATE] = -m_dot;
        for idx in STREAM_SPECIFIC_ENTHALPY..w {
            let crossing = finite("stream transport", m_dot * inputs[upstream + idx])?;
            outputs[idx] = crossing;
            outputs[w + idx] = -crossing;
        }
        let scale_j = dt_s * outputs[STREAM_ENTHALPY_RATE].abs();
        Ok(Proposal::Step(Receipt::lossless(0.0, roundoff(scale_j))))
    }
}

impl PortTangent for PourValve {
    fn jvp(
        &self,
        (): &(),
        dt_s: f64,
        inputs: &[f64],
        d_inputs: &[f64],
        d_outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), KitchenElementError> {
        cx.checkpoint()?;
        positive("dt_s [s]", dt_s)?;
        let w = self.stream_width();
        check_len("d_inputs", d_inputs.len(), 2 * w + 1)?;
        check_len("d_outputs", d_outputs.len(), 2 * w)?;
        inputs_finite(d_inputs)?;
        let (m_dot, upstream, u) = self.validate_and_flow(inputs)?;
        let dp = inputs[STREAM_PRESSURE] - inputs[w + STREAM_PRESSURE];
        let d_dp = d_inputs[STREAM_PRESSURE] - d_inputs[w + STREAM_PRESSURE];
        let dm_dot = finite(
            "dm_dot [kg/s]",
            self.max_conductance_kg_s_pa * (u * d_dp + dp * d_inputs[2 * w]),
        )?;
        d_outputs[STREAM_MASS_RATE] = dm_dot;
        d_outputs[w + STREAM_MASS_RATE] = -dm_dot;
        for idx in STREAM_SPECIFIC_ENTHALPY..w {
            let d_cross = finite(
                "d_stream_transport",
                dm_dot * inputs[upstream + idx] + m_dot * d_inputs[upstream + idx],
            )?;
            d_outputs[idx] = d_cross;
            d_outputs[w + idx] = -d_cross;
        }
        Ok(())
    }

    fn vjp(
        &self,
        (): &(),
        dt_s: f64,
        inputs: &[f64],
        bar_outputs: &[f64],
        bar_inputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), KitchenElementError> {
        cx.checkpoint()?;
        positive("dt_s [s]", dt_s)?;
        let w = self.stream_width();
        check_len("bar_outputs", bar_outputs.len(), 2 * w)?;
        check_len("bar_inputs", bar_inputs.len(), 2 * w + 1)?;
        inputs_finite(bar_outputs)?;
        let (m_dot, upstream, u) = self.validate_and_flow(inputs)?;
        bar_inputs.fill(0.0);
        let mut bar_m_dot = bar_outputs[STREAM_MASS_RATE] - bar_outputs[w + STREAM_MASS_RATE];
        for idx in STREAM_SPECIFIC_ENTHALPY..w {
            let bar_c = bar_outputs[idx] - bar_outputs[w + idx];
            bar_m_dot += bar_c * inputs[upstream + idx];
            bar_inputs[upstream + idx] = finite("bar intensive", m_dot * bar_c)?;
        }
        let dp = inputs[STREAM_PRESSURE] - inputs[w + STREAM_PRESSURE];
        bar_inputs[STREAM_PRESSURE] =
            finite("bar p_a", self.max_conductance_kg_s_pa * u * bar_m_dot)?;
        bar_inputs[w + STREAM_PRESSURE] =
            finite("bar p_b", -self.max_conductance_kg_s_pa * u * bar_m_dot)?;
        bar_inputs[2 * w] = finite("bar u", self.max_conductance_kg_s_pa * dp * bar_m_dot)?;
        Ok(())
    }
}

// ===========================================================================
// 3. StreamBasisEmbedder (T2 conservative subset -> superset adapter)
// ===========================================================================

/// Stateless conservative adapter mapping a subset [`StreamBasis`] port
/// (`subset`) into a canonical superset [`StreamBasis`] port (`superset`, e.g.
/// `kitchen_gas_v1`, `kitchen_liquid_v1`, or `refrigerant_v1`) by zero-padding
/// absent species without losing or inventing mass, enthalpy, or species.
///
/// On forward flow (`p_subset >= p_superset`), subset species route semantically
/// to their mapped slots in `superset` while absent species carry exact `0.0`.
/// On reverse flow (`p_superset > p_subset`), any nonzero absent species in
/// `superset \ subset` fails closed with [`KitchenElementError::ReverseFlowAbsentSpecies`]
/// so species can never silently vanish across the basis boundary.
#[derive(Debug, Clone)]
pub struct StreamBasisEmbedder {
    conductance_kg_s_pa: f64,
    subset_carried: usize,
    superset_carried: usize,
    /// For each local subset carried coordinate `i`, its matching local carried
    /// index in `superset`.
    subset_to_superset: Vec<usize>,
    /// True for each local superset carried index that is NOT present in `subset`.
    superset_absent: Vec<bool>,
    ports: [PortSpec; 2],
    layout_carried_len: usize,
}

impl StreamBasisEmbedder {
    /// Construct a conservative embedder from `subset` into `superset`.
    ///
    /// # Errors
    /// Refuses non-positive conductance, mismatched enthalpy references
    /// ([`KitchenElementError::DatumMismatch`]), or any species in `subset`
    /// absent from `superset`.
    pub fn new(
        conductance_kg_s_pa: f64,
        subset: StreamBasis,
        superset: StreamBasis,
    ) -> Result<Self, KitchenElementError> {
        let k = positive("conductance_kg_s_pa [kg/(s Pa)]", conductance_kg_s_pa)?;
        if subset.enthalpy_reference() != superset.enthalpy_reference() {
            return Err(KitchenElementError::DatumMismatch {
                expected: superset.enthalpy_reference().as_str().to_owned(),
                actual: subset.enthalpy_reference().as_str().to_owned(),
            });
        }
        let mut subset_to_superset = Vec::with_capacity(subset.quantities().len());
        let mut superset_absent = vec![true; superset.quantities().len()];
        for (idx, qty) in subset.quantities().iter().enumerate() {
            let Some(pos) = superset.quantities().iter().position(|known| known == qty) else {
                return Err(KitchenElementError::StreamBasis(
                    ContractViolation::StreamCoordinate {
                        a: "subset".to_owned(),
                        b: "superset".to_owned(),
                        carried: idx,
                    },
                ));
            };
            subset_to_superset.push(pos);
            superset_absent[pos] = false;
        }
        let subset_carried = subset.quantities().len();
        let superset_carried = superset.quantities().len();
        let port_sub =
            PortSpec::identified_stream(stable_id("subset")?, PortRole::EffortIn, subset)
                .map_err(KitchenElementError::StreamBasis)?;
        let port_sup =
            PortSpec::identified_stream(stable_id("superset")?, PortRole::EffortIn, superset)
                .map_err(KitchenElementError::StreamBasis)?;
        let ports = [port_sub, port_sup];
        let layout = PortLayout::new(&ports).map_err(KitchenElementError::StreamBasis)?;
        let layout_carried_len = layout.carried_len();
        Ok(Self {
            conductance_kg_s_pa: k,
            subset_carried,
            superset_carried,
            subset_to_superset,
            superset_absent,
            ports,
            layout_carried_len,
        })
    }

    /// Zero-pad a subset mass-fraction (or species-rate) slice into canonical
    /// superset order.
    pub fn embed_vector(&self, subset_values: &[f64]) -> Result<Vec<f64>, KitchenElementError> {
        check_len("subset_values", subset_values.len(), self.subset_carried)?;
        inputs_finite(subset_values)?;
        let mut out = vec![0.0; self.superset_carried];
        for (&src, &dst_idx) in subset_values.iter().zip(&self.subset_to_superset) {
            out[dst_idx] = src;
        }
        Ok(out)
    }

    /// Project a superset mass-fraction (or species-rate) slice back onto the
    /// subset basis, failing closed if any absent species is nonzero.
    pub fn project_vector(&self, superset_values: &[f64]) -> Result<Vec<f64>, KitchenElementError> {
        check_len(
            "superset_values",
            superset_values.len(),
            self.superset_carried,
        )?;
        inputs_finite(superset_values)?;
        for (slot, (&val, &absent)) in superset_values
            .iter()
            .zip(&self.superset_absent)
            .enumerate()
        {
            if absent && val != 0.0 {
                return Err(KitchenElementError::ReverseFlowAbsentSpecies {
                    superset_slot: slot,
                    fraction: val,
                });
            }
        }
        let mut out = Vec::with_capacity(self.subset_carried);
        for &src_idx in &self.subset_to_superset {
            out.push(superset_values[src_idx]);
        }
        Ok(out)
    }

    fn sub_width(&self) -> usize {
        STREAM_CARRIED + self.subset_carried
    }

    fn sup_width(&self) -> usize {
        STREAM_CARRIED + self.superset_carried
    }

    fn validate_and_flow(&self, inputs: &[f64]) -> Result<(f64, bool), KitchenElementError> {
        let w_sub = self.sub_width();
        let w_sup = self.sup_width();
        check_len("inputs", inputs.len(), w_sub + w_sup)?;
        inputs_finite(inputs)?;
        let dp = inputs[STREAM_PRESSURE] - inputs[w_sub + STREAM_PRESSURE];
        let m_dot = finite("mass_rate [kg/s]", self.conductance_kg_s_pa * dp)?;
        let forward = dp >= 0.0;
        if !forward && m_dot != 0.0 {
            for (slot, &absent) in self.superset_absent.iter().enumerate() {
                let frac = inputs[w_sub + STREAM_CARRIED + slot];
                if absent && frac != 0.0 {
                    return Err(KitchenElementError::ReverseFlowAbsentSpecies {
                        superset_slot: slot,
                        fraction: frac,
                    });
                }
            }
        }
        Ok((m_dot, forward))
    }
}

impl Component for StreamBasisEmbedder {
    type State = ();
    type Error = KitchenElementError;

    const STATE_CHARTER: Option<StateIdentityCharterV2> = Some(StateIdentityCharterV2 {
        owner: "fs-system::elements::kitchen::StreamBasisEmbedder",
        state_family: "stateless",
        schema_grammar: "(): stateless subset-to-superset stream basis embedder",
        codec_grammar: "no words",
        codec_version: 1,
    });

    fn encode_state(&self, (): &(), _words: &mut Vec<u64>) -> bool {
        true
    }

    fn decode_state(&self, words: &[u64]) -> Option<()> {
        words.is_empty().then_some(())
    }

    fn identity_words(&self, words: &mut Vec<u64>) {
        words.extend([
            self.conductance_kg_s_pa.to_bits(),
            self.subset_carried as u64,
            self.superset_carried as u64,
        ]);
        for &slot in &self.subset_to_superset {
            words.push(slot as u64);
        }
    }

    fn ports(&self) -> &[PortSpec] {
        &self.ports
    }

    fn class(&self) -> Class {
        Class::Smooth
    }

    fn stored_energy_j(&self, (): &()) -> Result<f64, KitchenElementError> {
        Ok(0.0)
    }

    fn stored_mass_kg(&self, (): &()) -> Result<Option<f64>, KitchenElementError> {
        Ok(Some(0.0))
    }

    fn stored_carried_quantity(
        &self,
        (): &(),
        carried: usize,
    ) -> Result<Option<f64>, KitchenElementError> {
        Ok((carried < self.layout_carried_len).then_some(0.0))
    }

    fn end_of_step(&self, _port: usize) -> EndOfStep {
        EndOfStep::Untold
    }

    fn propose(
        &self,
        (): &(),
        dt_s: f64,
        inputs: &[f64],
        (): &mut (),
        outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<Proposal, KitchenElementError> {
        cx.checkpoint()?;
        positive("dt_s [s]", dt_s)?;
        let w_sub = self.sub_width();
        let w_sup = self.sup_width();
        check_len("outputs", outputs.len(), w_sub + w_sup)?;
        let (m_dot, forward) = self.validate_and_flow(inputs)?;

        outputs.fill(0.0);
        outputs[STREAM_MASS_RATE] = m_dot;
        outputs[w_sub + STREAM_MASS_RATE] = -m_dot;

        let h_up = if forward {
            inputs[STREAM_SPECIFIC_ENTHALPY]
        } else {
            inputs[w_sub + STREAM_SPECIFIC_ENTHALPY]
        };
        let h_dot = finite("enthalpy_rate [W]", m_dot * h_up)?;
        outputs[STREAM_ENTHALPY_RATE] = h_dot;
        outputs[w_sub + STREAM_ENTHALPY_RATE] = -h_dot;

        for (sub_i, &sup_i) in self.subset_to_superset.iter().enumerate() {
            let y_up = if forward {
                inputs[STREAM_CARRIED + sub_i]
            } else {
                inputs[w_sub + STREAM_CARRIED + sup_i]
            };
            let s_dot = finite("species_rate [kg/s]", m_dot * y_up)?;
            outputs[STREAM_CARRIED + sub_i] = s_dot;
            outputs[w_sub + STREAM_CARRIED + sup_i] = -s_dot;
        }

        let scale_j = dt_s * h_dot.abs();
        Ok(Proposal::Step(Receipt::lossless(0.0, roundoff(scale_j))))
    }
}

impl PortTangent for StreamBasisEmbedder {
    fn jvp(
        &self,
        (): &(),
        dt_s: f64,
        inputs: &[f64],
        d_inputs: &[f64],
        d_outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), KitchenElementError> {
        cx.checkpoint()?;
        positive("dt_s [s]", dt_s)?;
        let w_sub = self.sub_width();
        let w_sup = self.sup_width();
        check_len("d_inputs", d_inputs.len(), w_sub + w_sup)?;
        check_len("d_outputs", d_outputs.len(), w_sub + w_sup)?;
        inputs_finite(d_inputs)?;
        let (m_dot, forward) = self.validate_and_flow(inputs)?;

        d_outputs.fill(0.0);
        let dm_dot = finite(
            "dm_dot [kg/s]",
            self.conductance_kg_s_pa
                * (d_inputs[STREAM_PRESSURE] - d_inputs[w_sub + STREAM_PRESSURE]),
        )?;
        d_outputs[STREAM_MASS_RATE] = dm_dot;
        d_outputs[w_sub + STREAM_MASS_RATE] = -dm_dot;

        let (h_up, dh_up) = if forward {
            (
                inputs[STREAM_SPECIFIC_ENTHALPY],
                d_inputs[STREAM_SPECIFIC_ENTHALPY],
            )
        } else {
            (
                inputs[w_sub + STREAM_SPECIFIC_ENTHALPY],
                d_inputs[w_sub + STREAM_SPECIFIC_ENTHALPY],
            )
        };
        let dh_dot = finite("dH_dot [W]", dm_dot * h_up + m_dot * dh_up)?;
        d_outputs[STREAM_ENTHALPY_RATE] = dh_dot;
        d_outputs[w_sub + STREAM_ENTHALPY_RATE] = -dh_dot;

        for (sub_i, &sup_i) in self.subset_to_superset.iter().enumerate() {
            let (y_up, dy_up) = if forward {
                (
                    inputs[STREAM_CARRIED + sub_i],
                    d_inputs[STREAM_CARRIED + sub_i],
                )
            } else {
                (
                    inputs[w_sub + STREAM_CARRIED + sup_i],
                    d_inputs[w_sub + STREAM_CARRIED + sup_i],
                )
            };
            let ds_dot = finite("d_species_rate [kg/s]", dm_dot * y_up + m_dot * dy_up)?;
            d_outputs[STREAM_CARRIED + sub_i] = ds_dot;
            d_outputs[w_sub + STREAM_CARRIED + sup_i] = -ds_dot;
        }
        Ok(())
    }

    fn vjp(
        &self,
        (): &(),
        dt_s: f64,
        inputs: &[f64],
        bar_outputs: &[f64],
        bar_inputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), KitchenElementError> {
        cx.checkpoint()?;
        positive("dt_s [s]", dt_s)?;
        let w_sub = self.sub_width();
        let w_sup = self.sup_width();
        check_len("bar_outputs", bar_outputs.len(), w_sub + w_sup)?;
        check_len("bar_inputs", bar_inputs.len(), w_sub + w_sup)?;
        inputs_finite(bar_outputs)?;
        let (m_dot, forward) = self.validate_and_flow(inputs)?;

        bar_inputs.fill(0.0);
        let mut bar_m = bar_outputs[STREAM_MASS_RATE] - bar_outputs[w_sub + STREAM_MASS_RATE];
        let bar_h = bar_outputs[STREAM_ENTHALPY_RATE] - bar_outputs[w_sub + STREAM_ENTHALPY_RATE];
        let h_idx = if forward {
            STREAM_SPECIFIC_ENTHALPY
        } else {
            w_sub + STREAM_SPECIFIC_ENTHALPY
        };
        bar_m += bar_h * inputs[h_idx];
        bar_inputs[h_idx] = finite("bar h", m_dot * bar_h)?;

        for (sub_i, &sup_i) in self.subset_to_superset.iter().enumerate() {
            let bar_s =
                bar_outputs[STREAM_CARRIED + sub_i] - bar_outputs[w_sub + STREAM_CARRIED + sup_i];
            let y_idx = if forward {
                STREAM_CARRIED + sub_i
            } else {
                w_sub + STREAM_CARRIED + sup_i
            };
            bar_m += bar_s * inputs[y_idx];
            bar_inputs[y_idx] = finite("bar y", m_dot * bar_s)?;
        }
        bar_inputs[STREAM_PRESSURE] = finite("bar p_sub", self.conductance_kg_s_pa * bar_m)?;
        bar_inputs[w_sub + STREAM_PRESSURE] =
            finite("bar p_sup", -self.conductance_kg_s_pa * bar_m)?;
        Ok(())
    }
}

// ===========================================================================
// 4. EnthalpyDatumAdapter (exact constant enthalpy-reference shift)
// ===========================================================================

/// Stateless conservative adapter applying an exact constant enthalpy offset
/// `Delta h_ref` [J/kg] between two named enthalpy reference datums (for
/// example `"iapws-if97-273.16K"` and `"janaf-298.15K-formation"`, or
/// `"iir-273.15K"`).
///
/// Honors Round-2 Forensic Audit Amendment #1: does **not** sit as an
/// uncompensated shift on a `Carrier::Stream` bond (which would violate
/// `fs-ports::audit_step` First-Law energy balance by `m_dot * Delta h_ref`).
/// Instead exposes signal-carried datum conversion ports (`from: SignalIn[2]`
/// `[m_dot, h_from]` -> `to: SignalOut[3]` `[h_to, H_dot_to, P_shift]`) plus
/// direct evaluator conversion methods with exact roundtrip conservation and
/// datum-identifier verification.
#[derive(Debug, Clone)]
pub struct EnthalpyDatumAdapter {
    datum_from: StableId,
    datum_to: StableId,
    delta_h_ref_j_kg: f64,
    ports: [PortSpec; 2],
}

impl EnthalpyDatumAdapter {
    /// Construct a datum adapter shifting `datum_from` -> `datum_to` by
    /// `h_to = h_from + delta_h_ref_j_kg`.
    pub fn new(
        datum_from: StableId,
        datum_to: StableId,
        delta_h_ref_j_kg: f64,
    ) -> Result<Self, KitchenElementError> {
        let delta = finite("delta_h_ref_j_kg [J/kg]", delta_h_ref_j_kg)?;
        if datum_from == datum_to && delta != 0.0 {
            return Err(KitchenElementError::DatumMismatch {
                expected: "distinct datums when delta_h_ref != 0".to_owned(),
                actual: datum_from.as_str().to_owned(),
            });
        }
        Ok(Self {
            datum_from,
            datum_to,
            delta_h_ref_j_kg: delta,
            ports: [signal_in_port("from", 2)?, signal_out_port("to", 3)?],
        })
    }

    /// Canonical liquid-water adapter from `"iapws-if97-273.16K"` to
    /// `"janaf-298.15K-formation"`.
    pub fn if97_to_janaf_h2o() -> Result<Self, KitchenElementError> {
        Self::new(
            stable_id("iapws-if97-273.16K")?,
            stable_id(ENTHALPY_REF_JANAF_298K_FORMATION)?,
            H2O_IF97_TO_JANAF_298K_J_KG,
        )
    }

    /// Exact inverse adapter (`datum_to -> datum_from` with `-delta_h_ref_j_kg`).
    pub fn inverse(&self) -> Result<Self, KitchenElementError> {
        Self::new(
            self.datum_to.clone(),
            self.datum_from.clone(),
            -self.delta_h_ref_j_kg,
        )
    }

    /// Source enthalpy reference identifier.
    #[must_use]
    pub fn datum_from(&self) -> &StableId {
        &self.datum_from
    }

    /// Target enthalpy reference identifier.
    #[must_use]
    pub fn datum_to(&self) -> &StableId {
        &self.datum_to
    }

    /// Constant specific enthalpy shift `h_to - h_from` [J/kg].
    #[must_use]
    pub fn delta_h_ref_j_kg(&self) -> f64 {
        self.delta_h_ref_j_kg
    }

    /// Verify that a source/target [`StreamBasis`] pair matches this adapter's
    /// declared enthalpy reference identifiers.
    pub fn verify_bases(
        &self,
        source: &StreamBasis,
        target: &StreamBasis,
    ) -> Result<(), KitchenElementError> {
        if source.enthalpy_reference() != &self.datum_from {
            return Err(KitchenElementError::DatumMismatch {
                expected: self.datum_from.as_str().to_owned(),
                actual: source.enthalpy_reference().as_str().to_owned(),
            });
        }
        if target.enthalpy_reference() != &self.datum_to {
            return Err(KitchenElementError::DatumMismatch {
                expected: self.datum_to.as_str().to_owned(),
                actual: target.enthalpy_reference().as_str().to_owned(),
            });
        }
        Ok(())
    }

    /// Convert a specific enthalpy [J/kg] from `datum_from` to `datum_to`.
    pub fn convert_specific_enthalpy(&self, h_from_j_kg: f64) -> Result<f64, KitchenElementError> {
        let h = finite("h_from [J/kg]", h_from_j_kg)?;
        finite("h_to [J/kg]", h + self.delta_h_ref_j_kg)
    }

    /// Convert an enthalpy rate [W] at mass flow `mass_rate_kg_s` [kg/s].
    pub fn convert_enthalpy_rate(
        &self,
        mass_rate_kg_s: f64,
        enthalpy_rate_from_w: f64,
    ) -> Result<f64, KitchenElementError> {
        let m = finite("mass_rate [kg/s]", mass_rate_kg_s)?;
        let h_dot = finite("enthalpy_rate_from [W]", enthalpy_rate_from_w)?;
        finite("enthalpy_rate_to [W]", h_dot + m * self.delta_h_ref_j_kg)
    }

    /// Check that a stream port's enthalpy reference matches `datum_from`.
    pub fn verify_source_port(&self, port: &PortSpec) -> Result<(), KitchenElementError> {
        if port.carrier() != Carrier::Stream {
            return Err(KitchenElementError::DatumMismatch {
                expected: self.datum_from.as_str().to_owned(),
                actual: "non-stream port".to_owned(),
            });
        }
        let Some(basis) = port.stream_basis() else {
            return Err(KitchenElementError::DatumMismatch {
                expected: self.datum_from.as_str().to_owned(),
                actual: "unidentified stream".to_owned(),
            });
        };
        if basis.enthalpy_reference() != &self.datum_from {
            return Err(KitchenElementError::DatumMismatch {
                expected: self.datum_from.as_str().to_owned(),
                actual: basis.enthalpy_reference().as_str().to_owned(),
            });
        }
        Ok(())
    }
}

impl Component for EnthalpyDatumAdapter {
    type State = ();
    type Error = KitchenElementError;

    const STATE_CHARTER: Option<StateIdentityCharterV2> = Some(StateIdentityCharterV2 {
        owner: "fs-system::elements::kitchen::EnthalpyDatumAdapter",
        state_family: "stateless",
        schema_grammar: "(): stateless enthalpy-reference datum shift adapter",
        codec_grammar: "no words",
        codec_version: 1,
    });

    fn encode_state(&self, (): &(), _words: &mut Vec<u64>) -> bool {
        true
    }

    fn decode_state(&self, words: &[u64]) -> Option<()> {
        words.is_empty().then_some(())
    }

    fn identity_words(&self, words: &mut Vec<u64>) {
        words.push(self.delta_h_ref_j_kg.to_bits());
        for datum in [self.datum_from.as_str(), self.datum_to.as_str()] {
            let bytes = datum.as_bytes();
            words.push(bytes.len() as u64);
            for chunk in bytes.chunks(8) {
                let mut buf = [0_u8; 8];
                buf[..chunk.len()].copy_from_slice(chunk);
                words.push(u64::from_le_bytes(buf));
            }
        }
    }

    fn ports(&self) -> &[PortSpec] {
        &self.ports
    }

    fn class(&self) -> Class {
        Class::Smooth
    }

    fn stored_energy_j(&self, (): &()) -> Result<f64, KitchenElementError> {
        Ok(0.0)
    }

    fn end_of_step(&self, _port: usize) -> EndOfStep {
        EndOfStep::Untold
    }

    fn propose(
        &self,
        (): &(),
        dt_s: f64,
        inputs: &[f64],
        (): &mut (),
        outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<Proposal, KitchenElementError> {
        cx.checkpoint()?;
        positive("dt_s [s]", dt_s)?;
        check_len("inputs", inputs.len(), 2)?;
        check_len("outputs", outputs.len(), 3)?;
        inputs_finite(inputs)?;
        let m_dot = inputs[0];
        let h_from = inputs[1];
        let h_to = self.convert_specific_enthalpy(h_from)?;
        let h_dot_to = finite("enthalpy_rate_to [W]", m_dot * h_to)?;
        let shift_power_w = finite("datum_shift_power [W]", m_dot * self.delta_h_ref_j_kg)?;
        outputs[0] = h_to;
        outputs[1] = h_dot_to;
        outputs[2] = shift_power_w;
        Ok(Proposal::Step(Receipt::lossless(0.0, 0.0)))
    }
}

impl PortTangent for EnthalpyDatumAdapter {
    fn jvp(
        &self,
        (): &(),
        dt_s: f64,
        inputs: &[f64],
        d_inputs: &[f64],
        d_outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), KitchenElementError> {
        cx.checkpoint()?;
        positive("dt_s [s]", dt_s)?;
        check_len("inputs", inputs.len(), 2)?;
        check_len("d_inputs", d_inputs.len(), 2)?;
        check_len("d_outputs", d_outputs.len(), 3)?;
        inputs_finite(inputs)?;
        inputs_finite(d_inputs)?;
        let m_dot = inputs[0];
        let h_to = self.convert_specific_enthalpy(inputs[1])?;
        d_outputs[0] = d_inputs[1];
        d_outputs[1] = finite("dH_dot_to", h_to * d_inputs[0] + m_dot * d_inputs[1])?;
        d_outputs[2] = finite("dP_shift", self.delta_h_ref_j_kg * d_inputs[0])?;
        Ok(())
    }

    fn vjp(
        &self,
        (): &(),
        dt_s: f64,
        inputs: &[f64],
        bar_outputs: &[f64],
        bar_inputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), KitchenElementError> {
        cx.checkpoint()?;
        positive("dt_s [s]", dt_s)?;
        check_len("inputs", inputs.len(), 2)?;
        check_len("bar_outputs", bar_outputs.len(), 3)?;
        check_len("bar_inputs", bar_inputs.len(), 2)?;
        inputs_finite(inputs)?;
        inputs_finite(bar_outputs)?;
        let m_dot = inputs[0];
        let h_to = self.convert_specific_enthalpy(inputs[1])?;
        bar_inputs[0] = finite(
            "bar m_dot",
            h_to * bar_outputs[1] + self.delta_h_ref_j_kg * bar_outputs[2],
        )?;
        bar_inputs[1] = finite("bar h_from", bar_outputs[0] + m_dot * bar_outputs[1])?;
        Ok(())
    }
}
