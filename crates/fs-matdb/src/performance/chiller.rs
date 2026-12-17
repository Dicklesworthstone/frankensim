//! ASHRAE 205 RS0001 v2 cooling maps in authored SI coordinates.
//! Sequence is the fastest index. No sizing, cycling or scaling is inferred.

use super::{
    CurveAxis, CurveCard, CurveNormalization, Dims, MatDbError, Provenance, ValidityDomain, invalid,
};

const FLOW: Dims = Dims([3, 0, -1, 0, 0, 0]);
const K: Dims = Dims([0, 0, 0, 1, 0, 0]);
const W: Dims = Dims([2, 1, -3, 0, 0, 0]);

/// Compressor operation declared by the representation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CompressorControl {
    /// Only published sequence numbers may be selected.
    Discrete,
    /// Interpolate between the published capacity indices.
    Continuous,
}

/// The five coordinates of a point (f64) or its grid (Vec<f64>).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CoolingInputs<T> {
    /// Chilled liquid volume rate [m³/s].
    pub evaporator_flow_m3_s: T,
    /// Leaving chilled liquid temperature [K].
    pub evaporator_leaving_k: T,
    /// Condenser liquid volume rate [m³/s].
    pub condenser_flow_m3_s: T,
    /// Entering condenser liquid temperature [K].
    pub condenser_entering_k: T,
    /// Relative capacity index, starting at one.
    pub sequence: T,
}

impl<T> CoolingInputs<T> {
    fn ordered(self) -> [T; 5] {
        [
            self.evaporator_flow_m3_s,
            self.evaporator_leaving_k,
            self.condenser_flow_m3_s,
            self.condenser_entering_k,
            self.sequence,
        ]
    }
}

/// Five independent authored rates, each in watts.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CoolingOutputs<T> {
    /// Total chiller input power including auxiliaries.
    pub input_power_w: T,
    /// Net refrigeration capacity.
    pub evaporator_w: T,
    /// Net heat rejected to condenser liquid.
    pub condenser_w: T,
    /// Oil cooling outside the condenser.
    pub oil_cooler_w: T,
    /// Other heat rejection outside the condenser.
    pub auxiliary_w: T,
}

/// Private cards keep discrete compressor stages from being blended.
#[derive(Clone, Debug, PartialEq)]
pub struct ChillerMap {
    discrete: Option<Vec<f64>>,
    cards: CoolingOutputs<CurveCard>,
}

impl ChillerMap {
    /// Admit an unscaled, all-NORMAL cooling map. A non-normal neighbour
    /// cannot supply a corner of a multilinear operating cell.
    pub fn from_rs0001(
        control: CompressorControl,
        grid: CoolingInputs<Vec<f64>>,
        values: CoolingOutputs<Vec<f64>>,
        operation_state: &[&str],
        source: Provenance,
    ) -> Result<Self, MatDbError> {
        if grid.sequence.first() != Some(&1.0)
            || grid
                .sequence
                .iter()
                .any(|n| n.fract() != 0.0 || *n > f64::from(u32::MAX))
        {
            return Err(invalid("expected integer compressor stages starting at 1"));
        }
        let discrete = (control == CompressorControl::Discrete).then(|| grid.sequence.clone());
        let nodes = grid.ordered();
        let columns = [
            ("evaporator_liquid_volumetric_flow_rate", FLOW),
            ("evaporator_liquid_leaving_temperature", K),
            ("condenser_liquid_volumetric_flow_rate", FLOW),
            ("condenser_liquid_entering_temperature", K),
            ("compressor_sequence_number", Dims::NONE),
        ];
        let mut validity = ValidityDomain::unconstrained();
        let mut axes = Vec::with_capacity(5);
        let mut anchor = Vec::with_capacity(5);
        let mut count = 1_usize;
        for ((name, dims), row) in columns.into_iter().zip(&nodes) {
            if row.is_empty() || row.iter().any(|v| !v.is_finite() || *v <= 0.0) {
                return Err(invalid("chiller axes require positive finite coordinates"));
            }
            count = count
                .checked_mul(row.len())
                .ok_or(invalid("chiller grid size overflow"))?;
            validity = validity.with(name, row[0], row[row.len() - 1]);
            anchor.push(row[0]);
            axes.push(CurveAxis {
                name: name.into(),
                dims,
                origin: 0.0,
                scale: 1.0,
            });
        }
        if operation_state.len() != count || operation_state.iter().any(|s| *s != "NORMAL") {
            return Err(invalid(
                "expected a NORMAL state at each chiller grid point",
            ));
        }
        let card = |samples: Vec<f64>| {
            if samples.len() != count || samples.iter().any(|v| *v < 0.0 || !v.is_finite()) {
                return Err(invalid(
                    "expected nonnegative finite watts at every chiller knot",
                ));
            }
            CurveCard::quantity_grid(
                nodes.to_vec(),
                samples,
                W,
                axes.clone(),
                validity.clone(),
                anchor.clone(),
                CurveNormalization::AsAuthored,
                source.clone(),
            )
        };
        Ok(Self {
            discrete,
            cards: CoolingOutputs {
                input_power_w: card(values.input_power_w)?,
                evaporator_w: card(values.evaporator_w)?,
                condenser_w: card(values.condenser_w)?,
                oil_cooler_w: card(values.oil_cooler_w)?,
                auxiliary_w: card(values.auxiliary_w)?,
            },
        })
    }

    /// Return the five rates together or refuse the complete query.
    pub fn evaluate(&self, point: CoolingInputs<f64>) -> Result<CoolingOutputs<f64>, MatDbError> {
        if let Some(stages) = &self.discrete
            && stages
                .binary_search_by(|n| n.total_cmp(&point.sequence))
                .is_err()
        {
            return Err(invalid("discrete compressor requires a published stage"));
        }
        let x = point.ordered();
        let read = |card: &CurveCard| card.eval_in_domain_into(&x, &mut [0.0; 5]);
        Ok(CoolingOutputs {
            input_power_w: read(&self.cards.input_power_w)?,
            evaporator_w: read(&self.cards.evaporator_w)?,
            condenser_w: read(&self.cards.condenser_w)?,
            oil_cooler_w: read(&self.cards.oil_cooler_w)?,
            auxiliary_w: read(&self.cards.auxiliary_w)?,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn table(control: CompressorControl) -> ChillerMap {
        // Power is a multilinear function of all five source coordinates.
        let grid = CoolingInputs {
            evaporator_flow_m3_s: vec![0.125, 0.25],
            evaporator_leaving_k: vec![280.0, 284.0],
            condenser_flow_m3_s: vec![0.25, 0.5],
            condenser_entering_k: vec![300.0, 310.0],
            sequence: vec![1.0, 2.0],
        };
        let mut power = Vec::new();
        for &e in &grid.evaporator_flow_m3_s {
            for &t in &grid.evaporator_leaving_k {
                for &c in &grid.condenser_flow_m3_s {
                    for &u in &grid.condenser_entering_k {
                        for &s in &grid.sequence {
                            power.push((u - t) * (e + c) * s * 1000.0);
                        }
                    }
                }
            }
        }
        let data = CoolingOutputs {
            evaporator_w: power.iter().map(|p| 4.0 * p).collect(),
            condenser_w: power.iter().map(|p| 5.0 * p - 100.0).collect(),
            input_power_w: power,
            oil_cooler_w: vec![75.0; 32],
            auxiliary_w: vec![25.0; 32],
        };
        let source = Provenance {
            source: "Analytic chiller grid".into(),
            license: "MIT".into(),
            artifact: None,
        };
        ChillerMap::from_rs0001(control, grid, data, &["NORMAL"; 32], source).unwrap()
    }

    #[test]
    fn g1_multilinear_cooling_preserves_each_heat_path_and_stage_support() {
        let p = CoolingInputs {
            evaporator_flow_m3_s: 0.15625,
            evaporator_leaving_k: 283.0,
            condenser_flow_m3_s: 0.375,
            condenser_entering_k: 302.5,
            sequence: 1.5,
        };
        let continuous = table(CompressorControl::Continuous);
        let out = continuous.evaluate(p).unwrap();
        assert_eq!(out.input_power_w, 19.5 * 0.53125 * 1500.0);
        assert_eq!(out.evaporator_w, 4.0 * out.input_power_w);
        assert_eq!((out.oil_cooler_w, out.auxiliary_w), (75.0, 25.0));
        assert_eq!(
            out.condenser_w + 100.0,
            out.input_power_w + out.evaporator_w
        );
        assert!(
            continuous
                .evaluate(CoolingInputs {
                    condenser_flow_m3_s: 0.5_f64.next_up(),
                    ..p
                })
                .is_err()
        );
        let discrete = table(CompressorControl::Discrete);
        assert!(discrete.evaluate(p).is_err());
        let stage = CoolingInputs { sequence: 2.0, ..p };
        assert_eq!(discrete.evaluate(stage), continuous.evaluate(stage));
        assert_eq!(
            discrete.evaluate(stage).unwrap().input_power_w,
            19.5 * 0.53125 * 2000.0
        );
    }
}
