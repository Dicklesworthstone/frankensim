//! ASHRAE 205 RS0003 v2 fan performance tables. The first coordinate is
//! standard flow or a discrete speed number. Static pressure varies fastest.
//! This is a table query, not a determination of stability or motor input.

use super::{
    CurveAxis, CurveCard, CurveNormalization, Dims, MatDbError, Provenance, ValidityDomain, invalid,
};

const FLOW: Dims = Dims([3, 0, -1, 0, 0, 0]);
const PA: Dims = Dims([-1, 1, -2, 0, 0, 0]);
const W: Dims = Dims([2, 1, -3, 0, 0, 0]);
const REV_PER_S: Dims = Dims([0, 0, -1, 0, 0, 0]);

/// The two layouts place standard volumetric flow on opposite sides of the map.
pub enum FanControl {
    /// Standard air volume flow [m³/s] is a grid axis.
    Continuous {
        /// Standard flow coordinates in source order [m³/s].
        flow_m3_s: Vec<f64>,
    },
    /// Speed is a selector. Standard flow [m³/s] is a lookup column.
    Discrete {
        /// Ordered speed numbers as printed in the source.
        numbers: Vec<u32>,
        /// One standard flow sample per grid point [m³/s].
        flow_m3_s: Vec<f64>,
    },
}

/// Operating coordinate in addition to static pressure.
#[derive(Clone, Copy, Debug)]
pub enum FanSetting {
    /// Standard air volume flow [m³/s].
    Flow(f64),
    /// Exact, one-based speed number.
    Speed(u32),
}

/// Simultaneous values on the normal-operation surface.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FanPerformance {
    /// Standard air volume flow [m³/s].
    pub flow_m3_s: f64,
    /// Mechanical power at the shaft [W].
    pub shaft_power_w: f64,
    /// Impeller revolutions per second.
    pub impeller_rev_s: f64,
}

/// Admitted RS0003 map. The private cards prevent scoring fractional speeds.
pub struct FanMap {
    discrete: Option<(Vec<u32>, CurveCard)>,
    shaft: CurveCard,
    impeller: CurveCard,
}

impl FanMap {
    /// Compile SI columns in representation order. Require an all-NORMAL map:
    /// a standby cell cannot serve as an interpolation neighbour.
    pub fn from_rs0003(
        control: FanControl,
        pressure_pa: Vec<f64>,
        shaft_w: Vec<f64>,
        rev_s: Vec<f64>,
        operation_state: &[&str],
        source: Provenance,
    ) -> Result<Self, MatDbError> {
        let (name, dims, first, discrete) = match control {
            FanControl::Continuous { flow_m3_s } => {
                ("standard_air_volumetric_flow_rate", FLOW, flow_m3_s, None)
            }
            FanControl::Discrete { numbers, flow_m3_s } => {
                if numbers.contains(&0) || flow_m3_s.iter().any(|&q| q < 0.0) {
                    return Err(invalid("fan speeds must be positive and flow nonnegative"));
                }
                let axis = numbers.iter().copied().map(f64::from).collect();
                ("speed_number", Dims::NONE, axis, Some((numbers, flow_m3_s)))
            }
        };
        if first.is_empty()
            || pressure_pa.is_empty()
            || first.len().checked_mul(pressure_pa.len()) != Some(operation_state.len())
        {
            return Err(invalid(
                "fan operation_state length does not match the grid",
            ));
        }
        if operation_state.iter().any(|&s| s != "NORMAL") {
            return Err(invalid("fan map requires NORMAL operation throughout"));
        }
        if first
            .iter()
            .chain(&pressure_pa)
            .chain(&shaft_w)
            .chain(&rev_s)
            .any(|&v| v < 0.0)
        {
            return Err(invalid(
                "negative fan flow, static pressure, shaft power or impeller speed",
            ));
        }
        let axis = |name: &str, dims| CurveAxis {
            name: name.into(),
            dims,
            origin: 0.0,
            scale: 1.0,
        };
        let pressure = "static_pressure_difference";
        let validity = ValidityDomain::unconstrained()
            .with(name, first[0], first[first.len() - 1])
            .with(pressure, pressure_pa[0], pressure_pa[pressure_pa.len() - 1]);
        // Absolute columns need no rating normalization. The first knot is
        // only the in-domain anchor required by the constitutive card.
        let column = |samples, output| {
            CurveCard::quantity_grid(
                vec![first.clone(), pressure_pa.clone()],
                samples,
                output,
                vec![axis(name, dims), axis(pressure, PA)],
                validity.clone(),
                vec![first[0], pressure_pa[0]],
                CurveNormalization::AsAuthored,
                source.clone(),
            )
        };
        let discrete = match discrete {
            Some((numbers, flows)) => Some((numbers, column(flows, FLOW)?)),
            None => None,
        };
        Ok(Self {
            discrete,
            shaft: column(shaft_w, W)?,
            impeller: column(rev_s, REV_PER_S)?,
        })
    }

    /// In-box interpolation only. At an exact discrete speed the grid
    /// contraction selects its row before interpolating along pressure.
    pub fn evaluate(
        &self,
        setting: FanSetting,
        pressure_pa: f64,
    ) -> Result<FanPerformance, MatDbError> {
        let mut scratch = [0.0; 2];
        let mut read =
            |card: &CurveCard, x| card.eval_in_domain_into(&[x, pressure_pa], &mut scratch);
        let (x, flow_m3_s) = match (&self.discrete, setting) {
            (None, FanSetting::Flow(q)) => (q, q),
            (Some((numbers, flow)), FanSetting::Speed(n)) => {
                if numbers.binary_search(&n).is_err() {
                    return Err(invalid("fan speed number is not present in this map"));
                }
                (f64::from(n), read(flow, f64::from(n))?)
            }
            _ => {
                return Err(invalid(
                    "fan setting does not match the operation control type",
                ));
            }
        };
        Ok(FanPerformance {
            flow_m3_s,
            shaft_power_w: read(&self.shaft, x)?,
            impeller_rev_s: read(&self.impeller, x)?,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn source() -> Provenance {
        Provenance {
            source: "RS0003 analytical test surface".into(),
            license: "MIT".into(),
            artifact: None,
        }
    }

    #[test]
    fn g1_standard_flow_and_pressure_reproduce_a_bilinear_fan_surface() {
        // Mechanical power = flow * pressure / 0.5, speed = 2 * flow + pressure / 100.
        let map = FanMap::from_rs0003(
            FanControl::Continuous {
                flow_m3_s: vec![1.0, 3.0],
            },
            vec![100.0, 400.0],
            vec![200.0, 800.0, 600.0, 2400.0],
            vec![3.0, 6.0, 7.0, 10.0],
            &["NORMAL"; 4],
            source(),
        )
        .unwrap();
        for (q, p) in [(1.0, 400.0), (3.0, 100.0), (1.5, 250.0)] {
            let actual = map.evaluate(FanSetting::Flow(q), p).unwrap();
            assert_eq!(actual.flow_m3_s, q);
            assert_eq!(actual.shaft_power_w, 2.0 * q * p);
            assert_eq!(actual.impeller_rev_s, 2.0 * q + p / 100.0);
        }
        assert!(map.evaluate(FanSetting::Speed(1), 100.0).is_err());
        assert!(
            map.evaluate(FanSetting::Flow(1.0), 400.0_f64.next_up())
                .is_err()
        );
        assert!(map.evaluate(FanSetting::Flow(f64::NAN), 100.0).is_err());
    }

    #[test]
    fn g0_discrete_fan_interpolates_pressure_but_never_speed_settings() {
        let build = |states: &[&str], powers| {
            FanMap::from_rs0003(
                FanControl::Discrete {
                    numbers: vec![1, 3],
                    flow_m3_s: vec![2.0, 1.0, 5.0, 3.0],
                },
                vec![0.0, 300.0],
                powers,
                vec![10.0, 10.0, 25.0, 25.0],
                states,
                source(),
            )
        };
        let powers = vec![50.0, 600.0, 250.0, 1500.0];
        let map = build(&["NORMAL"; 4], powers.clone()).unwrap();
        assert_eq!(
            map.evaluate(FanSetting::Speed(3), 150.0).unwrap(),
            FanPerformance {
                flow_m3_s: 4.0,
                shaft_power_w: 875.0,
                impeller_rev_s: 25.0
            },
        );
        assert!(map.evaluate(FanSetting::Speed(2), 150.0).is_err());
        assert!(map.evaluate(FanSetting::Flow(1.0), 150.0).is_err());
        assert!(build(&["NORMAL"; 4], vec![1.0; 3]).is_err());
        assert!(build(&["NORMAL"; 3], powers.clone()).is_err());
        assert!(build(&["NORMAL", "STANDBY", "NORMAL", "NORMAL"], powers).is_err());
    }
}
