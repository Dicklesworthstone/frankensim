//! Card-bound lumped contact conductance at the live mean surface temperature.

use std::sync::Arc;

use fs_matdb::{
    InterfaceSystemCard, InterpolationPolicy, PropertyUsageReceipt, PropertyValue, QueryPoint,
};
use fs_scenario::assembly::draft::DraftInterfaceKind;

use super::{
    InterfaceCardEntry, InterfaceLoweringContext, LoweringError, ProvenanceRecorder,
    TEMPERATURE_DIMS, build_query_point,
};
use crate::elements::{ConductanceLaw, ConductanceMatrix, ElementError, InterfacePoint};

#[derive(Debug)]
pub(super) struct CardContact {
    card: InterfaceSystemCard,
    reference: PropertyUsageReceipt,
    point: QueryPoint,
    knots: Vec<(f64, f64)>,
    /// `Some(A)` means the property is R'' [m² K/W], so G = A/R''.
    area_m2: Option<f64>,
    series_conductance_w_k: Option<f64>,
}

impl CardContact {
    pub(super) fn element(
        mut self,
        series_conductance_w_k: Option<f64>,
    ) -> Result<ConductanceMatrix, ElementError> {
        if let Some(g) = series_conductance_w_k
            && !(g.is_finite() && g > 0.0)
        {
            return Err(ElementError::Parameter {
                name: "third-body conductance [W/K]",
                value: g,
            });
        }
        self.series_conductance_w_k = series_conductance_w_k;
        let weights = [(0, 1.0), (0, 0.0), (0, 0.0)];
        ConductanceMatrix::new(
            1,
            1,
            vec![InterfacePoint {
                a: weights,
                b: weights,
                // Normalize at 1 W/K, not at a possibly subnormal reference
                // sample. A later finite conductance then stays representable.
                conductance_w_k: 1.0,
            }],
        )
        .map(|element| element.following(Arc::new(self)))
    }
}

impl ConductanceLaw for CardContact {
    fn factor(&self, a: f64, b: f64) -> Result<(f64, [f64; 2]), String> {
        if ![a, b].into_iter().all(|t| t.is_finite() && t > 0.0) {
            return Err("thermal contact requires positive absolute temperatures".into());
        }
        // The interface card's T denotes the arithmetic mean of the two
        // surface temperatures. Neither side is silently chosen as the owner.
        let temperature = 0.5 * a + 0.5 * b;
        let point = self
            .point
            .clone()
            .with("T", temperature)
            .map_err(|error| error.to_string())?;
        let answer = self
            .card
            .claims()
            .query_pinned(&self.reference.property, &point, self.reference.selected)
            .map_err(|error| error.to_string())?;
        let value = answer.evidence.value.value;
        // The pinned query enforces both validity and knot span, including
        // at equilibrium. Use the right derivative at interior knots.
        let upper = self
            .knots
            .partition_point(|&(t, _)| t <= temperature)
            .clamp(1, self.knots.len() - 1);
        let (lo, hi) = (self.knots[upper - 1], self.knots[upper]);
        let slope = (hi.1 - lo.1) / (hi.0 - lo.0);
        let (mut conductance, mut derivative) = if let Some(area) = self.area_m2 {
            let conductance = area / value;
            (conductance, -conductance * (slope / value))
        } else {
            (value, slope)
        };
        if let Some(series) = self.series_conductance_w_k {
            // G_eff = G G_tim/(G + G_tim), evaluated without a product of
            // large conductances. dG_eff/dT = (G_tim/(G + G_tim))² dG/dT.
            let (small, large) = (conductance.min(series), conductance.max(series));
            let weight = if conductance <= series {
                1.0 / (1.0 + conductance / series)
            } else {
                let ratio = series / conductance;
                ratio / (1.0 + ratio)
            };
            conductance = small / (1.0 + small / large);
            derivative *= weight * weight;
        }
        let factor = conductance;
        let partial = 0.5 * derivative;
        if !(value.is_finite()
            && value > 0.0
            && factor.is_finite()
            && factor > 0.0
            && partial.is_finite())
        {
            return Err("thermal contact has an unrepresentable conductance or slope".into());
        }
        Ok((factor, [partial; 2]))
    }

    fn identity_words(&self, words: &mut Vec<u64>) {
        words.extend([
            u64::from_le_bytes(*b"thmcrv01"),
            self.area_m2.map_or(0, f64::to_bits),
            self.series_conductance_w_k.map_or(0, f64::to_bits),
        ]);
        for hash in [self.card.content_hash(), self.reference.content_hash()] {
            for word in hash.as_bytes().as_chunks::<8>().0 {
                words.push(u64::from_le_bytes(*word));
            }
        }
    }
}

/// Scalars, and curves over a coordinate other than T, keep the original
/// Conductance arithmetic and identity. A curve over T keeps its selected
/// claim and reference query, changing only T at runtime.
pub(super) fn bind(
    ctx: &InterfaceLoweringContext<'_>,
    entry: &InterfaceCardEntry,
    reference: &PropertyUsageReceipt,
    resistance_law: bool,
    recorder: &mut ProvenanceRecorder,
) -> Result<Option<CardContact>, LoweringError> {
    let scope = format!("interface:{}", ctx.interface.name);
    let invalid = |detail: &str| LoweringError::Invalid {
        item: scope.clone(),
        detail: detail.to_owned(),
    };
    let claim = entry
        .card
        .claims()
        .claim(reference.selected)
        .ok_or_else(|| invalid("the selected thermal contact claim is missing"))?;
    if matches!(claim.value, PropertyValue::Scalar { .. }) {
        return Ok(None);
    }
    let PropertyValue::Curve {
        abscissa,
        abscissa_dims,
        knots,
        ..
    } = &claim.value
    else {
        return Err(invalid("thermal contact requires a scalar or a curve"));
    };
    // Curves indexed over a static state axis (e.g., clamping pressure P [Pa]
    // in Atkins 1964 / Barzelay 1955 contact resistance packs) are already
    // resolved at the declared interface state by `query_thermal_conductance`
    // and do not vary with live surface temperature T.
    if abscissa != "T" {
        return Ok(None);
    }
    if *abscissa_dims != TEMPERATURE_DIMS
        || claim.interpolation != InterpolationPolicy::LinearInside
    {
        return Err(invalid(
            "thermal contact requires a LinearInside curve over T [K]",
        ));
    }
    if knots.len() < 2
        || !knots
            .iter()
            .all(|&(t, v)| t.is_finite() && t > 0.0 && v.is_finite() && v > 0.0)
        || !knots.windows(2).all(|pair| {
            pair[1].0 > pair[0].0 && ((pair[1].1 - pair[0].1) / (pair[1].0 - pair[0].0)).is_finite()
        })
    {
        return Err(invalid(
            "thermal contact requires positive Kelvin/property knots and finite slopes",
        ));
    }
    let DraftInterfaceKind::ThermalContact { state, .. } = &ctx.interface.kind else {
        return Err(invalid(
            "thermal contact curve requires a thermal-contact interface",
        ));
    };
    let env = ctx.query_env();
    let point = build_query_point(
        &scope,
        state,
        env.ambient_temp_k,
        env.ambient_pressure_pa,
        (entry.card.claims(), &reference.property),
    )?;
    let area_m2 = if resistance_law {
        // query_thermal_conductance has already validated this declaration.
        Some(
            state
                .iter()
                .find(|(key, _)| key.name == "area")
                .ok_or_else(|| invalid("thermal contact resistance requires area"))?
                .1
                .value,
        )
    } else {
        None
    };
    for parameter in &mut recorder.parameter_sources {
        if parameter.parameter == reference.property {
            parameter.parameter.push_str(".reference");
        }
    }
    Ok(Some(CardContact {
        card: entry.card.clone(),
        reference: reference.clone(),
        point,
        knots: knots.clone(),
        area_m2,
        series_conductance_w_k: None,
    }))
}
