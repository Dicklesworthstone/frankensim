//! Equal-area, full-view diffuse-gray exchange from an interface card.
//!
//! Scalar emissivities are held at the declared query point. Linear curves
//! over T [K] follow their own surface's live temperature, with the selected
//! claim pinned and all other query coordinates held. The existing component
//! supplies conservative heat exchange and its analytic tangent.

use std::sync::Arc;

use fs_matdb::{
    InterfaceSystemCard, InterpolationPolicy, PropertyUsageReceipt, PropertyValue, QueryPoint,
};
use fs_qty::Dims;
use fs_scenario::assembly::draft::DraftInterfaceKind;

use super::{
    AREA_DIMS, InterfaceLoweringContext, LoweredInterfaceOutput, LoweringError, LoweringGraph,
    ProvenanceRecorder, ResolvedInterfaceCard, TEMPERATURE_DIMS, build_query_point,
    wire_thermal_ends,
};
use crate::elements::{ConductanceLaw, ConductanceMatrix, ElementError};

#[derive(Debug)]
struct BoundEmissivity {
    reference: PropertyUsageReceipt,
    point: QueryPoint,
    held: f64,
    knots: Option<Vec<(f64, f64)>>,
}

impl BoundEmissivity {
    fn sample(&self, card: &InterfaceSystemCard, kelvin: f64) -> Result<(f64, f64), String> {
        let Some(knots) = &self.knots else {
            return Ok((self.held, 0.0));
        };
        let point = self
            .point
            .clone()
            .with("T", kelvin)
            .map_err(|error| error.to_string())?;
        let answer = card
            .claims()
            .query_pinned(&self.reference.property, &point, self.reference.selected)
            .map_err(|error| error.to_string())?;
        let value = answer.evidence.value.value;
        if !(value.is_finite() && value > 0.0 && value <= 1.0) {
            return Err(format!(
                "{} at {kelvin} K is outside (0, 1]",
                self.reference.property
            ));
        }
        // The canonical matdb query above enforces both the selected claim's
        // validity and the knot span. Newton takes the right segment at an
        // interior knot and the inward segment at either endpoint.
        let upper = knots
            .partition_point(|&(temperature, _)| temperature <= kelvin)
            .clamp(1, knots.len() - 1);
        let (lo, hi) = (knots[upper - 1], knots[upper]);
        let slope = (hi.1 - lo.1) / (hi.0 - lo.0);
        Ok((value, slope))
    }
}

/// Adapter on the existing nonlinear conductance; no additional thermal owner.
#[derive(Debug)]
struct CardRadiation {
    card: InterfaceSystemCard,
    emissivities: Vec<BoundEmissivity>,
    area_m2: f64,
    reference_conductance_w_k: f64,
}

impl CardRadiation {
    fn evaluate(&self, a: f64, b: f64) -> Result<(f64, [f64; 2], [f64; 2]), String> {
        if ![a, b].into_iter().all(|t| t.is_finite() && t > 0.0) {
            return Err("radiation requires positive finite absolute temperatures".into());
        }
        let (ea, slope_a) = self.emissivities[0].sample(&self.card, a)?;
        let (eb, slope_b) = self.emissivities[1].sample(&self.card, b)?;
        let (low, high) = (ea.min(eb), ea.max(eb));
        let effective = low / ((1.0 - low) + low / high);
        // Form the ratios before squaring: e_eff^2 / e_i^2 can underflow
        // even when the derivative is representable.
        let by_a = (effective / ea).powi(2) * slope_a;
        let by_b = (effective / eb).powi(2) * slope_b;
        let sum = a + b;
        let squares = a * a + b * b;
        let secant = (0.25 * sum) * squares;
        let factor = effective * secant;
        let partials = [
            effective * (0.25 * squares + (0.5 * a) * sum) + by_a * secant,
            effective * (0.25 * squares + (0.5 * b) * sum) + by_b * secant,
        ];
        // G_ref = 4 sigma A (1 K)^3. Differentiate the normalized heat
        // directly so a held cold surface retains its small cubic term.
        let jump = a - b;
        let rate_partials = [
            effective * (a * a) * a + (by_a * secant) * jump,
            -effective * (b * b) * b + (by_b * secant) * jump,
        ];
        let conductance = self.reference_conductance_w_k * factor;
        if !(factor.is_finite()
            && factor > 0.0
            && partials.iter().chain(&rate_partials).all(|x| x.is_finite())
            && conductance.is_finite()
            && conductance > 0.0
            && (conductance * jump).is_finite())
        {
            return Err("card radiation has an unrepresentable conductance or heat rate".into());
        }
        Ok((factor, partials, rate_partials))
    }
}

impl ConductanceLaw for CardRadiation {
    fn factor(&self, a: f64, b: f64) -> Result<(f64, [f64; 2]), String> {
        self.evaluate(a, b)
            .map(|(factor, partials, _)| (factor, partials))
    }

    fn rate_partials(&self, a: f64, b: f64) -> Option<[f64; 2]> {
        // ConductanceMatrix checks factor first; these are the same pinned queries.
        self.evaluate(a, b).ok().map(|(_, _, partials)| partials)
    }

    fn identity_words(&self, words: &mut Vec<u64>) {
        words.extend([u64::from_le_bytes(*b"graycrv1"), self.area_m2.to_bits()]);
        for hash in std::iter::once(self.card.content_hash())
            .chain(self.emissivities.iter().map(|law| law.reference.content_hash()))
        {
            for word in hash.as_bytes().as_chunks::<8>().0 {
                words.push(u64::from_le_bytes(*word));
            }
        }
    }
}

pub(super) fn lower(
    ctx: &InterfaceLoweringContext<'_>,
    graph: &mut LoweringGraph,
) -> Result<LoweredInterfaceOutput, LoweringError> {
    let scope = format!("interface:{}", ctx.interface.name);
    let invalid = |detail: &str| LoweringError::Invalid {
        item: scope.clone(),
        detail: detail.to_owned(),
    };
    let ResolvedInterfaceCard::System(entry) = ctx.card else {
        return Err(invalid("thermal-radiation requires an InterfaceSystemCard"));
    };
    let DraftInterfaceKind::ThermalContact {
        state, third_body, ..
    } = &ctx.interface.kind
    else {
        return Err(invalid(
            "thermal-radiation requires a thermal-contact interface",
        ));
    };
    if third_body.is_some() || entry.card.context().third_body.is_some() {
        return Err(invalid(
            "thermal-radiation has no third-body or participating-medium model",
        ));
    }
    let area = state.iter().find(|(key, _)| key.name == "area");
    let Some((_, area)) =
        area.filter(|(_, q)| q.dims == AREA_DIMS && q.value.is_finite() && q.value > 0.0)
    else {
        return Err(invalid("thermal-radiation requires positive :area [m^2]"));
    };
    let mut recorder = ProvenanceRecorder::default();
    recorder.record_declared_field("area", area.value, AREA_DIMS, &scope, "state.area");
    let mut emissivities = [0.0; 2];
    let mut bound = Vec::with_capacity(2);
    for (index, property) in ["emissivity_a", "emissivity_b"].into_iter().enumerate() {
        let env = ctx.query_env();
        let point = build_query_point(
            &scope,
            state,
            env.ambient_temp_k,
            env.ambient_pressure_pa,
            (entry.card.claims(), property),
        )?;
        let answer = entry
            .card
            .claims()
            .query(property, &point, env.policy)
            .map_err(|source| LoweringError::MatDb {
                item: scope.clone(),
                source: Box::new(source),
            })?;
        let sample = answer.evidence.value.clone();
        let receipt = answer.receipt;
        if sample.dims != Dims::NONE {
            return Err(invalid(&format!("{property} must be dimensionless")));
        }
        if !(sample.value.is_finite() && sample.value > 0.0 && sample.value <= 1.0) {
            return Err(LoweringError::Element {
                item: scope.clone(),
                source: ElementError::Parameter {
                    name: property,
                    value: sample.value,
                },
            });
        }
        let claim = entry
            .card
            .claims()
            .claim(receipt.selected)
            .ok_or_else(|| invalid("the selected emissivity claim is missing"))?;
        let knots = match (&claim.value, claim.interpolation) {
            (PropertyValue::Scalar { .. }, _) => None,
            (
                PropertyValue::Curve {
                    abscissa,
                    abscissa_dims,
                    knots,
                    ..
                },
                InterpolationPolicy::LinearInside,
            ) if abscissa == "T" && *abscissa_dims == TEMPERATURE_DIMS => {
                if !knots.iter().all(|&(t, e)| t > 0.0 && e > 0.0 && e <= 1.0)
                    || !knots.windows(2).all(|pair| {
                        ((pair[1].1 - pair[0].1) / (pair[1].0 - pair[0].0)).is_finite()
                    })
                {
                    return Err(invalid(&format!(
                        "{property} requires positive Kelvin knots, emissivities in (0, 1], and finite slopes"
                    )));
                }
                Some(knots.clone())
            }
            _ => {
                return Err(invalid(&format!(
                    "{property} requires a scalar or a LinearInside curve over T [K]"
                )));
            }
        };
        let parameter = format!(
            "{property}.{}",
            if knots.is_some() { "reference" } else { "held" }
        );
        recorder.record_matdb_claim(parameter, &sample, entry.content_hash(), &receipt);
        emissivities[index] = sample.value;
        bound.push(BoundEmissivity {
            reference: receipt,
            point,
            held: sample.value,
            knots,
        });
    }
    let element_error = |source| LoweringError::Element {
        item: scope.clone(),
        source,
    };
    // Preserve the existing scalar constructor and durable identity. A live
    // law uses a black-surface reference, avoiding division by a possibly
    // tiny reference emissivity as the body heats up.
    let law = if bound.iter().any(|emissivity| emissivity.knots.is_some()) {
        let reference =
            ConductanceMatrix::gray_radiation(area.value, [1.0; 2]).map_err(element_error)?;
        let reference_conductance_w_k = reference.points()[0].conductance_w_k;
        reference.following(Arc::new(CardRadiation {
            card: entry.card.clone(),
            emissivities: bound,
            area_m2: area.value,
            reference_conductance_w_k,
        }))
    } else {
        ConductanceMatrix::gray_radiation(area.value, emissivities).map_err(element_error)?
    };
    let name = format!("interface.{}", ctx.interface.name);
    let node = graph.add_with_tangent_and_residual(&name, Some(ctx.interface.entity), law, ())?;
    let ports = [graph.port(node, "a")?, graph.port(node, "b")?];
    wire_thermal_ends(ctx, graph, &mut recorder, ports, &scope)?;
    // Seed each radiating surface's initial temperature guess from its owning
    // part's declared initial temperature (rather than ambient) so live
    // emissivity curves evaluate inside the active physical regime on step 1
    // even when reference/ambient emissivity is tiny or out-of-span.
    let input = ctx.draft.input();
    for (feature, port) in [
        (ctx.interface.feature_a, ports[0]),
        (ctx.interface.feature_b, ports[1]),
    ] {
        if let Some(temp) = super::owning_part_decl(input, feature)
            .and_then(|part| part.initial.as_ref())
            .and_then(|init| init.temperature)
            .filter(|t| t.dims == TEMPERATURE_DIMS && t.value.is_finite() && t.value > 0.0)
        {
            graph.set_initial_guess(port, vec![temp.value]);
        }
    }
    let (property_receipts, parameter_sources) = recorder.finish();
    Ok(LoweredInterfaceOutput {
        created_nodes: vec![name],
        property_receipts,
        parameter_sources,
    })
}

#[cfg(test)]
mod tests {
    use fs_alloc::{ArenaConfig, ArenaPool};
    use fs_evidence::ValidityDomain;
    use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
    use fs_matdb::{
        ClaimSet, MaterialStateId, PropertyClaim, PropertyKey, Provenance, SelectionPolicy,
        SurfaceSpec, SystemContext, UncertaintyModel,
    };
    use fs_ports::component::PortTangent;
    use fs_ports::component::conformance::{Case, check_port_tangent};

    use super::*;

    const SIGMA: f64 = 5.670_374_419e-8;
    const AREA: f64 = 0.2;

    fn curve(knots: &[(f64, f64)]) -> PropertyValue {
        PropertyValue::Curve {
            abscissa: "T".into(),
            abscissa_dims: TEMPERATURE_DIMS,
            knots: knots.to_vec(),
            dims: Dims::NONE,
        }
    }

    fn held(value: f64) -> PropertyValue {
        PropertyValue::Scalar {
            value,
            dims: Dims::NONE,
        }
    }

    /// Authored analytic fixtures, not measurements or material evidence.
    fn fixture(values: [PropertyValue; 2]) -> CardRadiation {
        let mut claims = ClaimSet::new();
        for (name, value) in ["emissivity_a", "emissivity_b"].into_iter().zip(values) {
            let interpolation = if matches!(&value, PropertyValue::Curve { .. }) {
                InterpolationPolicy::LinearInside
            } else {
                InterpolationPolicy::ConstantWithinValidity
            };
            claims
                .insert_claim(PropertyClaim {
                    key: PropertyKey::new(name, Dims::NONE),
                    value,
                    validity: ValidityDomain::unconstrained(),
                    uncertainty: UncertaintyModel::Unstated,
                    interpolation,
                    observations: Vec::new(),
                    provenance: Provenance {
                        source: "authored variable-emissivity analytic fixture".into(),
                        license: "CC0-1.0".into(),
                        artifact: None,
                    },
                })
                .unwrap();
        }
        let surface = SurfaceSpec {
            material: MaterialStateId {
                chemistry: "synthetic-radiator".into(),
                phase: "solid".into(),
                process: "analytic-fixture".into(),
                revision: 0,
            },
            texture_frame: "diffuse-gray".into(),
        };
        let card = InterfaceSystemCard::assemble(
            surface.clone(),
            surface,
            SystemContext {
                medium: "vacuum".into(),
                third_body: None,
                environment: "equal-area full-view surfaces".into(),
                history: "analytic temperature curves".into(),
            },
            claims,
            Vec::new(),
        )
        .unwrap();
        let point = QueryPoint::new().with("T", 450.0).unwrap();
        let emissivities = ["emissivity_a", "emissivity_b"]
            .into_iter()
            .map(|name| {
                let answer = card
                    .claims()
                    .query(name, &point, SelectionPolicy::SingleClaimOnly)
                    .unwrap();
                let claim = card.claims().claim(answer.receipt.selected).unwrap();
                let knots = match &claim.value {
                    PropertyValue::Curve { knots, .. } => Some(knots.clone()),
                    _ => None,
                };
                BoundEmissivity {
                    reference: answer.receipt,
                    point: point.clone(),
                    held: answer.evidence.value.value,
                    knots,
                }
            })
            .collect();
        CardRadiation {
            card,
            emissivities,
            area_m2: AREA,
            reference_conductance_w_k: 4.0 * SIGMA * AREA,
        }
    }

    fn with_cx(f: impl FnOnce(&Cx<'_>)) {
        let gate = CancelGate::new_clock_free();
        let pool = ArenaPool::new(ArenaConfig::default());
        pool.scope(|arena| {
            let key = StreamKey {
                seed: 7,
                kernel_id: 52,
                tile: 0,
                iteration: 0,
            };
            let cx = Cx::new(&gate, arena, key, Budget::INFINITE, ExecMode::Deterministic);
            f(&cx);
        });
    }

    fn close(actual: f64, expected: f64) {
        let tolerance = 128.0 * f64::EPSILON * actual.abs().max(expected.abs());
        assert!(
            (actual - expected).abs() <= tolerance,
            "{actual:e} != {expected:e}"
        );
    }

    #[test]
    fn live_emissivities_follow_own_temperatures_in_heat_and_full_tangent() {
        let law = Arc::new(fixture([
            curve(&[(300.0, 0.2), (700.0, 0.6)]),
            curve(&[(300.0, 0.7), (700.0, 0.6)]),
        ]));
        let element = ConductanceMatrix::gray_radiation(AREA, [1.0; 2])
            .unwrap()
            .following(law.clone());
        with_cx(|cx| {
            for temperatures in [[600.0_f64, 350.0], [350.0, 600.0], [450.0, 450.0]] {
                let [a, b] = temperatures;
                let ea = 0.2 + 0.001 * (a - 300.0);
                let eb = 0.7 - 0.00025 * (b - 300.0);
                let denominator = ea.recip() + eb.recip() - 1.0;
                let fourth_jump = a.powi(4) - b.powi(4);
                let coefficient = SIGMA * AREA;
                let expected_heat = coefficient * fourth_jump / denominator;
                // Differentiate the independent reciprocal radiosity reduction.
                let slopes = [
                    coefficient * (4.0 * a.powi(3) / denominator
                        + fourth_jump * 0.001 / (ea * ea * denominator * denominator)),
                    coefficient * (-4.0 * b.powi(3) / denominator
                        - fourth_jump * 0.00025 / (eb * eb * denominator * denominator)),
                ];
                let (factor, _, rates) = law.evaluate(a, b).unwrap();
                close(law.reference_conductance_w_k * factor * (a - b), expected_heat);
                for column in 0..2 {
                    close(law.reference_conductance_w_k * rates[column], slopes[column]);
                    let mut direction = [0.0; 2];
                    direction[column] = 1.0;
                    let mut output = [0.0; 2];
                    element
                        .jvp(&(), 0.1, &temperatures, &direction, &mut output, cx)
                        .unwrap();
                    close(output[0], slopes[column]);
                    close(output[1], -slopes[column]);
                }
                let mut transpose = [0.0; 2];
                element
                    .vjp(&(), 0.1, &temperatures, &[1.3, -0.6], &mut transpose, cx)
                    .unwrap();
                close(transpose[0], 1.9 * slopes[0]);
                close(transpose[1], 1.9 * slopes[1]);
                let case = Case {
                    state: &(),
                    stale: &(),
                    dt_s: 0.1,
                    inputs: &temperatures,
                };
                check_port_tangent(&element, &case, 1.0e-8, 1.0e-8, cx).unwrap();
            }
        });
    }

    #[test]
    fn cold_column_survives_large_temperature_contrast_on_either_side() {
        for reverse in [false, true] {
            let hot_curve = curve(&[(1.0, 0.4), (1.0e8, 0.5)]);
            let (values, temperatures, cold_column, sign) = if reverse {
                ([held(0.6), hot_curve], [1.0, 1.0e8], 0, 1.0)
            } else {
                ([hot_curve, held(0.6)], [1.0e8, 1.0], 1, -1.0)
            };
            let law = Arc::new(fixture(values));
            let rates = law.rate_partials(temperatures[0], temperatures[1]).unwrap();
            // E_eff = 1 / (1/0.5 + 1/0.6 - 1) = 3/8; the cold side is 1 K.
            close(rates[cold_column], sign * 0.375);
            let element = ConductanceMatrix::gray_radiation(AREA, [1.0; 2])
                .unwrap()
                .following(law.clone());
            with_cx(|cx| {
                let mut direction = [0.0; 2];
                direction[cold_column] = 1.0;
                let mut output = [0.0; 2];
                element
                    .jvp(&(), 0.1, &temperatures, &direction, &mut output, cx)
                    .unwrap();
                let expected = sign * 4.0 * SIGMA * AREA * 0.375;
                close(output[0], expected);
                close(output[1], -expected);
                element
                    .vjp(&(), 0.1, &temperatures, &[1.0, 0.0], &mut output, cx)
                    .unwrap();
                close(output[cold_column], expected);
            });
        }
    }

    #[test]
    fn knots_use_right_or_inward_slopes_and_outside_temperatures_refuse() {
        let law = fixture([
            curve(&[(300.0, 0.2), (450.0, 0.5), (600.0, 0.65)]),
            held(0.6),
        ]);
        for (t, expected_value, expected_slope) in [
            (300.0_f64, 0.2, 0.002),
            (450.0, 0.5, 0.001),
            (600.0, 0.65, 0.001),
        ] {
            let (value, slope) = law.emissivities[0].sample(&law.card, t).unwrap();
            close(value, expected_value);
            close(slope, expected_slope);
            let (_, _, rates) = law.evaluate(t, 400.0).unwrap();
            let effective = 1.0 / (value.recip() + 0.6_f64.recip() - 1.0);
            let expected = effective * t.powi(3)
                + (effective / value).powi(2) * expected_slope
                    * (t.powi(4) - 400.0_f64.powi(4)) / 4.0;
            close(rates[0], expected);
        }
        for t in [299.999, 600.001] {
            assert!(law.factor(t, 400.0).is_err());
            assert!(
                law.factor(t, t).is_err(),
                "zero heat must not bypass the live domain"
            );
        }
    }
}
