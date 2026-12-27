//! `frankensim.structure-run.report.v0`: runs the admitted analyses and writes
//! what they found.

use std::fmt::Write as _;

use fs_blake3::ContentHash;
use fs_solid::frame3d::{
    BalanceReceipt, ClassificationReceipt, CondensationReceipt, ConstraintDefectKind, DofRef,
    Extremum, Frame3d, FrameAnalysis, FrameBuckling, FrameSolution, MechanismKind, MemberResponse,
    PencilReduction, Reaction, SectionQuantity, StaticOutcome, TerminationClass,
};

use super::DOFS;
use super::request::{Analysis, Request, RequestError};
use crate::cli_output::push_json_string;

/// Value of the report's `schema` field.
pub const REPORT_SCHEMA: &str = "frankensim.structure-run.report.v0";

const QUANTITIES: [(&str, SectionQuantity); 10] = [
    ("axial_n", SectionQuantity::Axial),
    ("shear_y_n", SectionQuantity::ShearY),
    ("shear_z_n", SectionQuantity::ShearZ),
    ("torsion_nm", SectionQuantity::Torsion),
    ("moment_y_nm", SectionQuantity::MomentY),
    ("moment_z_nm", SectionQuantity::MomentZ),
    ("displacement_y_m", SectionQuantity::DisplacementY),
    ("displacement_z_m", SectionQuantity::DisplacementZ),
    ("chord_deflection_y_m", SectionQuantity::ChordDeflectionY),
    ("chord_deflection_z_m", SectionQuantity::ChordDeflectionZ),
];

/// A written report and what the exit status needs to know about it.
pub struct Report {
    pub json: String,
    /// Analyses that were executed, whatever they found.
    pub ran: usize,
    pub not_run: usize,
}

/// A JSON value to be written.
enum Out {
    Null,
    Flag(bool),
    Count(usize),
    Num(f64),
    Text(String),
    List(Vec<Out>),
    Map(Vec<(String, Out)>),
}

fn text(value: impl Into<String>) -> Out {
    Out::Text(value.into())
}

fn map<const N: usize>(fields: [(&str, Out); N]) -> Out {
    Out::Map(fields.into_iter().map(|(k, v)| (k.to_owned(), v)).collect())
}

fn list(items: impl IntoIterator<Item = Out>) -> Out {
    Out::List(items.into_iter().collect())
}

fn nums<'a>(values: impl IntoIterator<Item = &'a f64>) -> Out {
    list(values.into_iter().map(|v| Out::Num(*v)))
}

fn known(value: Option<f64>) -> Out {
    value.map_or(Out::Null, Out::Num)
}

impl Out {
    /// First number that JSON cannot carry, with its kind and place.
    fn non_finite(&self, at: &str) -> Option<(&'static str, String)> {
        match self {
            Self::Num(v) if v.is_nan() => Some(("nan", at.to_owned())),
            Self::Num(v) if v.is_infinite() => {
                Some((if *v > 0.0 { "pos_inf" } else { "neg_inf" }, at.to_owned()))
            }
            Self::List(items) => items
                .iter()
                .enumerate()
                .find_map(|(i, item)| item.non_finite(&format!("{at}/{i}"))),
            Self::Map(fields) => fields
                .iter()
                .find_map(|(name, value)| value.non_finite(&format!("{at}/{name}"))),
            _ => None,
        }
    }

    /// Keep a result only when every number in it is finite.
    fn checked(self) -> Self {
        match self.non_finite("") {
            None => self,
            Some((kind, location)) => map([(
                "non_finite",
                map([("kind", text(kind)), ("location", text(location))]),
            )]),
        }
    }

    fn is_result(&self) -> bool {
        !matches!(self, Self::Map(fields) if fields.iter().any(|(name, _)| name == "non_finite"))
    }

    fn write(&self, out: &mut String) {
        match self {
            Self::Null => out.push_str("null"),
            Self::Flag(value) => out.push_str(if *value { "true" } else { "false" }),
            Self::Count(value) => {
                let _ = write!(out, "{value}");
            }
            // Shortest text that reads back to the same number. Adding zero
            // drops the sign of a negative zero.
            Self::Num(value) => {
                let _ = write!(out, "{:?}", value + 0.0);
            }
            Self::Text(value) => push_json_string(out, value),
            Self::List(items) => {
                out.push('[');
                for (i, item) in items.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    item.write(out);
                }
                out.push(']');
            }
            Self::Map(fields) => {
                out.push('{');
                for (i, (name, value)) in fields.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    push_json_string(out, name);
                    out.push(':');
                    value.write(out);
                }
                out.push('}');
            }
        }
    }
}

/// Run every analysis of a request that can run.
pub fn build(
    request: &Request,
    frame: &Frame3d,
    request_digest: ContentHash,
    binary: impl FnOnce() -> Option<ContentHash>,
) -> Result<Report, RequestError> {
    let mut not_run: Vec<Out> = request
        .unshipped_features
        .iter()
        .map(|feature| map([("feature", text(*feature)), ("reason", text("not_shipped"))]))
        .collect();
    let blocked = !not_run.is_empty();
    let analysis = frame
        .analyze(&request.scales, &request.policy)
        .map_err(|error| RequestError {
            at: "numerics".into(),
            what: error.to_string(),
        })?;
    let names = Namer { request, frame };

    let (mut results, mut ran, mut demonstrated) = (Vec::new(), 0, 0);
    for wanted in &request.analyses {
        let (id, kind, reason) = match wanted {
            Analysis::NotShipped { id, kind } => (id, kind.as_str(), Some("not_shipped")),
            Analysis::LinearStatic { id, .. } => (
                id,
                "linear_static",
                blocked.then_some("model_feature_not_shipped"),
            ),
            Analysis::Buckling { id, .. } => (
                id,
                "buckling",
                blocked.then_some("model_feature_not_shipped"),
            ),
        };
        if let Some(reason) = reason {
            not_run.push(map([
                ("analysis", text(id)),
                ("kind", text(kind)),
                ("reason", text(reason)),
            ]));
            continue;
        }
        let (result_kind, body, complete) = match wanted {
            Analysis::LinearStatic { cases, .. } => {
                let mut complete = true;
                let mut out = Vec::with_capacity(cases.len());
                for case in cases {
                    let outcome = solve(&analysis, request, case)?;
                    let (case, demonstrated) = names.case(case, &outcome);
                    complete &= demonstrated;
                    out.push(case);
                }
                ("signed_static_state", ("cases", Out::List(out)), complete)
            }
            Analysis::Buckling {
                base_case,
                count,
                reduction,
                ..
            } => {
                let outcome = solve(&analysis, request, base_case)?;
                let found = outcome.solution.as_ref().map(|base| {
                    analysis.buckling(base, *count, request.max_iterations, *reduction)
                });
                let result = match found {
                    None => map([(
                        "refused",
                        map([
                            ("reason", text("the base case has no response")),
                            ("base_termination", names.termination(&outcome.class)),
                        ]),
                    )]),
                    Some(Err(error)) => {
                        map([("refused", map([("reason", text(error.to_string()))]))])
                    }
                    Some(Ok(found)) => names.buckling(&found).checked(),
                };
                let complete = result.is_result()
                    && !matches!(&result, Out::Map(f) if f.iter().any(|(n, _)| n == "refused"));
                let body = map([("base_case", text(base_case)), ("result", result)]);
                ("linearized_buckling_mode", ("buckling", body), complete)
            }
            Analysis::NotShipped { .. } => continue,
        };
        ran += 1;
        demonstrated += usize::from(complete);
        results.push(map([
            ("id", text(id)),
            ("kind", text(kind)),
            ("result_kind", text(result_kind)),
            ("demonstrated", Out::Flag(complete)),
            body,
        ]));
    }

    let identity = crate::version_info::current_build_identity();
    let not_run_count = not_run.len();
    let classification = &analysis.classification;
    let report = map([
        ("schema", text(REPORT_SCHEMA)),
        (
            "pin",
            map([
                (
                    "requested",
                    map([
                        ("frankensim_commit", text(&request.pin[0])),
                        ("binary_blake3", text(&request.pin[1])),
                    ]),
                ),
                (
                    "running",
                    map([
                        ("frankensim_commit", text(identity.commit)),
                        ("dirty", identity.dirty.map_or(Out::Null, Out::Flag)),
                        ("build_hash", text(identity.build_hash)),
                        (
                            "binary_blake3",
                            binary().map_or(Out::Null, |hash| text(format!("blake3:{hash}"))),
                        ),
                    ]),
                ),
            ]),
        ),
        ("request_blake3", text(format!("blake3:{request_digest}"))),
        ("units", text("si")),
        ("frame", text(&request.frame)),
        (
            "frame_transform_from_bcc",
            list(request.frame_transform.iter().map(nums)),
        ),
        (
            "numerics",
            map([
                ("determinism", text("bitwise_same_binary")),
                (
                    "classification",
                    map([
                        ("termination", names.termination(&classification.class)),
                        (
                            "uncertainty",
                            classification.uncertainty.as_ref().map_or(Out::Null, |u| {
                                map([
                                    ("rank_interval", list(u.rank_interval.map(Out::Count))),
                                    ("smallest_eigenvalue", Out::Num(u.smallest_eigenvalue)),
                                ])
                            }),
                        ),
                        ("receipt", classification_receipt(&classification.receipt)),
                    ])
                    .checked(),
                ),
            ]),
        ),
        ("analyses", Out::List(results)),
        ("NOT_RUN", Out::List(not_run)),
        (
            "completeness",
            map([
                ("demonstrated", Out::Count(demonstrated)),
                ("required", Out::Count(request.analyses.len())),
                ("scope", text("requested_analyses")),
            ]),
        ),
    ]);
    let mut json = String::new();
    report.write(&mut json);
    json.push('\n');
    Ok(Report {
        json,
        ran,
        not_run: not_run_count,
    })
}

fn solve(
    analysis: &FrameAnalysis<'_>,
    request: &Request,
    case: &str,
) -> Result<StaticOutcome, RequestError> {
    analysis
        .solve(&request.cases[case])
        .map_err(|error| RequestError {
            at: format!("loads.{case}"),
            what: error.to_string(),
        })
}

fn classification_receipt(r: &ClassificationReceipt) -> Out {
    map([
        ("formulation", text(r.formulation)),
        ("unknowns", Out::Count(r.unknowns)),
        ("constraint_rank", Out::Count(r.constraint_rank)),
        (
            "expected_constraint_inertia",
            list(r.expected_constraint_inertia.map(Out::Count)),
        ),
        (
            "raw_inertia",
            r.raw_inertia
                .map_or(Out::Null, |inertia| list(inertia.map(Out::Count))),
        ),
        ("nullity", list(r.nullity.map(Out::Count))),
        ("smallest_eigenvalue", known(r.smallest_eigenvalue)),
        ("response_error", known(r.response_error)),
        ("softest_stiffness", known(r.softest_stiffness)),
        ("ordering", text(r.ordering)),
        ("pivot_strategy", text(r.pivot_strategy)),
        (
            "scales",
            map([
                ("length_m", Out::Num(r.scales.length_m)),
                ("force_n", Out::Num(r.scales.force_n)),
                ("rotation_rad", Out::Num(r.scales.rotation_rad)),
            ]),
        ),
        (
            "thresholds",
            map([
                ("rank_band", nums(&r.policy.rank_band)),
                ("null_residual_tol", Out::Num(r.policy.null_residual_tol)),
                ("response_tol", Out::Num(r.policy.response_tol)),
                ("soft_stiffness", Out::Num(r.policy.soft_stiffness)),
                ("symmetry_tol", Out::Num(r.policy.symmetry_tol)),
                ("allow_2x2", Out::Flag(r.policy.allow_2x2)),
            ]),
        ),
    ])
}

fn balance(receipt: &BalanceReceipt) -> Out {
    map([
        ("reference_m", nums(&receipt.reference_m)),
        ("applied", nums(&receipt.applied)),
        ("reactions", nums(&receipt.reactions)),
        ("force_error", Out::Num(receipt.force_error)),
        ("moment_error", Out::Num(receipt.moment_error)),
    ])
}

/// Turns solver indices back into the names of the request.
struct Namer<'a> {
    request: &'a Request,
    frame: &'a Frame3d,
}

impl Namer<'_> {
    /// The member of the request that a member of the solved model belongs to.
    fn member_name(&self, solved: usize) -> Out {
        text(&self.request.member_ids[self.request.through.whole(solved)])
    }

    fn dof(&self, dof: DofRef) -> Out {
        match dof {
            DofRef::Node { node, dof } => map([
                ("node", text(&self.request.node_ids[node])),
                ("dof", text(DOFS[dof])),
            ]),
            DofRef::MemberEnd { member, end, dof } => map([
                ("member", self.member_name(member)),
                ("end", text(["i", "j"][end])),
                ("dof", text(DOFS[dof])),
            ]),
        }
    }

    fn unknowns(&self, dofs: &[usize]) -> Out {
        list(dofs.iter().map(|&i| self.dof(self.frame.unknowns()[i])))
    }

    fn amplitudes(vector: &[f64], dofs: &[usize]) -> Out {
        list(
            dofs.iter()
                .map(|&i| Out::Num(vector.get(i).copied().unwrap_or(0.0))),
        )
    }

    fn termination(&self, class: &TerminationClass) -> Out {
        let (name, detail) = match class {
            TerminationClass::Converged => ("converged", None),
            TerminationClass::Mechanism { modes } => (
                "mechanism",
                Some((
                    "modes",
                    list(modes.iter().map(|mode| {
                        map([
                            (
                                "kind",
                                text(match mode.kind {
                                    MechanismKind::RigidBody => "rigid_body",
                                    MechanismKind::OrphanCoordinate => "orphan_coordinate",
                                    MechanismKind::DeformationMechanism => "deformation_mechanism",
                                }),
                            ),
                            ("dofs", self.unknowns(&mode.dofs)),
                            ("amplitudes", Self::amplitudes(&mode.vector, &mode.dofs)),
                            ("residual", Out::Num(mode.residual)),
                        ])
                    })),
                )),
            ),
            TerminationClass::NearMechanism {
                mode,
                dofs,
                stiffness,
            } => (
                "near_mechanism",
                Some((
                    "mode",
                    map([
                        ("dofs", self.unknowns(dofs)),
                        ("amplitudes", Self::amplitudes(mode, dofs)),
                        ("stiffness", Out::Num(*stiffness)),
                    ]),
                )),
            ),
            TerminationClass::ConstraintDefect { kind, constraints } => (
                match kind {
                    ConstraintDefectKind::Redundant => "constraint_redundant",
                    ConstraintDefectKind::Inconsistent => "constraint_inconsistent",
                },
                Some((
                    "constraints",
                    list(constraints.iter().map(|&i| Out::Count(i))),
                )),
            ),
            TerminationClass::IllConditioned { estimate } => (
                "ill_conditioned",
                Some(("condition_estimate", Out::Num(*estimate))),
            ),
            TerminationClass::FactorizationLimitation { orig_col, strategy } => (
                "factorization_limitation",
                Some((
                    "stopped_at",
                    map([
                        ("unknown", self.unknowns(&[*orig_col])),
                        ("strategy", text(*strategy)),
                    ]),
                )),
            ),
            TerminationClass::UnclassifiedLinearFailure { reason } => (
                "unclassified_linear_failure",
                Some(("reason", text(reason))),
            ),
            TerminationClass::ConvergedStabilityUncertified { reason } => (
                "converged_stability_uncertified",
                Some(("reason", text(*reason))),
            ),
            // No analysis here iterates to equilibrium.
            _ => ("unclassified_nonconvergence", None),
        };
        let mut fields = vec![("class".to_owned(), text(name))];
        fields.extend(detail.map(|(name, value)| (name.to_owned(), value)));
        Out::Map(fields)
    }

    /// One load case, and whether it has a usable response.
    fn case(&self, name: &str, outcome: &StaticOutcome) -> (Out, bool) {
        let result = outcome
            .solution
            .as_ref()
            .map(|solution| self.solution(solution).checked());
        let demonstrated = result.as_ref().is_some_and(Out::is_result);
        let mut fields = vec![
            ("id".to_owned(), text(name)),
            ("termination".to_owned(), self.termination(&outcome.class)),
            (
                "condensation".to_owned(),
                list(outcome.condensation.iter().map(|r| self.condensation(r))),
            ),
        ];
        fields.extend(result.map(|result| ("result".to_owned(), result)));
        (Out::Map(fields), demonstrated)
    }

    fn condensation(&self, receipt: &CondensationReceipt) -> Out {
        map([
            ("member", self.member_name(receipt.member)),
            (
                "condensed",
                list(receipt.condensed.iter().map(|&dof| self.dof(dof))),
            ),
            (
                "null_directions",
                list(receipt.null_directions.iter().map(|null| {
                    map([
                        (
                            "motion",
                            list(null.motion.iter().map(|(dof, amplitude)| {
                                map([("at", self.dof(*dof)), ("amplitude", Out::Num(*amplitude))])
                            })),
                        ),
                        ("held_at_zero", self.dof(null.gauge)),
                        ("load_work", Out::Num(null.load_work)),
                        ("load_scale", Out::Num(null.load_scale)),
                    ])
                })),
            ),
            (
                "transformation",
                text(format!("blake3:{}", receipt.transformation)),
            ),
        ])
    }

    fn solution(&self, solution: &FrameSolution) -> Out {
        let outputs = &self.request.outputs;
        let mut fields = Vec::new();
        if outputs.displacements {
            fields.push(("displacements", self.nodal(&solution.displacements)));
        }
        if outputs.reactions {
            let named = |r: &Reaction, id: Option<&String>| {
                let mut fields = vec![
                    ("node".to_owned(), text(&self.request.node_ids[r.node])),
                    ("force".to_owned(), nums(&r.force)),
                ];
                fields.extend(id.map(|id| ("spring".to_owned(), text(id))));
                Out::Map(fields)
            };
            fields.push((
                "reactions",
                list(solution.reactions.iter().map(|r| named(r, None))),
            ));
            fields.push((
                "spring_reactions",
                list(
                    solution
                        .spring_reactions
                        .iter()
                        .zip(&self.request.spring_ids)
                        .map(|(r, id)| named(r, Some(id))),
                ),
            ));
        }
        if let Some((stations, extrema)) = outputs.member_forces {
            fields.push((
                "members",
                list(
                    self.request
                        .through
                        .responses(solution)
                        .iter()
                        .map(|m| self.member(m, stations, extrema)),
                ),
            ));
        }
        let energy = &solution.energy;
        fields.push((
            "receipts",
            map([
                ("equation_residual", Out::Num(solution.residual)),
                ("balance", balance(&solution.balance)),
                (
                    "energy",
                    map([
                        ("applied_work_j", Out::Num(energy.applied_work)),
                        ("support_work_j", Out::Num(energy.support_work)),
                        ("free_strain_work_j", Out::Num(energy.free_strain_work)),
                        ("strain_energy_j", Out::Num(energy.strain_energy)),
                        ("error", Out::Num(energy.error)),
                    ]),
                ),
            ]),
        ));
        Out::Map(
            fields
                .into_iter()
                .map(|(name, value)| (name.to_owned(), value))
                .collect(),
        )
    }

    fn nodal(&self, values: &[[f64; 6]]) -> Out {
        list(values.iter().zip(&self.request.node_ids).map(|(v, id)| {
            map([
                ("node", text(id)),
                ("translation_m", nums(&v[..3])),
                ("rotation_rad", nums(&v[3..])),
            ])
        }))
    }

    fn member(&self, m: &MemberResponse, stations: usize, extrema: bool) -> Out {
        let mut fields = vec![
            ("member", text(&self.request.member_ids[m.member])),
            ("length_m", Out::Num(m.length_m)),
            ("axes", list(m.axes.iter().map(nums))),
            (
                "end_forces",
                map([("i", nums(&m.end_forces[0])), ("j", nums(&m.end_forces[1]))]),
            ),
            (
                "closure",
                map([
                    ("force", Out::Num(m.closure[0])),
                    ("displacement", Out::Num(m.closure[1])),
                ]),
            ),
        ];
        if extrema {
            let one = |e: Extremum| {
                map([
                    ("x_m", Out::Num(e.x_m)),
                    ("value", Out::Num(e.value)),
                    ("left", Out::Num(e.left)),
                    ("right", Out::Num(e.right)),
                ])
            };
            fields.push((
                "extrema",
                map(QUANTITIES.map(|(name, quantity)| {
                    let e = m.extrema(quantity);
                    (
                        name,
                        map([("maximum", one(e.maximum)), ("minimum", one(e.minimum))]),
                    )
                })),
            ));
        }
        if stations > 0 {
            fields.push((
                "stations",
                list(m.stations(stations).iter().map(|s| {
                    map([
                        ("x_m", Out::Num(s.x_m)),
                        ("forces", nums(&s.forces)),
                        ("displacement", nums(&s.displacement)),
                    ])
                })),
            ));
        }
        Out::Map(
            fields
                .into_iter()
                .map(|(name, value)| (name.to_owned(), value))
                .collect(),
        )
    }

    fn buckling(&self, found: &FrameBuckling) -> Out {
        let members = |solved: &[usize]| {
            let mut whole: Vec<usize> = solved
                .iter()
                .map(|&i| self.request.through.whole(i))
                .collect();
            whole.dedup();
            list(whole.iter().map(|&i| text(&self.request.member_ids[i])))
        };
        map([
            (
                "modes",
                list(
                    found
                        .load_factors
                        .iter()
                        .zip(&found.relative_residuals)
                        .zip(&found.modes)
                        .map(|((factor, residual), shape)| {
                            map([
                                ("load_factor", Out::Num(*factor)),
                                ("relative_residual", Out::Num(*residual)),
                                ("shape", self.nodal(shape)),
                            ])
                        }),
                ),
            ),
            (
                "buckling_modes_excluded",
                list(found.modes_excluded.map(text)),
            ),
            ("spectrum_completeness", text(found.spectrum_completeness)),
            (
                "under_resolved_member_buckling",
                members(&found.under_resolved_member_buckling),
            ),
            ("averaged_axial_force", members(&found.averaged_axial_force)),
            (
                "released_ends",
                text(match found.reduction {
                    PencilReduction::KeepReleasedDofs => "independent",
                    PencilReduction::GuyanCondensation => "guyan",
                }),
            ),
        ])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_result_with_a_number_json_cannot_carry_is_replaced_and_located() {
        for (bad, kind) in [
            (f64::NAN, "nan"),
            (f64::INFINITY, "pos_inf"),
            (f64::NEG_INFINITY, "neg_inf"),
        ] {
            let result = map([
                ("energy", Out::Num(1.0)),
                ("reactions", list([map([("force", nums(&[0.0, bad]))])])),
            ])
            .checked();
            assert!(!result.is_result());
            let mut json = String::new();
            result.write(&mut json);
            assert_eq!(
                json,
                format!(
                    "{{\"non_finite\":{{\"kind\":\"{kind}\",\"location\":\"/reactions/0/force/1\"}}}}"
                )
            );
        }
    }

    #[test]
    fn numbers_read_back_exactly_and_zero_has_no_sign() {
        let values = [0.1 + 0.2, 1.0e300, 5.0e-324, -1.5, 3.0];
        let mut json = String::new();
        nums(&values).write(&mut json);
        let read = crate::json_read::JsonValue::parse(&json).unwrap();
        for (value, item) in values.iter().zip(read.as_array().unwrap()) {
            assert_eq!(value.to_bits(), item.as_f64().unwrap().to_bits());
        }
        let mut json = String::new();
        Out::Num(-0.0).write(&mut json);
        assert_eq!(json, "0.0");
    }
}
