//! The `generator_fault` block of `frankensim acnet` (FE bead B-W2-GEN.2):
//! the current a `regulated_generator` feeds into each of the request's
//! `faults`, over time.
//!
//! The network with the generator's voltage held is the prefault state, and
//! `fault_preparation` prepares it as it does any other. Then
//! [`fs_acnet::generator_fault`] puts the machine's EMFs behind the reactances
//! of its datasheet, which the block states as fs-phs's wound-field machine
//! takes it. Each fault's receipt entry has the states that were chosen and why,
//! and the currents of the fault and of the elements the block names at each of
//! its `times_s`.

use fs_acnet::{
    AcNetError, FaultField, FaultRegime, GeneratorFaultReport, GeneratorFaultState,
    GeneratorFaultStudy, PreparedFault, RegulatedGenerator,
};
use fs_exec::Cx;
use fs_math::c64::C64;
use fs_phs::wound_field::{Excitation, SustainedCurrent, WoundFieldCard, WoundFieldMachine};

use super::generator::sequences;
use super::nonlinear::{self, count, number};
use super::prepare::{Refusal, one_of};
use super::study::{FaultStudy, Studies};
use super::{
    Failure, bad, complex, elements_json, estimator, field, num, object, opt, predicates_json,
    quote, refused, residuals_json, solve_failure, strings, voltages_json,
};
use crate::json_read::JsonValue as J;

/// The most entries of `times_s`.
const MAX_TIMES: usize = 256;

/// The block, read.
pub(super) struct GeneratorFault {
    generator: RegulatedGenerator,
    machine: WoundFieldMachine,
    field: FaultField,
    voltage_tol_v: f64,
    times_s: Vec<f64>,
    elements: Vec<String>,
}

/// The `datasheet` of the block named `within`.
pub(super) fn datasheet(block: &J, within: &str) -> Result<WoundFieldMachine, Failure> {
    let path = format!("{within}.datasheet");
    let path = path.as_str();
    let sheet = field(block, "datasheet", within)?;
    let keys = [
        "rated_va",
        "rated_line_v",
        "frequency_hz",
        "pole_pairs",
        "xd_pu",
        "xd_transient_pu",
        "xd_subtransient_pu",
        "xq_pu",
        "xq_subtransient_pu",
        "td_transient_s",
        "td_subtransient_s",
        "tq_subtransient_s",
        "inertia_kg_m2",
        "excitation",
        "sustained",
        "dip_curve",
    ];
    object(sheet, &keys, path)?;
    let of = |key: &str| number(sheet, key, path);
    let sustained = sheet
        .get("sustained")
        .map(|s| {
            let path = format!("{path}.sustained");
            object(s, &["current_pu", "duration_s"], &path)?;
            Ok::<_, Failure>(SustainedCurrent {
                current_pu: number(s, "current_pu", &path)?,
                duration_s: number(s, "duration_s", &path)?,
            })
        })
        .transpose()?;
    let point = |p: &J| -> Option<[f64; 2]> {
        let [step_va, dip] = p.as_array()? else {
            return None;
        };
        Some([step_va.as_f64()?, dip.as_f64()?])
    };
    let dip_curve = sheet
        .get("dip_curve")
        .map(|curve| {
            curve
                .as_array()
                .and_then(|points| points.iter().map(point).collect::<Option<Vec<_>>>())
                .ok_or_else(|| bad(format!("{path}.dip_curve must be a list of [step_va, dip]")))
        })
        .transpose()?;
    let card = WoundFieldCard {
        rated_va: of("rated_va")?,
        rated_line_v: of("rated_line_v")?,
        angular_frequency_rad_s: std::f64::consts::TAU * of("frequency_hz")?,
        pole_pairs: u32::try_from(count(sheet, "pole_pairs", path)?)
            .map_err(|_| bad(format!("{path}.pole_pairs is too large")))?,
        xd_pu: of("xd_pu")?,
        xd_transient_pu: of("xd_transient_pu")?,
        xd_subtransient_pu: of("xd_subtransient_pu")?,
        xq_pu: of("xq_pu")?,
        xq_subtransient_pu: of("xq_subtransient_pu")?,
        td_transient_s: of("td_transient_s")?,
        td_subtransient_s: of("td_subtransient_s")?,
        tq_subtransient_s: of("tq_subtransient_s")?,
        inertia_kg_m2: of("inertia_kg_m2")?,
        excitation: one_of(
            sheet,
            "excitation",
            path,
            &Excitation::ALL.map(|kind| (kind.label(), kind)),
        )?,
        sustained,
        dip_curve,
    };
    WoundFieldMachine::new(card)
        .map_err(|e| refused("acnet.bad_generator_datasheet", format!("{path}: {e}")))
}

/// The block, `None` without it. `generator` is the request's
/// `regulated_generator`.
pub(super) fn parse(
    root: &J,
    generator: Option<&RegulatedGenerator>,
) -> Result<Option<GeneratorFault>, Failure> {
    let path = "generator_fault";
    let Some(block) = root.get(path) else {
        return Ok(None);
    };
    let keys = [
        "datasheet",
        "field",
        "shunt_field_ceiling_v",
        "voltage_tol_v",
        "times_s",
        "elements",
    ];
    object(block, &keys, path)?;
    let Some(generator) = generator else {
        return Err(bad(
            "generator_fault needs one regulated_generator, its voltage held",
        ));
    };
    if root.get("fault_preparation").is_none() {
        return Err(bad(
            "generator_fault needs fault_preparation: it states the regime and each load's and motor's part",
        ));
    }
    let shunt_ceiling_v = block
        .get("shunt_field_ceiling_v")
        .map(|_| number(block, "shunt_field_ceiling_v", path))
        .transpose()?;
    let held = one_of(block, "field", path, &[("held", true), ("excited", false)])?;
    if held && shunt_ceiling_v.is_some() {
        return Err(bad(
            "generator_fault.shunt_field_ceiling_v says what an excited field does; a held one takes none",
        ));
    }
    let times_s = field(block, "times_s", path)?
        .as_array()
        .and_then(|times| times.iter().map(J::as_f64).collect::<Option<Vec<_>>>())
        .filter(|times| {
            (1..=MAX_TIMES).contains(&times.len())
                && times.iter().all(|t| t.is_finite() && *t >= 0.0)
        })
        .ok_or_else(|| {
            bad(format!(
                "generator_fault.times_s must be 1 to {MAX_TIMES} times after the fault, in seconds"
            ))
        })?;
    Ok(Some(GeneratorFault {
        generator: generator.clone(),
        machine: datasheet(block, path)?,
        field: if held {
            FaultField::Held
        } else {
            FaultField::Excited { shunt_ceiling_v }
        },
        voltage_tol_v: number(block, "voltage_tol_v", path)?,
        times_s,
        elements: strings(block, "elements", path)?,
    }))
}

fn state_json(state: &GeneratorFaultState, path: &str) -> Result<String, Failure> {
    Ok(format!(
        "{{\"emf_v\":{},\"reactance_ohm\":{},\"voltage_v\":{},\"current_a\":{}}}",
        complex(state.emf_v, &format!("{path}.emf_v"))?,
        num(state.reactance_ohm, &format!("{path}.reactance_ohm"))?,
        sequences(&state.voltage_v, &format!("{path}.voltage_v"))?,
        sequences(&state.current_a, &format!("{path}.current_a"))?,
    ))
}

impl GeneratorFault {
    /// The machine's part of one fault's entry.
    fn machine_json(&self, r: &GeneratorFaultReport, path: &str) -> Result<String, Failure> {
        let at = |key: &str| format!("{path}.generator.{key}");
        let later = match &r.decrement {
            None => "\"decrement\":null".to_string(),
            Some(d) => format!(
                "\"decrement\":{{\"transient\":{},\"sustained\":{},\"basis\":\"{}\",\"rates_per_s\":[{},{}],\"lasts_s\":{}}}",
                state_json(&d.transient, &at("decrement.transient"))?,
                d.sustained.as_ref().map_or_else(
                    || Ok("null".into()),
                    |s| state_json(s, &at("decrement.sustained"))
                )?,
                d.basis.name(),
                num(d.rates_per_s[0], &at("decrement.rates_per_s[0]"))?,
                num(d.rates_per_s[1], &at("decrement.rates_per_s[1]"))?,
                opt(d.lasts_s, &at("decrement.lasts_s"))?,
            ),
        };
        Ok(format!(
            "{{\"id\":{},\"excitation\":\"{}\",\"field\":\"{}\",\"prefault\":{{\"voltage_v\":{},\"current_a\":{}}},\"subtransient\":{},{later}}}",
            quote(&self.generator.id),
            self.machine.card().excitation.label(),
            match self.field {
                FaultField::Held => "held",
                FaultField::Excited { .. } => "excited",
            },
            complex(r.prefault_voltage_v, &at("prefault.voltage_v"))?,
            complex(r.prefault_current_a, &at("prefault.current_a"))?,
            state_json(&r.subtransient, &at("subtransient"))?,
        ))
    }

    /// The currents at `time_s`: `null` past the law, and per element where
    /// the network does not determine one.
    fn time_json(
        &self,
        study: &FaultStudy,
        r: &GeneratorFaultReport,
        time_s: f64,
        path: &str,
    ) -> Result<String, Failure> {
        let lines = ["a", "b", "c"].map(|phase| format!("{}.{phase}", self.generator.id));
        let known = r.current(&lines[0], 0, time_s).is_some();
        let value = |z: Option<C64>, path: &str| {
            z.map_or_else(|| Ok("null".to_string()), |z| complex(z, path))
        };
        let of = |id: &str, path: &str| -> Result<String, Failure> {
            let found = r.subtransient.network.elements.iter().find(|e| e.id == id);
            let terminals = found.map_or(0, |e| match &e.currents {
                fs_acnet::ElementCurrents::Computed(into) => into.len(),
                fs_acnet::ElementCurrents::Indeterminate(_) => 0,
            });
            let into = (0..terminals)
                .map(|k| value(r.current(id, k, time_s), &format!("{path}[{k}]")))
                .collect::<Result<Vec<_>, _>>()?;
            Ok(format!(
                "{{\"id\":{},\"currents_into_terminals\":{}}}",
                quote(id),
                if known && terminals > 0 {
                    format!("[{}]", into.join(","))
                } else {
                    "null".into()
                }
            ))
        };
        let branches = study.branches.iter().map(|b| b.id.as_str());
        let named = self.elements.iter().map(String::as_str);
        let rows = (lines
            .iter()
            .map(String::as_str)
            .chain(branches)
            .chain(named))
        .map(|id| of(id, &format!("{path}.{id}")))
        .collect::<Result<Vec<_>, _>>()?;
        Ok(format!(
            "{{\"time_s\":{},\"known\":{known},\"elements\":[{}]}}",
            num(time_s, &format!("{path}.time_s"))?,
            rows.join(",")
        ))
    }

    /// Each fault's receipt entry on the prepared network.
    pub(super) fn faults_json(
        &self,
        prepared: &PreparedFault,
        studies: &Studies,
        cx: &Cx<'_>,
    ) -> Result<(String, Vec<String>), Refusal> {
        let mut out = Vec::with_capacity(studies.faults().len());
        for (i, f) in studies.faults().iter().enumerate() {
            let path = format!("faults[{i}]");
            let study = GeneratorFaultStudy {
                branches: f.branches.clone(),
                field: self.field,
                voltage_tol_v: self.voltage_tol_v,
            };
            let r = fs_acnet::generator_fault(prepared, &self.generator, &self.machine, &study, cx)
                .map_err(|e: AcNetError| Refusal {
                    failure: solve_failure(&e, Some(&format!("{path} {:?}", f.id))),
                    fields: nonlinear::refusal_fields(&e),
                })?;
            let first = &r.subtransient.network;
            if let Some(id) =
                (self.elements.iter()).find(|id| !first.elements.iter().any(|e| e.id == **id))
            {
                return Err(bad(format!(
                    "generator_fault.elements: the prepared network has no element {id:?}"
                ))
                .into());
            }
            let times = (self.times_s.iter().enumerate())
                .map(|(k, t)| self.time_json(f, &r, *t, &format!("{path}.times[{k}]")))
                .collect::<Result<Vec<_>, _>>()?;
            let branches = (f.branches.iter().enumerate())
                .map(|(j, b)| {
                    Ok(format!(
                        "{{\"id\":{},\"from\":{},\"to\":{},\"z_ohm\":{}}}",
                        quote(&b.id),
                        quote(&b.from),
                        quote(&b.to),
                        complex(b.z_ohm, &format!("{path}.branches[{j}].z_ohm"))?,
                    ))
                })
                .collect::<Result<Vec<_>, Failure>>()?;
            out.push(format!(
                "{{\"id\":{},\"method\":\"generator_fault\",\"regime\":{},\"branches\":[{}],\"generator\":{},\"times\":[{}],\"at_once\":{{\"node_voltages\":{},\"elements\":{},\"residuals\":{},\"evidence\":{{\"color\":\"estimated\",\"estimator\":{},\"uncertainty_state\":\"unknown\"}},\"domain\":{{\"model\":{},\"predicates\":{}}}}},\"no_claim\":{}}}",
                quote(&f.id),
                quote(r.regime.name()),
                branches.join(","),
                self.machine_json(&r, &path)?,
                times.join(","),
                voltages_json(first, &format!("{path}.at_once.node_voltages"))?,
                elements_json(&first.elements, &format!("{path}.at_once.elements"))?,
                residuals_json(first, &format!("{path}.at_once.residuals"))?,
                quote(estimator(first)),
                quote(first.domain.model),
                predicates_json(first),
                quote(r.no_claim),
            ));
        }
        let kind = if prepared.regime == FaultRegime::FirstCycle {
            "{\"kind\":\"generator_first_cycle\"}"
        } else {
            "{\"kind\":\"generator_decrement\"}"
        };
        Ok((kind.to_string(), out))
    }
}
