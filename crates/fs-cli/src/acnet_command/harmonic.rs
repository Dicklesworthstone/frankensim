//! The `harmonics` block of `frankensim acnet`: harmonic current injection,
//! tier H0 (FE B-W1-HARM-01).
//!
//! The rest of the receipt is of the fundamental steady state, linear or, with
//! the `nonlinear` block, nonlinear, after `regulation` or `shaft_loads` has
//! settled it. The block adds `harmonics`: the network at every stated order,
//! each element's RMS current and each series branch's heat over all of them,
//! and the distortion of the voltage across every load that injects
//! ([`fs_acnet::inject_harmonics`]).
//!
//! A `line` is computed again at each order's frequency from its own
//! conductors, so its skin effect is that order's. A `remote_return` has no
//! inductance here and would draw harmonic current off a neutral that it does
//! not draw in fact, so a request with one is refused.

use fs_acnet::{
    AcNetError, AngleReference, BackgroundVoltage, HarmonicDomain, HarmonicDomainCause,
    HarmonicQuantity, HarmonicReport, HarmonicSpectrum, HarmonicStudy, MagnitudeNormalization,
    NetworkSpec, NonlinearControls, OrderCurrents, PassiveLoad, PassiveModel, SpectrumLine,
};

use super::nonlinear::{self, count, number};
use super::prepare::Refusal;
use super::{
    Built, Failure, bad, complex, derived, field, in_cx, indeterminate_code, line, num, object,
    quote, refused, solve_failure, string,
};
use crate::json_read::JsonValue as J;

const PATH: &str = "harmonics";

/// The blocks that ask for something other than one steady state.
const BESIDE: [&str; 9] = [
    "thevenin",
    "faults",
    "xr",
    "continuation",
    "fault_preparation",
    "islands",
    "stall",
    "steady_states",
    "peak_multimode",
];

/// The block, if the request has one. `elements` names what else the request
/// holds that a harmonic study refuses, each with whether it is there.
pub(super) fn parse(
    root: &J,
    elements: &[(bool, &str, &str)],
) -> Result<Option<HarmonicStudy>, Failure> {
    let Some(block) = root.get(PATH) else {
        return Ok(None);
    };
    object(
        block,
        &["loads", "passive_loads", "background", "domain"],
        PATH,
    )?;
    if let Some(name) = BESIDE.iter().find(|name| root.get(name).is_some()) {
        return Err(refused(
            "acnet.unsupported",
            format!("harmonics with {name}: the block is of one steady state"),
        ));
    }
    if let Some((_, name, why)) = elements.iter().find(|(present, ..)| *present) {
        return Err(refused(
            "acnet.unsupported",
            format!("harmonics with {name}: {why}"),
        ));
    }
    Ok(Some(HarmonicStudy {
        spectra: list(block, "loads", spectrum)?,
        passive: list(block, "passive_loads", passive)?,
        background: list(block, "background", background)?,
        domain: domain(field(block, "domain", PATH)?)?,
    }))
}

/// Each entry of an optional array, read by `one` with its path.
fn list<T>(
    block: &J,
    key: &str,
    one: fn(&J, &str) -> Result<T, Failure>,
) -> Result<Vec<T>, Failure> {
    let Some(value) = block.get(key) else {
        return Ok(Vec::new());
    };
    let items = value
        .as_array()
        .ok_or_else(|| bad(format!("{PATH}.{key} must be an array")))?;
    items
        .iter()
        .enumerate()
        .map(|(i, v)| one(v, &format!("{PATH}.{key}[{i}]")))
        .collect()
}

/// A stated name: one of `names`, spelled exactly so.
fn named<T: Copy>(value: &J, key: &str, path: &str, names: &[(&str, T)]) -> Result<T, Failure> {
    let found = string(value, key, path)?;
    let known = names.iter().find(|(name, _)| *name == found);
    known.map(|(_, t)| *t).ok_or_else(|| {
        let all: Vec<_> = names.iter().map(|(name, _)| format!("{name:?}")).collect();
        bad(format!(
            "{path}.{key} {found:?} is not one of {}",
            all.join(", ")
        ))
    })
}

fn angle(value: &J, path: &str) -> Result<Option<f64>, Failure> {
    let present = value.get("angle_deg").is_some();
    present
        .then(|| number(value, "angle_deg", path).map(f64::to_radians))
        .transpose()
}

const REFERENCES: [AngleReference; 2] = [
    AngleReference::FundamentalVoltage,
    AngleReference::FundamentalCurrent,
];

fn spectrum(value: &J, path: &str) -> Result<HarmonicSpectrum, Failure> {
    object(
        value,
        &[
            "element",
            "angle_reference",
            "magnitude_normalization",
            "rated_current_a",
            "spectrum",
        ],
        path,
    )?;
    let reference = value
        .get("angle_reference")
        .is_some()
        .then(|| {
            let names = REFERENCES.map(|r| (r.name(), r));
            named(value, "angle_reference", path, &names)
        })
        .transpose()?;
    let rated = value
        .get("rated_current_a")
        .is_some()
        .then(|| number(value, "rated_current_a", path))
        .transpose()?;
    let per_rated = MagnitudeNormalization::PerRated {
        rated_a: rated.unwrap_or(f64::NAN),
    };
    let normalization = named(
        value,
        "magnitude_normalization",
        path,
        &[
            ("per_fundamental", MagnitudeNormalization::PerFundamental),
            ("per_total_rms", MagnitudeNormalization::PerTotalRms),
            ("per_rated", per_rated),
            ("absolute_amperes", MagnitudeNormalization::AbsoluteAmperes),
        ],
    )?;
    if rated.is_some() != matches!(normalization, MagnitudeNormalization::PerRated { .. }) {
        return Err(bad(format!(
            "{path}.rated_current_a goes with magnitude_normalization \"per_rated\", and only with it"
        )));
    }
    let lines = field(value, "spectrum", path)?
        .as_array()
        .ok_or_else(|| bad(format!("{path}.spectrum must be an array")))?
        .iter()
        .enumerate()
        .map(|(i, v)| {
            let path = format!("{path}.spectrum[{i}]");
            object(v, &["order", "magnitude", "angle_deg"], &path)?;
            Ok(SpectrumLine {
                order: number(v, "order", &path)?,
                magnitude: number(v, "magnitude", &path)?,
                angle_rad: angle(v, &path)?,
            })
        })
        .collect::<Result<Vec<_>, Failure>>()?;
    Ok(HarmonicSpectrum {
        element: string(value, "element", path)?,
        reference,
        normalization,
        lines,
    })
}

fn passive(value: &J, path: &str) -> Result<PassiveLoad, Failure> {
    object(value, &["element", "model"], path)?;
    let models = [PassiveModel::Series, PassiveModel::Parallel].map(|m| (m.name(), m));
    Ok(PassiveLoad {
        element: string(value, "element", path)?,
        model: named(value, "model", path, &models)?,
    })
}

fn background(value: &J, path: &str) -> Result<BackgroundVoltage, Failure> {
    object(value, &["element", "order", "voltage_v", "angle_deg"], path)?;
    Ok(BackgroundVoltage {
        element: string(value, "element", path)?,
        order: number(value, "order", path)?,
        volts: number(value, "voltage_v", path)?,
        angle_rad: angle(value, path)?,
    })
}

fn domain(value: &J) -> Result<HarmonicDomain, Failure> {
    let path = "harmonics.domain";
    object(
        value,
        &[
            "thd_v_max",
            "individual_v_max",
            "band_orders",
            "band_samples",
            "nonlinear_share_screen",
        ],
        path,
    )?;
    let screen = value.get("nonlinear_share_screen").is_some();
    Ok(HarmonicDomain {
        thd_v_max: number(value, "thd_v_max", path)?,
        individual_v_max: number(value, "individual_v_max", path)?,
        band_orders: number(value, "band_orders", path)?,
        band_samples: count(value, "band_samples", path)?,
        nonlinear_share_screen: screen
            .then(|| number(value, "nonlinear_share_screen", path))
            .transpose()?,
    })
}

/// The receipt of `spec`'s fundamental steady state with the block's results.
pub(super) fn receipt(
    spec: &NetworkSpec,
    study: &HarmonicStudy,
    controls: Option<&NonlinearControls>,
    built: &Built,
    cards: &line::Cards,
    derived: &derived::Derived,
) -> Result<String, Refusal> {
    let refuse = |e: AcNetError| Refusal {
        failure: solve_failure(&e, None),
        fields: refusal_fields(&e),
    };
    in_cx(|cx| {
        let (network, solved, no_claim) = if let Some(controls) = controls {
            let report = fs_acnet::solve_nonlinear(spec, controls, cx).map_err(refuse)?;
            let fields = nonlinear::render(&report)?;
            (report.network, fields, nonlinear::no_claim(spec))
        } else {
            let report = fs_acnet::solve(spec, cx).map_err(refuse)?;
            // No study runs beside this block, and a receipt says so in every form.
            let none = "\"subtransient_sources\":[],\"thevenin\":[],\"faults\":[],";
            (report, none.to_string(), super::NO_CLAIM)
        };
        let at = |e: &fs_acnet::Element, hz: f64| line::element_at(&built.lines, e, hz);
        let loss = |e: &fs_acnet::Element, hz: f64| line::losses_at(&built.lines, e, hz);
        let report = fs_acnet::inject_harmonics_with_losses(spec, &network, study, &at, &loss, cx)
            .map_err(refuse)?;
        let unbalance = derived::unbalance_fields(derived, Some(&network))?;
        let harmonics = render(&report, &study.domain)?;
        Ok(super::render(
            spec,
            &network,
            built,
            cards,
            &format!("{solved}{unbalance}{harmonics}"),
            no_claim,
        )?)
    })
}

/// The typed fields of a refusal, preceded by a comma.
fn refusal_fields(e: &AcNetError) -> String {
    let AcNetError::HarmonicInjectionDomain { element, cause } = e else {
        return nonlinear::refusal_fields(e);
    };
    // A ratio with no finite value has no JSON number.
    let n = |v: f64| num(v, PATH).unwrap_or_else(|_| "null".to_string());
    let cause = match *cause {
        HarmonicDomainCause::DrivingPointPeak {
            order,
            peak_order,
            z_ohm,
        } => format!(
            "\"driving_point_peak\",\"order\":{},\"peak_order\":{},\"z_ohm\":{}",
            n(order),
            n(peak_order),
            n(z_ohm)
        ),
        HarmonicDomainCause::IndividualVoltage {
            order,
            ratio,
            limit,
        } => format!(
            "\"individual_voltage\",\"order\":{},\"ratio\":{},\"limit\":{}",
            n(order),
            n(ratio),
            n(limit)
        ),
        HarmonicDomainCause::TotalDistortion { ratio, limit } => format!(
            "\"total_distortion\",\"ratio\":{},\"limit\":{}",
            n(ratio),
            n(limit)
        ),
    };
    format!(
        ",\"harmonic_injection_domain\":{{\"element\":{},\"cause\":{cause}}}",
        quote(element)
    )
}

/// A phasor, or the bound that stands for one.
fn quantity(q: HarmonicQuantity, path: &str) -> Result<String, Failure> {
    Ok(match q {
        HarmonicQuantity::Phasor(z) => format!("{{\"phasor\":{}}}", complex(z, path)?),
        HarmonicQuantity::Bound(m) => format!("{{\"bound\":{}}}", num(m, path)?),
    })
}

/// `one` of every item, joined into a JSON array.
fn array<T>(
    items: &[T],
    path: &str,
    one: impl Fn(&T, &str) -> Result<String, Failure>,
) -> Result<String, Failure> {
    let items = items
        .iter()
        .enumerate()
        .map(|(i, t)| one(t, &format!("{path}[{i}]")))
        .collect::<Result<Vec<_>, _>>()?;
    Ok(format!("[{}]", items.join(",")))
}

/// The receipt's `harmonics` object followed by a comma.
fn render(report: &HarmonicReport, domain: &HarmonicDomain) -> Result<String, Failure> {
    let orders = array(&report.orders, "harmonics.orders", |o, path| {
        let injections = array(&o.injections, path, |i, path| {
            Ok(format!(
                "{{\"element\":{},\"current_a\":{}}}",
                quote(&i.element),
                quantity(i.current, path)?
            ))
        })?;
        let elements = array(&o.elements, path, |(id, currents), path| {
            let currents = match currents {
                OrderCurrents::Computed(c) => format!(
                    "\"currents_a\":{}",
                    array(c, path, |q, path| quantity(*q, path))?
                ),
                OrderCurrents::Indeterminate(reason) => format!(
                    "\"currents_a\":null,\"indeterminate\":{}",
                    quote(indeterminate_code(*reason))
                ),
            };
            Ok(format!("{{\"id\":{},{currents}}}", quote(id)))
        })?;
        Ok(format!(
            "{{\"order\":{},\"frequency_hz\":{},\"injections\":{injections},\"elements\":{elements},\"kcl_max_abs_a\":{}}}",
            num(o.order, path)?,
            num(o.frequency_hz, path)?,
            num(o.kcl_max_abs, path)?
        ))
    })?;
    let totals = array(&report.totals, "harmonics.totals", |t, path| {
        let terminals = t.terminals.as_ref().map_or_else(
            || Ok("null".to_string()),
            |terminals| {
                array(terminals, path, |t, path| {
                    Ok(format!(
                        "{{\"fundamental_a\":{},\"rms_a\":{},\"bound\":{}}}",
                        num(t.fundamental_a, path)?,
                        num(t.rms_a, path)?,
                        t.bound
                    ))
                })
            },
        )?;
        let heating = match &t.heating_w {
            Some(w) => format!(
                ",\"heating_w\":{}",
                array(w, path, |w, path| num(*w, path))?
            ),
            None => String::new(),
        };
        Ok(format!(
            "{{\"id\":{},\"terminals\":{terminals}{heating}}}",
            quote(&t.id)
        ))
    })?;
    let loads = array(&report.loads, "harmonics.loads", |l, path| {
        let orders = array(&l.orders, path, |(order, v), path| {
            Ok(format!(
                "{{\"order\":{},\"voltage_v\":{}}}",
                num(*order, path)?,
                quantity(*v, path)?
            ))
        })?;
        let seen = array(&l.driving_point_ohm, path, |(order, z), path| {
            Ok(format!(
                "{{\"order\":{},\"z_ohm\":{}}}",
                num(*order, path)?,
                num(*z, path)?
            ))
        })?;
        Ok(format!(
            "{{\"element\":{},\"fundamental_v\":{},\"thd_v\":{},\"orders\":{orders},\"driving_point\":{seen}}}",
            quote(&l.element),
            num(l.fundamental_v, path)?,
            num(l.thd_v, path)?
        ))
    })?;
    let optional =
        |v: Option<f64>, path: &str| v.map_or_else(|| Ok("null".to_string()), |v| num(v, path));
    Ok(format!(
        "\"harmonics\":{{\"tier\":{},\"method\":\"prescribed_current_injection\",\"bound_method\":\"analytic_monotone_bound\",\"orders\":{orders},\"totals\":{totals},\"loads\":{loads},\"nonlinear_share\":{},\"above_screen\":{},\"domain\":{{\"thd_v_max\":{},\"individual_v_max\":{},\"band_orders\":{},\"band_samples\":{},\"nonlinear_share_screen\":{}}},\"no_claim\":{}}},",
        quote(fs_acnet::HARMONIC_TIER),
        optional(report.nonlinear_share, "harmonics.nonlinear_share")?,
        report
            .above_screen
            .map_or("null", |above| if above { "true" } else { "false" }),
        num(domain.thd_v_max, "harmonics.domain.thd_v_max")?,
        num(domain.individual_v_max, "harmonics.domain.individual_v_max")?,
        num(domain.band_orders, "harmonics.domain.band_orders")?,
        domain.band_samples,
        optional(
            domain.nonlinear_share_screen,
            "harmonics.domain.nonlinear_share_screen"
        )?,
        quote(report.no_claim),
    ))
}
