//! The coupled-unit kinds of `frankensim acnet` (FE bead B-W1-ACNET-03
//! slice 4): `coupled_unit`, `three_phase_bank` and `centre_tapped_unit`.
//!
//! Each is read field for field into fs-acnet's own type, and fs-acnet does
//! every check: the verb parses shapes, never values. A bank becomes its
//! three cores `{id}.a`, `{id}.b` and `{id}.c`; a centre-tapped unit
//! becomes one coupled unit with windings `H`, `X1X2` and `X2X3`. A
//! builder's refusal (a bank or a centre-tapped unit) is a refusal of the
//! whole request, with its typed fields (`missing_input` names its input).
//!
//! A receipt whose network holds a coupled unit adds `coupled_units` (each
//! unit's pairs as stamped, per unit on its rating, beside the declared
//! `%R`, `%X` and test base, and whether its leakage set is passive),
//! `banks` (each bank's cores and model notes) and `gauge_islands` (node
//! sets solved relative to a gauge node, each with its link: `windings` or
//! `isolated`). A receipt without one keeps its bytes, unless its network
//! has an isolated island (FE B-W1-ACNET-13): then it adds `gauge_islands`
//! alone.

use std::fmt::Write as _;

use super::nonlinear::{count, number};
use super::{Failure, bad, complex, field, num, object, quote, solve_failure, string, strings};
use crate::json_read::JsonValue as J;
use fs_acnet::{
    AcNetError, BankMagnetizing, BankSide, CentreTappedUnit, Connection, CoreType, CoupledUnit,
    Element, ElementKind, HalfFactors, HalfPair, HalfWinding, LeakagePair, Magnetizing,
    NetworkReport, NetworkSpec, Side, TestBase, ThreePhaseBank, Winding, ZeroSequenceMagnetizing,
};

/// A request's elements of the three kinds could not be built: the request
/// is malformed, or a builder refused it.
pub(super) enum Rejected {
    Failure(Failure),
    Built(AcNetError),
}

impl From<Failure> for Rejected {
    fn from(f: Failure) -> Self {
        Self::Failure(f)
    }
}

/// One three-phase bank of a request: its cores and its model notes.
struct Bank {
    id: String,
    cores: Vec<String>,
    notes: Vec<&'static str>,
}

/// Every three-phase bank of one request.
#[derive(Default)]
pub(super) struct Banks(Vec<Bank>);

/// `N` strings at `key`.
fn names<const N: usize>(value: &J, key: &str, path: &str) -> Result<[String; N], Failure> {
    strings(value, key, path)?
        .try_into()
        .map_err(|_| bad(format!("{path}.{key} must hold {N} names")))
}

/// `N` numbers at `key`.
fn numbers<const N: usize>(value: &J, key: &str, path: &str) -> Result<[f64; N], Failure> {
    let wrong = || bad(format!("{path}.{key} must be an array of {N} numbers"));
    let items = field(value, key, path)?.as_array().ok_or_else(wrong)?;
    let mut out = [0.0; N];
    if items.len() != N {
        return Err(wrong());
    }
    for (slot, item) in out.iter_mut().zip(items) {
        *slot = item.as_f64().ok_or_else(wrong)?;
    }
    Ok(out)
}

/// The array at `key`, each item with its path.
fn items<'a>(value: &'a J, key: &str, path: &str) -> Result<Vec<(&'a J, String)>, Failure> {
    Ok(field(value, key, path)?
        .as_array()
        .ok_or_else(|| bad(format!("{path}.{key} must be an array")))?
        .iter()
        .enumerate()
        .map(|(i, item)| (item, format!("{path}.{key}[{i}]")))
        .collect())
}

fn test_base(value: &J, path: &str) -> Result<TestBase, Failure> {
    let b = field(value, "base", path)?;
    let path = format!("{path}.base");
    object(b, &["s_va", "taps", "reference_temperature_c"], &path)?;
    Ok(TestBase {
        s_va: number(b, "s_va", &path)?,
        taps: numbers(b, "taps", &path)?,
        reference_temperature_c: number(b, "reference_temperature_c", &path)?,
    })
}

fn magnetizing(value: &J, path: &str) -> Result<Option<Magnetizing>, Failure> {
    let Some(m) = value.get("magnetizing") else {
        return Ok(None);
    };
    let path = format!("{path}.magnetizing");
    object(m, &["winding", "g_pct", "b_pct"], &path)?;
    Ok(Some(Magnetizing {
        winding: string(m, "winding", &path)?,
        g_pct: number(m, "g_pct", &path)?,
        b_pct: number(m, "b_pct", &path)?,
    }))
}

/// `elements[index]` of kind `coupled_unit`.
pub(super) fn parse_coupled_unit(value: &J, index: usize) -> Result<Element, Failure> {
    let path = format!("elements[{index}]");
    object(
        value,
        &[
            "id",
            "kind",
            "s_rated_va",
            "windings",
            "leakage",
            "magnetizing",
        ],
        &path,
    )?;
    let windings = items(value, "windings", &path)?
        .into_iter()
        .map(|(w, path)| {
            object(w, &["id", "pos", "neg", "v_rated_v", "tap"], &path)?;
            Ok(Winding {
                id: string(w, "id", &path)?,
                pos: string(w, "pos", &path)?,
                neg: string(w, "neg", &path)?,
                v_rated_v: number(w, "v_rated_v", &path)?,
                tap: number(w, "tap", &path)?,
            })
        })
        .collect::<Result<_, Failure>>()?;
    let leakage = items(value, "leakage", &path)?
        .into_iter()
        .map(|(p, path)| {
            object(p, &["windings", "r_pct", "x_pct", "base"], &path)?;
            Ok(LeakagePair {
                windings: names(p, "windings", &path)?,
                r_pct: number(p, "r_pct", &path)?,
                x_pct: number(p, "x_pct", &path)?,
                base: test_base(p, &path)?,
            })
        })
        .collect::<Result<_, Failure>>()?;
    Ok(Element {
        id: string(value, "id", &path)?,
        kind: ElementKind::CoupledUnit(CoupledUnit {
            s_rated_va: number(value, "s_rated_va", &path)?,
            windings,
            leakage,
            magnetizing: magnetizing(value, &path)?,
        }),
    })
}

fn bank_side(value: &J, key: &str, path: &str) -> Result<BankSide, Failure> {
    let s = field(value, key, path)?;
    let path = format!("{path}.{key}");
    let connection = match string(s, "connection", &path)?.as_str() {
        "wye" => {
            object(
                s,
                &["lines", "connection", "neutral", "v_line_v", "tap"],
                &path,
            )?;
            Connection::Wye {
                neutral: string(s, "neutral", &path)?,
            }
        }
        "delta" => {
            object(s, &["lines", "connection", "v_line_v", "tap"], &path)?;
            Connection::Delta
        }
        other => {
            return Err(bad(format!(
                "{path}.connection {other:?} is not wye or delta"
            )));
        }
    };
    Ok(BankSide {
        lines: names(s, "lines", &path)?,
        connection,
        v_line_v: number(s, "v_line_v", &path)?,
        tap: number(s, "tap", &path)?,
    })
}

/// `elements[index]` of kind `three_phase_bank`: its three cores, recorded
/// with its notes in `banks`.
pub(super) fn parse_bank(
    value: &J,
    index: usize,
    banks: &mut Banks,
) -> Result<Vec<Element>, Rejected> {
    let path = format!("elements[{index}]");
    object(
        value,
        &[
            "id",
            "kind",
            "s_rated_va",
            "high",
            "low",
            "clock",
            "core",
            "r_pct",
            "x_pct",
            "base",
            "magnetizing",
        ],
        &path,
    )?;
    let core = match string(value, "core", &path)?.as_str() {
        "single_phase" => CoreType::SinglePhase,
        "three_limb" => CoreType::ThreeLimb,
        "five_limb" => CoreType::FiveLimb,
        "shell" => CoreType::Shell,
        other => {
            return Err(bad(format!(
                "{path}.core {other:?} is not single_phase, three_limb, five_limb or shell"
            ))
            .into());
        }
    };
    let clock = u8::try_from(count(value, "clock", &path)?)
        .map_err(|_| bad(format!("{path}.clock must be an integer from 0 to 255")))?;
    let magnetizing = match value.get("magnetizing") {
        None => None,
        Some(m) => {
            let path = format!("{path}.magnetizing");
            object(m, &["side", "g_pct", "b_pct", "zero_sequence"], &path)?;
            let zero_sequence = match m.get("zero_sequence") {
                None => None,
                Some(z) => {
                    let path = format!("{path}.zero_sequence");
                    object(z, &["r_pct", "x_pct"], &path)?;
                    Some(ZeroSequenceMagnetizing {
                        r_pct: number(z, "r_pct", &path)?,
                        x_pct: number(z, "x_pct", &path)?,
                    })
                }
            };
            let side = match string(m, "side", &path)?.as_str() {
                "high" => Side::High,
                "low" => Side::Low,
                other => {
                    return Err(bad(format!("{path}.side {other:?} is not high or low")).into());
                }
            };
            Some(BankMagnetizing {
                side,
                g_pct: number(m, "g_pct", &path)?,
                b_pct: number(m, "b_pct", &path)?,
                zero_sequence,
            })
        }
    };
    let id = string(value, "id", &path)?;
    let bank = ThreePhaseBank {
        s_rated_va: number(value, "s_rated_va", &path)?,
        high: bank_side(value, "high", &path)?,
        low: bank_side(value, "low", &path)?,
        clock,
        core,
        r_pct: number(value, "r_pct", &path)?,
        x_pct: number(value, "x_pct", &path)?,
        base: test_base(value, &path)?,
        magnetizing,
    };
    let built = bank.elements(&id).map_err(Rejected::Built)?;
    banks.0.push(Bank {
        id,
        // Not `{id}.m`, the shared magnetizing branch.
        cores: built
            .elements
            .iter()
            .filter(|e| matches!(e.kind, ElementKind::CoupledUnit(_)))
            .map(|e| e.id.clone())
            .collect(),
        notes: built.notes,
    });
    Ok(built.elements)
}

fn half_pair(value: &J, key: &str, path: &str) -> Result<HalfPair, Failure> {
    let p = field(value, key, path)?;
    let path = format!("{path}.{key}");
    object(p, &["r_pct", "x_pct", "base"], &path)?;
    Ok(HalfPair {
        r_pct: number(p, "r_pct", &path)?,
        x_pct: number(p, "x_pct", &path)?,
        base: test_base(p, &path)?,
    })
}

fn half_factors(value: &J, key: &str, path: &str) -> Result<HalfFactors, Failure> {
    let f = field(value, key, path)?;
    let path = format!("{path}.{key}");
    object(f, &["k_r", "k_x"], &path)?;
    Ok(HalfFactors {
        k_r: number(f, "k_r", &path)?,
        k_x: number(f, "k_x", &path)?,
    })
}

/// `halves`: exactly one of `declared` and `factors`, or absent (the
/// builder refuses that).
fn halves(value: &J, path: &str) -> Result<Option<HalfWinding>, Failure> {
    let Some(h) = value.get("halves") else {
        return Ok(None);
    };
    let path = format!("{path}.halves");
    object(h, &["declared", "factors"], &path)?;
    Ok(Some(match (h.get("declared"), h.get("factors")) {
        (Some(d), None) => {
            let path = format!("{path}.declared");
            object(d, &["h_x1x2", "h_x2x3", "x1x2_x2x3"], &path)?;
            HalfWinding::Declared {
                h_x1x2: half_pair(d, "h_x1x2", &path)?,
                h_x2x3: half_pair(d, "h_x2x3", &path)?,
                x1x2_x2x3: half_pair(d, "x1x2_x2x3", &path)?,
            }
        }
        (None, Some(f)) => {
            let path = format!("{path}.factors");
            object(f, &["x1x2", "x2x3"], &path)?;
            HalfWinding::Factors {
                x1x2: half_factors(f, "x1x2", &path)?,
                x2x3: half_factors(f, "x2x3", &path)?,
            }
        }
        _ => {
            return Err(bad(format!(
                "{path} must hold exactly one of declared and factors"
            )));
        }
    }))
}

/// `elements[index]` of kind `centre_tapped_unit`.
pub(super) fn parse_centre_tapped(value: &J, index: usize) -> Result<Element, Rejected> {
    let path = format!("elements[{index}]");
    object(
        value,
        &[
            "id",
            "kind",
            "s_rated_va",
            "high",
            "v_high_v",
            "high_tap",
            "low",
            "v_half_v",
            "low_tap",
            "r_pct",
            "x_pct",
            "base",
            "halves",
            "magnetizing",
        ],
        &path,
    )?;
    let unit = CentreTappedUnit {
        s_rated_va: number(value, "s_rated_va", &path)?,
        high: names(value, "high", &path)?,
        v_high_v: number(value, "v_high_v", &path)?,
        high_tap: number(value, "high_tap", &path)?,
        low: names(value, "low", &path)?,
        v_half_v: number(value, "v_half_v", &path)?,
        low_tap: number(value, "low_tap", &path)?,
        r_pct: number(value, "r_pct", &path)?,
        x_pct: number(value, "x_pct", &path)?,
        base: test_base(value, &path)?,
        halves: halves(value, &path)?,
        magnetizing: magnetizing(value, &path)?,
    };
    unit.element(&string(value, "id", &path)?)
        .map_err(Rejected::Built)
}

/// The typed fields of a builder's refusal, each preceded by a comma.
pub(super) fn refusal_fields(e: &AcNetError) -> String {
    match e {
        AcNetError::MissingInput { element, input } => {
            format!(",\"element\":{},\"input\":{}", quote(element), quote(input))
        }
        _ => String::new(),
    }
}

fn base_json(base: &TestBase, path: &str) -> Result<String, Failure> {
    Ok(format!(
        "{{\"s_va\":{},\"taps\":[{},{}],\"reference_temperature_c\":{}}}",
        num(base.s_va, &format!("{path}.s_va"))?,
        num(base.taps[0], &format!("{path}.taps[0]"))?,
        num(base.taps[1], &format!("{path}.taps[1]"))?,
        num(
            base.reference_temperature_c,
            &format!("{path}.reference_temperature_c")
        )?,
    ))
}

fn unit_json(id: &str, unit: &CoupledUnit, path: &str) -> Result<String, Failure> {
    let pairs = unit
        .stamped_pairs(id)
        .map_err(|e| solve_failure(&e, None))?;
    let passive = unit
        .passivity(id)
        .map_err(|e| solve_failure(&e, None))?
        .passive();
    let mut out = format!(
        "{{\"id\":{},\"leakage_passive\":{passive},\"pairs\":[",
        quote(id)
    );
    for (k, p) in pairs.iter().enumerate() {
        let path = format!("{path}.pairs[{k}]");
        let _ = write!(
            out,
            "{}{{\"windings\":[{},{}],\"z_pu\":{},\"r_pct\":{},\"x_pct\":{},\"base\":{}}}",
            if k == 0 { "" } else { "," },
            quote(&p.windings[0]),
            quote(&p.windings[1]),
            complex(p.z_pu, &format!("{path}.z_pu"))?,
            num(p.r_pct, &format!("{path}.r_pct"))?,
            num(p.x_pct, &format!("{path}.x_pct"))?,
            base_json(&p.base, &format!("{path}.base"))?,
        );
    }
    out.push_str("]}");
    Ok(out)
}

fn join_quoted<'a>(items: impl Iterator<Item = &'a str>) -> String {
    items.map(quote).collect::<Vec<_>>().join(",")
}

/// `coupled_units`, `banks` and `gauge_islands`, each followed by a comma,
/// when `spec` holds a coupled unit; `gauge_islands` alone when it holds
/// none but the network has an island (an isolated one); nothing otherwise.
/// `prefix` leads each field path a refusal names.
pub(super) fn render(
    banks: &Banks,
    spec: &NetworkSpec,
    report: &NetworkReport,
    prefix: &str,
) -> Result<String, Failure> {
    let units: Vec<(&str, &CoupledUnit)> = spec
        .elements
        .iter()
        .filter_map(|e| match &e.kind {
            ElementKind::CoupledUnit(u) => Some((e.id.as_str(), u)),
            _ => None,
        })
        .collect();
    let islands = report
        .gauge_islands
        .iter()
        .map(|g| {
            format!(
                "{{\"gauge\":{},\"nodes\":[{}],\"link\":{},\"voltages\":\"relative_to_gauge\"}}",
                quote(&g.gauge),
                join_quoted(g.nodes.iter().map(String::as_str)),
                quote(g.link.name()),
            )
        })
        .collect::<Vec<_>>()
        .join(",");
    if units.is_empty() {
        return Ok(if islands.is_empty() {
            String::new()
        } else {
            format!("\"gauge_islands\":[{islands}],")
        });
    }
    let units = units
        .iter()
        .enumerate()
        .map(|(k, (id, u))| unit_json(id, u, &format!("{prefix}coupled_units[{k}]")))
        .collect::<Result<Vec<_>, _>>()?
        .join(",");
    let banks = banks
        .0
        .iter()
        .map(|b| {
            format!(
                "{{\"id\":{},\"cores\":[{}],\"notes\":[{}]}}",
                quote(&b.id),
                join_quoted(b.cores.iter().map(String::as_str)),
                join_quoted(b.notes.iter().copied()),
            )
        })
        .collect::<Vec<_>>()
        .join(",");
    Ok(format!(
        "\"coupled_units\":[{units}],\"banks\":[{banks}],\"gauge_islands\":[{islands}],"
    ))
}
