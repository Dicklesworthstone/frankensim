//! Eight-term QoI uncertainty budgets and tri-state requirement verdicts for
//! assembly runs (`frankensim-rc-1109-root-3gc12.11.8` Stage 1).

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::time::Instant;

use fs_blake3::{ContentHash, hash_bytes};
use fs_evidence::uncertainty::{
    ComplianceVerdict, EngineeringUncertaintyBudget, EngineeringUncertaintyKind as Uk,
    EngineeringUncertaintyTerm, FlippingUnknown, RequirementRelation, ScalarRequirement, TermValue,
    UncertaintyArtifactRef,
};
use fs_matdb::{
    ClaimId, ClaimSet, InterfaceSystemCard, MaterialCard, PropertyValue, QueryPoint,
    UncertaintyModel,
};
use fs_math::c64::C64;
use fs_qty::Dims;
use fs_report::{BudgetTermItem, RequirementReportItem};
use fs_scenario::Scenario;
use fs_scenario::assembly::draft::{
    DraftAssembly, DraftAssemblyInput, DraftGeometrySource, DraftInterfaceKind, FidelityRung,
    PrimitiveShape, ProbeKind, SourceTarget, StepPolicy, TimeHistory,
};
use fs_system::{
    BlockPrecision, BlockSolveMode, BlockSolverPolicy, CardStore, FidelitySelectionPolicy,
    LoweredSystem, LoweringReceipt, ModalMode, MonolithicConfig, ParameterSource, SolveConfig,
    format_rung_label, registered_ladder_depth,
};

use super::report::{EvaluatedProbe, RunTrace, UNIT_DIMS, evaluate_probes, plan_step_s};
use crate::import::json_string as js;
use crate::json_read::JsonValue;
use crate::solve::SolveRefusal;
use crate::stage_driver::{RetainedSideArtifact, staged_refusal};
use fs_exec::CancelGate;
use fs_fsim::{AdmittedAssembly, AssemblyRequirement, GEOM_AXES, ProbeStat, TargetEnvelope};
use fs_ivl::Interval;

use super::certified_enclosure::{self, MAX_CERTIFIED_PARAM_DIM};

pub(crate) const QOI_BUDGET_KIND: &str = "assembly-qoi-budget";
pub(crate) const QOI_BUDGET_SCHEMA: &str = "frankensim.cli.assembly-qoi-budget.v1";

#[derive(Debug, Clone)]
pub(crate) struct EvaluatedQoiBudget {
    pub(crate) requirements: Vec<RequirementReportItem>,
    pub(crate) terms: Vec<BudgetTermItem>,
    /// Worst (largest) Krawczyk/Interval-Newton contraction ratio computed for
    /// certified 1-D equilibrium enclosures (`< 1.0` certified; `>= 1.0` demotes
    /// to Indeterminate; `None` renders `NO-DATA` on non-Krawczyk runs).
    pub(crate) krawczyk_contraction_ratio: Option<f64>,
}

fn req_refusal(detail: impl Into<String>) -> SolveRefusal {
    staged_refusal(
        "cli-assembly-requirement",
        "probe",
        detail,
        "ensure every requirement targets a non-empty probe with matching SI dimensions",
    )
}

#[derive(Debug, Clone, Copy)]
pub(crate) enum BudgetMode {
    Transient {
        energy_defect_j: Option<f64>,
    },
    Stationary {
        residual_norm: Option<f64>,
    },
    Modal {
        roundoff: Option<(f64, f64, Option<f64>)>,
    },
    Harmonic,
}

#[derive(Debug, Clone, Copy)]
pub(crate) enum BudgetRun {
    Nominal,
    HalfStep(Option<f64>),
    TightSolver,
}

fn unit_dims(u: &str) -> Option<Dims> {
    if u == "Hz" {
        return Some(Dims([0, 0, -1, 0, 0, 0]));
    }
    if u == "rad" {
        return Some(Dims::NONE);
    }
    UNIT_DIMS.iter().find(|(k, _)| *k == u).map(|(_, d)| *d)
}

/// Complete-pivoting null-vector solver for a rank-(n-1) complex matrix `m` (`n x n`).
fn unit_null_vector(mut m: Vec<C64>, n: usize) -> Option<Vec<C64>> {
    if n == 0 || m.len() != n * n {
        return None;
    }
    if n == 1 {
        return Some(vec![C64::ONE]);
    }
    let mut col_perm: Vec<usize> = (0..n).collect();
    for k in 0..(n - 1) {
        let (mut pr, mut pc, mut best) = (k, k, 0.0_f64);
        for r in k..n {
            for c in k..n {
                let mag = m[r * n + c].abs();
                if mag > best {
                    best = mag;
                    pr = r;
                    pc = c;
                }
            }
        }
        if !best.is_finite() || best == 0.0 {
            return None;
        }
        if pr != k {
            for c in 0..n {
                m.swap(k * n + c, pr * n + c);
            }
        }
        if pc != k {
            for r in 0..n {
                m.swap(r * n + k, r * n + pc);
            }
            col_perm.swap(k, pc);
        }
        let piv = m[k * n + k];
        for r in (k + 1)..n {
            let fac = m[r * n + k] / piv;
            m[r * n + k] = C64::ZERO;
            for c in (k + 1)..n {
                let sub = fac * m[k * n + c];
                m[r * n + c] = m[r * n + c] - sub;
            }
        }
    }
    let mut u = vec![C64::ZERO; n];
    u[n - 1] = C64::ONE;
    for k in (0..(n - 1)).rev() {
        let mut sum = C64::ZERO;
        for j in (k + 1)..n {
            sum = sum + m[k * n + j] * u[j];
        }
        let diag = m[k * n + k];
        if diag.abs() == 0.0 {
            return None;
        }
        u[k] = (C64::ZERO - sum) / diag;
    }
    let mut v = vec![C64::ZERO; n];
    for i in 0..n {
        v[col_perm[i]] = u[i];
    }
    let norm = v.iter().map(|z| z.norm_sq()).sum::<f64>().sqrt();
    if !(norm.is_finite() && norm > 0.0) {
        return None;
    }
    for z in &mut v {
        *z = C64::new(z.re / norm, z.im / norm);
    }
    Some(v)
}

/// Verified Wilkinson eigenpair roundoff bounds `(delta_natural_rad_s, delta_frequency_hz,
/// delta_damping_ratio)` for the first `retained` modes of continuous state matrix `a` (`n x n`).
/// Returns `None` (leaving `roundoff` as `NO-DATA`) if `n > 64`, any retained eigenvalue is
/// repeated/defective, or residual/conditioning verification fails.
pub(crate) fn modal_wilkinson_roundoff(
    a: &[f64],
    n: usize,
    all_modes: &[ModalMode],
    retained: usize,
) -> Option<(f64, f64, Option<f64>)> {
    if n == 0 || n > 64 || a.len() != n * n || all_modes.len() != n || retained == 0 {
        return None;
    }
    if !a.iter().all(|v| v.is_finite()) {
        return None;
    }
    let norm_a = a.iter().map(|v| v * v).sum::<f64>().sqrt();
    if !norm_a.is_finite() {
        return None;
    }
    let scale = norm_a.max(1.0);
    let sep_floor = 1.0e-10 * scale;
    let res_cap = 1.0e-6 * scale;
    let n_f64 = f64::from(u32::try_from(n).ok()?);
    let delta_a = 16.0 * n_f64 * f64::EPSILON * norm_a;
    let count = retained.min(all_modes.len());

    let (mut max_dl, mut max_dz, mut all_dz) = (0.0_f64, 0.0_f64, true);
    for (idx, mode) in all_modes.iter().take(count).enumerate() {
        let lam = mode.eigenvalue;
        if !(lam.re.is_finite() && lam.im.is_finite()) {
            return None;
        }
        // Require simple eigenvalue separated from every other eigenvalue of A.
        for (j, other) in all_modes.iter().enumerate() {
            if j != idx && (lam - other.eigenvalue).abs() <= sep_floor {
                return None;
            }
        }
        let mut m_right = vec![C64::ZERO; n * n];
        let mut m_left = vec![C64::ZERO; n * n];
        for r in 0..n {
            for c in 0..n {
                let ar = C64::from_re(a[r * n + c]);
                m_right[r * n + c] = if r == c { ar - lam } else { ar };
                let at = C64::from_re(a[c * n + r]);
                m_left[r * n + c] = if r == c { at - lam.conj() } else { at };
            }
        }
        let x = unit_null_vector(m_right, n)?;
        let y = unit_null_vector(m_left, n)?;
        let mut rx_sq = 0.0_f64;
        let mut ry_sq = 0.0_f64;
        for r in 0..n {
            let mut ax = C64::ZERO;
            let mut aty = C64::ZERO;
            for c in 0..n {
                ax = ax + C64::from_re(a[r * n + c]) * x[c];
                aty = aty + C64::from_re(a[c * n + r]) * y[c];
            }
            rx_sq += (ax - lam * x[r]).norm_sq();
            ry_sq += (aty - lam.conj() * y[r]).norm_sq();
        }
        let (rx, ry) = (rx_sq.sqrt(), ry_sq.sqrt());
        if !(rx.is_finite() && ry.is_finite() && rx <= res_cap && ry <= res_cap) {
            return None;
        }
        let mut inner = C64::ZERO;
        for i in 0..n {
            inner = inner + y[i].conj() * x[i];
        }
        let s = inner.abs();
        if !(s.is_finite() && s > 1.0e-10) {
            return None;
        }
        let dl = (rx.max(ry) + delta_a) / s;
        if !(dl.is_finite() && dl >= 0.0) {
            return None;
        }
        max_dl = max_dl.max(dl);
        let wn = mode.natural_frequency_rad_s;
        if wn > 1.0e-12 && dl < 0.5 * wn {
            max_dz = max_dz.max(2.0 * dl / wn);
        } else {
            all_dz = false;
        }
    }
    Some((
        max_dl,
        max_dl / std::f64::consts::TAU,
        all_dz.then_some(max_dz),
    ))
}

pub(super) fn probe_stat(vals: &[f64], stat: ProbeStat) -> Option<f64> {
    if vals.is_empty() || vals.iter().any(|v| !v.is_finite()) {
        return None;
    }
    match stat {
        ProbeStat::Max => vals.iter().copied().reduce(f64::max),
        ProbeStat::Min => vals.iter().copied().reduce(f64::min),
        ProbeStat::Final => vals.last().copied(),
    }
}

fn nodata(reason: impl Into<String>) -> (TermValue, String) {
    // A multi-face assembly can list more missing evidence than one term holds.
    // Keep the whole explanation in the report. Only the evidence term uses
    // the bounded UTF-8 prefix that the retained-budget reader reconstructs.
    let mut detail = reason.into();
    if detail.chars().any(char::is_control) {
        detail = detail.replace(char::is_control, " ");
    }
    if detail.starts_with(char::is_whitespace) {
        detail = detail.trim_start().into();
    }
    if detail.is_empty() {
        detail = "no uncertainty bound or explanation supplied".into();
    }
    let end = detail.floor_char_boundary(fs_evidence::uncertainty::MAX_UNCERTAINTY_TEXT_BYTES);
    let term = TermValue::unknown(&detail[..end]).expect("nonempty, bounded, printable reason");
    (term, detail)
}

fn roundoff_term(
    probe: &str,
    unit: &str,
    adm: &AdmittedAssembly,
    rec: Option<&LoweringReceipt>,
    de: Option<f64>,
) -> (TermValue, String) {
    let Some(rec) = rec else {
        return nodata("no lowering receipt retained");
    };
    let Some(de) = de.filter(|d| d.is_finite() && *d >= 0.0) else {
        return nodata("no transient window-ledger energy defect retained");
    };
    let inp = adm.draft.input();
    let pdef = inp.probes.iter().find(|p| p.name == probe);
    let ent = pdef.map(|p| match &p.kind {
        ProbeKind::Thermocouple { location, .. } => *location,
        ProbeKind::Timing { target, .. }
        | ProbeKind::FieldQuantity { target, .. }
        | ProbeKind::StrainGauge { target, .. }
        | ProbeKind::Microphone { target, .. } => *target,
    });
    let Some(ent) = ent else {
        return nodata("probe has no single target part");
    };
    let par = |n: &str| {
        rec.components
            .iter()
            .filter(|c| c.entity == ent)
            .flat_map(|c| &c.parameter_sources)
            .find(|p| p.parameter == n && p.value > 0.0)
            .map(|p| p.value)
    };
    let hw = match unit {
        // Where the capacity follows the card, the least of it bounds the temperature error.
        "K" => par("heat_capacity.least")
            .or_else(|| par("heat_capacity"))
            .or_else(|| Some(par("mass")? * par("specific_heat_capacity")?))
            .map(|c| de / c),
        "m/s" => par("mass").map(|m| (2.0 * de / m).sqrt()),
        "rad/s" => pdef
            .and_then(|p| match &p.kind {
                ProbeKind::FieldQuantity { quantity, .. } => quantity
                    .name
                    .strip_prefix("angular-velocity-")
                    .and_then(|a| par(&format!("inertia_{a}"))),
                _ => None,
            })
            .map(|i| (2.0 * de / i).sqrt()),
        "m" => inp
            .joints
            .iter()
            .filter(|j| j.child == ent || j.parent == ent)
            .filter_map(|j| j.stiffness.filter(|q| q.value > 0.0).map(|q| q.value))
            .reduce(f64::min)
            .map(|k| (2.0 * de / k).sqrt()),
        "rad" => inp
            .joints
            .iter()
            .filter(|j| j.child == ent || j.parent == ent)
            .filter_map(|j| {
                j.stiffness
                    .filter(|q| q.value > 0.0)
                    .map(|q| q.value)
                    .or_else(|| {
                        let sp = j.spring?;
                        rec.components
                            .iter()
                            .filter(|c| c.entity == sp)
                            .flat_map(|c| &c.parameter_sources)
                            .find(|p| p.parameter == "torsional_stiffness" && p.value > 0.0)
                            .map(|p| p.value)
                    })
            })
            .reduce(f64::min)
            .map(|k| (2.0 * de / k).sqrt()),
        _ => None,
    };
    let Some(v) = hw.filter(|v| v.is_finite() && *v >= 0.0) else {
        return nodata("no dimensional energy-to-QoI conversion for this probe");
    };
    let r = format!(
        "ledger defect {de:.3e} J -> {unit}; includes solver residual (conservative overlap with solver-algebraic)"
    );
    (TermValue::interval(0.0, v).unwrap(), r)
}

type UClaim = (ContentHash, bool, ClaimId, String);

#[derive(Clone, Copy)]
enum Spread<'a> {
    Source,
    Product(&'a BTreeSet<String>),
}

/// Conditions the assembly states for a material or interface (`:query-at`,
/// `:fluid-at`) that no source on that card mentions, as `condition (property)`:
/// nothing shows the value holds there, and the part may be another grade than
/// the card. The lowerer adds `T` and `P` to every lookup, so those two are not
/// the author's. Neither is a key the model read as an input of its own: a
/// declared field whose path ends in it (`state.normal_force`). A lowerer's
/// plain copy of its lookup point (the bare key, `third_body.query_point`) is
/// not one: the shear film and the journal record every key they were given.
fn unstated_conditions(rec: &LoweringReceipt, cards: &CardStore) -> BTreeSet<String> {
    let parts = rec.components.iter();
    let interfaces = rec.interfaces.iter();
    let lookups = parts
        .map(|c| (&c.parameter_sources, &c.property_receipts))
        .chain(interfaces.map(|i| (&i.parameter_sources, &i.property_receipts)));
    let mut out = BTreeSet::new();
    for (sources, receipts) in lookups {
        let own_input = |axis: &str| {
            sources.iter().any(|p| match &p.source {
                ParameterSource::DeclaredAssemblyField { field, .. } => {
                    field.rsplit_once('.').is_some_and(|(_, last)| last == axis)
                }
                _ => false,
            })
        };
        for p in sources {
            let ParameterSource::MatDbClaim {
                card_hash,
                property,
                receipt_hash,
                ..
            } = &p.source
            else {
                continue;
            };
            let Some(claims) = cards
                .material(card_hash)
                .map(MaterialCard::claims)
                .or_else(|| cards.interface(card_hash).map(|e| e.card.claims()))
            else {
                continue;
            };
            let Some(receipt) = receipts.iter().find(|r| r.content_hash() == *receipt_hash) else {
                continue;
            };
            for (axis, _) in &receipt.query_point {
                let mentioned = claims.claims_ordered().any(|(_, c)| c.declares_axis(axis));
                if !mentioned && !matches!(axis.as_str(), "T" | "P") && !own_input(axis) {
                    out.insert(format!("{axis} ({property})"));
                }
            }
        }
    }
    out
}

fn audit_cards(
    rec: &LoweringReceipt,
    cards: &CardStore,
    substitutes: &BTreeMap<String, String>,
    spread: Spread<'_>,
) -> Result<Vec<UClaim>, String> {
    let (mut seen, mut unstated, mut out, mut total) =
        (BTreeSet::new(), BTreeSet::new(), Vec::new(), 0usize);
    let mut srcs: Vec<(bool, &ParameterSource)> = Vec::new();
    let mut used = BTreeSet::new();
    for c in &rec.components {
        srcs.extend(c.parameter_sources.iter().map(|p| (false, &p.source)));
    }
    for i in &rec.interfaces {
        srcs.extend(i.parameter_sources.iter().map(|p| (true, &p.source)));
    }
    for (iface, src) in srcs {
        let ParameterSource::MatDbClaim {
            card_hash: h,
            property: prop,
            selected_claim: s,
            ..
        } = src
        else {
            continue;
        };
        let cid = ClaimId(*s);
        if !seen.insert((*h, cid)) {
            continue;
        }
        total += 1;
        let (claims, is_iface) = if iface
            && let Some(c) = cards
                .interface(h)
                .filter(|e| e.card.claims().claim(cid).is_some())
        {
            (c.card.claims(), true)
        } else {
            let c = cards
                .material(h)
                .ok_or_else(|| format!("missing claim `{prop}` in card store"))?;
            (c.claims(), false)
        };
        let cl = claims
            .claim(cid)
            .ok_or_else(|| format!("missing claim `{prop}` in card store"))?;
        if let Spread::Product(wanted) = spread {
            let name = fs_matdb::canonical_property_name(cl.key.name());
            if !wanted.contains(name.as_ref()) {
                continue;
            }
            used.insert(name.into_owned());
            match claims.product_variation(cid).tolerance {
                None => {
                    unstated.insert(prop.clone());
                }
                Some(t) if t > 0.0 => out.push((*h, is_iface, cid, prop.clone())),
                Some(_) => {}
            }
            continue;
        }
        match cl.uncertainty.half_width_at(1.0) {
            None => {
                unstated.insert(prop.clone());
            }
            Some(half_width) if half_width > 0.0 => {
                let name = if cl.uncertainty.confidence().is_some() {
                    prop.clone()
                } else {
                    format!("{prop} (the source does not say how sure)")
                };
                out.push((*h, is_iface, cid, name));
            }
            Some(_) => {}
        }
    }
    if total == 0 {
        return Err("no material or interface card claims consumed".into());
    }
    let (missing, unused) = match spread {
        Spread::Source => ("unstated card uncertainty on", BTreeSet::new()),
        Spread::Product(names) => (
            "unstated product tolerance on",
            names.difference(&used).cloned().collect(),
        ),
    };
    let conditions = unstated_conditions(rec, cards);
    let joints = substitutes
        .iter()
        .map(|(name, why)| format!("`{name}` {why}"))
        .collect();
    let gaps: Vec<_> = [
        ("a joint card stands in for other materials", joints),
        ("no source on the card mentions", conditions),
        (missing, unstated),
        (
            "no consumed claim for requested product tolerance on",
            unused,
        ),
    ]
    .into_iter()
    .filter(|(_, names)| !names.is_empty())
    .map(|(what, names)| {
        let names: Vec<_> = names.into_iter().collect();
        format!("{what}: {}", names.join(", "))
    })
    .collect();
    if !gaps.is_empty() {
        return Err(gaps.join("; "));
    }
    if out.len() > MAX_CERTIFIED_PARAM_DIM {
        return Err(format!(
            "{} uncertain claims exceed {MAX_CERTIFIED_PARAM_DIM}-parameter fs-ivl Taylor-model cap",
            out.len()
        ));
    }
    Ok(out)
}

#[derive(Debug, Clone, Copy)]
enum AxisPerturb {
    CornerMask(usize),
    SingleAxis { axis: usize, sign: f64 },
}

impl AxisPerturb {
    fn sign_for(self, axis: usize) -> f64 {
        match self {
            Self::CornerMask(mask) => {
                if (mask >> axis) & 1 == 0 {
                    -1.0
                } else {
                    1.0
                }
            }
            Self::SingleAxis { axis: target, sign } => {
                if axis == target {
                    sign
                } else {
                    0.0
                }
            }
        }
    }
}

fn perturb_claims(
    src: &ClaimSet,
    edits: &BTreeMap<ClaimId, f64>,
    spread: Spread<'_>,
) -> Result<ClaimSet, String> {
    let mut cs = ClaimSet::new();
    for oid in src.observation_ids() {
        if let Some(obs) = src.observation(oid) {
            cs.register_observation(obs.clone())
                .map_err(|e| format!("{e}"))?;
        }
    }
    for (cid, cl) in src.claims_ordered() {
        let mut next = cl.clone();
        let product = src.product_variation(cid);
        if let Some(&s) = edits.get(&cid) {
            let shift = |v: f64| -> Result<f64, String> {
                let hw = match spread {
                    Spread::Source => cl
                        .uncertainty
                        .half_width_at(v)
                        .ok_or("unstated uncertainty")?,
                    Spread::Product(_) => product.tolerance.ok_or("unstated product tolerance")?,
                };
                let y = v + s * hw;
                y.is_finite()
                    .then_some(y)
                    .ok_or_else(|| "non-finite".into())
            };
            next.value = match &cl.value {
                PropertyValue::Scalar { value, dims } => PropertyValue::Scalar {
                    value: shift(*value)?,
                    dims: *dims,
                },
                PropertyValue::Curve {
                    abscissa,
                    abscissa_dims,
                    knots,
                    dims,
                } => {
                    let mut nk = Vec::with_capacity(knots.len());
                    for &(x, y) in knots {
                        nk.push((x, shift(y)?));
                    }
                    PropertyValue::Curve {
                        abscissa: abscissa.clone(),
                        abscissa_dims: *abscissa_dims,
                        knots: nk,
                        dims: *dims,
                    }
                }
                PropertyValue::Surface2D {
                    axes,
                    axis_dims,
                    samples,
                    triangles,
                    dims,
                } => {
                    let mut ns = Vec::with_capacity(samples.len());
                    for &(pt, z) in samples {
                        ns.push((pt, shift(z)?));
                    }
                    PropertyValue::Surface2D {
                        axes: axes.clone(),
                        axis_dims: *axis_dims,
                        samples: ns,
                        triangles: triangles.clone(),
                        dims: *dims,
                    }
                }
            };
        }
        cs.insert_product_claim(next, product)
            .map_err(|e| format!("{e}"))?;
    }
    Ok(cs)
}

fn relower_input(
    adm: &AdmittedAssembly,
    inp: DraftAssemblyInput,
    store: &CardStore,
    gate: &CancelGate,
) -> Result<LoweredSystem, String> {
    let scen = Scenario::new(&adm.name, adm.seed, inp.environment.base.clone());
    let draft = DraftAssembly::admit(inp, &scen).map_err(|e| format!("{e}"))?;
    super::lowering_registry_for(adm.precision, FidelitySelectionPolicy::FirstRegistered)
        .lower_scoped(&draft, store, gate)
        .map_err(|e| format!("{e}"))
}

fn lower_corner(
    adm: &AdmittedAssembly,
    uc: &[UClaim],
    spread: Spread<'_>,
    perturb: AxisPerturb,
    gate: &CancelGate,
) -> Result<LoweredSystem, String> {
    let mut edits: BTreeMap<(ContentHash, bool), BTreeMap<ClaimId, f64>> = BTreeMap::new();
    for (b, (h, iface, cid, _)) in uc.iter().enumerate() {
        let s = perturb.sign_for(b);
        if s != 0.0 {
            edits.entry((*h, *iface)).or_default().insert(*cid, s);
        }
    }
    let (mut remap, mut store, mut inp) = (
        BTreeMap::<(ContentHash, bool), ContentHash>::new(),
        CardStore::new(),
        adm.draft.input().clone(),
    );
    {
        let mut remap_mat = |slot: &mut ContentHash| -> Result<(), String> {
            let old = *slot;
            if let Some(&h) = remap.get(&(old, false)) {
                *slot = h;
                return Ok(());
            }
            let c = adm
                .card_store
                .material(&old)
                .ok_or("missing material card")?;
            let nc = match edits.get(&(old, false)) {
                Some(e) => MaterialCard::assemble(
                    c.id().clone(),
                    perturb_claims(c.claims(), e, spread)?,
                    c.models().to_vec(),
                )
                .map_err(|e| format!("{e}"))?,
                None => c.clone(),
            };
            let h = store.insert_material(nc);
            remap.insert((old, false), h);
            *slot = h;
            Ok(())
        };
        for part in &mut inp.parts {
            for mr in &mut part.materials {
                remap_mat(&mut mr.card)?;
            }
        }
        for iface in &mut inp.interfaces {
            let tb = match &mut iface.kind {
                DraftInterfaceKind::ShearFilm { third_body, .. } => Some(third_body),
                DraftInterfaceKind::ThermalContact { third_body, .. }
                | DraftInterfaceKind::MechanicalContact { third_body, .. }
                | DraftInterfaceKind::ElectricalContact { third_body, .. } => third_body.as_mut(),
                // A rope's one card is its own material: no third body.
                DraftInterfaceKind::Rope { rope, .. } => remap_mat(&mut rope.card).and(Ok(None))?,
                _ => None,
            };
            if let Some(tb) = tb {
                remap_mat(&mut tb.material_card)?;
            }
        }
    }
    for iface in &mut inp.interfaces {
        let lc = match &mut iface.kind {
            DraftInterfaceKind::ThermalContact { law_card, .. }
            | DraftInterfaceKind::MechanicalContact { law_card, .. }
            | DraftInterfaceKind::Glue { law_card }
            | DraftInterfaceKind::ElectricalContact { law_card, .. } => law_card,
            DraftInterfaceKind::PowerPort { .. }
            | DraftInterfaceKind::HeatRoute { .. }
            | DraftInterfaceKind::ShearFilm { .. }
            | DraftInterfaceKind::TemperatureSource
            | DraftInterfaceKind::PistonFace { .. }
            | DraftInterfaceKind::HertzContact { .. }
            | DraftInterfaceKind::Rope { .. }
            | DraftInterfaceKind::Latch
            | DraftInterfaceKind::NormalLoad => continue,
        };
        let old = *lc;
        if let Some(&h) = remap.get(&(old, true)) {
            *lc = h;
            continue;
        }
        let en = adm
            .card_store
            .interface(&old)
            .ok_or("missing interface card")?;
        let nc = match edits.get(&(old, true)) {
            Some(e) => InterfaceSystemCard::assemble(
                en.card.surface_a().clone(),
                en.card.surface_b().clone(),
                en.card.context().clone(),
                perturb_claims(en.card.claims(), e, spread)?,
                en.card.models().to_vec(),
            )
            .map_err(|e| format!("{e}"))?,
            None => en.card.clone(),
        };
        let h = store
            .insert_interface(en.family.clone(), nc)
            .map_err(|e| format!("{e}"))?;
        remap.insert((old, true), h);
        *lc = h;
    }
    relower_input(adm, inp, &store, gate)
}

fn lower_geom_corner(
    adm: &AdmittedAssembly,
    perturb: AxisPerturb,
    gate: &CancelGate,
) -> Result<LoweredSystem, String> {
    let mut inp = adm.draft.input().clone();
    for (b, g) in adm.envelopes.geometry.iter().enumerate() {
        let s = perturb.sign_for(b);
        if s == 0.0 {
            continue;
        }
        let part = inp
            .parts
            .iter_mut()
            .find(|p| p.name == g.part)
            .ok_or("missing geometry part")?;
        match (&mut part.geometry, g.axis) {
            (DraftGeometrySource::Primitive(PrimitiveShape::Box { lx, ly, lz }), 0..=2) => {
                [lx, ly, lz][g.axis].value += s * g.half_width_m;
            }
            (
                DraftGeometrySource::Primitive(PrimitiveShape::Cylinder { radius, height }),
                3..=4,
            ) => {
                [radius, height][g.axis - 3].value += s * g.half_width_m;
            }
            _ => return Err("geometry corner requires matching box or cylinder primitive".into()),
        }
    }
    relower_input(adm, inp, &adm.card_store, gate)
}

fn lower_bc_corner(
    adm: &AdmittedAssembly,
    perturb: AxisPerturb,
    gate: &CancelGate,
) -> Result<LoweredSystem, String> {
    let mut inp = adm.draft.input().clone();
    for (b, bc) in adm.envelopes.boundary_conditions.iter().enumerate() {
        let s = perturb.sign_for(b);
        if s == 0.0 {
            continue;
        }
        let hw = bc.half_width.ok_or("bc envelope missing half-width")?.value;
        if bc.target == "environment.ambient-pressure" {
            inp.environment.base.ambient_pressure.value += s * hw;
            continue;
        }
        if bc.target == "environment.ambient-temp" {
            inp.environment.base.ambient_temperature.value += s * hw;
            continue;
        }
        let src = inp
            .sources
            .iter_mut()
            .find(|x| x.name == bc.target)
            .ok_or("missing bc source")?;
        let (TimeHistory::Constant(q) | TimeHistory::Harmonic { offset: q, .. }) = &mut src.history
        else {
            return Err("bc corner requires constant/harmonic source".into());
        };
        q.value += s * hw;
    }
    relower_input(adm, inp, &adm.card_store, gate)
}

fn sweep_corners<B, F>(
    acc: &mut ExtraAcc<'_>,
    kind: &str,
    empty: &str,
    labels: &[String],
    noms: &[(String, Dims, f64)],
    mut build: B,
    run_case: &mut F,
) -> Result<(Vec<f64>, String), String>
where
    B: FnMut(AxisPerturb) -> Result<LoweredSystem, String>,
    F: FnMut(&mut LoweredSystem, BudgetRun) -> Result<RunTrace, SolveRefusal>,
{
    if labels.is_empty() {
        return Err(empty.into());
    }
    if labels.len() > MAX_CERTIFIED_PARAM_DIM {
        return Err(format!(
            "{} inputs exceed {MAX_CERTIFIED_PARAM_DIM}-parameter fs-ivl Taylor-model cap",
            labels.len()
        ));
    }
    if labels.len() <= 4 {
        let (corners, mut md) = (1usize << labels.len(), vec![0.0f64; noms.len()]);
        for mask in 0..corners {
            let lbl = format!("{kind}_{mask}");
            let meta = (
                kind,
                lbl.as_str(),
                acc.dt,
                acc.rel,
                acc.mono,
                BudgetRun::Nominal,
            );
            let vs = run_extra(acc, meta, || build(AxisPerturb::CornerMask(mask)), run_case)?;
            for (slot, (&(_, _, nom), v)) in md.iter_mut().zip(noms.iter().zip(vs)) {
                *slot = slot.max((v - nom).abs());
            }
        }
        return Ok((
            md,
            format!(
                "max over {corners} corners ({}; omits O(eps^2) cross-category terms, Estimated)",
                labels.join(", ")
            ),
        ));
    }
    // 5..=32 uncertain parameters: run 2*d central axis perturbations and
    // aggregate via fs-ivl::multi_taylor::TaylorModel (order-2 diagonal
    // curvature + conservative cross-interaction slack, Estimate authority).
    let d = labels.len();
    let mut minus_by_qoi = vec![vec![0.0f64; d]; noms.len()];
    let mut plus_by_qoi = vec![vec![0.0f64; d]; noms.len()];
    for axis in 0..d {
        for (tag, sign, target) in [("m", -1.0, &mut minus_by_qoi), ("p", 1.0, &mut plus_by_qoi)] {
            let lbl = format!("{kind}_ax{axis}_{tag}");
            let meta = (
                kind,
                lbl.as_str(),
                acc.dt,
                acc.rel,
                acc.mono,
                BudgetRun::Nominal,
            );
            let vs = run_extra(
                acc,
                meta,
                || build(AxisPerturb::SingleAxis { axis, sign }),
                run_case,
            )?;
            for (q, v) in vs.into_iter().enumerate() {
                target[q][axis] = v;
            }
        }
    }
    let mut widths = Vec::with_capacity(noms.len());
    for (q, &(_, _, nom)) in noms.iter().enumerate() {
        let enc = certified_enclosure::aggregate_central_perturbations_via_taylor(
            nom,
            labels,
            &minus_by_qoi[q],
            &plus_by_qoi[q],
        )?;
        widths.push(enc.half_width);
    }
    Ok((
        widths,
        format!(
            "fs-ivl::multi_taylor order-2 enclosure over {} central perturbations ({}; Estimate)",
            2 * d,
            labels.join(", ")
        ),
    ))
}

fn is_exact_one_d_conductance(
    adm: &AdmittedAssembly,
    rec: Option<&LoweringReceipt>,
    probe: &str,
) -> Option<(fs_scenario::EntityId, usize)> {
    let inp = adm.draft.input();
    let target = inp.probes.iter().find_map(|p| match &p.kind {
        ProbeKind::FieldQuantity {
            target, quantity, ..
        } if p.name == probe && quantity.name == "heat_rate" => Some(*target),
        _ => None,
    })?;
    let rec = rec?;
    let comp = rec.components.iter().find(|c| c.entity == target)?;
    if comp.chosen_fidelity == (FidelityRung::OneDField { cells: 1 })
        && comp.parameter_sources.iter().any(|ps| {
            matches!(
                ps.parameter.as_str(),
                "thermal_conductance" | "thermal_conductance.reference"
            )
        })
    {
        let idx = inp.parts.iter().position(|p| p.entity == target)?;
        Some((target, idx))
    } else {
        None
    }
}

/// Constant temperature [K] prescribed on a slab face.
fn held_face(adm: &AdmittedAssembly, target: fs_scenario::EntityId, face: &str) -> Option<f64> {
    let mut sources = adm.draft.input().sources.iter();
    sources.find_map(|s| match (&s.target, &s.history) {
        (SourceTarget::Port { entity, port }, TimeHistory::Constant(q))
            if *entity == target && port == face && q.dims == Dims([0, 0, 0, 1, 0, 0]) =>
        {
            Some(q.value)
        }
        _ => None,
    })
}

/// Sum of the declared tolerances of what holds the faces `a` and `b` of a part.
fn face_tolerance(adm: &AdmittedAssembly, target: fs_scenario::EntityId) -> f64 {
    let sources = &adm.draft.input().sources;
    let holds_a_face = |name: &str| {
        sources.iter().any(|s| {
            s.name == name
                && matches!(&s.target, SourceTarget::Port { entity, port }
                    if *entity == target && matches!(port.as_str(), "a" | "b"))
        })
    };
    let declared = adm.envelopes.boundary_conditions.iter();
    declared
        .filter(|bc| holds_a_face(&bc.target))
        .filter_map(|bc| bc.half_width.map(|hw| hw.value))
        .sum()
}

// For an isolated slab Q = (A / L) times the integral of k from face to face,
// and the three sweeps give absolute deviations P, G, B around |Q|. Expand
// their product with outward-rounded `fs_ivl::Interval` arithmetic and charge
// each mixed term once: P + (1+p) G + (1+p)(1+g) B, p=P/|Q|, g=G/|Q|.
// `stretch` is the most by which the faces can move apart, as a share of their
// difference. An error of k that is a share of it adds p B on the temperatures
// so gained. One that is the same at every temperature adds P * stretch there,
// which is more where k falls towards that side. The larger is charged.
fn conductance_widths(q: f64, p: f64, g: f64, b: f64, stretch: f64) -> Option<(f64, f64)> {
    let q = q.abs();
    let given = [q, p, g, b, stretch];
    if q == 0.0 || !given.iter().all(|v| v.is_finite() && *v >= 0.0) {
        return None;
    }
    let iq = Interval::point(q);
    let ip = Interval::point(p);
    let ig = Interval::point(g);
    let ib = Interval::point(b);
    let one = Interval::point(1.0);
    let fp = one + (ip / iq);
    let fg = one + (ig / iq);
    let geometry = if g == 0.0 { 0.0 } else { (ig * fp).hi() };
    let boundary = if b == 0.0 && (p == 0.0 || stretch == 0.0) {
        0.0
    } else {
        let same_everywhere = (ib + ip * Interval::point(stretch)) * fg;
        (ib * (fp * fg)).hi().max(same_everywhere.hi())
    };
    (geometry.is_finite() && boundary.is_finite()).then_some((geometry, boundary))
}

/// How far a slab's conductivity can be from its measured average, at any
/// temperature the faces can take. The average is the card's at the mean of
/// the faces, which their tolerances keep within half of `play` of `center`.
///
/// The source measured only averages `mean(center)` over a fixed `span` of
/// temperature, for centers in `measured`, each within the fraction `spread`.
/// Faces off by their tolerances add slivers of temperature outside the span
/// centered on `center`. If the conductivity never falls as the slab gets
/// warmer, the averages of the spans on either side of a sliver bound it. No
/// curve is assumed: a wave that repeats every `span` leaves all the averages
/// unchanged, and the bound covers it.
fn off_average_conductivity(
    mean: impl Fn(f64) -> Option<f64>,
    measured: (f64, f64),
    span: f64,
    spread: f64,
    center: f64,
    play: f64,
    faces: (f64, f64),
) -> Option<f64> {
    let (first, last) = measured;
    let (low, high) = (1.0 - spread, 1.0 + spread);
    let above = |t: f64| {
        let past = t - (last - 0.5 * span);
        if past <= 0.0 {
            return Some(mean(t + 0.5 * span)? * high);
        }
        let below = mean(last - span)? * low;
        (past < span).then_some((span * mean(last)? * high - past * below) / (span - past))
    };
    let below = |t: f64| {
        let past = first + 0.5 * span - t;
        if past <= 0.0 {
            return Some(mean(t - 0.5 * span)? * low);
        }
        let above = mean(first + span)? * high;
        (past < span).then_some((span * mean(first)? * low - past * above) / (span - past))
    };
    let (least, greatest) = (mean(center - 0.5 * play)?, mean(center + 0.5 * play)?);
    let most = (above(faces.1)? - least * low).max(greatest * high - below(faces.0)?);
    (most.is_finite() && most >= 0.0).then_some(most)
}

fn check_srm1453_axes(
    mat: &fs_scenario::assembly::MaterialRef,
    tm_faces: f64,
    deny: &impl Fn(&str) -> SolveRefusal,
) -> Result<(f64, f64), SolveRefusal> {
    let ax = |name: &str| {
        mat.query_point
            .iter()
            .find(|(k, _)| k.name == name)
            .map(|(_, q)| q.value)
            .ok_or_else(|| deny(&format!("missing query axis `{name}`")))
    };
    let (tm, rho, td) = (
        ax("mean-temperature")?,
        ax("bulk-density")?,
        ax("temperature-difference")?,
    );
    if !(281.0..=313.0).contains(&tm) || (tm - tm_faces).abs() > 1.0e-9 {
        return Err(deny(&format!(
            "mean-temperature {tm:.3} K must be in [281, 313] K and match face mean {tm_faces:.3} K"
        )));
    }
    if !(37.0..=46.0).contains(&rho) {
        return Err(deny(&format!(
            "bulk-density {rho:.3} kg/m^3 outside [37, 46] kg/m^3"
        )));
    }
    if (td - 20.0).abs() > 1.0e-9 {
        return Err(deny(&format!("temperature-difference {td:.3} K != 20 K")));
    }
    for f in [
        "source-lot-srm1453",
        "source-conditioning-protocol-satisfied",
        "unstacked-unsliced-uncontaminated-board",
    ] {
        let v = ax(f)?;
        if (v - 1.0).abs() > 1.0e-12 {
            return Err(deny(&format!("certificate flag `{f}` must be 1, got {v}")));
        }
    }
    Ok((tm, rho))
}

fn verify_covered_by_source(
    mode: BudgetMode,
    adm: &AdmittedAssembly,
    rec: Option<&LoweringReceipt>,
    probe: &str,
    citation: &str,
) -> Result<(TermValue, String), SolveRefusal> {
    let deny = |why: &str| {
        req_refusal(format!(
            "model-form :covered-by-source on probe `{probe}` refused: {why}"
        ))
    };
    if !matches!(mode, BudgetMode::Stationary { .. }) {
        return Err(deny("analysis must be stationary (not transient)"));
    }
    let Some((target, pidx)) = is_exact_one_d_conductance(adm, rec, probe) else {
        return Err(deny(
            "probe must target a (one-d-field 1) conductance heat_rate lowering",
        ));
    };
    let inp = adm.draft.input();
    let part = &inp.parts[pidx];
    let lx = match &part.geometry {
        DraftGeometrySource::Primitive(PrimitiveShape::Box { lx, .. }) => lx.value,
        _ => return Err(deny("part geometry must be a single SRM 1453 box board")),
    };
    if !(0.01286..=0.01388).contains(&lx) {
        return Err(deny(&format!(
            "board thickness lx={:.2} mm outside SRM 1453 production-run range [12.86, 13.88] mm (SP 260-175 Table 2)",
            lx * 1.0e3
        )));
    }
    let mat = part
        .materials
        .first()
        .ok_or_else(|| deny(&format!("part `{}` has no material card", part.name)))?;
    let card = adm
        .card_store
        .material(&mat.card)
        .ok_or_else(|| deny("material card missing from card store"))?;
    let obs_ok = rec.is_some_and(|r| {
        r.components.iter().any(|c| {
            c.entity == target
                && c.property_receipts.iter().any(|pr| {
                    fs_matdb::canonical_property_name(&pr.property) == "thermal_conductivity"
                        && pr.observation_backed
                })
        })
    });
    if card.id().chemistry != "eps-nist-srm1453-2013" || !obs_ok {
        return Err(deny(&format!(
            "card `{}` is not observation-backed `eps-nist-srm1453-2013`",
            card.id().chemistry
        )));
    }
    let face_t = |port: &str| -> Result<f64, SolveRefusal> {
        held_face(adm, target, port).ok_or_else(|| {
            deny(&format!(
                "missing constant temperature source on port `{port}` of `{}`",
                part.name
            ))
        })
    };
    let (ta, tb) = (face_t("a")?, face_t("b")?);
    let (dt_k, tm_faces) = ((ta - tb).abs(), 0.5 * (ta + tb));
    if (dt_k - 20.0).abs() > 1.0e-9 {
        return Err(deny(&format!(
            "face temperature difference must be 20 K per SRM 1453 certificate, got {dt_k:.6} K"
        )));
    }
    let (tm, rho) = check_srm1453_axes(mat, tm_faces, &deny)?;
    let tolerance = |axis: usize| {
        let mut declared = adm.envelopes.geometry.iter();
        let envelope = declared.find(|g| g.part == part.name && g.axis == axis);
        envelope.map_or(0.0, |g| g.half_width_m)
    };
    let dx = tolerance(0);
    if lx - dx < 0.01286 || lx + dx > 0.01388 {
        return Ok(nodata(format!(
            "SRM 1453 covered by source ({citation}) only at nominal thickness. The lx envelope leaves [12.86, 13.88] mm."
        )));
    }
    let delta = face_tolerance(adm, target);
    if delta > 0.0 {
        let reach = format!(
            "SRM 1453 covered by source ({citation}) at nominal 20 K only. Independent face inputs span {} to {} K",
            dt_k - delta,
            dt_k + delta
        );
        let faces = (ta.min(tb) - delta, ta.max(tb) + delta);
        let most = (|| {
            let used = rec?.components.iter().find(|c| c.entity == target)?;
            let mut receipts = used.property_receipts.iter();
            let used = receipts.find(|pr| {
                fs_matdb::canonical_property_name(&pr.property) == "thermal_conductivity"
            })?;
            let claim = card.claims().claim(used.selected)?;
            let mean = |center: f64| {
                let mut point = QueryPoint::new();
                for (axis, value) in &used.query_point {
                    let value = if axis == "mean-temperature" { center } else { *value };
                    point = match used.axis_quantities.get(axis) {
                        Some(quantity) => point.with_quantity(axis, *quantity, value),
                        None => point.with(axis, value),
                    }
                    .ok()?;
                }
                // Keep the conductivity quantity used by the thermal owner.
                // A name-only query refuses a semantically typed claim.
                let answer = card
                    .claims()
                    .query_pinned_typed(&claim.key, &point, used.selected);
                Some(answer.ok()?.evidence.value.value)
            };
            let spread = claim.uncertainty.half_width_at(1.0)?;
            let spread = match claim.uncertainty {
                UncertaintyModel::RelativeHalfWidth { .. }
                | UncertaintyModel::Range { relative: true, .. } => spread,
                _ => return None,
            };
            let measured = claim.validity.bound("mean-temperature")?;
            off_average_conductivity(mean, measured, dt_k, spread, tm, delta, faces)
        })();
        let DraftGeometrySource::Primitive(PrimitiveShape::Box { ly, lz, .. }) = &part.geometry
        else {
            return Err(deny("part geometry must be a single SRM 1453 box board"));
        };
        let area = (ly.value + tolerance(1)) * (lz.value + tolerance(2));
        let Some(watts) = most.map(|most| most * area / (lx - dx) * delta) else {
            return Ok(nodata(format!("{reach}. No model-form bound for this range.")));
        };
        return Ok((
            TermValue::interval(0.0, watts).unwrap(),
            format!(
                "{reach}, which changes the rate by at most {watts:.2e} W if the board never conducts less as it gets warmer (assumed; computed from the card's values around both faces)"
            ),
        ));
    }
    let r = format!(
        "covered by source ({citation}): SRM 1453 expanded uncertainty already includes 1-D guarded-hot-plate apparatus model error for metered-section heat rate under certificate conditions (lx={:.2} mm, dT=20 K, Tm={tm:.2} K, rho={rho:.2} kg/m^3)",
        lx * 1.0e3
    );
    Ok((TermValue::negligible(&r).unwrap(), r))
}

fn direct_term(
    list: &[TargetEnvelope],
    probe: &str,
    dims: Dims,
    empty_msg: &str,
) -> Result<(TermValue, String), SolveRefusal> {
    let Some(e) = list.iter().find(|e| e.target == probe) else {
        return Ok(nodata(empty_msg));
    };
    let Some(hw) = e.half_width else {
        return Err(req_refusal(format!(
            "envelope on probe `{probe}` missing numeric :half-width"
        )));
    };
    if hw.dims != dims {
        return Err(req_refusal(format!(
            "envelope on probe `{probe}` dimensions do not match probe"
        )));
    }
    Ok((
        TermValue::interval(0.0, hw.value).unwrap(),
        format!("Declared: {}", e.source),
    ))
}

fn ev_id(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        let lo = c.to_ascii_lowercase();
        if lo == '/' {
            out.push_str("-per-");
        } else if lo.is_ascii_lowercase()
            || lo.is_ascii_digit()
            || matches!(lo, '.' | '_' | ':' | '-')
        {
            out.push(lo);
        } else {
            out.push('-');
        }
    }
    if out.is_empty() { "id".into() } else { out }
}

fn assess_one(
    req: &AssemblyRequirement,
    unit: &str,
    nom: f64,
    specs: [(Uk, TermValue, String, &'static str); 8],
    src_h: ContentHash,
) -> Result<(RequirementReportItem, Vec<BudgetTermItem>, String), SolveRefusal> {
    let qoi = format!("{}.{}", req.probe, req.stat.as_str());
    let (eq, eu, ei) = (ev_id(&qoi), ev_id(unit), ev_id(&req.id));
    let (mut ev, mut terms) = (Vec::with_capacity(8), Vec::with_capacity(8));
    for (kind, tv, reason, owner) in specs {
        let (st, val) = match &tv {
            TermValue::IntervalBound { upper, .. } => ("measured", Some(*upper)),
            TermValue::Negligible { .. } => ("negligible", Some(0.0)),
            _ => ("no-data", None),
        };
        let p =
            UncertaintyArtifactRef::new(owner, src_h).map_err(|e| req_refusal(format!("{e}")))?;
        ev.push(
            EngineeringUncertaintyTerm::try_new(kind, tv, p)
                .map_err(|e| req_refusal(format!("{e}")))?,
        );
        terms.push(BudgetTermItem {
            qoi: qoi.clone(),
            kind: kind.name().into(),
            state: st.into(),
            value: val,
            reason,
            owner: owner.into(),
        });
    }
    let b = EngineeringUncertaintyBudget::try_new(&eq, &eu, ev)
        .map_err(|e| req_refusal(format!("{e}")))?;
    let rp = UncertaintyArtifactRef::new("assembly-requirement", src_h)
        .map_err(|e| req_refusal(format!("{e}")))?;
    let sr = ScalarRequirement::try_new(&ei, &eq, &eu, req.relation, req.limit.value, rp)
        .map_err(|e| req_refusal(format!("{e}")))?;
    let v = b
        .assess_requirement(nom, &sr, &[])
        .map_err(|e| req_refusal(format!("{e}")))?;
    let margin = if req.relation == RequirementRelation::AtLeast {
        nom - req.limit.value
    } else {
        req.limit.value - nom
    };
    let (outcome, unm, hr, bh) = match v {
        ComplianceVerdict::Compliant { budget, .. } => ("pass", Vec::new(), None, budget),
        ComplianceVerdict::NonCompliant { budget, .. } => ("fail", Vec::new(), None, budget),
        ComplianceVerdict::Indeterminate {
            flipping_unknowns: fu,
            budget,
            ..
        } => (
            "indeterminate",
            terms
                .iter()
                .filter(|t| t.state == "no-data")
                .map(|t| t.kind.clone())
                .collect(),
            fu.iter()
                .map(FlippingUnknown::required_magnitude)
                .reduce(f64::min),
            budget,
        ),
    };
    let item = RequirementReportItem {
        id: req.id.clone(),
        qoi,
        region: req.probe.clone(),
        effective_limit: req.limit.value,
        required_margin: 0.0,
        nominal_margin: margin,
        unit: unit.into(),
        outcome: outcome.into(),
        unmeasured_terms: unm,
        decision_headroom: hr,
    };
    Ok((item, terms, bh.to_hex()))
}

struct ExtraAcc<'a> {
    adm: &'a AdmittedAssembly,
    reqs: &'a [&'a AssemblyRequirement],
    t0: Instant,
    consumed: f64,
    dt: f64,
    rel: f64,
    mono: f64,
    json: Vec<String>,
    metrics: Vec<(i64, String, f64)>,
    /// For each requirement, what the samples of its probe missed in the step-halved run.
    missed: Vec<f64>,
}

/// How far the highest or lowest value over every step of `tr` lies beyond `p`, the same probe read at
/// its declared rate. Zero for a probe that already holds every step, and for a final value.
fn missed_between_samples(
    adm: &AdmittedAssembly,
    tr: &RunTrace,
    p: &EvaluatedProbe,
    stat: ProbeStat,
) -> Result<f64, SolveRefusal> {
    let decl = adm.draft.input().probes.iter().find(|d| d.name == p.name);
    let Some(decl) = decl.filter(|_| {
        tr.analysis == "transient" && stat != ProbeStat::Final && p.values.len() < tr.times_s.len()
    }) else {
        return Ok(0.0);
    };
    // A probe whose period is the plan's step keeps every step.
    let period_s = 1.0 / decl.sample_rate.value;
    let one = std::slice::from_ref(decl);
    let (_, _, every) = evaluate_probes(one, &adm.entity_names, tr, Some(period_s))?;
    let stats = every
        .first()
        .and_then(|all| Some((probe_stat(&all.values, stat)?, probe_stat(&p.values, stat)?)));
    stats
        .map(|(all, read)| (all - read).abs())
        .ok_or_else(|| req_refusal(format!("probe `{}` empty/non-finite", p.name)))
}

fn run_extra<B, F>(
    acc: &mut ExtraAcc<'_>,
    meta: (&str, &str, f64, f64, f64, BudgetRun),
    build: B,
    run_case: &mut F,
) -> Result<Vec<f64>, String>
where
    B: FnOnce() -> Result<LoweredSystem, String>,
    F: FnMut(&mut LoweredSystem, BudgetRun) -> Result<RunTrace, SolveRefusal>,
{
    let (kind, label, dt_s, rel, mono, run) = meta;
    let halved = matches!(run, BudgetRun::HalfStep(_));
    let (cap, mkey) = (
        acc.adm.wall_budget_s,
        format!("driver.budget.{label}.wall_s"),
    );
    let (res, steps, status, detail) =
        if cap - (acc.consumed + acc.t0.elapsed().as_secs_f64()) <= 0.0 {
            let d = format!("wall budget {cap:.3}s exhausted before {label}");
            (Err(d.clone()), 0, "budget_exceeded", d)
        } else {
            let st0 = Instant::now();
            let r = build().and_then(|mut ls| {
                let tr = run_case(&mut ls, run).map_err(|e| e.what)?;
                // The plan's step, not this run's: a step-halved run steps on every nominal time,
                // so a slower probe reads the nominal sample times there.
                let inp = acc.adm.draft.input();
                let dt = plan_step_s(&inp.time_plan);
                let (_, _, ep) = evaluate_probes(&inp.probes, &acc.adm.entity_names, &tr, dt)
                    .map_err(|e| e.what)?;
                let mut vals = Vec::with_capacity(acc.reqs.len());
                let mut missed = Vec::new();
                for rq in acc.reqs {
                    let p = ep.iter().find(|p| p.name == rq.probe);
                    let v = p.and_then(|p| probe_stat(&p.values, rq.stat));
                    vals.push(v.ok_or_else(|| "extra run missing probe".to_string())?);
                    if let Some(p) = p.filter(|_| halved) {
                        let miss = missed_between_samples(acc.adm, &tr, p, rq.stat);
                        missed.push(miss.map_err(|e| e.what)?);
                    }
                }
                Ok((tr.times_s.len().saturating_sub(1), vals, missed))
            });
            acc.metrics
                .push((9, mkey.clone(), st0.elapsed().as_secs_f64()));
            match r {
                Ok((n, vals, missed)) => {
                    if halved {
                        acc.missed = missed;
                    }
                    (Ok(vals), n, "ok", format!("{label} completed"))
                }
                Err(e) => {
                    let d = format!("{label} refused: {e}");
                    (Err(d.clone()), 0, "refused", d)
                }
            }
        };
    let (jk, jl, js_s, jd, jm) = (js(kind), js(label), js(status), js(&detail), js(&mkey));
    acc.json.push(format!("{{\"kind\":{jk},\"label\":{jl},\"dt_s\":{dt_s:.17e},\"rel_tol\":{rel:.17e},\"mono_tol\":{mono:.17e},\"steps\":{steps},\"status\":{js_s},\"detail\":{jd},\"wall_s_metric\":{jm}}}"));
    res
}

fn tight_system(
    adm: &AdmittedAssembly,
    t_rel: f64,
    t_mono: f64,
    gate: &CancelGate,
) -> Result<LoweredSystem, String> {
    let mut ls =
        super::lowering_registry_for(adm.precision, FidelitySelectionPolicy::FirstRegistered)
            .lower_scoped(&adm.draft, &adm.card_store, gate)
            .map_err(|e| format!("{e}"))?;
    let def_sc = SolveConfig::default();
    ls.system.set_config(SolveConfig {
        relative_tolerance: t_rel,
        interface_energy_tolerance: def_sc.interface_energy_tolerance * 1.0e-2,
        ..def_sc
    });
    let ms = ls.system.block_modes();
    let ok = |m: &BlockSolveMode| {
        matches!(
            m,
            BlockSolveMode::OrderedSweep
                | BlockSolveMode::LoadLineNewton
                | BlockSolveMode::MonolithicNewtonKrylov
        )
    };
    if ms.contains(&BlockSolveMode::MonolithicNewtonKrylov) && ms.iter().all(ok) {
        let mc = MonolithicConfig {
            absolute_tolerance: t_mono,
            ..MonolithicConfig::default()
        };
        ls.system
            .set_solver_policy(BlockSolverPolicy::MonolithicNewtonKrylov(mc));
    }
    Ok(ls)
}

pub(crate) type BudgetEvalOut = (
    EvaluatedQoiBudget,
    RetainedSideArtifact,
    Vec<(i64, String, f64)>,
);

#[allow(clippy::too_many_lines)]
pub(crate) fn evaluate_qoi_budgets<F>(
    adm: &AdmittedAssembly,
    reqs: &[&AssemblyRequirement],
    probes: &[EvaluatedProbe],
    rec: Option<&LoweringReceipt>,
    mode: BudgetMode,
    consumed_wall_s: f64,
    gate: &CancelGate,
    mut run_case: F,
) -> Result<BudgetEvalOut, SolveRefusal>
where
    F: FnMut(&mut LoweredSystem, BudgetRun) -> Result<RunTrace, SolveRefusal>,
{
    let mut noms = Vec::with_capacity(reqs.len());
    for r in reqs {
        let p = probes
            .iter()
            .find(|p| p.name == r.probe)
            .ok_or_else(|| req_refusal(format!("probe `{}` missing", r.probe)))?;
        if p.unit == "SI" {
            return Err(req_refusal(format!(
                "probe `{}` has no declared unit",
                p.name
            )));
        }
        let d = unit_dims(&p.unit).ok_or_else(|| {
            req_refusal(format!("probe `{}` unit `{}` unsupported", p.name, p.unit))
        })?;
        if r.limit.dims != d {
            return Err(req_refusal(format!(
                "requirement `{}` limit dimensions do not match `{}` ({})",
                r.id, p.name, p.unit
            )));
        }
        let nom = probe_stat(&p.values, r.stat)
            .ok_or_else(|| req_refusal(format!("probe `{}` empty/non-finite", p.name)))?;
        noms.push((p.unit.clone(), d, nom));
    }
    let dt = match mode {
        BudgetMode::Transient { .. } => match adm.draft.input().time_plan.step_policy {
            StepPolicy::Fixed { dt } => dt.value,
            StepPolicy::Adaptive { dt_initial, .. } => dt_initial.value,
        },
        BudgetMode::Stationary { .. } => fs_system::StationaryConfig::default().probe_dt_s,
        BudgetMode::Modal { .. } | BudgetMode::Harmonic => {
            fs_system::LinearizeConfig::default().dt_s
        }
    };
    let (d_rel, d_mono) = (
        SolveConfig::default().relative_tolerance,
        MonolithicConfig::default().absolute_tolerance,
    );
    let (t_rel, t_mono) = (d_rel * 1.0e-2, d_mono * 1.0e-1);
    let mut acc = ExtraAcc {
        adm,
        reqs,
        t0: Instant::now(),
        consumed: consumed_wall_s,
        dt,
        rel: d_rel,
        mono: d_mono,
        json: Vec::new(),
        metrics: Vec::new(),
        missed: Vec::new(),
    };
    let relower = || {
        super::lowering_registry_for(adm.precision, FidelitySelectionPolicy::FirstRegistered)
            .lower_scoped(&adm.draft, &adm.card_store, gate)
            .map_err(|e| format!("{e}"))
    };
    let prec_f64_ref = if adm.precision == BlockPrecision::F64 {
        None
    } else {
        Some(run_extra(
            &mut acc,
            (
                "precision_f64_ref",
                "precision_f64_ref",
                dt,
                d_rel,
                d_mono,
                BudgetRun::Nominal,
            ),
            || {
                super::lowering_registry_for(
                    BlockPrecision::F64,
                    FidelitySelectionPolicy::FirstRegistered,
                )
                .lower_scoped(&adm.draft, &adm.card_store, gate)
                .map_err(|e| format!("{e}"))
            },
            &mut run_case,
        ))
    };
    let next_rung_ref = {
        let reg =
            super::lowering_registry_for(adm.precision, FidelitySelectionPolicy::FirstRegistered);
        let depth = registered_ladder_depth(&reg, &adm.draft);
        let chosen_map: BTreeMap<&str, String> = match rec {
            Some(lr) => lr
                .components
                .iter()
                .map(|c| (c.part_name.as_str(), format_rung_label(&c.chosen_fidelity)))
                .collect(),
            None => adm
                .draft
                .input()
                .parts
                .iter()
                .filter_map(|p| {
                    p.fidelity
                        .rungs
                        .first()
                        .map(|r| (p.name.as_str(), format_rung_label(r)))
                })
                .collect(),
        };
        (depth > 1).then(|| {
            let mut next_desc = String::new();
            let res = run_extra(
                &mut acc,
                (
                    "next_fidelity_rung",
                    "next_fidelity_rung",
                    dt,
                    d_rel,
                    d_mono,
                    BudgetRun::Nominal,
                ),
                || {
                    let ls = super::lowering_registry_for(
                        adm.precision,
                        FidelitySelectionPolicy::LadderIndex(1),
                    )
                    .lower_scoped(&adm.draft, &adm.card_store, gate)
                    .map_err(|e| format!("{e}"))?;
                    let labels: Vec<String> = ls
                        .receipt
                        .components
                        .iter()
                        .map(|c| {
                            format!("{}={}", c.part_name, format_rung_label(&c.chosen_fidelity))
                        })
                        .collect();
                    next_desc = labels.join(", ");
                    Ok(ls)
                },
                &mut run_case,
            );
            let chosen_labels: Vec<String> = adm
                .draft
                .input()
                .parts
                .iter()
                .filter_map(|p| {
                    chosen_map
                        .get(p.name.as_str())
                        .map(|r| format!("{}={r}", p.name))
                })
                .collect();
            (chosen_labels.join(", "), next_desc, res)
        })
    };
    let all_exact_1d = matches!(mode, BudgetMode::Stationary { .. })
        && reqs
            .iter()
            .all(|r| is_exact_one_d_conductance(adm, rec, &r.probe).is_some());
    let half = if all_exact_1d {
        None
    } else {
        Some(run_extra(
            &mut acc,
            (
                "step_halving",
                "step_halving",
                dt * 0.5,
                d_rel,
                d_mono,
                BudgetRun::HalfStep(Some(dt * 0.5)),
            ),
            relower,
            &mut run_case,
        ))
    };
    let missed = std::mem::take(&mut acc.missed);
    let tight = run_extra(
        &mut acc,
        (
            "solver_tight",
            "solver_tight",
            dt,
            t_rel,
            t_mono,
            BudgetRun::TightSolver,
        ),
        || tight_system(adm, t_rel, t_mono, gate),
        &mut run_case,
    );
    let mut sweep_cards = |spread: Spread<'_>| match rec {
        None => Err("no lowering receipt for card uncertainty audit".into()),
        Some(lr) => match audit_cards(lr, &adm.card_store, &adm.joint_substitutes, spread) {
            Err(w) => Err(w),
            Ok(uc) if uc.is_empty() => Ok((
                vec![0.0; reqs.len()],
                match spread {
                    Spread::Source => "all claims declare zero half-width",
                    Spread::Product(_) => "all selected claims declare zero tolerance",
                }
                .into(),
            )),
            Ok(uc) => {
                let ns: Vec<_> = uc.iter().map(|c| c.3.clone()).collect();
                sweep_corners(
                    &mut acc,
                    match spread {
                        Spread::Source => "param_corner",
                        Spread::Product(_) => "product_corner",
                    },
                    "",
                    &ns,
                    &noms,
                    |m| lower_corner(adm, &uc, spread, m, gate),
                    &mut run_case,
                )
            }
        },
    };
    let param = sweep_cards(Spread::Source);
    let requested = &adm.envelopes.product_tolerances;
    let product = (!requested.is_empty()).then(|| sweep_cards(Spread::Product(requested)));
    let gl: Vec<_> = adm
        .envelopes
        .geometry
        .iter()
        .map(|g| format!("{}.{} ({})", g.part, GEOM_AXES[g.axis], g.source))
        .collect();
    let geom = sweep_corners(
        &mut acc,
        "geom_corner",
        "no as-built geometry tolerance declared",
        &gl,
        &noms,
        |m| lower_geom_corner(adm, m, gate),
        &mut run_case,
    );
    let bl: Vec<_> = adm
        .envelopes
        .boundary_conditions
        .iter()
        .map(|b| format!("{} ({})", b.target, b.source))
        .collect();
    let bc = sweep_corners(
        &mut acc,
        "bc_corner",
        "no boundary-condition envelope declared",
        &bl,
        &noms,
        |m| lower_bc_corner(adm, m, gate),
        &mut run_case,
    );
    let (mut req_items, mut term_items) = (
        Vec::with_capacity(reqs.len()),
        Vec::with_capacity(reqs.len() * 8),
    );
    let worst_krawczyk_ratio: Option<f64> = None;
    let mut json = format!(
        "{{\"schema\":{},\"wall_budget_s\":{:.17e},\"requirements\":[",
        js(QOI_BUDGET_SCHEMA),
        adm.wall_budget_s
    );
    let opt = |o: Option<f64>| o.map_or_else(|| "null".into(), |v| format!("{v:.17e}"));
    for (i, (r, (unit, dims, nom))) in reqs.iter().zip(&noms).enumerate() {
        let (mut ro, mut ro_owner) = match mode {
            BudgetMode::Transient { energy_defect_j } => (
                roundoff_term(&r.probe, unit, adm, rec, energy_defect_j),
                "window-ledger",
            ),
            BudgetMode::Stationary { residual_norm } => {
                let term = match residual_norm.filter(|v| v.is_finite() && *v >= 0.0) {
                    Some(res)
                        if unit == "W"
                            && is_exact_one_d_conductance(adm, rec, &r.probe).is_some() =>
                    {
                        let hw = res + 8.0 * f64::EPSILON * nom.abs();
                        (
                            TermValue::interval(0.0, hw).unwrap(),
                            format!(
                                "stationary port residual {res:.3e} W + 8*eps*|Q| roundoff floor"
                            ),
                        )
                    }
                    _ => nodata("no verified stationary roundoff conversion for this probe"),
                };
                (term, "stationary-residual")
            }
            BudgetMode::Modal { roundoff } => {
                let bound = roundoff.and_then(|(wn, hz, dz)| match r.probe.as_str() {
                    "modal.natural_rad_s" => Some(wn),
                    "modal.frequency_hz" => Some(hz),
                    "modal.damping_ratio" => dz,
                    _ => None,
                });
                let term = match bound.filter(|v| v.is_finite() && *v >= 0.0) {
                    Some(hw) => (
                        TermValue::interval(0.0, hw).unwrap(),
                        format!(
                            "eigenpair Wilkinson bound (||Ax-lx|| + 16*n*eps*||A||_F)/|y^H x| -> {hw:.3e} {unit} (Estimated)"
                        ),
                    ),
                    None => nodata("no verified eigenpair roundoff bound for this modal probe"),
                };
                (term, "modal-eigenpair")
            }
            BudgetMode::Harmonic => (
                nodata("no verified roundoff bound for harmonic analysis"),
                "linearised-analysis",
            ),
        };
        if let Some(ref_res) = &prec_f64_ref {
            let prec_lbl = adm.precision.as_str();
            let de_note = match mode {
                BudgetMode::Transient {
                    energy_defect_j: Some(de),
                } if de.is_finite() => format!("; ledger defect {de:.3e} J"),
                _ => String::new(),
            };
            match ref_res {
                Ok(v) => {
                    let diff = (nom - v[i]).abs();
                    ro = match ro.0 {
                        TermValue::IntervalBound { upper: base, .. }
                            if diff.is_finite() && (base + diff).is_finite() =>
                        {
                            (
                                TermValue::interval(0.0, base + diff).unwrap(),
                                format!(
                                    "{}; measured {prec_lbl}-vs-f64 discrepancy {diff:.3e} {unit}",
                                    ro.1
                                ),
                            )
                        }
                        _ if diff.is_finite() => {
                            ro_owner = "precision-f64-ref";
                            (
                                TermValue::interval(0.0, diff).unwrap(),
                                format!(
                                    "measured {prec_lbl}-vs-f64 discrepancy {diff:.3e} {unit}{de_note}"
                                ),
                            )
                        }
                        _ => {
                            ro_owner = "precision-f64-ref";
                            nodata(format!(
                                "{prec_lbl}-vs-f64 discrepancy is non-finite ({diff})"
                            ))
                        }
                    };
                }
                Err(w) => {
                    ro_owner = "precision-f64-ref";
                    ro = nodata(format!("{prec_lbl}-vs-f64 reference failed: {w}"));
                }
            }
        }
        let sol = match &tight {
            Ok(v) => (
                TermValue::interval(0.0, (nom - v[i]).abs()).unwrap(),
                if matches!(mode, BudgetMode::Modal { .. } | BudgetMode::Harmonic) {
                    format!(
                        "tightened linearisation/solver (fd_eps*0.1, rel->{t_rel:.0e}, Estimated)"
                    )
                } else {
                    format!("tightened solver (rel->{t_rel:.0e}, mono->{t_mono:.0e}, Estimated)")
                },
            ),
            Err(w) => nodata(w),
        };
        let (disc, disc_owner) = if matches!(mode, BudgetMode::Stationary { .. })
            && is_exact_one_d_conductance(adm, rec, &r.probe).is_some()
        {
            let msg = "no time discretisation; a single conductance is exact for 1-D steady conduction with the card's conductivity between the two faces";
            (
                (TermValue::negligible(msg).unwrap(), msg.into()),
                "stationary-exact",
            )
        } else {
            match &half {
                Some(Ok(v)) => {
                    let mut why = match mode {
                        BudgetMode::Transient { .. } => match adm.draft.input().time_plan.step_policy {
                            StepPolicy::Fixed { .. } => format!(
                                "2*|stat(dt)-stat(dt/2)| for nominal dt={dt}s assuming order p>=1 (Estimated)"
                            ),
                            StepPolicy::Adaptive { .. } =>
                                "2*|stat(nominal)-stat(refined)| after bisecting every retained adaptive interval, assuming order p>=1 (Estimated)".into(),
                        },
                        BudgetMode::Stationary { .. } => {
                            "2*|stat(probe_dt)-stat(probe_dt/2)| on stationary midpoint probe step (Estimated)".into()
                        }
                        BudgetMode::Modal { .. } | BudgetMode::Harmonic => {
                            "2*|stat(dt)-stat(dt/2)| on implicit-midpoint linearisation probe step (Estimated)".into()
                        }
                    };
                    // The highest value may lie between two readings of a slow probe.
                    let miss = missed.get(i).copied().unwrap_or_default();
                    if miss > 0.0 {
                        let _ = write!(
                            why,
                            "; plus {miss:.3e} {unit} that the run reaches between the samples of the probe"
                        );
                    }
                    let size = 2.0 * (nom - v[i]).abs() + miss;
                    (
                        (TermValue::interval(0.0, size).unwrap(), why),
                        "step-halving",
                    )
                }
                Some(Err(w)) => (nodata(w), "step-halving"),
                None => (
                    nodata("no discretisation estimate for this fidelity"),
                    "step-halving",
                ),
            }
        };
        let pick = |res: &Result<(Vec<f64>, String), String>| match res {
            Ok((v, w)) => (TermValue::interval(0.0, v[i]).unwrap(), w.clone()),
            Err(w) => nodata(w),
        };
        let (mut par, mut g, mut b) = (pick(&param), pick(&geom), pick(&bc));
        // Keep the two measured effects separately available even if one is
        // unknown. Only an explicit request changes the parameter budget.
        let mut details = String::new();
        if let Some(result) = &product {
            let delivered = pick(result);
            let line = |term: &(TermValue, String)| {
                let (state, value) = match term.0 {
                    TermValue::IntervalBound { upper, .. } => ("measured", Some(upper)),
                    _ => ("no-data", None),
                };
                let json = format!(
                    "{{\"state\":\"{state}\",\"value\":{},\"reason\":{}}}",
                    opt(value),
                    js(&term.1)
                );
                (
                    value,
                    json,
                    value.map_or_else(|| "no-data".into(), |v| format!("{v} {unit}")),
                )
            };
            let (source_width, source_json, source_text) = line(&par);
            let (tol_width, tol_json, tol_text) = line(&delivered);
            details =
                format!(",\"source_uncertainty\":{source_json},\"product_tolerance\":{tol_json}");
            let why = format!(
                "source uncertainty {source_text} ({}); product tolerance {tol_text} ({})",
                par.1, delivered.1
            );
            par = match (source_width, tol_width) {
                (Some(s), Some(t)) => {
                    let width = if s == 0.0 || t == 0.0 {
                        s + t
                    } else {
                        (Interval::point(s) + Interval::point(t)).hi()
                    };
                    match TermValue::interval(0.0, width) {
                        Ok(term) => (term, why),
                        Err(_) => nodata("combined parameter width is not finite"),
                    }
                }
                _ => nodata(why),
            };
        }
        let input = adm.draft.input();
        if matches!(mode, BudgetMode::Stationary { .. })
            && let Some((target, idx)) = is_exact_one_d_conductance(adm, rec, &r.probe)
            && input.parts.len() == 1
            && matches!(&input.parts[idx].geometry, DraftGeometrySource::Primitive(PrimitiveShape::Box { .. }))
            && let Some(ta) = held_face(adm, target, "a")
            && let Some(tb) = held_face(adm, target, "b")
            && let (TermValue::IntervalBound { upper: pv, .. }, Ok((gv, _)), Ok((bv, _))) = (&par.0, &geom, &bc)
        {
            let stretch = face_tolerance(adm, target) / (ta - tb).abs();
            if let Some((gw, bw)) = conductance_widths(*nom, *pv, gv[i], bv[i], stretch) {
                par.1 = par.1.replace(
                    "omits O(eps^2) cross-category terms",
                    "fs-ivl outward-rounded conductance enclosure; interactions charged to geometry and face inputs",
                );
                g = (
                    TermValue::interval(0.0, gw).unwrap(),
                    format!("geometry corners ({}) enclosed via fs-ivl outward-rounded conductivity factor (Enclosure)", gl.join(", ")),
                );
                b = (
                    TermValue::interval(0.0, bw).unwrap(),
                    format!("face input corners ({}) enclosed via fs-ivl outward-rounded joint conductivity*geometry factor (Enclosure)", bl.join(", ")),
                );
            } else {
                b = nodata("joint conductance scale unavailable at zero or nonfinite response");
            }
        }
        let (m, m_owner) = match adm
            .envelopes
            .model_form
            .iter()
            .find(|e| e.target == r.probe)
        {
            Some(e) if e.half_width.is_none() => (
                verify_covered_by_source(mode, adm, rec, &r.probe, &e.source)?,
                "model-form",
            ),
            Some(_) => (
                direct_term(
                    &adm.envelopes.model_form,
                    &r.probe,
                    *dims,
                    "no model-form discrepancy bound declared",
                )?,
                "model-form",
            ),
            None => match &next_rung_ref {
                Some((chosen_desc, next_desc, Ok(v))) => {
                    let diff = (nom - v[i]).abs();
                    if diff.is_finite() {
                        (
                            (
                                TermValue::interval(0.0, diff).unwrap(),
                                format!(
                                    "fidelity rung [{chosen_desc}] vs next rung up [{next_desc}]: measured discrepancy {diff:.3e} {unit}"
                                ),
                            ),
                            "fidelity-ladder",
                        )
                    } else {
                        (
                            nodata(format!(
                                "fidelity rung [{chosen_desc}] vs [{next_desc}] discrepancy is non-finite ({diff})"
                            )),
                            "fidelity-ladder",
                        )
                    }
                }
                Some((_, _, Err(w))) => (nodata(w), "fidelity-ladder"),
                None => (
                    direct_term(
                        &adm.envelopes.model_form,
                        &r.probe,
                        *dims,
                        "no model-form discrepancy bound declared",
                    )?,
                    "model-form",
                ),
            },
        };
        let s = direct_term(
            &adm.envelopes.measurement,
            &r.probe,
            *dims,
            "no sensor or measurement uncertainty declared",
        )?;
        let specs = [
            (Uk::Roundoff, ro.0, ro.1, ro_owner),
            (Uk::SolverAlgebraic, sol.0, sol.1, "solver-tight"),
            (Uk::Discretization, disc.0, disc.1, disc_owner),
            (Uk::Geometry, g.0, g.1, "geometry"),
            (Uk::Parameters, par.0, par.1, "card-store"),
            (Uk::BoundaryConditions, b.0, b.1, "boundary-conditions"),
            (Uk::ModelForm, m.0, m.1, m_owner),
            (Uk::Measurement, s.0, s.1, "measurement"),
        ];
        let (item, terms, bh) = assess_one(r, unit, *nom, specs, adm.source_hash)?;
        if i > 0 {
            json.push(',');
        }
        let rel = if r.relation == RequirementRelation::AtLeast {
            "at-least"
        } else {
            "at-most"
        };
        let unm: Vec<_> = item.unmeasured_terms.iter().map(|u| js(u)).collect();
        let tj: Vec<_> = terms.iter().map(|t| {
            let (jk, jst, jv, jr, jo) = (js(&t.kind), js(&t.state), opt(t.value), js(&t.reason), js(&t.owner));
            let extra = if t.kind == Uk::Parameters.name() { details.as_str() } else { "" };
            format!("{{\"kind\":{jk},\"state\":{jst},\"value\":{jv},\"reason\":{jr},\"owner\":{jo}{extra}}}")
        }).collect();
        let (jid, jp, jst, jq, ju, jrel, jout, jbh, jhr) = (
            js(&item.id),
            js(&r.probe),
            js(r.stat.as_str()),
            js(&item.qoi),
            js(&item.unit),
            js(rel),
            js(&item.outcome),
            js(&bh),
            opt(item.decision_headroom),
        );
        let (lim, nm, us, ts) = (
            item.effective_limit,
            item.nominal_margin,
            unm.join(","),
            tj.join(","),
        );
        let _ = write!(
            json,
            "{{\"id\":{jid},\"probe\":{jp},\"stat\":{jst},\"qoi\":{jq},\"unit\":{ju},\"relation\":{jrel},\"limit\":{lim:.17e},\"nominal\":{nom:.17e},\"nominal_margin\":{nm:.17e},\"outcome\":{jout},\"budget_hash\":{jbh},\"decision_headroom\":{jhr},\"unmeasured_terms\":[{us}],\"terms\":[{ts}]}}"
        );
        req_items.push(item);
        term_items.extend(terms);
    }
    if let Some(ratio) = worst_krawczyk_ratio {
        let _ = write!(
            json,
            "],\"krawczyk_contraction_ratio\":{ratio:.17e},\"extra_runs\":[{}]}}",
            acc.json.join(",")
        );
    } else {
        let _ = write!(json, "],\"extra_runs\":[{}]}}", acc.json.join(","));
    }
    let bytes = json.into_bytes();
    let side = RetainedSideArtifact {
        kind: QOI_BUDGET_KIND,
        artifact: hash_bytes(&bytes),
        bytes,
    };
    Ok((
        EvaluatedQoiBudget {
            requirements: req_items,
            terms: term_items,
            krawczyk_contraction_ratio: worst_krawczyk_ratio,
        },
        side,
        acc.metrics,
    ))
}

/// A parsed value as JSON text, every number as it was spelled.
fn json_text(value: &JsonValue) -> String {
    let joined = |items: Vec<String>| items.join(",");
    match value {
        JsonValue::Null => "null".into(),
        JsonValue::Bool(b) => b.to_string(),
        JsonValue::Number { raw, .. } => raw.clone(),
        JsonValue::Str(s) => js(s),
        JsonValue::Array(items) => {
            format!("[{}]", joined(items.iter().map(json_text).collect()))
        }
        JsonValue::Object(members) => {
            let member = |(k, v): &(String, JsonValue)| format!("{}:{}", js(k), json_text(v));
            format!("{{{}}}", joined(members.iter().map(member).collect()))
        }
    }
}

/// One table out of the tables of several operating cases: each requirement as it comes out in the
/// case that is worst for it, with the name of that case. A broken requirement comes before an
/// undecided one, that before a kept one; then the case with the least room after its known errors.
pub(crate) fn worst_of_cases(
    cases: &[(&str, BudgetEvalOut)],
) -> Result<BudgetEvalOut, SolveRefusal> {
    let unlike = || req_refusal("the operating cases do not assess the same requirements");
    let (_, (first, _, _)) = cases.first().ok_or_else(unlike)?;
    let tables = cases
        .iter()
        .map(|(_, (_, artifact, _))| {
            let text = std::str::from_utf8(&artifact.bytes).ok()?;
            JsonValue::parse(text).ok()
        })
        .collect::<Option<Vec<_>>>()
        .ok_or_else(|| req_refusal("the table of an operating case cannot be read"))?;
    // A row of the table of one case, which says whose it is.
    let named = |case: usize, row: &JsonValue| {
        let name = js(cases[case].0);
        format!("{{\"scenario\":{name},{}", &json_text(row)[1..])
    };
    let rows = |case: usize, key: &str| {
        let list = tables[case].get(key).and_then(JsonValue::as_array);
        list.unwrap_or_default()
    };
    let (mut requirements, mut terms, mut json_rows) = (Vec::new(), Vec::new(), Vec::new());
    for (i, asked) in first.requirements.iter().enumerate() {
        let mut worst: Option<(usize, u8, f64)> = None;
        for (case, (_, (table, _, _))) in cases.iter().enumerate() {
            let item = table
                .requirements
                .get(i)
                .filter(|item| item.id == asked.id)
                .ok_or_else(unlike)?;
            let known: f64 = own_terms(table, i).iter().filter_map(|t| t.value).sum();
            let (rank, room) = (
                match item.outcome.as_str() {
                    "fail" => 0,
                    "pass" => 2,
                    _ => 1,
                },
                item.nominal_margin - known,
            );
            if worst.is_none_or(|(_, r, left)| rank < r || (rank == r && room < left)) {
                worst = Some((case, rank, room));
            }
        }
        let (case, _, _) = worst.ok_or_else(unlike)?;
        let table = &cases[case].1.0;
        requirements.push(table.requirements[i].clone());
        terms.extend(own_terms(table, i).iter().cloned());
        json_rows.push(named(
            case,
            rows(case, "requirements").get(i).ok_or_else(unlike)?,
        ));
    }
    // Every case has its extra runs under the same labels, so each keeps its own clock.
    let (mut extra, mut metrics) = (Vec::new(), Vec::new());
    for (case, (_, (_, _, walls))) in cases.iter().enumerate() {
        let own = format!("driver.budget.case{}.", case + 1);
        extra.extend(
            rows(case, "extra_runs")
                .iter()
                .map(|run| named(case, run).replace("\"driver.budget.", &format!("\"{own}"))),
        );
        metrics.extend(
            walls
                .iter()
                .map(|(at, key, wall)| (*at, key.replacen("driver.budget.", &own, 1), *wall)),
        );
    }
    let krawczyk_contraction_ratio = cases
        .iter()
        .filter_map(|(_, (table, _, _))| table.krawczyk_contraction_ratio)
        .reduce(f64::max);
    let ratio = krawczyk_contraction_ratio.map_or_else(String::new, |ratio| {
        format!(",\"krawczyk_contraction_ratio\":{ratio:.17e}")
    });
    let wall = tables[0]
        .get("wall_budget_s")
        .map_or_else(|| "null".into(), json_text);
    let bytes = format!(
        "{{\"schema\":{},\"wall_budget_s\":{wall},\"requirements\":[{}]{ratio},\"extra_runs\":[{}]}}",
        js(QOI_BUDGET_SCHEMA),
        json_rows.join(","),
        extra.join(",")
    )
    .into_bytes();
    let side = RetainedSideArtifact {
        kind: QOI_BUDGET_KIND,
        artifact: hash_bytes(&bytes),
        bytes,
    };
    let table = EvaluatedQoiBudget {
        requirements,
        terms,
        krawczyk_contraction_ratio,
    };
    Ok((table, side, metrics))
}

/// The eight terms of requirement `i`.
fn own_terms(table: &EvaluatedQoiBudget, i: usize) -> &[BudgetTermItem] {
    table.terms.chunks(Uk::ALL.len()).nth(i).unwrap_or_default()
}

impl EvaluatedQoiBudget {
    pub(crate) fn from_json(text: &str) -> Result<Self, SolveRefusal> {
        let root =
            JsonValue::parse(text).map_err(|e| req_refusal(format!("bad budget json: {e}")))?;
        let krawczyk_contraction_ratio = root.f64_field("krawczyk_contraction_ratio");
        let (mut requirements, mut terms) = (Vec::new(), Vec::new());
        for r in root
            .get("requirements")
            .and_then(JsonValue::as_array)
            .into_iter()
            .flatten()
        {
            let qoi = r.str_field("qoi").unwrap_or("").to_string();
            for t in r
                .get("terms")
                .and_then(JsonValue::as_array)
                .into_iter()
                .flatten()
            {
                terms.push(BudgetTermItem {
                    qoi: qoi.clone(),
                    kind: t.str_field("kind").unwrap_or("").into(),
                    state: t.str_field("state").unwrap_or("no-data").into(),
                    value: t.f64_field("value"),
                    reason: t.str_field("reason").unwrap_or("").into(),
                    owner: t.str_field("owner").unwrap_or("").into(),
                });
            }
            let unm = r
                .get("unmeasured_terms")
                .and_then(JsonValue::as_array)
                .map(|a| {
                    a.iter()
                        .filter_map(|v| v.as_str().map(str::to_string))
                        .collect()
                })
                .unwrap_or_default();
            requirements.push(RequirementReportItem {
                id: r.str_field("id").unwrap_or("").into(),
                qoi,
                region: r.str_field("probe").unwrap_or("").into(),
                effective_limit: r.f64_field("limit").unwrap_or(0.0),
                required_margin: 0.0,
                nominal_margin: r.f64_field("nominal_margin").unwrap_or(0.0),
                unit: r.str_field("unit").unwrap_or("SI").into(),
                outcome: r.str_field("outcome").unwrap_or("indeterminate").into(),
                unmeasured_terms: unm,
                decision_headroom: r.f64_field("decision_headroom"),
            });
        }
        Ok(Self {
            requirements,
            terms,
            krawczyk_contraction_ratio,
        })
    }
}

pub(crate) fn attach_wall_metrics(raw: &str, metrics: &[(i64, String, f64)]) -> String {
    let mut by_key = BTreeMap::new();
    for (_, key, val) in metrics {
        if key.starts_with("driver.budget.") {
            by_key.insert(key.as_str(), *val);
        }
    }
    let mut out = raw.to_string();
    for (key, val) in by_key {
        let pat = format!("\"wall_s_metric\":{}", js(key));
        out = out.replace(&pat, &format!("{pat},\"wall_s\":{val:.17e}"));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use fs_evidence::ValidityDomain;
    use fs_matdb::{
        InterpolationPolicy, ObservationDataset, PropertyClaim, PropertyKey, Provenance,
    };
    use fs_qty::QtyAny;

    /// Three limits and two cases: the first is undecided in the second case only, the second is kept
    /// in both with less room where the nominal margin is larger, the third is broken in the first.
    #[test]
    fn each_requirement_is_answered_by_the_case_that_is_worst_for_it() {
        let case = |rows: [(&str, f64, f64); 3]| -> BudgetEvalOut {
            let row = |(at, (outcome, margin, width)): (usize, &(&str, f64, f64))| {
                let terms: Vec<_> = Uk::ALL
                    .iter()
                    .enumerate()
                    .map(|(k, kind)| {
                        let value = if k == 2 { *width } else { 0.0 };
                        format!(
                            r#"{{"kind":"{}","state":"measured","value":{value:.17e},"reason":"r","owner":"o"}}"#,
                            kind.name()
                        )
                    })
                    .collect();
                format!(
                    r#"{{"id":"q{at}","probe":"p","stat":"final","qoi":"p.final","unit":"W","relation":"at-most","limit":3.35,"nominal":{:.17e},"nominal_margin":{margin:.17e},"outcome":"{outcome}","budget_hash":"h","decision_headroom":null,"unmeasured_terms":[],"terms":[{}]}}"#,
                    3.35 - margin,
                    terms.join(",")
                )
            };
            let rows: Vec<_> = rows.iter().enumerate().map(row).collect();
            let text = format!(
                r#"{{"schema":"{QOI_BUDGET_SCHEMA}","wall_budget_s":6.0e1,"requirements":[{}],"extra_runs":[{{"kind":"solver_tight","label":"solver_tight","wall_s_metric":"driver.budget.solver_tight.wall_s"}}]}}"#,
                rows.join(",")
            );
            let bytes = text.clone().into_bytes();
            (
                EvaluatedQoiBudget::from_json(&text).unwrap(),
                RetainedSideArtifact {
                    kind: QOI_BUDGET_KIND,
                    artifact: hash_bytes(&bytes),
                    bytes,
                },
                vec![(9, "driver.budget.solver_tight.wall_s".into(), 0.5)],
            )
        };
        let warm = || {
            case([
                ("pass", 0.23, 0.15),
                ("pass", 0.10, 0.05),
                ("fail", -0.3, 0.1),
            ])
        };
        let hotter = || {
            case([
                ("indeterminate", 0.03, 0.16),
                ("pass", 0.20, 0.19),
                ("pass", 0.5, 0.1),
            ])
        };
        let said = |cases: &[(&str, BudgetEvalOut)]| {
            let (table, artifact, metrics) = worst_of_cases(cases).unwrap();
            let text = String::from_utf8(artifact.bytes.clone()).unwrap();
            assert_eq!(artifact.artifact, hash_bytes(text.as_bytes()));
            let back = EvaluatedQoiBudget::from_json(&text).unwrap();
            assert_eq!(back.terms.len(), 3 * Uk::ALL.len());
            let json = JsonValue::parse(&text).unwrap();
            let rows = json.get("requirements").unwrap().as_array().unwrap();
            let answers: Vec<_> = table
                .requirements
                .iter()
                .zip(&back.requirements)
                .zip(rows)
                .map(|((item, stored), row)| {
                    assert_eq!(item.outcome, stored.outcome);
                    assert_eq!(item.nominal_margin, stored.nominal_margin);
                    let case = row.str_field("scenario").unwrap().to_owned();
                    (case, item.outcome.clone(), item.nominal_margin)
                })
                .collect();
            let keys: Vec<_> = metrics.into_iter().map(|(_, key, _)| key).collect();
            for key in &keys {
                assert_eq!(text.matches(&js(key)).count(), 1, "{text}");
            }
            assert_eq!(keys.len(), 2);
            answers
        };
        let want = [
            ("hotter".to_owned(), "indeterminate".to_owned(), 0.03),
            ("hotter".to_owned(), "pass".to_owned(), 0.20),
            ("warm".to_owned(), "fail".to_owned(), -0.3),
        ];
        assert_eq!(said(&[("warm", warm()), ("hotter", hotter())]), want);
        assert_eq!(said(&[("hotter", hotter()), ("warm", warm())]), want);
        let mut short = hotter();
        short.0.requirements.pop();
        assert!(worst_of_cases(&[("warm", warm()), ("hotter", short)]).is_err());
    }

    #[test]
    fn surface2d_perturbation_and_wall_metric_dedup() {
        let pr = Provenance {
            source: "NIST".into(),
            license: "CC0".into(),
            artifact: Some(hash_bytes(b"nist")),
        };
        let mut cs = ClaimSet::new();
        let obs = cs
            .register_observation(ObservationDataset {
                specimen: "srm".into(),
                method: "ghp".into(),
                artifact: hash_bytes(b"srm"),
                caveats: "none".into(),
                provenance: pr.clone(),
            })
            .unwrap();
        let k = Dims([1, 1, -3, -1, 0, 0]);
        let cid = cs
            .insert_claim(PropertyClaim {
                key: PropertyKey::new("thermal_conductivity", k),
                value: PropertyValue::Surface2D {
                    axes: ["T".into(), "rho".into()],
                    axis_dims: [Dims([0, 0, 0, 1, 0, 0]), Dims([-3, 1, 0, 0, 0, 0])],
                    samples: vec![
                        ([280.0, 37.0], 0.030),
                        ([320.0, 37.0], 0.036),
                        ([320.0, 46.0], 0.038),
                    ],
                    triangles: vec![[0, 1, 2]],
                    dims: k,
                },
                validity: ValidityDomain::unconstrained()
                    .with("T", 280.0, 320.0)
                    .with("rho", 37.0, 46.0),
                uncertainty: UncertaintyModel::RelativeHalfWidth {
                    fraction: 0.015,
                    confidence: 0.95,
                },
                interpolation: InterpolationPolicy::LinearInside,
                observations: vec![obs],
                provenance: pr,
            })
            .unwrap();
        for (s, mult) in [(1.0, 1.015), (-1.0, 0.985)] {
            let p = perturb_claims(&cs, &BTreeMap::from([(cid, s)]), Spread::Source).unwrap();
            let PropertyValue::Surface2D {
                samples, triangles, ..
            } = &p.claims_ordered().next().unwrap().1.value
            else {
                panic!()
            };
            assert_eq!(triangles, &vec![[0, 1, 2]]);
            assert!(
                (samples[0].1 - 0.030 * mult).abs() < 1.0e-15
                    && (samples[2].1 - 0.038 * mult).abs() < 1.0e-15
            );
        }
        let glued = attach_wall_metrics(
            r#"{"wall_s_metric":"driver.budget.step_halving.wall_s"}"#,
            &[
                (9, "driver.budget.step_halving.wall_s".into(), 0.1),
                (9, "driver.budget.step_halving.wall_s".into(), 0.2),
            ],
        );
        assert_eq!(glued.matches("\"wall_s\":").count(), 1);
        assert!(glued.contains("2.000000000000000"));
    }

    /// The bound holds for a conductivity that the source could not have told
    /// from its straight line: a wave that repeats every 20 K.
    #[test]
    fn off_average_conductivity_covers_what_the_source_cannot_see() {
        let (slope, span, center) = (0.000115, 20.0, 297.15);
        let line = |t: f64| 0.0335439 + slope * (t - center);
        let average = |t: f64| (281.0..=313.0).contains(&t).then(|| line(t));
        let off = 0.1;
        let bound = |spread: f64, faces: (f64, f64)| {
            off_average_conductivity(average, (281.0, 313.0), span, spread, center, off, faces)
        };
        let faces = (center - 10.0 - off, center + 10.0 + off);
        let exact = bound(0.0, faces).unwrap();
        // The steepest wave under which the conductivity still never falls.
        let turn = std::f64::consts::TAU / span;
        let mut worst = 0.0_f64;
        for step in 0..40 {
            let phase = f64::from(step) * std::f64::consts::TAU / 40.0;
            let k = |t: f64| line(t) + slope / turn * (turn * t + phase).sin();
            for (face, mean) in [(faces.0, center + 0.5 * off), (faces.1, center - 0.5 * off)] {
                worst = worst.max((k(face) - line(mean)).abs());
            }
        }
        println!("bound {exact:.3e} W/m/K, worst wave {worst:.3e} W/m/K");
        assert!(worst > slope * 10.0 && worst <= exact);
        assert!(bound(0.015, faces).unwrap() > exact + 0.015 * line(center));
        // Faces more than a span beyond the measured averages have no bound.
        assert!(bound(0.0, (center - 10.0, 330.0)).is_none());
    }

    #[test]
    fn conductance_interactions_cover_both_endpoints_without_recounting() {
        let k = 0.00111 - 0.0000424 * 41.0 + 0.000115 * 297.15;
        let q = k * 0.25 * 0.25 * 20.0 / 0.01343;
        let p = q * 0.015;
        let g = k * 0.2505_f64.powi(2) * 20.0 / 0.01318 - q;
        let b = q * 0.005;
        let (geometry, face) = conductance_widths(q, p, g, b, 0.005).unwrap();
        let width = p + geometry + face + 0.005;
        let hi = (1.015 * k) * 0.2505_f64.powi(2) * 20.1 / 0.01318 + 0.005;
        let lo = (0.985 * k) * 0.2495_f64.powi(2) * 19.9 / 0.01368 - 0.005;
        assert!(q + p + g + b + 0.005 < 3.262 && hi > 3.262);
        assert!((q + width - hi).abs() < 1e-14 && q - width <= lo);
        let (fixed, zero) = conductance_widths(-q, 0.0, g, 0.0, 0.0).unwrap();
        assert!((fixed - g).abs() < 1e-14 && zero == 0.0);
        assert!(conductance_widths(0.0, p, g, b, 0.005).is_none());
        assert!(conductance_widths(q, p, g, f64::NAN, 0.005).is_none());
    }

    /// Conductivity that falls as it gets warmer, with the same error at every
    /// temperature: on the strip the faces gain, that error is a larger share
    /// of the conductivity than it is on average.
    #[test]
    fn a_constant_error_counts_on_the_temperatures_the_faces_gain() {
        // k = 100 - 0.2 (T - 300) W/(m K) within 5 W/(m K), from 300 to 700 K.
        let heat = |more: f64, from: f64, to: f64| {
            (100.0 + more) * (to - from) - 0.1 * ((to - 300.0).powi(2) - (from - 300.0).powi(2))
        };
        let (cold, warm, off) = (300.0, 700.0, 10.0);
        let q = heat(0.0, cold, warm);
        let p = heat(5.0, cold, warm) - q;
        // The cold face is exact; only the warm one, where little heat passes, may be off.
        let b = heat(0.0, cold, warm + off) - q;
        let b = b.max(q - heat(0.0, cold, warm - off));
        let g = 0.02 * q;
        let most = 1.02 * heat(5.0, cold, warm + off) - q;
        let sum = |stretch: f64| {
            let (geometry, face) = conductance_widths(q, p, g, b, stretch).unwrap();
            p + geometry + face
        };
        assert!(sum(off / (warm - cold)) >= most, "{} {most}", sum(0.025));
        // Counted as a share of the heat gained alone, it is missed.
        assert!(sum(0.0) < most, "{} {most}", sum(0.0));
    }

    #[test]
    fn long_card_gaps_stay_unknown_and_keep_the_full_report_reason() {
        let limit = fs_evidence::uncertainty::MAX_UNCERTAINTY_TEXT_BYTES;
        let prefix = "a".repeat(limit - 1);
        let reason = format!("{prefix}°C at the final pan face");
        let (term, detail) = nodata(&reason);
        assert_eq!(detail, reason);
        assert_eq!(term, TermValue::unknown(prefix).unwrap());
        for gap in ["", " \n\t", "first face\nsecond face", "\0"] {
            let (term, detail) = nodata(gap);
            assert_eq!(term, TermValue::unknown(detail).unwrap());
        }
    }

    #[test]
    fn assess_one_emits_pass_fail_and_indeterminate_via_evidence_budget() {
        let mk = |lim| AssemblyRequirement {
            id: "t_max".into(),
            analysis: None,
            probe: "hot_temp".into(),
            stat: ProbeStat::Max,
            relation: RequirementRelation::AtMost,
            limit: QtyAny::new(lim, Dims([0, 0, 0, 1, 0, 0])),
        };
        let bnd = || Uk::ALL.map(|k| (k, TermValue::interval(0.0, 0.5).unwrap(), "b".into(), "t"));
        let h = hash_bytes(b"unit-test");
        assert_eq!(
            assess_one(&mk(310.0), "K", 300.0, bnd(), h)
                .unwrap()
                .0
                .outcome,
            "pass"
        );
        assert_eq!(
            assess_one(&mk(310.0), "K", 320.0, bnd(), h)
                .unwrap()
                .0
                .outcome,
            "fail"
        );
        assert_eq!(
            assess_one(&mk(310.0), "K", 308.0, bnd(), h)
                .unwrap()
                .0
                .outcome,
            "indeterminate"
        );
        let mut nd = bnd();
        nd[4].1 = TermValue::unknown("unstated").unwrap();
        let ind = assess_one(&mk(310.0), "K", 300.0, nd, h).unwrap().0;
        assert_eq!(
            (ind.outcome.as_str(), ind.unmeasured_terms.as_slice()),
            ("indeterminate", &["parameters".to_string()][..])
        );
        assert!(ind.decision_headroom.is_some_and(|x| x > 0.0));
        // Pin unified 17-unit fs-fsim table: N and Pa requirements evaluate instead of refusing.
        assert_eq!(unit_dims("N"), Some(Dims([1, 1, -2, 0, 0, 0])));
        assert_eq!(unit_dims("Pa"), Some(Dims([-1, 1, -2, 0, 0, 0])));
        let force_req = AssemblyRequirement {
            id: "f_max".into(),
            analysis: None,
            probe: "load_force".into(),
            stat: ProbeStat::Max,
            relation: RequirementRelation::AtMost,
            limit: QtyAny::new(20.0, Dims([1, 1, -2, 0, 0, 0])),
        };
        assert_eq!(
            assess_one(&force_req, "N", 12.0, bnd(), h)
                .unwrap()
                .0
                .outcome,
            "pass"
        );
        let press_req = AssemblyRequirement {
            id: "p_max".into(),
            analysis: None,
            probe: "gas_press".into(),
            stat: ProbeStat::Max,
            relation: RequirementRelation::AtMost,
            limit: QtyAny::new(2.0e5, Dims([-1, 1, -2, 0, 0, 0])),
        };
        assert_eq!(
            assess_one(&press_req, "Pa", 2.5e5, bnd(), h)
                .unwrap()
                .0
                .outcome,
            "fail"
        );
        assert_eq!(unit_dims("rad"), Some(Dims::NONE));
        let rad_req = AssemblyRequirement {
            id: "turn_max".into(),
            analysis: None,
            probe: "turn".into(),
            stat: ProbeStat::Max,
            relation: RequirementRelation::AtMost,
            limit: QtyAny::new(9.0, Dims::NONE),
        };
        assert_eq!(
            assess_one(&rad_req, "rad", 3.7, bnd(), h)
                .unwrap()
                .0
                .outcome,
            "pass"
        );
    }

    #[test]
    fn modal_wilkinson_roundoff_bounds_simple_oscillator_and_refuses_defective_jordan_block() {
        let mk_mode = |ev: C64| {
            let wn = ev.abs();
            let wd = ev.im.abs();
            ModalMode {
                eigenvalue: ev,
                frequency_hz: wd / std::f64::consts::TAU,
                angular_frequency_rad_s: wd,
                natural_frequency_rad_s: wn,
                damping_ratio: if wn > 0.0 { -ev.re / wn } else { 0.0 },
                decay_rate_per_s: -ev.re,
            }
        };
        // Simple 2x2 undamped oscillator A = [[0, 1], [-100, 0]], eigenvalues +/- 10i.
        let a_osc = [0.0, 1.0, -100.0, 0.0];
        let modes_osc = [mk_mode(C64::new(0.0, 10.0)), mk_mode(C64::new(0.0, -10.0))];
        let (d_wn, d_hz, d_z) = modal_wilkinson_roundoff(&a_osc, 2, &modes_osc, 2)
            .expect("simple oscillator yields verified Wilkinson bound");
        assert!(d_wn > 0.0 && d_wn < 1.0e-10, "d_wn={d_wn}");
        assert!(
            (d_hz - d_wn / std::f64::consts::TAU).abs() <= 1.0e-18,
            "d_hz={d_hz}"
        );
        assert!(d_z.is_some_and(|z| z > 0.0 && z < 1.0e-11), "d_z={d_z:?}");

        // Defective 2x2 Jordan block A = [[0, 1], [0, 0]]: repeated eigenvalue 0 -> None (NO-DATA).
        let a_def = [0.0, 1.0, 0.0, 0.0];
        let modes_def = [mk_mode(C64::ZERO), mk_mode(C64::ZERO)];
        assert!(
            modal_wilkinson_roundoff(&a_def, 2, &modes_def, 2).is_none(),
            "defective Jordan block must not mint a Wilkinson bound"
        );
    }

    #[test]
    fn canonical_thermal_conductivity_name_matches_hyphen_and_underscore() {
        assert_eq!(
            fs_matdb::canonical_property_name("thermal-conductivity"),
            "thermal_conductivity"
        );
        assert_eq!(
            fs_matdb::canonical_property_name("thermal_conductivity"),
            "thermal_conductivity"
        );
        assert_ne!(
            fs_matdb::canonical_property_name("specific_heat"),
            "thermal_conductivity"
        );
    }
}
