//! Compile a local source folder and inspect a verified pack without a ledger.

use std::collections::BTreeSet;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use fs_matdb::compiler::CompiledPack;
use fs_matdb::compiler::own::compile_folder;
use fs_matdb::{
    InterpolationPolicy, ProductVariation, PropertyClaim, PropertyKey, PropertyValue,
    UncertaintyModel,
};
use fs_matdb_store::{CatalogPack, PackKind};

use crate::cli_output::{
    CommandOutput, Diagnostic, OutputMode, RESULT_SCHEMA, escape_text, exit, push_json_string,
    refusal,
};
use crate::short_form::tokens;
use crate::{beside, discover, is_operand};

pub(crate) mod find;

const USAGE: &str = "frankensim material compile <folder> <new-pack>\n\
                     frankensim material check <folder|pack|name>\n\
                     frankensim material find <property> [above <value>] [below <value>] ... [at <temperature>] [in <folder>]\n\
                     Find reads materials and catalog, beside the program and in the working directory. An example:\n\
                     frankensim material find thermal-conductivity above \"100 W/m/K\" density below \"3000 kg/m^3\" at 300K\n\
                     frankensim material cycle <request.json> <pack>  (replay a fitted magnetic cycle)\n\
                     frankensim material creep <request.json> <pack> <height> <area> <duration>\n\
                     For a measured solder hold, include units, e.g. 0.2mm 1mm^2 100s.\n\
                     frankensim material reflectance <request.json> <pack>  (feature material-optics)\n\
                     A source folder contains manifest.tsv and its tab-separated data files.\n\
                     Use a new .fsmcdpk file for a named material card. Check reads without writing.\n\
                     To use a card by name, put it in materials beside the program or in ./materials.\n\
                     Try the sample supplier sheet with this command.\n\
                     frankensim material check examples/material-discovery/supplier-alloy\n";

pub(super) fn run(arguments: &[String], mode: OutputMode) -> CommandOutput {
    match arguments {
        [flag] | [_, flag] if flag == "--help" => {
            crate::help_page("material", USAGE.to_owned(), mode)
        }
        [verb, folder, output] if verb == "compile" && is_operand(folder) && is_operand(output) => {
            compile(Path::new(folder), Some(Path::new(output)), mode)
        }
        [verb, subject] if verb == "check" && is_operand(subject) => check(subject, mode),
        [verb, words @ ..] if verb == "find" => find::run(words, mode),
        [verb, request, pack] if verb == "cycle" && is_operand(request) && is_operand(pack) => {
            cycle(Path::new(request), Path::new(pack), mode)
        }
        [verb, request, pack, height, area, duration]
            if verb == "creep" && is_operand(request) && is_operand(pack) =>
        {
            creep(
                Path::new(request),
                Path::new(pack),
                [height, area, duration],
                mode,
            )
        }
        [verb, request, pack]
            if verb == "reflectance" && is_operand(request) && is_operand(pack) =>
        {
            #[cfg(feature = "material-optics")]
            return reflectance(Path::new(request), Path::new(pack), mode);
            #[cfg(not(feature = "material-optics"))]
            refusal(
                mode,
                exit::REFUSED,
                &Diagnostic::new(
                    "material",
                    "cli-material-optics-disabled",
                    "the optical observer is disabled in this build",
                    "Build fs-cli with --features material-optics.",
                ),
                None,
            )
        }
        _ => refusal(
            mode,
            exit::USAGE,
            &Diagnostic::new(
                "material",
                "cli-material-usage",
                "`material` compiles a folder of source rows into a card, shows a card, or finds cards by their values",
                USAGE,
            ),
            None,
        ),
    }
}

/// One imposed secondary-creep hold. The physics owner selects and verifies
/// the actual rate, including the specimen, loading mode and test conditions.
fn creep(request: &Path, pack: &Path, geometry: [&str; 3], mode: OutputMode) -> CommandOutput {
    use fs_matdb_store::{DiscoveryDomain, DiscoveryTarget};
    use fs_qty::{Area, Length, Time, parse::parse_qty};
    use fs_thermal::solder_phase_creep::{
        STRAIN_RATE_DIMS, SolderCreepMode, SolderCreepStageSpec,
        integrate_measured_solder_creep_history,
    };

    let reject = |message: &str| {
        refusal(
            mode,
            exit::REFUSED,
            &Diagnostic::new(
                "material",
                "cli-material-creep",
                message,
                "Select one measured shear or tensile rate at a single supported state. Include height, area and duration with units.",
            ),
            None,
        )
    };
    let [Ok(height), Ok(area), Ok(duration)] = geometry.map(parse_qty) else {
        return reject("expected quantities such as 0.2mm 1mm^2 100s");
    };
    if (height.dims, area.dims, duration.dims) != (Length::DIMS, Area::DIMS, Time::DIMS) {
        return reject("expected length, area and time, in that order");
    }
    let (q, paths) = match discover::inputs(request, vec![pack.to_owned()]) {
        Ok(inputs) => inputs,
        Err(e) => return discover::failure(mode, e),
    };
    let ([path], DiscoveryDomain::LocalState(query), [key], []) = (
        paths.as_slice(),
        q.domain,
        q.properties.as_slice(),
        q.models.as_slice(),
    ) else {
        return reject("expected one pack, one local state and one rate");
    };
    let Some(loading) = [SolderCreepMode::Shear, SolderCreepMode::Tensile]
        .into_iter()
        .find(|m| key == &PropertyKey::new(m.rate_property_name(), STRAIN_RATE_DIMS))
    else {
        return reject("the request must select a secondary creep strain rate in inverse time");
    };
    let (Some(&temperature_k), Some(&stress_pa)) = (
        query.axes().get("temperature"),
        query.axes().get(loading.stress_axis_name()),
    ) else {
        return reject("missing temperature or the stress for this loading mode");
    };
    let catalog = match discover::read_pack(path) {
        Ok(pack) => pack,
        Err(e) => return discover::failure(mode, e),
    };
    let source = match (&catalog, q.target) {
        (CatalogPack::Properties(p), DiscoveryTarget::Properties) => p,
        (CatalogPack::MaterialCard(p), DiscoveryTarget::Materials) => p.claims_pack(),
        _ => return reject("wrong pack family for the discovery target"),
    };
    let stage = SolderCreepStageSpec {
        stage_name: "hold".into(),
        mode: loading,
        query,
        temperature_k,
        stress_pa,
        duration_s: duration.value,
    };
    let history = match crate::system_command::with_cx(|cx| {
        integrate_measured_solder_creep_history(
            source,
            height.value,
            area.value,
            &[stage],
            q.selection,
            cx,
        )
    }) {
        Ok(history) => history,
        Err(e) => return reject(&e.to_string()),
    };
    let s = &history.stages[0];
    let mut out = String::new();
    if mode == OutputMode::Json {
        out.push_str(r#"{"schema":"frankensim.material-creep.v1","command":"material","status":"ok","pack_id":"#);
        push_json_string(&mut out, catalog.pack_id());
        let _ = writeln!(
            out,
            concat!(
                r#","pack_hash":"{}","property":"{}","temperature_k":{},"stress_pa":{},"rate_per_s":{},"#,
                r#""height_m":{},"area_m2":{},"duration_s":{},"strain":{},"displacement_m":{},"#,
                r#""dissipation_j":{},"receipt":"{}","history":"{}"}}"#
            ),
            catalog.content_hash().to_hex(),
            loading.rate_property_name(),
            temperature_k,
            stress_pa,
            s.creep_rate_1_s,
            height.value,
            area.value,
            duration.value,
            s.delta_creep_strain,
            history.total_creep_displacement_m,
            s.delta_dissipation_j,
            s.receipt_hash.to_hex(),
            history.history_identity.to_hex()
        );
    } else {
        let _ = writeln!(
            out,
            "{} · {loading:?} at {temperature_k} K, {stress_pa} Pa for {} s\nSecondary strain {}, displacement {} m, dissipated work {} J",
            escape_text(catalog.pack_id()),
            duration.value,
            s.delta_creep_strain,
            history.total_creep_displacement_m,
            s.delta_dissipation_j
        );
    }
    CommandOutput {
        exit_code: exit::SUCCESS,
        stdout: out,
        stderr: String::new(),
    }
}

/// Replay one recorded major loop, starting at positive saturation. The
/// positive ramp prepares the memory and is outside the measured period.
fn cycle(request: &Path, pack: &Path, mode: OutputMode) -> CommandOutput {
    use fs_matdb::{QueryPoint, SelectionPolicy};
    use fs_matdb_store::{DiscoveryDomain, DiscoveryTarget};
    use fs_material::field_storage::{
        MAGNETIC_PERMEABILITY_DIMS,
        hysteresis::{HysteresisBranch, ScalarHysteresis},
        permanent::{FIELD_STRENGTH_DIMS, FLUX_DENSITY_DIMS},
    };
    use fs_qty::{Dims, Frequency, QuantitySpec};

    const INDEX: &str = "magnetic-cycle-index";
    const FIT: &str = "source-three-branch-fit";
    const SCOPE: &str = "Effective three-branch fit to the recorded B samples. Compare against total measured loss once. No separate eddy, excess or off-condition prediction.";
    let reject = |detail: &str| {
        refusal(
            mode,
            exit::REFUSED,
            &Diagnostic::new(
                "material",
                "cli-material-cycle",
                detail,
                "Select one recorded field cycle and its fitted state. Try the 50PN-470 request at 60 Hz and 0.6 T.",
            ),
            None,
        )
    };
    let (q, paths) = match discover::inputs(request, vec![pack.to_owned()]) {
        Ok(inputs) => inputs,
        Err(e) => return discover::failure(mode, e),
    };
    let ([path], DiscoveryDomain::LocalState(point)) = (paths.as_slice(), &q.domain) else {
        return reject("expected one pack and a local state");
    };
    let catalog = match discover::read_pack(path) {
        Ok(pack) => pack,
        Err(e) => return discover::failure(mode, e),
    };
    let source = match (&catalog, q.target) {
        (CatalogPack::Properties(p), DiscoveryTarget::Properties) => p,
        (CatalogPack::MaterialCard(p), DiscoveryTarget::Materials) => p.claims_pack(),
        _ => return reject("wrong pack family for the discovery target"),
    };
    let claims = source.claims();
    let read = |key: &PropertyKey, at: &QueryPoint| {
        let answer = claims.query_typed(key, at, q.selection).ok()?;
        let c = claims.claim(answer.receipt.selected)?;
        at.axes()
            .keys()
            .all(|a| c.declares_axis(a))
            .then_some((c, answer.evidence.value.value))
    };
    let loss = PropertyKey::new("volumetric-core-loss", Dims([-1, 1, -3, 0, 0, 0]));
    if q.selection != SelectionPolicy::SingleClaimOnly
        || !q.models.is_empty()
        || !q.properties.contains(&loss)
        || q.properties.iter().any(|p| read(p, point).is_none())
        || point.axis_quantities().get("frequency")
            != Some(&QuantitySpec::dimensional(Frequency::DIMS))
    {
        return reject(
            "expected unambiguous supported properties including volumetric core loss and a frequency",
        );
    }
    let data = || {
        let hz = *point.axes().get("frequency")?;
        let (reference, measured) = read(&loss, point)?;
        let (peak, limit) = read(
            &PropertyKey::new("cycle-field-maximum", FIELD_STRENGTH_DIMS),
            point,
        )?;
        let indexed = point
            .clone()
            .with_quantity(INDEX, QuantitySpec::dimensional(Dims::NONE), 0.0)
            .ok()?;
        let curve = |name: &str, dims| {
            let (c, _) = read(&PropertyKey::new(name, dims), &indexed)?;
            let PropertyValue::Curve {
                abscissa, knots, ..
            } = &c.value
            else {
                return None;
            };
            (abscissa == INDEX
                && c.interpolation == InterpolationPolicy::TabulatedOnly
                && c.validity.bound(INDEX) == Some((0.0, knots.last()?.0)))
            .then_some((c, knots))
        };
        let (h_claim, h) = curve("cycle-field-strength", FIELD_STRENGTH_DIMS)?;
        let (b_claim, b) = curve("cycle-flux-density", FLUX_DENSITY_DIMS)?;
        if !(hz > 0.0 && measured > 0.0 && limit > 0.0 && (3..=4096).contains(&h.len()))
            || h.len() != b.len()
            || h_claim.validity != b_claim.validity
            || h_claim.observations.is_empty()
            || h_claim.observations != b_claim.observations
            || h_claim.provenance != b_claim.provenance
            || !h_claim
                .observations
                .iter()
                .any(|id| peak.observations.contains(id) && reference.observations.contains(id))
            || h[0].1 != limit
            || h.last()?.1 != limit
            || b[0].1 != b.last()?.1
            || !h.iter().zip(b).all(|(a, b)| a.0 == b.0)
        {
            return None;
        }
        let fit = point
            .clone()
            .with_quantity(FIT, QuantitySpec::dimensional(Dims::NONE), 1.0)
            .ok()?;
        let mu = |key: &str| {
            let (c, slope) = read(&PropertyKey::new(key, MAGNETIC_PERMEABILITY_DIMS), &fit)?;
            (matches!(c.value, PropertyValue::Scalar { .. })
                && h_claim
                    .observations
                    .iter()
                    .all(|id| c.observations.contains(id)))
            .then_some(slope)
        };
        let mut branches = Vec::new();
        for (i, name) in ["quarter", "half", "three-quarter"].iter().enumerate() {
            let slope = mu(&format!("fitted-{name}-field-susceptibility"))?;
            let pin = (i + 1) as f64 * limit / 4.0;
            branches.push(HysteresisBranch {
                susceptibility_h_m: slope,
                pinning_field_a_m: pin,
                saturation_polarization_t: slope * (limit - pin),
            });
        }
        let law =
            ScalarHysteresis::new(mu("fitted-background-permeability")?, limit, branches).ok()?;
        Some((law, h, b, hz, measured))
    };
    let Some((law, h, b, hz, measured)) = data() else {
        return reject(
            "no matching paired major loop, measured loss and three-branch fit at these conditions",
        );
    };
    let replay = crate::system_command::with_cx(|cx| {
        let mut state = law.initial_state();
        let (mut heat, mut work, mut err2) = (0.0, 0.0, 0.0);
        let mut rows = Vec::with_capacity(h.len());
        let mut returning = false;
        for (i, (&(index, field), &(_, observed))) in h.iter().zip(b).enumerate() {
            if i % 32 == 0 {
                cx.checkpoint().map_err(|_| "cycle cancelled")?;
            }
            let step = law
                .candidate_field(&state, field)
                .map_err(|_| "field outside fitted domain")?;
            if i > 0 {
                if field > state.field_a_m() && !returning {
                    if state.field_a_m() >= 0.0 {
                        return Err("missing negative reversal");
                    }
                    returning = true;
                } else if returning && field < state.field_a_m() {
                    return Err("expected a single reversal");
                }
                heat += step.irreversible_heat_j_m3;
                work += step.magnetic_work_j_m3;
            }
            state = step.state;
            let predicted = state.flux_density_t();
            if i + 1 < h.len() {
                err2 += (predicted - observed).powi(2);
            }
            rows.push([index, field, observed, predicted]);
        }
        let rmse = (err2 / (h.len() - 1) as f64).sqrt();
        let fitted = hz * heat;
        if !returning || ![heat, work, fitted, rmse].iter().all(|v| v.is_finite()) {
            return Err("incomplete or nonfinite magnetic cycle");
        }
        Ok((rows, heat, work, fitted, rmse))
    });
    let (rows, heat, work, fitted, rmse) = match replay {
        Ok(values) => values,
        Err(e) => return reject(e),
    };
    let mut out = String::new();
    if mode == OutputMode::Json {
        out.push_str(r#"{"schema":"frankensim.material-cycle.v1","command":"material","status":"ok","pack_id":"#);
        push_json_string(&mut out, catalog.pack_id());
        let hash = catalog.content_hash().to_hex();
        let _ = write!(
            out,
            r#","pack_hash":"{hash}","frequency_hz":{hz},"heat_j_m3":{heat},"work_j_m3":{work}"#
        );
        let _ = write!(
            out,
            r#","fitted_w_m3":{fitted},"measured_w_m3":{measured},"rmse_t":{rmse}"#
        );
        out.push_str(r#","columns":["index","field_a_m","measured_t","fitted_t"]"#);
        let _ = writeln!(out, r#","samples":{rows:?},"scope":"{SCOPE}"}}"#);
    } else {
        let _ = writeln!(
            out,
            "{} · {hz} Hz · {heat} J/m³ per cycle\nFitted {fitted} W/m³, measured {measured} W/m³, B RMS error {rmse} T\n{SCOPE}",
            escape_text(catalog.pack_id())
        );
    }
    CommandOutput {
        exit_code: exit::SUCCESS,
        stdout: out,
        stderr: String::new(),
    }
}

/// Observe only a complete, single-state conductor spectrum. Discovery stays
/// a coverage query and the renderer owns all optical calculations.
#[cfg(feature = "material-optics")]
fn reflectance(request: &Path, pack: &Path, mode: OutputMode) -> CommandOutput {
    use fs_matdb_store::{DiscoveryDomain, DiscoveryStatus, DiscoveryTarget};
    use fs_material::state_point::{
        VISIBLE_COMPLEX_IOR_ETA_PROPERTIES as ETA, VISIBLE_COMPLEX_IOR_K_PROPERTIES as K,
        VISIBLE_COMPLEX_IOR_WAVELENGTHS_NM as NM,
    };
    use fs_qty::{Dims, semantic::QuantitySpec};
    use fs_render::conductor::fresnel_conductor;

    const ANGLES: [u8; 9] = [0, 15, 30, 45, 60, 75, 80, 85, 90];
    const SCOPE: &str = "Smooth opaque half-space, unpolarized light, incident index 1. No backing, roughness, oxidation or film interference.";
    let reject = |message: &str| {
        refusal(
            mode,
            exit::REFUSED,
            &Diagnostic::new(
                "material",
                "cli-material-reflectance",
                message,
                "Check all nine dimensionless n,k pairs with discover at one local state in one pack.",
            ),
            None,
        )
    };
    let (q, paths) = match discover::inputs(request, vec![pack.to_owned()]) {
        Ok(inputs) => inputs,
        Err(e) => return discover::failure(mode, e),
    };
    if paths.len() != 1
        || !matches!(q.domain, DiscoveryDomain::LocalState(_))
        || matches!(q.target, DiscoveryTarget::Interfaces { .. })
        || !q.models.is_empty()
        || q.properties.len() != 2 * NM.len()
    {
        return reject("expected one local optical state and eighteen properties");
    }
    let (report, _) = match discover::execute(&q, &paths, &fs_material::graph::LawRegistry::new()) {
        Ok(result) => result,
        Err(e) => return discover::failure(mode, e),
    };
    let [candidate] = report.candidates.as_slice() else {
        return reject("the request did not select one pack");
    };
    if candidate.status != DiscoveryStatus::Complete {
        return reject("the pack does not support every requested optical condition");
    }
    let sample = |name: &str| {
        let key = PropertyKey::with_quantity(name, QuantitySpec::dimensional(Dims::NONE));
        let support = candidate
            .properties
            .iter()
            .find(|p| p.property == key)?
            .support
            .as_ref()
            .ok()?;
        Some((
            support.lower.evidence.value.value,
            support.lower.receipt.selected.0.to_hex(),
        ))
    };
    let mut out = String::new();
    let pack = &candidate.pack;
    if mode == OutputMode::Json {
        out.push_str(r#"{"schema":"frankensim.material-reflectance.v1","command":"material","status":"ok","pack_id":"#);
        push_json_string(&mut out, &pack.pack_id);
        let _ = write!(
            out,
            r#","pack_hash":"{}","incident_index":1,"angles_deg":{ANGLES:?},"scope":"#,
            pack.content_hash
        );
        push_json_string(&mut out, SCOPE);
        out.push_str(",\"samples\":[");
    } else {
        let _ = writeln!(
            out,
            "{} {}\n{SCOPE}\nWavelength (nm), n, k, reflectance at {ANGLES:?} degrees from normal",
            escape_text(&pack.pack_id),
            pack.content_hash
        );
    }
    for (i, nm) in NM.into_iter().enumerate() {
        let (Some((n, n_id)), Some((k, k_id))) = (sample(ETA[i]), sample(K[i])) else {
            return reject("missing a dimensionless refractive index or extinction coefficient");
        };
        let mut values = [0.; ANGLES.len()];
        for (r, angle) in values.iter_mut().zip(ANGLES) {
            let mu = if angle == 90 {
                0.
            } else {
                f64::from(angle).to_radians().cos()
            };
            let Ok(value) = fresnel_conductor(1., n, k, mu) else {
                return reject("the supplied optical constants are outside the renderer domain");
            };
            *r = value;
        }
        if mode == OutputMode::Json {
            if i > 0 {
                out.push(',');
            }
            let _ = write!(
                out,
                r#"{{"wavelength_nm":{nm},"n":{n},"k":{k},"n_claim":"{n_id}","k_claim":"{k_id}","reflectance":{values:?}}}"#
            );
        } else {
            let _ = writeln!(out, "{nm} {n} {k} {values:?}");
        }
    }
    if mode == OutputMode::Json {
        out.push_str("]}\n");
    }
    CommandOutput {
        exit_code: exit::SUCCESS,
        stdout: out,
        stderr: String::new(),
    }
}

fn compile(folder: &Path, output: Option<&Path>, mode: OutputMode) -> CommandOutput {
    match compile_folder(folder, output) {
        Ok(pack) => {
            let artifact = match pack {
                CompiledPack::Material(p) => CatalogPack::Properties(p),
                CompiledPack::MaterialCard(p) => CatalogPack::MaterialCard(p),
                CompiledPack::Interface(p) => CatalogPack::Interface(p),
                CompiledPack::Model(p) => CatalogPack::Model(p),
                CompiledPack::Species(p) => CatalogPack::Species(p),
            };
            show(&artifact, output.unwrap_or(folder), mode)
        }
        Err(mistake) => {
            let at = mistake
                .line
                .map(|line| format!(":{line}"))
                .unwrap_or_default();
            let place = format!("{}{at}", mistake.file.display());
            let message = format!("{place}: {}", mistake.what);
            let diagnostic =
                Diagnostic::new("material", mistake.code, message, mistake.fix).with_subject(place);
            refusal(mode, exit::REFUSED, &diagnostic, None)
        }
    }
}

fn check(subject: &str, mode: OutputMode) -> CommandOutput {
    let given = Path::new(subject);
    if given.is_dir() {
        return compile(given, None, mode);
    }
    if !may_be_name(given) {
        return match discover::read_pack(given) {
            Ok(pack) => show(&pack, given, mode),
            Err((status, _, detail)) => refusal(
                mode,
                status,
                &Diagnostic::new("material", "cli-material-read", detail, USAGE),
                None,
            ),
        };
    }
    let mut fix =
        "give a pack path, a full material state or the hash of one installed card".to_owned();
    let mut found = installed(subject, None);
    if matches!(found, Err((_, "cli-card-name-unknown", _))) {
        // `material find` prints the file names of the catalog. A whole one opens its card, a part gets the names it fits.
        let words = tokens(subject);
        let near = beside::catalog_called(|name| {
            let has = tokens(name);
            !words.is_empty() && words.iter().all(|word| has.contains(word))
        });
        if let Some((_, path)) = near.iter().find(|(name, _)| tokens(name) == words) {
            found = discover::read_pack(path)
                .map(|pack| (path.clone(), pack))
                .map_err(|(status, _, detail)| (status, "cli-material-read", detail));
        } else if !near.is_empty() {
            let names: BTreeSet<_> = near.iter().map(|(name, _)| format!("`{name}`")).collect();
            let names = find::named(&Vec::from_iter(names));
            fix = format!("the catalog has {names}: write the whole name of the one you mean");
        }
    }
    match found {
        Ok((path, pack)) => show(&pack, &path, mode),
        Err((status, code, message)) => refusal(
            mode,
            status,
            &Diagnostic::new("material", code, message, fix),
            None,
        ),
    }
}

// An explicit path takes precedence, including dangling links and unreadable files.
fn may_be_name(path: &Path) -> bool {
    !path.is_absolute()
        && matches!(path.symlink_metadata(), Err(e) if e.kind() == std::io::ErrorKind::NotFound)
}

/// Keep the caller's file diagnostic for unknown operands.
pub(super) fn by_name(
    path: &Path,
    kind: Option<PackKind>,
) -> Result<Option<(PathBuf, CatalogPack)>, (u8, &'static str, String)> {
    if !may_be_name(path) {
        return Ok(None);
    }
    let Some(name) = path.to_str() else {
        return Ok(None);
    };
    match installed(name, kind) {
        Err((_, "cli-card-name-unknown", _)) => Ok(None),
        answer => answer.map(Some),
    }
}

/// Resolve a name once. Identical copies have one answer. Distinct cards
/// with the same name must leave the choice to the reader.
pub(super) fn installed(
    subject: &str,
    kind: Option<PackKind>,
) -> Result<(PathBuf, CatalogPack), (u8, &'static str, String)> {
    let mut seen = BTreeSet::new();
    let mut choices = Vec::new();
    let mut first = None;
    let mut wrong_family = None;
    for path in beside::installed_packs() {
        let by_file = path.file_stem().and_then(|s| s.to_str()) == Some(subject)
            || path.file_name().and_then(|s| s.to_str()) == Some(subject);
        let pack = match discover::read_pack(&path) {
            Ok(pack) => pack,
            Err((status, _, detail)) if by_file => {
                return Err((status, "cli-material-read", detail));
            }
            Err(_) => continue,
        };
        if let Some(expected) = kind
            && pack.kind() != expected
        {
            // A second pack can share the stem. Keep looking, but don't treat
            // a mismatched file as permission to use an embedded default.
            if by_file {
                wrong_family.get_or_insert((path, pack.kind(), expected));
            }
            continue;
        }
        let by_id = pack.pack_id() == subject
            || pack.content_hash().to_hex() == subject
            || (matches!(&pack, CatalogPack::Model(_))
                && pack.pack_id().strip_prefix("kitchen-food-") == Some(subject));
        let (label, identity) = match &pack {
            CatalogPack::MaterialCard(p) => (p.card().id().to_string(), p.card().content_hash()),
            CatalogPack::Interface(p) => {
                let card = p.card();
                let label = format!(
                    "{} | {} | {}",
                    card.surface_a().material,
                    card.surface_b().material,
                    card.medium()
                );
                (label, card.content_hash())
            }
            _ => (pack.pack_id().to_owned(), pack.content_hash()),
        };
        let by_state = label == subject
            || label
                .strip_prefix(subject)
                .is_some_and(|tail| tail.starts_with('/'))
            || identity.to_hex() == subject;
        if (by_file || by_id || by_state) && seen.insert(pack.content_hash()) {
            choices.push(format!(
                "{label} ({}, {})",
                path.display(),
                pack.content_hash()
            ));
            first.get_or_insert((path, pack));
        }
    }
    let (code, message) = match (first, wrong_family) {
        (None, Some((path, found, expected))) => (
            "cli-card-kind-mismatch",
            format!(
                "wrong pack type in {} for {subject:?}. Expected {}, found {}",
                path.display(),
                expected.as_str(),
                found.as_str()
            ),
        ),
        (None, None) => (
            "cli-card-name-unknown",
            format!("no installed pack matches {subject:?}"),
        ),
        (Some(found), _) if choices.len() == 1 => return Ok(found),
        (Some(_), _) => (
            "cli-card-name-ambiguous",
            format!("{subject:?} matches {}", choices.join(", ")),
        ),
    };
    Err((exit::INPUT, code, message))
}

/// An unknown name can still be a raw or embedded food. A bad or ambiguous
/// installed pack must not silently change the food used by the calculation.
pub(super) fn lookup_food(name: &str) -> Result<Option<crate::kitchen_food::FoodCard>, String> {
    match installed(name, Some(PackKind::Model)) {
        Ok((_, CatalogPack::Model(pack))) => {
            crate::kitchen_food::FoodCard::from_pack(name, &pack).map(Some)
        }
        Ok(_) => Err(format!("{name} is not a model pack")),
        Err((_, "cli-card-name-unknown", _)) => Ok(None),
        Err((_, _, message)) => Err(message),
    }
}

/// One property as a reader wants it: its value, unit, spread, conditions and
/// source, all in SI units.
struct Row<'a> {
    claim: &'a PropertyClaim,
    property: String,
    value: String,
    unit: String,
    uncertainty: String,
    variation: ProductVariation,
    conditions: String,
    source: String,
}

impl<'a> Row<'a> {
    fn new(claim: &'a PropertyClaim, variation: ProductVariation) -> Self {
        let value = match &claim.value {
            PropertyValue::Scalar { value, .. } => format!("{value}"),
            PropertyValue::Curve {
                abscissa, knots, ..
            } => {
                let (low, high) = span(knots.iter().map(|knot| knot.1));
                format!(
                    "{low} to {high}, a curve of {} points over {abscissa}",
                    knots.len()
                )
            }
            PropertyValue::Surface2D { axes, samples, .. } => {
                let (low, high) = span(samples.iter().map(|sample| sample.1));
                let [first, second] = axes;
                format!(
                    "{low} to {high}, {} points over {first} and {second}",
                    samples.len()
                )
            }
        };
        let bounds = claim.validity.bounds().iter();
        let conditions: Vec<String> = bounds
            .map(|(axis, (low, high))| {
                if low == high {
                    format!("{axis} = {low}")
                } else {
                    format!("{axis} {low} to {high}")
                }
            })
            .collect();
        Self {
            claim,
            property: claim.key.name().to_owned(),
            value,
            unit: claim.value.dims().unit_string(),
            uncertainty: source_uncertainty(&claim.uncertainty),
            variation,
            conditions: if conditions.is_empty() {
                "none stated".to_owned()
            } else {
                conditions.join(", ")
            },
            source: claim.provenance.source.clone(),
        }
    }

    // Preserve the source coordinates. A summary cannot distinguish a
    // tabulated series from a value that may be queried between samples.
    fn push_curve(&self, out: &mut String) {
        let PropertyValue::Curve {
            abscissa,
            abscissa_dims,
            knots,
            ..
        } = &self.claim.value
        else {
            return;
        };
        out.push_str(",\"curve\":{\"axis\":");
        push_json_string(out, abscissa);
        out.push_str(",\"axis_unit\":");
        push_json_string(out, &abscissa_dims.unit_string());
        out.push_str(",\"interpolation\":");
        push_json_string(
            out,
            match self.claim.interpolation {
                InterpolationPolicy::TabulatedOnly => "tabulated",
                InterpolationPolicy::LinearInside => "linear",
                InterpolationPolicy::ConstantWithinValidity => "constant",
            },
        );
        out.push_str(",\"points_si\":[");
        for (i, (x, y)) in knots.iter().enumerate() {
            if i != 0 {
                out.push(',');
            }
            let _ = write!(out, "[{x:?},{y:?}]");
        }
        out.push_str("]}");
    }

    // Offer only keys that discovery v1 can express without dropping a test
    // protocol or tensor component. Never infer units for legacy coordinates.
    fn lookup(&self) -> Option<String> {
        let c = self.claim;
        if c.key != PropertyKey::with_quantity(c.key.name(), c.key.quantity()) {
            return None;
        }
        let kind = discover::quantity_name(c.key.quantity())?;
        let mut out = format!(r#"{{"kind":"{kind}","axes":["#);
        for (i, (name, (lo, hi))) in c.validity.bounds().iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            out.push_str(r#"{"name":"#);
            push_json_string(&mut out, name);
            let kind = if let Some(q) = c.validity.axis_quantities().get(name) {
                out.push_str(r#","unit":"#);
                push_json_string(&mut out, &q.dims().unit_string());
                discover::quantity_name(*q)?
            } else {
                "legacy"
            };
            // Independent minimum coordinates need not form a measured pair.
            if let PropertyValue::Surface2D { axes, samples, .. } = &c.value
                && let Some(j) = axes.iter().position(|a| a == name)
            {
                let _ = write!(out, r#","sample_si":{:?}"#, samples.first()?.0[j]);
            }
            let _ = write!(
                out,
                r#","kind":"{kind}","lower_si":{lo:?},"upper_si":{hi:?}}}"#
            );
        }
        out.push_str("]}");
        Some(out)
    }

    fn fields(&self) -> [(&'static str, &str); 6] {
        [
            ("property", &self.property),
            ("value", &self.value),
            ("unit", &self.unit),
            ("uncertainty", &self.uncertainty),
            ("conditions", &self.conditions),
            ("source", &self.source),
        ]
    }
}

pub(super) fn source_uncertainty(model: &UncertaintyModel) -> String {
    match *model {
        UncertaintyModel::Unstated => "not stated".into(),
        UncertaintyModel::HalfWidth {
            half_width,
            confidence,
        } => format!("+-{half_width} at {} % confidence", 100.0 * confidence),
        UncertaintyModel::RelativeHalfWidth {
            fraction,
            confidence,
        } => format!(
            "+-{} % at {} % confidence",
            100.0 * fraction,
            100.0 * confidence
        ),
        UncertaintyModel::Range {
            half_width,
            relative: false,
        } => format!("+-{half_width} no confidence level given"),
        UncertaintyModel::Range {
            half_width,
            relative: true,
        } => format!("+-{} % no confidence level given", 100.0 * half_width),
    }
}

fn batch_scope(multiple: bool) -> &'static str {
    if multiple {
        "several-batches"
    } else {
        "one-batch"
    }
}

pub(super) fn product_text(v: ProductVariation) -> String {
    let mut parts = Vec::new();
    if let Some(t) = v.tolerance {
        parts.push(format!("tolerance +-{t}"));
    }
    if let Some(sd) = v.deviation {
        parts.push(format!(
            "standard deviation {} ({} specimens, {})",
            sd.standard_deviation,
            sd.specimens,
            batch_scope(sd.multiple_batches)
        ));
    }
    if let Some(min) = v.minimum {
        parts.push(format!("minimum {min}"));
    }
    if let Some(max) = v.maximum {
        parts.push(format!("maximum {max}"));
    }
    if parts.is_empty() {
        "not stated".into()
    } else {
        parts.join(", ")
    }
}

pub(super) fn product_json(v: ProductVariation) -> String {
    if v == ProductVariation::default() {
        return "null".into();
    }
    let number = |x: Option<f64>| x.map_or_else(|| "null".to_owned(), |n| n.to_string());
    format!(
        concat!(
            "{{\"tolerance_si\":{},\"minimum_si\":{},\"maximum_si\":{},",
            "\"standard_deviation_si\":{},\"specimens\":{},\"batch_scope\":{}}}"
        ),
        number(v.tolerance),
        number(v.minimum),
        number(v.maximum),
        number(v.deviation.map(|d| d.standard_deviation)),
        v.deviation
            .map_or_else(|| "null".into(), |d| d.specimens.to_string()),
        v.deviation.map_or_else(
            || "null".into(),
            |d| format!("\"{}\"", batch_scope(d.multiple_batches))
        ),
    )
}

fn span(values: impl Iterator<Item = f64>) -> (f64, f64) {
    values.fold((f64::INFINITY, f64::NEG_INFINITY), |(low, high), value| {
        (low.min(value), high.max(value))
    })
}

fn show(pack: &CatalogPack, path: &Path, mode: OutputMode) -> CommandOutput {
    let mut head = vec![
        ("file", path.to_string_lossy().into_owned()),
        ("family", pack.kind().as_str().to_owned()),
        ("pack_id", pack.pack_id().to_owned()),
        ("pack_hash", pack.content_hash().to_hex()),
    ];
    if let CatalogPack::MaterialCard(card) = pack {
        head.extend([
            ("material", card.card().id().chemistry.clone()),
            ("state", card.card().id().to_string()),
            ("card", card.card().content_hash().to_hex()),
        ]);
    } else if let CatalogPack::Interface(interface) = pack {
        let card = interface.card();
        let context = card.context();
        head.extend([
            ("card", card.content_hash().to_hex()),
            ("surface_a", card.surface_a().material.to_string()),
            ("surface_b", card.surface_b().material.to_string()),
            ("texture_a", card.surface_a().texture_frame.clone()),
            ("texture_b", card.surface_b().texture_frame.clone()),
            ("medium", context.medium.clone()),
            ("environment", context.environment.clone()),
            ("history", context.history.clone()),
        ]);
        if let Some(body) = &context.third_body {
            head.push(("third_body", body.clone()));
        }
    } else if let CatalogPack::Species(species) = pack {
        // These describe the species, independent of a material-state query.
        let a = species.association();
        head.extend([
            ("species", a.species().as_str().to_owned()),
            ("molar_mass_kg_per_mol", a.molar_mass().to_string()),
            ("standard_state_phase", a.standard_state_phase().to_owned()),
            ("reference_pressure_pa", a.reference_pressure().to_string()),
            ("source", a.provenance().source.clone()),
        ]);
    } else if let CatalogPack::Model(models) = pack {
        let laws = models
            .models()
            .iter()
            .map(|m| format!("{}@{}", m.law.0, m.law_version))
            .collect::<BTreeSet<_>>();
        head.push(("laws", laws.into_iter().collect::<Vec<_>>().join(", ")));
    }
    let terms = match pack {
        CatalogPack::Properties(p) => p.redistribution_terms(),
        CatalogPack::MaterialCard(p) => p.redistribution_terms(),
        CatalogPack::Interface(p) => p.redistribution_terms(),
        CatalogPack::Model(p) => p.redistribution_terms(),
        CatalogPack::Species(p) => p.redistribution_terms(),
    };
    head.push(("terms", terms.to_owned()));
    let rows = pack.claims_pack().into_iter().flat_map(|p| {
        p.claims()
            .claims_ordered()
            .map(move |(id, claim)| Row::new(claim, p.claims().product_variation(id)))
    });
    let mut out = String::new();
    match mode {
        OutputMode::Text => {
            out.push_str("status=ok\ncommand=material\n");
            for (key, value) in head {
                let _ = writeln!(out, "{key}={}", escape_text(&value));
            }
            for row in rows {
                out.push('\n');
                for (key, value) in row.fields() {
                    let _ = writeln!(out, "{key}={}", escape_text(value));
                }
                let _ = writeln!(out, "product_variation_si={}", product_text(row.variation));
            }
        }
        OutputMode::Json => {
            out.push_str("{\"schema\":");
            push_json_string(&mut out, RESULT_SCHEMA);
            out.push_str(",\"command\":\"material\",\"status\":\"ok\"");
            out.push_str(",\"observers\":[\"creep\",\"cycle\"");
            #[cfg(feature = "material-optics")]
            out.push_str(",\"reflectance\"");
            out.push(']');
            for (key, value) in head {
                let _ = write!(out, ",\"{key}\":");
                push_json_string(&mut out, &value);
            }
            if let CatalogPack::Interface(interface) = pack {
                // Discovery takes the ordered states. The selected pack pins
                // the texture frames, medium, environment and history.
                let card = interface.card();
                out.push_str(",\"interface_target\":{");
                for (name, side) in [
                    ("surface_a", card.surface_a()),
                    ("surface_b", card.surface_b()),
                ] {
                    if name == "surface_b" {
                        out.push(',');
                    }
                    let state = &side.material;
                    let _ = write!(out, r#""{name}":{{"chemistry":"#);
                    push_json_string(&mut out, &state.chemistry);
                    out.push_str(",\"phase\":");
                    push_json_string(&mut out, &state.phase);
                    out.push_str(",\"process\":");
                    push_json_string(&mut out, &state.process);
                    let _ = write!(out, ",\"revision\":{}}}", state.revision);
                }
                out.push('}');
            }
            out.push_str(",\"properties\":[");
            for (index, row) in rows.enumerate() {
                if index != 0 {
                    out.push(',');
                }
                out.push('{');
                for (i, (key, value)) in row.fields().into_iter().enumerate() {
                    if i != 0 {
                        out.push(',');
                    }
                    let _ = write!(out, "\"{key}\":");
                    push_json_string(&mut out, value);
                }
                let _ = write!(
                    out,
                    ",\"product_variation\":{}",
                    product_json(row.variation)
                );
                row.push_curve(&mut out);
                if let Some(lookup) = row.lookup() {
                    let _ = write!(out, ",\"lookup\":{lookup}");
                }
                out.push('}');
            }
            out.push_str("]}\n");
        }
    }
    CommandOutput {
        exit_code: exit::SUCCESS,
        stdout: out,
        stderr: String::new(),
    }
}
