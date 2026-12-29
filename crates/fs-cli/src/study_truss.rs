//! Canonical `.fsim` certified least-weight planar truss synthesis study driver
//! (`frankensim-rc-1109-root-3gc12.29.67`).
//!
//! Routes `(fsim-study :version 1 ... (physics :type truss-2d ...) ...)` files
//! through `fs-truss::study::solve_truss_study`, persisting:
//! - structured JSON report (`study-report-json`) keeping ideal plastic weight,
//!   outward-verified dual floor, and elastically verified catalog weight strictly
//!   separated;
//! - human-readable HTML report (`study-report-html`);
//! - self-contained SVG engineering drawing (`study-truss-svg`, `.svg`);
//! - grouped fabrication cut list (`study-truss-csv`, `.csv`);
//! - runnable `.fsim` structural frame assembly (`study-truss-assembly`, `.fsim`)
//!   targeting the shared `Frame2d` part lowering so `frankensim run` verifies
//!   every member's elastic stress independently;
//! - structurally checked `EvidencePackage` (`study-package`, `.fspkg`).

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::io::Read;
use std::path::Path;
use std::time::Instant;

use fs_alloc::{ArenaConfig, ArenaPool};
use fs_blake3::{ContentHash, hash_bytes, hash_domain};
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_ir::ast::{Node, NodeKind};
use fs_ledger::{EdgeRole, FiveExplicits, Ledger, LedgerError, OpOutcome};
use fs_package::{EvidencePackage, Provenance};
use fs_truss::certificate::LayoutCertificateLimits;
use fs_truss::elastic::ElasticControls;
use fs_truss::ground::{GroundLimits, GroundRules};
use fs_truss::lp::PdhgSettings;
use fs_truss::sizing::{HomotheticSection, SectionFamily};
use fs_truss::study::{
    CatalogSection, NamedLoadCase, OptimalityProofStatus, TrussOutline, TrussStudyReport,
    TrussStudySpec, build_outline_ground_structure, format_cut_list_csv, render_truss_svg,
    solve_truss_study,
};

use super::{
    STUDY_OP_END_T, STUDY_OP_START_T, STUDY_RUN_RECEIPT_SCHEMA, record_study_wall_s,
    resolve_study_wall_s, retained_study_receipts,
};
use crate::json_read::JsonValue;
use crate::{
    CommandOutput, Diagnostic, MAX_PROJECT_BYTES, OutputMode, exit, push_json_string, refusal,
};

const DRIVER: &str = "truss-layout-study-v1";
const RECEIPT_KIND: &str = "study-run-receipt";
const MAX_ARTIFACT_BYTES: u64 = 16 * 1024 * 1024;
const ID_DOMAIN: &str = "org.frankensim.cli.truss-layout-study.v1";
const NO_CLAIM: &str = "Planar ground-structure plastic least-weight truss layout with outward-rounded interval dual optimality floor, homothetic Euler buckling floors, discrete catalogue snapping, and linear-elastic nodal equilibrium re-analysis. The proven optimality floor applies ONLY to the continuous-area ideal plastic truss on the declared finite grid; it does not cover Euler buckling, discrete catalogue sections, connection/gusset weight, self-weight, local wall buckling, out-of-plane bracing, or nonlinear large-deflection collapse.";

type Result<T> = std::result::Result<T, Failure>;

#[derive(Debug)]
struct Failure {
    code: &'static str,
    message: String,
    exit: u8,
}

impl From<LedgerError> for Failure {
    fn from(error: LedgerError) -> Self {
        fail("cli-study-truss-ledger", error.to_string())
    }
}

fn fail(code: &'static str, message: impl Into<String>) -> Failure {
    Failure {
        code,
        message: message.into(),
        exit: exit::REFUSED,
    }
}

fn quoted(value: &str) -> String {
    let mut text = String::new();
    push_json_string(&mut text, value);
    text
}

fn failure_output(command: &'static str, mode: OutputMode, error: Failure) -> CommandOutput {
    refusal(
        mode,
        error.exit,
        &Diagnostic::new(
            command,
            error.code,
            error.message,
            "use examples/marquee/truss-cantilever-2d.fsim and preserve every explicit truss-study field",
        ),
        None,
    )
}

#[derive(Debug, Clone)]
struct SupportDecl {
    at: [f64; 2],
    fix_x: bool,
    fix_y: bool,
}

#[derive(Debug, Clone)]
struct LoadDecl {
    at: [f64; 2],
    fx: f64,
    fy: f64,
}

#[derive(Debug, Clone)]
struct LoadCaseDecl {
    name: String,
    loads: Vec<LoadDecl>,
}

#[derive(Debug, Clone)]
struct TrussFileSpec {
    name: String,
    canonical: String,
    id: ContentHash,
    seed: u64,
    wall_s: f64,
    memory_bytes: u64,
    max_iterations: usize,
    outline: TrussOutline,
    grid_spacing_m: f64,
    longest_bar_m: Option<f64>,
    material_card: String,
    density_kg_m3: f64,
    youngs_pa: f64,
    tensile_limit_pa: f64,
    compressive_limit_pa: f64,
    section: HomotheticSection,
    buckling_length_factor: f64,
    supports: Vec<SupportDecl>,
    load_cases: Vec<LoadCaseDecl>,
    catalog: Vec<CatalogSection>,
    pdhg_max_iters: usize,
    pdhg_tol: f64,
    prune_frac: f64,
    member_adding_threshold: usize,
    max_member_adding_rounds: usize,
}

fn list<'a>(node: &'a Node, what: &'static str) -> Result<&'a [Node]> {
    match &node.kind {
        NodeKind::List(items) => Ok(items),
        _ => Err(fail("cli-study-truss-shape", format!("{what} must be a list"))),
    }
}

fn section<'a>(root: &'a Node, name: &'static str) -> Result<&'a [Node]> {
    let items = list(root, "study root")?;
    for item in items {
        let NodeKind::List(fields) = &item.kind else {
            continue;
        };
        if fields
            .first()
            .is_some_and(|first| matches!(&first.kind, NodeKind::Symbol(v) if v == name))
        {
            return Ok(fields);
        }
    }
    Err(fail(
        "cli-study-truss-section",
        format!("missing ({name} ...) section"),
    ))
}

fn field<'a>(fields: &'a [Node], key: &'static str) -> Result<&'a Node> {
    opt_field(fields, key).ok_or_else(|| {
        fail("cli-study-truss-field", format!("missing explicit :{key}"))
    })
}

fn opt_field<'a>(fields: &'a [Node], key: &'static str) -> Option<&'a Node> {
    for pair in fields.windows(2) {
        if matches!(&pair[0].kind, NodeKind::Keyword(v) if v == key) {
            return Some(&pair[1]);
        }
    }
    None
}

fn number(node: &Node, what: &'static str) -> Result<f64> {
    let value = match node.kind {
        NodeKind::Float(v) => v,
        NodeKind::Int(v) => v as f64,
        _ => {
            return Err(fail(
                "cli-study-truss-number",
                format!("{what} must be numeric"),
            ));
        }
    };
    if !value.is_finite() {
        return Err(fail(
            "cli-study-truss-number",
            format!("{what} must be finite"),
        ));
    }
    Ok(value)
}

fn positive(node: &Node, what: &'static str) -> Result<f64> {
    let v = number(node, what)?;
    if v <= 0.0 {
        return Err(fail(
            "cli-study-truss-positive",
            format!("{what} must be strictly positive, got {v}"),
        ));
    }
    Ok(v)
}

fn usize_field(node: &Node, what: &'static str) -> Result<usize> {
    match node.kind {
        NodeKind::Int(v) if v >= 0 => usize::try_from(v)
            .map_err(|_| fail("cli-study-truss-int", format!("{what} overflows usize"))),
        _ => Err(fail(
            "cli-study-truss-int",
            format!("{what} must be a non-negative integer"),
        )),
    }
}

fn u64_field(node: &Node, what: &'static str) -> Result<u64> {
    match node.kind {
        NodeKind::Int(v) if v >= 0 => Ok(v as u64),
        NodeKind::Seed(v) => Ok(v),
        _ => Err(fail(
            "cli-study-truss-int",
            format!("{what} must be a non-negative integer"),
        )),
    }
}

fn bool_field(node: &Node, what: &'static str) -> Result<bool> {
    match &node.kind {
        NodeKind::Symbol(s) if s == "true" => Ok(true),
        NodeKind::Symbol(s) if s == "false" => Ok(false),
        _ => Err(fail(
            "cli-study-truss-bool",
            format!("{what} must be true or false"),
        )),
    }
}

fn string_or_sym<'a>(node: &'a Node, what: &'static str) -> Result<&'a str> {
    match &node.kind {
        NodeKind::Str(s) | NodeKind::Symbol(s) => Ok(s.as_str()),
        _ => Err(fail(
            "cli-study-truss-string",
            format!("{what} must be a string or symbol"),
        )),
    }
}

fn point2(node: &Node, what: &'static str) -> Result<[f64; 2]> {
    let items = list(node, what)?;
    if items.len() != 2 {
        return Err(fail(
            "cli-study-truss-point",
            format!("{what} must be a 2-element coordinate list (x y)"),
        ));
    }
    Ok([number(&items[0], what)?, number(&items[1], what)?])
}

fn parse_outline(node: &Node) -> Result<TrussOutline> {
    let items = list(node, "outline")?;
    let Some(head) = items.first().and_then(|n| match &n.kind {
        NodeKind::Symbol(s) | NodeKind::Str(s) => Some(s.as_str()),
        _ => None,
    }) else {
        return Err(fail(
            "cli-study-truss-outline",
            "outline must start with rectangle or polygon",
        ));
    };
    match head {
        "rectangle" => {
            let width_m = positive(field(items, "width")?, "outline.width")?;
            let height_m = positive(field(items, "height")?, "outline.height")?;
            Ok(TrussOutline::Rectangle { width_m, height_m })
        }
        "polygon" => {
            if items.len() < 4 {
                return Err(fail(
                    "cli-study-truss-outline",
                    "polygon outline requires at least 3 vertices",
                ));
            }
            let mut vertices = Vec::with_capacity(items.len() - 1);
            for v in &items[1..] {
                vertices.push(point2(v, "outline.vertex")?);
            }
            Ok(TrussOutline::Polygon { vertices })
        }
        other => Err(fail(
            "cli-study-truss-outline",
            format!("unsupported outline `{other}`; use rectangle or polygon"),
        )),
    }
}

fn parse_section(node: &Node) -> Result<HomotheticSection> {
    let items = list(node, "section")?;
    let Some(head) = items.first().and_then(|n| match &n.kind {
        NodeKind::Symbol(s) | NodeKind::Str(s) => Some(s.as_str()),
        _ => None,
    }) else {
        return Err(fail(
            "cli-study-truss-section-family",
            "section must start with circular-tube, solid-circle, solid-square, or solid-rectangle",
        ));
    };
    let family = match head {
        "circular-tube" => {
            let inner_ratio = if let Some(ir) = opt_field(items, "inner-diameter-ratio") {
                number(ir, "section.inner-diameter-ratio")?
            } else if let Some(wr) = opt_field(items, "wall-ratio") {
                let w = number(wr, "section.wall-ratio")?;
                if !(0.0 < w && w < 0.5) {
                    return Err(fail(
                        "cli-study-truss-section-family",
                        format!("section.wall-ratio must lie in (0, 0.5), got {w}"),
                    ));
                }
                1.0 - 2.0 * w
            } else {
                0.85
            };
            SectionFamily::CircularTube {
                inner_diameter_ratio: inner_ratio,
            }
        }
        "solid-circle" => SectionFamily::SolidCircle,
        "solid-square" => SectionFamily::SolidSquare,
        "solid-rectangle" => {
            let aspect_ratio = positive(field(items, "aspect-ratio")?, "section.aspect-ratio")?;
            SectionFamily::SolidRectangle { aspect_ratio }
        }
        other => {
            return Err(fail(
                "cli-study-truss-section-family",
                format!("unsupported section family `{other}`"),
            ));
        }
    };
    HomotheticSection::try_new(family)
        .map_err(|e| fail("cli-study-truss-section-family", e.to_string()))
}

fn parse(source: &str) -> Result<TrussFileSpec> {
    let root = fs_ir::sexpr::parse(source)
        .map_err(|e| fail("cli-study-truss-syntax", format!("s-expr parse error: {e}")))?;
    if root.head() != Some("fsim-study") {
        return Err(fail(
            "cli-study-truss-root",
            "truss study must start with (fsim-study :version 1 ...)",
        ));
    }
    let root_items = list(&root, "study root")?;
    let version = usize_field(field(root_items, "version")?, "version")?;
    if version != 1 {
        return Err(fail(
            "cli-study-truss-version",
            format!("unsupported study version {version}; expected 1"),
        ));
    }

    let meta = section(&root, "metadata")?;
    let name = string_or_sym(field(meta, "name")?, "metadata.name")?.to_owned();
    let seeds = section(&root, "seeds")?;
    let seed = u64_field(field(seeds, "root")?, "seeds.root")?;
    let budgets = section(&root, "budgets")?;
    let wall_s = positive(field(budgets, "wall-time")?, "budgets.wall-time")?;
    let memory_bytes = u64_field(field(budgets, "memory")?, "budgets.memory")?;
    let max_iterations = usize_field(field(budgets, "max-iterations")?, "budgets.max-iterations")?;
    if max_iterations == 0 {
        return Err(fail(
            "cli-study-truss-budget",
            "budgets.max-iterations must be >= 1",
        ));
    }

    let domain = section(&root, "domain")?;
    let domain_type = string_or_sym(field(domain, "type")?, "domain.type")?;
    if domain_type != "truss-outline-2d" {
        return Err(fail(
            "cli-study-truss-domain",
            format!("expected domain :type truss-outline-2d, got `{domain_type}`"),
        ));
    }
    let outline = parse_outline(field(domain, "outline")?)?;
    let grid_spacing_m = positive(field(domain, "grid-spacing-m")?, "domain.grid-spacing-m")?;
    let longest_bar_m = opt_field(domain, "longest-bar-m")
        .map(|n| positive(n, "domain.longest-bar-m"))
        .transpose()?;

    let physics = section(&root, "physics")?;
    let phys_type = string_or_sym(field(physics, "type")?, "physics.type")?;
    if phys_type != "truss-2d" {
        return Err(fail(
            "cli-study-truss-physics",
            format!("expected physics :type truss-2d, got `{phys_type}`"),
        ));
    }
    let material_card = opt_field(physics, "material-card")
        .map(|n| string_or_sym(n, "physics.material-card").map(str::to_owned))
        .transpose()?
        .unwrap_or_else(|| "steel-a36-onlinemetals".to_owned());
    let density_kg_m3 = positive(field(physics, "density-kg-m3")?, "physics.density-kg-m3")?;
    let youngs_pa = positive(field(physics, "youngs-modulus-pa")?, "physics.youngs-modulus-pa")?;
    let (tensile_limit_pa, compressive_limit_pa) =
        if let Some(allow) = opt_field(physics, "allowable-stress-pa") {
            let s = positive(allow, "physics.allowable-stress-pa")?;
            (s, s)
        } else {
            let t = positive(
                field(physics, "tensile-limit-pa")?,
                "physics.tensile-limit-pa",
            )?;
            let c = positive(
                field(physics, "compressive-limit-pa")?,
                "physics.compressive-limit-pa",
            )?;
            (t, c)
        };
    let section_geom = opt_field(physics, "section")
        .map(parse_section)
        .transpose()?
        .unwrap_or_else(|| {
            HomotheticSection::try_new(SectionFamily::CircularTube {
                inner_diameter_ratio: 0.85,
            })
            .expect("default circular tube valid")
        });
    let buckling_length_factor = opt_field(physics, "buckling-length-factor")
        .map(|n| positive(n, "physics.buckling-length-factor"))
        .transpose()?
        .unwrap_or(1.0);

    let scenario = section(&root, "scenario")?;
    let support_nodes = list(field(scenario, "supports")?, "scenario.supports")?;
    if support_nodes.is_empty() {
        return Err(fail(
            "cli-study-truss-supports",
            "scenario.supports must declare at least one supported node",
        ));
    }
    let mut supports = Vec::with_capacity(support_nodes.len());
    for snode in support_nodes {
        let sfields = list(snode, "support")?;
        let at = point2(field(sfields, "at")?, "support.at")?;
        let fix_x = bool_field(field(sfields, "fix-x")?, "support.fix-x")?;
        let fix_y = bool_field(field(sfields, "fix-y")?, "support.fix-y")?;
        supports.push(SupportDecl { at, fix_x, fix_y });
    }

    let load_case_nodes = list(field(scenario, "load-cases")?, "scenario.load-cases")?;
    if load_case_nodes.is_empty() {
        return Err(fail(
            "cli-study-truss-loads",
            "scenario.load-cases must declare at least one load case",
        ));
    }
    let mut load_cases = Vec::with_capacity(load_case_nodes.len());
    for lc_node in load_case_nodes {
        let lc_fields = list(lc_node, "load-case")?;
        let lc_name = string_or_sym(field(lc_fields, "name")?, "load-case.name")?.to_owned();
        let lnodes = list(field(lc_fields, "loads")?, "load-case.loads")?;
        if lnodes.is_empty() {
            return Err(fail(
                "cli-study-truss-loads",
                format!("load case `{lc_name}` must declare at least one nodal load"),
            ));
        }
        let mut loads = Vec::with_capacity(lnodes.len());
        for lnode in lnodes {
            let lfields = list(lnode, "load")?;
            let at = point2(field(lfields, "at")?, "load.at")?;
            let fx = number(field(lfields, "fx")?, "load.fx")?;
            let fy = number(field(lfields, "fy")?, "load.fy")?;
            loads.push(LoadDecl { at, fx, fy });
        }
        load_cases.push(LoadCaseDecl {
            name: lc_name,
            loads,
        });
    }

    let catalog_section = section(&root, "catalog")?;
    let mut catalog = Vec::new();
    for entry in &catalog_section[1..] {
        let efields = list(entry, "catalog section")?;
        let sname = string_or_sym(field(efields, "name")?, "section.name")?.to_owned();
        let area_m2 = positive(field(efields, "area-m2")?, "section.area-m2")?;
        catalog.push(CatalogSection {
            name: sname,
            area_m2,
        });
    }
    if catalog.is_empty() {
        return Err(fail(
            "cli-study-truss-catalog",
            "catalog must declare at least one standard section",
        ));
    }
    catalog.sort_by(|a, b| a.area_m2.total_cmp(&b.area_m2).then_with(|| a.name.cmp(&b.name)));

    let optimizer = section(&root, "optimizer")?;
    let pdhg_max_iters = opt_field(optimizer, "max-iterations")
        .map(|n| usize_field(n, "optimizer.max-iterations"))
        .transpose()?
        .unwrap_or(max_iterations);
    let pdhg_tol = opt_field(optimizer, "tol")
        .map(|n| positive(n, "optimizer.tol"))
        .transpose()?
        .unwrap_or(1.0e-7);
    let prune_frac = opt_field(optimizer, "prune-frac")
        .map(|n| positive(n, "optimizer.prune-frac"))
        .transpose()?
        .unwrap_or(1.0e-4);
    let member_adding_threshold = opt_field(optimizer, "member-adding-threshold")
        .map(|n| usize_field(n, "optimizer.member-adding-threshold"))
        .transpose()?
        .unwrap_or(2_000);
    let max_member_adding_rounds = opt_field(optimizer, "max-member-adding-rounds")
        .map(|n| usize_field(n, "optimizer.max-member-adding-rounds"))
        .transpose()?
        .unwrap_or(24);

    let canonical = source.trim().to_owned();
    let id = hash_domain(ID_DOMAIN, canonical.as_bytes());

    Ok(TrussFileSpec {
        name,
        canonical,
        id,
        seed,
        wall_s,
        memory_bytes,
        max_iterations,
        outline,
        grid_spacing_m,
        longest_bar_m,
        material_card,
        density_kg_m3,
        youngs_pa,
        tensile_limit_pa,
        compressive_limit_pa,
        section: section_geom,
        buckling_length_factor,
        supports,
        load_cases,
        catalog,
        pdhg_max_iters,
        pdhg_tol,
        prune_frac,
        member_adding_threshold,
        max_member_adding_rounds,
    })
}

fn find_nearest_node(nodes: &[[f64; 2]], target: [f64; 2], tol: f64) -> Option<usize> {
    let mut best: Option<(usize, f64)> = None;
    for (idx, &[x, y]) in nodes.iter().enumerate() {
        let d = (x - target[0]).hypot(y - target[1]);
        if d <= tol && best.is_none_or(|(_, bd)| d < bd) {
            best = Some((idx, d));
        }
    }
    best.map(|(i, _)| i)
}

fn build_study_spec(file: &TrussFileSpec, cx: &Cx<'_>) -> Result<TrussStudySpec> {
    let mut extra_points: Vec<[f64; 2]> = Vec::new();
    for s in &file.supports {
        extra_points.push(s.at);
    }
    for lc in &file.load_cases {
        for l in &lc.loads {
            extra_points.push(l.at);
        }
    }
    let min_len = (1.0e-4 * file.grid_spacing_m).max(1.0e-6);
    let max_len = file.longest_bar_m.unwrap_or(1.0e6);
    let rules = GroundRules::try_new(min_len, max_len, Vec::new(), 0.0)
        .map_err(|e| fail("cli-study-truss-ground", e.to_string()))?;
    let ground = build_outline_ground_structure(
        &file.outline,
        file.grid_spacing_m,
        &extra_points,
        &rules,
        GroundLimits::default(),
        cx,
    )
    .map_err(|e| fail("cli-study-truss-ground", e.to_string()))?;

    let nodes = ground.nodes();
    let match_tol = (1.0e-6 * file.grid_spacing_m).max(1.0e-9);
    let mut supports = vec![[false, false]; nodes.len()];
    for s in &file.supports {
        let idx = find_nearest_node(nodes, s.at, match_tol).ok_or_else(|| {
            fail(
                "cli-study-truss-support-node",
                format!("support point ({}, {}) not found on ground grid", s.at[0], s.at[1]),
            )
        })?;
        supports[idx][0] |= s.fix_x;
        supports[idx][1] |= s.fix_y;
    }

    let mut load_cases = Vec::with_capacity(file.load_cases.len());
    for lc in &file.load_cases {
        let mut loads = vec![[0.0, 0.0]; nodes.len()];
        for l in &lc.loads {
            let idx = find_nearest_node(nodes, l.at, match_tol).ok_or_else(|| {
                fail(
                    "cli-study-truss-load-node",
                    format!(
                        "load point ({}, {}) in load case `{}` not found on ground grid",
                        l.at[0], l.at[1], lc.name
                    ),
                )
            })?;
            loads[idx][0] += l.fx;
            loads[idx][1] += l.fy;
        }
        load_cases.push(NamedLoadCase {
            name: lc.name.clone(),
            loads,
        });
    }

    Ok(TrussStudySpec {
        ground,
        grid_spacing_m: file.grid_spacing_m,
        supports,
        load_cases,
        density_kg_m3: file.density_kg_m3,
        youngs_pa: file.youngs_pa,
        tensile_limit_pa: file.tensile_limit_pa,
        compressive_limit_pa: file.compressive_limit_pa,
        section: file.section,
        buckling_length_factor: file.buckling_length_factor,
        catalog: file.catalog.clone(),
        prune_frac: file.prune_frac,
        pdhg_settings: PdhgSettings {
            max_iters: file.pdhg_max_iters,
            gap_tol: file.pdhg_tol,
            check_every: 500,
        },
        certificate_limits: LayoutCertificateLimits::default(),
        member_adding_threshold: file.member_adding_threshold,
        max_member_adding_rounds: file.max_member_adding_rounds,
        max_elastic_resize_iters: 32,
        elastic_controls: ElasticControls::default(),
    })
}

fn outer_fiber_half_depth_m(section: HomotheticSection, area_m2: f64) -> f64 {
    match section.family() {
        SectionFamily::SolidSquare => 0.5 * area_m2.sqrt(),
        SectionFamily::SolidCircle => (area_m2 / core::f64::consts::PI).sqrt(),
        SectionFamily::SolidRectangle { aspect_ratio } => 0.5 * (area_m2 / aspect_ratio).sqrt(),
        SectionFamily::CircularTube {
            inner_diameter_ratio: r,
        } => (area_m2 / (core::f64::consts::PI * (1.0 - r * r))).sqrt(),
    }
}

/// Emit a runnable `.fsim` assembly describing the elastically verified sized truss
/// using the shared `Frame2d` part lowering (`:kind frame-2d`, `:geometry (frame-2d ...)`).
fn render_sized_frame_fsim(
    file: &TrussFileSpec,
    study_spec: &TrussStudySpec,
    report: &TrussStudyReport,
) -> String {
    // Compact node numbering to only the nodes touched by surviving members.
    let mut node_map: BTreeMap<usize, usize> = BTreeMap::new();
    let mut compact_nodes: Vec<[f64; 2]> = Vec::new();
    let all_nodes = study_spec.ground.nodes();
    for m in &report.members {
        for n in [m.ends.0, m.ends.1] {
            node_map.entry(n).or_insert_with(|| {
                let id = compact_nodes.len();
                compact_nodes.push(all_nodes[n]);
                id
            });
        }
    }

    // Select the governing load case (highest peak elastic stress utilization).
    let governing_lc = report
        .members
        .iter()
        .flat_map(|m| {
            m.elastic_stresses_pa.iter().enumerate().map(|(k, &s)| {
                let lim = if s >= 0.0 {
                    file.tensile_limit_pa
                } else {
                    file.compressive_limit_pa
                };
                (k, s.abs() / lim)
            })
        })
        .max_by(|a, b| a.1.total_cmp(&b.1))
        .map_or(0, |(k, _)| k);
    let lc = &study_spec.load_cases[governing_lc];

    let mut load_norm_sq = 0.0_f64;
    let mut compact_loads: Vec<(usize, [f64; 2])> = Vec::new();
    for (&orig, &cid) in &node_map {
        let f = lc.loads[orig];
        if f[0] != 0.0 || f[1] != 0.0 {
            load_norm_sq += f[0] * f[0] + f[1] * f[1];
            compact_loads.push((cid, f));
        }
    }
    let load_mag_n = load_norm_sq.sqrt();
    let stress_limit_pa = file.tensile_limit_pa.max(file.compressive_limit_pa);

    let mut out = String::new();
    let _ = writeln!(
        out,
        "; Sized planar frame emitted by `frankensim study`. The mass bound covers ideal bars only."
    );
    let _ = writeln!(out, "; {}", report.summary_sentence());
    let _ = writeln!(
        out,
        "; Governing load case: `{}` ({} surviving bars, {} active nodes).",
        lc.name,
        report.members.len(),
        compact_nodes.len()
    );
    let _ = writeln!(out, "(assembly \"{}-sized\"", file.name);
    let _ = writeln!(out, "  (version 1) (units \"SI\") (seed 0x{:x})", file.seed);
    let _ = writeln!(
        out,
        "  (versions (constellation \"2026-07\") (workspace \"gallery-v1\"))"
    );
    let _ = writeln!(out, "  (budget (wall 60s) (mem 64MiB))");
    let _ = writeln!(
        out,
        "  (capability :cores 1cores :mem 64MiB :wall 60s :ops (assembly.*))"
    );
    let _ = writeln!(out, "  (reference-state unloaded)");
    let _ = writeln!(
        out,
        "  (environment :ambient-temp 293.15K :ambient-pressure 101325Pa)"
    );
    let _ = writeln!(out, "  (time-plan :horizon 1s :dt 1s :sample-rate 1Hz)");
    let _ = writeln!(out, "  (part \"truss\" :kind frame-2d");
    let _ = writeln!(out, "    :geometry (frame-2d");
    let _ = writeln!(out, "      :mode static");
    let _ = writeln!(out, "      :kinematics linear");
    let _ = writeln!(out, "      :allowable-stress {:.12e}Pa", stress_limit_pa);
    let _ = writeln!(out, "      :nodes (");
    for &[x, y] in &compact_nodes {
        let _ = writeln!(out, "        ({x:.12}m {y:.12}m)");
    }
    let _ = writeln!(out, "      )");
    let _ = writeln!(out, "      :members (");
    for m in &report.members {
        let ci = node_map[&m.ends.0];
        let cj = node_map[&m.ends.1];
        let area = m.elastic_catalog_area_m2;
        let inertia = file
            .section
            .minimum_second_moment_m4(area)
            .unwrap_or(area * area / 12.0);
        let c_outer = outer_fiber_half_depth_m(file.section, area);
        let _ = writeln!(
            out,
            "        ({ci} {cj} :area {area:.12e}m^2 :inertia {inertia:.12e}m^4 :outer-fiber {c_outer:.12e}m)"
        );
    }
    let _ = writeln!(out, "      )");
    let _ = writeln!(out, "      :supports (");
    for (&orig, &cid) in &node_map {
        let sup = study_spec.supports[orig];
        if sup[0] || sup[1] {
            let _ = writeln!(
                out,
                "        ({cid} :fix-x {} :fix-y {} :fix-theta false)",
                sup[0], sup[1]
            );
        }
    }
    let _ = writeln!(out, "      )");
    let _ = writeln!(out, "      :loads (");
    for &(cid, [fx, fy]) in &compact_loads {
        let _ = writeln!(out, "        ({cid} :fx {fx:.12e}N :fy {fy:.12e}N :mz 0N*m)");
    }
    let _ = writeln!(out, "      ))");
    let _ = writeln!(
        out,
        "    :material {:?} :physics (mechanics) :fidelity (finite-element :order 1 :h-target {:.12}m)",
        file.material_card,
        file.grid_spacing_m
    );
    if file.material_card == "steel-a36-onlinemetals" {
        let _ = writeln!(
            out,
            "    :query-at (engineering-reference-model 1 source-specimens-matched 0 source-hot-rolled 1 source-test-temperature-known 0 source-test-method-known 0))"
        );
    } else {
        let _ = writeln!(out, "    :query-temp 293.15K)");
    }
    if load_mag_n > 0.0 {
        let _ = writeln!(
            out,
            "  (source \"applied-load\" :part \"truss\" :port \"load\" :history (constant {load_mag_n:.12e}N))"
        );
    }
    let _ = writeln!(
        out,
        "  (probe \"peak-axial-stress\" :kind field-quantity :target \"truss\" :quantity \"max_axial_stress\" :dims (-1 1 -2 0 0 0) :sample-rate 1Hz)"
    );
    let _ = writeln!(
        out,
        "  (probe \"peak-combined-stress\" :kind field-quantity :target \"truss\" :quantity \"max_combined_stress\" :dims (-1 1 -2 0 0 0) :sample-rate 1Hz)"
    );
    let _ = writeln!(
        out,
        "  (probe \"peak-stress-ratio\" :kind field-quantity :target \"truss\" :quantity \"max_stress_ratio\" :dims (0 0 0 0 0 0) :sample-rate 1Hz)"
    );
    let _ = writeln!(
        out,
        "  (probe \"peak-displacement\" :kind field-quantity :target \"truss\" :quantity \"max_displacement\" :dims (1 0 0 0 0 0) :sample-rate 1Hz)"
    );
    let _ = writeln!(
        out,
        "  (requirement \"elastic-stress-within-limit\" :probe \"peak-axial-stress\" :stat max :relation at-most :limit {:.12e}Pa)",
        stress_limit_pa * 1.000_001
    );
    let _ = writeln!(out, ")");
    out
}

fn build_report_json(
    file: &TrussFileSpec,
    report: &TrussStudyReport,
    wall_s: f64,
) -> String {
    let ceiling_json = report
        .proven_ceiling_kg()
        .map_or("null".to_owned(), |v| format!("{v:.17e}"));
    let (proof_status, floor_json, gap_json, cert_digest, uncertified_reason) = match &report.proof
    {
        OptimalityProofStatus::Proven(c) => (
            "proven",
            format!("{:.17e}", c.mass_floor_kg),
            report
                .optimality_gap_pct
                .map_or("null".to_owned(), |g| format!("{g:.17e}")),
            quoted(&c.digest_hex),
            "null".to_owned(),
        ),
        OptimalityProofStatus::Unproven { reason } => (
            "unproven",
            "null".to_owned(),
            "null".to_owned(),
            "null".to_owned(),
            quoted(reason),
        ),
    };

    let mut members_json = String::from("[");
    for (idx, m) in report.members.iter().enumerate() {
        if idx > 0 {
            members_json.push(',');
        }
        let forces: Vec<String> = m
            .elastic_forces_n
            .iter()
            .map(|v| format!("{v:.12e}"))
            .collect();
        let stresses: Vec<String> = m
            .elastic_stresses_pa
            .iter()
            .map(|v| format!("{v:.12e}"))
            .collect();
        let _ = write!(
            members_json,
            "{{\"member_index\":{},\"ends\":[{},{}],\"length_m\":{:.12e},\"section\":{},\"ideal_area_m2\":{:.12e},\"plastic_catalog_area_m2\":{:.12e},\"elastic_catalog_area_m2\":{:.12e},\"mass_kg\":{:.12e},\"elastic_forces_n\":[{}],\"elastic_stresses_pa\":[{}],\"max_stress_utilization\":{:.12e},\"max_buckling_utilization\":{:.12e}}}",
            m.member_index,
            m.ends.0,
            m.ends.1,
            m.length_m,
            quoted(&m.section_name),
            m.ideal_area_m2,
            m.plastic_catalog_area_m2,
            m.elastic_catalog_area_m2,
            m.mass_kg,
            forces.join(","),
            stresses.join(","),
            m.max_stress_utilization,
            m.max_buckling_utilization,
        );
    }
    members_json.push(']');

    let mut cut_json = String::from("[");
    for (idx, c) in report.cut_list.iter().enumerate() {
        if idx > 0 {
            cut_json.push(',');
        }
        let _ = write!(
            cut_json,
            "{{\"section\":{},\"area_m2\":{:.12e},\"length_m\":{:.6},\"quantity\":{},\"unit_mass_kg\":{:.12e},\"subtotal_mass_kg\":{:.12e}}}",
            quoted(&c.section_name),
            c.area_m2,
            c.length_m,
            c.quantity,
            c.unit_mass_kg,
            c.subtotal_mass_kg,
        );
    }
    cut_json.push(']');

    format!(
        "{{\"driver\":{DRIVER:?},\"study_id\":\"{}\",\"name\":{},\"status\":\"completed\",\"summary\":{},\"grid\":{{\"spacing_m\":{:.12e},\"nodes\":{},\"candidate_bars\":{},\"active_bars\":{},\"selected_bars\":{}}},\"solver\":{{\"pdhg_iterations\":{},\"member_adding_rounds\":{},\"plastic_eq_residual\":{:.12e},\"elastic_resize_iterations\":{},\"wall_s\":{:.6}}},\"weights\":{{\"ideal_plastic_mass_kg\":{:.17e},\"proven_floor_kg\":{floor_json},\"proven_ceiling_kg\":{ceiling_json},\"optimality_gap_pct\":{gap_json},\"proof_status\":{proof_status:?},\"proof_digest\":{cert_digest},\"proof_unproven_reason\":{uncertified_reason},\"proof_scope\":\"ideal-plastic-truss-on-declared-grid-only\",\"plastic_sized_mass_kg\":{:.17e},\"elastic_sized_mass_kg\":{:.17e},\"elastic_redistribution_mass_kg\":{:.17e}}},\"elastic_check\":{{\"all_pass\":{},\"max_stress_utilization\":{:.12e},\"max_buckling_utilization\":{:.12e}}},\"section_family\":{},\"members\":{members_json},\"cut_list\":{cut_json},\"no_claim\":{}}}",
        file.id.to_hex(),
        quoted(&file.name),
        quoted(&report.summary_sentence()),
        report.grid_spacing_m,
        report.node_count,
        report.candidate_bar_count,
        report.active_bar_count,
        report.members.len(),
        report.pdhg_iterations,
        report.member_adding_rounds,
        report.plastic_eq_residual,
        report.elastic_resize_iterations,
        wall_s,
        report.ideal_mass_kg,
        report.plastic_sized_mass_kg,
        report.elastic_sized_mass_kg,
        report.elastic_redistribution_mass_kg,
        report.max_elastic_stress_utilization <= 1.0 + 1.0e-6
            && report.max_elastic_buckling_utilization <= 1.0 + 1.0e-6,
        report.max_elastic_stress_utilization,
        report.max_elastic_buckling_utilization,
        quoted(&report.section_family_name),
        quoted(NO_CLAIM),
    )
}

fn build_report_html(
    file: &TrussFileSpec,
    report: &TrussStudyReport,
    svg: &str,
    wall_s: f64,
) -> String {
    let floor_cell = match report.proven_floor_kg() {
        Some(f) => match report.optimality_gap_pct {
            Some(gap) => format!("{f} kg (gap bound {gap:.4e}%)"),
            None => format!("{f} kg (no proven gap)"),
        },
        None => "Not certified".to_owned(),
    };
    let mut cut_rows = String::new();
    for c in &report.cut_list {
        let _ = writeln!(
            cut_rows,
            "<tr><td>{}</td><td>{:.2}</td><td>{:.4}</td><td>{}</td><td>{:.3}</td></tr>",
            c.section_name,
            c.area_m2 * 1.0e6,
            c.length_m,
            c.quantity,
            c.subtotal_mass_kg,
        );
    }
    format!(
        "<!doctype html><html lang=\"en\"><meta charset=\"utf-8\"><title>Truss study: {}</title><body><h1>Truss study · {}</h1><p><strong>{}</strong></p><p>{NO_CLAIM}</p><h2>Mass and bounds</h2><table><tr><th>Quantity</th><th>Value</th><th>Scope</th></tr><tr><td>Ideal mass estimate</td><td>{:.4} kg</td><td>Continuous areas, plastic equilibrium on grid</td></tr><tr><td>Outward-verified dual floor</td><td>{floor_cell}</td><td>Every ideal plastic truss on this {:.1} cm grid (excludes buckling &amp; catalog)</td></tr><tr><td>Plastic-sized catalog truss</td><td>{:.4} kg</td><td>Discrete sections + Euler buckling before elastic check</td></tr><tr><td>Elastically verified catalog truss</td><td>{:.4} kg (+{:.4} kg redistribution)</td><td>Compatible elastic stress &le; limit (max util {:.4}) &amp; buckling &le; limit (max util {:.4})</td></tr></table><p>Grid: {} nodes, {} candidate bars, {} selected bars; {} PDHG iterations ({} member-adding rounds); wall {:.3} s.</p><h2>Engineering drawing</h2>{svg}<h2>Fabrication cut list</h2><table><tr><th>Section</th><th>Area (mm&sup2;)</th><th>Length (m)</th><th>Qty</th><th>Subtotal (kg)</th></tr>{cut_rows}</table></body></html>",
        file.name,
        file.name,
        report.summary_sentence(),
        report.ideal_mass_kg,
        report.grid_spacing_m * 100.0,
        report.plastic_sized_mass_kg,
        report.elastic_sized_mass_kg,
        report.elastic_redistribution_mass_kg,
        report.max_elastic_stress_utilization,
        report.max_elastic_buckling_utilization,
        report.node_count,
        report.candidate_bar_count,
        report.members.len(),
        report.pdhg_iterations,
        report.member_adding_rounds,
        wall_s,
    )
}

#[derive(Debug)]
struct Outcome {
    pointer: String,
    receipt: String,
    summary_line: String,
    metrics_line: String,
}

fn persist(
    file: &TrussFileSpec,
    study_spec: &TrussStudySpec,
    report: &TrussStudyReport,
    ledger: &Ledger,
    wall_s: f64,
) -> Result<Outcome> {
    let svg = render_truss_svg(study_spec, report);
    let csv = format_cut_list_csv(report);
    let assembly_fsim = render_sized_frame_fsim(file, study_spec, report);
    let report_json = build_report_json(file, report, wall_s);
    let report_html = build_report_html(file, report, &svg, wall_s);

    let package = EvidencePackage::new(Provenance::new(
        format!("fs-cli/{}+{DRIVER}", env!("CARGO_PKG_VERSION")),
        hash_bytes(include_bytes!("../../../constellation.lock")).to_hex(),
    ));
    let package_json = package
        .to_json()
        .map_err(|e| fail("cli-study-truss-package", e.to_string()))?;
    if !fs_checker::check(&package).passed() {
        return Err(fail(
            "cli-study-truss-package",
            "checker refused truss study evidence package",
        ));
    }

    let artifacts = [
        ("report_json", "study-report-json", report_json.as_bytes()),
        ("report_html", "study-report-html", report_html.as_bytes()),
        ("drawing_svg", "study-truss-svg", svg.as_bytes()),
        ("cut_list_csv", "study-truss-csv", csv.as_bytes()),
        (
            "assembly_fsim",
            "study-truss-assembly",
            assembly_fsim.as_bytes(),
        ),
        ("package", "study-package", package_json.as_bytes()),
    ];
    let source_hash = hash_bytes(file.canonical.as_bytes());
    let mut refs = String::new();
    for (name, _, bytes) in artifacts {
        let _ = write!(refs, ",{name:?}:\"{}\"", hash_bytes(bytes).to_hex());
    }
    let floor_json = report
        .proven_floor_kg()
        .map_or("null".to_owned(), |f| format!("{f:.17e}"));
    let ceiling_json = report
        .proven_ceiling_kg()
        .map_or("null".to_owned(), |v| format!("{v:.17e}"));
    let gap_json = report
        .optimality_gap_pct
        .map_or("null".to_owned(), |g| format!("{g:.17e}"));
    let receipt = format!(
        "{{\"schema\":{STUDY_RUN_RECEIPT_SCHEMA:?},\"driver\":{DRIVER:?},\"study_id\":\"{}\",\"status\":\"completed\",\"source\":\"{}\",\"iterations_completed\":{},\"grid_spacing_m\":{:.12e},\"nodes\":{},\"candidate_bars\":{},\"selected_bars\":{},\"ideal_plastic_mass_kg\":{:.17e},\"proven_floor_kg\":{floor_json},\"proven_ceiling_kg\":{ceiling_json},\"optimality_gap_pct\":{gap_json},\"elastic_sized_mass_kg\":{:.17e},\"summary\":{}{refs}}}",
        file.id.to_hex(),
        source_hash.to_hex(),
        report.pdhg_iterations,
        report.grid_spacing_m,
        report.node_count,
        report.candidate_bar_count,
        report.members.len(),
        report.ideal_mass_kg,
        report.elastic_sized_mass_kg,
        quoted(&report.summary_sentence()),
    );

    let metrics_line = format!(
        "grid={}nodes/{:.1}cm bars={}/{} iterations={} ideal_mass_kg={:.6} proven_floor_kg={} gap_pct={} sized_mass_kg={:.6} wall_s={:.3}",
        report.node_count,
        report.grid_spacing_m * 100.0,
        report.members.len(),
        report.candidate_bar_count,
        report.pdhg_iterations,
        report.ideal_mass_kg,
        report
            .proven_floor_kg()
            .map_or("unproven".to_owned(), |f| format!("{f:.6}")),
        report
            .optimality_gap_pct
            .map_or("n/a".to_owned(), |g| format!("{g:.4e}")),
        report.elastic_sized_mass_kg,
        wall_s,
    );

    let receipt_hash = hash_bytes(receipt.as_bytes());
    if ledger.artifact_output_seal(&receipt_hash)?.is_some() {
        let pointer = format!("study-{}", receipt_hash.to_hex());
        return Ok(Outcome {
            pointer,
            receipt,
            summary_line: report.summary_sentence(),
            metrics_line,
        });
    }

    let versions = format!(
        "{{\"driver\":{DRIVER:?},\"crate\":{:?},\"constellation_lock\":\"{}\"}}",
        env!("CARGO_PKG_VERSION"),
        hash_bytes(include_bytes!("../../../constellation.lock")).to_hex()
    );
    let budget_json = format!(
        "{{\"wall_s\":{},\"memory_bytes\":{},\"max_iterations\":{}}}",
        file.wall_s, file.memory_bytes, file.max_iterations
    );
    let ir = format!(
        "{{\"driver\":{DRIVER:?},\"study_id\":\"{}\",\"units\":\"SI\",\"objective\":\"kg\"}}",
        file.id.to_hex()
    );
    let seed = file.seed.to_le_bytes();

    ledger.begin_write()?;
    let res = (|| -> Result<Outcome> {
        let op = ledger.begin_op(
            Some(file.id.as_bytes()),
            &ir,
            &FiveExplicits {
                seed: &seed,
                versions: &versions,
                budget: &budget_json,
                capability: "{\"ops\":[\"optimization.truss-layout\",\"certificate.outward-dual\",\"physics.frame2d\"]}",
            },
            STUDY_OP_START_T,
        )?;
        let src_art = ledger.put_artifact("study-source", file.canonical.as_bytes(), None)?;
        ledger.link(op, &src_art.hash, EdgeRole::In)?;
        for (_, kind, bytes) in artifacts {
            let art = ledger.put_artifact(kind, bytes, None)?;
            ledger.link(op, &art.hash, EdgeRole::Out)?;
        }
        let rec_art = ledger.put_artifact(RECEIPT_KIND, receipt.as_bytes(), None)?;
        ledger.link(op, &rec_art.hash, EdgeRole::Out)?;
        if ledger.artifact_output_seal(&rec_art.hash)?.is_none() {
            ledger.seal_artifact_output(&rec_art.hash, op)?;
        }
        record_study_wall_s(ledger, op, wall_s)?;
        ledger.finish_op(op, OpOutcome::Ok, None, STUDY_OP_END_T)?;
        Ok(Outcome {
            pointer: format!("study-{}", rec_art.hash.to_hex()),
            receipt,
            summary_line: report.summary_sentence(),
            metrics_line,
        })
    })();
    match res {
        Ok(out) => {
            if let Err(error) = ledger.commit() {
                let _ = ledger.rollback();
                return Err(error.into());
            }
            Ok(out)
        }
        Err(error) => {
            let _ = ledger.rollback();
            Err(error)
        }
    }
}

struct Loaded {
    hash: ContentHash,
    value: JsonValue,
    bytes: String,
}

fn load(ledger: &Ledger, pointer: &str) -> Result<Loaded> {
    let hex = pointer.strip_prefix("study-").ok_or_else(|| {
        fail(
            "cli-study-truss-pointer",
            "truss study pointer must start with `study-`",
        )
    })?;
    let hash = ContentHash::from_hex(hex)
        .ok_or_else(|| fail("cli-study-truss-pointer", "invalid study receipt hash"))?;
    let info = ledger
        .artifact_info(&hash)?
        .ok_or_else(|| fail("cli-study-truss-missing", "study receipt not found in ledger"))?;
    if info.kind != RECEIPT_KIND {
        return Err(fail(
            "cli-study-truss-kind",
            format!("expected {RECEIPT_KIND}, found {}", info.kind),
        ));
    }
    let raw = ledger
        .get_artifact_bounded(&hash, MAX_ARTIFACT_BYTES)?
        .ok_or_else(|| fail("cli-study-truss-missing", "missing receipt payload"))?;
    let text = String::from_utf8(raw)
        .map_err(|e| fail("cli-study-truss-utf8", format!("receipt is not UTF-8: {e}")))?;
    let value = JsonValue::parse(&text)
        .map_err(|e| fail("cli-study-truss-json", format!("receipt JSON invalid: {e}")))?;
    if value.str_field("schema") != Some(STUDY_RUN_RECEIPT_SCHEMA)
        || value.str_field("driver") != Some(DRIVER)
    {
        return Err(fail(
            "cli-study-truss-driver",
            "receipt does not belong to truss-layout-study-v1",
        ));
    }
    Ok(Loaded {
        hash,
        value,
        bytes: text,
    })
}

fn linked(ledger: &Ledger, value: &JsonValue, key: &str, kind: &str) -> Result<Vec<u8>> {
    let hash = value
        .str_field(key)
        .and_then(ContentHash::from_hex)
        .ok_or_else(|| fail("cli-study-truss-receipt", format!("missing {key} hash")))?;
    let info = ledger
        .artifact_info(&hash)?
        .ok_or_else(|| fail("cli-study-truss-artifact", format!("missing {kind} artifact")))?;
    if info.kind != kind {
        return Err(fail(
            "cli-study-truss-artifact",
            format!("expected {kind}, found {}", info.kind),
        ));
    }
    ledger
        .get_artifact_bounded(&hash, MAX_ARTIFACT_BYTES)?
        .ok_or_else(|| fail("cli-study-truss-artifact", format!("missing {kind} bytes")))
}

fn authority(receipt: &JsonValue) -> &'static str {
    if receipt
        .get("proven_floor_kg")
        .and_then(JsonValue::as_f64)
        .is_some()
    {
        "certified-ideal-plastic-floor-plus-elastic-sizing"
    } else {
        "elastic-sizing-without-certified-floor"
    }
}

fn render(out: Outcome, mode: OutputMode) -> CommandOutput {
    let stdout = match mode {
        OutputMode::Json => format!(
            "{{\"command\":\"study\",\"status\":\"completed\",\"run_id\":{:?},\"run\":{:?},\"summary\":{},\"metrics\":{},\"receipt\":{}}}\n",
            out.pointer,
            out.pointer,
            quoted(&out.summary_line),
            quoted(&out.metrics_line),
            out.receipt
        ),
        OutputMode::Text => format!(
            "command=study\nstatus=completed\nrun={}\nauthority={}\n{}\n{}\n",
            out.pointer,
            authority(&JsonValue::parse(&out.receipt).expect("generated truss receipt")),
            out.summary_line,
            out.metrics_line
        ),
    };
    CommandOutput {
        exit_code: exit::SUCCESS,
        stdout,
        stderr: String::new(),
    }
}

fn start(file: &TrussFileSpec, ledger_path: &Path) -> Result<Outcome> {
    let ledger = Ledger::open(
        ledger_path
            .to_str()
            .ok_or_else(|| fail("cli-study-truss-ledger-path", "ledger path is not UTF-8"))?,
    )?;
    // Idempotent re-attestation if an identical completed receipt already exists.
    for hash in retained_study_receipts(&ledger, file.id, RECEIPT_KIND)? {
        let pointer = format!("study-{}", hash.to_hex());
        if let Ok(loaded) = load(&ledger, &pointer)
            // Historical receipts can still be exported, but their gap was
            // computed from the uncorrected iterate, even when below the floor.
            && loaded.value.get("proven_ceiling_kg").is_some()
            && resolve_study_wall_s(&ledger, &loaded.hash, &loaded.value).is_ok()
        {
            let summary_line = loaded
                .value
                .str_field("summary")
                .unwrap_or("")
                .to_owned();
            return Ok(Outcome {
                pointer,
                receipt: loaded.bytes,
                summary_line,
                metrics_line: "reused=true".to_owned(),
            });
        }
    }

    let started = Instant::now();
    let gate = CancelGate::new_clock_free();
    let pool = ArenaPool::new(ArenaConfig::default());
    let (study_spec, report) = pool.scope(|arena| {
        let cx = Cx::new(
            &gate,
            arena,
            StreamKey {
                seed: file.seed,
                kernel_id: 2967,
                tile: 0,
                iteration: 0,
            },
            Budget::INFINITE,
            ExecMode::Deterministic,
        );
        let study_spec = build_study_spec(file, &cx)?;
        let report = solve_truss_study(&study_spec, &cx)
            .map_err(|e| fail("cli-study-truss-solve", e.to_string()))?;
        Ok::<_, Failure>((study_spec, report))
    })?;
    let wall_s = started.elapsed().as_secs_f64();
    persist(file, &study_spec, &report, &ledger, wall_s)
}

/// Prepared truss study model admitted by `study.run`.
pub(super) struct PreparedStudy(TrussFileSpec);

impl PreparedStudy {
    pub(super) fn parse(source: &str) -> std::result::Result<Self, String> {
        parse(source)
            .map(Self)
            .map_err(|e| format!("{}: {}", e.code, e.message))
    }

    pub(super) fn source(&self) -> &str {
        &self.0.canonical
    }

    pub(super) fn seed(&self) -> u64 {
        self.0.seed
    }

    pub(super) fn budget_limits(&self) -> (f64, u64) {
        (self.0.wall_s, self.0.memory_bytes)
    }

    pub(super) fn check_budget(&self, _text: Option<&str>) -> std::result::Result<(), String> {
        Ok(())
    }

    pub(super) fn run(
        &self,
        ledger_path: &Path,
        _override_text: Option<&str>,
        mode: OutputMode,
    ) -> CommandOutput {
        match start(&self.0, ledger_path) {
            Ok(out) => render(out, mode),
            Err(error) => failure_output("study", mode, error),
        }
    }
}

pub(crate) fn looks_like(path: &Path) -> bool {
    if path.extension().and_then(|v| v.to_str()) != Some("fsim") {
        return false;
    }
    let Ok(file) = std::fs::File::open(path) else {
        return false;
    };
    let mut bytes = Vec::new();
    if file
        .take(MAX_PROJECT_BYTES + 1)
        .read_to_end(&mut bytes)
        .is_err()
        || bytes.len() as u64 > MAX_PROJECT_BYTES
    {
        return false;
    }
    std::str::from_utf8(&bytes).is_ok_and(looks_like_source)
}

pub(super) fn looks_like_source(source: &str) -> bool {
    let Ok(root) = fs_ir::sexpr::parse(source) else {
        return false;
    };
    if root.head() != Some("fsim-study") {
        return false;
    }
    root.items().is_some_and(|items| {
        items
            .iter()
            .filter(|item| item.head() == Some("physics"))
            .filter_map(Node::items)
            .any(|items| {
                items.windows(2).any(|pair| {
                    matches!(&pair[0].kind, NodeKind::Keyword(k) if k == "type")
                        && matches!(&pair[1].kind, NodeKind::Symbol(n) | NodeKind::Str(n) if n == "truss-2d")
                })
            })
    })
}

pub(crate) fn owns_run(pointer: &str, ledger_path: &Path) -> bool {
    let Some(path_str) = ledger_path.to_str() else {
        return false;
    };
    let Ok(ledger) = Ledger::open(path_str) else {
        return false;
    };
    load(&ledger, pointer).is_ok()
}

pub(crate) fn study_path(
    path: &Path,
    ledger_path: &Path,
    override_text: Option<&str>,
    mode: OutputMode,
) -> CommandOutput {
    let result = (|| -> Result<PreparedStudy> {
        let bytes = super::read_input_snapshot(path, MAX_PROJECT_BYTES)
            .map_err(|e| fail("cli-study-truss-read", e))?;
        let text = std::str::from_utf8(&bytes)
            .map_err(|e| fail("cli-study-truss-utf8", e.to_string()))?;
        Ok(PreparedStudy(parse(text)?))
    })();
    match result {
        Ok(prepared) => prepared.run(ledger_path, override_text, mode),
        Err(error) => failure_output("study", mode, error),
    }
}

pub(crate) fn resume_path(
    pointer: &str,
    ledger_path: &Path,
    _override_text: Option<&str>,
    mode: OutputMode,
) -> CommandOutput {
    let result = (|| -> Result<Outcome> {
        let ledger = Ledger::open(
            ledger_path
                .to_str()
                .ok_or_else(|| fail("cli-study-truss-ledger-path", "ledger path is not UTF-8"))?,
        )?;
        let loaded = load(&ledger, pointer)?;
        resolve_study_wall_s(&ledger, &loaded.hash, &loaded.value)
            .map_err(|e| fail("cli-study-truss-receipt", e))?;
        let summary_line = loaded
            .value
            .str_field("summary")
            .unwrap_or("")
            .to_owned();
        Ok(Outcome {
            pointer: pointer.to_owned(),
            receipt: loaded.bytes,
            summary_line,
            metrics_line: "resumed=completed".to_owned(),
        })
    })();
    match result {
        Ok(out) => render(out, mode),
        Err(error) => failure_output("resume", mode, error),
    }
}

pub(crate) fn export(
    command: &'static str,
    pointer: &str,
    path: Option<&Path>,
    mode: OutputMode,
) -> CommandOutput {
    let result = (|| -> Result<String> {
        let path = path.filter(|v| v.is_file()).ok_or_else(|| {
            fail(
                "cli-study-truss-ledger-missing",
                "study export requires an existing ledger operand",
            )
        })?;
        let ledger = Ledger::open(
            path.to_str()
                .ok_or_else(|| fail("cli-study-truss-ledger-path", "ledger path is not UTF-8"))?,
        )?;
        let loaded = load(&ledger, pointer)?;
        let dir = path.parent().unwrap_or_else(|| Path::new("."));
        let fields: &[(&str, &str, &str)] = if command == "package" {
            &[("package", "study-package", "fspkg")]
        } else {
            &[
                ("report_html", "study-report-html", "html"),
                ("report_json", "study-report-json", "json"),
                ("drawing_svg", "study-truss-svg", "svg"),
                ("cut_list_csv", "study-truss-csv", "csv"),
                ("assembly_fsim", "study-truss-assembly", "fsim"),
            ]
        };
        let mut paths = String::new();
        for &(key, kind, ext) in fields {
            let bytes = linked(&ledger, &loaded.value, key, kind)?;
            if key == "package" {
                let text = std::str::from_utf8(&bytes)
                    .map_err(|e| fail("cli-study-truss-package", e.to_string()))?;
                let package = EvidencePackage::from_json(text)
                    .map_err(|e| fail("cli-study-truss-package", e.to_string()))?;
                if !fs_checker::check(&package).passed() {
                    return Err(fail(
                        "cli-study-truss-package",
                        "retained truss package failed structural verification",
                    ));
                }
            }
            let dest = dir.join(format!("{pointer}.{ext}"));
            crate::report::write_retained(&dest, &bytes)
                .map_err(|e| fail("cli-study-truss-export", e))?;
            let _ = write!(paths, ",{key:?}:{}", quoted(&dest.to_string_lossy()));
        }
        Ok(format!(
            "{{\"command\":{command:?},\"status\":\"ok\",\"run\":{pointer:?},\"study_status\":\"completed\",\"authority\":{:?},\"verification\":\"sealed-evidence\"{}{paths}}}\n",
            authority(&loaded.value),
            if command == "package" {
                ",\"checker\":\"pass\",\"checker_authority\":\"structural-integrity-only\""
            } else {
                ""
            }
        ))
    })();
    match result {
        Ok(mut stdout) => {
            if matches!(mode, OutputMode::Text) {
                let value = JsonValue::parse(&stdout).expect("generated truss export JSON");
                stdout = format!(
                    "command={command}\nstatus=ok\nrun={pointer}\nauthority={}\n",
                    value
                        .str_field("authority")
                        .expect("generated truss authority")
                );
                for key in [
                    "study_status",
                    "report_html",
                    "report_json",
                    "drawing_svg",
                    "cut_list_csv",
                    "assembly_fsim",
                    "package",
                    "checker",
                ] {
                    if let Some(v) = value.str_field(key) {
                        let _ = writeln!(stdout, "{key}={}", crate::escape_text(v));
                    }
                }
            }
            CommandOutput {
                exit_code: exit::SUCCESS,
                stdout,
                stderr: String::new(),
            }
        }
        Err(error) => failure_output(command, mode, error),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const FIXTURE: &str = include_str!("../../../examples/marquee/truss-cantilever-2d.fsim");

    #[test]
    fn canonical_truss_fixture_parses_and_admits() {
        assert!(looks_like_source(FIXTURE));
        let spec = parse(FIXTURE).expect("canonical truss fixture");
        assert_eq!(spec.name, "truss-cantilever-2d");
        assert_eq!(spec.supports.len(), 2);
        assert_eq!(spec.load_cases.len(), 1);
        assert!(!spec.catalog.is_empty());
    }
}
