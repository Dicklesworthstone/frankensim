//! `frankensim cooling-cht <scene.json>`: file-driven voxel conjugate heat
//! transfer. An explicit experimental JSON workflow (like `cooling-network`),
//! not a `.fsim` or ledger-backed solve: the scene declares a box domain at
//! one voxel size, solid boxes with conductivities, heat-source boxes, and
//! one flow/thermal rule per domain face; the command solves steady laminar
//! flow by finite-volume SIMPLEC (forced convection) or SIMPLEC with the
//! Boussinesq force (natural/mixed convection, when `gravity_m_s2` is
//! declared) and the conservative conjugate energy equation over fluid and
//! solid cells (fs-lbm `conjugate`).

mod convection;
mod convergence;
mod endpoint;
mod findings;
mod material;
mod sgs;
pub(crate) mod study;

use std::ffi::OsString;
use std::fmt::{self, Write as _};
use std::fs::File;
use std::io::Read;
use std::time::{Duration, Instant};

use crate::material_state_input::JsonValue as J;
use crate::{CommandOutput, exit};
use fs_exec::CancelGate;
use fs_geom::Point3;
use fs_io::stl::read_stl;
use fs_lbm::Face3;
use fs_lbm::conjugate::{
    Boussinesq, ChtError, CompactComponent, CompactHeatStorage, CompactHeatStorageLaw,
    ContactResistance, EnergySolution, FacePatch, FanCurve, FanInlet, FlowResistance,
    FluidProperties, FvBoundary, FvBuoyancyConfig, FvFlow, FvSgsConfig, InternalFan,
    RadiationConfig, SimpleConfig, SolidMaterial, ThermalFace, ThermalSetup, TimeScheme,
    TransientConfig, Turbulence, UnsteadyConfig, Voxel, VoxelDomain, fv_natural_convection,
    march_conjugate, march_conjugate_implicit_buoyancy, march_conjugate_with_sgs,
    march_conjugate_with_sgs_implicit_buoyancy, march_energy, simple_flow, simple_unsteady,
    solve_energy, solve_energy_radiating,
};
use fs_material::thermal::transport::storage::{
    MAX_TABULATED_HEAT_STORAGE_KNOTS, TabulatedHeatStorage,
};
use fs_rep_mesh::{Soup, WindingOctree, winding_exact};

const MAX_INPUT_BYTES: u64 = 16 * 1024 * 1024;
const MAX_CELLS: usize = 4_000_000;
const MAX_STL_BYTES: u64 = 256 * 1024 * 1024;
const SCHEMA: &str = "frankensim.cooling-cht.v1";
const RESULT_SCHEMA: &str = "frankensim.cooling-cht.result.v1";
const NO_CLAIM: &str = "constant-property incompressible flow (steady, or marched when declared) on a staircase voxel grid, uniform or graded, at one declared resolution (no mesh-convergence claim; a grid_convergence block measures one); Boussinesq buoyancy only when gravity is declared; turbulence through optional equilibrium LVEL or explicit transient Smagorinsky/WALE (exploration only; no resolved turbulent spectrum, transition or turbulent DNS qualification); temperature dependence through declared solid conductivity and volumetric heat-capacity tables and compact junction heat-capacity tables (fluid properties constant); ordinary solid storage integrates capacity over temperature at fixed reference voxel volume; compact models use one junction temperature and require an explicit total heat_capacity_j_k or bounded heat_capacity_table_j_k for energy marches; tabulated storage integrates the declared heat capacity without extrapolation or inferred latent heat (occupied compact cells add no separate volumetric storage); radiation only between gray diffuse exposed solid faces and to the surroundings seen through openings, inlets and fans (Monte Carlo exchange factors on face patches; walls and non-emitting solids scatter all of it back, symmetry planes mirror it; transparent air); selected spatial convection schemes do not change temporal order or establish general multidimensional accuracy; Estimated numerical evidence, not validated hardware or a ledger-backed .fsim run";
const HELP: &str = "Usage: frankensim [--json] cooling-cht <scene.json|scene.fsim> [--ledger <ledger.db>] [--emit-fsim <out.fsim>]\n\nSolve steady voxel conjugate heat transfer: finite-volume SIMPLEC airflow\n(forced, or natural/mixed with the Boussinesq force when gravity_m_s2 is\ndeclared) and one conservative energy equation over fluid and solid cells.\nPass --ledger <ledger.db> to record inputs, deterministic outputs, Five\nExplicits and a sealed format-9 EvidencePackage in fs-ledger (checkable by\nfs-checker, auditable via replay-audit and lineage, exportable via package).\nPass --emit-fsim <out.fsim> to emit a lossless BLAKE3-bound canonical .fsim\nS-expression IR (which cooling-cht also accepts directly as input).\nThe scene declares size_m and voxel_m, a fluid (\"dry-air-300k\" or explicit\nproperties), materials (isotropic k or [kx, ky, kz], optionally with one\nconductivity_table or three absolute x/y/z axis_conductivity_tables), contacts (interface\nresistance_m2_k_w between two materials), solids (boxes, or closed STL meshes placed by\nscale and offset_m; later solids override earlier ones),\nheat-source boxes (power spread over the solid cells they cover), and one\nrule per face x-, x+, y-, y+, z-, z+: inlet (velocity_m_s, temperature_k),\nfan (curve [[flow_m3_s, pressure_pa], ...], temperature_k; the flow is the\noperating point against the system), opening (ambient_k, optional signed\nstatic gauge pressure_pa defaulting to zero; flow either way), symmetry, or wall\n(adiabatic, or temperature_k, heat_flux_w_m2, or htc_w_m2_k with ambient_k).\nOpening pressures share one reference, relative to reference hydrostatics\nwhen buoyancy is enabled; they do not set absolute gas pressure or density.\nMissing faces are adiabatic walls. A material emissivity enables gray\nsurface radiation between emitting faces and to the surroundings seen\nthrough openings, inlets and fans (Monte Carlo exchange factors; walls\nand non-emitting solids scatter it back and symmetry planes mirror it;\nradiation {rays_per_face, seed,\nsurface_exchange (default true), patch_size (default 4)}).\nsolver.turbulence \"lvel\" adds the LVEL algebraic eddy viscosity (and its\nturbulent conductivity) for transitional/turbulent fan-driven flow.\ninternal_fans (axis, at_m on an interior voxel face, direction \"+\"/\"-\",\nmin_m/max_m transverse extent, curve) raise the pressure across a plane;\nresistances are grilles (axis, at_m, min_m/max_m, loss_coefficient or\nfree_area_ratio) or porous blocks (min_m/max_m, permeability_m2 and\ninertial_per_m, scalar or per axis).\nA solid may be a plate-fin heatsink (heatsink {base_min_m, base_size_m,\nfin_count, fin_thickness_m, fin_height_m, fins_along}). A study block\n(parameters [{name, path, values}], objective {minimize}, constraints\n[{quantity, min, max}]) evaluates every combination of the values and ranks\nthe variants; quantities are max_solid_temperature_k, source:<name>,\ncomponent:<name>, internal_fan:<name>, fan_flow_m3_s and inflow_m3_s.\nA grid_convergence block {splits: [a, b, c]} solves the scene with every\ncell split a, b and c ways per axis and reports each quantity's observed\norder, Richardson extrapolation and GCI band.\ncomponents are JEDEC two-resistor compact models (min_m/max_m box,\nboard_side, power_w, junction_to_case_k_w, junction_to_board_k_w): the box\nblocks flow and the junction reaches the case top and board through the\ntwo resistors. Transient energy marches require either positive total\nheat_capacity_j_k or heat_capacity_table_j_k, never both. The table declares\n2..4096 [temperature_k, capacity_j_k] pairs with positive finite values and\nincreasing temperatures. Its exact integral owns junction storage only\nwithin the declared temperature span; extrapolation refuses. Without either\ncapacity declaration the model is steady-only.\nOrdinary solid materials may declare volumetric_heat_capacity_j_m3_k\nor volumetric_heat_capacity_table_j_m3_k, never both. The table contains\n2..4096 [temperature_k, capacity_j_m3_k] pairs with positive finite values\nand increasing temperatures. Storage integrates this curve at fixed voxel\nvolume; initial and accepted temperatures must stay within its span.\nNo density, latent heat or source measurement is inferred from a table.\nOptional transient (time_step_s, steps,\npower_schedule [[time_s, scale], ...], initial_temperature_k) marches the\nenergy equation over the steady forced flow (resolved solid materials\nthen need constant or tabulated volumetric capacity; compact boxes use their\njunction heat capacity); with flow \"unsteady\" (scheme \"bdf2\" or\n\"backward-euler\", inner_iterations, inner_tolerance, inlet_schedule) the\nflow marches with it from rest, buoyant when gravity is declared; energy\n\"steady-on-mean-flow\" instead solves the steady energy equation (with any\nradiation) on the march's time-averaged fluxes. Request schema: frankensim.cooling-cht.v1.\nA field that is not read where it stands is refused with its place.\nResults are Estimated single-resolution numerical evidence.\n";

type Result<T> = std::result::Result<T, Failure>;

#[derive(Debug)]
struct Failure {
    code: &'static str,
    message: String,
}

impl fmt::Display for Failure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.code, self.message)
    }
}

fn bad(message: impl Into<String>) -> Failure {
    Failure {
        code: "cooling-cht-input",
        message: message.into(),
    }
}

fn solver_failure(error: &ChtError) -> Failure {
    let code = match error {
        ChtError::Cancelled => "cooling-cht-cancelled",
        ChtError::FlowNotSteady { .. } => "cooling-cht-not-steady",
        ChtError::InvalidInput { .. } | ChtError::InvalidDomain { .. } => "cooling-cht-input",
        _ => "cooling-cht-solve",
    };
    Failure {
        code,
        message: error.to_string(),
    }
}

fn quote(s: &str) -> String {
    let mut out = String::from("\"");
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c < '\u{20}' => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

/// A finite number, or `null` (a quantity the scene does not have, such as
/// a solid temperature without solids).
fn num_or_null(value: f64) -> String {
    if value.is_finite() {
        value.to_string()
    } else {
        "null".into()
    }
}

fn num(value: f64) -> Result<String> {
    if value.is_finite() {
        Ok(value.to_string())
    } else {
        Err(Failure {
            code: "cooling-cht-solve",
            message: "nonfinite result cannot be published as JSON".into(),
        })
    }
}

fn field<'a>(object: &'a J, key: &str, at: &str) -> Result<&'a J> {
    object
        .get(key)
        .ok_or_else(|| bad(format!("{at}.{key} is required")))
}

fn number(object: &J, key: &str, at: &str) -> Result<f64> {
    let value = field(object, key, at)?
        .as_f64()
        .ok_or_else(|| bad(format!("{at}.{key} must be a number")))?;
    if value.is_finite() {
        Ok(value)
    } else {
        Err(bad(format!("{at}.{key} must be finite")))
    }
}

fn optional_number(object: &J, key: &str, at: &str) -> Result<Option<f64>> {
    match object.get(key) {
        None => Ok(None),
        Some(_) => number(object, key, at).map(Some),
    }
}

fn vec3(object: &J, key: &str, at: &str) -> Result<[f64; 3]> {
    let items = field(object, key, at)?
        .as_array()
        .filter(|items| items.len() == 3)
        .ok_or_else(|| bad(format!("{at}.{key} must be a 3-vector")))?;
    let mut out = [0.0; 3];
    for (slot, item) in out.iter_mut().zip(items) {
        *slot = item
            .as_f64()
            .filter(|v| v.is_finite())
            .ok_or_else(|| bad(format!("{at}.{key} entries must be finite numbers")))?;
    }
    Ok(out)
}

/// Refuses a name that is not read in this object: a misspelt one would otherwise change the answer
/// without a word.
fn only(object: &J, at: &str, names: &[&str]) -> Result<()> {
    let entries = object
        .as_object()
        .ok_or_else(|| bad(format!("{at} must be an object")))?;
    match entries
        .iter()
        .find(|(key, _)| !names.contains(&key.as_str()))
    {
        None => Ok(()),
        Some((key, _)) => Err(bad(format!(
            "{at} has a field {key:?} that is not used here; the fields are {}",
            names.join(", ")
        ))),
    }
}

/// The array under `key` (absent: empty).
fn array_of<'a>(object: &'a J, key: &str) -> Result<&'a [J]> {
    match object.get(key) {
        None => Ok(&[]),
        Some(value) => value
            .as_array()
            .ok_or_else(|| bad(format!("{key} must be an array"))),
    }
}

/// A fan characteristic `curve: [[flow_m3_s, pressure_pa], ...]`.
fn fan_curve(rule: &J, at: &str) -> Result<FanCurve> {
    let points = field(rule, "curve", at)?
        .as_array()
        .ok_or_else(|| {
            bad(format!(
                "{at}.curve must be [[flow_m3_s, pressure_pa], ...]"
            ))
        })?
        .iter()
        .map(|point| {
            point
                .as_array()
                .filter(|pair| pair.len() == 2)
                .and_then(|pair| Some((pair[0].as_f64()?, pair[1].as_f64()?)))
                .ok_or_else(|| {
                    bad(format!(
                        "{at}.curve entries must be [flow_m3_s, pressure_pa]"
                    ))
                })
        })
        .collect::<Result<Vec<_>>>()?;
    FanCurve::new(&points).map_err(|e| bad(format!("{at}.curve: {e}")))
}

/// A number or a 3-vector under `key` (absent: `default` on every axis).
fn per_axis(object: &J, key: &str, at: &str, default: f64) -> Result<[f64; 3]> {
    match object.get(key) {
        None => Ok([default; 3]),
        Some(value) if value.as_f64().is_some() => Ok([number(object, key, at)?; 3]),
        Some(_) => vec3(object, key, at),
    }
}

/// The scene's Cartesian grid: uniform (`voxel_m`) or graded per axis
/// (`grid` zones).
#[derive(Debug, Clone)]
struct Grid {
    widths: [Vec<f64>; 3],
    faces: [Vec<f64>; 3],
    centres: [Vec<f64>; 3],
    /// The uniform spacing, when uniform.
    uniform: Option<f64>,
    min_width: f64,
}

impl Grid {
    fn from_widths(widths: [Vec<f64>; 3]) -> Self {
        let faces = widths.clone().map(|list| {
            let mut faces = vec![0.0];
            for w in list {
                faces.push(faces.last().copied().unwrap_or(0.0) + w);
            }
            faces
        });
        let centres = faces
            .clone()
            .map(|f| f.windows(2).map(|w| 0.5 * (w[0] + w[1])).collect());
        let first = widths[0][0];
        let uniform = widths
            .iter()
            .all(|list| list.iter().all(|w| *w == first))
            .then_some(first);
        let min_width = widths
            .iter()
            .flatten()
            .fold(f64::INFINITY, |m, w| m.min(*w));
        Self {
            widths,
            faces,
            centres,
            uniform,
            min_width,
        }
    }

    fn dims(&self) -> [usize; 3] {
        [0, 1, 2].map(|a| self.widths[a].len())
    }

    fn length(&self, axis: usize) -> f64 {
        *self.faces[axis].last().expect("non-empty axis")
    }

    /// Cells of `axis` whose tie-shifted centres lie in `[min, max)`.
    fn span(&self, axis: usize, min: f64, max: f64) -> (usize, usize) {
        let tie = 1e-6 * self.min_width;
        let centres = &self.centres[axis];
        let first = |edge: f64| centres.partition_point(|c| c + tie < edge);
        (first(min), first(max))
    }

    /// The face plane of `axis` at coordinate `at` (within 1e-6 of the
    /// smallest width).
    fn plane(&self, axis: usize, at: f64) -> Option<usize> {
        let faces = &self.faces[axis];
        let i = faces.partition_point(|f| *f < at - 1e-6 * self.min_width);
        (i < faces.len() && (faces[i] - at).abs() <= 1e-6 * self.min_width).then_some(i)
    }

    /// The cell of `axis` containing coordinate `v`.
    fn locate(&self, axis: usize, v: f64) -> usize {
        self.faces[axis]
            .partition_point(|f| *f <= v)
            .clamp(1, self.widths[axis].len())
            - 1
    }

    fn domain(
        &self,
        occupancy: impl FnMut([f64; 3]) -> Voxel,
    ) -> std::result::Result<VoxelDomain, ChtError> {
        match self.uniform {
            Some(dx) => {
                let [nx, ny, nz] = self.dims();
                VoxelDomain::from_fn(nx, ny, nz, dx, occupancy)
            }
            None => VoxelDomain::graded_from_fn(self.widths.clone(), occupancy),
        }
    }
}

/// Cell ranges `lo..hi` of a box (each non-empty) in the grid.
fn cell_box(region: &Aabb, grid: &Grid, at: &str) -> Result<([usize; 3], [usize; 3])> {
    let (mut lo, mut hi) = ([0; 3], [0; 3]);
    for a in 0..3 {
        (lo[a], hi[a]) = grid.span(a, region.min[a], region.max[a]);
        if lo[a] >= hi[a] {
            return Err(bad(format!(
                "{at}: the box covers no voxel centre on axis {a}"
            )));
        }
    }
    Ok((lo, hi))
}

/// An interior face patch: `axis` ("x", "y", "z"), the plane `at_m` (on a
/// voxel face strictly inside the domain), and the transverse extent of the
/// box `min_m`/`max_m` (its entries along `axis` are ignored).
fn face_patch(item: &J, grid: &Grid, at: &str) -> Result<FacePatch> {
    let dims = grid.dims();
    let axis = match item.str_field("axis") {
        Some("x") => 0,
        Some("y") => 1,
        Some("z") => 2,
        _ => return Err(bad(format!("{at}.axis must be \"x\", \"y\" or \"z\""))),
    };
    let index = grid
        .plane(axis, number(item, "at_m", at)?)
        .filter(|&i| i >= 1 && i < dims[axis])
        .ok_or_else(|| {
            bad(format!(
                "{at}.at_m must lie on a voxel face strictly inside the domain"
            ))
        })?;
    let mut min = vec3(item, "min_m", at)?;
    let mut max = vec3(item, "max_m", at)?;
    // The normal extent is irrelevant: give the box one full cell there.
    min[axis] = 0.0;
    max[axis] = grid.faces[axis][1];
    let (lo, hi) = cell_box(&Aabb { min, max }, grid, at)?;
    Ok(FacePatch {
        axis,
        index,
        lo,
        hi,
    })
}

/// A plate-fin heatsink: a base box `base_min_m` + `base_size_m` and
/// `fin_count` plates of `fin_thickness_m` standing `fin_height_m` on its
/// top (+z), running along `fins_along` (`"x"` or `"y"`) and spread evenly
/// across the other horizontal axis (the outer fins flush with the base
/// edges). Every fin must cover voxel centres and every gap must keep a
/// fluid voxel, so a design the grid cannot represent refuses.
fn plate_fin_heatsink(item: &J, grid: &Grid, at: &str) -> Result<Vec<Aabb>> {
    only(
        item,
        at,
        &[
            "base_min_m",
            "base_size_m",
            "fin_count",
            "fin_thickness_m",
            "fin_height_m",
            "fins_along",
        ],
    )?;
    let origin = vec3(item, "base_min_m", at)?;
    let size = vec3(item, "base_size_m", at)?;
    let count = number(item, "fin_count", at)?;
    let thickness = number(item, "fin_thickness_m", at)?;
    let height = number(item, "fin_height_m", at)?;
    if size.iter().any(|v| *v <= 0.0)
        || !(1.0..=1000.0).contains(&count)
        || count.fract() != 0.0
        || thickness <= 0.0
        || height <= 0.0
    {
        return Err(bad(format!(
            "{at}: base_size_m, fin_thickness_m and fin_height_m must be positive and fin_count a whole number in 1..=1000"
        )));
    }
    // The axis the fins are spread across (they run along the other).
    let across = match item.str_field("fins_along") {
        None | Some("x") => 1,
        Some("y") => 0,
        Some(_) => return Err(bad(format!("{at}.fins_along must be \"x\" or \"y\""))),
    };
    let count = count as usize;
    if thickness * count as f64 > size[across] + 1e-12 {
        return Err(bad(format!(
            "{at}: {count} fins of {thickness} m do not fit the base"
        )));
    }
    let mut parts = vec![Aabb {
        min: origin,
        max: [0, 1, 2].map(|a| origin[a] + size[a]),
    }];
    let pitch = if count > 1 {
        (size[across] - thickness) / (count - 1) as f64
    } else {
        0.0
    };
    let mut previous_end: Option<f64> = None;
    for i in 0..count {
        let start = if count > 1 {
            origin[across] + i as f64 * pitch
        } else {
            origin[across] + 0.5 * (size[across] - thickness)
        };
        let mut min = origin;
        let mut max = [0, 1, 2].map(|a| origin[a] + size[a]);
        min[across] = start;
        max[across] = start + thickness;
        min[2] = origin[2] + size[2];
        max[2] = min[2] + height;
        let (lo, hi) = grid.span(across, min[across], max[across]);
        if lo >= hi {
            return Err(bad(format!(
                "{at}: fin {i} ({thickness} m) covers no voxel centre on this grid"
            )));
        }
        if let Some(end) = previous_end {
            let (gap_lo, gap_hi) = grid.span(across, end, start);
            if gap_lo >= gap_hi {
                return Err(bad(format!(
                    "{at}: the gap before fin {i} holds no fluid voxel on this grid (fins merge)"
                )));
            }
        }
        previous_end = Some(start + thickness);
        parts.push(Aabb { min, max });
    }
    Ok(parts)
}

/// A graded grid: per axis (`x`, `y`, `z`) a list of zones `{"to_m",
/// "voxel_m"}` from the previous zone's end (0 first), each a whole number
/// of uniform cells.
fn parse_grid(value: &J, root: &J) -> Result<Grid> {
    if value.get("voxel_m").is_some() {
        return parse_refined_grid(value, root);
    }
    only(value, "grid", &["x", "y", "z"])?;
    let mut widths = [Vec::new(), Vec::new(), Vec::new()];
    for (a, key) in ["x", "y", "z"].iter().enumerate() {
        let at = format!("grid.{key}");
        let zones = value
            .get(key)
            .and_then(J::as_array)
            .filter(|z| !z.is_empty())
            .ok_or_else(|| {
                bad(format!(
                    "{at} must be a non-empty array of {{to_m, voxel_m}} zones"
                ))
            })?;
        let mut from = 0.0f64;
        for (i, zone) in zones.iter().enumerate() {
            let zat = format!("{at}[{i}]");
            only(zone, &zat, &["to_m", "voxel_m"])?;
            let to = number(zone, "to_m", &zat)?;
            let voxel = number(zone, "voxel_m", &zat)?;
            if !(to > from) || !(voxel > 0.0) {
                return Err(bad(format!(
                    "{zat}: to_m must increase and voxel_m be positive"
                )));
            }
            let cells = (to - from) / voxel;
            let rounded = cells.round();
            if rounded < 1.0 || (cells - rounded).abs() > 1e-6 * rounded.max(1.0) {
                return Err(bad(format!(
                    "{zat}: the zone {from}..{to} m is not a whole number of {voxel} m voxels"
                )));
            }
            let width = (to - from) / rounded;
            widths[a].extend(std::iter::repeat_n(width, rounded as usize));
            from = to;
        }
    }
    if widths.iter().map(Vec::len).product::<usize>() > MAX_CELLS {
        return Err(Failure {
            code: "cooling-cht-budget",
            message: format!(
                "{} cells exceed the {MAX_CELLS}-cell cap",
                widths.iter().map(Vec::len).product::<usize>()
            ),
        });
    }
    Ok(Grid::from_widths(widths))
}

/// A refined grid: `size_m` at the scene root, a coarse `voxel_m`, and
/// `refine` boxes `{"min_m", "max_m", "voxel_m"}`. Each axis breaks at the
/// domain ends and every box edge; an interval takes the finest spacing of
/// the boxes covering it on that axis (the coarse one otherwise), rounded
/// up to whole cells. A Cartesian grid refines whole planes: a box refines
/// its slab on each axis.
fn parse_refined_grid(value: &J, root: &J) -> Result<Grid> {
    only(value, "grid", &["voxel_m", "refine"])?;
    let size = vec3(root, "size_m", "scene")?;
    let coarse = number(value, "voxel_m", "grid")?;
    if !(coarse > 0.0) || size.iter().any(|l| !(*l > 0.0)) {
        return Err(bad("grid.voxel_m and size_m must be positive"));
    }
    let mut boxes = Vec::new();
    for (i, item) in array_of(value, "refine")?.iter().enumerate() {
        let at = format!("grid.refine[{i}]");
        only(item, &at, &["min_m", "max_m", "voxel_m"])?;
        let region = Aabb::parse(item, &at)?;
        let voxel = number(item, "voxel_m", &at)?;
        if !(voxel > 0.0) {
            return Err(bad(format!("{at}.voxel_m must be positive")));
        }
        boxes.push((region, voxel));
    }
    let mut widths = [Vec::new(), Vec::new(), Vec::new()];
    for a in 0..3 {
        let mut cuts = vec![0.0, size[a]];
        for (region, _) in &boxes {
            for v in [region.min[a], region.max[a]] {
                if v > 0.0 && v < size[a] {
                    cuts.push(v);
                }
            }
        }
        cuts.sort_by(f64::total_cmp);
        cuts.dedup_by(|x, y| (*x - *y).abs() <= 1e-12 * size[a]);
        for pair in cuts.windows(2) {
            let (from, to) = (pair[0], pair[1]);
            let middle = 0.5 * (from + to);
            let spacing = boxes
                .iter()
                .filter(|(r, _)| r.min[a] <= middle && middle < r.max[a])
                .map(|(_, v)| *v)
                .fold(coarse, f64::min);
            let cells = ((to - from) / spacing * (1.0 - 1e-9)).ceil().max(1.0);
            widths[a].extend(std::iter::repeat_n((to - from) / cells, cells as usize));
        }
    }
    if widths.iter().map(Vec::len).product::<usize>() > MAX_CELLS {
        return Err(Failure {
            code: "cooling-cht-budget",
            message: format!(
                "{} cells exceed the {MAX_CELLS}-cell cap",
                widths.iter().map(Vec::len).product::<usize>()
            ),
        });
    }
    Ok(Grid::from_widths(widths))
}

/// An axis-aligned box `[min, max)` in metres.
#[derive(Debug, Clone, Copy)]
struct Aabb {
    min: [f64; 3],
    max: [f64; 3],
}

impl Aabb {
    fn parse(object: &J, at: &str) -> Result<Self> {
        let min = vec3(object, "min_m", at)?;
        let max = vec3(object, "max_m", at)?;
        if (0..3).any(|a| min[a] >= max[a]) {
            return Err(bad(format!(
                "{at}: min_m must be below max_m on every axis"
            )));
        }
        Ok(Self { min, max })
    }

    /// Membership of a query point (see [`probe`]).
    fn contains(&self, q: [f64; 3]) -> bool {
        (0..3).all(|a| q[a] >= self.min[a] && q[a] < self.max[a])
    }
}

/// The point at which a voxel centre's membership is evaluated: the centre
/// moved up by `tie` (a tiny fraction of the voxel) on every axis, so a box
/// edge or mesh face lying exactly on a centre deterministically takes the
/// voxel at a box's min edge and leaves the one at its max edge, whatever
/// the rounding of decimal coordinates.
fn probe(centre: [f64; 3], tie: f64) -> [f64; 3] {
    centre.map(|v| v + tie)
}

/// A closed triangle mesh placed by `world = scale * stl + offset`; inside
/// is the robust generalized winding number above one half.
struct MeshSolid {
    soup: Soup,
    tree: Option<WindingOctree>,
    scale: f64,
    offset: [f64; 3],
    bounds: Aabb,
}

/// Triangle count above which classification uses the dipole octree
/// instead of the exact solid-angle sum.
const EXACT_WINDING_TRIANGLES: usize = 4096;

impl MeshSolid {
    fn load(item: &J, at: &str, base: &std::path::Path) -> Result<Self> {
        let path = base.join(
            item.str_field("stl")
                .ok_or_else(|| bad(format!("{at}.stl must be a path string")))?,
        );
        let scale = optional_number(item, "scale", at)?.unwrap_or(1.0);
        if scale <= 0.0 {
            return Err(bad(format!("{at}.scale must be positive")));
        }
        let offset = match item.get("offset_m") {
            None => [0.0; 3],
            Some(_) => vec3(item, "offset_m", at)?,
        };
        let mut bytes = Vec::new();
        File::open(&path)
            .and_then(|file| file.take(MAX_STL_BYTES + 1).read_to_end(&mut bytes))
            .map_err(|e| bad(format!("{at}: cannot read {}: {e}", path.display())))?;
        if bytes.len() as u64 > MAX_STL_BYTES {
            return Err(bad(format!("{at}: STL exceeds {MAX_STL_BYTES} bytes")));
        }
        let soup = read_stl(&bytes).map_err(|e| bad(format!("{at}: {}: {e:?}", path.display())))?;
        if soup.triangles.is_empty() {
            return Err(bad(format!("{at}: STL has no triangles")));
        }
        let mut bounds = Aabb {
            min: [f64::INFINITY; 3],
            max: [f64::NEG_INFINITY; 3],
        };
        for p in &soup.positions {
            for (a, v) in [p.x, p.y, p.z].into_iter().enumerate() {
                bounds.min[a] = bounds.min[a].min(v);
                bounds.max[a] = bounds.max[a].max(v);
            }
        }
        let tree = (soup.triangles.len() > EXACT_WINDING_TRIANGLES)
            .then(|| WindingOctree::build(&soup, 2.0));
        Ok(Self {
            soup,
            tree,
            scale,
            offset,
            bounds,
        })
    }

    fn contains(&self, q: [f64; 3]) -> bool {
        let local = [0, 1, 2].map(|a| (q[a] - self.offset[a]) / self.scale);
        if (0..3).any(|a| local[a] < self.bounds.min[a] || local[a] > self.bounds.max[a]) {
            return false;
        }
        let point = Point3 {
            x: local[0],
            y: local[1],
            z: local[2],
        };
        match &self.tree {
            Some(tree) => tree.inside(&self.soup, point),
            None => winding_exact(&self.soup, point) > 0.5,
        }
    }
}

enum Shape {
    Box(Aabb),
    Mesh(Box<MeshSolid>),
}

impl Shape {
    fn contains(&self, q: [f64; 3]) -> bool {
        match self {
            Self::Box(region) => region.contains(q),
            Self::Mesh(mesh) => mesh.contains(q),
        }
    }
}

#[derive(Debug)]
struct Source {
    name: String,
    power_w: f64,
    region: Aabb,
}

#[derive(Debug, Clone, Copy)]
enum FaceRule {
    Inlet {
        velocity: [f64; 3],
        temperature: f64,
    },
    Fan {
        curve: FanCurve,
        temperature: f64,
    },
    Opening {
        ambient: f64,
        /// Signed static gauge pressure, shared with the flow's reference.
        pressure: f64,
    },
    Symmetry,
    Wall(ThermalFace),
}

struct Scene {
    /// The smallest cell width (the uniform spacing on a uniform grid).
    dx: f64,
    grid: Grid,
    fluid: FluidProperties,
    fluid_source: Option<material::FluidSource>,
    fluid_enthalpy: Option<material::enthalpy::Input>,
    materials: Vec<SolidMaterial>,
    solid_sources: Vec<material::SolidSource>,
    contacts: Vec<ContactResistance>,
    solids: Vec<(u16, Shape)>,
    sources: Vec<Source>,
    faces: [FaceRule; 6],
    gravity: Option<[f64; 3]>,
    expansion: Option<f64>,
    reference: Option<f64>,
    tolerance: f64,
    convection: convection::Selection,
    turbulence: Turbulence,
    /// One gradient-diffusion heat law shared by flow, heat, exports and studies.
    turbulent_prandtl: f64,
    /// Explicit transient resolved-gradient closure; never a steady default.
    sgs: Option<FvSgsConfig>,
    /// Named fans inside the domain.
    internal_fans: Vec<(String, InternalFan)>,
    /// Grilles and porous blocks.
    resistances: Vec<FlowResistance>,
    /// Named two-resistor compact components.
    components: Vec<(String, CompactComponent)>,
    /// Authored junction storage laws, in increasing component-index order.
    compact_heat_storage: Vec<CompactHeatStorage>,
    max_iterations: usize,
    wall_seconds: f64,
    transient: Option<Transient>,
    /// Emissivity per material (all zero: no radiation).
    emissivity: Vec<f64>,
    /// Whether any material says something about its emissivity, 0 included.
    emissivity_declared: bool,
    /// Surface-to-surface exchange (else escape to the surroundings only)
    /// and its patch tile edge, in faces.
    surface_exchange: bool,
    patch_size: usize,
    /// Rays per exposed face and stream seed of the radiation estimate.
    rays_per_face: usize,
    ray_seed: u64,
    /// `output.vtk`: a VTK rectilinear-grid file of the fields, resolved
    /// against the scene's directory.
    vtk: Option<std::path::PathBuf>,
    /// Named probe points, metres.
    probes: Vec<(String, [f64; 3])>,
}

/// A backward-Euler march of the energy equation over the converged steady
/// flow, with every source scaled by a piecewise-linear schedule.
struct Transient {
    time_step_s: f64,
    steps: usize,
    initial_temperature_k: Option<f64>,
    /// `(time s, power scale)`, increasing time; constant beyond the ends.
    schedule: Vec<(f64, f64)>,
    /// `flow: "unsteady"`: march the flow with the energy (else the energy
    /// marches over the steady flow).
    unsteady: Option<UnsteadyOptions>,
    /// Nonlinear solid conductivity and integrated heat-storage acceptance.
    solid_storage: Option<fs_lbm::material::conjugate::buoyant::SolidThermalConfig>,
    /// Optional nonlinear flow/heat closure at each physical time level.
    endpoint_coupling: Option<fs_lbm::conjugate::MaterialEndpointConfig>,
}

/// Controls of the unsteady flow march.
struct UnsteadyOptions {
    scheme: TimeScheme,
    inner_iterations: usize,
    inner_tolerance: f64,
    /// `(time s, inlet velocity scale)`, like the power schedule.
    inlet_schedule: Vec<(f64, f64)>,
    /// `energy: "steady-on-mean-flow"`: march the flow only, then solve the
    /// steady energy equation on its time-averaged fluxes.
    mean_flow_energy: bool,
}

/// A piecewise-linear `[[time_s, scale], ...]` schedule (increasing times).
fn parse_schedule(value: Option<&J>, key: &str) -> Result<Vec<(f64, f64)>> {
    let mut schedule = Vec::new();
    if let Some(points) = value {
        for point in points
            .as_array()
            .ok_or_else(|| bad(format!("transient.{key} must be [[time_s, scale], ...]")))?
        {
            let pair = point
                .as_array()
                .filter(|pair| pair.len() == 2)
                .and_then(|pair| Some((pair[0].as_f64()?, pair[1].as_f64()?)))
                .filter(|(t, k)| t.is_finite() && k.is_finite())
                .ok_or_else(|| bad(format!("transient.{key} entries must be [time_s, scale]")))?;
            if schedule
                .last()
                .is_some_and(|&(t, _): &(f64, f64)| pair.0 <= t)
            {
                return Err(bad(format!("transient.{key} times must increase")));
            }
            schedule.push(pair);
        }
    }
    Ok(schedule)
}

/// Linear interpolation in `schedule`, constant beyond the ends (1 when
/// empty).
fn interpolate(schedule: &[(f64, f64)], time: f64) -> f64 {
    let Some(&(t0, k0)) = schedule.first() else {
        return 1.0;
    };
    if time <= t0 {
        return k0;
    }
    for pair in schedule.windows(2) {
        let ((ta, ka), (tb, kb)) = (pair[0], pair[1]);
        if time <= tb {
            return ka + (kb - ka) * (time - ta) / (tb - ta);
        }
    }
    schedule.last().map_or(1.0, |&(_, k)| k)
}

impl Transient {
    const MAX_STEPS: usize = 100_000;

    fn parse(value: &J) -> Result<Self> {
        let at = "transient";
        let mut names = vec![
            "time_step_s",
            "steps",
            "initial_temperature_k",
            "power_schedule",
            "flow",
            "solid_storage",
            "endpoint_coupling",
        ];
        let of_the_flow = [
            "scheme",
            "inner_iterations",
            "inner_tolerance",
            "inlet_schedule",
            "energy",
        ];
        if value.str_field("flow") == Some("unsteady") {
            names.extend(of_the_flow);
        } else if let Some(name) = of_the_flow
            .into_iter()
            .find(|name| value.get(name).is_some())
        {
            return Err(bad(format!(
                "transient.{name} requires transient.flow: \"unsteady\""
            )));
        }
        only(value, at, &names)?;
        let time_step_s = number(value, "time_step_s", at)?;
        let steps = number(value, "steps", at)?;
        if time_step_s <= 0.0
            || steps < 1.0
            || steps > Self::MAX_STEPS as f64
            || steps.fract() != 0.0
        {
            return Err(bad(format!(
                "transient needs time_step_s > 0 and a whole number of steps in 1..={}",
                Self::MAX_STEPS
            )));
        }
        let schedule = parse_schedule(value.get("power_schedule"), "power_schedule")?;
        let unsteady = match value.str_field("flow") {
            None | Some("frozen") => None,
            Some("unsteady") => {
                let scheme = match value.str_field("scheme") {
                    None | Some("bdf2") => TimeScheme::Bdf2,
                    Some("backward-euler") => TimeScheme::BackwardEuler,
                    Some(other) => {
                        return Err(bad(format!(
                            "transient.scheme must be \"bdf2\" or \"backward-euler\", not {other}"
                        )));
                    }
                };
                let inner = optional_number(value, "inner_iterations", at)?.unwrap_or(100.0);
                let tolerance = optional_number(value, "inner_tolerance", at)?.unwrap_or(1e-6);
                if !(1.0..=100_000.0).contains(&inner) || inner.fract() != 0.0 || !(tolerance > 0.0)
                {
                    return Err(bad(
                        "transient.inner_iterations must be a whole number >= 1 and inner_tolerance positive",
                    ));
                }
                let mean_flow_energy = match value.str_field("energy") {
                    None | Some("march") => false,
                    Some("steady-on-mean-flow") => true,
                    Some(other) => {
                        return Err(bad(format!(
                            "transient.energy must be \"march\" or \"steady-on-mean-flow\", not {other}"
                        )));
                    }
                };
                Some(UnsteadyOptions {
                    scheme,
                    inner_iterations: inner as usize,
                    inner_tolerance: tolerance,
                    inlet_schedule: parse_schedule(value.get("inlet_schedule"), "inlet_schedule")?,
                    mean_flow_energy,
                })
            }
            Some(other) => {
                return Err(bad(format!(
                    "transient.flow must be \"frozen\" or \"unsteady\", not {other}"
                )));
            }
        };
        let endpoint_coupling = value
            .get("endpoint_coupling")
            .map(|controls| endpoint::parse(controls, steps as usize))
            .transpose()?;
        if endpoint_coupling.is_some()
            && unsteady
                .as_ref()
                .is_none_or(|options| options.mean_flow_energy)
        {
            return Err(bad(
                "transient.endpoint_coupling requires flow \"unsteady\" and energy \"march\"",
            ));
        }
        Ok(Self {
            time_step_s,
            steps: steps as usize,
            initial_temperature_k: optional_number(value, "initial_temperature_k", at)?,
            schedule,
            unsteady,
            solid_storage: value
                .get("solid_storage")
                .map(material::storage_controls)
                .transpose()?,
            endpoint_coupling,
        })
    }

    fn scale(&self, time: f64) -> f64 {
        interpolate(&self.schedule, time)
    }
}

const FACE_KEYS: [&str; 6] = ["x-", "x+", "y-", "y+", "z-", "z+"];
/// The hidden material of two-resistor component boxes (they block flow;
/// their conduction is the compact model's).
const COMPACT_MATERIAL: &str = "compact-model";

/// Native scalar and directional tables share one input/units contract.
fn parse_conductivity_table(table: &J, at: &str) -> Result<Vec<(f64, f64)>> {
    let points = table
        .as_array()
        .filter(|points| !points.is_empty())
        .ok_or_else(|| bad(format!("{at} must be [[temperature_k, k], ...]")))?
        .iter()
        .map(|point| {
            point
                .as_array()
                .filter(|pair| pair.len() == 2)
                .and_then(|pair| Some((pair[0].as_f64()?, pair[1].as_f64()?)))
                .filter(|&(t, k)| t.is_finite() && k.is_finite() && k > 0.0)
                .ok_or_else(|| bad(format!("{at} entries must be [temperature_k, k > 0]")))
        })
        .collect::<Result<Vec<_>>>()?;
    if points.windows(2).any(|w| w[1].0 <= w[0].0) {
        return Err(bad(format!("{at} temperatures must increase")));
    }
    Ok(points)
}

/// Preserve the capacity basis supplied by the receiving constitutive owner.
fn parse_heat_capacity_table(table: &J, at: &str) -> Result<Vec<[f64; 2]>> {
    let points = table
        .as_array()
        .filter(|points| (2..=MAX_TABULATED_HEAT_STORAGE_KNOTS).contains(&points.len()))
        .ok_or_else(|| {
            bad(format!(
                "{at} must contain 2..=4096 [temperature_k, capacity] pairs"
            ))
        })?;
    points
        .iter()
        .map(|point| {
            point
                .as_array()
                .filter(|pair| pair.len() == 2)
                .and_then(|pair| Some([pair[0].as_f64()?, pair[1].as_f64()?]))
                .ok_or_else(|| bad(format!("{at} entries must be pairs of numbers")))
        })
        .collect()
}

impl Scene {
    fn temperature_dependent(&self) -> bool {
        self.fluid_source
            .as_ref()
            .is_some_and(material::FluidSource::temperature_dependent)
    }

    /// What radiation meets beyond each face, K: openings, inlets and fans
    /// are surroundings at their temperatures; walls and symmetry planes are
    /// not.
    fn surroundings_k(&self) -> [Option<f64>; 6] {
        self.faces.map(|rule| match rule {
            FaceRule::Inlet { temperature, .. } | FaceRule::Fan { temperature, .. } => {
                Some(temperature)
            }
            FaceRule::Opening { ambient, .. } => Some(ambient),
            FaceRule::Symmetry | FaceRule::Wall(_) => None,
        })
    }

    fn append_material_inputs(&self, out: &mut String) {
        let _ = write!(
            out,
            concat!(
                ",\"material_inputs\":{{\"fluid\":{{\"density_kg_m3\":{},\"specific_heat_j_kg_k\":{},",
                "\"conductivity_w_m_k\":{},\"kinematic_viscosity_m2_s\":{},\"source\":{}}},\"solids\":[{}]}}"
            ),
            self.fluid.density_kg_m3,
            self.fluid.specific_heat_j_kg_k,
            self.fluid.conductivity_w_m_k,
            self.fluid.kinematic_viscosity_m2_s,
            self.fluid_source
                .as_ref()
                .map_or_else(|| "null".into(), material::FluidSource::json),
            self.solid_sources
                .iter()
                .map(material::SolidSource::json)
                .collect::<Vec<_>>()
                .join(",")
        );
    }

    fn from_root(root: &J, base: &std::path::Path) -> Result<Self> {
        Self::from_root_split(root, base, 1)
    }

    /// The scene on its declared grid with every cell split into `split`
    /// equal parts per axis (a systematic refinement: box-aligned geometry
    /// is identical on every split).
    #[allow(clippy::too_many_lines)] // one schema, field by field
    fn from_root_split(root: &J, base: &std::path::Path, split: usize) -> Result<Self> {
        let root = root.clone();
        if root.str_field("schema") != Some(SCHEMA) {
            return Err(bad(format!("schema must be {SCHEMA}")));
        }
        only(
            &root,
            "scene",
            &[
                "schema",
                "size_m",
                "voxel_m",
                "grid",
                "fluid",
                "materials",
                "contacts",
                "solids",
                "components",
                "sources",
                "faces",
                "gravity_m_s2",
                "reference_temperature_k",
                "expansion_per_k",
                "fluid_enthalpy",
                "internal_fans",
                "resistances",
                "transient",
                "radiation",
                "solver",
                "limits",
                "probes",
                "output",
                "study",
                "grid_convergence",
            ],
        )?;
        let grid = match root.get("grid") {
            Some(zones) => {
                if root.get("voxel_m").is_some() {
                    return Err(bad(
                        "declare either voxel_m (uniform) or grid (graded), not both",
                    ));
                }
                parse_grid(zones, &root)?
            }
            None => {
                let dx = number(&root, "voxel_m", "scene")?;
                if dx <= 0.0 {
                    return Err(bad("scene.voxel_m must be positive"));
                }
                let size = vec3(&root, "size_m", "scene")?;
                let mut widths = [Vec::new(), Vec::new(), Vec::new()];
                for a in 0..3 {
                    let cells = size[a] / dx;
                    let rounded = cells.round();
                    if rounded < 1.0 || (cells - rounded).abs() > 1e-6 * rounded.max(1.0) {
                        return Err(bad(format!(
                            "scene.size_m[{a}] = {} is not a whole number of {dx} m voxels",
                            size[a]
                        )));
                    }
                    widths[a] = vec![dx; rounded as usize];
                }
                Grid::from_widths(widths)
            }
        };
        let grid = if split > 1 {
            Grid::from_widths(grid.widths.map(|list| {
                list.iter()
                    .flat_map(|w| std::iter::repeat_n(w / split as f64, split))
                    .collect()
            }))
        } else {
            grid
        };
        let dims = grid.dims();
        let dx = grid.min_width;
        if dims.iter().product::<usize>() > MAX_CELLS {
            return Err(Failure {
                code: "cooling-cht-budget",
                message: format!(
                    "{} cells exceed the {MAX_CELLS}-cell cap",
                    dims.iter().product::<usize>()
                ),
            });
        }
        let mut source_bytes = 0;
        let mut fluid_source = None;
        let fluid = match root.get("fluid") {
            None => FluidProperties::dry_air_300k(),
            Some(value) if value.as_str() == Some("dry-air-300k") => {
                FluidProperties::dry_air_300k()
            }
            Some(value) if value.get("gas").is_some() || value.get("pack").is_some() => {
                let (properties, source) = material::fluid(value, base, &mut source_bytes)?;
                fluid_source = Some(source);
                properties
            }
            Some(value) if value.as_object().is_some() => {
                only(
                    value,
                    "fluid",
                    &[
                        "density_kg_m3",
                        "specific_heat_j_kg_k",
                        "conductivity_w_m_k",
                        "kinematic_viscosity_m2_s",
                    ],
                )?;
                FluidProperties {
                    density_kg_m3: number(value, "density_kg_m3", "fluid")?,
                    specific_heat_j_kg_k: number(value, "specific_heat_j_kg_k", "fluid")?,
                    conductivity_w_m_k: number(value, "conductivity_w_m_k", "fluid")?,
                    kinematic_viscosity_m2_s: number(value, "kinematic_viscosity_m2_s", "fluid")?,
                }
            }
            Some(_) => {
                return Err(bad(
                    "fluid must be \"dry-air-300k\" or an object of properties",
                ));
            }
        };
        let mut materials = Vec::new();
        let mut solid_sources = Vec::new();
        let mut emissivities = Vec::new();
        let mut emissivity_declared = false;
        let mut names = Vec::new();
        for (i, item) in array_of(&root, "materials")?.iter().enumerate() {
            let at = format!("materials[{i}]");
            only(
                item,
                &at,
                &[
                    "name",
                    "source",
                    "conductivity_w_m_k",
                    "conductivity_table",
                    "axis_conductivity_tables",
                    "volumetric_heat_capacity_j_m3_k",
                    "volumetric_heat_capacity_table_j_m3_k",
                    "emissivity",
                ],
            )?;
            let name = item
                .str_field("name")
                .ok_or_else(|| bad(format!("{at}.name is required")))?;
            if names.contains(&name) {
                return Err(bad(format!("{at}: duplicate material name {name}")));
            }
            if name == COMPACT_MATERIAL {
                return Err(bad(format!("{at}: {COMPACT_MATERIAL} is reserved")));
            }
            names.push(name);
            // A number (isotropic) or [k_x, k_y, k_z] (orthotropic along the
            // grid axes, e.g. a PCB laminate).
            let material = if let Some(source) = item.get("source") {
                if [
                    "conductivity_w_m_k",
                    "volumetric_heat_capacity_j_m3_k",
                    "volumetric_heat_capacity_table_j_m3_k",
                    "conductivity_table",
                    "axis_conductivity_tables",
                ]
                .iter()
                .any(|key| item.get(key).is_some())
                {
                    return Err(bad(format!(
                        "{at}: source-derived thermal coefficients cannot be overridden"
                    )));
                }
                let (material, source) = material::solid(source, base, &mut source_bytes, name, i)?;
                solid_sources.push(source);
                material
            } else {
                match item.get("conductivity_w_m_k").and_then(J::as_array) {
                    Some(_) => {
                        let k = vec3(item, "conductivity_w_m_k", &at)?;
                        SolidMaterial::new(name, (k[0] * k[1] * k[2]).cbrt()).with_orthotropic(k)
                    }
                    None => SolidMaterial::new(name, number(item, "conductivity_w_m_k", &at)?),
                }
            };
            let material = match optional_number(item, "volumetric_heat_capacity_j_m3_k", &at)? {
                Some(rho_c) => material.with_heat_capacity(rho_c),
                None => material,
            };
            let material = match item.get("volumetric_heat_capacity_table_j_m3_k") {
                None => material,
                Some(table) => {
                    if item.get("volumetric_heat_capacity_j_m3_k").is_some() {
                        return Err(bad(format!(
                            "{at}: declare only one of volumetric_heat_capacity_j_m3_k and volumetric_heat_capacity_table_j_m3_k"
                        )));
                    }
                    let path = format!("{at}.volumetric_heat_capacity_table_j_m3_k");
                    material
                        .with_heat_capacity_table(&parse_heat_capacity_table(table, &path)?)
                        .map_err(|error| bad(format!("{path}: {error}")))?
                }
            };
            // A common multiplier or three absolute grid-axis laws.
            if item.get("conductivity_table").is_some()
                && item.get("axis_conductivity_tables").is_some()
            {
                return Err(bad(format!(
                    "{at}: common and axis conductivity tables are competing laws"
                )));
            }
            let material = match item.get("conductivity_table") {
                None => material,
                Some(table) => material.with_conductivity_table(&parse_conductivity_table(
                    table,
                    &format!("{at}.conductivity_table"),
                )?),
            };
            let material =
                match item.get("axis_conductivity_tables") {
                    None => material,
                    Some(value) => {
                        let axes = value.as_array().filter(|axes| axes.len() == 3)
                        .ok_or_else(|| bad(format!(
                            "{at}.axis_conductivity_tables requires exactly three x/y/z tables"
                        )))?;
                        let mut tables = std::array::from_fn(|_| Vec::new());
                        for (axis, table) in axes.iter().enumerate() {
                            tables[axis] = parse_conductivity_table(
                                table,
                                &format!("{at}.axis_conductivity_tables[{axis}]"),
                            )?;
                        }
                        let mut material = material;
                        material.axis_conductivity_tables = Some(tables);
                        material
                    }
                };
            let declared = optional_number(item, "emissivity", &at)?;
            emissivity_declared |= declared.is_some();
            let emissivity = declared.unwrap_or(0.0);
            if !(0.0..=1.0).contains(&emissivity) {
                return Err(bad(format!("{at}.emissivity must lie in [0, 1]")));
            }
            emissivities.push(emissivity);
            materials.push(material);
        }
        if materials.len() > usize::from(u16::MAX) {
            return Err(bad("at most 65535 materials"));
        }
        let mut contacts = Vec::new();
        for (i, item) in array_of(&root, "contacts")?.iter().enumerate() {
            let at = format!("contacts[{i}]");
            only(item, &at, &["between", "resistance_m2_k_w"])?;
            let pair = item
                .get("between")
                .and_then(J::as_array)
                .filter(|pair| pair.len() == 2)
                .ok_or_else(|| bad(format!("{at}.between must name two materials")))?;
            let mut index = [0u16; 2];
            for (slot, entry) in index.iter_mut().zip(pair) {
                let name = entry
                    .as_str()
                    .ok_or_else(|| bad(format!("{at}.between entries must be material names")))?;
                *slot = names
                    .iter()
                    .position(|n| *n == name)
                    .and_then(|p| u16::try_from(p).ok())
                    .ok_or_else(|| bad(format!("{at}: unknown material {name}")))?;
            }
            if index[0] == index[1] {
                return Err(bad(format!(
                    "{at}: a contact joins two different materials"
                )));
            }
            let resistance = number(item, "resistance_m2_k_w", &at)?;
            if resistance < 0.0 {
                return Err(bad(format!("{at}.resistance_m2_k_w must be non-negative")));
            }
            contacts.push(ContactResistance {
                materials: (index[0], index[1]),
                resistance_m2_k_w: resistance,
            });
        }
        let mut solids = Vec::new();
        for (i, item) in array_of(&root, "solids")?.iter().enumerate() {
            let at = format!("solids[{i}]");
            let keys: &[&str] = if item.get("heatsink").is_some() {
                &["material", "heatsink"]
            } else if item.get("stl").is_some() {
                &["material", "stl", "scale", "offset_m"]
            } else {
                &["material", "min_m", "max_m", "heatsink", "stl"]
            };
            only(item, &at, keys)?;
            let material = item
                .str_field("material")
                .ok_or_else(|| bad(format!("{at}.material is required")))?;
            let index = names
                .iter()
                .position(|n| *n == material)
                .ok_or_else(|| bad(format!("{at}: unknown material {material}")))?;
            let material = u16::try_from(index).expect("bounded above");
            if let Some(heatsink) = item.get("heatsink") {
                for part in plate_fin_heatsink(heatsink, &grid, &format!("{at}.heatsink"))? {
                    solids.push((material, Shape::Box(part)));
                }
                continue;
            }
            let shape = if item.get("stl").is_some() {
                Shape::Mesh(Box::new(MeshSolid::load(item, &at, base)?))
            } else {
                Shape::Box(Aabb::parse(item, &at)?)
            };
            solids.push((material, shape));
        }
        // Two-resistor components: voxelized after (over) the declared
        // solids with the hidden compact material.
        let mut components = Vec::new();
        let mut compact_heat_storage = Vec::new();
        let component_items = array_of(&root, "components")?;
        if !component_items.is_empty() {
            let index = u16::try_from(materials.len()).map_err(|_| bad("too many materials"))?;
            materials.push(SolidMaterial::new(COMPACT_MATERIAL, 1.0));
            emissivities.push(0.0);
            for (i, item) in component_items.iter().enumerate() {
                let at = format!("components[{i}]");
                only(
                    item,
                    &at,
                    &[
                        "name",
                        "min_m",
                        "max_m",
                        "board_side",
                        "power_w",
                        "junction_to_case_k_w",
                        "junction_to_board_k_w",
                        "heat_capacity_j_k",
                        "heat_capacity_table_j_k",
                    ],
                )?;
                let region = Aabb::parse(item, &at)?;
                let (lo, hi) = cell_box(&region, &grid, &at)?;
                let board_face = item
                    .str_field("board_side")
                    .and_then(|key| FACE_KEYS.iter().position(|k| *k == key))
                    .map(|side| Face3::ALL[side])
                    .ok_or_else(|| {
                        bad(format!("{at}.board_side must be x-, x+, y-, y+, z- or z+"))
                    })?;
                let power_w = number(item, "power_w", &at)?;
                let case = number(item, "junction_to_case_k_w", &at)?;
                let board = number(item, "junction_to_board_k_w", &at)?;
                let heat_capacity_j_k = optional_number(item, "heat_capacity_j_k", &at)?;
                if heat_capacity_j_k.is_some_and(|capacity| capacity <= 0.0) {
                    return Err(bad(format!("{at}.heat_capacity_j_k must be positive")));
                }
                if let Some(table) = item.get("heat_capacity_table_j_k") {
                    if heat_capacity_j_k.is_some() {
                        return Err(bad(format!(
                            "{at}: declare only one of heat_capacity_j_k and heat_capacity_table_j_k"
                        )));
                    }
                    let knots =
                        parse_heat_capacity_table(table, &format!("{at}.heat_capacity_table_j_k"))?;
                    let law = TabulatedHeatStorage::try_new(&knots)
                        .map_err(|error| bad(format!("{at}.heat_capacity_table_j_k: {error}")))?;
                    compact_heat_storage.push(CompactHeatStorage {
                        component: i,
                        law: CompactHeatStorageLaw::Tabulated(law),
                    });
                }
                if power_w < 0.0 || !(case > 0.0) || !(board > 0.0) {
                    return Err(bad(format!(
                        "{at}: power_w must be non-negative and both resistances positive"
                    )));
                }
                solids.push((index, Shape::Box(region)));
                components.push((
                    item.str_field("name").unwrap_or("component").to_string(),
                    CompactComponent {
                        lo,
                        hi,
                        board_face,
                        power_w,
                        heat_capacity_j_k,
                        junction_to_case_k_w: case,
                        junction_to_board_k_w: board,
                    },
                ));
            }
        }
        let mut sources = Vec::new();
        for (i, item) in array_of(&root, "sources")?.iter().enumerate() {
            let at = format!("sources[{i}]");
            only(item, &at, &["name", "power_w", "min_m", "max_m"])?;
            let power_w = number(item, "power_w", &at)?;
            if power_w < 0.0 {
                return Err(bad(format!("{at}.power_w must be non-negative")));
            }
            sources.push(Source {
                name: item.str_field("name").unwrap_or("source").to_string(),
                power_w,
                region: Aabb::parse(item, &at)?,
            });
        }
        let mut faces = [FaceRule::Wall(ThermalFace::Adiabatic); 6];
        let face_table = root.get("faces");
        if let Some(table) = face_table {
            only(table, "faces", &FACE_KEYS)?;
        }
        for (slot, key) in faces.iter_mut().zip(FACE_KEYS) {
            let Some(rule) = face_table.and_then(|t| t.get(key)) else {
                continue;
            };
            let at = format!("faces.{key}");
            let names: Option<&[&str]> = match rule.str_field("type") {
                Some("inlet") => Some(&["type", "velocity_m_s", "temperature_k"]),
                Some("fan") => Some(&["type", "curve", "temperature_k"]),
                Some("opening") => Some(&["type", "ambient_k", "pressure_pa"]),
                Some("symmetry") => Some(&["type"]),
                Some("wall") if rule.get("htc_w_m2_k").is_some() => Some(&[
                    "type",
                    "temperature_k",
                    "heat_flux_w_m2",
                    "htc_w_m2_k",
                    "ambient_k",
                ]),
                // The air's temperature alone would leave the wall insulated.
                Some("wall") => Some(&["type", "temperature_k", "heat_flux_w_m2", "htc_w_m2_k"]),
                _ => None,
            };
            if let Some(names) = names {
                only(rule, &at, names)?;
            }
            *slot = match rule.str_field("type") {
                Some("inlet") => FaceRule::Inlet {
                    velocity: vec3(rule, "velocity_m_s", &at)?,
                    temperature: number(rule, "temperature_k", &at)?,
                },
                Some("fan") => FaceRule::Fan {
                    curve: fan_curve(rule, &at)?,
                    temperature: number(rule, "temperature_k", &at)?,
                },
                Some("opening") => FaceRule::Opening {
                    ambient: number(rule, "ambient_k", &at)?,
                    pressure: optional_number(rule, "pressure_pa", &at)?.unwrap_or(0.0),
                },
                Some("symmetry") => FaceRule::Symmetry,
                Some("wall") => {
                    let temperature = optional_number(rule, "temperature_k", &at)?;
                    let flux = optional_number(rule, "heat_flux_w_m2", &at)?;
                    let htc = optional_number(rule, "htc_w_m2_k", &at)?;
                    FaceRule::Wall(match (temperature, flux, htc) {
                        (None, None, None) => ThermalFace::Adiabatic,
                        (Some(t), None, None) => ThermalFace::Temperature(t),
                        (None, Some(q), None) => ThermalFace::HeatFlux(q),
                        (None, None, Some(h)) => ThermalFace::Convective {
                            h,
                            ambient: number(rule, "ambient_k", &at)?,
                        },
                        _ => {
                            return Err(bad(format!(
                                "{at}: declare at most one of temperature_k, heat_flux_w_m2, htc_w_m2_k"
                            )));
                        }
                    })
                }
                _ => {
                    return Err(bad(format!(
                        "{at}.type must be inlet, fan, opening, symmetry, or wall"
                    )));
                }
            };
        }
        let gravity = match root.get("gravity_m_s2") {
            None => None,
            Some(_) => Some(vec3(&root, "gravity_m_s2", "scene")?),
        };
        let solver = root.get("solver");
        if let Some(solver) = solver {
            only(
                solver,
                "solver",
                &[
                    "tolerance",
                    "max_iterations",
                    "turbulence",
                    "turbulent_prandtl",
                    "sgs",
                    "energy_convection",
                    "momentum_convection",
                ],
            )?;
        }
        let tolerance = match solver {
            Some(s) => optional_number(s, "tolerance", "solver")?.unwrap_or(1e-6),
            None => 1e-6,
        };
        let max_iterations = match solver {
            Some(s) => optional_number(s, "max_iterations", "solver")?.unwrap_or(5000.0),
            None => 5000.0,
        };
        if !(tolerance > 0.0) || !(max_iterations >= 1.0) {
            return Err(bad(
                "solver.tolerance must be positive and max_iterations at least 1",
            ));
        }
        let turbulence = match solver.and_then(|s| s.str_field("turbulence")) {
            None | Some("laminar") => Turbulence::Laminar,
            Some("lvel") => Turbulence::Lvel,
            Some(other) => {
                return Err(bad(format!(
                    "solver.turbulence must be \"laminar\" or \"lvel\", not {other}"
                )));
            }
        };
        let turbulent_prandtl = match solver {
            Some(s) => optional_number(s, "turbulent_prandtl", "solver")?
                .unwrap_or(fs_lbm::conjugate::turbulence::TURBULENT_PRANDTL),
            None => fs_lbm::conjugate::turbulence::TURBULENT_PRANDTL,
        };
        if !turbulent_prandtl.is_finite() || turbulent_prandtl <= 0.0 {
            return Err(bad("solver.turbulent_prandtl must be finite and positive"));
        }
        let mut internal_fans = Vec::new();
        for (i, item) in array_of(&root, "internal_fans")?.iter().enumerate() {
            let at = format!("internal_fans[{i}]");
            only(
                item,
                &at,
                &[
                    "name",
                    "axis",
                    "at_m",
                    "min_m",
                    "max_m",
                    "direction",
                    "curve",
                ],
            )?;
            let patch = face_patch(item, &grid, &at)?;
            let blows_positive = match item.str_field("direction") {
                Some("+") => true,
                Some("-") => false,
                _ => return Err(bad(format!("{at}.direction must be \"+\" or \"-\""))),
            };
            internal_fans.push((
                item.str_field("name").unwrap_or("fan").to_string(),
                InternalFan {
                    patch,
                    blows_positive,
                    curve: fan_curve(item, &at)?,
                },
            ));
        }
        let mut resistances = Vec::new();
        for (i, item) in array_of(&root, "resistances")?.iter().enumerate() {
            let at = format!("resistances[{i}]");
            resistances.push(match item.str_field("type") {
                Some("grille") => {
                    only(
                        item,
                        &at,
                        &[
                            "type",
                            "axis",
                            "at_m",
                            "min_m",
                            "max_m",
                            "loss_coefficient",
                            "free_area_ratio",
                        ],
                    )?;
                    let loss = match (
                        optional_number(item, "loss_coefficient", &at)?,
                        optional_number(item, "free_area_ratio", &at)?,
                    ) {
                        (Some(k), None) if k >= 0.0 => k,
                        (None, Some(f)) => FlowResistance::perforated_plate_loss(f).ok_or_else(
                            || bad(format!("{at}.free_area_ratio must lie in (0, 1]")),
                        )?,
                        _ => {
                            return Err(bad(format!(
                                "{at}: declare one of loss_coefficient (non-negative) or free_area_ratio"
                            )));
                        }
                    };
                    FlowResistance::Planar {
                        patch: face_patch(item, &grid, &at)?,
                        loss_coefficient: loss,
                    }
                }
                Some("porous") => {
                    only(
                        item,
                        &at,
                        &[
                            "type",
                            "min_m",
                            "max_m",
                            "permeability_m2",
                            "inertial_per_m",
                        ],
                    )?;
                    let (lo, hi) = cell_box(&Aabb::parse(item, &at)?, &grid, &at)?;
                    let permeability_m2 = per_axis(item, "permeability_m2", &at, f64::INFINITY)?;
                    let inertial_per_m = per_axis(item, "inertial_per_m", &at, 0.0)?;
                    if permeability_m2.iter().any(|k| !(*k > 0.0))
                        || inertial_per_m.iter().any(|c| !(*c >= 0.0))
                    {
                        return Err(bad(format!(
                            "{at}: permeability_m2 must be positive and inertial_per_m non-negative"
                        )));
                    }
                    FlowResistance::Volume {
                        lo,
                        hi,
                        permeability_m2,
                        inertial_per_m,
                    }
                }
                _ => return Err(bad(format!("{at}.type must be grille or porous"))),
            });
        }
        let wall_seconds = match root.get("limits") {
            Some(l) => {
                only(l, "limits", &["wall_seconds"])?;
                optional_number(l, "wall_seconds", "limits")?.unwrap_or(3600.0)
            }
            None => 3600.0,
        };
        if !(wall_seconds > 0.0) {
            return Err(bad("limits.wall_seconds must be positive"));
        }
        let lengths = [0, 1, 2].map(|a| grid.length(a));
        let mut reference = optional_number(&root, "reference_temperature_k", "scene")?;
        let mut expansion = optional_number(&root, "expansion_per_k", "scene")?;
        let evolving = fluid_source
            .as_ref()
            .is_some_and(material::FluidSource::temperature_dependent)
            || solid_sources
                .iter()
                .any(material::SolidSource::temperature_dependent);
        if evolving {
            if !fluid_source
                .as_ref()
                .is_some_and(material::FluidSource::temperature_dependent)
            {
                return Err(bad(
                    "temperature-dependent CHT requires a source-backed fluid in temperature-dependent mode",
                ));
            }
            if !components.is_empty() && root.get("transient").is_none() {
                return Err(bad(
                    "steady temperature-dependent CHT does not support compact components",
                ));
            }
            if root.get("transient").is_some() {
                if solid_sources
                    .iter()
                    .any(material::SolidSource::temperature_dependent)
                {
                    // Component boxes share one trailing hidden material. Their
                    // authored junction capacity owns storage, not a source law.
                    let resolved_materials = materials.len() - usize::from(!components.is_empty());
                    if solid_sources.len() != resolved_materials
                        || solid_sources.iter().enumerate().any(|(index, source)| {
                            source.index != index || !source.temperature_dependent()
                        })
                    {
                        return Err(bad(
                            "unsteady material CHT with evolving solids requires every resolved solid in temperature-dependent source mode",
                        ));
                    }
                    if solid_sources
                        .iter()
                        .any(|source| !source.has_storage_range())
                    {
                        return Err(bad(
                            "temperature-dependent unsteady solids require storage_temperature_range_k for their original heat-capacity integral",
                        ));
                    }
                }
                if materials
                    .iter()
                    .any(SolidMaterial::has_temperature_dependent_conductivity)
                {
                    return Err(bad(
                        "unsteady material CHT requires fixed solid conductivity; authored conductivity tables are unsupported",
                    ));
                }
            } else if solid_sources.len() != materials.len()
                || solid_sources
                    .iter()
                    .enumerate()
                    .any(|(index, source)| source.index != index || !source.temperature_dependent())
            {
                return Err(bad(
                    "temperature-dependent CHT requires every solid material in temperature-dependent source mode; frozen or authored solid coefficients cannot be mixed",
                ));
            }
            if turbulence != Turbulence::Laminar {
                return Err(bad("temperature-dependent CHT requires laminar flow"));
            }
            if expansion.is_some() {
                return Err(bad(
                    "temperature-dependent fluid density owns buoyancy; expansion_per_k cannot override it",
                ));
            }
            let temperature = fluid_source
                .as_ref()
                .and_then(material::FluidSource::evolving_reference_temperature)
                .expect("evolving fluid was admitted");
            if reference.is_some_and(|value| value != temperature) {
                return Err(bad(
                    "reference_temperature_k conflicts with the original fluid source state",
                ));
            }
            reference = Some(temperature);
        }
        if let Some(t) = fluid_source
            .as_ref()
            .and_then(material::FluidSource::gas_reference_temperature)
        {
            if reference.is_some_and(|value| value != t)
                || expansion.is_some_and(|value| (value * t - 1.0).abs() > 128.0 * f64::EPSILON)
            {
                return Err(bad(
                    "source-backed gas buoyancy must use its original reference temperature and ideal-gas expansion 1/T",
                ));
            }
            reference = Some(t);
            expansion = Some(1.0 / t);
        }
        if fluid_source
            .as_ref()
            .is_some_and(material::FluidSource::requires_expansion)
            && gravity.is_some_and(|g| g.iter().any(|v| *v != 0.0))
            && (expansion.is_none() || reference.is_none())
        {
            return Err(bad(
                "a source-backed liquid with buoyancy requires expansion_per_k and reference_temperature_k; ideal-gas 1/T does not describe a liquid",
            ));
        }
        let transient = root.get("transient").map(Transient::parse).transpose()?;
        if let Some(radiation) = root.get("radiation") {
            only(
                radiation,
                "radiation",
                &["surface_exchange", "patch_size", "rays_per_face", "seed"],
            )?;
        }
        if let Some(output) = root.get("output") {
            only(output, "output", &["vtk"])?;
        }
        if transient.as_ref().is_some_and(|transient| {
            transient
                .unsteady
                .as_ref()
                .is_none_or(|options| !options.mean_flow_energy)
        }) {
            for (index, (_, component)) in components.iter().enumerate() {
                if component.heat_capacity_j_k.is_none()
                    && compact_heat_storage
                        .binary_search_by_key(&index, |storage| storage.component)
                        .is_err()
                {
                    return Err(bad(format!(
                        "components[{index}] requires heat_capacity_j_k or heat_capacity_table_j_k for transient energy marches"
                    )));
                }
            }
        }
        if transient
            .as_ref()
            .is_some_and(|transient| transient.solid_storage.is_some())
            && !solid_sources
                .iter()
                .any(material::SolidSource::temperature_dependent)
        {
            return Err(bad(
                "transient.solid_storage requires temperature-dependent solid sources",
            ));
        }
        if evolving && let Some(transient) = &transient {
            if transient
                .unsteady
                .as_ref()
                .is_none_or(|options| options.mean_flow_energy)
            {
                return Err(bad(
                    "temperature-dependent transient CHT requires flow \"unsteady\" and coupled energy; frozen or mean-flow energy cannot follow evolving buoyancy",
                ));
            }
        }
        let sgs = sgs::parse(
            solver.and_then(|s| s.get("sgs")),
            turbulence,
            transient.as_ref(),
        )?;
        if solver.is_some_and(|s| s.get("turbulent_prandtl").is_some())
            && turbulence == Turbulence::Laminar
            && sgs.is_none()
        {
            return Err(bad(
                "solver.turbulent_prandtl requires solver.turbulence: lvel or solver.sgs",
            ));
        }
        let fluid_enthalpy = material::enthalpy::parse(
            root.get("fluid_enthalpy"),
            fluid_source.as_ref(),
            transient.is_some(),
        )?;
        let convection = convection::Selection::parse(solver, fluid_enthalpy.is_some())?;
        if transient
            .as_ref()
            .is_some_and(|t| t.endpoint_coupling.is_some())
            && !evolving
        {
            if turbulence != Turbulence::Laminar {
                return Err(bad(
                    "native endpoint_coupling cannot use equilibrium solver.turbulence",
                ));
            }
            if gravity.is_none_or(|g| g.iter().all(|v| *v == 0.0)) {
                return Err(bad(
                    "native endpoint_coupling requires nonzero gravity_m_s2",
                ));
            }
        }
        Ok(Self {
            dx,
            grid,
            fluid,
            fluid_source,
            fluid_enthalpy,
            materials,
            solid_sources,
            contacts,
            solids,
            sources,
            faces,
            gravity,
            expansion,
            reference,
            tolerance,
            convection,
            turbulence,
            turbulent_prandtl,
            sgs,
            internal_fans,
            resistances,
            components,
            compact_heat_storage,
            max_iterations: max_iterations as usize,
            wall_seconds,
            transient,
            emissivity: emissivities,
            emissivity_declared,
            surface_exchange: match root
                .get("radiation")
                .and_then(|r| r.get("surface_exchange"))
            {
                None => true,
                Some(value) => match value {
                    J::Bool(flag) => *flag,
                    _ => return Err(bad("radiation.surface_exchange must be true or false")),
                },
            },
            patch_size: match root.get("radiation") {
                Some(r) => {
                    let size = optional_number(r, "patch_size", "radiation")?.unwrap_or(4.0);
                    if !(1.0..=1024.0).contains(&size) || size.fract() != 0.0 {
                        return Err(bad(
                            "radiation.patch_size must be a whole number in 1..=1024",
                        ));
                    }
                    size as usize
                }
                None => 4,
            },
            rays_per_face: match root.get("radiation") {
                Some(r) => {
                    let rays = optional_number(r, "rays_per_face", "radiation")?.unwrap_or(256.0);
                    if !(1.0..=65536.0).contains(&rays) || rays.fract() != 0.0 {
                        return Err(bad(
                            "radiation.rays_per_face must be a whole number in 1..=65536",
                        ));
                    }
                    rays as usize
                }
                None => 256,
            },
            ray_seed: match root.get("radiation") {
                Some(r) => {
                    optional_number(r, "seed", "radiation")?.map_or(0x5EED_0FA1, |v| v as u64)
                }
                None => 0x5EED_0FA1,
            },
            vtk: match root.get("output").map(|o| o.get("vtk")) {
                None | Some(None) => None,
                Some(Some(J::Str(name))) if name.ends_with(".vtr") => Some(base.join(name)),
                Some(Some(_)) => return Err(bad("output.vtk must be a file name ending in .vtr")),
            },
            probes: {
                let mut probes = Vec::new();
                for (i, item) in array_of(&root, "probes")?.iter().enumerate() {
                    let at = format!("probes[{i}]");
                    only(item, &at, &["name", "at_m"])?;
                    let point = vec3(item, "at_m", &at)?;
                    if (0..3).any(|a| point[a] < 0.0 || point[a] > lengths[a]) {
                        return Err(bad(format!("{at}.at_m lies outside the domain")));
                    }
                    probes.push((item.str_field("name").unwrap_or("probe").to_string(), point));
                }
                probes
            },
        })
    }
}

/// Write the fields as a VTK XML rectilinear grid (ASCII; cell data on the
/// actual face coordinates, so graded grids keep their geometry): cell
/// temperature, velocity, pressure, and the solid material (0 for fluid,
/// material index + 1 otherwise).
fn write_vtk(
    path: &std::path::Path,
    domain: &VoxelDomain,
    grid: &Grid,
    temperature: &[f64],
    velocity: &[[f64; 3]],
    pressure: &[f64],
    turbulent: Option<(&[f64], &[f64])>,
) -> Result<()> {
    let [nx, ny, nz] = grid.dims();
    let mut out = String::with_capacity(64 * domain.cell_count());
    let _ = writeln!(
        out,
        "<?xml version=\"1.0\"?>\n<VTKFile type=\"RectilinearGrid\" version=\"0.1\" byte_order=\"LittleEndian\">\n<RectilinearGrid WholeExtent=\"0 {nx} 0 {ny} 0 {nz}\">\n<Piece Extent=\"0 {nx} 0 {ny} 0 {nz}\">\n<CellData Scalars=\"temperature_k\" Vectors=\"velocity_m_s\">"
    );
    out.push_str("<DataArray type=\"Float64\" Name=\"temperature_k\" format=\"ascii\">\n");
    for t in temperature {
        let _ = writeln!(out, "{t}");
    }
    out.push_str("</DataArray>\n<DataArray type=\"Float64\" Name=\"velocity_m_s\" NumberOfComponents=\"3\" format=\"ascii\">\n");
    for v in velocity {
        let _ = writeln!(out, "{} {} {}", v[0], v[1], v[2]);
    }
    out.push_str(
        "</DataArray>\n<DataArray type=\"Float64\" Name=\"pressure_pa\" format=\"ascii\">\n",
    );
    for p in pressure {
        let _ = writeln!(out, "{p}");
    }
    if let Some((viscosity, conductivity)) = turbulent {
        for (name, field) in [
            ("eddy_viscosity_m2_s", viscosity),
            ("turbulent_conductivity_w_m_k", conductivity),
        ] {
            let _ = writeln!(
                out,
                "</DataArray>\n<DataArray type=\"Float64\" Name=\"{name}\" format=\"ascii\">"
            );
            for value in field {
                let _ = writeln!(out, "{value}");
            }
        }
    }
    out.push_str("</DataArray>\n<DataArray type=\"Int32\" Name=\"material\" format=\"ascii\">\n");
    for c in 0..domain.cell_count() {
        let id = match domain.voxel_at(c) {
            Voxel::Fluid => 0,
            Voxel::Solid(m) => i32::from(m) + 1,
        };
        let _ = writeln!(out, "{id}");
    }
    out.push_str("</DataArray>\n</CellData>\n<Coordinates>\n");
    for (axis, name) in ["x", "y", "z"].iter().enumerate() {
        let _ = writeln!(
            out,
            "<DataArray type=\"Float64\" Name=\"{name}\" format=\"ascii\">"
        );
        for f in &grid.faces[axis] {
            let _ = writeln!(out, "{f}");
        }
        out.push_str("</DataArray>\n");
    }
    out.push_str("</Coordinates>\n</Piece>\n</RectilinearGrid>\n</VTKFile>\n");
    std::fs::write(path, out).map_err(|e| Failure {
        code: "cooling-cht-output",
        message: format!("cannot write {}: {e}", path.display()),
    })
}

/// Probe readings: `(name, temperature K, velocity m/s, solid)`.
fn read_probes(
    scene: &Scene,
    domain: &VoxelDomain,
    temperature: &[f64],
    velocity: &[[f64; 3]],
) -> Vec<(String, f64, [f64; 3], bool)> {
    scene
        .probes
        .iter()
        .map(|(name, point)| {
            let at = [0, 1, 2].map(|a| scene.grid.locate(a, point[a]));
            let c = domain.index(at[0], at[1], at[2]);
            (
                name.clone(),
                temperature[c],
                velocity[c],
                !domain.is_fluid(c),
            )
        })
        .collect()
}

/// The probe readings as a JSON array member (`""` without probes).
fn probes_json(readings: &[(String, f64, [f64; 3], bool)]) -> Result<String> {
    if readings.is_empty() {
        return Ok(String::new());
    }
    let mut out = String::from(",\"probes\":[");
    for (i, (name, t, v, solid)) in readings.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let _ = write!(
            out,
            "{{\"name\":{},\"temperature_k\":{},\"velocity_m_s\":[{},{},{}],\"solid\":{solid}}}",
            quote(name),
            num(*t)?,
            num(v[0])?,
            num(v[1])?,
            num(v[2])?
        );
    }
    out.push(']');
    Ok(out)
}

/// The unsteady march (`transient.flow: "unsteady"`): flow and energy
/// advance together, so there is no steady solution to report; the result
/// carries the march's closure, peak and final temperatures instead.
#[allow(clippy::too_many_lines, clippy::too_many_arguments)] // solve and one linear report
fn execute_unsteady(
    scene: &Scene,
    domain: &VoxelDomain,
    setup: &ThermalSetup,
    flow_config: &SimpleConfig,
    (transient, options): (&Transient, &UnsteadyOptions),
    radiation: Option<&RadiationConfig>,
    gate: &CancelGate,
    json_mode: bool,
    capture_json: Option<&mut String>,
) -> Result<String> {
    let ambient = scene.faces.iter().find_map(|rule| match rule {
        FaceRule::Inlet { temperature, .. } | FaceRule::Fan { temperature, .. } => {
            Some(*temperature)
        }
        FaceRule::Opening { ambient, .. } => Some(*ambient),
        _ => None,
    });
    let initial = transient
        .initial_temperature_k
        .or(ambient)
        .or_else(|| {
            scene
                .fluid_source
                .as_ref()
                .and_then(material::FluidSource::evolving_reference_temperature)
        })
        .ok_or_else(|| bad("transient.initial_temperature_k is required here"))?;
    let buoyancy = match scene
        .gravity
        .filter(|g| !scene.temperature_dependent() && g.iter().any(|v| *v != 0.0))
    {
        Some(gravity) => {
            let reference = scene.reference.or(ambient).ok_or_else(|| {
                bad("a buoyant scene needs reference_temperature_k, an inlet, or an opening")
            })?;
            Some(Boussinesq {
                gravity_m_s2: gravity,
                expansion_per_k: scene.expansion.unwrap_or(1.0 / reference),
                reference_temperature_k: reference,
            })
        }
        None => None,
    };
    let mut unsteady = UnsteadyConfig::new(transient.time_step_s, transient.steps);
    unsteady.scheme = options.scheme;
    unsteady.inner_iterations = options.inner_iterations;
    unsteady.inner_tolerance = options.inner_tolerance;
    let started = Instant::now();
    let initial_temperature = vec![initial; domain.cell_count()];
    let (run, material_feedback, material_sgs, endpoint_feedback) = if scene.temperature_dependent()
    {
        let (run, feedback, fields, endpoint_feedback) = material::march(
            scene,
            domain,
            flow_config,
            setup,
            &initial_temperature,
            &unsteady,
            |t| interpolate(&options.inlet_schedule, t),
            |t| transient.scale(t),
            radiation,
            gate,
        )?;
        (run, Some(feedback), fields, endpoint_feedback)
    } else if let Some(controls) = transient.endpoint_coupling {
        let buoyancy = buoyancy
            .as_ref()
            .ok_or_else(|| bad("native endpoint_coupling requires Boussinesq buoyancy"))?;
        let coupled = match scene.sgs {
            Some(sgs) => march_conjugate_with_sgs_implicit_buoyancy(
                domain,
                &scene.fluid,
                &scene.materials,
                setup,
                flow_config,
                &unsteady,
                sgs,
                buoyancy,
                controls,
                &initial_temperature,
                |t| interpolate(&options.inlet_schedule, t),
                |t| transient.scale(t),
                &scene.convection.energy_config(),
                radiation,
                gate,
            ),
            None => march_conjugate_implicit_buoyancy(
                domain,
                &scene.fluid,
                &scene.materials,
                setup,
                flow_config,
                &unsteady,
                buoyancy,
                controls,
                &initial_temperature,
                |t| interpolate(&options.inlet_schedule, t),
                |t| transient.scale(t),
                &scene.convection.energy_config(),
                radiation,
                gate,
            ),
        }
        .map_err(|e| solver_failure(&e))?;
        let (run, feedback) = endpoint::take(coupled, gate)?;
        (run, None, None, Some(feedback))
    } else {
        let run = match scene.sgs {
            Some(sgs) => march_conjugate_with_sgs(
                domain,
                &scene.fluid,
                &scene.materials,
                setup,
                flow_config,
                &unsteady,
                sgs,
                buoyancy.as_ref(),
                &initial_temperature,
                |t| interpolate(&options.inlet_schedule, t),
                |t| transient.scale(t),
                &scene.convection.energy_config(),
                radiation,
                gate,
            ),
            None => march_conjugate(
                domain,
                &scene.fluid,
                &scene.materials,
                setup,
                flow_config,
                &unsteady,
                buoyancy.as_ref(),
                &initial_temperature,
                |t| interpolate(&options.inlet_schedule, t),
                |t| transient.scale(t),
                &scene.convection.energy_config(),
                radiation,
                gate,
            ),
        }
        .map_err(|e| solver_failure(&e))?;
        (run, None, None, None)
    };
    let wall_s = started.elapsed().as_secs_f64();
    let records = &run.energy_records;
    let steps = &run.flow.records;
    let worst_closure = records.iter().fold(0.0f64, |m, r| m.max(r.closure_j.abs()));
    let peak = records
        .iter()
        .map(|r| r.max_solid_temperature_k)
        .filter(|t| t.is_finite())
        .fold(f64::NEG_INFINITY, f64::max);
    let sweeps: usize = steps.iter().map(|r| r.inner_iterations).sum();
    let max_step_sweeps = steps.iter().map(|r| r.inner_iterations).max().unwrap_or(0);
    let last = steps.last().copied();
    let report = &run.flow.flow.report;
    let sgs = sgs::Summary::new(scene, domain, &run.flow.flow, material_sgs.as_ref());
    let probes = read_probes(scene, domain, &run.temperature, &run.flow.flow.velocity_m_s);
    if let Some(path) = &scene.vtk {
        let conductivity = material_sgs.as_ref().map_or_else(
            || run.flow.flow.eddy_conductivity(&scene.fluid),
            |fields| fields.conductivity.clone(),
        );
        let turbulent = scene.sgs.map(|_| {
            (
                run.flow.flow.eddy_viscosity_m2_s.as_slice(),
                conductivity.as_slice(),
            )
        });
        write_vtk(
            path,
            domain,
            &scene.grid,
            &run.temperature,
            &run.flow.flow.velocity_m_s,
            &run.flow.flow.pressure_pa,
            turbulent,
        )?;
    }
    let tie = 1e-6 * scene.dx;
    let solids_max = |field: &[f64]| {
        (0..domain.cell_count())
            .filter(|&c| !domain.is_fluid(c))
            .map(|c| field[c])
            .fold(f64::NEG_INFINITY, f64::max)
    };
    let source_rows: Vec<(String, f64, f64, f64)> = scene
        .sources
        .iter()
        .map(|source| {
            let cells: Vec<usize> = (0..domain.cell_count())
                .filter(|&c| {
                    let [x, y, z] = domain.coords(c);
                    !domain.is_fluid(c)
                        && source.region.contains(probe(domain.center(x, y, z), tie))
                })
                .collect();
            let max = |field: &[f64]| {
                cells
                    .iter()
                    .map(|&c| field[c])
                    .fold(f64::NEG_INFINITY, f64::max)
            };
            (
                source.name.clone(),
                source.power_w,
                max(&run.temperature),
                max(&run.mean_temperature),
            )
        })
        .collect();
    let solver_name = if material_feedback.is_some() && scene.sgs.is_some() {
        "fv-simplec-unsteady-material-sgs"
    } else if material_feedback.is_some() {
        "fv-simplec-unsteady-material"
    } else if endpoint_feedback.is_some() && scene.sgs.is_some() {
        "fv-simplec-unsteady-sgs-boussinesq-implicit"
    } else if endpoint_feedback.is_some() {
        "fv-simplec-unsteady-boussinesq-implicit"
    } else if scene.sgs.is_some() && buoyancy.is_some() {
        "fv-simplec-unsteady-sgs-boussinesq"
    } else if scene.sgs.is_some() {
        "fv-simplec-unsteady-sgs"
    } else if buoyancy.is_some() {
        "fv-simplec-unsteady-boussinesq"
    } else {
        "fv-simplec-unsteady"
    };
    let scheme = match options.scheme {
        TimeScheme::Bdf2 => "bdf2",
        TimeScheme::BackwardEuler => "backward-euler",
    };
    let no_claim = if material_feedback.is_some() {
        material::UNSTEADY_NO_CLAIM
    } else {
        NO_CLAIM
    };
    let outside = material::outside_card_range(scene, domain, &run.temperature);
    let no_claim = material::no_claim_with(&outside, no_claim);
    if json_mode || capture_json.is_some() {
        let mut out = format!(
            "{{\"schema\":{},\"status\":\"completed\",\"solver\":{},\"cells\":{},\"fluid_cells\":{},\"voxel_m\":{},\"graded\":{}",
            quote(RESULT_SCHEMA),
            quote(solver_name),
            domain.cell_count(),
            domain.fluid_count(),
            num(scene.dx)?,
            scene.grid.uniform.is_none()
        );
        scene.convection.append_json(&mut out);
        scene.append_material_inputs(&mut out);
        if let Some(feedback) = &material_feedback {
            let _ = write!(out, ",\"material_feedback\":{feedback}");
        }
        if let Some(feedback) = &endpoint_feedback {
            let _ = write!(out, ",\"endpoint_coupling\":{feedback}");
        }
        let _ = write!(
            out,
            ",\"flow\":{{\"steps\":{},\"sweeps\":{sweeps},\"max_step_sweeps\":{max_step_sweeps},\"final_mass_residual\":{},\"final_momentum_residual\":{},\"inflow_m3_s\":{},\"outflow_m3_s\":{},\"final_kinetic_energy_j\":{}",
            steps.len(),
            num(last.map_or(0.0, |r| r.mass_residual))?,
            num(last.map_or(0.0, |r| r.momentum_residual))?,
            num(report.inflow_m3_s)?,
            num(report.outflow_m3_s)?,
            num(last.map_or(0.0, |r| r.kinetic_energy_j))?
        );
        if let Some(sgs) = &sgs {
            sgs.json(&mut out)?;
        }
        out.push('}');
        let every = records.len().div_ceil(200).max(1);
        let _ = write!(
            out,
            ",\"transient\":{{\"time_step_s\":{},\"steps\":{},\"scheme\":{},\"averaged_steps\":{},\"worst_step_closure_j\":{},\"peak_solid_temperature_k\":{},\"final_max_solid_temperature_k\":{},\"records\":[",
            num(transient.time_step_s)?,
            records.len(),
            quote(scheme),
            run.flow.averaged_steps,
            num(worst_closure)?,
            num_or_null(peak),
            num_or_null(solids_max(&run.temperature))
        );
        let mut first = true;
        for (i, (record, step)) in records.iter().zip(steps).enumerate() {
            if (i + 1) % every != 0 && i + 1 != records.len() {
                continue;
            }
            if !first {
                out.push(',');
            }
            first = false;
            let _ = write!(
                out,
                "{{\"time_s\":{},\"max_solid_temperature_k\":{},\"kinetic_energy_j\":{},\"radiated_w\":{},\"sweeps\":{},\"stored_energy_change_j\":{},\"source_energy_j\":{},\"boundary_outflow_j\":{},\"closure_j\":{}}}",
                num(record.time_s)?,
                num_or_null(record.max_solid_temperature_k),
                num(step.kinetic_energy_j)?,
                num(record.radiated_w)?,
                step.inner_iterations,
                num(record.stored_energy_change_j)?,
                num(record.source_j)?,
                num(record.boundary_outflow_j)?,
                num(record.closure_j)?
            );
        }
        out.push_str("]},\"sources\":[");
        for (i, (name, power, last_max, mean_max)) in source_rows.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            let _ = write!(
                out,
                "{{\"name\":{},\"power_w\":{},\"final_max_temperature_k\":{},\"mean_max_temperature_k\":{}}}",
                quote(name),
                num(*power)?,
                num(*last_max)?,
                num(*mean_max)?
            );
        }
        out.push(']');
        out.push_str(&probes_json(&probes)?);
        if let Some(path) = &scene.vtk {
            let _ = write!(out, ",\"vtk\":{}", quote(&path.display().to_string()));
        }
        out.push_str(&material::outside_range_json(&outside));
        let _ = writeln!(
            out,
            ",\"max_solid_temperature_k\":{},\"wall_s\":{},\"evidence\":\"Estimated\",\"no_claim\":{}}}",
            num_or_null(solids_max(&run.temperature)),
            num(wall_s)?,
            quote(&no_claim)
        );
        if let Some(slot) = capture_json {
            *slot = out.clone();
        }
        if json_mode {
            return Ok(out);
        }
    }
    let mut out = format!(
        "status=completed\nsolver={solver_name}\ncells={}\nfluid_cells={}\nsteps={}\nsweeps={sweeps}\nscheme={scheme}\nworst_step_closure_j={worst_closure:e}\npeak_solid_temperature_k={peak}\nfinal_max_solid_temperature_k={}\n",
        domain.cell_count(),
        domain.fluid_count(),
        records.len(),
        solids_max(&run.temperature)
    );
    scene.convection.append_text(&mut out);
    if let Some(sgs) = &sgs {
        sgs.text(&mut out);
    }
    if let Some(feedback) = &material_feedback {
        let _ = writeln!(out, "material_feedback={feedback}");
    }
    if let Some(feedback) = &endpoint_feedback {
        let _ = writeln!(out, "endpoint_coupling={feedback}");
    }
    for (name, power, last_max, mean_max) in &source_rows {
        let _ = writeln!(
            out,
            "source={name} power_w={power} final_max_temperature_k={last_max:.4} mean_max_temperature_k={mean_max:.4}"
        );
    }
    for (name, t, v, _) in &probes {
        let _ = writeln!(
            out,
            "probe={name} temperature_k={t:.4} velocity_m_s=({:e},{:e},{:e})",
            v[0], v[1], v[2]
        );
    }
    if let Some(path) = &scene.vtk {
        let _ = writeln!(out, "vtk={}", path.display());
    }
    for row in &outside {
        let _ = writeln!(out, "outside_card_range={row}");
    }
    let _ = writeln!(
        out,
        "wall_s={wall_s:.3}\nevidence=Estimated\nno_claim={no_claim}"
    );
    Ok(out)
}

#[allow(clippy::too_many_lines)] // build, solve, and one linear report
fn execute(
    scene: &Scene,
    gate: &CancelGate,
    json_mode: bool,
    capture_json: Option<&mut String>,
) -> Result<String> {
    let [nx, ny, nz] = scene.grid.dims();
    let preflight_steps = scene
        .transient
        .as_ref()
        .map_or(scene.max_iterations.max(1), |t| t.steps.max(1));
    let preflight_pipe = crate::preflight_budget::pipeline_for_voxel_cht(
        "cooling-cht",
        nx,
        ny,
        nz,
        preflight_steps,
        1,
    );
    let preflight_cfg = crate::preflight_budget::PreflightConfig::default();
    if let crate::preflight_budget::PreflightVerdict::Refused { refusal, .. } =
        crate::preflight_budget::evaluate_preflight(&preflight_pipe, &preflight_cfg)
    {
        return Err(Failure {
            code: "cooling-cht-budget",
            message: format!(
                "tropical pre-flight refused: {} ({}) — {}",
                refusal.message, refusal.code, refusal.fix
            ),
        });
    }
    let tie = 1e-6 * scene.dx;
    let domain = scene
        .grid
        .domain(|p| {
            scene
                .solids
                .iter()
                .rev()
                .find(|(_, shape)| shape.contains(probe(p, tie)))
                .map_or(Voxel::Fluid, |(material, _)| Voxel::Solid(*material))
        })
        .map_err(|e| solver_failure(&e))?;
    let fans: Vec<usize> = (0..6)
        .filter(|&side| matches!(scene.faces[side], FaceRule::Fan { .. }))
        .collect();
    if fans.len() > 1 {
        return Err(bad("at most one fan face"));
    }
    let flow_faces: [FvBoundary; 6] = std::array::from_fn(|side| match scene.faces[side] {
        FaceRule::Inlet { velocity, .. } => FvBoundary::Inlet { velocity },
        FaceRule::Fan { curve, .. } => {
            // Initial guess: half the free delivery through the whole face.
            let axis = side / 2;
            let area: f64 = (0..3)
                .filter(|&a| a != axis)
                .map(|a| scene.grid.length(a))
                .product();
            let free_delivery = -curve.pressure(0.0) / curve.slope(0.0);
            let speed = 0.5 * free_delivery.max(0.0) / area;
            let mut velocity = [0.0; 3];
            velocity[axis] = if side % 2 == 0 { speed } else { -speed };
            FvBoundary::Inlet { velocity }
        }
        FaceRule::Opening { pressure, .. } => {
            if pressure == 0.0 {
                FvBoundary::Outlet
            } else {
                FvBoundary::Pressure {
                    pressure_pa: pressure,
                }
            }
        }
        FaceRule::Symmetry => FvBoundary::Symmetry,
        FaceRule::Wall(_) => FvBoundary::wall(),
    });
    let thermal_faces = scene.faces.map(|rule| match rule {
        FaceRule::Inlet { temperature, .. } | FaceRule::Fan { temperature, .. } => {
            ThermalFace::Inflow { temperature }
        }
        FaceRule::Opening { ambient, .. } => ThermalFace::Outflow {
            backflow_temperature: ambient,
        },
        FaceRule::Symmetry => ThermalFace::Adiabatic,
        FaceRule::Wall(thermal) => thermal,
    });
    let mut setup = ThermalSetup::new(thermal_faces);
    setup.contacts.clone_from(&scene.contacts);
    setup.compact_components = scene.components.iter().map(|(_, part)| *part).collect();
    setup
        .compact_heat_storage
        .clone_from(&scene.compact_heat_storage);
    let mut source_cells = Vec::with_capacity(scene.sources.len());
    for source in &scene.sources {
        let count = setup.add_uniform_power(&domain, source.power_w, |p| {
            source.region.contains(probe(p, tie))
                && !domain.is_fluid({
                    let cell = |a: usize| scene.grid.locate(a, p[a]);
                    domain.index(cell(0), cell(1), cell(2))
                })
        });
        if count == 0 {
            return Err(bad(format!(
                "source {} covers no solid voxel centre",
                source.name
            )));
        }
        source_cells.push(count);
    }
    let mut flow_config = SimpleConfig::new(flow_faces);
    scene.convection.configure_momentum(&mut flow_config);
    flow_config.tolerance = scene.tolerance;
    flow_config.turbulence = scene.turbulence;
    flow_config.turbulent_prandtl = scene.turbulent_prandtl;
    flow_config.max_iterations = scene.max_iterations;
    flow_config.internal_fans = scene.internal_fans.iter().map(|(_, fan)| *fan).collect();
    flow_config.resistances.clone_from(&scene.resistances);
    flow_config.fan = fans.first().map(|&side| FanInlet {
        face: Face3::ALL[side],
        curve: match scene.faces[side] {
            FaceRule::Fan { curve, .. } => curve,
            _ => unreachable!("filtered to fan faces"),
        },
    });
    // Surface radiation: walls are opaque and symmetry planes are mirrors.
    let radiation = scene.emissivity.iter().any(|e| *e > 0.0).then(|| {
        let mut config = RadiationConfig::new(scene.emissivity.clone(), scene.surroundings_k());
        config.mirrors = scene.faces.map(|rule| matches!(rule, FaceRule::Symmetry));
        config.rays_per_face = scene.rays_per_face;
        config.seed = scene.ray_seed;
        config.surface_exchange = scene.surface_exchange;
        config.patch_size = scene.patch_size;
        if scene.temperature_dependent() && scene.transient.is_none() {
            // Material and radiative powers converge in one bounded iteration.
            config.max_iterations = scene.max_iterations;
            config.tolerance = scene.tolerance.min(1e-6);
        }
        config
    });
    // Steady energy on the time-averaged flow of an unsteady march.
    let mean_flow = scene
        .transient
        .as_ref()
        .and_then(|t| t.unsteady.as_ref().map(|o| (t, o)))
        .filter(|(_, o)| o.mean_flow_energy);
    if let Some(transient) = &scene.transient
        && let Some(options) = &transient.unsteady
        && !options.mean_flow_energy
    {
        return execute_unsteady(
            scene,
            &domain,
            &setup,
            &flow_config,
            (transient, options),
            radiation.as_ref(),
            gate,
            json_mode,
            capture_json,
        );
    }
    let mut radiated: Option<(f64, usize, usize)> = None;
    let mut averaged_steps: Option<usize> = None;
    if mean_flow.is_some() && scene.gravity.is_some_and(|g| g.iter().any(|v| *v != 0.0)) {
        return Err(bad(
            "steady-on-mean-flow energy needs a forced flow: a buoyant flow depends on the temperature it would freeze",
        ));
    }
    let started = Instant::now();
    let buoyant = scene.gravity.filter(|g| g.iter().any(|v| *v != 0.0));
    let frozen_transient = scene.transient.as_ref().filter(|_| mean_flow.is_none());
    if frozen_transient.is_some() && buoyant.is_some() {
        return Err(bad(
            "transient runs freeze the flow; a buoyant scene's flow depends on temperature",
        ));
    }
    let mut march = None;
    let mut material_feedback = None;
    let (flow, energy, couplings): (FvFlow, EnergySolution, Option<usize>) =
        if scene.temperature_dependent() {
            let (flow, energy, report, evidence) = material::solve(
                scene,
                &domain,
                &flow_config,
                &setup,
                radiation.as_ref(),
                gate,
            )?;
            if let Some(radiation) = report.radiation {
                radiated = Some((radiation.radiated_w, report.passes, radiation.exposed_faces));
            }
            material_feedback = Some(evidence);
            (flow, energy, Some(report.passes))
        } else if let Some(gravity) = buoyant {
            let reference = scene
                .reference
                .or_else(|| {
                    scene.faces.iter().find_map(|rule| match rule {
                        FaceRule::Inlet { temperature, .. } | FaceRule::Fan { temperature, .. } => {
                            Some(*temperature)
                        }
                        FaceRule::Opening { ambient, .. } => Some(*ambient),
                        _ => None,
                    })
                })
                .ok_or_else(|| {
                    bad("a buoyant scene needs reference_temperature_k, an inlet, or an opening")
                })?;
            let expansion = scene.expansion.unwrap_or(1.0 / reference);
            let mut config = FvBuoyancyConfig::new(gravity, expansion, reference, flow_config);
            config.energy = scene.convection.energy_config();
            config.max_couplings = scene.max_iterations;
            config.radiation.clone_from(&radiation);
            let run = fv_natural_convection(
                &domain,
                &scene.fluid,
                &scene.materials,
                &setup,
                &config,
                gate,
            )
            .map_err(|e| solver_failure(&e))?;
            if let Some(w) = run.report.radiated_w {
                radiated = Some((w, run.report.couplings, 0));
            }
            (run.flow, run.energy, Some(run.report.couplings))
        } else {
            let flow = match mean_flow {
                Some((transient, options)) => {
                    let mut unsteady = UnsteadyConfig::new(transient.time_step_s, transient.steps);
                    unsteady.scheme = options.scheme;
                    unsteady.inner_iterations = options.inner_iterations;
                    unsteady.inner_tolerance = options.inner_tolerance;
                    let run = simple_unsteady(
                        &domain,
                        &scene.fluid,
                        &flow_config,
                        &unsteady,
                        |t| interpolate(&options.inlet_schedule, t),
                        gate,
                    )
                    .map_err(|e| solver_failure(&e))?;
                    averaged_steps = Some(run.averaged_steps);
                    FvFlow {
                        field: run.mean_field,
                        velocity_m_s: run.mean_velocity_m_s,
                        ..run.flow
                    }
                }
                None => simple_flow(&domain, &scene.fluid, &flow_config, gate)
                    .map_err(|e| solver_failure(&e))?,
            };
            if scene.turbulence != Turbulence::Laminar {
                setup.eddy_conductivity_w_m_k = flow.eddy_conductivity(&scene.fluid);
            }
            let energy = if let Some(transient) = frozen_transient {
                let initial = transient
                    .initial_temperature_k
                    .or_else(|| {
                        scene.faces.iter().find_map(|rule| match rule {
                            FaceRule::Inlet { temperature, .. }
                            | FaceRule::Fan { temperature, .. } => Some(*temperature),
                            FaceRule::Opening { ambient, .. } => Some(*ambient),
                            _ => None,
                        })
                    })
                    .ok_or_else(|| bad("transient.initial_temperature_k is required here"))?;
                let config = TransientConfig {
                    time_step_s: transient.time_step_s,
                    steps: transient.steps,
                    energy: scene.convection.energy_config(),
                };
                // The accepted endpoint owns every output. A storage problem
                // need not have a steady solution (e.g. an insulated heater).
                let mut solution = march_energy(
                    &domain,
                    &scene.fluid,
                    &scene.materials,
                    &flow.field,
                    &setup,
                    &vec![initial; domain.cell_count()],
                    |t| transient.scale(t),
                    &config,
                    radiation.as_ref(),
                    gate,
                )
                .map_err(|e| solver_failure(&e))?;
                let energy = solution
                    .final_energy
                    .take()
                    .ok_or_else(|| bad("transient march returned no accepted energy step"))?;
                march = Some(solution);
                energy
            } else {
                match &radiation {
                    Some(config) => {
                        let (energy, report) = solve_energy_radiating(
                            &domain,
                            &scene.fluid,
                            &scene.materials,
                            &flow.field,
                            &setup,
                            &scene.convection.energy_config(),
                            config,
                            gate,
                        )
                        .map_err(|e| solver_failure(&e))?;
                        radiated =
                            Some((report.radiated_w, report.iterations, report.exposed_faces));
                        energy
                    }
                    None => solve_energy(
                        &domain,
                        &scene.fluid,
                        &scene.materials,
                        &flow.field,
                        &setup,
                        &scene.convection.energy_config(),
                        gate,
                    )
                    .map_err(|e| solver_failure(&e))?,
                }
            };
            (flow, energy, None)
        };
    let wall_s = started.elapsed().as_secs_f64();
    let final_record = march.as_ref().and_then(|m| m.records.last());
    let power_scale = frozen_transient
        .zip(final_record)
        .map_or(1.0, |(transient, record)| transient.scale(record.time_s));
    let temperature = &energy.temperature;
    let probes = read_probes(scene, &domain, temperature, &flow.velocity_m_s);
    if let Some(path) = &scene.vtk {
        write_vtk(
            path,
            &domain,
            &scene.grid,
            temperature,
            &flow.velocity_m_s,
            &flow.pressure_pa,
            None,
        )?;
    }
    // Per-material and per-source temperatures.
    let mut material_rows = Vec::new();
    for (index, material) in scene.materials.iter().enumerate() {
        if material.label == COMPACT_MATERIAL {
            continue;
        }
        let cells: Vec<usize> = (0..domain.cell_count())
            .filter(|&c| domain.voxel_at(c) == Voxel::Solid(u16::try_from(index).expect("bounded")))
            .collect();
        if cells.is_empty() {
            continue;
        }
        let max = cells
            .iter()
            .map(|&c| temperature[c])
            .fold(f64::NEG_INFINITY, f64::max);
        let mean = cells.iter().map(|&c| temperature[c]).sum::<f64>() / cells.len() as f64;
        material_rows.push((material.label.clone(), cells.len(), max, mean));
    }
    let mut source_rows = Vec::new();
    for (source, count) in scene.sources.iter().zip(&source_cells) {
        let max = (0..domain.cell_count())
            .filter(|&c| {
                let [x, y, z] = domain.coords(c);
                !domain.is_fluid(c) && source.region.contains(probe(domain.center(x, y, z), tie))
            })
            .map(|c| temperature[c])
            .fold(f64::NEG_INFINITY, f64::max);
        source_rows.push((
            source.name.clone(),
            source.power_w * power_scale,
            *count,
            max,
        ));
    }
    let hottest = (0..domain.cell_count())
        .filter(|&c| !domain.is_fluid(c))
        .max_by(|&a, &b| temperature[a].total_cmp(&temperature[b]))
        .map(|c| {
            let [x, y, z] = domain.coords(c);
            (temperature[c], domain.center(x, y, z))
        });
    let max_speed = flow
        .velocity_m_s
        .iter()
        .map(|v| fs_math::det::sqrt(v.iter().map(|x| x * x).sum::<f64>()))
        .fold(0.0f64, f64::max);
    let findings = findings::of_steady_solve(
        scene,
        &domain,
        &flow.velocity_m_s,
        averaged_steps.is_some(),
        &energy,
        gate,
    )?;
    let r = &flow.report;
    let b = &energy.report.balance;
    // Storage is a physical contribution during a march, not a steady-balance
    // defect. The shared transient ledger includes radiation and fixed cells.
    let balance_residual = final_record.map_or(b.relative_residual, |record| {
        let scale = record
            .source_j
            .abs()
            .max(record.stored_energy_change_j.abs())
            .max(record.boundary_outflow_j.abs())
            .max(1e-30);
        record.closure_j.abs() / scale
    });
    let nu = scene.fluid.kinematic_viscosity_m2_s;
    let max_eddy_ratio = flow
        .eddy_viscosity_m2_s
        .iter()
        .fold(0.0f64, |m, nu_t| m.max(nu_t / nu));
    let turbulence_name = match scene.turbulence {
        Turbulence::Laminar => "laminar",
        Turbulence::Lvel => "lvel",
    };
    let solver_name = if material_feedback.is_some() {
        "fv-simplec-material"
    } else if couplings.is_some() {
        "fv-simplec-boussinesq"
    } else if averaged_steps.is_some() {
        "fv-simplec-unsteady-mean-flow"
    } else if march.is_some() {
        "fv-simplec-frozen-flow-transient"
    } else {
        "fv-simplec"
    };
    let no_claim = if material_feedback.is_some() {
        material::EVOLVING_NO_CLAIM
    } else {
        NO_CLAIM
    };
    let outside = material::outside_card_range(scene, &domain, temperature);
    let no_claim = material::no_claim_with(&outside, no_claim);
    if json_mode || capture_json.is_some() {
        let mut out = format!(
            "{{\"schema\":{},\"status\":\"completed\",\"solver\":{},\"cells\":{},\"fluid_cells\":{},\"voxel_m\":{},\"graded\":{}",
            quote(RESULT_SCHEMA),
            quote(solver_name),
            domain.cell_count(),
            domain.fluid_count(),
            num(scene.dx)?,
            scene.grid.uniform.is_none()
        );
        scene.convection.append_json(&mut out);
        scene.append_material_inputs(&mut out);
        if let Some(evidence) = &material_feedback {
            let _ = write!(out, ",\"material_feedback\":{evidence}");
        }
        let _ = write!(
            out,
            ",\"flow\":{{\"iterations\":{},\"mass_residual\":{},\"momentum_residual\":{},\"inflow_m3_s\":{},\"outflow_m3_s\":{},\"max_divergence_m3_s\":{},\"max_speed_m_s\":{},\"max_cell_reynolds\":{}",
            r.iterations,
            num(r.mass_residual)?,
            num(r.momentum_residual)?,
            num(r.inflow_m3_s)?,
            num(r.outflow_m3_s)?,
            num(r.max_divergence_m3_s)?,
            num(max_speed)?,
            num(r.max_cell_reynolds)?
        );
        let _ = write!(out, ",\"turbulence\":{}", quote(turbulence_name));
        if scene.turbulence != Turbulence::Laminar {
            let _ = write!(
                out,
                ",\"max_eddy_viscosity_ratio\":{},\"turbulent_prandtl\":{}",
                num(max_eddy_ratio)?,
                num(flow.turbulent_prandtl)?
            );
        }
        if let Some(couplings) = couplings {
            let _ = write!(out, ",\"energy_couplings\":{couplings}");
        }
        if let Some(steps) = averaged_steps {
            let _ = write!(out, ",\"averaged_steps\":{steps}");
        }
        if let Some((q, dp, mismatch)) = r.fan {
            let _ = write!(
                out,
                ",\"fan_flow_m3_s\":{},\"fan_pressure_pa\":{},\"fan_residual\":{}",
                num(q)?,
                num(dp)?,
                num(mismatch)?
            );
        }
        if !r.internal_fans.is_empty() {
            out.push_str(",\"internal_fans\":[");
            for (i, ((name, _), &(q, dp))) in
                scene.internal_fans.iter().zip(&r.internal_fans).enumerate()
            {
                if i > 0 {
                    out.push(',');
                }
                let _ = write!(
                    out,
                    "{{\"name\":{},\"flow_m3_s\":{},\"pressure_rise_pa\":{}}}",
                    quote(name),
                    num(q)?,
                    num(dp)?
                );
            }
            out.push(']');
        }
        let _ = write!(
            out,
            "}},\"energy\":{{\"iterations\":{},\"relative_residual\":{},\"source_w\":{},\"boundary_outflow_w\":{},\"advective_outflow_w\":{},\"sink_outflow_w\":{},\"balance_relative_residual\":{},\"max_cell_peclet\":{}",
            energy.report.iterations,
            num(energy.report.relative_residual)?,
            num(b.source_w)?,
            num(b.boundary_outflow_w)?,
            num(b.advective_outflow_w)?,
            num(b.sink_outflow_w)?,
            num(balance_residual)?,
            num(energy.report.max_cell_peclet)?
        );
        if let Some(record) = final_record {
            let dt = frozen_transient.expect("accepted frozen march").time_step_s;
            let _ = write!(
                out,
                ",\"storage_rate_w\":{},\"physical_outflow_w\":{},\"closure_w\":{}",
                num(record.stored_energy_change_j / dt)?,
                num(record.boundary_outflow_j / dt)?,
                num(record.closure_j / dt)?
            );
        }
        out.push('}');
        if let Some(record) = final_record
            && radiation.is_some()
        {
            let _ = write!(
                out,
                ",\"radiation\":{{\"radiated_w\":{},\"rays_per_face\":{},\"surface_exchange\":{}}}",
                num(record.radiated_w)?,
                scene.rays_per_face,
                scene.surface_exchange
            );
        }
        if let Some((w, iterations, faces)) = radiated {
            let _ = write!(
                out,
                ",\"radiation\":{{\"radiated_w\":{},\"iterations\":{iterations},\"exposed_faces\":{faces},\"rays_per_face\":{},\"surface_exchange\":{}}}",
                num(w)?,
                scene.rays_per_face,
                scene.surface_exchange
            );
        }
        out.push_str(",\"materials\":[");
        for (i, (name, cells, max, mean)) in material_rows.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            let _ = write!(
                out,
                "{{\"name\":{},\"cells\":{cells},\"max_temperature_k\":{},\"mean_temperature_k\":{}}}",
                quote(name),
                num(*max)?,
                num(*mean)?
            );
        }
        out.push_str("],\"sources\":[");
        for (i, (name, power, cells, max)) in source_rows.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            let _ = write!(
                out,
                "{{\"name\":{},\"power_w\":{},\"cells\":{cells},\"max_temperature_k\":{}}}",
                quote(name),
                num(*power)?,
                num(*max)?
            );
        }
        out.push(']');
        if !scene.components.is_empty() {
            out.push_str(",\"components\":[");
            for (i, ((name, part), junction)) in
                scene.components.iter().zip(&energy.junctions).enumerate()
            {
                if i > 0 {
                    out.push(',');
                }
                let _ = write!(
                    out,
                    "{{\"name\":{},\"power_w\":{},\"junction_temperature_k\":{},\"case_w\":{},\"board_w\":{}}}",
                    quote(name),
                    num(part.power_w * power_scale)?,
                    num(junction.temperature_k)?,
                    num(junction.case_w)?,
                    num(junction.board_w)?
                );
            }
            out.push(']');
        }
        if let Some(march) = &march {
            // At most ~200 records: every k-th step and the last.
            let every = march.records.len().div_ceil(200).max(1);
            let worst_closure = march
                .records
                .iter()
                .fold(0.0f64, |m, r| m.max(r.closure_j.abs()));
            let _ = write!(
                out,
                ",\"transient\":{{\"steps\":{},\"worst_step_closure_j\":{},\"final_max_solid_temperature_k\":{},\"records\":[",
                march.records.len(),
                num(worst_closure)?,
                num(march
                    .records
                    .last()
                    .map_or(f64::NAN, |r| r.max_solid_temperature_k))?
            );
            let mut first = true;
            for (i, record) in march.records.iter().enumerate() {
                if (i + 1) % every != 0 && i + 1 != march.records.len() {
                    continue;
                }
                if !first {
                    out.push(',');
                }
                first = false;
                let _ = write!(
                    out,
                    // The unsteady march's energy-balance names, so one record
                    // schema serves both flows.
                    "{{\"time_s\":{},\"max_solid_temperature_k\":{},\"radiated_w\":{},\"stored_energy_change_j\":{},\"source_energy_j\":{},\"boundary_outflow_j\":{},\"closure_j\":{}}}",
                    num(record.time_s)?,
                    num(record.max_solid_temperature_k)?,
                    num(record.radiated_w)?,
                    num(record.stored_energy_change_j)?,
                    num(record.source_j)?,
                    num(record.boundary_outflow_j)?,
                    num(record.closure_j)?
                );
            }
            out.push_str("]}");
        }
        if let Some((t, at)) = hottest {
            let _ = write!(
                out,
                ",\"max_solid_temperature_k\":{},\"max_solid_at_m\":[{},{},{}]",
                num(t)?,
                num(at[0])?,
                num(at[1])?,
                num(at[2])?
            );
        }
        out.push_str(&probes_json(&probes)?);
        if let Some(path) = &scene.vtk {
            let _ = write!(out, ",\"vtk\":{}", quote(&path.display().to_string()));
        }
        out.push_str(&material::outside_range_json(&outside));
        if !findings.is_empty() {
            out.push_str(",\"warnings\":[");
            for (i, finding) in findings.iter().enumerate() {
                let _ = write!(
                    out,
                    "{}{{\"about\":{},\"message\":{}}}",
                    if i > 0 { "," } else { "" },
                    quote(finding.about),
                    quote(&finding.message)
                );
            }
            out.push(']');
        }
        let _ = writeln!(
            out,
            ",\"wall_s\":{},\"evidence\":\"Estimated\",\"no_claim\":{}}}",
            num(wall_s)?,
            quote(&no_claim)
        );
        if let Some(slot) = capture_json {
            *slot = out.clone();
        }
        if json_mode {
            return Ok(out);
        }
    }
    let mut out = String::new();
    for finding in &findings {
        let _ = writeln!(out, "warning={}: {}", finding.about, finding.message);
    }
    let _ = write!(
        out,
        "status=completed\nsolver={solver_name}\ncells={}\nfluid_cells={}\nflow_iterations={}\nmass_residual={:e}\nmomentum_residual={:e}\ninflow_m3_s={:e}\noutflow_m3_s={:e}\nmax_speed_m_s={max_speed}\nenergy_balance_relative_residual={:e}\n",
        domain.cell_count(),
        domain.fluid_count(),
        r.iterations,
        r.mass_residual,
        r.momentum_residual,
        r.inflow_m3_s,
        r.outflow_m3_s,
        balance_residual
    );
    scene.convection.append_text(&mut out);
    if let Some(evidence) = &material_feedback {
        let _ = writeln!(out, "material_feedback={evidence}");
    }
    if let Some((power, iterations, _)) = radiated {
        let _ = writeln!(
            out,
            "radiated_w={power:e}\nradiation_iterations={iterations}"
        );
    }
    if scene.turbulence != Turbulence::Laminar {
        let _ = writeln!(
            out,
            "turbulence={turbulence_name}\nmax_eddy_viscosity_ratio={max_eddy_ratio}\nturbulent_prandtl={}",
            flow.turbulent_prandtl
        );
    }
    if let Some((q, dp, _)) = r.fan {
        let _ = writeln!(out, "fan_flow_m3_s={q:e}\nfan_pressure_pa={dp}");
    }
    for ((name, _), (q, dp)) in scene.internal_fans.iter().zip(&r.internal_fans) {
        let _ = writeln!(
            out,
            "internal_fan.{name}.flow_m3_s={q:e}\ninternal_fan.{name}.pressure_rise_pa={dp}"
        );
    }
    if let Some(record) = march.as_ref().and_then(|m| m.records.last()) {
        let _ = writeln!(
            out,
            "transient_steps={}\ntransient_final_time_s={}\ntransient_final_max_solid_temperature_k={:.4}",
            march.as_ref().map_or(0, |m| m.records.len()),
            record.time_s,
            record.max_solid_temperature_k
        );
        let dt = frozen_transient.expect("accepted frozen march").time_step_s;
        let _ = writeln!(
            out,
            "energy_storage_rate_w={:e}\nenergy_physical_outflow_w={:e}\nenergy_closure_w={:e}",
            record.stored_energy_change_j / dt,
            record.boundary_outflow_j / dt,
            record.closure_j / dt
        );
        if radiation.is_some() {
            let _ = writeln!(out, "radiated_w={:e}", record.radiated_w);
        }
    }
    for (name, cells, max, mean) in &material_rows {
        let _ = writeln!(
            out,
            "material={name} cells={cells} max_temperature_k={max:.4} mean_temperature_k={mean:.4}"
        );
    }
    for (name, power, cells, max) in &source_rows {
        let _ = writeln!(
            out,
            "source={name} power_w={power} cells={cells} max_temperature_k={max:.4}"
        );
    }
    for ((name, part), junction) in scene.components.iter().zip(&energy.junctions) {
        let _ = writeln!(
            out,
            "component={name} power_w={} junction_temperature_k={:.4} case_w={:.6} board_w={:.6}",
            part.power_w * power_scale,
            junction.temperature_k,
            junction.case_w,
            junction.board_w
        );
    }
    if let Some((t, at)) = hottest {
        let _ = writeln!(
            out,
            "max_solid_temperature_k={t:.4} at_m=({:.6},{:.6},{:.6})",
            at[0], at[1], at[2]
        );
    }
    for (name, t, v, _) in &probes {
        let _ = writeln!(
            out,
            "probe={name} temperature_k={t:.4} velocity_m_s=({:e},{:e},{:e})",
            v[0], v[1], v[2]
        );
    }
    for row in &outside {
        let _ = writeln!(out, "outside_card_range={row}");
    }
    let _ = writeln!(
        out,
        "wall_s={wall_s:.2}\nevidence=Estimated\nno_claim={no_claim}"
    );
    Ok(out)
}

fn diagnostic(code: u8, failure: &Failure, json_mode: bool) -> CommandOutput {
    let stderr = if json_mode {
        format!(
            "{{\"schema\":\"frankensim.cooling-cht.diagnostic.v1\",\"code\":{},\"message\":{}}}\n",
            quote(failure.code),
            quote(&failure.message)
        )
    } else {
        format!("{failure}\n")
    };
    CommandOutput {
        exit_code: code,
        stdout: String::new(),
        stderr,
    }
}

/// Execute `scene` under its wall-time limit: the limit trips the same
/// cancellation gate the solvers poll, so an exhausted budget publishes
/// nothing.
fn execute_within_budget(scene: &Scene, json_mode: bool) -> Result<String> {
    execute_within_budget_capturing(scene, json_mode, None)
}

fn execute_within_budget_capturing(
    scene: &Scene,
    json_mode: bool,
    capture_json: Option<&mut String>,
) -> Result<String> {
    let gate = CancelGate::new();
    let duration = Duration::try_from_secs_f64(scene.wall_seconds)
        .map_err(|_| bad("limits.wall_seconds is outside the timer's range"))?;
    if duration.is_zero() || std::time::Instant::now().checked_add(duration).is_none() {
        return Err(bad("limits.wall_seconds is outside the timer's range"));
    }
    std::thread::scope(|scope| {
        let (stop, stopped) = std::sync::mpsc::channel::<()>();
        let gate_ref = &gate;
        scope.spawn(move || {
            if matches!(
                stopped.recv_timeout(duration),
                Err(std::sync::mpsc::RecvTimeoutError::Timeout)
            ) {
                gate_ref.request();
            }
        });
        let result = execute(scene, &gate, json_mode, capture_json);
        let _ = stop.send(());
        // Only the timer above asks this gate to stop.
        result.map_err(|failure| Failure {
            message: if failure.code == "cooling-cht-cancelled" {
                format!(
                    "stopped at its time limit of {} s (`limits.wall_seconds`) before it finished",
                    scene.wall_seconds
                )
            } else {
                failure.message
            },
            ..failure
        })
    })
}

fn parse_cli_args(
    args: &[OsString],
) -> Result<(
    &std::path::Path,
    Option<&std::path::Path>,
    Option<&std::path::Path>,
)> {
    let mut scene_path: Option<&std::path::Path> = None;
    let mut ledger_path: Option<&std::path::Path> = None;
    let mut emit_fsim_path: Option<&std::path::Path> = None;
    let mut i = 0;
    while i < args.len() {
        if args[i] == "--ledger" {
            if ledger_path.is_some() {
                return Err(bad("`--ledger` may be stated at most once"));
            }
            let Some(val) = args.get(i + 1) else {
                return Err(bad("`--ledger` requires a ledger file path"));
            };
            if val.to_str().is_some_and(|s| s.starts_with('-')) {
                return Err(bad("`--ledger` requires a ledger file path"));
            }
            ledger_path = Some(std::path::Path::new(val));
            i += 2;
        } else if args[i] == "--emit-fsim" {
            if emit_fsim_path.is_some() {
                return Err(bad("`--emit-fsim` may be stated at most once"));
            }
            let Some(val) = args.get(i + 1) else {
                return Err(bad("`--emit-fsim` requires an output `.fsim` file path"));
            };
            if val.to_str().is_some_and(|s| s.starts_with('-')) {
                return Err(bad("`--emit-fsim` requires an output `.fsim` file path"));
            }
            emit_fsim_path = Some(std::path::Path::new(val));
            i += 2;
        } else if args[i].to_str().is_some_and(|s| s.starts_with('-')) {
            return Err(bad(HELP));
        } else if scene_path.is_none() {
            scene_path = Some(std::path::Path::new(&args[i]));
            i += 1;
        } else {
            return Err(bad(HELP));
        }
    }
    let Some(scene) = scene_path else {
        return Err(bad(HELP));
    };
    Ok((scene, ledger_path, emit_fsim_path))
}

fn read_bounded_external(path: &std::path::Path, cap: u64, label: &str) -> Result<Vec<u8>> {
    let mut buf = Vec::new();
    File::open(path)
        .and_then(|file| file.take(cap.saturating_add(1)).read_to_end(&mut buf))
        .map_err(|error| bad(format!("cannot read {label} `{}`: {error}", path.display())))?;
    if buf.len() as u64 > cap {
        return Err(bad(format!(
            "{label} `{}` exceeds {cap} bytes",
            path.display()
        )));
    }
    Ok(buf)
}

fn collect_external_inputs(
    root: &J,
    base: &std::path::Path,
) -> Result<Vec<crate::workflow_ledger::ExtraInput>> {
    use crate::workflow_ledger::ExtraInput;
    let mut out = Vec::new();
    if let Some(fluid) = root.get("fluid") {
        if let Some(pack) = fluid.str_field("pack") {
            let bytes = read_bounded_external(&base.join(pack), MAX_INPUT_BYTES, "fluid pack")?;
            out.push(ExtraInput {
                kind: "cht-material-pack",
                bytes,
            });
        }
        if let Some(sources) = fluid.get("sources").and_then(J::as_array) {
            for src in sources {
                for key in ["species", "nasa9", "transport"] {
                    if let Some(rel) = src.str_field(key) {
                        let bytes =
                            read_bounded_external(&base.join(rel), MAX_INPUT_BYTES, "gas source")?;
                        out.push(ExtraInput {
                            kind: "cht-gas-source-pack",
                            bytes,
                        });
                    }
                }
            }
        }
    }
    if let Some(materials) = root.get("materials").and_then(J::as_array) {
        for mat in materials {
            if let Some(pack) = mat.get("source").and_then(|s| s.str_field("pack")) {
                let bytes =
                    read_bounded_external(&base.join(pack), MAX_INPUT_BYTES, "material pack")?;
                out.push(ExtraInput {
                    kind: "cht-material-pack",
                    bytes,
                });
            }
        }
    }
    if let Some(solids) = root.get("solids").and_then(J::as_array) {
        for solid in solids {
            if let Some(stl) = solid.str_field("stl") {
                let bytes = read_bounded_external(&base.join(stl), MAX_STL_BYTES, "STL mesh")?;
                out.push(ExtraInput {
                    kind: "cht-stl-geometry",
                    bytes,
                });
            }
        }
    }
    Ok(out)
}

fn write_deterministic_json(value: &J, out: &mut String) {
    match value {
        J::Null => out.push_str("null"),
        J::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        J::Number { raw, .. } => out.push_str(raw),
        J::Str(s) => out.push_str(&quote(s)),
        J::Array(items) => {
            out.push('[');
            for (idx, item) in items.iter().enumerate() {
                if idx > 0 {
                    out.push(',');
                }
                write_deterministic_json(item, out);
            }
            out.push(']');
        }
        J::Object(entries) => {
            out.push('{');
            let mut first = true;
            for (k, v) in entries {
                if matches!(k.as_str(), "wall_s" | "vtk" | "threads") {
                    continue;
                }
                if !first {
                    out.push(',');
                }
                first = false;
                out.push_str(&quote(k));
                out.push(':');
                write_deterministic_json(v, out);
            }
            out.push('}');
        }
    }
}

#[allow(clippy::too_many_lines)] // linear claim projection across CHT modes
fn build_cht_claims(parsed: &J, scene_hash: fs_blake3::ContentHash) -> Vec<fs_package::Claim> {
    use fs_package::Claim;
    const L4_SCOPE_NOTE: &str = "Evidence color: Estimated for arbitrary single-resolution voxel CHT; L4 Validated status applies only within the declared Pires-Fonseca 2024 laminar flat-strip-fin domain (Re in [820, 2000]) verified by scripts/e2e/level_c_validation.sh.";

    let count_str = |obj: &J, key: &str| -> String {
        match obj.get(key) {
            Some(J::Number { raw, .. }) => raw.clone(),
            _ => "0".to_owned(),
        }
    };
    let no_claim = parsed.str_field("no_claim").unwrap_or(NO_CLAIM);
    let warnings = match parsed.get("warnings") {
        Some(J::Array(rows)) => rows
            .iter()
            .filter_map(|row| row.str_field("message"))
            .fold(String::new(), |all, message| {
                format!("{all} Warning: {message}.")
            }),
        _ => String::new(),
    };
    let schema = parsed.str_field("schema").unwrap_or(RESULT_SCHEMA);
    let mut claims = Vec::new();

    if schema == RESULT_SCHEMA {
        let solver = parsed.str_field("solver").unwrap_or("fv-simplec");
        let cells = count_str(parsed, "cells");
        let fluid_cells = count_str(parsed, "fluid_cells");
        if let Some(energy) = parsed.get("energy") {
            let bal_res = energy
                .get("balance_relative_residual")
                .and_then(J::as_f64)
                .unwrap_or(f64::INFINITY);
            let adv_w = energy
                .get("advective_outflow_w")
                .and_then(J::as_f64)
                .unwrap_or(0.0);
            let src_w = energy.get("source_w").and_then(J::as_f64).unwrap_or(0.0);
            let bnd_w = energy
                .get("boundary_outflow_w")
                .and_then(J::as_f64)
                .unwrap_or(0.0);
            claims.push(Claim::estimated(
                "cooling-cht.energy-balance",
                format!(
                    "Voxel CHT ({solver}, cells={cells}, fluid_cells={fluid_cells}, scene={}): source_w={src_w:.9e}, boundary_outflow_w={bnd_w:.9e}, advective_outflow_w={adv_w:.9e}, balance_relative_residual={bal_res:.3e}.{warnings} {L4_SCOPE_NOTE} {no_claim}",
                    scene_hash.to_hex()
                ),
                "cli.cooling-cht/energy-balance",
                bal_res.abs(),
            ));
        } else if let Some(transient) = parsed.get("transient") {
            let steps = count_str(transient, "steps");
            let worst = transient
                .get("worst_step_closure_j")
                .and_then(J::as_f64)
                .unwrap_or(f64::INFINITY);
            claims.push(Claim::estimated(
                "cooling-cht.transient-closure",
                format!(
                    "Unsteady voxel CHT ({solver}, cells={cells}, fluid_cells={fluid_cells}, steps={steps}, scene={}): worst_step_closure_j={worst:.3e}. {L4_SCOPE_NOTE} {no_claim}",
                    scene_hash.to_hex()
                ),
                "cli.cooling-cht/transient-closure",
                worst.abs(),
            ));
        }
        if let Some(flow) = parsed.get("flow") {
            let mass_res = flow
                .get("mass_residual")
                .or_else(|| flow.get("final_mass_residual"))
                .and_then(J::as_f64)
                .unwrap_or(f64::INFINITY);
            let inflow = flow.get("inflow_m3_s").and_then(J::as_f64).unwrap_or(0.0);
            let outflow = flow.get("outflow_m3_s").and_then(J::as_f64).unwrap_or(0.0);
            let turb = flow.str_field("turbulence").unwrap_or("laminar");
            claims.push(Claim::estimated(
                "cooling-cht.flow-conservation",
                format!(
                    "Voxel CHT flow ({solver}, turbulence={turb}, scene={}): inflow_m3_s={inflow:.9e}, outflow_m3_s={outflow:.9e}, mass_residual={mass_res:.3e}. {L4_SCOPE_NOTE}",
                    scene_hash.to_hex()
                ),
                "cli.cooling-cht/flow-conservation",
                mass_res.abs(),
            ));
        }
        if let Some(t_max) = parsed.get("max_solid_temperature_k").and_then(J::as_f64) {
            claims.push(Claim::estimated(
                "cooling-cht.max-solid-temperature",
                format!(
                    "Voxel CHT max solid temperature (scene={}): max_solid_temperature_k={t_max:.9e} K.{warnings} {L4_SCOPE_NOTE}",
                    scene_hash.to_hex()
                ),
                "cli.cooling-cht/max-solid-temperature",
                f64::INFINITY,
            ));
        }
    } else {
        claims.push(Claim::estimated(
            "cooling-cht.workflow-summary",
            format!(
                "Voxel CHT workflow ({schema}, scene={}): completed. {L4_SCOPE_NOTE} {no_claim}",
                scene_hash.to_hex()
            ),
            "cli.cooling-cht/workflow",
            f64::INFINITY,
        ));
    }

    if claims.is_empty() {
        claims.push(Claim::estimated(
            "cooling-cht.run",
            format!(
                "Voxel CHT completed (scene={}). {L4_SCOPE_NOTE} {no_claim}",
                scene_hash.to_hex()
            ),
            "cli.cooling-cht/run",
            f64::INFINITY,
        ));
    }
    claims
}

fn append_ledger_fields(
    stdout: String,
    json_mode: bool,
    ledger_path: &std::path::Path,
    sealed: &crate::workflow_ledger::SealedWorkflowRun,
) -> String {
    if json_mode {
        let trimmed = stdout.trim_end();
        if let Some(prefix) = trimmed.strip_suffix('}') {
            let mut out = String::with_capacity(trimmed.len() + 384);
            out.push_str(prefix);
            let _ = writeln!(
                out,
                ",\"run\":{},\"ledger\":{},\"source_artifact\":{},\"result_artifact\":{},\"package\":{},\"package_root\":{},\"checker\":\"pass\"}}",
                quote(&sealed.run_id),
                quote(&ledger_path.to_string_lossy()),
                quote(&sealed.source_hash.to_hex()),
                quote(&sealed.result_hash.to_hex()),
                quote(&sealed.package_path.to_string_lossy()),
                quote(&sealed.package_root.to_hex()),
            );
            return out;
        }
        stdout
    } else {
        let mut out = stdout;
        let _ = writeln!(
            out,
            "run={}\nledger={}\nsource_artifact={}\nresult_artifact={}\npackage={}\npackage_root={}\nchecker=pass",
            sealed.run_id,
            ledger_path.display(),
            sealed.source_hash.to_hex(),
            sealed.result_hash.to_hex(),
            sealed.package_path.display(),
            sealed.package_root.to_hex(),
        );
        out
    }
}

#[allow(clippy::too_many_lines)] // top-level CLI entry with optional ledger sealing
pub(super) fn run(args: &[OsString], json_mode: bool) -> CommandOutput {
    if args.len() == 1 && (args[0] == "--help" || args[0] == "-h") {
        let mut help = format!(
            "{HELP}\nSource-backed materials: fluid may declare {{mode: \"frozen\", gas: <shared gas record>}}\nor {{mode: \"frozen\", pack, state, viscosity: \"dynamic\"|\"kinematic\"}}.\nA solid material may declare source: {{mode: \"frozen\", pack, state}}.\nUse mode \"temperature-dependent\" on the gas or liquid and every solid\nsource to close steady laminar temperature feedback. For transient runs,\nuse flow \"unsteady\" with evolving fluid; resolved solids may use fixed\nstorage or all evolve with a source storage_temperature_range_k. The latter\nintegrates original Cp at fixed reference mass and solves endpoint conductivity;\ntransient.solid_storage controls nonlinear acceptance. Compact components\nuse authored constant or tabulated junction capacity alongside either\nstorage model; their occupied voxels require no material source or volumetric\ncapacity. Fluid-material\nfeedback defaults to first order even with BDF2 momentum; declare\ntransient.endpoint_coupling to converge the common physical endpoint.\nLiquids and evolving solids\nrequire temperature_axis; gas uses its original pressure and composition.\nActual fluid density owns buoyancy; no expansion_per_k override is allowed.\nCanonical packs and typed state coordinates are shared with the material\nlibraries; source coefficients cannot be overridden. See docs/COOLING_CHT_MATERIALS.md.\n"
        );
        help.push_str(convection::HELP);
        help.push_str(endpoint::HELP);
        help.push_str(sgs::HELP);
        return CommandOutput {
            exit_code: exit::SUCCESS,
            stdout: if json_mode {
                format!(
                    "{{\"schema\":{},\"help\":{}}}\n",
                    quote(RESULT_SCHEMA),
                    quote(&help)
                )
            } else {
                help
            },
            stderr: String::new(),
        };
    }
    let (scene_path, ledger_path, emit_fsim_path) = match parse_cli_args(args) {
        Ok(parsed) => parsed,
        Err(failure) => return diagnostic(exit::USAGE, &failure, json_mode),
    };
    let mut text = String::new();
    let read = File::open(scene_path)
        .and_then(|file| file.take(MAX_INPUT_BYTES + 1).read_to_string(&mut text));
    if let Err(error) = read {
        return diagnostic(exit::INPUT, &bad(error.to_string()), json_mode);
    }
    if text.len() as u64 > MAX_INPUT_BYTES {
        return diagnostic(exit::INPUT, &bad("scene exceeds 16 MiB"), json_mode);
    }
    if scene_path.extension().and_then(|e| e.to_str()) == Some("fsim")
        || text.trim_start().starts_with('(')
    {
        match crate::workflow_fsim_lowering::lift_fsim_to_json(&text) {
            Ok((schema, lifted)) if schema == crate::workflow_fsim_lowering::CHT_LOWERING_SCHEMA => {
                text = lifted;
            }
            Ok((schema, _)) => {
                return diagnostic(
                    exit::REFUSED,
                    &Failure {
                        code: "cooling-cht-fsim-schema",
                        message: format!(
                            "lowered .fsim carries schema `{schema}`, expected `{}`",
                            crate::workflow_fsim_lowering::CHT_LOWERING_SCHEMA
                        ),
                    },
                    json_mode,
                );
            }
            Err(err) => {
                return diagnostic(
                    exit::REFUSED,
                    &Failure {
                        code: err.code,
                        message: err.message,
                    },
                    json_mode,
                );
            }
        }
    }
    if let Some(emit_path) = emit_fsim_path {
        let lowered = match crate::workflow_fsim_lowering::lower_cooling_cht_json_to_fsim(&text) {
            Ok(fsim) => fsim,
            Err(err) => {
                return diagnostic(
                    exit::REFUSED,
                    &Failure {
                        code: err.code,
                        message: err.message,
                    },
                    json_mode,
                );
            }
        };
        if let Err(why) = crate::report::write_retained(emit_path, lowered.as_bytes()) {
            return diagnostic(
                exit::REFUSED,
                &Failure {
                    code: "cooling-cht-emit-fsim",
                    message: why,
                },
                json_mode,
            );
        }
    }
    let base = scene_path
        .parent()
        .map_or_else(std::path::PathBuf::new, std::path::Path::to_path_buf);
    let root = match J::parse(&text) {
        Ok(root) => root,
        Err(e) => {
            return diagnostic(
                exit::REFUSED,
                &bad(format!("invalid JSON: {e:?}")),
                json_mode,
            );
        }
    };
    let mut captured_json = String::new();
    let mut ledger_seed = 0u64;
    let mut ledger_budget = format!("{{\"max_cells\":{MAX_CELLS}}}");
    let result = if root.get("study").is_some() && root.get("grid_convergence").is_some() {
        Err(bad(
            "declare either a study or a grid_convergence block, not both",
        ))
    } else if root.get("study").is_some() {
        let slot = ledger_path.map(|_| &mut captured_json);
        study::run(&root, &base, json_mode, slot)
    } else if root.get("grid_convergence").is_some() {
        let slot = ledger_path.map(|_| &mut captured_json);
        convergence::run(&root, &base, json_mode, slot)
    } else {
        match Scene::from_root(&root, &base) {
            Ok(scene) => {
                ledger_seed = scene.ray_seed;
                ledger_budget = format!(
                    "{{\"max_cells\":{MAX_CELLS},\"max_iterations\":{},\"tolerance\":{},\"wall_seconds\":{}}}",
                    scene.max_iterations, scene.tolerance, scene.wall_seconds
                );
                let slot = ledger_path.map(|_| &mut captured_json);
                execute_within_budget_capturing(&scene, json_mode, slot)
            }
            Err(failure) => {
                let class = if failure.code == "cooling-cht-budget" {
                    exit::BUDGET
                } else {
                    exit::REFUSED
                };
                return diagnostic(class, &failure, json_mode);
            }
        }
    };
    let stdout = match result {
        Ok(stdout) => stdout,
        Err(failure) => {
            let class = match failure.code {
                "cooling-cht-cancelled" => exit::BUDGET,
                "cooling-cht-input" => exit::REFUSED,
                "cooling-cht-not-steady" => exit::BUDGET,
                _ => exit::REFUSED,
            };
            return diagnostic(class, &failure, json_mode);
        }
    };
    let Some(ledger_path) = ledger_path else {
        return CommandOutput {
            exit_code: exit::SUCCESS,
            stdout,
            stderr: String::new(),
        };
    };
    let parsed_result = match J::parse(captured_json.trim()) {
        Ok(parsed) => parsed,
        Err(e) => {
            return diagnostic(
                exit::REFUSED,
                &Failure {
                    code: "cooling-cht-ledger",
                    message: format!("cannot parse solved result JSON for ledger sealing: {e}"),
                },
                json_mode,
            );
        }
    };
    let wall_s = parsed_result
        .get("wall_s")
        .and_then(J::as_f64)
        .unwrap_or(0.0);
    let mut deterministic_json = String::with_capacity(captured_json.len());
    write_deterministic_json(&parsed_result, &mut deterministic_json);
    let extra_inputs = match collect_external_inputs(&root, &base) {
        Ok(inputs) => inputs,
        Err(failure) => return diagnostic(exit::INPUT, &failure, json_mode),
    };
    let scene_hash = fs_blake3::hash_bytes(text.as_bytes());
    let no_claim = parsed_result.str_field("no_claim").unwrap_or(NO_CLAIM);
    let claims = build_cht_claims(&parsed_result, scene_hash);
    let sealed = match crate::workflow_ledger::seal_run(crate::workflow_ledger::SealRequest {
        kind: crate::workflow_ledger::WorkflowKind::CoolingCht,
        ledger_path,
        source_bytes: text.as_bytes(),
        extra_inputs,
        deterministic_result_json: deterministic_json.as_bytes(),
        seed: ledger_seed,
        budget_json: &ledger_budget,
        authority: "Estimated",
        evidence: "Estimated",
        no_claim,
        claims,
        wall_s,
    }) {
        Ok(sealed) => sealed,
        Err(err) => {
            return diagnostic(
                err.exit_code,
                &Failure {
                    code: err.code,
                    message: err.message,
                },
                json_mode,
            );
        }
    };
    CommandOutput {
        exit_code: exit::SUCCESS,
        stdout: append_ledger_fields(stdout, json_mode, ledger_path, &sealed),
        stderr: String::new(),
    }
}
