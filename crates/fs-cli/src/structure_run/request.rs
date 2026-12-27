//! `frankensim.structure-run.request.v0`: one structural model, its loads and
//! the analyses to run, in coherent SI.
//!
//! The reader fills in nothing. A missing number, an unknown field, a repeated
//! name or an unresolved reference refuses the request and names the place.
//! Sections, materials and actions are referenced by name and defined once in
//! `records`, so a run depends on its request and on nothing else.

use std::collections::BTreeMap;

use fs_solid::frame3d::{
    BeamKind, BeamSection, ClassificationPolicy, DeclaredScales, EndDof, Frame3dModel,
    GroundSpring, LoadAxes, LoadCase, Member, MemberEigenstrain, MemberLoad, NodalLoad,
    PencilReduction, PrescribedDisplacement, RIGID_END, ShearAreas, Support, ThroughMembers,
};

use crate::json_read::JsonValue;

/// Value of the request's `schema` field.
pub const REQUEST_SCHEMA: &str = "frankensim.structure-run.request.v0";

/// Analysis kinds that exist in the registry but have no implementation yet.
const NOT_SHIPPED: [&str; 4] = ["modal", "rsa", "nonlinear_static", "response_history"];

/// Model fields that are part of the schema but not yet carried by the solver.
const UNSHIPPED_FEATURES: [&str; 4] = ["shells", "constraints", "masses", "damping"];

/// Where and why a request was refused.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RequestError {
    pub at: String,
    pub what: String,
}

type Read<T> = Result<T, RequestError>;

fn refuse<T>(at: &str, what: impl Into<String>) -> Read<T> {
    Err(RequestError {
        at: at.to_owned(),
        what: what.into(),
    })
}

/// One analysis to run.
#[derive(Debug, Clone, PartialEq)]
pub enum Analysis {
    LinearStatic {
        id: String,
        /// Names of cases or combinations.
        cases: Vec<String>,
    },
    Buckling {
        id: String,
        base_case: String,
        count: usize,
        reduction: PencilReduction,
    },
    /// A registered kind without an implementation.
    NotShipped { id: String, kind: String },
}

/// What the report should contain beyond classes and receipts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Outputs {
    pub displacements: bool,
    pub reactions: bool,
    /// Evenly spaced plotting stations per member, and exact extrema.
    pub member_forces: Option<(usize, bool)>,
}

/// An admitted request.
#[derive(Debug, Clone)]
pub struct Request {
    pub pin: [String; 2],
    pub frame: String,
    pub frame_transform: [[f64; 3]; 3],
    pub node_ids: Vec<String>,
    pub member_ids: Vec<String>,
    pub spring_ids: Vec<String>,
    /// The model to solve, with members cut at the nodes they run through.
    pub model: Frame3dModel,
    /// The members of the request behind the members of `model`.
    pub through: ThroughMembers,
    /// Schema fields the request uses and the solver does not carry.
    pub unshipped_features: Vec<&'static str>,
    /// Cases and combinations by name, as loads on `model`.
    pub cases: BTreeMap<String, LoadCase>,
    pub analyses: Vec<Analysis>,
    pub outputs: Outputs,
    pub scales: DeclaredScales,
    pub policy: ClassificationPolicy,
    pub max_iterations: usize,
}

/// An object whose fields must all be known.
struct Fields<'a> {
    at: String,
    fields: &'a [(String, JsonValue)],
}

impl<'a> Fields<'a> {
    fn new(value: &'a JsonValue, at: &str, known: &[&str]) -> Read<Self> {
        let Some(fields) = value.as_object() else {
            return refuse(at, "expected an object");
        };
        if let Some((name, _)) = fields
            .iter()
            .find(|(name, _)| !known.contains(&name.as_str()))
        {
            return refuse(
                at,
                format!("unknown field `{name}`; known: {}", known.join(", ")),
            );
        }
        Ok(Self {
            at: at.to_owned(),
            fields,
        })
    }

    fn place(&self, name: &str) -> String {
        if self.at.is_empty() {
            name.to_owned()
        } else {
            format!("{}.{name}", self.at)
        }
    }

    fn optional(&self, name: &str) -> Option<&'a JsonValue> {
        self.fields.iter().find(|(n, _)| n == name).map(|(_, v)| v)
    }

    fn get(&self, name: &str) -> Read<&'a JsonValue> {
        match self.optional(name) {
            Some(value) => Ok(value),
            None => refuse(&self.place(name), "is missing"),
        }
    }

    fn text(&self, name: &str) -> Read<&'a str> {
        match self.get(name)?.as_str() {
            Some(text) if !text.is_empty() => Ok(text),
            _ => refuse(&self.place(name), "expected a non-empty string"),
        }
    }

    fn flag(&self, name: &str) -> Read<bool> {
        flag(self.get(name)?, &self.place(name))
    }

    fn number(&self, name: &str) -> Read<f64> {
        number(self.get(name)?, &self.place(name))
    }

    fn count(&self, name: &str, largest: u32) -> Read<usize> {
        let value = self.number(name)?;
        if value.fract() != 0.0 || !(0.0..=f64::from(largest)).contains(&value) {
            return refuse(
                &self.place(name),
                format!("expected an integer from 0 to {largest}"),
            );
        }
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        Ok(value as usize)
    }

    fn vector<const N: usize>(&self, name: &str) -> Read<[f64; N]> {
        array(self.get(name)?, &self.place(name), number)
    }

    fn list(&self, name: &str) -> Read<impl Iterator<Item = (String, &'a JsonValue)> + use<'a>> {
        let at = self.place(name);
        match self.get(name)?.as_array() {
            Some(items) => Ok(items
                .iter()
                .enumerate()
                .map(move |(i, item)| (format!("{at}[{i}]"), item))),
            None => refuse(&at, "expected an array"),
        }
    }
}

fn number(value: &JsonValue, at: &str) -> Read<f64> {
    value
        .as_f64()
        .map_or_else(|| refuse(at, "expected a number"), Ok)
}

fn flag(value: &JsonValue, at: &str) -> Read<bool> {
    match value {
        JsonValue::Bool(b) => Ok(*b),
        _ => refuse(at, "expected true or false"),
    }
}

fn array<const N: usize, T: Copy>(
    value: &JsonValue,
    at: &str,
    read: impl Fn(&JsonValue, &str) -> Read<T>,
) -> Read<[T; N]> {
    let items = value.as_array().filter(|items| items.len() == N);
    let Some(items) = items else {
        return refuse(at, format!("expected an array of {N}"));
    };
    let read: Vec<T> = items
        .iter()
        .enumerate()
        .map(|(i, item)| read(item, &format!("{at}[{i}]")))
        .collect::<Read<_>>()?;
    Ok(core::array::from_fn(|i| read[i]))
}

/// Names in input order with their index.
#[derive(Default)]
struct Names {
    order: Vec<String>,
    index: BTreeMap<String, usize>,
}

impl Names {
    fn add(&mut self, at: &str, name: &str) -> Read<()> {
        if self
            .index
            .insert(name.to_owned(), self.order.len())
            .is_some()
        {
            return refuse(at, format!("`{name}` is defined twice"));
        }
        self.order.push(name.to_owned());
        Ok(())
    }

    fn find(&self, at: &str, value: &JsonValue) -> Read<usize> {
        let Some(name) = value.as_str() else {
            return refuse(at, "expected a name");
        };
        match self.index.get(name) {
            Some(index) => Ok(*index),
            None => refuse(at, format!("`{name}` is not defined")),
        }
    }
}

/// Properties of a section record. Shear areas are needed only by members whose
/// theory uses them.
#[derive(Clone, Copy)]
struct SectionRecord {
    area_m2: f64,
    iy_m4: f64,
    iz_m4: f64,
    torsion_m4: f64,
    shear: Option<ShearAreas>,
}

#[derive(Clone, Copy)]
struct MaterialRecord {
    young_pa: f64,
    shear_pa: f64,
    density_kg_m3: f64,
}

#[derive(Default)]
struct Records<'a> {
    sections: BTreeMap<&'a str, SectionRecord>,
    materials: BTreeMap<&'a str, MaterialRecord>,
    actions: BTreeMap<&'a str, (String, &'a JsonValue)>,
}

fn records(value: &JsonValue) -> Read<Records<'_>> {
    let mut out = Records::default();
    let Some(entries) = value.as_object() else {
        return refuse("records", "expected an object");
    };
    for (name, record) in entries {
        let at = format!("records.{name}");
        match record.str_field("kind") {
            Some("beam_section") => {
                let f = Fields::new(
                    record,
                    &at,
                    &[
                        "kind",
                        "area_m2",
                        "iy_m4",
                        "iz_m4",
                        "torsion_m4",
                        "shear_area_y_m2",
                        "shear_area_z_m2",
                    ],
                )?;
                let shear = match (f.optional("shear_area_y_m2"), f.optional("shear_area_z_m2")) {
                    (None, None) => None,
                    _ => Some(ShearAreas {
                        y_m2: f.number("shear_area_y_m2")?,
                        z_m2: f.number("shear_area_z_m2")?,
                    }),
                };
                out.sections.insert(
                    name,
                    SectionRecord {
                        area_m2: f.number("area_m2")?,
                        iy_m4: f.number("iy_m4")?,
                        iz_m4: f.number("iz_m4")?,
                        torsion_m4: f.number("torsion_m4")?,
                        shear,
                    },
                );
            }
            Some("elastic_material") => {
                let f = Fields::new(
                    record,
                    &at,
                    &["kind", "young_pa", "shear_pa", "density_kg_m3"],
                )?;
                out.materials.insert(
                    name,
                    MaterialRecord {
                        young_pa: f.number("young_pa")?,
                        shear_pa: f.number("shear_pa")?,
                        density_kg_m3: f.number("density_kg_m3")?,
                    },
                );
            }
            Some("actions") => {
                out.actions.insert(name, (at, record));
            }
            _ => {
                return refuse(
                    &format!("{at}.kind"),
                    "expected beam_section, elastic_material or actions",
                );
            }
        }
    }
    Ok(out)
}

/// Read and admit a request.
pub fn read(text: &str) -> Read<Request> {
    let root = match JsonValue::parse(text) {
        Ok(value) => value,
        Err(error) => return refuse("", error.to_string()),
    };
    let top = Fields::new(
        &root,
        "",
        &[
            "schema", "pin", "model", "records", "loads", "analyses", "outputs", "numerics",
            "budget", "seed",
        ],
    )?;
    if top.text("schema")? != REQUEST_SCHEMA {
        return refuse("schema", format!("expected `{REQUEST_SCHEMA}`"));
    }
    let pin = Fields::new(
        top.get("pin")?,
        "pin",
        &["frankensim_commit", "binary_blake3"],
    )?;
    let pin = [
        pin.text("frankensim_commit")?.to_owned(),
        pin.text("binary_blake3")?.to_owned(),
    ];
    // Nothing here is random; the seed is admitted so that callers can keep it
    // in the identity of a run.
    top.count("seed", u32::MAX)?;

    let records = records(top.get("records")?)?;
    let model = read_model(top.get("model")?, &records)?;
    let cases = read_loads(top.get("loads")?, &records, &model.nodes, &model.members)?;
    let analyses = read_analyses(&top, &cases)?;
    let refused = |at: &str, error: fs_solid::SolidError| RequestError {
        at: at.to_owned(),
        what: error.to_string(),
    };
    let (frame3d, through) = ThroughMembers::split(&model.frame3d, &model.through_nodes)
        .map_err(|error| refused("model", error))?;
    let cases = cases
        .into_iter()
        .map(|(name, case)| match through.case(&case) {
            Ok(case) => Ok((name, case)),
            Err(error) => Err(refused(&format!("loads.{name}"), error)),
        })
        .collect::<Read<BTreeMap<_, _>>>()?;

    let outputs = Fields::new(
        top.get("outputs")?,
        "outputs",
        &["displacements", "reactions", "member_forces"],
    )?;
    let member_forces = match outputs.optional("member_forces") {
        None => None,
        Some(value) => {
            let f = Fields::new(
                value,
                "outputs.member_forces",
                &["stations", "demand_extrema"],
            )?;
            Some((f.count("stations", 10_001)?, f.flag("demand_extrema")?))
        }
    };
    let outputs = Outputs {
        displacements: outputs.flag("displacements")?,
        reactions: outputs.flag("reactions")?,
        member_forces,
    };

    let (scales, policy) = read_numerics(top.get("numerics")?)?;
    let budget = Fields::new(top.get("budget")?, "budget", &["max_iterations"])?;
    let max_iterations = budget.count("max_iterations", 1_000_000)?;
    Ok(Request {
        pin,
        frame: model.frame,
        frame_transform: model.frame_transform,
        node_ids: model.nodes.order,
        member_ids: model.members.order,
        spring_ids: model.springs.order,
        model: frame3d,
        through,
        unshipped_features: model.unshipped_features,
        cases,
        analyses,
        outputs,
        scales,
        policy,
        max_iterations,
    })
}

struct ReadModel {
    frame: String,
    frame_transform: [[f64; 3]; 3],
    nodes: Names,
    members: Names,
    springs: Names,
    /// Whole members, as the request states them.
    frame3d: Frame3dModel,
    through_nodes: Vec<Vec<usize>>,
    unshipped_features: Vec<&'static str>,
}

fn read_model(value: &JsonValue, records: &Records<'_>) -> Read<ReadModel> {
    let f = Fields::new(
        value,
        "model",
        &[
            "frame",
            "frame_transform_from_bcc",
            "nodes",
            "members",
            "supports",
            "springs",
            "releases",
            "shells",
            "constraints",
            "masses",
            "damping",
        ],
    )?;
    let frame_transform = array(
        f.get("frame_transform_from_bcc")?,
        "model.frame_transform_from_bcc",
        |row, at| array::<3, f64>(row, at, number),
    )?;
    require_rotation(&frame_transform)?;

    let (mut nodes, mut members, mut springs) =
        (Names::default(), Names::default(), Names::default());
    let mut frame3d = Frame3dModel::default();
    let mut through_nodes = Vec::new();
    for (at, item) in f.list("nodes")? {
        let node = Fields::new(item, &at, &["id", "position_m"])?;
        nodes.add(&at, node.text("id")?)?;
        frame3d.nodes_m.push(node.vector("position_m")?);
    }
    for (at, item) in f.list("members")? {
        let m = Fields::new(
            item,
            &at,
            &[
                "id",
                "nodes",
                "section",
                "material",
                "theory",
                "section_z",
                "offsets_m",
                "through_nodes",
            ],
        )?;
        members.add(&at, m.text("id")?)?;
        let ends = array(m.get("nodes")?, &m.place("nodes"), |value, at| {
            nodes.find(at, value)
        })?;
        let name = m.text("section")?;
        let Some(section) = records.sections.get(name) else {
            return refuse(
                &m.place("section"),
                format!("no beam_section record `{name}`"),
            );
        };
        let name = m.text("material")?;
        let Some(material) = records.materials.get(name) else {
            return refuse(
                &m.place("material"),
                format!("no elastic_material record `{name}`"),
            );
        };
        let kind = match (m.text("theory")?, section.shear) {
            ("euler_bernoulli", _) => BeamKind::EulerBernoulli,
            ("timoshenko", Some(shear)) => BeamKind::Timoshenko(shear),
            ("timoshenko", None) => {
                return refuse(
                    &m.place("theory"),
                    "timoshenko needs a section record with shear areas",
                );
            }
            _ => {
                return refuse(&m.place("theory"), "expected euler_bernoulli or timoshenko");
            }
        };
        let offsets_m = match m.optional("offsets_m") {
            None => [[0.0; 3]; 2],
            Some(value) => array(value, &m.place("offsets_m"), |row, at| {
                array::<3, f64>(row, at, number)
            })?,
        };
        through_nodes.push(match m.optional("through_nodes") {
            None => Vec::new(),
            Some(_) => m
                .list("through_nodes")?
                .map(|(at, value)| nodes.find(&at, value))
                .collect::<Read<_>>()?,
        });
        frame3d.members.push(Member {
            nodes: ends,
            offsets_m,
            section: BeamSection {
                young_pa: material.young_pa,
                shear_pa: material.shear_pa,
                density_kg_m3: material.density_kg_m3,
                area_m2: section.area_m2,
                iy_m4: section.iy_m4,
                iz_m4: section.iz_m4,
                torsion_m4: section.torsion_m4,
            },
            kind,
            section_z: m.vector("section_z")?,
            ends: [RIGID_END; 2],
        });
    }
    let mut released = std::collections::BTreeSet::new();
    for (at, item) in f.list("releases")? {
        let r = Fields::new(item, &at, &["member", "node", "released_dofs", "springs"])?;
        let member = members.find(&r.place("member"), r.get("member")?)?;
        let node = nodes.find(&r.place("node"), r.get("node")?)?;
        let Some(end) = frame3d.members[member]
            .nodes
            .iter()
            .position(|&n| n == node)
        else {
            return refuse(&at, "the member does not end at this node");
        };
        if !released.insert((member, end)) {
            return refuse(&at, "this member end is released twice");
        }
        let free: [bool; 6] = array(r.get("released_dofs")?, &r.place("released_dofs"), flag)?;
        // Stiffness left in a released DOF; zero is a full release.
        let springs: [f64; 6] = match r.optional("springs") {
            None => [0.0; 6],
            Some(value) => array(value, &r.place("springs"), number)?,
        };
        for dof in 0..6 {
            frame3d.members[member].ends[end][dof] = match (free[dof], springs[dof] == 0.0) {
                (false, true) => EndDof::Rigid,
                (true, true) => EndDof::Released,
                (true, false) => EndDof::Spring(springs[dof]),
                (false, false) => {
                    return refuse(&at, "a spring needs its DOF in released_dofs");
                }
            };
        }
    }
    for (at, item) in f.list("supports")? {
        let s = Fields::new(item, &at, &["node", "fixed_dofs"])?;
        frame3d.supports.push(Support {
            node: nodes.find(&s.place("node"), s.get("node")?)?,
            fixed: array(s.get("fixed_dofs")?, &s.place("fixed_dofs"), flag)?,
        });
    }
    for (at, item) in f.list("springs")? {
        let s = Fields::new(item, &at, &["id", "node", "stiffness"])?;
        springs.add(&at, s.text("id")?)?;
        frame3d.springs.push(GroundSpring {
            node: nodes.find(&s.place("node"), s.get("node")?)?,
            stiffness: s.vector("stiffness")?,
        });
    }
    let mut unshipped_features = Vec::new();
    for name in UNSHIPPED_FEATURES {
        let empty = match f.optional(name) {
            None => true,
            Some(JsonValue::Array(items)) => items.is_empty(),
            Some(JsonValue::Object(items)) => items.is_empty(),
            Some(_) => return refuse(&f.place(name), "expected an array or an object"),
        };
        if !empty {
            unshipped_features.push(name);
        }
    }
    Ok(ReadModel {
        frame: f.text("frame")?.to_owned(),
        frame_transform,
        nodes,
        members,
        springs,
        frame3d,
        through_nodes,
        unshipped_features,
    })
}

/// The report carries this transform to its reader, so a reflection or a scale
/// must not pass as a rotation.
fn require_rotation(m: &[[f64; 3]; 3]) -> Read<()> {
    let dot = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let orthonormal = (0..3)
        .all(|i| (0..3).all(|j| (dot(m[i], m[j]) - if i == j { 1.0 } else { 0.0 }).abs() <= 1e-12));
    let cross = [
        m[1][1] * m[2][2] - m[1][2] * m[2][1],
        m[1][2] * m[2][0] - m[1][0] * m[2][2],
        m[1][0] * m[2][1] - m[1][1] * m[2][0],
    ];
    if orthonormal && dot(m[0], cross) > 0.0 {
        Ok(())
    } else {
        refuse(
            "model.frame_transform_from_bcc",
            "expected a proper rotation (orthonormal, determinant +1)",
        )
    }
}

fn read_loads(
    value: &JsonValue,
    records: &Records<'_>,
    nodes: &Names,
    members: &Names,
) -> Read<BTreeMap<String, LoadCase>> {
    let f = Fields::new(value, "loads", &["cases", "combinations"])?;
    let mut cases = BTreeMap::new();
    for (at, item) in f.list("cases")? {
        let c = Fields::new(item, &at, &["id", "actions"])?;
        let name = c.text("actions")?;
        let Some((place, record)) = records.actions.get(name) else {
            return refuse(&c.place("actions"), format!("no actions record `{name}`"));
        };
        let case = read_actions(record, place, nodes, members)?;
        if cases.insert(c.text("id")?.to_owned(), case).is_some() {
            return refuse(&at, "this case name is already used");
        }
    }
    let mut combined = Vec::new();
    for (at, item) in f.list("combinations")? {
        let c = Fields::new(item, &at, &["id", "factors"])?;
        let place = c.place("factors");
        let Some(factors) = c.get("factors")?.as_object().filter(|f| !f.is_empty()) else {
            return refuse(&place, "expected an object of case factors");
        };
        let mut parts = Vec::with_capacity(factors.len());
        for (name, factor) in factors {
            let Some(case) = cases.get(name) else {
                return refuse(&place, format!("`{name}` is not a load case"));
            };
            parts.push((number(factor, &format!("{place}.{name}"))?, case));
        }
        combined.push((at, c.text("id")?.to_owned(), LoadCase::combination(parts)));
    }
    for (at, name, case) in combined {
        if cases.insert(name, case).is_some() {
            return refuse(&at, "this name is already used by a case or combination");
        }
    }
    Ok(cases)
}

fn read_actions(record: &JsonValue, at: &str, nodes: &Names, members: &Names) -> Read<LoadCase> {
    let f = Fields::new(
        record,
        at,
        &["kind", "nodal", "member", "prescribed", "eigenstrain"],
    )?;
    let mut out = LoadCase::default();
    for (at, item) in f.list("nodal")? {
        let l = Fields::new(item, &at, &["node", "force_n", "moment_nm"])?;
        out.nodal.push(NodalLoad {
            node: nodes.find(&l.place("node"), l.get("node")?)?,
            force_n: l.vector("force_n")?,
            moment_nm: l.vector("moment_nm")?,
        });
    }
    for (at, item) in f.list("member")? {
        let axes = |l: &Fields<'_>| match l.text("axes")? {
            "member" => Ok(LoadAxes::Member),
            "global" => Ok(LoadAxes::Global),
            _ => refuse(&l.place("axes"), "expected member or global"),
        };
        out.member.push(match item.str_field("kind") {
            Some("point") => {
                let l = Fields::new(
                    item,
                    &at,
                    &["kind", "member", "axes", "at_m", "force_n", "moment_nm"],
                )?;
                MemberLoad::Point {
                    member: members.find(&l.place("member"), l.get("member")?)?,
                    axes: axes(&l)?,
                    at_m: l.number("at_m")?,
                    force_n: l.vector("force_n")?,
                    moment_nm: l.vector("moment_nm")?,
                }
            }
            Some("uniform") => {
                let l = Fields::new(
                    item,
                    &at,
                    &["kind", "member", "axes", "from_m", "to_m", "force_n_per_m"],
                )?;
                MemberLoad::Uniform {
                    member: members.find(&l.place("member"), l.get("member")?)?,
                    axes: axes(&l)?,
                    from_m: l.number("from_m")?,
                    // Left out, the load runs to the end of the member.
                    to_m: match l.optional("to_m") {
                        None => None,
                        Some(value) => Some(number(value, &l.place("to_m"))?),
                    },
                    force_n_per_m: l.vector("force_n_per_m")?,
                }
            }
            _ => return refuse(&format!("{at}.kind"), "expected point or uniform"),
        });
    }
    for (at, item) in f.list("prescribed")? {
        let l = Fields::new(item, &at, &["node", "dof", "value"])?;
        let dof = l.text("dof")?;
        let Some(dof) = super::DOFS.iter().position(|d| *d == dof) else {
            return refuse(&l.place("dof"), "expected ux, uy, uz, rx, ry or rz");
        };
        out.prescribed.push(PrescribedDisplacement {
            node: nodes.find(&l.place("node"), l.get("node")?)?,
            dof,
            value: l.number("value")?,
        });
    }
    for (at, item) in f.list("eigenstrain")? {
        let l = Fields::new(
            item,
            &at,
            &["member", "axial", "gradient_y_per_m", "gradient_z_per_m"],
        )?;
        out.eigenstrain.push(MemberEigenstrain {
            member: members.find(&l.place("member"), l.get("member")?)?,
            axial: l.number("axial")?,
            gradient_y: l.number("gradient_y_per_m")?,
            gradient_z: l.number("gradient_z_per_m")?,
        });
    }
    Ok(out)
}

fn read_analyses(top: &Fields<'_>, cases: &BTreeMap<String, LoadCase>) -> Read<Vec<Analysis>> {
    let known = |at: &str, value: &JsonValue| match value.as_str() {
        Some(name) if cases.contains_key(name) => Ok(name.to_owned()),
        Some(name) => refuse(at, format!("`{name}` is not a case or combination")),
        None => refuse(at, "expected a name"),
    };
    let mut ids = Names::default();
    let mut out = Vec::new();
    for (at, item) in top.list("analyses")? {
        let Some(id) = item.str_field("id").filter(|id| !id.is_empty()) else {
            return refuse(&format!("{at}.id"), "expected a non-empty string");
        };
        ids.add(&at, id)?;
        let id = id.to_owned();
        out.push(match item.str_field("kind") {
            Some("linear_static") => {
                let a = Fields::new(item, &at, &["id", "kind", "cases"])?;
                let cases = a
                    .list("cases")?
                    .map(|(at, value)| known(&at, value))
                    .collect::<Read<Vec<_>>>()?;
                if cases.is_empty() {
                    return refuse(&a.place("cases"), "names no case");
                }
                Analysis::LinearStatic { id, cases }
            }
            Some("buckling") => {
                let a = Fields::new(
                    item,
                    &at,
                    &["id", "kind", "base_case", "n", "released_ends"],
                )?;
                let count = a.count("n", 1_000)?;
                if count == 0 {
                    return refuse(&a.place("n"), "asks for no mode");
                }
                Analysis::Buckling {
                    id,
                    base_case: known(&a.place("base_case"), a.get("base_case")?)?,
                    count,
                    reduction: match a.text("released_ends")? {
                        "independent" => PencilReduction::KeepReleasedDofs,
                        "guyan" => PencilReduction::GuyanCondensation,
                        _ => {
                            return refuse(
                                &a.place("released_ends"),
                                "expected independent or guyan",
                            );
                        }
                    },
                }
            }
            Some(kind) if NOT_SHIPPED.contains(&kind) => Analysis::NotShipped {
                id,
                kind: kind.to_owned(),
            },
            _ => return refuse(&format!("{at}.kind"), "is not a registered analysis kind"),
        });
    }
    if out.is_empty() {
        return refuse("analyses", "asks for nothing");
    }
    Ok(out)
}

fn read_numerics(value: &JsonValue) -> Read<(DeclaredScales, ClassificationPolicy)> {
    let f = Fields::new(value, "numerics", &["scales", "classification"])?;
    let s = Fields::new(
        f.get("scales")?,
        "numerics.scales",
        &["length_m", "force_n", "rotation_rad"],
    )?;
    let c = Fields::new(
        f.get("classification")?,
        "numerics.classification",
        &[
            "rank_band",
            "null_residual_tol",
            "response_tol",
            "soft_stiffness",
            "symmetry_tol",
            "allow_2x2",
        ],
    )?;
    Ok((
        DeclaredScales {
            length_m: s.number("length_m")?,
            force_n: s.number("force_n")?,
            rotation_rad: s.number("rotation_rad")?,
        },
        ClassificationPolicy {
            rank_band: c.vector("rank_band")?,
            null_residual_tol: c.number("null_residual_tol")?,
            response_tol: c.number("response_tol")?,
            soft_stiffness: c.number("soft_stiffness")?,
            symmetry_tol: c.number("symmetry_tol")?,
            allow_2x2: c.flag("allow_2x2")?,
        },
    ))
}
