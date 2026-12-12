//! Canonical MJCF XML exporter (`write_mjcf_str` / `write_mjcf_with_options`),
//! matching MuJoCo `xml_native_writer.cc` (`savecompiled` / `savecanonical`).
//!
//! Serializes any [`MjcfDocument`] into deterministic, default-diffed MuJoCo XML
//! suitable for:
//! - lossless round-trip verification (`parse_mjcf_str(&write_mjcf_str(&doc))`),
//! - automated Level-B differential testing of FrankenSim assemblies directly
//!   against MuJoCo C++, and
//! - canonical content-addressable archival.
//!
//! # Safety & Determinism
//!
//! - `#![forbid(unsafe_code)]`.
//! - Uses `BTreeMap` / declaration order exclusively (zero `HashMap` iteration).
//! - Normalizes `-0.0` to `0`, escapes all XML attribute text, and refuses
//!   non-finite floats fail-closed via [`MjcfWriteError::NonFinite`].

#![forbid(unsafe_code)]

use core::fmt::{self, Write as _};
use std::collections::BTreeMap;

use crate::mjcf::{
    MjcfActuator, MjcfActuatorKind, MjcfActuatorTarget, MjcfAdhesionSide, MjcfAngleUnit,
    MjcfAssets, MjcfAttach, MjcfBody, MjcfCamera, MjcfCameraProjection, MjcfCompiler,
    MjcfContactExclude, MjcfContactPair, MjcfDefaultClass, MjcfDocument, MjcfEquality,
    MjcfEqualityKind, MjcfFlexComp, MjcfFlexCompType, MjcfFlexContact, MjcfFlexDof, MjcfFlexEdge,
    MjcfFlexEdgeEquality, MjcfFlexElastic2d, MjcfFlexElasticity, MjcfFlexPin, MjcfFlexSelfCollide,
    MjcfGeom, MjcfGeomType, MjcfHfieldAsset, MjcfInertial, MjcfJoint, MjcfJointType, MjcfKeyframe,
    MjcfLight, MjcfLightType, MjcfMaterialAsset, MjcfMeshAsset, MjcfMeshInertia, MjcfOption,
    MjcfPose, MjcfSensor, MjcfSensorKind, MjcfSite, MjcfSkin, MjcfSolRef, MjcfSpatialTendonNode,
    MjcfTendon, MjcfTendonKind, MjcfTextureAsset,
};
use crate::urdf::InertiaFromGeom;

const RAD_TO_DEG: f64 = 180.0 / core::f64::consts::PI;
const DEFAULT_SOLIMP: [f64; 5] = [0.9, 0.95, 0.001, 0.5, 2.0];
const DEFAULT_GEOM_FRICTION: [f64; 3] = [1.0, 0.005, 0.0001];
const DEFAULT_PAIR_FRICTION: [f64; 5] = [1.0, 1.0, 0.005, 0.0001, 0.0001];
const DEFAULT_SURFACE_VEL: [f64; 6] = [0.0; 6];
const DEFAULT_FLUID_COEF: [f64; 5] = [0.5, 0.25, 1.5, 1.0, 1.0];
const DEFAULT_GEAR: [f64; 6] = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0];
const DEFAULT_POLYCOEF: [f64; 5] = [0.0, 1.0, 0.0, 0.0, 0.0];
const DEFAULT_FOVY_RAD: f64 = 45.0 * core::f64::consts::PI / 180.0;
const FLOAT_EQ_TOL: f64 = 1.0e-15;

/// Refusal errors from canonical MJCF export.
#[derive(Clone, Debug, PartialEq)]
pub enum MjcfWriteError {
    /// A numeric field contained NaN or infinity.
    NonFinite {
        /// Owning XML element tag.
        element: &'static str,
        /// Offending attribute name.
        attribute: &'static str,
        /// Scalar index within the attribute vector.
        index: usize,
    },
}

impl fmt::Display for MjcfWriteError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::NonFinite {
                element,
                attribute,
                index,
            } => write!(
                f,
                "cannot export MJCF <{element} {attribute}=...>: non-finite scalar at index {index}"
            ),
        }
    }
}

impl std::error::Error for MjcfWriteError {}

/// Formatting and canonicalization controls for [`write_mjcf_with_options`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MjcfWriteOptions {
    /// Emit `<compiler angle="radian" .../>` so SI radians round-trip without
    /// degree/radian scaling error (`true` default = canonical MuJoCo `savecanonical`).
    /// When `false`, honors `doc.compiler.angle`.
    pub force_radian: bool,
    /// Omit attributes that equal MuJoCo's documented default values (`true` default).
    pub omit_defaults: bool,
    /// Emit the `<default>` class hierarchy (`false` default: resolved values are
    /// emitted directly on elements, matching MuJoCo `savecompiled`).
    pub emit_defaults: bool,
    /// Indentation unit per XML nesting level (default `"  "`).
    pub indent: &'static str,
}

impl Default for MjcfWriteOptions {
    fn default() -> Self {
        Self::canonical()
    }
}

impl MjcfWriteOptions {
    /// Canonical compiled export (`angle="radian"`, default-diffed, no `<default>` classes).
    #[must_use]
    pub const fn canonical() -> Self {
        Self {
            force_radian: true,
            omit_defaults: true,
            emit_defaults: false,
            indent: "  ",
        }
    }
}

/// Export `doc` to a canonical MJCF XML string using [`MjcfWriteOptions::canonical`].
///
/// # Errors
/// Refuses any non-finite floating-point parameter in `doc`.
pub fn write_mjcf_str(doc: &MjcfDocument) -> Result<String, MjcfWriteError> {
    write_mjcf_with_options(doc, MjcfWriteOptions::canonical())
}

/// Export `doc` to an MJCF XML string with explicit [`MjcfWriteOptions`].
///
/// # Errors
/// Refuses any non-finite floating-point parameter in `doc`.
pub fn write_mjcf_with_options(
    doc: &MjcfDocument,
    options: MjcfWriteOptions,
) -> Result<String, MjcfWriteError> {
    let mut w = XmlWriter::new(options);
    let angle_unit = if options.force_radian {
        MjcfAngleUnit::Radian
    } else {
        doc.compiler.angle
    };
    let auto_limits = doc.compiler.auto_limits;

    w.push_str("<mujoco");
    if !doc.model_name.is_empty() {
        w.attr_str("model", &doc.model_name);
    }
    w.push_str(">\n");

    write_compiler(&mut w, &doc.compiler, angle_unit)?;
    write_option(&mut w, &doc.option)?;
    if options.emit_defaults {
        write_defaults(&mut w, &doc.defaults);
    }
    write_extensions(&mut w, &doc.plugin_instances);
    write_assets(&mut w, &doc.assets, &doc.skins)?;
    write_worldbody(&mut w, doc, angle_unit, auto_limits)?;
    write_contact(&mut w, &doc.contact_pairs, &doc.contact_excludes)?;
    write_equalities(&mut w, &doc.equalities)?;
    write_tendons(&mut w, &doc.tendons, auto_limits)?;
    write_actuators(&mut w, &doc.actuators, auto_limits)?;
    write_sensors(&mut w, &doc.sensors)?;
    write_keyframes(&mut w, &doc.keyframes)?;
    write_custom(&mut w, &doc.custom)?;

    w.push_str("</mujoco>\n");
    Ok(w.buf)
}

struct XmlWriter {
    buf: String,
    options: MjcfWriteOptions,
}

impl XmlWriter {
    fn new(options: MjcfWriteOptions) -> Self {
        Self {
            buf: String::with_capacity(2048),
            options,
        }
    }

    fn push_str(&mut self, s: &str) {
        self.buf.push_str(s);
    }

    fn indent(&mut self, depth: usize) {
        for _ in 0..depth {
            self.buf.push_str(self.options.indent);
        }
    }

    fn attr_str(&mut self, name: &str, value: &str) {
        self.buf.push(' ');
        self.buf.push_str(name);
        self.buf.push_str("=\"");
        escape_xml_attr(&mut self.buf, value);
        self.buf.push('"');
    }

    fn attr_bool(&mut self, name: &str, value: bool) {
        self.attr_str(name, if value { "true" } else { "false" });
    }

    fn attr_i32(&mut self, name: &str, value: i32) {
        self.buf.push(' ');
        self.buf.push_str(name);
        self.buf.push_str("=\"");
        let _ = write!(self.buf, "{value}");
        self.buf.push('"');
    }

    fn attr_u32(&mut self, name: &str, value: u32) {
        self.buf.push(' ');
        self.buf.push_str(name);
        self.buf.push_str("=\"");
        let _ = write!(self.buf, "{value}");
        self.buf.push('"');
    }

    fn attr_usize(&mut self, name: &str, value: usize) {
        self.buf.push(' ');
        self.buf.push_str(name);
        self.buf.push_str("=\"");
        let _ = write!(self.buf, "{value}");
        self.buf.push('"');
    }

    fn attr_f64(
        &mut self,
        element: &'static str,
        name: &'static str,
        value: f64,
    ) -> Result<(), MjcfWriteError> {
        self.attr_f64_slice(element, name, &[value])
    }

    fn attr_f64_slice(
        &mut self,
        element: &'static str,
        name: &'static str,
        values: &[f64],
    ) -> Result<(), MjcfWriteError> {
        for (index, &v) in values.iter().enumerate() {
            if !v.is_finite() {
                return Err(MjcfWriteError::NonFinite {
                    element,
                    attribute: name,
                    index,
                });
            }
        }
        self.buf.push(' ');
        self.buf.push_str(name);
        self.buf.push_str("=\"");
        for (i, &v) in values.iter().enumerate() {
            if i > 0 {
                self.buf.push(' ');
            }
            push_canonical_f64(&mut self.buf, v);
        }
        self.buf.push('"');
        Ok(())
    }

    fn attr_f64_slice_dyn(
        &mut self,
        element: &'static str,
        name: &str,
        values: &[f64],
    ) -> Result<(), MjcfWriteError> {
        for (index, &v) in values.iter().enumerate() {
            if !v.is_finite() {
                return Err(MjcfWriteError::NonFinite {
                    element,
                    attribute: "extra_param",
                    index,
                });
            }
        }
        self.buf.push(' ');
        self.buf.push_str(name);
        self.buf.push_str("=\"");
        for (i, &v) in values.iter().enumerate() {
            if i > 0 {
                self.buf.push(' ');
            }
            push_canonical_f64(&mut self.buf, v);
        }
        self.buf.push('"');
        Ok(())
    }

    fn attr_i32_slice(&mut self, name: &str, values: &[i32]) {
        self.buf.push(' ');
        self.buf.push_str(name);
        self.buf.push_str("=\"");
        for (i, &v) in values.iter().enumerate() {
            if i > 0 {
                self.buf.push(' ');
            }
            let _ = write!(self.buf, "{v}");
        }
        self.buf.push('"');
    }

    fn attr_u32_slice(&mut self, name: &str, values: &[u32]) {
        self.buf.push(' ');
        self.buf.push_str(name);
        self.buf.push_str("=\"");
        for (i, &v) in values.iter().enumerate() {
            if i > 0 {
                self.buf.push(' ');
            }
            let _ = write!(self.buf, "{v}");
        }
        self.buf.push('"');
    }

    fn attr_pose(&mut self, element: &'static str, pose: MjcfPose) -> Result<(), MjcfWriteError> {
        if !self.options.omit_defaults || !slice_close(&pose.pos, &[0.0, 0.0, 0.0]) {
            self.attr_f64_slice(element, "pos", &pose.pos)?;
        }
        if !self.options.omit_defaults || !quat_is_identity(pose.quat) {
            self.attr_f64_slice(element, "quat", &pose.quat)?;
        }
        Ok(())
    }

    fn attr_solref(
        &mut self,
        element: &'static str,
        attr: &'static str,
        solref: MjcfSolRef,
        omit_if_default: bool,
    ) -> Result<(), MjcfWriteError> {
        let raw = solref.to_raw();
        if !omit_if_default
            || !self.options.omit_defaults
            || !slice_close(&raw, &MjcfSolRef::default().to_raw())
        {
            self.attr_f64_slice(element, attr, &raw)?;
        }
        Ok(())
    }

    fn attr_solimp(
        &mut self,
        element: &'static str,
        attr: &'static str,
        solimp: [f64; 5],
        omit_if_default: bool,
    ) -> Result<(), MjcfWriteError> {
        if !omit_if_default
            || !self.options.omit_defaults
            || !slice_close(&solimp, &DEFAULT_SOLIMP)
        {
            self.attr_f64_slice(element, attr, &solimp)?;
        }
        Ok(())
    }
}

fn push_canonical_f64(buf: &mut String, v: f64) {
    let clean = if v == 0.0 { 0.0 } else { v };
    let _ = write!(buf, "{clean}");
}

fn escape_xml_attr(buf: &mut String, s: &str) {
    for ch in s.chars() {
        match ch {
            '&' => buf.push_str("&amp;"),
            '<' => buf.push_str("&lt;"),
            '>' => buf.push_str("&gt;"),
            '"' => buf.push_str("&quot;"),
            '\'' => buf.push_str("&apos;"),
            c => buf.push(c),
        }
    }
}

fn scalar_close(a: f64, b: f64) -> bool {
    (a - b).abs() <= FLOAT_EQ_TOL * a.abs().max(b.abs()).max(1.0)
}

fn slice_close(a: &[f64], b: &[f64]) -> bool {
    a.len() == b.len() && a.iter().zip(b.iter()).all(|(&x, &y)| scalar_close(x, y))
}

fn quat_is_identity(q: [f64; 4]) -> bool {
    (scalar_close(q[0], 1.0) || scalar_close(q[0], -1.0))
        && scalar_close(q[1], 0.0)
        && scalar_close(q[2], 0.0)
        && scalar_close(q[3], 0.0)
}

fn format_angle(rad: f64, unit: MjcfAngleUnit) -> f64 {
    match unit {
        MjcfAngleUnit::Radian => rad,
        MjcfAngleUnit::Degree => rad * RAD_TO_DEG,
    }
}

fn write_compiler(
    w: &mut XmlWriter,
    c: &MjcfCompiler,
    angle_unit: MjcfAngleUnit,
) -> Result<(), MjcfWriteError> {
    let def = MjcfCompiler::default();
    let omit = w.options.omit_defaults;

    let mut attrs = XmlWriter::new(w.options);
    if !omit || angle_unit != def.angle {
        attrs.attr_str(
            "angle",
            match angle_unit {
                MjcfAngleUnit::Degree => "degree",
                MjcfAngleUnit::Radian => "radian",
            },
        );
    }
    if !omit || c.coordinate != def.coordinate {
        attrs.attr_str("coordinate", &c.coordinate);
    }
    if !omit || c.euler_seq != def.euler_seq {
        attrs.attr_str("eulerseq", &c.euler_seq);
    }
    if let Some(ref dir) = c.mesh_dir {
        attrs.attr_str("meshdir", dir);
    }
    if let Some(ref dir) = c.texture_dir {
        attrs.attr_str("texturedir", dir);
    }
    if let Some(ref dir) = c.asset_dir {
        attrs.attr_str("assetdir", dir);
    }
    if !omit || c.strip_path != def.strip_path {
        attrs.attr_bool("strippath", c.strip_path);
    }
    if !omit || c.auto_limits != def.auto_limits {
        attrs.attr_bool("autolimits", c.auto_limits);
    }
    if !omit || c.inertia_from_geom != def.inertia_from_geom {
        attrs.attr_str(
            "inertiafromgeom",
            match c.inertia_from_geom {
                InertiaFromGeom::Auto => "auto",
                InertiaFromGeom::True => "true",
                InertiaFromGeom::False => "false",
            },
        );
    }
    if let Some(range) = c.inertia_group_range {
        attrs.attr_i32_slice("inertiagrouprange", &range);
    }
    if !omit || c.balance_inertia != def.balance_inertia {
        attrs.attr_bool("balanceinertia", c.balance_inertia);
    }
    if !omit || !scalar_close(c.bound_mass, def.bound_mass) {
        attrs.attr_f64("compiler", "boundmass", c.bound_mass)?;
    }
    if !omit || !scalar_close(c.bound_inertia, def.bound_inertia) {
        attrs.attr_f64("compiler", "boundinertia", c.bound_inertia)?;
    }
    if !omit || c.fuse_static != def.fuse_static {
        attrs.attr_bool("fusestatic", c.fuse_static);
    }
    if !omit || c.discard_visual != def.discard_visual {
        attrs.attr_bool("discardvisual", c.discard_visual);
    }
    if let Some(m) = c.set_total_mass {
        attrs.attr_f64("compiler", "settotalmass", m)?;
    }
    if let Some(exact) = c.exact_mesh_inertia {
        attrs.attr_bool("exactmeshinertia", exact);
    }
    if !omit || c.align_free != def.align_free {
        attrs.attr_bool("alignfree", c.align_free);
    }

    if !attrs.buf.is_empty() {
        w.indent(1);
        w.push_str("<compiler");
        w.push_str(&attrs.buf);
        w.push_str("/>\n");
    }
    Ok(())
}

fn write_option(w: &mut XmlWriter, o: &MjcfOption) -> Result<(), MjcfWriteError> {
    let def = MjcfOption::default();
    let omit = w.options.omit_defaults;

    let mut attrs = XmlWriter::new(w.options);
    if !omit || !scalar_close(o.timestep_s, def.timestep_s) {
        attrs.attr_f64("option", "timestep", o.timestep_s)?;
    }
    if !omit || !slice_close(&o.gravity_m_s2, &def.gravity_m_s2) {
        attrs.attr_f64_slice("option", "gravity", &o.gravity_m_s2)?;
    }
    if !omit || !slice_close(&o.wind_m_s, &def.wind_m_s) {
        attrs.attr_f64_slice("option", "wind", &o.wind_m_s)?;
    }
    if !omit || !slice_close(&o.magnetic_t, &def.magnetic_t) {
        attrs.attr_f64_slice("option", "magnetic", &o.magnetic_t)?;
    }
    if !omit || !scalar_close(o.density_kg_m3, def.density_kg_m3) {
        attrs.attr_f64("option", "density", o.density_kg_m3)?;
    }
    if !omit || !scalar_close(o.viscosity_pa_s, def.viscosity_pa_s) {
        attrs.attr_f64("option", "viscosity", o.viscosity_pa_s)?;
    }
    if !omit || o.integrator != def.integrator {
        attrs.attr_str("integrator", &o.integrator);
    }
    if !omit || o.cone != def.cone {
        attrs.attr_str("cone", &o.cone);
    }
    if !omit || o.solver != def.solver {
        attrs.attr_str("solver", &o.solver);
    }
    if !omit || o.iterations != def.iterations {
        attrs.attr_usize("iterations", o.iterations);
    }
    if !omit || o.ls_iterations != def.ls_iterations {
        attrs.attr_usize("ls_iterations", o.ls_iterations);
    }
    if !omit || !scalar_close(o.tolerance, def.tolerance) {
        attrs.attr_f64("option", "tolerance", o.tolerance)?;
    }
    if !omit || !scalar_close(o.impratio, def.impratio) {
        attrs.attr_f64("option", "impratio", o.impratio)?;
    }
    if let Some(m) = o.o_margin {
        attrs.attr_f64("option", "o_margin", m)?;
    }
    if let Some(sr) = o.o_solref {
        attrs.attr_solref("option", "o_solref", sr, false)?;
    }
    if let Some(si) = o.o_solimp {
        attrs.attr_solimp("option", "o_solimp", si, false)?;
    }

    if attrs.buf.is_empty() && o.flags.is_empty() {
        return Ok(());
    }
    w.indent(1);
    w.push_str("<option");
    w.push_str(&attrs.buf);
    if o.flags.is_empty() {
        w.push_str("/>\n");
    } else {
        w.push_str(">\n");
        w.indent(2);
        w.push_str("<flag");
        for (k, v) in &o.flags {
            w.attr_str(k, v);
        }
        w.push_str("/>\n");
        w.indent(1);
        w.push_str("</option>\n");
    }
    Ok(())
}

fn write_defaults(w: &mut XmlWriter, defaults: &BTreeMap<String, MjcfDefaultClass>) {
    if defaults.is_empty() {
        return;
    }
    let has_any_content = defaults.values().any(|c| !c.defaults.is_empty()) || defaults.len() > 1;
    if !has_any_content {
        return;
    }
    let mut children_map: BTreeMap<Option<&str>, Vec<&MjcfDefaultClass>> = BTreeMap::new();
    for cls in defaults.values() {
        children_map
            .entry(cls.parent.as_deref())
            .or_default()
            .push(cls);
    }
    if let Some(roots) = children_map.get(&None) {
        for root in roots {
            write_default_node(w, root, &children_map, 1);
        }
    }
}

fn write_default_node(
    w: &mut XmlWriter,
    cls: &MjcfDefaultClass,
    children_map: &BTreeMap<Option<&str>, Vec<&MjcfDefaultClass>>,
    depth: usize,
) {
    w.indent(depth);
    w.push_str("<default");
    if cls.name != "main" {
        w.attr_str("class", &cls.name);
    }
    let kids = children_map.get(&Some(cls.name.as_str()));
    if cls.defaults.is_empty() && kids.is_none_or(Vec::is_empty) {
        w.push_str("/>\n");
        return;
    }
    w.push_str(">\n");
    for (tag, attrs) in &cls.defaults {
        w.indent(depth + 1);
        w.push_str("<");
        w.push_str(tag);
        for (k, v) in attrs {
            w.attr_str(k, v);
        }
        w.push_str("/>\n");
    }
    if let Some(sub) = kids {
        for child in sub {
            write_default_node(w, child, children_map, depth + 1);
        }
    }
    w.indent(depth);
    w.push_str("</default>\n");
}

fn write_custom(w: &mut XmlWriter, custom: &crate::mjcf::MjcfCustom) -> Result<(), MjcfWriteError> {
    if custom.is_empty() {
        return Ok(());
    }
    w.indent(1);
    w.push_str("<custom>\n");
    for num in &custom.numeric {
        w.indent(2);
        w.push_str("<numeric");
        w.attr_str("name", &num.name);
        if !num.data.is_empty() {
            w.attr_usize("size", num.data.len());
            w.attr_f64_slice("numeric", "data", &num.data)?;
        }
        w.push_str("/>\n");
    }
    for txt in &custom.text {
        w.indent(2);
        w.push_str("<text");
        w.attr_str("name", &txt.name);
        w.attr_str("data", &txt.data);
        w.push_str("/>\n");
    }
    for tup in &custom.tuple {
        w.indent(2);
        w.push_str("<tuple");
        w.attr_str("name", &tup.name);
        if tup.elements.is_empty() {
            w.push_str("/>\n");
        } else {
            w.push_str(">\n");
            for el in &tup.elements {
                w.indent(3);
                w.push_str("<element");
                w.attr_str("objtype", &el.objtype);
                w.attr_str("objname", &el.objname);
                if !w.options.omit_defaults || !scalar_close(el.prm, 0.0) {
                    w.attr_f64("element", "prm", el.prm)?;
                }
                w.push_str("/>\n");
            }
            w.indent(2);
            w.push_str("</tuple>\n");
        }
    }
    w.indent(1);
    w.push_str("</custom>\n");
    Ok(())
}

fn write_extensions(w: &mut XmlWriter, instances: &[crate::mjcf::MjcfPluginInstance]) {
    if instances.is_empty() {
        return;
    }
    w.indent(1);
    w.push_str("<extension>\n");
    for inst in instances {
        w.indent(2);
        w.push_str("<plugin");
        w.attr_str("plugin", &inst.plugin);
        w.push_str(">\n");
        w.indent(3);
        w.push_str("<instance");
        w.attr_str("name", &inst.name);
        if inst.config.is_empty() {
            w.push_str("/>\n");
        } else {
            w.push_str(">\n");
            for (k, v) in &inst.config {
                w.indent(4);
                w.push_str("<config");
                w.attr_str("key", k);
                w.attr_str("value", v);
                w.push_str("/>\n");
            }
            w.indent(3);
            w.push_str("</instance>\n");
        }
        w.indent(2);
        w.push_str("</plugin>\n");
    }
    w.indent(1);
    w.push_str("</extension>\n");
}

fn write_assets(
    w: &mut XmlWriter,
    assets: &MjcfAssets,
    skins: &[MjcfSkin],
) -> Result<(), MjcfWriteError> {
    if assets.meshes.is_empty()
        && assets.hfields.is_empty()
        && assets.materials.is_empty()
        && assets.textures.is_empty()
        && skins.is_empty()
    {
        return Ok(());
    }
    w.indent(1);
    w.push_str("<asset>\n");
    for tex in &assets.textures {
        write_texture_asset(w, tex)?;
    }
    for mat in &assets.materials {
        write_material_asset(w, mat)?;
    }
    for mesh in &assets.meshes {
        write_mesh_asset(w, mesh)?;
    }
    for hf in &assets.hfields {
        write_hfield_asset(w, hf)?;
    }
    for skin in skins {
        write_skin_asset(w, skin)?;
    }
    w.indent(1);
    w.push_str("</asset>\n");
    Ok(())
}

fn write_skin_asset(w: &mut XmlWriter, s: &MjcfSkin) -> Result<(), MjcfWriteError> {
    let omit = w.options.omit_defaults;
    w.indent(2);
    w.push_str("<skin");
    if !s.name.is_empty() {
        w.attr_str("name", &s.name);
    }
    if let Some(ref f) = s.file {
        w.attr_str("file", f);
    }
    if let Some(ref mat) = s.material {
        w.attr_str("material", mat);
    }
    if !omit || !slice_close(&s.rgba, &[0.5, 0.5, 0.5, 1.0]) {
        w.attr_f64_slice("skin", "rgba", &s.rgba)?;
    }
    if !omit || !scalar_close(s.inflate, 0.0) {
        w.attr_f64("skin", "inflate", s.inflate)?;
    }
    if !omit || s.group != 0 {
        w.attr_i32("group", s.group);
    }
    if !s.vertex.is_empty() {
        w.attr_f64_slice("skin", "vertex", &s.vertex)?;
    }
    if !s.texcoord.is_empty() {
        w.attr_f64_slice("skin", "texcoord", &s.texcoord)?;
    }
    if !s.face.is_empty() {
        w.attr_u32_slice("face", &s.face);
    }
    if s.bones.is_empty() {
        w.push_str("/>\n");
    } else {
        w.push_str(">\n");
        for b in &s.bones {
            w.indent(3);
            w.push_str("<bone");
            w.attr_str("body", &b.body);
            w.attr_f64_slice("bone", "bindpos", &b.bindpos)?;
            w.attr_f64_slice("bone", "bindquat", &b.bindquat)?;
            w.attr_u32_slice("vertid", &b.vertid);
            w.attr_f64_slice("bone", "vertweight", &b.vertweight)?;
            w.push_str("/>\n");
        }
        w.indent(2);
        w.push_str("</skin>\n");
    }
    Ok(())
}

fn write_texture_asset(w: &mut XmlWriter, t: &MjcfTextureAsset) -> Result<(), MjcfWriteError> {
    let omit = w.options.omit_defaults;
    w.indent(2);
    w.push_str("<texture");
    if !t.name.is_empty() {
        w.attr_str("name", &t.name);
    }
    if !omit || t.tex_type != "cube" {
        w.attr_str("type", &t.tex_type);
    }
    if let Some(ref f) = t.file {
        w.attr_str("file", f);
    }
    if let Some(ref b) = t.builtin {
        w.attr_str("builtin", b);
    }
    if let Some(c) = t.rgb1 {
        w.attr_f64_slice("texture", "rgb1", &c)?;
    }
    if let Some(c) = t.rgb2 {
        w.attr_f64_slice("texture", "rgb2", &c)?;
    }
    if let Some(width) = t.width {
        w.attr_usize("width", width);
    }
    if let Some(height) = t.height {
        w.attr_usize("height", height);
    }
    w.push_str("/>\n");
    Ok(())
}

fn write_material_asset(w: &mut XmlWriter, m: &MjcfMaterialAsset) -> Result<(), MjcfWriteError> {
    let omit = w.options.omit_defaults;
    w.indent(2);
    w.push_str("<material");
    w.attr_str("name", &m.name);
    if let Some(ref tex) = m.texture {
        w.attr_str("texture", tex);
    }
    if !omit || !slice_close(&m.rgba, &[1.0, 1.0, 1.0, 1.0]) {
        w.attr_f64_slice("material", "rgba", &m.rgba)?;
    }
    if let Some(v) = m.specular {
        w.attr_f64("material", "specular", v)?;
    }
    if let Some(v) = m.shininess {
        w.attr_f64("material", "shininess", v)?;
    }
    if let Some(v) = m.reflectance {
        w.attr_f64("material", "reflectance", v)?;
    }
    if let Some(v) = m.emission {
        w.attr_f64("material", "emission", v)?;
    }
    if let Some(v) = m.metallic {
        w.attr_f64("material", "metallic", v)?;
    }
    if let Some(v) = m.roughness {
        w.attr_f64("material", "roughness", v)?;
    }
    if let Some(tr) = m.texrepeat {
        w.attr_f64_slice("material", "texrepeat", &tr)?;
    }
    w.push_str("/>\n");
    Ok(())
}

fn write_mesh_asset(w: &mut XmlWriter, m: &MjcfMeshAsset) -> Result<(), MjcfWriteError> {
    let omit = w.options.omit_defaults;
    w.indent(2);
    w.push_str("<mesh");
    w.attr_str("name", &m.name);
    if let Some(ref f) = m.file {
        w.attr_str("file", f);
    }
    if !omit || !slice_close(&m.scale, &[1.0, 1.0, 1.0]) {
        w.attr_f64_slice("mesh", "scale", &m.scale)?;
    }
    if !omit || !slice_close(&m.refpos, &[0.0, 0.0, 0.0]) {
        w.attr_f64_slice("mesh", "refpos", &m.refpos)?;
    }
    if !omit || !quat_is_identity(m.refquat) {
        w.attr_f64_slice("mesh", "refquat", &m.refquat)?;
    }
    if !omit || m.inertia != MjcfMeshInertia::Convex {
        w.attr_str(
            "inertia",
            match m.inertia {
                MjcfMeshInertia::Exact => "exact",
                MjcfMeshInertia::Shell => "shell",
                MjcfMeshInertia::Convex => "convex",
                MjcfMeshInertia::Legacy => "legacy",
            },
        );
    }
    if !m.vertices.is_empty() {
        let mut flat = Vec::with_capacity(m.vertices.len() * 3);
        for v in &m.vertices {
            flat.extend_from_slice(v);
        }
        w.attr_f64_slice("mesh", "vertex", &flat)?;
    }
    if !m.faces.is_empty() {
        let mut flat = Vec::with_capacity(m.faces.len() * 3);
        for f in &m.faces {
            flat.extend_from_slice(f);
        }
        w.attr_u32_slice("face", &flat);
    }
    if let Some(mhv) = m.max_hull_vert {
        w.attr_usize("maxhullvert", mhv);
    }
    if let Some(ref b) = m.builtin {
        w.attr_str("builtin", b);
    }
    if !m.params.is_empty() {
        w.attr_f64_slice("mesh", "params", &m.params)?;
    }
    if let Some(ref inst) = m.plugin_instance {
        w.push_str(">\n");
        w.indent(3);
        w.push_str("<plugin");
        w.attr_str("instance", inst);
        w.push_str("/>\n");
        w.indent(2);
        w.push_str("</mesh>\n");
    } else {
        w.push_str("/>\n");
    }
    Ok(())
}

fn write_hfield_asset(w: &mut XmlWriter, h: &MjcfHfieldAsset) -> Result<(), MjcfWriteError> {
    w.indent(2);
    w.push_str("<hfield");
    w.attr_str("name", &h.name);
    if let Some(ref f) = h.file {
        w.attr_str("file", f);
    }
    if let Some(nr) = h.nrow {
        w.attr_usize("nrow", nr);
    }
    if let Some(nc) = h.ncol {
        w.attr_usize("ncol", nc);
    }
    w.attr_f64_slice("hfield", "size", &h.size)?;
    if !h.elevation.is_empty() {
        w.attr_f64_slice("hfield", "elevation", &h.elevation)?;
    }
    w.push_str("/>\n");
    Ok(())
}

fn write_worldbody(
    w: &mut XmlWriter,
    doc: &MjcfDocument,
    angle_unit: MjcfAngleUnit,
    auto_limits: bool,
) -> Result<(), MjcfWriteError> {
    w.indent(1);
    w.push_str("<worldbody>\n");
    for geom in &doc.world_geoms {
        write_geom(w, geom, 2)?;
    }
    for site in &doc.world_sites {
        write_site(w, site, 2)?;
    }
    for cam in &doc.world_cameras {
        write_camera(w, cam, angle_unit, 2)?;
    }
    for light in &doc.world_lights {
        write_light(w, light, 2)?;
    }
    for att in &doc.world_attaches {
        write_attach(w, att, 2)?;
    }
    for fc in &doc.world_flexcomps {
        write_flexcomp(w, fc, 2)?;
    }
    for body in &doc.bodies {
        write_body(w, body, angle_unit, auto_limits, 2)?;
    }
    w.indent(1);
    w.push_str("</worldbody>\n");
    Ok(())
}

fn write_body(
    w: &mut XmlWriter,
    b: &MjcfBody,
    angle_unit: MjcfAngleUnit,
    auto_limits: bool,
    depth: usize,
) -> Result<(), MjcfWriteError> {
    let omit = w.options.omit_defaults;
    w.indent(depth);
    w.push_str("<body");
    if !b.name.is_empty() {
        w.attr_str("name", &b.name);
    }
    w.attr_pose("body", b.pose)?;
    if w.options.emit_defaults
        && let Some(ref cc) = b.childclass
    {
        w.attr_str("childclass", cc);
    }
    if !omit || b.mocap {
        w.attr_bool("mocap", b.mocap);
    }
    if !omit || !scalar_close(b.gravcomp, 0.0) {
        w.attr_f64("body", "gravcomp", b.gravcomp)?;
    }

    let empty = b.inertial.is_none()
        && b.joints.is_empty()
        && b.geoms.is_empty()
        && b.sites.is_empty()
        && b.cameras.is_empty()
        && b.lights.is_empty()
        && b.attaches.is_empty()
        && b.flexcomps.is_empty()
        && b.children.is_empty();
    if empty {
        w.push_str("/>\n");
        return Ok(());
    }
    w.push_str(">\n");

    if let Some(inert) = b.inertial {
        write_inertial(w, inert, depth + 1)?;
    }
    for joint in &b.joints {
        write_joint(w, joint, angle_unit, auto_limits, depth + 1)?;
    }
    for geom in &b.geoms {
        write_geom(w, geom, depth + 1)?;
    }
    for site in &b.sites {
        write_site(w, site, depth + 1)?;
    }
    for cam in &b.cameras {
        write_camera(w, cam, angle_unit, depth + 1)?;
    }
    for light in &b.lights {
        write_light(w, light, depth + 1)?;
    }
    for att in &b.attaches {
        write_attach(w, att, depth + 1)?;
    }
    for fc in &b.flexcomps {
        write_flexcomp(w, fc, depth + 1)?;
    }
    for child in &b.children {
        write_body(w, child, angle_unit, auto_limits, depth + 1)?;
    }

    w.indent(depth);
    w.push_str("</body>\n");
    Ok(())
}

fn write_inertial(
    w: &mut XmlWriter,
    inert: MjcfInertial,
    depth: usize,
) -> Result<(), MjcfWriteError> {
    w.indent(depth);
    w.push_str("<inertial");
    // `pos` and `mass` are mandatory in MJCF `<inertial>`.
    w.attr_f64_slice("inertial", "pos", &inert.pose.pos)?;
    if inert.full_inertia_upper.is_none()
        && (!w.options.omit_defaults || !quat_is_identity(inert.pose.quat))
    {
        w.attr_f64_slice("inertial", "quat", &inert.pose.quat)?;
    }
    w.attr_f64("inertial", "mass", inert.mass_kg)?;
    if let Some(diag) = inert.diag_inertia {
        w.attr_f64_slice("inertial", "diaginertia", &diag)?;
    } else if let Some([ixx, ixy, ixz, iyy, iyz, izz]) = inert.full_inertia_upper {
        // Convert canonical upper-triangle order back to MuJoCo XML [Ixx, Iyy, Izz, Ixy, Ixz, Iyz].
        w.attr_f64_slice("inertial", "fullinertia", &[ixx, iyy, izz, ixy, ixz, iyz])?;
    }
    w.push_str("/>\n");
    Ok(())
}

fn write_joint(
    w: &mut XmlWriter,
    j: &MjcfJoint,
    angle_unit: MjcfAngleUnit,
    auto_limits: bool,
    depth: usize,
) -> Result<(), MjcfWriteError> {
    let omit = w.options.omit_defaults;
    let is_angular = matches!(j.joint_type, MjcfJointType::Hinge | MjcfJointType::Ball);
    let to_xml_q = |v: f64| if is_angular { format_angle(v, angle_unit) } else { v };

    w.indent(depth);
    if j.joint_type == MjcfJointType::Free && j.align_free.is_some() {
        w.push_str("<freejoint");
        if let Some(ref name) = j.name {
            w.attr_str("name", name);
        }
        if !omit || j.group != 0 {
            w.attr_i32("group", j.group);
        }
        if let Some(align) = j.align_free {
            w.attr_bool("align", align);
        }
        w.push_str("/>\n");
        return Ok(());
    }
    w.push_str("<joint");
    if let Some(ref name) = j.name {
        w.attr_str("name", name);
    }
    if !omit || j.joint_type != MjcfJointType::Hinge {
        w.attr_str(
            "type",
            match j.joint_type {
                MjcfJointType::Hinge => "hinge",
                MjcfJointType::Slide => "slide",
                MjcfJointType::Ball => "ball",
                MjcfJointType::Free => "free",
            },
        );
    }
    if !omit || j.group != 0 {
        w.attr_i32("group", j.group);
    }
    if !omit || !slice_close(&j.pos, &[0.0, 0.0, 0.0]) {
        w.attr_f64_slice("joint", "pos", &j.pos)?;
    }
    if !omit || !slice_close(&j.axis, &[0.0, 0.0, 1.0]) {
        w.attr_f64_slice("joint", "axis", &j.axis)?;
    }
    let auto_would_enable = auto_limits && j.range.is_some();
    if !omit || j.limited != auto_would_enable {
        w.attr_bool("limited", j.limited);
    }
    if let Some([lo, hi]) = j.range {
        w.attr_f64_slice("joint", "range", &[to_xml_q(lo), to_xml_q(hi)])?;
    }
    if !omit || !scalar_close(j.reference, 0.0) {
        w.attr_f64("joint", "ref", to_xml_q(j.reference))?;
    }
    if !omit || !scalar_close(j.spring_ref, 0.0) {
        w.attr_f64("joint", "springref", to_xml_q(j.spring_ref))?;
    }
    if !omit || !scalar_close(j.stiffness, 0.0) {
        w.attr_f64("joint", "stiffness", j.stiffness)?;
    }
    if !omit || !slice_close(&j.stiffness_poly, &[0.0, 0.0]) {
        w.attr_f64_slice("joint", "stiffnesspoly", &j.stiffness_poly)?;
    }
    if !omit || !scalar_close(j.damping, 0.0) {
        w.attr_f64("joint", "damping", j.damping)?;
    }
    if !omit || !slice_close(&j.damping_poly, &[0.0, 0.0]) {
        w.attr_f64_slice("joint", "dampingpoly", &j.damping_poly)?;
    }
    if let Some(sy) = j.spring_yield {
        w.attr_f64("joint", "springyield", to_xml_q(sy))?;
    }
    if !omit || !scalar_close(j.armature, 0.0) {
        w.attr_f64("joint", "armature", j.armature)?;
    }
    if !omit || !scalar_close(j.frictionloss, 0.0) {
        w.attr_f64("joint", "frictionloss", j.frictionloss)?;
    }
    if !omit || !scalar_close(j.margin, 0.0) {
        w.attr_f64("joint", "margin", to_xml_q(j.margin))?;
    }
    if let Some(sr) = j.solref_limit {
        w.attr_solref("joint", "solreflimit", sr, false)?;
    }
    if let Some(si) = j.solimp_limit {
        w.attr_solimp("joint", "solimplimit", si, false)?;
    }
    if let Some(sr) = j.solref_friction {
        w.attr_solref("joint", "solreffriction", sr, false)?;
    }
    if let Some(si) = j.solimp_friction {
        w.attr_solimp("joint", "solimpfriction", si, false)?;
    }
    let frc_auto = auto_limits && j.actuator_frc_range.is_some();
    if !omit || j.actuator_frc_limited != frc_auto {
        w.attr_bool("actuatorfrclimited", j.actuator_frc_limited);
    }
    if let Some(r) = j.actuator_frc_range {
        w.attr_f64_slice("joint", "actuatorfrcrange", &r)?;
    }
    if !omit || j.actuator_gravcomp {
        w.attr_bool("actuatorgravcomp", j.actuator_gravcomp);
    }
    w.push_str("/>\n");
    Ok(())
}

fn geom_type_str(t: MjcfGeomType) -> &'static str {
    match t {
        MjcfGeomType::Plane => "plane",
        MjcfGeomType::Hfield => "hfield",
        MjcfGeomType::Sphere => "sphere",
        MjcfGeomType::Capsule => "capsule",
        MjcfGeomType::Ellipsoid => "ellipsoid",
        MjcfGeomType::Cylinder => "cylinder",
        MjcfGeomType::Box => "box",
        MjcfGeomType::Mesh => "mesh",
        MjcfGeomType::Sdf => "sdf",
    }
}

fn write_geom(w: &mut XmlWriter, g: &MjcfGeom, depth: usize) -> Result<(), MjcfWriteError> {
    let omit = w.options.omit_defaults;
    w.indent(depth);
    w.push_str("<geom");
    if let Some(ref name) = g.name {
        w.attr_str("name", name);
    }
    if !omit || g.geom_type != MjcfGeomType::Sphere {
        w.attr_str("type", geom_type_str(g.geom_type));
    }
    w.attr_pose("geom", g.pose)?;
    let slen = g.size_len.min(3);
    if slen > 0 {
        w.attr_f64_slice("geom", "size", &g.size[..slen])?;
    }
    if let Some(ref mesh) = g.mesh {
        w.attr_str("mesh", mesh);
    }
    if let Some(ref hf) = g.hfield {
        w.attr_str("hfield", hf);
    }
    if !omit || g.contype != 1 {
        w.attr_u32("contype", g.contype);
    }
    if !omit || g.conaffinity != 1 {
        w.attr_u32("conaffinity", g.conaffinity);
    }
    if !omit || g.condim != 3 {
        w.attr_u32("condim", u32::from(g.condim));
    }
    if !omit || g.group != 0 {
        w.attr_i32("group", g.group);
    }
    if !omit || g.priority != 0 {
        w.attr_i32("priority", g.priority);
    }
    if let Some(f5) = g.friction_5tuple {
        w.attr_f64_slice("geom", "friction", &f5)?;
    } else if !omit || !slice_close(&g.friction, &DEFAULT_GEOM_FRICTION) {
        w.attr_f64_slice("geom", "friction", &g.friction)?;
    }
    if !omit || !scalar_close(g.solmix, 1.0) {
        w.attr_f64("geom", "solmix", g.solmix)?;
    }
    w.attr_solref("geom", "solref", g.solref, true)?;
    w.attr_solimp("geom", "solimp", g.solimp, true)?;
    if !omit || !scalar_close(g.margin, 0.0) {
        w.attr_f64("geom", "margin", g.margin)?;
    }
    if !omit || !scalar_close(g.gap, 0.0) {
        w.attr_f64("geom", "gap", g.gap)?;
    }
    if !omit || !scalar_close(g.adhesion, 0.0) {
        w.attr_f64("geom", "adhesion", g.adhesion)?;
    }
    if let Some(mass) = g.mass {
        w.attr_f64("geom", "mass", mass)?;
    } else if !omit || !scalar_close(g.density, 1000.0) {
        w.attr_f64("geom", "density", g.density)?;
    }
    if !omit || g.shell_inertia {
        w.attr_bool("shellinertia", g.shell_inertia);
    }
    if let Some(ref mat) = g.material {
        w.attr_str("material", mat);
    }
    if let Some(rgba) = g.rgba {
        w.attr_f64_slice("geom", "rgba", &rgba)?;
    }
    if !omit || !slice_close(&g.surface_vel, &DEFAULT_SURFACE_VEL) {
        w.attr_f64_slice("geom", "surfacevel", &g.surface_vel)?;
    }
    if !omit || g.fluid_shape_ellipsoid {
        w.attr_str(
            "fluidshape",
            if g.fluid_shape_ellipsoid {
                "ellipsoid"
            } else {
                "none"
            },
        );
    }
    if !omit || !slice_close(&g.fluid_coef, &DEFAULT_FLUID_COEF) {
        w.attr_f64_slice("geom", "fluidcoef", &g.fluid_coef)?;
    }
    if let Some(ref inst) = g.plugin_instance {
        w.push_str(">\n");
        w.indent(depth + 1);
        w.push_str("<plugin");
        w.attr_str("instance", inst);
        w.push_str("/>\n");
        w.indent(depth);
        w.push_str("</geom>\n");
    } else {
        w.push_str("/>\n");
    }
    Ok(())
}

fn write_site(w: &mut XmlWriter, s: &MjcfSite, depth: usize) -> Result<(), MjcfWriteError> {
    let omit = w.options.omit_defaults;
    w.indent(depth);
    w.push_str("<site");
    if let Some(ref name) = s.name {
        w.attr_str("name", name);
    }
    if !omit || s.site_type != MjcfGeomType::Sphere {
        w.attr_str("type", geom_type_str(s.site_type));
    }
    w.attr_pose("site", s.pose)?;
    let default_site_size = [0.005, 0.005, 0.005];
    let n_size = match s.site_type {
        MjcfGeomType::Sphere => 1,
        MjcfGeomType::Capsule | MjcfGeomType::Cylinder => 2,
        _ => 3,
    };
    if !omit || !slice_close(&s.size[..n_size], &default_site_size[..n_size]) {
        w.attr_f64_slice("site", "size", &s.size[..n_size])?;
    }
    if !omit || s.group != 0 {
        w.attr_i32("group", s.group);
    }
    if let Some(ref mat) = s.material {
        w.attr_str("material", mat);
    }
    if let Some(rgba) = s.rgba {
        w.attr_f64_slice("site", "rgba", &rgba)?;
    }
    if let Some(ref mesh) = s.mesh {
        w.attr_str("mesh", mesh);
    }
    w.push_str("/>\n");
    Ok(())
}

fn write_camera(
    w: &mut XmlWriter,
    c: &MjcfCamera,
    _angle_unit: MjcfAngleUnit,
    depth: usize,
) -> Result<(), MjcfWriteError> {
    let omit = w.options.omit_defaults;
    w.indent(depth);
    w.push_str("<camera");
    if let Some(ref name) = c.name {
        w.attr_str("name", name);
    }
    if !omit || c.mode != "fixed" {
        w.attr_str("mode", &c.mode);
    }
    w.attr_pose("camera", c.pose)?;
    if c.orthographic {
        if !omit || !scalar_close(c.fovy_rad, 2.0) {
            w.attr_f64("camera", "fovy", c.fovy_rad)?;
        }
    } else if !omit || !scalar_close(c.fovy_rad, DEFAULT_FOVY_RAD) {
        // MuJoCo XML reference (`body/camera/@fovy`): perspective `fovy` is always in
        // degrees regardless of `<compiler angle="..."/>`.
        w.attr_f64("camera", "fovy", c.fovy_rad.to_degrees())?;
    }
    if !omit || !scalar_close(c.ipd_m, 0.068) {
        w.attr_f64("camera", "ipd", c.ipd_m)?;
    }
    if let Some(ref target) = c.target {
        w.attr_str("target", target);
    }
    if let Some(res) = c.resolution {
        w.attr_u32_slice("resolution", &res);
    }
    if !omit || c.orthographic {
        w.attr_bool("orthographic", c.orthographic);
    }
    if !omit || c.projection != MjcfCameraProjection::Perspective {
        w.attr_str("projection", c.projection.as_str());
    }
    if let Some(dist) = c.distortion {
        w.attr_f64_slice("camera", "distortion", &dist)?;
    }
    if let Some(ref out) = c.output {
        w.attr_str("output", out);
    }
    if let Some(ss) = c.sensor_size {
        w.attr_f64_slice("camera", "sensorsize", &ss)?;
    }
    if let Some(f) = c.focal {
        w.attr_f64_slice("camera", "focal", &f)?;
    }
    if let Some(fp) = c.focal_pixel {
        w.attr_f64_slice("camera", "focalpixel", &fp)?;
    }
    if let Some(p) = c.principal {
        w.attr_f64_slice("camera", "principal", &p)?;
    }
    if let Some(pp) = c.principal_pixel {
        w.attr_f64_slice("camera", "principalpixel", &pp)?;
    }
    w.push_str("/>\n");
    Ok(())
}

fn write_light(w: &mut XmlWriter, l: &MjcfLight, depth: usize) -> Result<(), MjcfWriteError> {
    let omit = w.options.omit_defaults;
    let def = MjcfLight::default();
    w.indent(depth);
    w.push_str("<light");
    if let Some(ref name) = l.name {
        w.attr_str("name", name);
    }
    if !omit || l.mode != def.mode {
        w.attr_str("mode", &l.mode);
    }
    if let Some(ref target) = l.target {
        w.attr_str("target", target);
    }
    if !omit || l.light_type != MjcfLightType::Spot {
        w.attr_str("type", l.light_type.as_str());
    }
    if !omit || !slice_close(&l.pos, &def.pos) {
        w.attr_f64_slice("light", "pos", &l.pos)?;
    }
    if !omit || !slice_close(&l.dir, &def.dir) {
        w.attr_f64_slice("light", "dir", &l.dir)?;
    }
    if !omit || l.active != def.active {
        w.attr_bool("active", l.active);
    }
    if !omit || l.castshadow != def.castshadow {
        w.attr_bool("castshadow", l.castshadow);
    }
    if !omit || !slice_close(&l.diffuse, &def.diffuse) {
        w.attr_f64_slice("light", "diffuse", &l.diffuse)?;
    }
    if !omit || !slice_close(&l.ambient, &def.ambient) {
        w.attr_f64_slice("light", "ambient", &l.ambient)?;
    }
    if !omit || !slice_close(&l.specular, &def.specular) {
        w.attr_f64_slice("light", "specular", &l.specular)?;
    }
    if !omit || !slice_close(&l.attenuation, &def.attenuation) {
        w.attr_f64_slice("light", "attenuation", &l.attenuation)?;
    }
    if !omit || !scalar_close(l.cutoff_deg, def.cutoff_deg) {
        w.attr_f64("light", "cutoff", l.cutoff_deg)?;
    }
    if !omit || !scalar_close(l.exponent, def.exponent) {
        w.attr_f64("light", "exponent", l.exponent)?;
    }
    if !omit || !scalar_close(l.intensity, def.intensity) {
        w.attr_f64("light", "intensity", l.intensity)?;
    }
    if !omit || !scalar_close(l.bulbradius, def.bulbradius) {
        w.attr_f64("light", "bulbradius", l.bulbradius)?;
    }
    if !omit || !scalar_close(l.range, def.range) {
        w.attr_f64("light", "range", l.range)?;
    }
    w.push_str("/>\n");
    Ok(())
}

fn write_attach(w: &mut XmlWriter, a: &MjcfAttach, depth: usize) -> Result<(), MjcfWriteError> {
    w.indent(depth);
    w.push_str("<attach");
    w.attr_str("model", &a.model);
    if let Some(ref body) = a.body {
        w.attr_str("body", body);
    }
    if let Some(ref prefix) = a.prefix {
        w.attr_str("prefix", prefix);
    }
    if let Some(ref suffix) = a.suffix {
        w.attr_str("suffix", suffix);
    }
    w.attr_pose("attach", a.pose)?;
    w.push_str("/>\n");
    Ok(())
}

#[allow(clippy::too_many_lines)]
fn write_flexcomp(
    w: &mut XmlWriter,
    fc: &MjcfFlexComp,
    depth: usize,
) -> Result<(), MjcfWriteError> {
    let omit = w.options.omit_defaults;
    w.indent(depth);
    w.push_str("<flexcomp");
    w.attr_str("name", &fc.name);
    let default_type = if fc.mesh.is_some() {
        MjcfFlexCompType::Mesh
    } else {
        MjcfFlexCompType::Grid
    };
    if !omit || fc.comp_type != default_type {
        w.attr_str("type", fc.comp_type.as_str());
    }
    w.attr_pose("flexcomp", fc.pose)?;
    if !omit || fc.count != [10, 10, 10] {
        w.attr_u32_slice(
            "count",
            &[fc.count[0] as u32, fc.count[1] as u32, fc.count[2] as u32],
        );
    }
    if let Some(cc) = fc.cellcount {
        w.attr_u32_slice("cellcount", &[cc[0] as u32, cc[1] as u32, cc[2] as u32]);
    }
    if !omit || !slice_close(&fc.spacing, &[0.02, 0.02, 0.02]) {
        w.attr_f64_slice("flexcomp", "spacing", &fc.spacing)?;
    }
    if !omit || !slice_close(&fc.scale, &[1.0, 1.0, 1.0]) {
        w.attr_f64_slice("flexcomp", "scale", &fc.scale)?;
    }
    if let Some(origin) = fc.origin {
        w.attr_f64_slice("flexcomp", "origin", &origin)?;
    }
    if !omit || !scalar_close(fc.mass, 1.0) {
        w.attr_f64("flexcomp", "mass", fc.mass)?;
    }
    if !omit || !scalar_close(fc.inertiabox, 0.005) {
        w.attr_f64("flexcomp", "inertiabox", fc.inertiabox)?;
    }
    let default_dim = match fc.comp_type {
        MjcfFlexCompType::Box | MjcfFlexCompType::Cylinder | MjcfFlexCompType::Ellipsoid => 3,
        MjcfFlexCompType::Circle => 1,
        _ => 2,
    };
    if !omit || fc.dim != default_dim {
        w.attr_u32("dim", u32::from(fc.dim));
    }
    if !omit || !scalar_close(fc.radius, 0.005) {
        w.attr_f64("flexcomp", "radius", fc.radius)?;
    }
    if !omit || fc.dof != MjcfFlexDof::Full {
        w.attr_str("dof", fc.dof.as_str());
    }
    if !omit || fc.rigid {
        w.attr_bool("rigid", fc.rigid);
    }
    if !omit || fc.flatskin {
        w.attr_bool("flatskin", fc.flatskin);
    }
    if !omit || fc.group != 0 {
        w.attr_i32("group", fc.group);
    }
    if !omit || !slice_close(&fc.rgba, &[0.5, 0.5, 0.5, 1.0]) {
        w.attr_f64_slice("flexcomp", "rgba", &fc.rgba)?;
    }
    if let Some(ref mat) = fc.material {
        w.attr_str("material", mat);
    }
    if let Some(ref file) = fc.file {
        w.attr_str("file", file);
    }
    if let Some(ref mesh) = fc.mesh {
        w.attr_str("mesh", mesh);
    }
    if !fc.point.is_empty() {
        w.attr_f64_slice("flexcomp", "point", &fc.point)?;
    }
    if !fc.element.is_empty() {
        w.attr_u32_slice("element", &fc.element);
    }
    if !fc.texcoord.is_empty() {
        w.attr_f64_slice("flexcomp", "texcoord", &fc.texcoord)?;
    }

    let has_children = fc.elasticity.is_some()
        || fc.contact.is_some()
        || fc.edge.is_some()
        || !fc.pins.is_empty();
    if !has_children {
        w.push_str("/>\n");
        return Ok(());
    }
    w.push_str(">\n");

    if let Some(el) = fc.elasticity {
        write_flex_elasticity(w, el, depth + 1)?;
    }
    if let Some(ct) = fc.contact {
        write_flex_contact(w, ct, depth + 1)?;
    }
    if let Some(ed) = fc.edge {
        write_flex_edge(w, ed, depth + 1)?;
    }
    for pin in &fc.pins {
        write_flex_pin(w, pin, depth + 1);
    }

    w.indent(depth);
    w.push_str("</flexcomp>\n");
    Ok(())
}

fn write_flex_elasticity(
    w: &mut XmlWriter,
    el: MjcfFlexElasticity,
    depth: usize,
) -> Result<(), MjcfWriteError> {
    let omit = w.options.omit_defaults;
    w.indent(depth);
    w.push_str("<elasticity");
    if !omit || !scalar_close(el.young, 0.0) {
        w.attr_f64("elasticity", "young", el.young)?;
    }
    if !omit || !scalar_close(el.poisson, 0.0) {
        w.attr_f64("elasticity", "poisson", el.poisson)?;
    }
    if !omit || !scalar_close(el.shear, 0.0) {
        w.attr_f64("elasticity", "shear", el.shear)?;
    }
    if !omit || !scalar_close(el.damping, 0.0) {
        w.attr_f64("elasticity", "damping", el.damping)?;
    }
    if let Some(t) = el.thickness {
        w.attr_f64("elasticity", "thickness", t)?;
    }
    if !omit || el.elastic2d != MjcfFlexElastic2d::None {
        w.attr_str("elastic2d", el.elastic2d.as_str());
    }
    if let Some([s_stretch, s_bend]) = el.stress_yield {
        if !omit || s_stretch > 0.0 || s_bend > 0.0 {
            if s_bend > 0.0 {
                w.attr_f64_slice("elasticity", "yield", &[s_stretch, s_bend])?;
            } else {
                w.attr_f64("elasticity", "yield", s_stretch)?;
            }
        }
    }
    w.push_str("/>\n");
    Ok(())
}

fn write_flex_contact(
    w: &mut XmlWriter,
    c: MjcfFlexContact,
    depth: usize,
) -> Result<(), MjcfWriteError> {
    let omit = w.options.omit_defaults;
    w.indent(depth);
    w.push_str("<contact");
    if !omit || c.contype != 1 {
        w.attr_u32("contype", c.contype);
    }
    if !omit || c.conaffinity != 1 {
        w.attr_u32("conaffinity", c.conaffinity);
    }
    if !omit || c.condim != 3 {
        w.attr_u32("condim", u32::from(c.condim));
    }
    if !omit || c.priority != 0 {
        w.attr_i32("priority", c.priority);
    }
    if !omit || !slice_close(&c.friction, &DEFAULT_GEOM_FRICTION) {
        w.attr_f64_slice("contact", "friction", &c.friction)?;
    }
    w.attr_solref("contact", "solref", c.solref, true)?;
    w.attr_solimp("contact", "solimp", c.solimp, true)?;
    if !omit || !scalar_close(c.margin, 0.0) {
        w.attr_f64("contact", "margin", c.margin)?;
    }
    if !omit || !scalar_close(c.gap, 0.0) {
        w.attr_f64("contact", "gap", c.gap)?;
    }
    if !omit || c.selfcollide != MjcfFlexSelfCollide::Auto {
        w.attr_str("selfcollide", c.selfcollide.as_str());
    }
    if !omit || c.passive {
        w.attr_bool("passive", c.passive);
    }
    if !omit || !c.internal {
        w.attr_bool("internal", c.internal);
    }
    if !omit || c.activelayers != 1 {
        w.attr_i32("activelayers", c.activelayers);
    }
    if !omit || !scalar_close(c.adhesion, 0.0) {
        w.attr_f64("contact", "adhesion", c.adhesion)?;
    }
    if !omit || c.adhesionside != MjcfAdhesionSide::Both {
        w.attr_str("adhesionside", c.adhesionside.as_str());
    }
    w.push_str("/>\n");
    Ok(())
}

fn write_flex_edge(
    w: &mut XmlWriter,
    e: MjcfFlexEdge,
    depth: usize,
) -> Result<(), MjcfWriteError> {
    let omit = w.options.omit_defaults;
    w.indent(depth);
    w.push_str("<edge");
    if !omit || e.equality != MjcfFlexEdgeEquality::False {
        w.attr_str("equality", e.equality.as_str());
    }
    if !omit || !scalar_close(e.stiffness, 0.0) {
        w.attr_f64("edge", "stiffness", e.stiffness)?;
    }
    if !omit || !scalar_close(e.damping, 0.0) {
        w.attr_f64("edge", "damping", e.damping)?;
    }
    w.attr_solref("edge", "solref", e.solref, true)?;
    w.attr_solimp("edge", "solimp", e.solimp, true)?;
    w.push_str("/>\n");
    Ok(())
}

fn write_flex_pin(w: &mut XmlWriter, pin: &MjcfFlexPin, depth: usize) {
    w.indent(depth);
    w.push_str("<pin");
    if !pin.id.is_empty() {
        w.attr_u32_slice("id", &pin.id);
    }
    if !pin.range.is_empty() {
        w.attr_u32_slice("range", &pin.range);
    }
    if !pin.grid.is_empty() {
        w.attr_u32_slice("grid", &pin.grid);
    }
    if !pin.gridrange.is_empty() {
        w.attr_u32_slice("gridrange", &pin.gridrange);
    }
    w.push_str("/>\n");
}

fn write_contact(
    w: &mut XmlWriter,
    pairs: &[MjcfContactPair],
    excludes: &[MjcfContactExclude],
) -> Result<(), MjcfWriteError> {
    if pairs.is_empty() && excludes.is_empty() {
        return Ok(());
    }
    let omit = w.options.omit_defaults;
    w.indent(1);
    w.push_str("<contact>\n");
    for p in pairs {
        w.indent(2);
        w.push_str("<pair");
        if let Some(ref name) = p.name {
            w.attr_str("name", name);
        }
        w.attr_str("geom1", &p.geom1);
        w.attr_str("geom2", &p.geom2);
        if !omit || p.condim != 3 {
            w.attr_u32("condim", u32::from(p.condim));
        }
        if !omit || !slice_close(&p.friction, &DEFAULT_PAIR_FRICTION) {
            w.attr_f64_slice("pair", "friction", &p.friction)?;
        }
        w.attr_solref("pair", "solref", p.solref, true)?;
        if let Some(srf) = p.solref_friction {
            w.attr_solref("pair", "solreffriction", srf, false)?;
        }
        w.attr_solimp("pair", "solimp", p.solimp, true)?;
        if !omit || !scalar_close(p.margin, 0.0) {
            w.attr_f64("pair", "margin", p.margin)?;
        }
        if !omit || !scalar_close(p.gap, 0.0) {
            w.attr_f64("pair", "gap", p.gap)?;
        }
        if !omit || !scalar_close(p.adhesion, 0.0) {
            w.attr_f64("pair", "adhesion", p.adhesion)?;
        }
        w.push_str("/>\n");
    }
    for ex in excludes {
        w.indent(2);
        w.push_str("<exclude");
        if let Some(ref name) = ex.name {
            w.attr_str("name", name);
        }
        w.attr_str("body1", &ex.body1);
        w.attr_str("body2", &ex.body2);
        w.push_str("/>\n");
    }
    w.indent(1);
    w.push_str("</contact>\n");
    Ok(())
}

fn write_equalities(w: &mut XmlWriter, eqs: &[MjcfEquality]) -> Result<(), MjcfWriteError> {
    if eqs.is_empty() {
        return Ok(());
    }
    let omit = w.options.omit_defaults;
    w.indent(1);
    w.push_str("<equality>\n");
    for eq in eqs {
        w.indent(2);
        let tag = match eq.kind {
            MjcfEqualityKind::Connect { .. } => "connect",
            MjcfEqualityKind::Weld { .. } => "weld",
            MjcfEqualityKind::Distance { .. } => "distance",
            MjcfEqualityKind::Joint { .. } => "joint",
            MjcfEqualityKind::Tendon { .. } => "tendon",
            MjcfEqualityKind::Flex { .. } => "flex",
            MjcfEqualityKind::FlexStrain { .. } => "flexstrain",
        };
        w.push_str("<");
        w.push_str(tag);
        if let Some(ref name) = eq.name {
            w.attr_str("name", name);
        }
        if !omit || !eq.active {
            w.attr_bool("active", eq.active);
        }
        match &eq.kind {
            MjcfEqualityKind::Connect {
                body1,
                body2,
                site1,
                site2,
                anchor,
            } => {
                if let Some(b1) = body1 {
                    w.attr_str("body1", b1);
                }
                if let Some(b2) = body2 {
                    w.attr_str("body2", b2);
                }
                if let Some(s1) = site1 {
                    w.attr_str("site1", s1);
                }
                if let Some(s2) = site2 {
                    w.attr_str("site2", s2);
                }
                if let Some(a) = anchor {
                    w.attr_f64_slice("connect", "anchor", a)?;
                }
            }
            MjcfEqualityKind::Weld {
                body1,
                body2,
                site1,
                site2,
                anchor,
                relpose,
                torquescale,
            } => {
                if let Some(b1) = body1 {
                    w.attr_str("body1", b1);
                }
                if let Some(b2) = body2 {
                    w.attr_str("body2", b2);
                }
                if let Some(s1) = site1 {
                    w.attr_str("site1", s1);
                }
                if let Some(s2) = site2 {
                    w.attr_str("site2", s2);
                }
                if let Some(a) = anchor {
                    w.attr_f64_slice("weld", "anchor", a)?;
                }
                if let Some(rp) = relpose {
                    w.attr_f64_slice("weld", "relpose", rp)?;
                }
                if !omit || !scalar_close(*torquescale, 1.0) {
                    w.attr_f64("weld", "torquescale", *torquescale)?;
                }
            }
            MjcfEqualityKind::Distance {
                geom1,
                geom2,
                distance,
            } => {
                if let Some(g1) = geom1 {
                    w.attr_str("geom1", g1);
                }
                if let Some(g2) = geom2 {
                    w.attr_str("geom2", g2);
                }
                if let Some(d) = distance {
                    w.attr_f64("distance", "distance", *d)?;
                }
            }
            MjcfEqualityKind::Joint {
                joint1,
                joint2,
                polycoef,
            } => {
                w.attr_str("joint1", joint1);
                if let Some(j2) = joint2 {
                    w.attr_str("joint2", j2);
                }
                if !omit || !slice_close(polycoef, &DEFAULT_POLYCOEF) {
                    w.attr_f64_slice("joint", "polycoef", polycoef)?;
                }
            }
            MjcfEqualityKind::Tendon {
                tendon1,
                tendon2,
                polycoef,
            } => {
                w.attr_str("tendon1", tendon1);
                if let Some(t2) = tendon2 {
                    w.attr_str("tendon2", t2);
                }
                if !omit || !slice_close(polycoef, &DEFAULT_POLYCOEF) {
                    w.attr_f64_slice("tendon", "polycoef", polycoef)?;
                }
            }
            MjcfEqualityKind::Flex { flex } | MjcfEqualityKind::FlexStrain { flex } => {
                w.attr_str("flex", flex);
            }
        }
        w.attr_solref(tag, "solref", eq.solref, true)?;
        w.attr_solimp(tag, "solimp", eq.solimp, true)?;
        w.push_str("/>\n");
    }
    w.indent(1);
    w.push_str("</equality>\n");
    Ok(())
}

fn write_tendons(
    w: &mut XmlWriter,
    tendons: &[MjcfTendon],
    auto_limits: bool,
) -> Result<(), MjcfWriteError> {
    if tendons.is_empty() {
        return Ok(());
    }
    let omit = w.options.omit_defaults;
    w.indent(1);
    w.push_str("<tendon>\n");
    for t in tendons {
        let tag = match t.kind {
            MjcfTendonKind::Fixed { .. } => "fixed",
            MjcfTendonKind::Spatial { .. } => "spatial",
        };
        w.indent(2);
        w.push_str("<");
        w.push_str(tag);
        if let Some(ref name) = t.name {
            w.attr_str("name", name);
        }
        if !omit || t.group != 0 {
            w.attr_i32("group", t.group);
        }
        let auto_lim = auto_limits && t.range.is_some();
        if !omit || t.limited != auto_lim {
            w.attr_bool("limited", t.limited);
        }
        if let Some(r) = t.range {
            w.attr_f64_slice(tag, "range", &r)?;
        }
        if !omit || !scalar_close(t.stiffness, 0.0) {
            w.attr_f64(tag, "stiffness", t.stiffness)?;
        }
        if !omit || !scalar_close(t.damping, 0.0) {
            w.attr_f64(tag, "damping", t.damping)?;
        }
        if !omit || !scalar_close(t.frictionloss, 0.0) {
            w.attr_f64(tag, "frictionloss", t.frictionloss)?;
        }
        if !omit || !scalar_close(t.armature, 0.0) {
            w.attr_f64(tag, "armature", t.armature)?;
        }
        if let Some(sl) = t.springlength {
            if scalar_close(sl[0], sl[1]) {
                w.attr_f64(tag, "springlength", sl[0])?;
            } else {
                w.attr_f64_slice(tag, "springlength", &sl)?;
            }
        }
        if !omit || !scalar_close(t.margin, 0.0) {
            w.attr_f64(tag, "margin", t.margin)?;
        }
        if let Some(sr) = t.solref_limit {
            w.attr_solref(tag, "solreflimit", sr, false)?;
        }
        if let Some(si) = t.solimp_limit {
            w.attr_solimp(tag, "solimplimit", si, false)?;
        }
        if let Some(sr) = t.solref_friction {
            w.attr_solref(tag, "solreffriction", sr, false)?;
        }
        if let Some(si) = t.solimp_friction {
            w.attr_solimp(tag, "solimpfriction", si, false)?;
        }
        if let MjcfTendonKind::Spatial { width, .. } = t.kind
            && (!omit || !scalar_close(width, 0.003))
        {
            w.attr_f64("spatial", "width", width)?;
        }
        w.push_str(">\n");
        match &t.kind {
            MjcfTendonKind::Fixed { joints } => {
                for j in joints {
                    w.indent(3);
                    w.push_str("<joint");
                    w.attr_str("joint", &j.joint);
                    w.attr_f64("joint", "coef", j.coef)?;
                    w.push_str("/>\n");
                }
            }
            MjcfTendonKind::Spatial { nodes, .. } => {
                for node in nodes {
                    w.indent(3);
                    match node {
                        MjcfSpatialTendonNode::Site { site } => {
                            w.push_str("<site");
                            w.attr_str("site", site);
                            w.push_str("/>\n");
                        }
                        MjcfSpatialTendonNode::Geom { geom, sidesite } => {
                            w.push_str("<geom");
                            w.attr_str("geom", geom);
                            if let Some(ss) = sidesite {
                                w.attr_str("sidesite", ss);
                            }
                            w.push_str("/>\n");
                        }
                        MjcfSpatialTendonNode::Pulley { divisor } => {
                            w.push_str("<pulley");
                            w.attr_f64("pulley", "divisor", *divisor)?;
                            w.push_str("/>\n");
                        }
                    }
                }
            }
        }
        w.indent(2);
        w.push_str("</");
        w.push_str(tag);
        w.push_str(">\n");
    }
    w.indent(1);
    w.push_str("</tendon>\n");
    Ok(())
}

fn actuator_tag(kind: MjcfActuatorKind) -> &'static str {
    match kind {
        MjcfActuatorKind::General => "general",
        MjcfActuatorKind::Motor => "motor",
        MjcfActuatorKind::Position => "position",
        MjcfActuatorKind::Velocity => "velocity",
        MjcfActuatorKind::IntVelocity => "intvelocity",
        MjcfActuatorKind::Damper => "damper",
        MjcfActuatorKind::Cylinder => "cylinder",
        MjcfActuatorKind::Muscle => "muscle",
        MjcfActuatorKind::Adhesion => "adhesion",
        MjcfActuatorKind::DcMotor => "dcmotor",
        MjcfActuatorKind::Plugin => "plugin",
    }
}

fn write_actuators(
    w: &mut XmlWriter,
    actuators: &[MjcfActuator],
    auto_limits: bool,
) -> Result<(), MjcfWriteError> {
    if actuators.is_empty() {
        return Ok(());
    }
    let omit = w.options.omit_defaults;
    w.indent(1);
    w.push_str("<actuator>\n");
    for a in actuators {
        let tag = actuator_tag(a.kind);
        w.indent(2);
        w.push_str("<");
        w.push_str(tag);
        if let Some(ref name) = a.name {
            w.attr_str("name", name);
        }
        if !omit || a.group != 0 {
            w.attr_i32("group", a.group);
        }
        match &a.target {
            MjcfActuatorTarget::Joint(j) => w.attr_str("joint", j),
            MjcfActuatorTarget::JointInParent(j) => w.attr_str("jointinparent", j),
            MjcfActuatorTarget::Tendon(t) => w.attr_str("tendon", t),
            MjcfActuatorTarget::Site { site, refsite } => {
                w.attr_str("site", site);
                if let Some(rs) = refsite {
                    w.attr_str("refsite", rs);
                }
            }
            MjcfActuatorTarget::Body(b) => w.attr_str("body", b),
            MjcfActuatorTarget::SliderCrank {
                cranksite,
                slidersite,
            } => {
                w.attr_str("cranksite", cranksite);
                w.attr_str("slidersite", slidersite);
            }
        }
        if !omit || !slice_close(&a.gear, &DEFAULT_GEAR) {
            // Trim trailing zeros past index 0 for compact readability unless all 6 needed.
            let mut n = 6;
            while n > 1 && scalar_close(a.gear[n - 1], 0.0) {
                n -= 1;
            }
            w.attr_f64_slice(tag, "gear", &a.gear[..n])?;
        }
        let ctrl_auto = auto_limits && a.ctrl_range.is_some();
        if !omit || a.ctrl_limited != ctrl_auto {
            w.attr_bool("ctrllimited", a.ctrl_limited);
        }
        if let Some(r) = a.ctrl_range {
            w.attr_f64_slice(tag, "ctrlrange", &r)?;
        }
        let frc_auto = auto_limits && a.force_range.is_some();
        if !omit || a.force_limited != frc_auto {
            w.attr_bool("forcelimited", a.force_limited);
        }
        if let Some(r) = a.force_range {
            w.attr_f64_slice(tag, "forcerange", &r)?;
        }
        let act_auto = auto_limits && a.act_range.is_some();
        if !omit || a.act_limited != act_auto {
            w.attr_bool("actlimited", a.act_limited);
        }
        if let Some(r) = a.act_range {
            w.attr_f64_slice(tag, "actrange", &r)?;
        }
        if a.act_early {
            w.attr_bool("actearly", true);
        }
        if !omit || !scalar_close(a.armature, 0.0) {
            w.attr_f64(tag, "armature", a.armature)?;
        }
        if let Some(ref dt) = a.dyn_type {
            w.attr_str("dyntype", dt);
        }
        if let Some(ref gt) = a.gain_type {
            w.attr_str("gaintype", gt);
        }
        if let Some(ref bt) = a.bias_type {
            w.attr_str("biastype", bt);
        }
        if !a.dyn_prm.is_empty() {
            w.attr_f64_slice(tag, "dynprm", &a.dyn_prm)?;
        }
        if !a.gain_prm.is_empty() {
            w.attr_f64_slice(tag, "gainprm", &a.gain_prm)?;
        }
        if !a.bias_prm.is_empty() {
            w.attr_f64_slice(tag, "biasprm", &a.bias_prm)?;
        }
        if let Some(v) = a.kp {
            w.attr_f64(tag, "kp", v)?;
        }
        if let Some(v) = a.kv {
            w.attr_f64(tag, "kv", v)?;
        }
        if let Some(v) = a.dampratio {
            w.attr_f64(tag, "dampratio", v)?;
        }
        if let Some(v) = a.timeconst {
            w.attr_f64(tag, "timeconst", v)?;
        }
        if let Some(v) = a.inherit_range {
            w.attr_f64(tag, "inheritrange", v)?;
        }
        if let Some(v) = a.crank_length {
            w.attr_f64(tag, "cranklength", v)?;
        }
        if let Some(kt) = a.motor_const {
            if let Some(ke) = a.motor_const_ke {
                w.attr_f64_slice(tag, "motorconst", &[kt, ke])?;
            } else {
                w.attr_f64(tag, "motorconst", kt)?;
            }
        }
        if let Some(v) = a.resistance {
            w.attr_f64(tag, "resistance", v)?;
        }
        if let Some(l) = a.inductance {
            if let Some(te) = a.inductance_timeconst {
                w.attr_f64_slice(tag, "inductance", &[l, te])?;
            } else {
                w.attr_f64(tag, "inductance", l)?;
            }
        }
        if let Some(ref inp) = a.input {
            w.attr_str("input", inp);
        }
        if let Some(n) = a.nsample {
            w.attr_i32("nsample", i32::try_from(n).unwrap_or(i32::MAX));
        }
        if let Some(ref interp) = a.interp {
            w.attr_str("interp", interp);
        }
        if let Some(d) = a.delay_s {
            w.attr_f64(tag, "delay", d)?;
        }
        for (k, vals) in &a.extra_params {
            if !vals.is_empty() {
                w.attr_f64_slice_dyn(tag, k, vals)?;
            }
        }
        if let Some(ref plug) = a.plugin {
            w.attr_str("plugin", plug);
        }
        if let Some(ref inst) = a.plugin_instance {
            w.attr_str("instance", inst);
        }
        if a.plugin_config.is_empty() {
            w.push_str("/>\n");
        } else {
            w.push_str(">\n");
            for (k, v) in &a.plugin_config {
                w.indent(3);
                w.push_str("<config");
                w.attr_str("key", k);
                w.attr_str("value", v);
                w.push_str("/>\n");
            }
            w.indent(2);
            w.push_str("</");
            w.push_str(tag);
            w.push_str(">\n");
        }
    }
    w.indent(1);
    w.push_str("</actuator>\n");
    Ok(())
}

fn sensor_tag(kind: MjcfSensorKind) -> &'static str {
    match kind {
        MjcfSensorKind::Touch => "touch",
        MjcfSensorKind::Accelerometer => "accelerometer",
        MjcfSensorKind::Velocimeter => "velocimeter",
        MjcfSensorKind::Gyro => "gyro",
        MjcfSensorKind::Force => "force",
        MjcfSensorKind::Torque => "torque",
        MjcfSensorKind::Magnetometer => "magnetometer",
        MjcfSensorKind::CamProjection => "camprojection",
        MjcfSensorKind::Rangefinder => "rangefinder",
        MjcfSensorKind::JointPos => "jointpos",
        MjcfSensorKind::JointVel => "jointvel",
        MjcfSensorKind::TendonPos => "tendonpos",
        MjcfSensorKind::TendonVel => "tendonvel",
        MjcfSensorKind::ActuatorPos => "actuatorpos",
        MjcfSensorKind::ActuatorVel => "actuatorvel",
        MjcfSensorKind::ActuatorFrc => "actuatorfrc",
        MjcfSensorKind::JointActuatorFrc => "jointactuatorfrc",
        MjcfSensorKind::TendonActuatorFrc => "tendonactuatorfrc",
        MjcfSensorKind::BallQuat => "ballquat",
        MjcfSensorKind::BallAngVel => "ballangvel",
        MjcfSensorKind::JointLimitPos => "jointlimitpos",
        MjcfSensorKind::JointLimitVel => "jointlimitvel",
        MjcfSensorKind::JointLimitFrc => "jointlimitfrc",
        MjcfSensorKind::TendonLimitPos => "tendonlimitpos",
        MjcfSensorKind::TendonLimitVel => "tendonlimitvel",
        MjcfSensorKind::TendonLimitFrc => "tendonlimitfrc",
        MjcfSensorKind::FramePos => "framepos",
        MjcfSensorKind::FrameQuat => "framequat",
        MjcfSensorKind::FrameXAxis => "framexaxis",
        MjcfSensorKind::FrameYAxis => "frameyaxis",
        MjcfSensorKind::FrameZAxis => "framezaxis",
        MjcfSensorKind::FrameLinVel => "framelinvel",
        MjcfSensorKind::FrameAngVel => "frameangvel",
        MjcfSensorKind::FrameLinAcc => "framelinacc",
        MjcfSensorKind::FrameAngAcc => "frameangacc",
        MjcfSensorKind::SubtreeCom => "subtreecom",
        MjcfSensorKind::SubtreeLinVel => "subtreelinvel",
        MjcfSensorKind::SubtreeAngMom => "subtreeangmom",
        MjcfSensorKind::InsideSite => "insidesite",
        MjcfSensorKind::Distance => "distance",
        MjcfSensorKind::Normal => "normal",
        MjcfSensorKind::FromTo => "fromto",
        MjcfSensorKind::Contact => "contact",
        MjcfSensorKind::EPotential => "e_potential",
        MjcfSensorKind::EKinetic => "e_kinetic",
        MjcfSensorKind::Clock => "clock",
        MjcfSensorKind::Tactile => "tactile",
        MjcfSensorKind::User => "user",
        MjcfSensorKind::Plugin => "plugin",
    }
}

fn write_sensors(w: &mut XmlWriter, sensors: &[MjcfSensor]) -> Result<(), MjcfWriteError> {
    if sensors.is_empty() {
        return Ok(());
    }
    w.indent(1);
    w.push_str("<sensor>\n");
    for s in sensors {
        let tag = sensor_tag(s.kind);
        w.indent(2);
        w.push_str("<");
        w.push_str(tag);
        if let Some(ref name) = s.name {
            w.attr_str("name", name);
        }
        match s.kind {
            MjcfSensorKind::Touch
            | MjcfSensorKind::Accelerometer
            | MjcfSensorKind::Velocimeter
            | MjcfSensorKind::Gyro
            | MjcfSensorKind::Force
            | MjcfSensorKind::Torque
            | MjcfSensorKind::Magnetometer => {
                if let Some(ref t) = s.target {
                    w.attr_str("site", t);
                }
            }
            MjcfSensorKind::Rangefinder => {
                if let Some(ref t) = s.target {
                    if s.objtype.as_deref() == Some("camera") {
                        w.attr_str("camera", t);
                    } else {
                        w.attr_str("site", t);
                    }
                }
            }
            MjcfSensorKind::CamProjection => {
                if let Some(ref t) = s.target {
                    w.attr_str("site", t);
                }
                if let Some(ref cam) = s.refname {
                    w.attr_str("camera", cam);
                }
            }
            MjcfSensorKind::JointPos
            | MjcfSensorKind::JointVel
            | MjcfSensorKind::JointActuatorFrc
            | MjcfSensorKind::BallQuat
            | MjcfSensorKind::BallAngVel
            | MjcfSensorKind::JointLimitPos
            | MjcfSensorKind::JointLimitVel
            | MjcfSensorKind::JointLimitFrc => {
                if let Some(ref j) = s.target {
                    w.attr_str("joint", j);
                }
            }
            MjcfSensorKind::TendonPos
            | MjcfSensorKind::TendonVel
            | MjcfSensorKind::TendonActuatorFrc
            | MjcfSensorKind::TendonLimitPos
            | MjcfSensorKind::TendonLimitVel
            | MjcfSensorKind::TendonLimitFrc => {
                if let Some(ref t) = s.target {
                    w.attr_str("tendon", t);
                }
            }
            MjcfSensorKind::ActuatorPos
            | MjcfSensorKind::ActuatorVel
            | MjcfSensorKind::ActuatorFrc => {
                if let Some(ref a) = s.target {
                    w.attr_str("actuator", a);
                }
            }
            MjcfSensorKind::SubtreeCom
            | MjcfSensorKind::SubtreeLinVel
            | MjcfSensorKind::SubtreeAngMom => {
                if let Some(ref b) = s.target {
                    w.attr_str("body", b);
                }
            }
            MjcfSensorKind::InsideSite => {
                if let Some(ref site) = s.refname {
                    w.attr_str("site", site);
                }
                if let Some(ref ot) = s.objtype {
                    w.attr_str("objtype", ot);
                }
                if let Some(ref on) = s.target {
                    w.attr_str("objname", on);
                }
            }
            MjcfSensorKind::Distance
            | MjcfSensorKind::Normal
            | MjcfSensorKind::FromTo
            | MjcfSensorKind::Contact => {
                if let Some(ref t) = s.target {
                    let attr = match s.objtype.as_deref() {
                        Some("body") => "body1",
                        Some("xbody") => "subtree1",
                        Some("site") => "site",
                        _ => "geom1",
                    };
                    w.attr_str(attr, t);
                }
                if let Some(ref r) = s.refname {
                    let attr = match s.reftype.as_deref() {
                        Some("body") => "body2",
                        Some("xbody") => "subtree2",
                        _ => "geom2",
                    };
                    w.attr_str(attr, r);
                }
            }
            MjcfSensorKind::FramePos
            | MjcfSensorKind::FrameQuat
            | MjcfSensorKind::FrameXAxis
            | MjcfSensorKind::FrameYAxis
            | MjcfSensorKind::FrameZAxis
            | MjcfSensorKind::FrameLinVel
            | MjcfSensorKind::FrameAngVel
            | MjcfSensorKind::FrameLinAcc
            | MjcfSensorKind::FrameAngAcc => {
                if let Some(ref ot) = s.objtype {
                    w.attr_str("objtype", ot);
                }
                if let Some(ref on) = s.target {
                    w.attr_str("objname", on);
                }
                if let Some(ref rt) = s.reftype {
                    w.attr_str("reftype", rt);
                }
                if let Some(ref rn) = s.refname {
                    w.attr_str("refname", rn);
                }
            }
            MjcfSensorKind::Tactile => {
                if let Some(ref t) = s.target {
                    w.attr_str("geom", t);
                }
            }
            MjcfSensorKind::EPotential
            | MjcfSensorKind::EKinetic
            | MjcfSensorKind::Clock
            | MjcfSensorKind::User
            | MjcfSensorKind::Plugin => {
                if let Some(ref ot) = s.objtype {
                    w.attr_str("objtype", ot);
                }
                if let Some(ref on) = s.target {
                    if s.kind == MjcfSensorKind::Plugin && s.objtype.is_none() {
                        w.attr_str("site", on);
                    } else {
                        w.attr_str("objname", on);
                    }
                }
            }
        }
        if let Some(ref plug) = s.plugin {
            w.attr_str("plugin", plug);
        }
        if let Some(ref inst) = s.plugin_instance {
            w.attr_str("instance", inst);
        }
        if let Some(c) = s.cutoff {
            w.attr_f64(tag, "cutoff", c)?;
        }
        if let Some(n) = s.noise {
            w.attr_f64(tag, "noise", n)?;
        }
        for (k, v) in &s.extra_attrs {
            w.attr_str(k, v);
        }
        if s.plugin_config.is_empty() {
            w.push_str("/>\n");
        } else {
            w.push_str(">\n");
            for (k, v) in &s.plugin_config {
                w.indent(3);
                w.push_str("<config");
                w.attr_str("key", k);
                w.attr_str("value", v);
                w.push_str("/>\n");
            }
            w.indent(2);
            w.push_str("</");
            w.push_str(tag);
            w.push_str(">\n");
        }
    }
    w.indent(1);
    w.push_str("</sensor>\n");
    Ok(())
}

fn write_keyframes(w: &mut XmlWriter, keyframes: &[MjcfKeyframe]) -> Result<(), MjcfWriteError> {
    if keyframes.is_empty() {
        return Ok(());
    }
    let omit = w.options.omit_defaults;
    w.indent(1);
    w.push_str("<keyframe>\n");
    for k in keyframes {
        w.indent(2);
        w.push_str("<key");
        if let Some(ref name) = k.name {
            w.attr_str("name", name);
        }
        if !omit || !scalar_close(k.time_s, 0.0) {
            w.attr_f64("key", "time", k.time_s)?;
        }
        if !k.qpos.is_empty() {
            w.attr_f64_slice("key", "qpos", &k.qpos)?;
        }
        if !k.qvel.is_empty() {
            w.attr_f64_slice("key", "qvel", &k.qvel)?;
        }
        if !k.act.is_empty() {
            w.attr_f64_slice("key", "act", &k.act)?;
        }
        if !k.ctrl.is_empty() {
            w.attr_f64_slice("key", "ctrl", &k.ctrl)?;
        }
        if !k.mpos.is_empty() {
            w.attr_f64_slice("key", "mpos", &k.mpos)?;
        }
        if !k.mquat.is_empty() {
            w.attr_f64_slice("key", "mquat", &k.mquat)?;
        }
        w.push_str("/>\n");
    }
    w.indent(1);
    w.push_str("</keyframe>\n");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mjcf::parse_mjcf_str;

    #[test]
    fn canonical_mjcf_writer_round_trips_full_document_and_is_idempotent() {
        let xml = r#"
<mujoco model="canonical_roundtrip">
  <compiler angle="degree" autolimits="true" fusestatic="false" boundmass="0.01"/>
  <option timestep="0.005" gravity="0 0 -9.81" integrator="implicitfast" cone="elliptic" impratio="2.5">
    <flag warmstart="enable"/>
  </option>
  <asset>
    <texture name="grid_tex" type="2d" builtin="checker" rgb1="0.2 0.3 0.4" rgb2="0.8 0.8 0.8" width="64" height="64"/>
    <material name="grid_mat" texture="grid_tex" rgba="0.9 0.9 0.9 1" specular="0.3"/>
    <mesh name="tri_wedge" vertex="0 0 0 1 0 0 0 1 0 0 0 1" face="0 1 2 0 1 3 1 2 3 2 0 3" maxhullvert="16"/>
    <hfield name="bump" nrow="2" ncol="2" size="1 1 0.5 0.1" elevation="0 0.2 0.2 0.4"/>
  </asset>
  <worldbody>
    <geom name="floor" type="plane" size="5 5 0.1" condim="4" friction="0.8 0.01 0.0002" material="grid_mat"/>
    <site name="zone" type="box" pos="0.5 0 0.5" size="0.2 0.3 0.4"/>
    <camera name="overview" pos="2 2 1.5" fovy="60" resolution="640 480"/>
    <body name="base" pos="0 0 0.6" gravcomp="0.5">
      <inertial pos="0 0 0.1" mass="2.5" fullinertia="0.2 0.3 0.4 0.01 -0.02 0.03"/>
      <joint name="root_free" type="free"/>
      <geom name="base_box" type="box" size="0.15 0.12 0.1" solref="-1000 -40"/>
      <site name="lidar_site" pos="0.15 0 0.05" size="0.01"/>
      <body name="arm" pos="0.2 0 0.1">
        <inertial pos="0.1 0 0" mass="1.0" diaginertia="0.05 0.06 0.07"/>
        <joint name="shoulder" type="hinge" axis="0 1 0" range="-90 90" margin="5" stiffness="10" stiffnesspoly="-2.5 40" damping="0.5" dampingpoly="0.2 0.05" springyield="15" armature="0.02" actuatorfrcrange="-20 20" actuatorgravcomp="true"/>
        <geom name="arm_cap" type="capsule" size="0.04 0.2" mass="1.0"/>
        <site name="tip_site" pos="0.3 0 0" size="0.01"/>
        <body name="wrist" pos="0.3 0 0">
          <inertial pos="0 0 0" mass="0.3" diaginertia="0.01 0.01 0.01"/>
          <joint name="wrist_ball" type="ball" range="0 45" stiffness="8" stiffnesspoly="0 12" springyield="10"/>
          <geom name="wrist_sph" type="sphere" size="0.05"/>
        </body>
      </body>
    </body>
  </worldbody>
  <contact>
    <pair name="floor_arm" geom1="floor" geom2="arm_cap" condim="3" friction="0.6 0.6 0.01 0.0001 0.0001"/>
    <exclude body1="base" body2="wrist"/>
  </contact>
  <equality>
    <weld name="pin" body1="base" torquescale="0.5" active="false"/>
    <tendon name="coupler" tendon1="t_fixed" tendon2="t_spatial" polycoef="0.1 1.2 0 0 0"/>
  </equality>
  <tendon>
    <fixed name="t_fixed" limited="true" range="-1 1" stiffness="5">
      <joint joint="shoulder" coef="1.5"/>
    </fixed>
    <spatial name="t_spatial" width="0.005" damping="0.2">
      <site site="lidar_site"/>
      <pulley divisor="2"/>
      <site site="tip_site"/>
    </spatial>
  </tendon>
  <actuator>
    <position name="shoulder_pos" joint="shoulder" kp="50" kv="5" ctrlrange="-1.5 1.5"/>
    <dcmotor name="wrist_dc" tendon="t_fixed" motorconst="0.4 0.9" resistance="1.2" inductance="0 0.01" input="pos" actearly="true" thermal="2 5 0 0.004 20 25" cogging="0.2 4 0.5" lugre="40 0.5 0.1 0.15 0.05" controller="10 2 1 5 0.5 24" saturation="0 2 500"/>
  </actuator>
  <sensor>
    <rangefinder name="rf" site="lidar_site" cutoff="4.0"/>
    <insidesite name="in_zone" site="zone" objtype="site" objname="tip_site"/>
    <distance name="prox" subtree1="arm" geom2="floor" cutoff="2.0"/>
    <framepos name="tip_pos" objtype="site" objname="tip_site" reftype="body" refname="base"/>
    <camprojection name="proj" site="tip_site" camera="overview"/>
    <e_kinetic name="ke"/>
    <e_potential name="pe"/>
  </sensor>
  <keyframe>
    <key name="home" time="0.25" qpos="0 0 0.6 1 0 0 0 0.2 1 0 0 0" ctrl="0.2 0.0"/>
  </keyframe>
</mujoco>
"#;

        let doc1 = parse_mjcf_str(xml).expect("parse input");
        let xml_canonical = write_mjcf_str(&doc1).expect("write canonical");
        let doc2 = parse_mjcf_str(&xml_canonical).expect("reparse canonical");

        // Idempotence: exporting the re-parsed canonical doc is byte-for-byte identical.
        let xml_canonical_2 = write_mjcf_str(&doc2).expect("write canonical pass 2");
        assert_eq!(xml_canonical, xml_canonical_2, "canonical export must be idempotent");

        // Semantic round-trip invariants across all sections.
        assert_eq!(doc2.model_name, doc1.model_name);
        assert_eq!(doc2.compiler.angle, MjcfAngleUnit::Radian);
        assert_eq!(doc2.compiler.fuse_static, false);
        assert_eq!(doc2.option, doc1.option);
        assert_eq!(doc2.assets, doc1.assets);
        assert_eq!(doc2.world_geoms, doc1.world_geoms);
        assert_eq!(doc2.world_sites, doc1.world_sites);
        assert_eq!(doc2.world_cameras.len(), doc1.world_cameras.len());
        assert!((doc2.world_cameras[0].fovy_rad - doc1.world_cameras[0].fovy_rad).abs() < 1.0e-12);
        assert_eq!(doc2.bodies.len(), doc1.bodies.len());
        assert_eq!(doc2.bodies[0].inertial, doc1.bodies[0].inertial);
        assert_eq!(doc2.bodies[0].gravcomp, doc1.bodies[0].gravcomp);
        assert_eq!(doc2.bodies[0].children[0].joints[0].range, doc1.bodies[0].children[0].joints[0].range);
        let j1 = &doc1.bodies[0].children[0].joints[0];
        let j2 = &doc2.bodies[0].children[0].joints[0];
        assert!((j2.margin - j1.margin).abs() < 1.0e-12);
        assert_eq!(j2.stiffness_poly, j1.stiffness_poly);
        assert_eq!(j2.damping_poly, j1.damping_poly);
        assert!((j2.spring_yield.unwrap() - j1.spring_yield.unwrap()).abs() < 1.0e-12);

        // Degree-mode export must also round-trip angular margin and springyield cleanly (no rad/deg drift).
        let deg_opts = MjcfWriteOptions {
            force_radian: false,
            ..MjcfWriteOptions::default()
        };
        let xml_deg = write_mjcf_with_options(&doc1, deg_opts).expect("write degree");
        let doc_deg = parse_mjcf_str(&xml_deg).expect("reparse degree");
        let jd = &doc_deg.bodies[0].children[0].joints[0];
        assert!(
            (jd.margin - 5.0_f64.to_radians()).abs() < 1.0e-12,
            "degree round-trip margin mismatch: got {}, expected {}",
            jd.margin,
            5.0_f64.to_radians()
        );
        assert!(
            (jd.spring_yield.unwrap() - 15.0_f64.to_radians()).abs() < 1.0e-12,
            "degree round-trip springyield mismatch: got {}, expected {}",
            jd.spring_yield.unwrap(),
            15.0_f64.to_radians()
        );
        assert_eq!(jd.stiffness_poly, [-2.5, 40.0]);
        assert_eq!(jd.damping_poly, [0.2, 0.05]);
        assert_eq!(doc2.contact_pairs, doc1.contact_pairs);
        assert_eq!(doc2.contact_excludes, doc1.contact_excludes);
        assert_eq!(doc2.equalities, doc1.equalities);
        assert_eq!(doc2.tendons, doc1.tendons);
        assert_eq!(doc2.actuators, doc1.actuators);
        assert_eq!(doc2.sensors, doc1.sensors);
        assert_eq!(doc2.keyframes, doc1.keyframes);
    }

    #[test]
    fn writer_refuses_non_finite_values() {
        let mut doc = parse_mjcf_str(r#"<mujoco model="bad"><worldbody/></mujoco>"#).unwrap();
        doc.option.timestep_s = f64::NAN;
        assert!(matches!(
            write_mjcf_str(&doc),
            Err(MjcfWriteError::NonFinite {
                element: "option",
                attribute: "timestep",
                index: 0,
            })
        ));
    }

    #[test]
    fn flexcomp_parse_roundtrip_idempotence_and_refusals() {
        let xml = r#"
<mujoco model="flexcomp_roundtrip">
  <compiler angle="radian"/>
  <worldbody>
    <flexcomp name="sponge" type="grid" dim="3" count="3 3 3" cellcount="2 2 2"
              spacing="0.05 0.05 0.05" pos="0 0 0.3" mass="1.5" inertiabox="0.01"
              radius="0.004" dof="trilinear" rgba="0.2 0.6 0.9 1">
      <elasticity young="250000" poisson="0.32" damping="0.02"/>
      <contact condim="3" friction="0.8 0.01 0.001" solref="0.01 1.0"
               margin="0.002" selfcollide="bvh" passive="true" internal="false" activelayers="2"/>
      <edge equality="strain" stiffness="10" damping="0.5"/>
      <pin grid="0 0 0 0 0 2" gridrange="0 0 0 0 2 2"/>
    </flexcomp>
    <body name="mount" pos="1 0 0">
      <frame pos="0 0 0.2">
        <flexcomp name="patch" type="direct" dim="2" dof="2d" mass="0.4"
                  point="0 0 0 0.1 0 0 0 0.1 0" element="0 1 2">
          <elasticity young="50000" poisson="0.25" thickness="0.003" elastic2d="both" yield="0.02 0.005"/>
          <pin id="0 2" range="0 1"/>
        </flexcomp>
      </frame>
    </body>
  </worldbody>
</mujoco>
"#;
        let doc1 = parse_mjcf_str(xml).expect("parse flexcomp xml");
        assert_eq!(doc1.world_flexcomps.len(), 1);
        let sponge = &doc1.world_flexcomps[0];
        assert_eq!(sponge.name, "sponge");
        assert_eq!(sponge.comp_type, MjcfFlexCompType::Grid);
        assert_eq!(sponge.dim, 3);
        assert_eq!(sponge.count, [3, 3, 3]);
        assert_eq!(sponge.cellcount, Some([2, 2, 2]));
        assert_eq!(sponge.dof, MjcfFlexDof::Trilinear);
        assert_eq!(sponge.elasticity.unwrap().young, 250_000.0);
        assert!(sponge.contact.unwrap().passive);
        assert!(!sponge.contact.unwrap().internal);
        assert_eq!(sponge.contact.unwrap().selfcollide, MjcfFlexSelfCollide::Bvh);
        assert_eq!(sponge.edge.unwrap().equality, MjcfFlexEdgeEquality::Strain);
        assert_eq!(sponge.pins.len(), 1);
        assert_eq!(sponge.pins[0].gridrange, vec![0, 0, 0, 0, 2, 2]);

        assert_eq!(doc1.bodies[0].flexcomps.len(), 1);
        let patch = &doc1.bodies[0].flexcomps[0];
        assert_eq!(patch.pose.pos, [0.0, 0.0, 0.2]);
        assert_eq!(patch.comp_type, MjcfFlexCompType::Direct);
        assert_eq!(patch.dof, MjcfFlexDof::TwoD);
        assert_eq!(patch.elasticity.unwrap().elastic2d, MjcfFlexElastic2d::Both);
        assert_eq!(patch.elasticity.unwrap().stress_yield, Some([0.02, 0.005]));

        // Canonical round-trip and byte-level idempotence.
        let canonical1 = write_mjcf_str(&doc1).expect("write canonical pass 1");
        let doc2 = parse_mjcf_str(&canonical1).expect("reparse canonical");
        let canonical2 = write_mjcf_str(&doc2).expect("write canonical pass 2");
        assert_eq!(canonical1, canonical2, "flexcomp export must be idempotent");
        assert_eq!(doc2.world_flexcomps, doc1.world_flexcomps);
        assert_eq!(doc2.bodies[0].flexcomps, doc1.bodies[0].flexcomps);

        // Refusal checks: invalid Poisson, both file+mesh, out-of-range direct element index, inverted pin range.
        for bad_xml in [
            r#"<mujoco><worldbody><flexcomp name="a"><elasticity poisson="0.5"/></flexcomp></worldbody></mujoco>"#,
            r#"<mujoco><worldbody><flexcomp name="a" file="x.obj" mesh="m"/></worldbody></mujoco>"#,
            r#"<mujoco><worldbody><flexcomp name="a" type="direct" dim="2" point="0 0 0 1 0 0" element="0 1 2"/></worldbody></mujoco>"#,
            r#"<mujoco><worldbody><flexcomp name="a"><pin range="3 1"/></flexcomp></worldbody></mujoco>"#,
        ] {
            assert!(
                parse_mjcf_str(bad_xml).is_err(),
                "expected invalid flexcomp XML to fail closed: {bad_xml}"
            );
        }
    }

    #[test]
    fn geom_and_pair_adhesion_surfacevel_and_fluid_roundtrip() {
        let xml = r#"
<mujoco model="sticky_conveyor">
  <default>
    <geom adhesion="3.5"/>
    <pair adhesion="11.25"/>
  </default>
  <worldbody>
    <geom name="belt" type="plane" size="2 2 0.1" surfacevel="0.5 0 0 0 0 0.25"/>
    <body name="puck" pos="0 0 0.1">
      <freejoint/>
      <geom name="pad" type="box" size="0.05 0.05 0.02" adhesion="7.5" gap="0.003"
            fluidshape="ellipsoid" fluidcoef="0.6 0.3 1.4 0.9 0.8"/>
    </body>
  </worldbody>
  <contact>
    <pair name="belt_pad" geom1="belt" geom2="pad" condim="4"/>
    <pair name="belt_pad_explicit" geom1="belt" geom2="pad" adhesion="19.0"/>
  </contact>
</mujoco>
"#;
        let doc1 = parse_mjcf_str(xml).expect("parse adhesion xml");
        assert!((doc1.world_geoms[0].adhesion - 3.5).abs() < 1e-15);
        assert_eq!(doc1.world_geoms[0].surface_vel, [0.5, 0.0, 0.0, 0.0, 0.0, 0.25]);
        let pad = &doc1.bodies[0].geoms[0];
        assert!((pad.adhesion - 7.5).abs() < 1e-15);
        assert!(pad.fluid_shape_ellipsoid);
        assert_eq!(pad.fluid_coef, [0.6, 0.3, 1.4, 0.9, 0.8]);
        assert!((doc1.contact_pairs[0].adhesion - 11.25).abs() < 1e-15);
        assert!((doc1.contact_pairs[1].adhesion - 19.0).abs() < 1e-15);

        let canonical1 = write_mjcf_str(&doc1).expect("export pass 1");
        let doc2 = parse_mjcf_str(&canonical1).expect("reparse canonical");
        let canonical2 = write_mjcf_str(&doc2).expect("export pass 2");
        assert_eq!(
            canonical1, canonical2,
            "adhesion/fluid/surfacevel export must be idempotent"
        );
        assert_eq!(doc2.world_geoms, doc1.world_geoms);
        assert_eq!(doc2.bodies[0].geoms, doc1.bodies[0].geoms);
        assert_eq!(doc2.contact_pairs, doc1.contact_pairs);

        // Negative adhesion fails closed on both <geom> and <pair>.
        for bad in [
            r#"<mujoco><worldbody><geom type="sphere" size="0.1" adhesion="-1"/></worldbody></mujoco>"#,
            r#"<mujoco><worldbody><geom name="a" size="0.1"/><geom name="b" size="0.1"/></worldbody><contact><pair geom1="a" geom2="b" adhesion="-0.5"/></contact></mujoco>"#,
        ] {
            assert!(parse_mjcf_str(bad).is_err(), "expected refusal for {bad}");
        }
    }

    #[test]
    fn orthographic_and_projection_camera_fovy_meters_roundtrip() {
        let xml = r#"
<mujoco model="ortho_cam">
  <compiler angle="degree"/>
  <worldbody>
    <camera name="top_ortho" pos="0 0 2" orthographic="true" fovy="1.75" ipd="0.08" resolution="64 48"/>
    <camera name="side_ortho" pos="2 0 0" projection="orthographic" fovy="3.25"/>
    <camera name="persp" pos="0 -2 1" fovy="60" ipd="0.064"/>
  </worldbody>
</mujoco>"#;
        let doc1 = parse_mjcf_str(xml).expect("parse ortho cameras");
        assert!(doc1.world_cameras[0].orthographic);
        assert!((doc1.world_cameras[0].fovy_rad - 1.75).abs() < 1e-15);
        assert!(doc1.world_cameras[1].orthographic);
        assert!((doc1.world_cameras[1].fovy_rad - 3.25).abs() < 1e-15);
        assert!(!doc1.world_cameras[2].orthographic);
        assert!((doc1.world_cameras[2].fovy_rad - 60.0_f64.to_radians()).abs() < 1e-15);

        let xml_deg = write_mjcf_with_options(
            &doc1,
            MjcfWriteOptions {
                force_radian: false,
                ..MjcfWriteOptions::canonical()
            },
        )
        .expect("export degree mode");
        let doc2 = parse_mjcf_str(&xml_deg).expect("reparse degree mode");
        assert_eq!(doc2.world_cameras, doc1.world_cameras);

        let xml_rad = write_mjcf_str(&doc1).expect("export canonical radian mode");
        assert!(
            xml_rad.contains("name=\"persp\" pos=\"0 -2 1\" fovy=\"59.99999999999999\"")
                || xml_rad.contains("name=\"persp\" pos=\"0 -2 1\" fovy=\"60\""),
            "MuJoCo perspective camera fovy must stay in degrees even under angle=\"radian\":\n{xml_rad}"
        );
        let doc3 = parse_mjcf_str(&xml_rad).expect("reparse canonical radian mode");
        assert_eq!(doc3.world_cameras, doc1.world_cameras);
    }

    #[test]
    fn extension_sdf_plugins_and_geom_plugin_instances_roundtrip() {
        let xml = r#"
<mujoco model="sdf_plugins">
  <extension>
    <plugin plugin="mujoco.sdf.bowl">
      <instance name="bowl_inst">
        <config key="height" value="0.25"/>
        <config key="radius" value="0.5"/>
        <config key="thickness" value="0.02"/>
      </instance>
    </plugin>
    <plugin plugin="mujoco.sdf.torus">
      <instance name="ring_inst">
        <config key="radius1" value="0.2"/>
        <config key="radius2" value="0.05"/>
      </instance>
    </plugin>
  </extension>
  <asset>
    <mesh name="bowl_mesh">
      <plugin instance="bowl_inst"/>
    </mesh>
  </asset>
  <worldbody>
    <geom name="bowl_geom" type="sdf" mesh="bowl_mesh">
      <plugin instance="bowl_inst"/>
    </geom>
    <body name="ring_body" pos="0 0 0.5">
      <freejoint/>
      <geom name="ring_geom" type="sdf">
        <plugin instance="ring_inst"/>
      </geom>
    </body>
  </worldbody>
</mujoco>"#;
        let doc1 = parse_mjcf_str(xml).expect("parse sdf plugin xml");
        assert_eq!(doc1.plugin_instances.len(), 2);
        assert_eq!(doc1.plugin_instances[0].plugin, "mujoco.sdf.bowl");
        assert_eq!(doc1.plugin_instances[0].name, "bowl_inst");
        assert_eq!(
            doc1.plugin_instances[0].config.get("radius").map(String::as_str),
            Some("0.5")
        );
        assert_eq!(
            doc1.assets.meshes[0].plugin_instance.as_deref(),
            Some("bowl_inst")
        );
        assert_eq!(
            doc1.world_geoms[0].plugin_instance.as_deref(),
            Some("bowl_inst")
        );
        assert_eq!(
            doc1.bodies[0].geoms[0].plugin_instance.as_deref(),
            Some("ring_inst")
        );

        let canonical1 = write_mjcf_str(&doc1).expect("export sdf pass 1");
        let doc2 = parse_mjcf_str(&canonical1).expect("reparse sdf canonical");
        let canonical2 = write_mjcf_str(&doc2).expect("export sdf pass 2");
        assert_eq!(canonical1, canonical2, "SDF plugin export must be idempotent");
        assert_eq!(doc2.plugin_instances, doc1.plugin_instances);
        assert_eq!(doc2.assets.meshes, doc1.assets.meshes);
        assert_eq!(doc2.world_geoms, doc1.world_geoms);
        assert_eq!(doc2.bodies[0].geoms, doc1.bodies[0].geoms);
    }

    #[test]
    fn custom_section_and_freejoint_align_roundtrip() {
        let xml = r#"
<mujoco model="custom_rt">
  <compiler angle="radian" alignfree="true"/>
  <worldbody>
    <body name="root" pos="0 0 1">
      <freejoint name="fj" group="2" align="true"/>
      <inertial pos="0 0 0" mass="1" diaginertia="0.01 0.01 0.01"/>
      <geom type="sphere" size="0.1"/>
    </body>
  </worldbody>
  <custom>
    <numeric name="gains" size="3" data="1.5 2.5"/>
    <text name="label" data="hello_world"/>
    <tuple name="pair">
      <element objtype="body" objname="root" prm="0.5"/>
      <element objtype="joint" objname="fj"/>
    </tuple>
  </custom>
</mujoco>"#;
        let doc1 = parse_mjcf_str(xml).expect("parse custom+align");
        assert!(doc1.compiler.align_free);
        assert_eq!(doc1.bodies[0].joints[0].align_free, Some(true));
        assert_eq!(doc1.custom.numeric[0].data, vec![1.5, 2.5, 0.0]);
        assert_eq!(doc1.custom.text[0].data, "hello_world");
        assert_eq!(doc1.custom.tuple[0].elements.len(), 2);

        let canonical1 = write_mjcf_str(&doc1).expect("export custom+align pass 1");
        let doc2 = parse_mjcf_str(&canonical1).expect("reparse custom+align");
        let canonical2 = write_mjcf_str(&doc2).expect("export custom+align pass 2");
        assert_eq!(canonical1, canonical2, "custom+align export must be idempotent");
        assert_eq!(doc2.compiler.align_free, doc1.compiler.align_free);
        assert_eq!(doc2.bodies[0].joints[0].align_free, doc1.bodies[0].joints[0].align_free);
        assert_eq!(doc2.custom, doc1.custom);

        // `<joint type="free" align="true"/>` must also preserve `align_free` (not silently drop).
        let explicit_joint_xml = r#"
<mujoco model="joint_align_free">
  <worldbody>
    <body name="b" pos="0 0 1">
      <joint name="j_free" type="free" align="true"/>
      <geom type="sphere" size="0.1"/>
    </body>
  </worldbody>
</mujoco>"#;
        let doc_j = parse_mjcf_str(explicit_joint_xml).expect("parse joint align=true");
        assert_eq!(doc_j.bodies[0].joints[0].align_free, Some(true));
    }

    #[test]
    fn actuator_and_sensor_delay_history_attributes_roundtrip_and_validate() {
        let xml = r#"
<mujoco model="delay_history_roundtrip">
  <compiler angle="radian"/>
  <option timestep="0.005"/>
  <worldbody>
    <body name="arm" pos="0 0 1">
      <joint name="h" type="hinge" axis="0 1 0"/>
      <geom type="sphere" size="0.05"/>
    </body>
  </worldbody>
  <actuator>
    <position name="p" joint="h" kp="25" kv="2" nsample="16" delay="0.015" interp="linear"/>
  </actuator>
  <sensor>
    <jointpos name="s_pos" joint="h" nsample="12" delay="0.01" interval="0.005 0.001" interp="CUBIC"/>
    <jointvel name="s_vel" joint="h" nsample="0" delay="0" interval="0 0"/>
    <tactile name="s_pad" geom="pad_geom" mesh="pad_mesh"/>
  </sensor>
</mujoco>"#;
        let doc1 = parse_mjcf_str(xml).expect("parse delay history");
        assert_eq!(doc1.actuators[0].nsample, Some(16));
        assert_eq!(doc1.actuators[0].delay_s, Some(0.015));
        assert_eq!(doc1.actuators[0].interp.as_deref(), Some("linear"));
        assert_eq!(doc1.sensors[0].extra_attrs.get("nsample").map(String::as_str), Some("12"));
        assert_eq!(doc1.sensors[0].extra_attrs.get("interp").map(String::as_str), Some("cubic"));
        assert_eq!(doc1.sensors[0].extra_attrs.get("delay").map(String::as_str), Some("0.01"));
        assert_eq!(
            doc1.sensors[0].extra_attrs.get("interval").map(String::as_str),
            Some("0.005 0.001")
        );
        assert_eq!(doc1.sensors[2].kind, MjcfSensorKind::Tactile);
        assert_eq!(doc1.sensors[2].target.as_deref(), Some("pad_geom"));
        assert_eq!(
            doc1.sensors[2].extra_attrs.get("mesh").map(String::as_str),
            Some("pad_mesh")
        );

        let canonical1 = write_mjcf_str(&doc1).expect("export delay pass 1");
        let doc2 = parse_mjcf_str(&canonical1).expect("reparse delay");
        let canonical2 = write_mjcf_str(&doc2).expect("export delay pass 2");
        assert_eq!(canonical1, canonical2);
        assert_eq!(doc2.actuators[0].nsample, Some(16));
        assert_eq!(doc2.actuators[0].delay_s, Some(0.015));
        assert_eq!(doc2.actuators[0].interp.as_deref(), Some("linear"));
        assert_eq!(doc2.sensors[0].extra_attrs, doc1.sensors[0].extra_attrs);
        assert_eq!(doc2.sensors[2].target, doc1.sensors[2].target);
        assert_eq!(doc2.sensors[2].extra_attrs, doc1.sensors[2].extra_attrs);

        // Invalid interp and nsample=0 + delay must fail closed.
        let bad_interp = xml.replace("interp=\"linear\"", "interp=\"spline\"");
        assert!(parse_mjcf_str(&bad_interp).is_err());
        let bad_nsample = xml.replace("nsample=\"16\"", "nsample=\"0\"");
        assert!(parse_mjcf_str(&bad_nsample).is_err());
    }
}
