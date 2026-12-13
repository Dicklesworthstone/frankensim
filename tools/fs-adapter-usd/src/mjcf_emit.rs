//! Canonical MJCF XML emission + ADPT-2026-07 BLAKE3 quarantine receipt (`Estimate`-only
//! authority; an adapter can never mint authority above `Estimated`).

#![forbid(unsafe_code)]

use std::fmt::Write as _;

use crate::kinematic_tree::{
    DecodedBodyNode, DecodedGeomShape, DecodedJointKind, DecodedKinematicModel,
};

/// Adapter identifier stamped onto every quarantine receipt (ADPT-2026-07).
pub const ADAPTER_ID: &str = "fs-adapter-usd";
/// Adapter version stamped onto every quarantine receipt.
pub const ADAPTER_VERSION: &str = env!("CARGO_PKG_VERSION");
/// Policy ruling identifier ratified in `fs-govern::adapter_policy`.
pub const POLICY_RULING: &str = "ADPT-2026-07";
/// Hard-coded authority ceiling for all quarantined out-of-process adapters.
pub const AUTHORITY_CEILING: &str = "Estimated";

/// Quarantine receipt emitted alongside every USD → MJCF conversion.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UsdQuarantineReceipt {
    pub schema: &'static str,
    pub adapter_id: &'static str,
    pub adapter_version: &'static str,
    pub policy_ruling: &'static str,
    pub authority: &'static str,
    pub input_blake3: String,
    pub output_mjcf_blake3: String,
    pub schema_tiers_used: Vec<String>,
    pub body_count: usize,
    pub joint_count: usize,
    pub geom_count: usize,
    pub site_count: usize,
    pub camera_count: usize,
    pub actuator_count: usize,
    pub equality_count: usize,
    pub warnings: Vec<String>,
}

fn push_json_str(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0C}' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

fn xml_escape_attr(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '"' => out.push_str("&quot;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            c => out.push(c),
        }
    }
    out
}

impl UsdQuarantineReceipt {
    /// Emit canonical deterministic RFC-8259 JSON (fixed key order, zero external JSON crate).
    #[must_use]
    pub fn to_canonical_json(&self) -> String {
        let mut s = String::new();
        s.push_str("{\n");
        let kv_str = |buf: &mut String, key: &str, val: &str| {
            let _ = write!(buf, "  \"{key}\": ");
            push_json_str(buf, val);
            buf.push_str(",\n");
        };
        kv_str(&mut s, "schema", self.schema);
        kv_str(&mut s, "adapter_id", self.adapter_id);
        kv_str(&mut s, "adapter_version", self.adapter_version);
        kv_str(&mut s, "policy_ruling", self.policy_ruling);
        kv_str(&mut s, "authority", self.authority);
        kv_str(&mut s, "input_blake3", &self.input_blake3);
        kv_str(&mut s, "output_mjcf_blake3", &self.output_mjcf_blake3);
        s.push_str("  \"schema_tiers_used\": [");
        for (i, t) in self.schema_tiers_used.iter().enumerate() {
            if i > 0 {
                s.push_str(", ");
            }
            push_json_str(&mut s, t);
        }
        s.push_str("],\n");
        let _ = writeln!(s, "  \"body_count\": {},", self.body_count);
        let _ = writeln!(s, "  \"joint_count\": {},", self.joint_count);
        let _ = writeln!(s, "  \"geom_count\": {},", self.geom_count);
        let _ = writeln!(s, "  \"site_count\": {},", self.site_count);
        let _ = writeln!(s, "  \"camera_count\": {},", self.camera_count);
        let _ = writeln!(s, "  \"actuator_count\": {},", self.actuator_count);
        let _ = writeln!(s, "  \"equality_count\": {},", self.equality_count);
        s.push_str("  \"warnings\": [");
        for (i, w) in self.warnings.iter().enumerate() {
            if i > 0 {
                s.push_str(", ");
            }
            push_json_str(&mut s, w);
        }
        s.push_str("]\n}\n");
        s
    }
}

fn fmt_f(v: f64) -> String {
    if v == 0.0 || !v.is_finite() {
        return "0".to_owned();
    }
    if v.abs() < 1.0e-11 || v.abs() >= 1.0e15 {
        return format!("{v:.12e}");
    }
    let trimmed = format!("{v:.12}")
        .trim_end_matches('0')
        .trim_end_matches('.')
        .to_owned();
    if trimmed == "-0" || trimmed.is_empty() {
        "0".to_owned()
    } else {
        trimmed
    }
}

fn fmt_v3(v: [f64; 3]) -> String {
    format!("{} {} {}", fmt_f(v[0]), fmt_f(v[1]), fmt_f(v[2]))
}

fn fmt_v4(v: [f64; 4]) -> String {
    format!(
        "{} {} {} {}",
        fmt_f(v[0]),
        fmt_f(v[1]),
        fmt_f(v[2]),
        fmt_f(v[3])
    )
}

fn emit_body_contents(
    model: &DecodedKinematicModel,
    body: &DecodedBodyNode,
    indent: usize,
    out: &mut String,
) {
    let pad = " ".repeat(indent);
    let emit_explicit_inertial = body.mass.is_some() && body.diag_inertia.is_some();
    let fallback_geom_mass = if !emit_explicit_inertial {
        if let Some(m) = body.mass {
            let unlabeled = body.geoms.iter().filter(|g| g.mass.is_none()).count();
            if unlabeled > 0 {
                Some(m / (unlabeled as f64))
            } else {
                None
            }
        } else {
            None
        }
    } else {
        None
    };
    if let (Some(m), Some(di)) = (body.mass, body.diag_inertia) {
        let pos = body.com.unwrap_or([0.0; 3]);
        let _ = writeln!(
            out,
            "{pad}<inertial pos=\"{}\" mass=\"{}\" diaginertia=\"{}\"/>",
            fmt_v3(pos),
            fmt_f(m),
            fmt_v3(di)
        );
    }
    for j in &body.joints {
        let jtype = match j.kind {
            DecodedJointKind::Hinge => "hinge",
            DecodedJointKind::Slide => "slide",
            DecodedJointKind::Ball => "ball",
            DecodedJointKind::Free => "free",
            DecodedJointKind::Fixed => continue,
        };
        let _ = write!(
            out,
            "{pad}<joint name=\"{}\" type=\"{}\" pos=\"{}\"",
            xml_escape_attr(&j.name),
            jtype,
            fmt_v3(j.pos_in_child)
        );
        if matches!(j.kind, DecodedJointKind::Hinge | DecodedJointKind::Slide) {
            let _ = write!(out, " axis=\"{}\"", fmt_v3(j.axis));
        }
        if j.limited
            && let Some([lo, hi]) = j.range
        {
            let _ = write!(out, " limited=\"true\" range=\"{} {}\"", fmt_f(lo), fmt_f(hi));
        }
        if let Some(v) = j.armature {
            let _ = write!(out, " armature=\"{}\"", fmt_f(v));
        }
        if let Some(v) = j.damping {
            let _ = write!(out, " damping=\"{}\"", fmt_f(v));
        }
        if let Some(v) = j.stiffness {
            let _ = write!(out, " stiffness=\"{}\"", fmt_f(v));
        }
        if let Some(v) = j.frictionloss {
            let _ = write!(out, " frictionloss=\"{}\"", fmt_f(v));
        }
        out.push_str("/>\n");
    }
    for g in &body.geoms {
        let (gtype, size_str) = match g.shape {
            DecodedGeomShape::Sphere { radius } => ("sphere", fmt_f(radius)),
            DecodedGeomShape::Box { half_extents } => ("box", fmt_v3(half_extents)),
            DecodedGeomShape::Capsule {
                radius,
                half_length,
            } => ("capsule", format!("{} {}", fmt_f(radius), fmt_f(half_length))),
            DecodedGeomShape::Cylinder {
                radius,
                half_length,
            } => ("cylinder", format!("{} {}", fmt_f(radius), fmt_f(half_length))),
            DecodedGeomShape::Plane => ("plane", "5 5 0.1".to_owned()),
        };
        let _ = write!(
            out,
            "{pad}<geom name=\"{}\" type=\"{}\" pos=\"{}\" quat=\"{}\" size=\"{}\"",
            xml_escape_attr(&g.name),
            gtype,
            fmt_v3(g.local_pos),
            fmt_v4(g.local_quat),
            size_str
        );
        if !g.is_collider {
            out.push_str(" contype=\"0\" conaffinity=\"0\"");
        }
        if let Some(cd) = g.condim {
            let _ = write!(out, " condim=\"{cd}\"");
        }
        if let Some(pr) = g.priority {
            let _ = write!(out, " priority=\"{pr}\"");
        }
        if let Some(m) = g.margin {
            let _ = write!(out, " margin=\"{}\"", fmt_f(m));
        }
        if let Some(gp) = g.gap {
            let _ = write!(out, " gap=\"{}\"", fmt_f(gp));
        }
        if let Some(fr) = g.friction {
            let _ = write!(out, " friction=\"{}\"", fmt_v3(fr));
        }
        if let Some(sr) = g.solref {
            let _ = write!(out, " solref=\"{} {}\"", fmt_f(sr[0]), fmt_f(sr[1]));
        }
        if let Some(si) = g.solimp {
            let _ = write!(
                out,
                " solimp=\"{} {} {} {} {}\"",
                fmt_f(si[0]),
                fmt_f(si[1]),
                fmt_f(si[2]),
                fmt_f(si[3]),
                fmt_f(si[4])
            );
        }
        if let Some(c) = g.rgba {
            let _ = write!(out, " rgba=\"{}\"", fmt_v4(c));
        }
        if let Some(m) = g.mass.or(fallback_geom_mass) {
            let _ = write!(out, " mass=\"{}\"", fmt_f(m));
        } else if let Some(d) = g.density {
            let _ = write!(out, " density=\"{}\"", fmt_f(d));
        }
        out.push_str("/>\n");
    }
    for s in &body.sites {
        let _ = writeln!(
            out,
            "{pad}<site name=\"{}\" pos=\"{}\" quat=\"{}\" size=\"{}\"/>",
            xml_escape_attr(&s.name),
            fmt_v3(s.local_pos),
            fmt_v4(s.local_quat),
            fmt_f(s.size)
        );
    }
    for c in &body.cameras {
        let _ = writeln!(
            out,
            "{pad}<camera name=\"{}\" pos=\"{}\" quat=\"{}\" fovy=\"{}\"/>",
            xml_escape_attr(&c.name),
            fmt_v3(c.local_pos),
            fmt_v4(c.local_quat),
            fmt_f(c.fovy_deg)
        );
    }
    for &child_id in &body.children {
        let child = &model.bodies[child_id];
        let mocap_attr = if child.is_mocap { " mocap=\"true\"" } else { "" };
        let _ = writeln!(
            out,
            "{pad}<body name=\"{}\" pos=\"{}\" quat=\"{}\"{mocap_attr}>",
            xml_escape_attr(&child.name),
            fmt_v3(child.local_pos),
            fmt_v4(child.local_quat)
        );
        emit_body_contents(model, child, indent + 2, out);
        let _ = writeln!(out, "{pad}</body>");
    }
}

/// Emit canonical MJCF XML and its BLAKE3 ADPT-2026-07 `Estimated` quarantine receipt.
#[must_use]
pub fn emit_mjcf_and_receipt(
    input_usda_bytes: &[u8],
    model: &DecodedKinematicModel,
) -> (String, UsdQuarantineReceipt) {
    let mut xml = String::new();
    let _ = writeln!(
        xml,
        "<mujoco model=\"{}\">",
        xml_escape_attr(&model.model_name)
    );
    xml.push_str("  <compiler angle=\"radian\" coordinate=\"local\"/>\n");
    let _ = write!(
        xml,
        "  <option timestep=\"{}\" gravity=\"{}\" integrator=\"{}\" solver=\"{}\"",
        fmt_f(model.options.timestep_s),
        fmt_v3(model.options.gravity_world),
        model.options.integrator,
        model.options.solver
    );
    if let Some(iters) = model.options.iterations {
        let _ = write!(xml, " iterations=\"{iters}\"");
    }
    if let Some(ref cone) = model.options.cone {
        let _ = write!(xml, " cone=\"{cone}\"");
    }
    if let Some(imp) = model.options.impratio {
        let _ = write!(xml, " impratio=\"{}\"", fmt_f(imp));
    }
    xml.push_str("/>\n");
    xml.push_str("  <worldbody>\n");
    emit_body_contents(model, &model.bodies[0], 4, &mut xml);
    xml.push_str("  </worldbody>\n");
    if !model.equalities.is_empty() {
        xml.push_str("  <equality>\n");
        for eq in &model.equalities {
            let _ = writeln!(
                xml,
                "    <{} name=\"{}\" body1=\"{}\" body2=\"{}\"/>",
                eq.kind,
                xml_escape_attr(&eq.name),
                xml_escape_attr(&eq.body1),
                xml_escape_attr(&eq.body2)
            );
        }
        xml.push_str("  </equality>\n");
    }
    if !model.actuators.is_empty() {
        xml.push_str("  <actuator>\n");
        for act in &model.actuators {
            let _ = write!(
                xml,
                "    <motor name=\"{}\" joint=\"{}\" gear=\"{}\"",
                xml_escape_attr(&act.name),
                xml_escape_attr(&act.target_joint),
                fmt_f(act.gear)
            );
            if let Some([lo, hi]) = act.ctrl_range {
                let _ = write!(xml, " ctrllimited=\"true\" ctrlrange=\"{} {}\"", fmt_f(lo), fmt_f(hi));
            }
            if let Some([lo, hi]) = act.force_range {
                let _ = write!(
                    xml,
                    " forcelimited=\"true\" forcerange=\"{} {}\"",
                    fmt_f(lo),
                    fmt_f(hi)
                );
            }
            xml.push_str("/>\n");
        }
        xml.push_str("  </actuator>\n");
    }
    xml.push_str("</mujoco>\n");

    let input_blake3 = fs_blake3::hash_bytes(input_usda_bytes).to_hex();
    let output_mjcf_blake3 = fs_blake3::hash_bytes(xml.as_bytes()).to_hex();
    let joint_count: usize = model.bodies.iter().map(|b| b.joints.len()).sum();
    let geom_count: usize = model.bodies.iter().map(|b| b.geoms.len()).sum();
    let site_count: usize = model.bodies.iter().map(|b| b.sites.len()).sum();
    let camera_count: usize = model.bodies.iter().map(|b| b.cameras.len()).sum();

    let receipt = UsdQuarantineReceipt {
        schema: "frankensim.adapter.usd.receipt/v1",
        adapter_id: ADAPTER_ID,
        adapter_version: ADAPTER_VERSION,
        policy_ruling: POLICY_RULING,
        authority: AUTHORITY_CEILING,
        input_blake3,
        output_mjcf_blake3,
        schema_tiers_used: model
            .tiers_used
            .iter()
            .map(|t| t.as_str().to_owned())
            .collect(),
        body_count: model.bodies.len().saturating_sub(1),
        joint_count,
        geom_count,
        site_count,
        camera_count,
        actuator_count: model.actuators.len(),
        equality_count: model.equalities.len(),
        warnings: model.warnings.clone(),
    };
    (xml, receipt)
}
