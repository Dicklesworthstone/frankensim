//! Canonical JSON and byte-level serialization, hashing, and provenance
//! verification for [`LoweringReceipt`] (zero external dependencies).

#![deny(unsafe_code)]

use super::*;

impl LoweringReceipt {
    /// Total count of `fs-matdb` [`PropertyUsageReceipt`]s across all lowered
    /// parts, interfaces, gear meshes, and acoustic members.
    #[must_use]
    pub fn total_property_receipts(&self) -> usize {
        self.components
            .iter()
            .map(|c| c.property_receipts.len())
            .sum::<usize>()
            + self
                .interfaces
                .iter()
                .map(|i| i.property_receipts.len())
                .sum::<usize>()
            + self
                .gear_meshes
                .iter()
                .map(|g| g.property_receipts.len())
                .sum::<usize>()
            + self
                .acoustic_members
                .iter()
                .map(|a| a.property_receipts.len())
                .sum::<usize>()
    }

    /// Audit receipt completeness: every parameter must have a valid non-empty
    /// source and every `MatDbClaim` must match a [`PropertyUsageReceipt`]
    /// stored on the same item.
    ///
    /// # Errors
    /// [`LoweringError::MissingParameterSource`] on any missing, non-finite, or
    /// unlinked parameter provenance entry.
    pub fn verify_completeness(&self) -> Result<(), LoweringError> {
        for c in &self.components {
            let scope = format!("part:{}", c.part_name);
            if c.geometry_fingerprint.0 == [0_u8; 32] {
                return Err(LoweringError::MissingParameterSource {
                    item: scope,
                    parameter: "geometry_fingerprint".to_owned(),
                    detail: "geometry fingerprint must be nonzero".to_owned(),
                });
            }
            if c.fidelity_rationale.trim().is_empty() {
                return Err(LoweringError::MissingParameterSource {
                    item: scope,
                    parameter: "fidelity_rationale".to_owned(),
                    detail: "fidelity selection rationale must be non-empty".to_owned(),
                });
            }
            verify_param_list(&scope, &c.parameter_sources, &c.property_receipts)?;
        }
        for i in &self.interfaces {
            let scope = format!("interface:{}", i.interface_name);
            verify_param_list(&scope, &i.parameter_sources, &i.property_receipts)?;
        }
        for j in &self.joints {
            let scope = format!("joint:{}", j.joint_name);
            verify_param_list(&scope, &j.parameter_sources, &[])?;
        }
        for g in &self.gear_meshes {
            let scope = format!("gear_mesh:{}", g.mesh_name);
            verify_param_list(&scope, &g.parameter_sources, &g.property_receipts)?;
        }
        for s in &self.sources {
            let scope = format!("source:{}", s.source_name);
            verify_param_list(&scope, &s.parameter_sources, &[])?;
        }
        for a in &self.acoustic_members {
            let scope = format!("acoustic:{}", a.member_name);
            verify_param_list(&scope, &a.parameter_sources, &a.property_receipts)?;
        }
        Ok(())
    }

    /// Render the canonical deterministic JSON document suitable for
    /// `fs_ledger::Ledger::record_lowering_receipt`.
    #[must_use]
    pub fn canonical_json(&self) -> String {
        let mut out = String::with_capacity(1024);
        out.push_str("{\"schema\":");
        push_json_str(&mut out, self.schema);
        out.push_str(",\"receipt_hash\":");
        push_json_str(&mut out, &self.receipt_hash.to_hex());
        out.push_str(",\"body\":");
        out.push_str(&self.canonical_body_json());
        out.push('}');
        out
    }

    fn canonical_body_json(&self) -> String {
        let mut out = String::with_capacity(1024);
        out.push_str("{\"assembly_name\":");
        push_json_str(&mut out, &self.assembly_name);
        out.push_str(",\"assembly_hash\":");
        push_json_str(&mut out, &self.assembly_hash.to_hex());
        out.push_str(",\"scenario_ir_hash\":");
        push_json_str(&mut out, &self.scenario_ir_hash.to_hex());
        out.push_str(",\"plan_hash\":");
        push_json_str(&mut out, &self.plan_hash.to_hex());

        out.push_str(",\"components\":");
        push_json_components(&mut out, &self.components);
        out.push_str(",\"interfaces\":");
        push_json_interfaces(&mut out, &self.interfaces);
        out.push_str(",\"joints\":");
        push_json_joints(&mut out, &self.joints);
        out.push_str(",\"gear_meshes\":");
        push_json_gear_meshes(&mut out, &self.gear_meshes);
        out.push_str(",\"sources\":");
        push_json_sources(&mut out, &self.sources);
        out.push_str(",\"acoustic_members\":");
        push_json_acoustic_members(&mut out, &self.acoustic_members);
        out.push('}');
        out
    }

    pub(super) fn finalize_hash(&mut self) {
        let body = self.canonical_body_json();
        self.receipt_hash = hash_domain(LOWERING_RECEIPT_HASH_DOMAIN, body.as_bytes());
    }
}

fn push_json_components(out: &mut String, components: &[ComponentLoweringReceipt]) {
    out.push('[');
    for (idx, c) in components.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        out.push_str("{\"part_name\":");
        push_json_str(out, &c.part_name);
        out.push_str(",\"entity\":");
        push_json_str(out, &c.entity.token());
        out.push_str(",\"part_kind\":");
        push_json_str(out, c.part_kind.as_str());
        out.push_str(",\"physics\":[");
        for (p_idx, p) in c.physics.iter().enumerate() {
            if p_idx > 0 {
                out.push(',');
            }
            push_json_str(out, p.as_str());
        }
        out.push_str("],\"geometry_fingerprint\":");
        push_json_str(out, &c.geometry_fingerprint.to_hex());
        out.push_str(",\"chosen_fidelity\":");
        push_json_fidelity(out, &c.chosen_fidelity);
        out.push_str(",\"fidelity_rationale\":");
        push_json_str(out, &c.fidelity_rationale);
        out.push_str(",\"created_nodes\":");
        push_json_str_slice(out, &c.created_nodes);
        out.push_str(",\"property_receipts\":");
        push_json_property_receipts(out, &c.property_receipts);
        out.push_str(",\"parameter_sources\":");
        push_json_param_sources(out, &c.parameter_sources);
        out.push('}');
    }
    out.push(']');
}

fn push_json_interfaces(out: &mut String, interfaces: &[InterfaceLoweringReceipt]) {
    out.push('[');
    for (idx, iface) in interfaces.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        out.push_str("{\"interface_name\":");
        push_json_str(out, &iface.interface_name);
        out.push_str(",\"entity\":");
        push_json_str(out, &iface.entity.token());
        out.push_str(",\"kind\":");
        push_json_str(out, iface.kind.as_str());
        out.push_str(",\"card_hash\":");
        match iface.card_hash {
            Some(h) => push_json_str(out, &h.to_hex()),
            None => out.push_str("null"),
        }
        out.push_str(",\"card_family\":");
        push_json_str(out, &iface.card_family);
        out.push_str(",\"third_body_card\":");
        match iface.third_body_card {
            Some(h) => push_json_str(out, &h.to_hex()),
            None => out.push_str("null"),
        }
        out.push_str(",\"created_nodes\":");
        push_json_str_slice(out, &iface.created_nodes);
        out.push_str(",\"property_receipts\":");
        push_json_property_receipts(out, &iface.property_receipts);
        out.push_str(",\"parameter_sources\":");
        push_json_param_sources(out, &iface.parameter_sources);
        out.push('}');
    }
    out.push(']');
}

fn push_json_joints(out: &mut String, joints: &[JointLoweringReceipt]) {
    out.push('[');
    for (idx, j) in joints.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        out.push_str("{\"joint_name\":");
        push_json_str(out, &j.joint_name);
        out.push_str(",\"kind\":");
        push_json_str(out, JointLoweringKey(j.kind).as_str());
        out.push_str(",\"parent\":");
        push_json_str(out, &j.parent.token());
        out.push_str(",\"child\":");
        push_json_str(out, &j.child.token());
        out.push_str(",\"created_nodes\":");
        push_json_str_slice(out, &j.created_nodes);
        out.push_str(",\"parameter_sources\":");
        push_json_param_sources(out, &j.parameter_sources);
        out.push('}');
    }
    out.push(']');
}

fn push_json_gear_meshes(out: &mut String, gear_meshes: &[GearMeshLoweringReceipt]) {
    out.push('[');
    for (idx, g) in gear_meshes.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        out.push_str("{\"mesh_name\":");
        push_json_str(out, &g.mesh_name);
        out.push_str(",\"driver\":");
        push_json_str(out, &g.driver.token());
        out.push_str(",\"driven\":");
        push_json_str(out, &g.driven.token());
        out.push_str(",\"mesh_card\":");
        match g.mesh_card {
            Some(h) => push_json_str(out, &h.to_hex()),
            None => out.push_str("null"),
        }
        out.push_str(",\"card_family\":");
        push_json_str(out, &g.card_family);
        out.push_str(",\"ratio\":");
        push_json_f64(out, g.ratio);
        out.push_str(",\"geometry_checks_passed\":");
        push_json_str_slice(out, &g.geometry_checks_passed);
        out.push_str(",\"card_geometry_status\":");
        push_json_str(out, &g.card_geometry_status);
        out.push_str(",\"warnings\":");
        push_json_str_slice(out, &g.warnings);
        out.push_str(",\"created_nodes\":");
        push_json_str_slice(out, &g.created_nodes);
        out.push_str(",\"property_receipts\":");
        push_json_property_receipts(out, &g.property_receipts);
        out.push_str(",\"parameter_sources\":");
        push_json_param_sources(out, &g.parameter_sources);
        out.push('}');
    }
    out.push(']');
}

fn push_json_sources(out: &mut String, sources: &[SourceLoweringReceipt]) {
    out.push('[');
    for (idx, s) in sources.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        out.push_str("{\"source_name\":");
        push_json_str(out, &s.source_name);
        out.push_str(",\"target\":");
        push_json_str(out, &s.target_description);
        out.push_str(",\"created_nodes\":");
        push_json_str_slice(out, &s.created_nodes);
        out.push_str(",\"parameter_sources\":");
        push_json_param_sources(out, &s.parameter_sources);
        out.push('}');
    }
    out.push(']');
}

fn push_json_acoustic_members(out: &mut String, members: &[AcousticMemberLoweringReceipt]) {
    out.push('[');
    for (idx, a) in members.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        out.push_str("{\"member_name\":");
        push_json_str(out, &a.member_name);
        out.push_str(",\"family\":");
        push_json_str(out, &a.family);
        out.push_str(",\"created_nodes\":");
        push_json_str_slice(out, &a.created_nodes);
        out.push_str(",\"property_receipts\":");
        push_json_property_receipts(out, &a.property_receipts);
        out.push_str(",\"parameter_sources\":");
        push_json_param_sources(out, &a.parameter_sources);
        out.push('}');
    }
    out.push(']');
}

fn verify_param_list(
    scope: &str,
    params: &[ParameterProvenance],
    receipts: &[PropertyUsageReceipt],
) -> Result<(), LoweringError> {
    if params.is_empty() {
        return Err(LoweringError::MissingParameterSource {
            item: scope.to_owned(),
            parameter: "<all>".to_owned(),
            detail: "lowered item recorded zero parameter provenance entries".to_owned(),
        });
    }
    for p in params {
        if p.parameter.trim().is_empty() {
            return Err(LoweringError::MissingParameterSource {
                item: scope.to_owned(),
                parameter: "<empty>".to_owned(),
                detail: "parameter name must be non-empty".to_owned(),
            });
        }
        if !p.value.is_finite() {
            return Err(LoweringError::MissingParameterSource {
                item: scope.to_owned(),
                parameter: p.parameter.clone(),
                detail: format!("parameter value {} is not finite", p.value),
            });
        }
        verify_param_source(scope, p, receipts)?;
    }
    Ok(())
}

fn verify_param_source(
    scope: &str,
    p: &ParameterProvenance,
    receipts: &[PropertyUsageReceipt],
) -> Result<(), LoweringError> {
    match &p.source {
        ParameterSource::MatDbClaim {
            card_hash,
            property,
            receipt_hash,
            selected_claim,
            ..
        } => {
            if card_hash.0 == [0_u8; 32]
                || receipt_hash.0 == [0_u8; 32]
                || selected_claim.0 == [0_u8; 32]
                || property.trim().is_empty()
            {
                return Err(LoweringError::MissingParameterSource {
                    item: scope.to_owned(),
                    parameter: p.parameter.clone(),
                    detail: "MatDbClaim source requires nonzero hashes and non-empty property"
                        .to_owned(),
                });
            }
            let matched = receipts.iter().any(|r| {
                r.content_hash() == *receipt_hash
                    && r.property == *property
                    && r.selected.0 == *selected_claim
            });
            if !matched {
                return Err(LoweringError::MissingParameterSource {
                    item: scope.to_owned(),
                    parameter: p.parameter.clone(),
                    detail: format!(
                        "MatDbClaim cites receipt {} for property '{}' which is absent from item property_receipts",
                        receipt_hash.to_hex(),
                        property
                    ),
                });
            }
        }
        ParameterSource::ConstitutiveModelParam {
            card_hash,
            model_hash,
            law,
            parameter,
            ..
        } => {
            if card_hash.0 == [0_u8; 32]
                || model_hash.0 == [0_u8; 32]
                || law.trim().is_empty()
                || parameter.trim().is_empty()
            {
                return Err(LoweringError::MissingParameterSource {
                    item: scope.to_owned(),
                    parameter: p.parameter.clone(),
                    detail: "ConstitutiveModelParam requires nonzero hashes, law, and parameter"
                        .to_owned(),
                });
            }
        }
        ParameterSource::GeometryDerived {
            geometry_fingerprint,
            generator,
            formula,
        } => {
            if geometry_fingerprint.0 == [0_u8; 32]
                || generator.trim().is_empty()
                || formula.trim().is_empty()
            {
                return Err(LoweringError::MissingParameterSource {
                    item: scope.to_owned(),
                    parameter: p.parameter.clone(),
                    detail: "GeometryDerived requires nonzero fingerprint, generator, and formula"
                        .to_owned(),
                });
            }
        }
        ParameterSource::DeclaredAssemblyField { item, field } => {
            if item.trim().is_empty() || field.trim().is_empty() {
                return Err(LoweringError::MissingParameterSource {
                    item: scope.to_owned(),
                    parameter: p.parameter.clone(),
                    detail: "DeclaredAssemblyField requires non-empty item and field".to_owned(),
                });
            }
        }
    }
    Ok(())
}


// ============================================================================
// Canonical JSON & Hashing Helpers (Zero External Dependencies)
// ============================================================================

pub(super) fn push_len_prefixed(buf: &mut Vec<u8>, bytes: &[u8]) {
    buf.extend_from_slice(&(bytes.len() as u64).to_le_bytes());
    buf.extend_from_slice(bytes);
}

pub(super) fn push_json_str(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                use std::fmt::Write;
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

pub(super) fn push_json_f64(out: &mut String, v: f64) {
    use std::fmt::Write;
    if v.is_finite() {
        let _ = write!(out, "{v:.17e}");
    } else {
        out.push_str("null");
    }
}

fn push_json_str_slice(out: &mut String, items: &[String]) {
    out.push('[');
    for (idx, item) in items.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        push_json_str(out, item);
    }
    out.push(']');
}

fn push_json_dims(out: &mut String, dims: Dims) {
    use std::fmt::Write;
    out.push('[');
    for (idx, d) in dims.0.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        let _ = write!(out, "{d}");
    }
    out.push(']');
}

fn push_json_fidelity(out: &mut String, rung: &FidelityRung) {
    use std::fmt::Write;
    out.push_str("{\"kind\":");
    push_json_str(out, FidelityRungKind::from(rung).as_str());
    match rung {
        FidelityRung::Lumped => {}
        FidelityRung::Modal { mode_count } => {
            let _ = write!(out, ",\"mode_count\":{mode_count}");
        }
        FidelityRung::ReducedOrder { basis_dim } => {
            let _ = write!(out, ",\"basis_dim\":{basis_dim}");
        }
        FidelityRung::OneDField { cells } => {
            let _ = write!(out, ",\"cells\":{cells}");
        }
        FidelityRung::FiniteElement { order, h_target } => {
            let _ = write!(out, ",\"order\":{order},\"h_target_m\":");
            push_json_f64(out, h_target.value);
        }
        FidelityRung::LatticeBoltzmann { dx } => {
            out.push_str(",\"dx_m\":");
            push_json_f64(out, dx.value);
        }
        FidelityRung::BoundaryElement { panels } => {
            let _ = write!(out, ",\"panels\":{panels}");
        }
    }
    out.push('}');
}

fn push_json_property_receipts(out: &mut String, receipts: &[PropertyUsageReceipt]) {
    use std::fmt::Write;
    out.push('[');
    for (idx, r) in receipts.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        out.push_str("{\"receipt_hash\":");
        push_json_str(out, &r.content_hash().to_hex());
        out.push_str(",\"property\":");
        push_json_str(out, &r.property);
        out.push_str(",\"selected_claim\":");
        push_json_str(out, &r.selected.0.to_hex());
        out.push_str(",\"policy\":");
        push_json_str(out, r.policy);
        let _ = write!(
            out,
            ",\"observation_backed\":{},\"evaluator_version\":{},\"considered_count\":{},\"in_domain_count\":{},\"query_point\":{{",
            r.observation_backed,
            r.evaluator_version,
            r.considered.len(),
            r.in_domain.len()
        );
        for (q_idx, (axis, val)) in r.query_point.iter().enumerate() {
            if q_idx > 0 {
                out.push(',');
            }
            push_json_str(out, axis);
            out.push(':');
            push_json_f64(out, *val);
        }
        out.push_str("}}");
    }
    out.push(']');
}

fn push_json_param_sources(out: &mut String, params: &[ParameterProvenance]) {
    use std::fmt::Write;
    out.push('[');
    for (idx, p) in params.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        out.push_str("{\"parameter\":");
        push_json_str(out, &p.parameter);
        out.push_str(",\"value\":");
        push_json_f64(out, p.value);
        out.push_str(",\"dims\":");
        push_json_dims(out, p.dims);
        out.push_str(",\"source\":");
        match &p.source {
            ParameterSource::MatDbClaim {
                card_hash,
                property,
                receipt_hash,
                selected_claim,
                observation_backed,
            } => {
                out.push_str("{\"kind\":\"matdb_claim\",\"card_hash\":");
                push_json_str(out, &card_hash.to_hex());
                out.push_str(",\"property\":");
                push_json_str(out, property);
                out.push_str(",\"receipt_hash\":");
                push_json_str(out, &receipt_hash.to_hex());
                out.push_str(",\"selected_claim\":");
                push_json_str(out, &selected_claim.to_hex());
                let _ = write!(out, ",\"observation_backed\":{observation_backed}}}");
            }
            ParameterSource::ConstitutiveModelParam {
                card_hash,
                model_hash,
                law,
                law_version,
                parameter,
            } => {
                out.push_str("{\"kind\":\"constitutive_model_param\",\"card_hash\":");
                push_json_str(out, &card_hash.to_hex());
                out.push_str(",\"model_hash\":");
                push_json_str(out, &model_hash.to_hex());
                out.push_str(",\"law\":");
                push_json_str(out, law);
                let _ = write!(out, ",\"law_version\":{law_version},\"parameter\":");
                push_json_str(out, parameter);
                out.push('}');
            }
            ParameterSource::GeometryDerived {
                geometry_fingerprint,
                generator,
                formula,
            } => {
                out.push_str("{\"kind\":\"geometry_derived\",\"geometry_fingerprint\":");
                push_json_str(out, &geometry_fingerprint.to_hex());
                out.push_str(",\"generator\":");
                push_json_str(out, generator);
                out.push_str(",\"formula\":");
                push_json_str(out, formula);
                out.push('}');
            }
            ParameterSource::DeclaredAssemblyField { item, field } => {
                out.push_str("{\"kind\":\"declared_assembly_field\",\"item\":");
                push_json_str(out, item);
                out.push_str(",\"field\":");
                push_json_str(out, field);
                out.push('}');
            }
        }
        out.push('}');
    }
    out.push(']');
}

