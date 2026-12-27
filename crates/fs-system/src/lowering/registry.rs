//! [`LoweringRegistry`] registration, lookup, assembly lowering orchestration,
//! acoustic-spec lowering, and Markdown reference table rendering.

#![deny(unsafe_code)]

use super::builtins::lower_source;
use super::*;

struct PreparedParts {
    graph: LoweringGraph,
    component_receipts: Vec<ComponentLoweringReceipt>,
    group_interfaces: BTreeMap<usize, (String, LoweredInterfaceOutput)>,
    group_sources: BTreeMap<usize, (String, SourceLoweringReceipt)>,
}

// ============================================================================
// Lowering Registry
// ============================================================================

/// Owner-extensible registry translating canonical assembly drafts and acoustic
/// specs into sealed [`System`] graphs, static [`ExecutionPlan`]s, and
/// auditable [`LoweringReceipt`]s.
pub struct LoweringRegistry {
    parts: BTreeMap<PartLoweringKey, PartConstructor>,
    interfaces: BTreeMap<InterfaceLoweringKey, InterfaceConstructor>,
    joints: BTreeMap<JointLoweringKey, JointConstructor>,
    gear_meshes: BTreeMap<GearMeshLoweringKey, GearMeshConstructor>,
    acoustic_families: BTreeMap<AcousticFamilyKey, AcousticFamilyConstructor>,
    groups: Vec<GroupEntry>,
    oracle_table: ComponentOracleTable,
    declared_components: BTreeMap<String, Vec<String>>,
    fidelity_policy: FidelitySelectionPolicy,
    selection_policy: SelectionPolicy,
    precision: BlockPrecision,
    boundary_backed_sources: BTreeSet<String>,
    constant_source_bindings: BTreeMap<String, ConstantSourceBinding>,
}

impl Default for LoweringRegistry {
    fn default() -> Self {
        Self::new()
    }
}

impl LoweringRegistry {
    /// Create an empty registry with no pre-registered constructors and the
    /// tracked Component oracle table loaded from
    /// `data/validation/component_oracles.json`.
    #[must_use]
    pub fn new() -> Self {
        Self {
            parts: BTreeMap::new(),
            interfaces: BTreeMap::new(),
            joints: BTreeMap::new(),
            gear_meshes: BTreeMap::new(),
            acoustic_families: BTreeMap::new(),
            groups: Vec::new(),
            oracle_table: ComponentOracleTable::tracked_defaults(),
            declared_components: BTreeMap::new(),
            fidelity_policy: FidelitySelectionPolicy::FirstRegistered,
            selection_policy: SelectionPolicy::SingleClaimOnly,
            precision: BlockPrecision::F64,
            boundary_backed_sources: BTreeSet::new(),
            constant_source_bindings: BTreeMap::new(),
        }
    }

    /// Borrow the active [`ComponentOracleTable`] enforced at constructor
    /// registration and graph lowering.
    #[must_use]
    pub fn oracle_table(&self) -> &ComponentOracleTable {
        &self.oracle_table
    }

    /// Replace the active [`ComponentOracleTable`].
    #[must_use]
    pub fn with_oracle_table(mut self, oracle_table: ComponentOracleTable) -> Self {
        self.oracle_table = oracle_table;
        self
    }

    /// Register or update one [`ComponentOracleRow`] on this registry's table.
    ///
    /// # Errors
    /// Refuses rows failing [`ComponentOracleRow::validate`] (for example
    /// marking `self_consistency` as validation or exceeding `tolerance`).
    pub fn register_oracle_row(&mut self, row: ComponentOracleRow) -> Result<(), LoweringError> {
        self.oracle_table.insert(row)
    }

    /// Verify that every Component declared by verified registrations currently
    /// has a validated (non-self-consistency) row in [`Self::oracle_table`].
    ///
    /// # Errors
    /// Returns [`LoweringError::MissingOracleRow`] for the first missing or
    /// non-validatable Component.
    pub fn verify_registered_oracles(&self) -> Result<(), LoweringError> {
        for components in self.declared_components.values() {
            for component in components {
                self.oracle_table.require_validated(component)?;
            }
        }
        Ok(())
    }

    pub(super) fn check_and_record_components(
        &mut self,
        slot_key: String,
        components: &[&str],
    ) -> Result<(), LoweringError> {
        let mut canonical = Vec::with_capacity(components.len());
        for &component in components {
            let row = self.oracle_table.require_validated(component)?;
            canonical.push(row.component.clone());
        }
        self.declared_components.insert(slot_key, canonical);
        Ok(())
    }

    /// Create a registry populated with the kernel's default lumped
    /// multi-domain constructors (mechanical, rotational, thermal, contacts,
    /// joints, gear meshes, and acoustic family adapters).
    ///
    /// Physics owners can extend or override any entry with the `register_*`
    /// methods.
    #[must_use]
    pub fn with_kernel_defaults() -> Self {
        let mut reg = Self::new();
        register_kernel_defaults(&mut reg);
        reg
    }

    /// Configure how a rung is chosen from each part's `FidelityPolicy::rungs`.
    #[must_use]
    pub const fn with_fidelity_policy(mut self, policy: FidelitySelectionPolicy) -> Self {
        self.fidelity_policy = policy;
        self
    }

    /// Configure the `fs-matdb` [`SelectionPolicy`] used when querying material
    /// and interface cards.
    #[must_use]
    pub const fn with_selection_policy(mut self, policy: SelectionPolicy) -> Self {
        self.selection_policy = policy;
        self
    }

    /// Configure the declared block arithmetic precision (`f64`, `f32`, or
    /// `mixed`) applied to precision-aware owners and the sealed [`System`].
    #[must_use]
    pub const fn with_precision(mut self, precision: BlockPrecision) -> Self {
        self.precision = precision;
        self
    }

    /// Active declared block arithmetic precision.
    #[must_use]
    pub const fn precision(&self) -> BlockPrecision {
        self.precision
    }

    /// Whether a part constructor is registered for `key`.
    #[must_use]
    pub fn has_part_constructor(&self, key: &PartLoweringKey) -> bool {
        self.parts.contains_key(key)
    }

    /// Lower named constant effort/heat sources onto `ControlledSource` /
    /// `Heater::commanded()` with an explicit kernel `boundary` on port
    /// `"command"` so [`System::trajectory_adjoint`] and
    /// [`System::step_sensitivity_adjoint`] compute exact reverse-mode
    /// sensitivities with respect to their levels.
    #[must_use]
    pub fn with_boundary_backed_sources<I: IntoIterator<Item = String>>(
        mut self,
        names: I,
    ) -> Self {
        self.boundary_backed_sources = names.into_iter().collect();
        self
    }

    /// Bind a declared constant source to a live scalar without replacing its
    /// owner or changing the native power-accounting path. The declaration
    /// retains its initial value, units and provenance.
    ///
    /// Currently supported by the MBD owner's body `force_x/y/z` and
    /// `torque_x/y/z` sources. Every binding must name a constant source and be
    /// consumed by its selected owner; unsupported bindings refuse at lowering.
    /// The caller must hold `value()` unchanged throughout each kernel step.
    ///
    /// # Errors
    /// Refuses an empty or duplicate source name. Missing, nonconstant and
    /// unsupported sources are refused by [`Self::lower`].
    pub fn bind_constant_source(
        &mut self,
        name: impl Into<String>,
        value: ConstantSourceBinding,
    ) -> Result<(), LoweringError> {
        let name = name.into();
        if name.trim().is_empty() || self.constant_source_bindings.contains_key(&name) {
            return Err(LoweringError::Invalid {
                item: format!("source:{name}"),
                detail: "a live constant source needs a nonempty, unique binding name".to_owned(),
            });
        }
        self.constant_source_bindings.insert(name, value);
        Ok(())
    }

    /// Register an owner group: every selection `selector` makes in a draft
    /// lowers whole through `constructor`, before any per-item constructor
    /// runs. Groups lower in registration order; registering a name again
    /// replaces that group in its place.
    pub fn register_group<S, F>(&mut self, name: impl Into<String>, selector: S, constructor: F)
    where
        S: Fn(&DraftAssembly, &CardStore) -> Result<Vec<GroupSelection>, LoweringError> + 'static,
        F: Fn(
                &GroupLoweringContext<'_>,
                &mut LoweringGraph,
            ) -> Result<LoweredGroupOutput, LoweringError>
            + 'static,
    {
        let entry = GroupEntry {
            name: name.into(),
            selector: Box::new(selector),
            constructor: Box::new(constructor),
        };
        match self
            .groups
            .iter_mut()
            .find(|group| group.name == entry.name)
        {
            Some(slot) => *slot = entry,
            None => self.groups.push(entry),
        }
    }

    /// Register a part constructor for `(part kind, physics set, fidelity rung)`.
    pub fn register_part<F>(&mut self, key: PartLoweringKey, constructor: F)
    where
        F: Fn(
                &PartLoweringContext<'_>,
                &mut LoweringGraph,
            ) -> Result<LoweredPartOutput, LoweringError>
            + 'static,
    {
        self.parts.insert(key, Box::new(constructor));
    }

    /// Register an interface constructor for `(interface kind, card family)`.
    pub fn register_interface<F>(&mut self, key: InterfaceLoweringKey, constructor: F)
    where
        F: Fn(
                &InterfaceLoweringContext<'_>,
                &mut LoweringGraph,
            ) -> Result<LoweredInterfaceOutput, LoweringError>
            + 'static,
    {
        self.interfaces.insert(key, Box::new(constructor));
    }

    /// Register a kinematic joint constructor for `kind`.
    pub fn register_joint<F>(&mut self, kind: JointKind, constructor: F)
    where
        F: Fn(
                &JointLoweringContext<'_>,
                &mut LoweringGraph,
            ) -> Result<LoweredJointOutput, LoweringError>
            + 'static,
    {
        self.joints
            .insert(JointLoweringKey(kind), Box::new(constructor));
    }

    /// Register a gear-mesh constructor for `card_family`.
    pub fn register_gear_mesh<F>(&mut self, card_family: impl Into<String>, constructor: F)
    where
        F: Fn(
                &GearMeshLoweringContext<'_>,
                &mut LoweringGraph,
            ) -> Result<LoweredGearMeshOutput, LoweringError>
            + 'static,
    {
        self.gear_meshes
            .insert(GearMeshLoweringKey::new(card_family), Box::new(constructor));
    }

    /// Register an acoustic assembly family constructor (Do 5).
    pub fn register_acoustic_family<F>(&mut self, family: impl Into<String>, constructor: F)
    where
        F: Fn(
                &AcousticFamilyContext<'_>,
                &mut LoweringGraph,
            ) -> Result<LoweredAcousticMemberOutput, LoweringError>
            + 'static,
    {
        self.acoustic_families
            .insert(AcousticFamilyKey::new(family), Box::new(constructor));
    }

    /// Register an owner group after verifying that every Component in
    /// `components` has a validated row in [`Self::oracle_table`].
    ///
    /// # Errors
    /// Returns [`LoweringError::MissingOracleRow`] and leaves the registry
    /// unchanged when any named Component lacks a validated oracle row.
    pub fn register_group_verified<S, F>(
        &mut self,
        name: impl Into<String>,
        components: &[&str],
        selector: S,
        constructor: F,
    ) -> Result<(), LoweringError>
    where
        S: Fn(&DraftAssembly, &CardStore) -> Result<Vec<GroupSelection>, LoweringError> + 'static,
        F: Fn(
                &GroupLoweringContext<'_>,
                &mut LoweringGraph,
            ) -> Result<LoweredGroupOutput, LoweringError>
            + 'static,
    {
        let name = name.into();
        self.check_and_record_components(format!("group:{name}"), components)?;
        self.register_group(name, selector, constructor);
        Ok(())
    }

    /// Register a part constructor after verifying that every Component in
    /// `components` has a validated row in [`Self::oracle_table`].
    ///
    /// # Errors
    /// Returns [`LoweringError::MissingOracleRow`] and leaves the registry
    /// unchanged when any named Component lacks a validated oracle row.
    pub fn register_part_verified<F>(
        &mut self,
        key: PartLoweringKey,
        components: &[&str],
        constructor: F,
    ) -> Result<(), LoweringError>
    where
        F: Fn(
                &PartLoweringContext<'_>,
                &mut LoweringGraph,
            ) -> Result<LoweredPartOutput, LoweringError>
            + 'static,
    {
        self.check_and_record_components(format!("part:{key}"), components)?;
        self.register_part(key, constructor);
        Ok(())
    }

    /// Register an interface constructor after verifying that every Component in
    /// `components` has a validated row in [`Self::oracle_table`].
    ///
    /// # Errors
    /// Returns [`LoweringError::MissingOracleRow`] and leaves the registry
    /// unchanged when any named Component lacks a validated oracle row.
    pub fn register_interface_verified<F>(
        &mut self,
        key: InterfaceLoweringKey,
        components: &[&str],
        constructor: F,
    ) -> Result<(), LoweringError>
    where
        F: Fn(
                &InterfaceLoweringContext<'_>,
                &mut LoweringGraph,
            ) -> Result<LoweredInterfaceOutput, LoweringError>
            + 'static,
    {
        self.check_and_record_components(format!("interface:{key}"), components)?;
        self.register_interface(key, constructor);
        Ok(())
    }

    /// Register a kinematic joint constructor after verifying that every
    /// Component in `components` has a validated row in [`Self::oracle_table`].
    ///
    /// # Errors
    /// Returns [`LoweringError::MissingOracleRow`] and leaves the registry
    /// unchanged when any named Component lacks a validated oracle row.
    pub fn register_joint_verified<F>(
        &mut self,
        kind: JointKind,
        components: &[&str],
        constructor: F,
    ) -> Result<(), LoweringError>
    where
        F: Fn(
                &JointLoweringContext<'_>,
                &mut LoweringGraph,
            ) -> Result<LoweredJointOutput, LoweringError>
            + 'static,
    {
        self.check_and_record_components(format!("joint:{}", JointLoweringKey(kind)), components)?;
        self.register_joint(kind, constructor);
        Ok(())
    }

    /// Register a gear-mesh constructor after verifying that every Component in
    /// `components` has a validated row in [`Self::oracle_table`].
    ///
    /// # Errors
    /// Returns [`LoweringError::MissingOracleRow`] and leaves the registry
    /// unchanged when any named Component lacks a validated oracle row.
    pub fn register_gear_mesh_verified<F>(
        &mut self,
        card_family: impl Into<String>,
        components: &[&str],
        constructor: F,
    ) -> Result<(), LoweringError>
    where
        F: Fn(
                &GearMeshLoweringContext<'_>,
                &mut LoweringGraph,
            ) -> Result<LoweredGearMeshOutput, LoweringError>
            + 'static,
    {
        let card_family = card_family.into();
        self.check_and_record_components(format!("gear_mesh:{card_family}"), components)?;
        self.register_gear_mesh(card_family, constructor);
        Ok(())
    }

    /// Register an acoustic family constructor after verifying that every
    /// Component in `components` has a validated row in [`Self::oracle_table`].
    ///
    /// # Errors
    /// Returns [`LoweringError::MissingOracleRow`] and leaves the registry
    /// unchanged when any named Component lacks a validated oracle row.
    pub fn register_acoustic_family_verified<F>(
        &mut self,
        family: impl Into<String>,
        components: &[&str],
        constructor: F,
    ) -> Result<(), LoweringError>
    where
        F: Fn(
                &AcousticFamilyContext<'_>,
                &mut LoweringGraph,
            ) -> Result<LoweredAcousticMemberOutput, LoweringError>
            + 'static,
    {
        let family = family.into();
        self.check_and_record_components(format!("acoustic_family:{family}"), components)?;
        self.register_acoustic_family(family, constructor);
        Ok(())
    }

    /// List all registered part keys in canonical order.
    #[must_use]
    pub fn registered_part_keys(&self) -> Vec<&PartLoweringKey> {
        self.parts.keys().collect()
    }

    /// List all registered interface keys in canonical order.
    #[must_use]
    pub fn registered_interface_keys(&self) -> Vec<&InterfaceLoweringKey> {
        self.interfaces.keys().collect()
    }

    /// List all registered joint keys in canonical order.
    #[must_use]
    pub fn registered_joint_keys(&self) -> Vec<JointLoweringKey> {
        self.joints.keys().copied().collect()
    }

    /// List all registered acoustic family keys in canonical order.
    #[must_use]
    pub fn registered_acoustic_families(&self) -> Vec<&AcousticFamilyKey> {
        self.acoustic_families.keys().collect()
    }

    /// List all registered gear-mesh family keys in canonical order.
    #[must_use]
    pub fn registered_gear_meshes(&self) -> Vec<&GearMeshLoweringKey> {
        self.gear_meshes.keys().collect()
    }

    /// List all registered owner group names in registration order.
    #[must_use]
    pub fn registered_group_names(&self) -> Vec<&str> {
        self.groups.iter().map(|g| g.name.as_str()).collect()
    }

    /// Map from canonical lowering slot key (`part:*`, `interface:*`, `joint:*`,
    /// `gear_mesh:*`, `group:*`, `acoustic_family:*`, `builtins:kernel`) to the
    /// validated `Component` type paths registered for that slot.
    #[must_use]
    pub fn declared_components(&self) -> &BTreeMap<String, Vec<String>> {
        &self.declared_components
    }

    /// Render deterministic Markdown reference tables describing every entry
    /// currently registered in this [`LoweringRegistry`], suitable for embedding
    /// directly inside `docs/ASSEMBLY_REFERENCE.md`.
    #[must_use]
    pub fn render_reference_tables_markdown(&self) -> String {
        use core::fmt::Write as _;

        let format_components = |slot: &str| -> String {
            match self.declared_components.get(slot) {
                Some(list) if !list.is_empty() => list
                    .iter()
                    .map(|c| format!("`{c}`"))
                    .collect::<Vec<_>>()
                    .join(", "),
                _ => "_wiring / pure junction (no standalone storage Component)_".to_owned(),
            }
        };

        let mut out = String::new();

        // 1. Registered Parts
        let _ = writeln!(out, "### Registered Parts (`part:<kind>[<domains>]@<rung>`)");
        let _ = writeln!(out);
        let _ = writeln!(out, "| Slot key | Part kind | Physics domains | Fidelity rung | Lowered Component(s) |");
        let _ = writeln!(out, "| --- | --- | --- | --- | --- |");
        for key in self.parts.keys() {
            let slot = format!("part:{key}");
            let domains = key
                .physics
                .iter()
                .map(|d| d.as_str())
                .collect::<Vec<_>>()
                .join(", ");
            let _ = writeln!(
                out,
                "| `{slot}` | `{}` | `{domains}` | `{}` | {} |",
                key.kind.as_str(),
                key.rung.as_str(),
                format_components(&slot),
            );
        }
        let _ = writeln!(out);

        // 2. Registered Interfaces
        let _ = writeln!(out, "### Registered Interfaces (`interface:<kind>:<family>`)");
        let _ = writeln!(out);
        let _ = writeln!(out, "| Slot key | Interface kind | Family | Lowered Component(s) |");
        let _ = writeln!(out, "| --- | --- | --- | --- |");
        for key in self.interfaces.keys() {
            let slot = format!("interface:{key}");
            let _ = writeln!(
                out,
                "| `{slot}` | `{}` | `{}` | {} |",
                key.kind.as_str(),
                key.card_family,
                format_components(&slot),
            );
        }
        let _ = writeln!(out);

        // 3. Registered Joints
        let _ = writeln!(out, "### Registered Joints (`joint:<kind>`)");
        let _ = writeln!(out);
        let _ = writeln!(out, "| Slot key | Joint kind | Lowered Component(s) |");
        let _ = writeln!(out, "| --- | --- | --- |");
        for key in self.joints.keys() {
            let slot = format!("joint:{key}");
            let _ = writeln!(
                out,
                "| `{slot}` | `{key}` | {} |",
                format_components(&slot),
            );
        }
        let _ = writeln!(out);

        // 4. Registered Gear Meshes
        let _ = writeln!(out, "### Registered Gear Meshes (`gear_mesh:<family>`)");
        let _ = writeln!(out);
        let _ = writeln!(out, "| Slot key | Card family | Lowered Component(s) |");
        let _ = writeln!(out, "| --- | --- | --- |");
        for key in self.gear_meshes.keys() {
            let slot = format!("gear_mesh:{}", key.card_family);
            let _ = writeln!(
                out,
                "| `{slot}` | `{}` | {} |",
                key.card_family,
                format_components(&slot),
            );
        }
        let _ = writeln!(out);

        // 5. Registered Multi-Part Owner Groups
        let _ = writeln!(out, "### Registered Multi-Part Owner Groups (`group:<name>`)");
        let _ = writeln!(out);
        let _ = writeln!(out, "| Slot key | Group name | Lowered Component(s) |");
        let _ = writeln!(out, "| --- | --- | --- |");
        let mut group_names: Vec<&str> = self.groups.iter().map(|g| g.name.as_str()).collect();
        group_names.sort_unstable();
        for name in group_names {
            let slot = format!("group:{name}");
            let _ = writeln!(
                out,
                "| `{slot}` | `{name}` | {} |",
                format_components(&slot),
            );
        }
        let _ = writeln!(out);

        // 6. Registered Acoustic Families
        let _ = writeln!(out, "### Registered Acoustic Families (`acoustic_family:<family>`)");
        let _ = writeln!(out);
        let _ = writeln!(out, "| Slot key | Family | Lowered Component(s) |");
        let _ = writeln!(out, "| --- | --- | --- |");
        for key in self.acoustic_families.keys() {
            let slot = format!("acoustic_family:{}", key.0);
            let _ = writeln!(
                out,
                "| `{slot}` | `{}` | {} |",
                key.0,
                format_components(&slot),
            );
        }
        let _ = writeln!(out);

        // 7. Kernel Source & Controller Builtins
        if let Some(builtins) = self.declared_components.get("builtins:kernel") {
            let _ = writeln!(out, "### Kernel Source, Controller & Signal Builtins (`builtins:kernel`)");
            let _ = writeln!(out);
            let _ = writeln!(out, "| Slot key | Lowered Component(s) |");
            let _ = writeln!(out, "| --- | --- |");
            let list = builtins
                .iter()
                .map(|c| format!("`{c}`"))
                .collect::<Vec<_>>()
                .join(", ");
            let _ = writeln!(out, "| `builtins:kernel` | {list} |");
        }

        out
    }

    /// Lower an admitted [`DraftAssembly`] against `cards`:
    ///
    /// 1. Resolve geometry fingerprints and pick each part's fidelity rung.
    /// 2. Dispatch parts, joints, gear meshes, interfaces, and sources onto one
    ///    [`LoweringGraph`].
    /// 3. Finalize shared junctions and run kernel admission (`seal()`).
    /// 4. Hand the sealed [`System`] to the planner (`execution_plan_for_dt` +
    ///    `causalization_audit`).
    /// 5. Assemble and completeness-audit the [`LoweringReceipt`].
    ///
    /// # Errors
    /// Returns a named [`LoweringError`] stating the offending item and missing
    /// constructor, card, source, or admission failure.
    pub fn lower(
        &self,
        draft: &DraftAssembly,
        cards: &CardStore,
    ) -> Result<LoweredSystem, LoweringError> {
        self.lower_with(draft, cards, self.fidelity_policy, self.precision)
    }

    /// Lower an admitted [`DraftAssembly`] against `cards` using explicit
    /// `fidelity_policy` and `precision` overrides without mutating `self`.
    ///
    /// # Errors
    /// Same named refusals as [`Self::lower`].
    #[allow(clippy::too_many_lines)]
    pub fn lower_with(
        &self,
        draft: &DraftAssembly,
        cards: &CardStore,
        fidelity_policy: FidelitySelectionPolicy,
        precision: BlockPrecision,
    ) -> Result<LoweredSystem, LoweringError> {
        self.assemble(
            draft,
            cards,
            fidelity_policy,
            precision,
            &fs_exec::CancelGate::new_clock_free(),
        )
    }

    /// Lower using the caller's cancellation gate for numerical owner setup.
    ///
    /// # Errors
    /// As for [`Self::lower`], including cancellation during initialization.
    pub fn lower_scoped(
        &self,
        draft: &DraftAssembly,
        cards: &CardStore,
        gate: &fs_exec::CancelGate,
    ) -> Result<LoweredSystem, LoweringError> {
        self.assemble(draft, cards, self.fidelity_policy, self.precision, gate)
    }

    /// Resolve selected part inputs without starting the voxel flow solve.
    /// Inspection does not validate connections or produce an executable graph.
    ///
    /// # Errors
    /// Returns part selection, geometry and property query failures.
    pub fn inspect_components(
        &self,
        draft: &DraftAssembly,
        cards: &CardStore,
    ) -> Result<Vec<ComponentLoweringReceipt>, LoweringError> {
        self.prepare_parts(draft, cards, self.fidelity_policy, self.precision, None)
            .map(|parts| parts.component_receipts)
    }

    fn prepare_parts(
        &self,
        draft: &DraftAssembly,
        cards: &CardStore,
        fidelity_policy: FidelitySelectionPolicy,
        precision: BlockPrecision,
        setup_gate: Option<&fs_exec::CancelGate>,
    ) -> Result<PreparedParts, LoweringError> {
        self.verify_registered_oracles()?;
        let input = draft.input();
        let mut graph = LoweringGraph::with_oracle_table(self.oracle_table.clone());
        for name in self.constant_source_bindings.keys() {
            let source = input.sources.iter().find(|source| source.name == *name);
            if !source.is_some_and(|source| matches!(source.history, TimeHistory::Constant(_))) {
                return Err(LoweringError::Invalid {
                    item: format!("source:{name}"),
                    detail: "a live constant source binding must name a declared Constant history"
                        .to_owned(),
                });
            }
        }
        graph.constant_source_bindings = self.constant_source_bindings.clone();
        let mut component_receipts = Vec::with_capacity(input.parts.len());

        // 0. Owner groups, in registration order: each selection lowers
        //    whole into one owner Component, and its items skip the
        //    per-item constructors below.
        let mut group_parts = BTreeMap::new();
        let mut group_interfaces = BTreeMap::new();
        let mut group_sources = BTreeMap::new();
        let beyond = |items: &[usize], count: usize| items.iter().any(|&i| i >= count);
        for group in &self.groups {
            for selection in (group.selector)(draft, cards)? {
                let scope = format!("group:{}", group.name);
                if beyond(&selection.parts, input.parts.len())
                    || beyond(&selection.interfaces, input.interfaces.len())
                    || beyond(&selection.sources, input.sources.len())
                {
                    return Err(LoweringError::Invalid {
                        item: scope,
                        detail: "selection names an item the draft does not have".to_owned(),
                    });
                }
                let ctx = GroupLoweringContext {
                    draft,
                    selection: &selection,
                    cards,
                    selection_policy: self.selection_policy,
                };
                let out = (group.constructor)(&ctx, &mut graph)?;
                if out.parts.len() != selection.parts.len()
                    || out.interfaces.len() != selection.interfaces.len()
                    || out.sources.len() != selection.sources.len()
                {
                    return Err(LoweringError::Invalid {
                        item: scope,
                        detail: "one record per selected item is required".to_owned(),
                    });
                }
                for (&i, part_out) in selection.parts.iter().zip(out.parts) {
                    let item = || format!("part:{}", input.parts[i].name);
                    claim(&mut group_parts, i, &group.name, item, part_out)?;
                }
                for (&i, iface_out) in selection.interfaces.iter().zip(out.interfaces) {
                    let item = || format!("interface:{}", input.interfaces[i].name);
                    claim(&mut group_interfaces, i, &group.name, item, iface_out)?;
                }
                for (&i, receipt) in selection.sources.iter().zip(out.sources) {
                    let item = || format!("source:{}", input.sources[i].name);
                    claim(&mut group_sources, i, &group.name, item, receipt)?;
                }
            }
        }

        // 1. Lower parts.
        for (index, part) in input.parts.iter().enumerate() {
            if let Some((group, out)) = group_parts.remove(&index) {
                let chosen_fidelity =
                    part.fidelity
                        .rungs
                        .first()
                        .cloned()
                        .ok_or_else(|| LoweringError::Invalid {
                            item: format!("part:{}", part.name),
                            detail: "part declares no fidelity rung".to_owned(),
                        })?;
                component_receipts.push(ComponentLoweringReceipt {
                    part_name: part.name.clone(),
                    entity: part.entity,
                    part_kind: part.kind,
                    physics: part.physics.clone(),
                    geometry_fingerprint: resolve_geometry_fingerprint(&part.geometry),
                    chosen_fidelity,
                    fidelity_rationale: format!("lowered whole by owner group '{group}'"),
                    created_nodes: out.created_nodes,
                    property_receipts: out.property_receipts,
                    parameter_sources: out.parameter_sources,
                });
                continue;
            }
            let (chosen_rung, rationale, ctor) =
                self.select_part_constructor(part, fidelity_policy)?;
            let geometry_fingerprint = resolve_geometry_fingerprint(&part.geometry);
            let ctx = PartLoweringContext {
                setup_gate,
                draft,
                part,
                chosen_rung,
                geometry_fingerprint,
                cards,
                selection_policy: self.selection_policy,
                precision,
            };
            let out = ctor(&ctx, &mut graph)?;
            component_receipts.push(ComponentLoweringReceipt {
                part_name: part.name.clone(),
                entity: part.entity,
                part_kind: part.kind,
                physics: part.physics.clone(),
                geometry_fingerprint,
                chosen_fidelity: chosen_rung.clone(),
                fidelity_rationale: rationale,
                created_nodes: out.created_nodes,
                property_receipts: out.property_receipts,
                parameter_sources: out.parameter_sources,
            });
        }

        Ok(PreparedParts {
            graph,
            component_receipts,
            group_interfaces,
            group_sources,
        })
    }

    #[allow(clippy::too_many_lines)]
    fn assemble(
        &self,
        draft: &DraftAssembly,
        cards: &CardStore,
        fidelity_policy: FidelitySelectionPolicy,
        precision: BlockPrecision,
        gate: &fs_exec::CancelGate,
    ) -> Result<LoweredSystem, LoweringError> {
        let PreparedParts {
            mut graph,
            component_receipts,
            mut group_interfaces,
            mut group_sources,
        } = self.prepare_parts(draft, cards, fidelity_policy, precision, Some(gate))?;
        let input = draft.input();
        let mut joint_receipts = Vec::with_capacity(input.joints.len());
        let mut gear_mesh_receipts = Vec::with_capacity(input.gear_meshes.len());
        let mut interface_receipts = Vec::with_capacity(input.interfaces.len());
        let mut source_receipts = Vec::with_capacity(input.sources.len());

        // 2. Lower kinematic joints.
        for (index, joint) in input.joints.iter().enumerate() {
            if let Some(out) = graph.consumed_joints.remove(&index) {
                joint_receipts.push(JointLoweringReceipt {
                    joint_name: joint.name.clone(),
                    kind: joint.kind,
                    parent: joint.parent,
                    child: joint.child,
                    created_nodes: out.created_nodes,
                    parameter_sources: out.parameter_sources,
                });
                continue;
            }
            let key = JointLoweringKey(joint.kind);
            let ctor =
                self.joints
                    .get(&key)
                    .ok_or_else(|| LoweringError::MissingJointConstructor {
                        joint: joint.name.clone(),
                        kind: joint.kind,
                    })?;
            let ctx = JointLoweringContext {
                draft,
                joint,
                cards,
            };
            let out = ctor(&ctx, &mut graph)?;
            joint_receipts.push(JointLoweringReceipt {
                joint_name: joint.name.clone(),
                kind: joint.kind,
                parent: joint.parent,
                child: joint.child,
                created_nodes: out.created_nodes,
                parameter_sources: out.parameter_sources,
            });
        }

        // 3. Lower gear meshes.
        for mesh in &input.gear_meshes {
            let (card_entry, card_family) = match mesh.mesh_card {
                Some(mc) => {
                    let entry = cards.interface(&mc).ok_or_else(|| LoweringError::MissingCard {
                        item: format!("gear_mesh:{}", mesh.name),
                        card_kind: "interface",
                        card_hash: mc,
                    })?;
                    (Some(entry), entry.family.clone())
                }
                None => (None, "involute-gear-mesh".to_owned()),
            };
            let key = GearMeshLoweringKey::new(card_family.clone());
            let ctor = self.gear_meshes.get(&key).ok_or_else(|| {
                LoweringError::MissingGearMeshConstructor {
                    mesh: mesh.name.clone(),
                    card_family: card_family.clone(),
                }
            })?;
            let ctx = GearMeshLoweringContext {
                draft,
                mesh,
                card: card_entry,
                cards,
                selection_policy: self.selection_policy,
            };
            let out = ctor(&ctx, &mut graph)?;
            gear_mesh_receipts.push(GearMeshLoweringReceipt {
                mesh_name: mesh.name.clone(),
                driver: mesh.driver,
                driven: mesh.driven,
                mesh_card: mesh.mesh_card,
                card_family,
                ratio: out.ratio,
                geometry_checks_passed: out.geometry_checks_passed,
                card_geometry_status: out.card_geometry_status,
                warnings: out.warnings,
                created_nodes: out.created_nodes,
                property_receipts: out.property_receipts,
                parameter_sources: out.parameter_sources,
            });
        }

        // 4. Lower card-bound interfaces.
        for (index, iface) in input.interfaces.iter().enumerate() {
            let kind_tag = InterfaceKindTag::from(&iface.kind);
            let scope = format!("interface:{}", iface.name);
            let (card_hash, card_family, resolved_card, third_body_card) =
                match &iface.kind {
                    DraftInterfaceKind::PowerPort { schema } => {
                        let card = cards.power_port_schema(schema).ok_or_else(|| {
                            LoweringError::MissingCard {
                                item: scope.clone(),
                                card_kind: "power_port_schema",
                                card_hash: *schema,
                            }
                        })?;
                        (
                            Some(*schema),
                            card.family.clone(),
                            ResolvedInterfaceCard::PowerPort(card),
                            None,
                        )
                    }
                    DraftInterfaceKind::MechanicalContact {
                        law_card,
                        third_body,
                        ..
                    }
                    | DraftInterfaceKind::ThermalContact {
                        law_card,
                        third_body,
                        ..
                    }
                    | DraftInterfaceKind::ElectricalContact {
                        law_card,
                        third_body,
                        ..
                    } => {
                        let entry = cards.interface(law_card).ok_or_else(|| {
                            LoweringError::MissingCard {
                                item: scope.clone(),
                                card_kind: "interface",
                                card_hash: *law_card,
                            }
                        })?;
                        (
                            Some(*law_card),
                            entry.family.clone(),
                            ResolvedInterfaceCard::System(entry),
                            third_body.as_ref().map(|tb| tb.material_card),
                        )
                    }
                    DraftInterfaceKind::Glue { law_card } => {
                        let entry = cards.interface(law_card).ok_or_else(|| {
                            LoweringError::MissingCard {
                                item: scope.clone(),
                                card_kind: "interface",
                                card_hash: *law_card,
                            }
                        })?;
                        (
                            Some(*law_card),
                            entry.family.clone(),
                            ResolvedInterfaceCard::System(entry),
                            None,
                        )
                    }
                    DraftInterfaceKind::HeatRoute { .. } => (
                        None,
                        HEAT_ROUTE_FAMILY.to_owned(),
                        ResolvedInterfaceCard::None,
                        None,
                    ),
                    DraftInterfaceKind::ShearFilm { third_body, state } => (
                        None,
                        if is_journal_bearing_shear_film(state) {
                            JOURNAL_BEARING_FAMILY.to_owned()
                        } else {
                            SHEAR_FILM_FAMILY.to_owned()
                        },
                        ResolvedInterfaceCard::None,
                        Some(third_body.material_card),
                    ),
                    // A rope is the body between its sides: its card is the third body's.
                    DraftInterfaceKind::Rope { rope, .. } => (
                        None,
                        ROPE_FAMILY.to_owned(),
                        ResolvedInterfaceCard::None,
                        Some(rope.card),
                    ),
                    DraftInterfaceKind::TemperatureSource => (
                        None,
                        TEMPERATURE_SOURCE_FAMILY.to_owned(),
                        ResolvedInterfaceCard::None,
                        None,
                    ),
                    DraftInterfaceKind::Latch => (
                        None,
                        LATCH_FAMILY.to_owned(),
                        ResolvedInterfaceCard::None,
                        None,
                    ),
                    DraftInterfaceKind::PistonFace { .. }
                    | DraftInterfaceKind::HertzContact { .. }
                    | DraftInterfaceKind::NormalLoad => {
                        let fam = match &iface.kind {
                            DraftInterfaceKind::PistonFace { .. } => PISTON_FACE_FAMILY,
                            DraftInterfaceKind::HertzContact { .. } => HERTZ_CONTACT_FAMILY,
                            _ => NORMAL_LOAD_FAMILY,
                        };
                        (None, fam.to_owned(), ResolvedInterfaceCard::None, None)
                    }
                };
            let key = InterfaceLoweringKey::new(kind_tag, card_family.clone());
            let ctor = self.interfaces.get(&key).ok_or_else(|| {
                LoweringError::MissingInterfaceConstructor {
                    interface: iface.name.clone(),
                    kind: kind_tag,
                    card_family: card_family.clone(),
                }
            });
            let ctx = InterfaceLoweringContext {
                draft,
                interface: iface,
                card_hash,
                card: resolved_card,
                cards,
                selection_policy: self.selection_policy,
            };
            let out = match group_interfaces.remove(&index) {
                Some((_, out)) => out,
                None => (ctor?)(&ctx, &mut graph)?,
            };
            interface_receipts.push(InterfaceLoweringReceipt {
                interface_name: iface.name.clone(),
                entity: iface.entity,
                kind: kind_tag,
                card_hash,
                card_family,
                third_body_card,
                created_nodes: out.created_nodes,
                property_receipts: out.property_receipts,
                parameter_sources: out.parameter_sources,
            });
        }

        // 5. Lower declared external sources.
        for (index, src) in input.sources.iter().enumerate() {
            if let Some((_, rec)) = group_sources.remove(&index) {
                source_receipts.push(rec);
                continue;
            }
            if let Some(rec) = graph.consumed_sources.remove(&index) {
                source_receipts.push(rec);
                continue;
            }
            let boundary_backed = self.boundary_backed_sources.contains(&src.name);
            let rec = lower_source(src, &input.catalog, &mut graph, boundary_backed)?;
            source_receipts.push(rec);
        }
        // 5b. Lower declared controllers onto held sampled laws and commanded
        //     sources; their receipt rows join the sources'.
        for ctrl in &input.controllers {
            source_receipts.push(control::lower_controller(ctrl, &input.catalog, &mut graph)?);
        }

        if let Some(name) = graph.constant_source_bindings.keys().next() {
            return Err(LoweringError::Invalid {
                item: format!("source:{name}"),
                detail: "the selected owner does not support this live constant source binding"
                    .to_owned(),
            });
        }

        // 6. Seal graph (runs unit, port-pairing, and power-closure admission)
        //    and hand to the structural planner.
        let ambient_temp_k = input.environment.base.ambient_temperature.value;
        let SealedLoweringGraph {
            mut system,
            node_map,
            entity_nodes,
            entity_ports: part_ports,
            observers,
            probe_observers,
            #[cfg(feature = "plate-slices")]
            radiating_surfaces,
        } = graph.finalize_and_seal(ambient_temp_k)?;
        system.set_all_block_precisions(precision);
        let probe_dt = match input.time_plan.step_policy {
            StepPolicy::Fixed { dt } => dt.value,
            StepPolicy::Adaptive { dt_initial, .. } => dt_initial.value,
        };
        let plan = system.execution_plan_for_dt(probe_dt);
        let causalization_audit = system.causalization_audit();
        #[cfg(feature = "plate-slices")]
        let acoustic_members = {
            let mut m = Vec::new();
            crate::acoustic::lower_microphone_receipts(input, &radiating_surfaces, &mut m)?;
            m
        };
        #[cfg(not(feature = "plate-slices"))]
        let acoustic_members = {
            if let Some(p) = input.probes.iter().find(|p| {
                matches!(
                    p.kind,
                    fs_scenario::assembly::draft::ProbeKind::Microphone { .. }
                )
            }) {
                return Err(LoweringError::Invalid {
                    item: format!("probe:{}", p.name),
                    detail: "microphone lowering requires feature plate-slices".to_owned(),
                });
            }
            Vec::new()
        };

        // 7. Assemble and audit receipt completeness.
        let mut receipt = LoweringReceipt {
            schema: LOWERING_RECEIPT_SCHEMA,
            assembly_name: input.name.clone(),
            assembly_hash: draft.content_hash(),
            scenario_ir_hash: draft.scenario_ir_hash(),
            plan_hash: ContentHash(plan.plan_hash),
            receipt_hash: ContentHash([0_u8; 32]),
            components: component_receipts,
            interfaces: interface_receipts,
            joints: joint_receipts,
            gear_meshes: gear_mesh_receipts,
            sources: source_receipts,
            acoustic_members,
        };
        receipt.verify_completeness()?;
        receipt.finalize_hash();

        Ok(LoweredSystem {
            system,
            plan,
            causalization_audit,
            receipt,
            node_map,
            entity_nodes,
            part_ports,
            observers,
            probe_observers,
            #[cfg(feature = "plate-slices")]
            radiating_surfaces,
        })
    }

    /// Lower a typed [`fs_scenario::AcousticAssembly`] directly through the
    /// registered acoustic family constructors by translating it via
    /// [`AcousticAssemblySpec::from_acoustic_assembly_with_duct_modes`].
    pub fn lower_acoustic_assembly(
        &self,
        name: impl Into<String>,
        assembly: &fs_scenario::AcousticAssembly,
        duct_mode_count: Option<usize>,
        cards: &CardStore,
    ) -> Result<LoweredSystem, LoweringError> {
        let spec = AcousticAssemblySpec::from_acoustic_assembly_with_duct_modes(
            name,
            assembly,
            duct_mode_count,
        )?;
        self.lower_acoustic_spec(&spec, cards)
    }

    /// Lower an [`AcousticAssemblySpec`] family by family through the
    /// registered [`AcousticFamilyConstructor`] entries (Do 5).
    ///
    /// # Errors
    /// Refuses missing acoustic family constructors, invalid sample rate,
    /// incomplete parameter provenance, or kernel admission errors.
    pub fn lower_acoustic_spec(
        &self,
        spec: &AcousticAssemblySpec,
        cards: &CardStore,
    ) -> Result<LoweredSystem, LoweringError> {
        self.lower_acoustic_spec_with_sources(spec, cards, |_, _| Ok(Vec::new()))
    }

    /// Lower acoustic members, attach external sources, then seal one system.
    ///
    /// The callback receives the members' primary coupling ports and the same
    /// lowering graph used by their constructors. Sources therefore join the
    /// existing power junctions and retain ordinary kernel work accounting.
    /// Return a receipt for every attached source, recording its target and
    /// numeric parameters. Nonempty source receipts enter the assembly identity;
    /// an empty callback preserves [`Self::lower_acoustic_spec`] hashes.
    ///
    /// A modal owner's unconnected primary port defaults to zero effort only
    /// after this callback. Physical ground boundaries remain fixed. Conflicting
    /// connections, including a second junction on an occupied cavity port,
    /// refuse during sealing rather than replacing the existing connection.
    ///
    /// # Errors
    /// Propagates callback, parameter-provenance and kernel admission refusals,
    /// in addition to the errors of [`Self::lower_acoustic_spec`].
    pub fn lower_acoustic_spec_with_sources<F>(
        &self,
        spec: &AcousticAssemblySpec,
        cards: &CardStore,
        attach_sources: F,
    ) -> Result<LoweredSystem, LoweringError>
    where
        F: FnOnce(
            &mut LoweringGraph,
            &BTreeMap<String, PortRef>,
        ) -> Result<Vec<SourceLoweringReceipt>, LoweringError>,
    {
        if spec.name.trim().is_empty() {
            return Err(LoweringError::Invalid {
                item: "acoustic_spec".to_owned(),
                detail: "assembly name must be non-empty".to_owned(),
            });
        }
        if spec.sample_rate_hz == 0 {
            return Err(LoweringError::Invalid {
                item: format!("acoustic_spec:{}", spec.name),
                detail: "sample_rate_hz must be positive".to_owned(),
            });
        }
        if spec.members.is_empty() {
            return Err(LoweringError::Invalid {
                item: format!("acoustic_spec:{}", spec.name),
                detail: "acoustic spec requires at least one member".to_owned(),
            });
        }
        self.verify_registered_oracles()?;
        let mut graph = LoweringGraph::with_oracle_table(self.oracle_table.clone());
        let mut member_ports = BTreeMap::new();
        let mut acoustic_receipts = Vec::with_capacity(spec.members.len());

        for member in &spec.members {
            let key = AcousticFamilyKey::new(member.family.clone());
            let ctor = self.acoustic_families.get(&key).ok_or_else(|| {
                LoweringError::MissingAcousticFamilyConstructor {
                    member: member.name.clone(),
                    family: member.family.clone(),
                }
            })?;
            let ctx = AcousticFamilyContext {
                spec,
                member,
                cards,
                selection_policy: self.selection_policy,
                member_ports: &member_ports,
            };
            let out = ctor(&ctx, &mut graph)?;
            if let Some(port) = out.exposed_port {
                member_ports.insert(member.name.clone(), port);
            }
            acoustic_receipts.push(AcousticMemberLoweringReceipt {
                member_name: member.name.clone(),
                family: member.family.clone(),
                created_nodes: out.created_nodes,
                property_receipts: out.property_receipts,
                parameter_sources: out.parameter_sources,
            });
        }

        let source_receipts = attach_sources(&mut graph, &member_ports)?;

        let SealedLoweringGraph {
            system,
            node_map,
            entity_nodes,
            entity_ports: part_ports,
            observers,
            probe_observers,
            #[cfg(feature = "plate-slices")]
            radiating_surfaces,
        } = graph.finalize_and_seal(spec.ambient_temperature_k)?;
        let dt_s = 1.0 / f64::from(spec.sample_rate_hz);
        let plan = system.execution_plan_for_dt(dt_s);
        let causalization_audit = system.causalization_audit();

        let assembly_hash = if source_receipts.is_empty() {
            hash_domain(
                "org.frankensim.fs-system.lowering.acoustic-spec.v1",
                format!("{spec:?}").as_bytes(),
            )
        } else {
            hash_domain(
                "org.frankensim.fs-system.lowering.acoustic-spec-sources.v1",
                format!("{spec:?}\n{source_receipts:?}").as_bytes(),
            )
        };
        let mut receipt = LoweringReceipt {
            schema: LOWERING_RECEIPT_SCHEMA,
            assembly_name: spec.name.clone(),
            assembly_hash,
            scenario_ir_hash: assembly_hash,
            plan_hash: ContentHash(plan.plan_hash),
            receipt_hash: ContentHash([0_u8; 32]),
            components: Vec::new(),
            interfaces: Vec::new(),
            joints: Vec::new(),
            gear_meshes: Vec::new(),
            sources: source_receipts,
            acoustic_members: acoustic_receipts,
        };
        receipt.verify_completeness()?;
        receipt.finalize_hash();

        Ok(LoweredSystem {
            system,
            plan,
            causalization_audit,
            receipt,
            node_map,
            entity_nodes,
            part_ports,
            observers,
            probe_observers,
            #[cfg(feature = "plate-slices")]
            radiating_surfaces,
        })
    }

    fn select_part_constructor<'a>(
        &'a self,
        part: &'a DraftPartDecl,
        policy: FidelitySelectionPolicy,
    ) -> Result<(&'a FidelityRung, String, &'a PartConstructor), LoweringError> {
        let mut tried = Vec::with_capacity(part.fidelity.rungs.len());
        let mut matches: Vec<(
            usize,
            &'a FidelityRung,
            FidelityRungKind,
            &'a PartConstructor,
        )> = Vec::new();
        for (idx, rung) in part.fidelity.rungs.iter().enumerate() {
            let rung_kind = FidelityRungKind::from(rung);
            tried.push(rung_kind);
            let key = PartLoweringKey {
                kind: part.kind,
                physics: part.physics.clone(),
                rung: rung_kind,
            };
            if let Some(ctor) = self.parts.get(&key) {
                matches.push((idx, rung, rung_kind, ctor));
            }
        }
        let chosen = match policy {
            FidelitySelectionPolicy::FirstRegistered => matches.first().copied(),
            FidelitySelectionPolicy::HighestRegistered => matches
                .iter()
                .max_by_key(|(_, rung, _, _)| rung_complexity_key(rung))
                .copied(),
            FidelitySelectionPolicy::LowestRegistered => matches
                .iter()
                .min_by_key(|(_, rung, _, _)| rung_complexity_key(rung))
                .copied(),
            FidelitySelectionPolicy::LadderIndex(idx) => matches
                .get(idx.min(matches.len().saturating_sub(1)))
                .copied(),
        };
        let Some((chosen_idx, chosen_rung, chosen_kind, ctor)) = chosen else {
            return Err(LoweringError::MissingPartConstructor {
                part: part.name.clone(),
                kind: part.kind,
                physics: part.physics.clone(),
                tried_rungs: tried,
            });
        };
        let ladder: Vec<&'static str> = tried.iter().map(|r| r.as_str()).collect();
        let rationale = format!(
            "selected ladder[{chosen_idx}] ({chosen_kind}) via {} from [{}]; relative_tol={:.3e}",
            policy.as_str(),
            ladder.join(", "),
            part.fidelity.error_budget.relative_tol
        );
        Ok((chosen_rung, rationale, ctor))
    }
}

