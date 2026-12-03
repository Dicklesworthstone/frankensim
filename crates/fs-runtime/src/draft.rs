//! Lowering `.fsim` sources and admitted [`DraftAssembly`] graphs with
//! lock-free interactive inputs into [`AssemblyRuntime`].

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use std::sync::atomic::AtomicU64;

use fs_fsim::{PackCatalog, admit_assembly_source, dims_to_unit};
use fs_matdb::Provenance;
use fs_ports::PortKind;
use fs_qty::Dims;
use fs_scenario::assembly::draft::{
    DraftAssembly, DraftAssemblyInput, DraftInterfaceDecl, DraftInterfaceKind, DraftPartKind,
    SourceTarget, TimeHistory,
};
use fs_scenario::{EntityDeclaration, InterfacePair, Scenario};
use fs_system::lowering::PowerPortSchemaCard;
use fs_system::{CardStore, LoweringRegistry};

use crate::descriptor::{InputDescriptor, RuntimeRefusal};
use crate::live_source::{
    LiveInputSpec, RUNTIME_INPUT_FAMILY, RegisteredInput, register_runtime_inputs,
};
use crate::probes::{from_lowered, load_err};
use crate::runtime::{AssemblyRuntime, RuntimeConfig};

/// Shared registry matching `fs-cli`: kernel defaults plus owner groups
/// (`mbd`, `thermal`, `gas`, `contact`, `loss-routes`).
fn lowering_registry(config: RuntimeConfig) -> LoweringRegistry {
    let mut reg = LoweringRegistry::with_kernel_defaults()
        .with_precision(config.precision)
        .with_fidelity_policy(config.fidelity_policy);
    fs_system::lowering::owners::register_owner_defaults(&mut reg);
    reg
}

impl AssemblyRuntime {
    /// Parse and admit a `.fsim` source with canonical `fs-matdb` card packs
    /// (`FSMCDPK\0` / `FSINTPK\0`), then lower into a runtime honoring the
    /// assembly's declared `(precision ...)` clause.
    pub fn load(
        fsim_source: &[u8],
        packs: &[&[u8]],
        seed_override: Option<u64>,
    ) -> Result<Self, RuntimeRefusal> {
        let cat = PackCatalog::from_raw_bytes(packs).map_err(|r| load_err(r.code, r.what))?;
        let adm = admit_assembly_source(fsim_source, &cat).map_err(|r| load_err(r.code, r.what))?;
        let seed = seed_override.unwrap_or(adm.seed);
        let config = RuntimeConfig {
            precision: adm.precision,
            ..RuntimeConfig::default()
        };
        Self::from_draft_with_config(&adm.draft, &adm.card_store, seed, config)
    }

    /// Parse and admit a `.fsim` source with canonical `fs-matdb` card packs
    /// and lower under an explicit [`RuntimeConfig`] (stated precision and
    /// fidelity-ladder rung policy).
    pub fn load_with_config(
        fsim_source: &[u8],
        packs: &[&[u8]],
        seed_override: Option<u64>,
        config: RuntimeConfig,
    ) -> Result<Self, RuntimeRefusal> {
        let cat = PackCatalog::from_raw_bytes(packs).map_err(|r| load_err(r.code, r.what))?;
        let adm = admit_assembly_source(fsim_source, &cat).map_err(|r| load_err(r.code, r.what))?;
        let seed = seed_override.unwrap_or(adm.seed);
        Self::from_draft_with_config(&adm.draft, &adm.card_store, seed, config)
    }

    /// Lower an admitted [`DraftAssembly`] through the shared kernel + owner
    /// registry, promoting constant power `SourceDecl` entries (matching a
    /// physical power domain; dimensionless `[0; 6]` constants stay static) on
    /// non-driven parts into live interactive inputs.
    ///
    /// When live inputs are promoted, the draft is re-admitted under the
    /// world-frame `Scenario::new(&name, seed, environment.base)` (matching
    /// `fs-fsim::admit_assembly_source`); `DraftAssembly::admit` uses
    /// `Scenario` only for non-world frame lookup and `scenario_ir_hash`, so
    /// custom non-world frames refuse at re-admission (`admit-refused`).
    pub fn from_draft(
        draft: &DraftAssembly,
        cards: &CardStore,
        seed: u64,
    ) -> Result<Self, RuntimeRefusal> {
        Self::from_draft_inputs_with_config(draft, cards, &[], seed, RuntimeConfig::default())
    }

    /// Lower an admitted [`DraftAssembly`] under an explicit [`RuntimeConfig`].
    pub fn from_draft_with_config(
        draft: &DraftAssembly,
        cards: &CardStore,
        seed: u64,
        config: RuntimeConfig,
    ) -> Result<Self, RuntimeRefusal> {
        Self::from_draft_inputs_with_config(draft, cards, &[], seed, config)
    }

    /// Lower an admitted [`DraftAssembly`] through the shared kernel + owner
    /// registry, promoting constant power `SourceDecl` entries on non-driven
    /// parts alongside explicit `live_inputs`. See [`Self::from_draft`] for
    /// world-frame re-admission semantics.
    pub fn from_draft_inputs(
        draft: &DraftAssembly,
        cards: &CardStore,
        live_inputs: &[LiveInputSpec],
        seed: u64,
    ) -> Result<Self, RuntimeRefusal> {
        Self::from_draft_inputs_with_config(
            draft,
            cards,
            live_inputs,
            seed,
            RuntimeConfig::default(),
        )
    }

    /// Lower an admitted [`DraftAssembly`] with explicit `live_inputs` and an
    /// explicit [`RuntimeConfig`] (precision and fidelity-ladder rung policy).
    pub fn from_draft_inputs_with_config(
        draft: &DraftAssembly,
        cards: &CardStore,
        live_inputs: &[LiveInputSpec],
        seed: u64,
        config: RuntimeConfig,
    ) -> Result<Self, RuntimeRefusal> {
        let mut reg = lowering_registry(config);
        let (draft, cards, descs, cells) =
            attach_live_inputs(draft, cards, live_inputs, &mut reg, seed)?;
        let lowered = reg
            .lower(&draft, &cards)
            .map_err(|e| load_err("lowering-refused", e.to_string()))?;
        from_lowered(&draft, lowered, descs, cells, seed)
    }
}

fn infer_port_kind(dims: Dims) -> Option<PortKind> {
    use PortKind as P;
    match dims.0 {
        [1, 1, -2, 0, 0, 0] | [1, 0, -1, 0, 0, 0] => Some(P::MechanicalForceVelocity),
        [2, 1, -2, 0, 0, 0] | [0, 0, -1, 0, 0, 0] => Some(P::RotationalTorqueAngularVelocity),
        [2, 1, -3, 0, -1, 0] | [0, 0, 0, 0, 1, 0] => Some(P::ElectricalVoltageCurrent),
        [-1, 1, -2, 0, 0, 0] | [3, 0, -1, 0, 0, 0] => Some(P::FluidPressureFlux),
        _ => None,
    }
}

fn collect_live_specs(inp: &mut DraftAssemblyInput, extra: &[LiveInputSpec]) -> Vec<LiveInputSpec> {
    let (mut specs, mut kept) = (Vec::new(), Vec::with_capacity(inp.sources.len()));
    for src in inp.sources.drain(..) {
        let promoted = match (&src.target, &src.history) {
            (SourceTarget::Port { entity, port }, TimeHistory::Constant(q)) => {
                let part = inp.parts.iter().find(|p| p.entity == *entity);
                part.is_some_and(|p| p.kind != DraftPartKind::DrivenBody)
                    .then(|| infer_port_kind(q.dims))
                    .flatten()
                    .map(|domain| LiveInputSpec {
                        name: src.name.clone(),
                        target: *entity,
                        target_name: part.map_or_else(|| entity.token(), |p| p.name.clone()),
                        port: port.clone(),
                        domain,
                        dims: q.dims,
                        default_value: q.value,
                    })
            }
            _ => None,
        };
        if let Some(s) = promoted {
            specs.push(s);
        } else {
            kept.push(src);
        }
    }
    inp.sources = kept;
    specs.extend_from_slice(extra);
    specs
}

fn declare_input_interface(
    inp: &mut DraftAssemblyInput,
    cards: &mut CardStore,
    spec: &LiveInputSpec,
) -> Result<String, RuntimeRefusal> {
    let bad = |e: &dyn core::fmt::Display| load_err("invalid-input", e.to_string());
    let card = PowerPortSchemaCard {
        family: RUNTIME_INPUT_FAMILY.to_owned(),
        schema_name: spec.name.clone(),
        domain: spec.domain,
        description: spec.port.clone(),
        provenance: Provenance {
            source: "fs-runtime interactive boundary".to_owned(),
            license: "workspace-internal".to_owned(),
            artifact: None,
        },
    };
    let schema = cards.insert_power_port_schema(card).map_err(|e| bad(&e))?;
    let dname = format!("runtime_input:{}", spec.name);
    let mut decl = |d| inp.catalog.declare(d).map_err(|e| bad(&e));
    let sa = decl(EntityDeclaration::surface(
        spec.target,
        &format!("{dname}:ref"),
    ))?;
    let sb = decl(EntityDeclaration::surface(
        spec.target,
        &format!("{dname}:port"),
    ))?;
    let eid = decl(EntityDeclaration::interface(
        inp.root,
        &dname,
        InterfacePair::ordered(sa, sb),
    ))?;
    inp.interfaces.push(DraftInterfaceDecl {
        name: dname.clone(),
        entity: eid,
        feature_a: sa,
        feature_b: sb,
        kind: DraftInterfaceKind::PowerPort { schema },
    });
    Ok(dname)
}

type Attached = (
    DraftAssembly,
    CardStore,
    Vec<InputDescriptor>,
    Vec<Arc<AtomicU64>>,
);

fn attach_live_inputs(
    draft: &DraftAssembly,
    cards: &CardStore,
    extra: &[LiveInputSpec],
    reg: &mut LoweringRegistry,
    seed: u64,
) -> Result<Attached, RuntimeRefusal> {
    let mut input = draft.input().clone();
    let specs = collect_live_specs(&mut input, extra);
    if specs.is_empty() {
        return Ok((draft.clone(), cards.clone(), Vec::new(), Vec::new()));
    }
    let (mut cards_out, mut seen, mut by_name) = (cards.clone(), BTreeSet::new(), BTreeMap::new());
    let (mut descs, mut cells) = (Vec::new(), Vec::new());
    for (index, spec) in specs.iter().enumerate() {
        if spec.name.trim().is_empty()
            || !seen.insert(spec.name.clone())
            || !spec.default_value.is_finite()
        {
            return Err(load_err("invalid-input", format!("bad `{}`", spec.name)));
        }
        let dname = declare_input_interface(&mut input, &mut cards_out, spec)?;
        let cell = Arc::new(AtomicU64::new(spec.default_value.to_bits()));
        descs.push(InputDescriptor {
            index,
            name: spec.name.clone(),
            target: spec.target_name.clone(),
            port: spec.port.clone(),
            unit: dims_to_unit(spec.dims).unwrap_or("SI").to_owned(),
            dims: spec.dims.0,
            width: 1,
            default_value: spec.default_value,
        });
        by_name.insert(
            dname,
            RegisteredInput {
                port: spec.port.clone(),
                dims: spec.dims,
                default_value: spec.default_value,
                cell: Arc::clone(&cell),
            },
        );
        cells.push(cell);
    }
    let scen = Scenario::new(&input.name, seed, input.environment.base.clone());
    let adm =
        DraftAssembly::admit(input, &scen).map_err(|e| load_err("admit-refused", e.to_string()))?;
    register_runtime_inputs(reg, Arc::new(by_name));
    Ok((adm, cards_out, descs, cells))
}

#[cfg(test)]
mod tests {
    use fs_qty::QtyAny;

    use super::*;

    #[test]
    fn dimensionless_constant_source_stays_static() {
        assert_eq!(infer_port_kind(Dims::NONE), None);
        let fsim = include_bytes!("../../../examples/assemblies/forced_oscillator.fsim");
        let pack = include_bytes!(
            "../../../examples/assemblies/packs/steel-music-wire-heptonstall-ligo-p1400229.fsmcdpk"
        );
        let cat = PackCatalog::from_raw_bytes(&[pack]).unwrap();
        let adm = admit_assembly_source(fsim, &cat).unwrap();
        let mut inp = adm.draft.input().clone();
        inp.sources[0].history = TimeHistory::Constant(QtyAny::dimensionless(1.0));
        let specs = collect_live_specs(&mut inp, &[]);
        assert!(specs.is_empty());
        assert_eq!(inp.sources.len(), 1);
    }
}
