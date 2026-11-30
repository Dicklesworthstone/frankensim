//! G0/G3 tests for KM6.1a: canonical kitchen/refrigerant stream bases,
//! semantic multi-basis `PortLayout`, enthalpy-datum mismatch refusal, and
//! elementally audited reactive `carried_production`.

#![allow(clippy::float_cmp)]

use fs_alloc::{ArenaConfig, ArenaPool};
use fs_exec::{Budget, CancelGate, Cancelled, Cx, ExecMode, StreamKey};
use fs_ports::StableId;
use fs_ports::component::conformance::{Case, check_component};
use fs_ports::component::{
    Class, Component, ContractViolation, ENTHALPY_REF_IIR_273K, ENTHALPY_REF_JANAF_298K_FORMATION,
    ElementalMatrix, MolarMass, PortLayout, PortRole, PortSpec, Proposal, Receipt,
    RefrigerantSpecies, SpeciesId, StreamBasis, StreamQuantity, audit_carried_reactions,
    audit_carried_step, audit_carried_step_with_production, audit_mass_step, audit_step,
    kitchen_gas_v1, kitchen_liquid_v1, refrigerant_v1,
};
use fs_qty::chemistry::ElementId;
use fs_qty::{Dims, Mass};

fn with_cx(f: impl FnOnce(&Cx<'_>)) {
    let gate = CancelGate::new_clock_free();
    let pool = ArenaPool::new(ArenaConfig::default());
    pool.scope(|arena| {
        f(&Cx::new(
            &gate,
            arena,
            StreamKey {
                seed: 61,
                kernel_id: 1,
                tile: 0,
                iteration: 0,
            },
            Budget::INFINITE,
            ExecMode::Deterministic,
        ))
    });
}

fn sp(name: &str) -> SpeciesId {
    SpeciesId::new(name).expect("valid species")
}

fn sq(name: &str) -> StreamQuantity {
    StreamQuantity::SpeciesMass(sp(name))
}

fn el(name: &str) -> ElementId {
    ElementId::new(name).expect("valid element")
}

#[test]
fn canonical_stream_bases_publish_expected_datums_and_species() {
    let gas = kitchen_gas_v1().expect("kitchen_gas_v1");
    assert_eq!(gas.medium().as_str(), "kitchen-gas-v1");
    assert_eq!(
        gas.enthalpy_reference().as_str(),
        ENTHALPY_REF_JANAF_298K_FORMATION
    );
    assert_eq!(
        gas.quantities(),
        &[
            sq("H2O"),
            sq("C2H5OH"),
            sq("CO2"),
            sq("O2"),
            sq("N2"),
            sq("CH4"),
            sq("C3H8"),
            sq("CO"),
            sq("grease_vapor"),
        ]
    );

    let liquid = kitchen_liquid_v1().expect("kitchen_liquid_v1");
    assert_eq!(liquid.medium().as_str(), "kitchen-liquid-v1");
    assert_eq!(
        liquid.enthalpy_reference().as_str(),
        ENTHALPY_REF_JANAF_298K_FORMATION
    );
    assert_eq!(
        liquid.quantities(),
        &[
            sq("H2O"),
            sq("C2H5OH"),
            sq("triglyceride"),
            sq("ffa"),
            sq("glycerol"),
            sq("solute_salt"),
            sq("solute_sugar"),
            sq("solute_fond"),
        ]
    );

    let r290 = refrigerant_v1(RefrigerantSpecies::R290).expect("R290");
    let r290_str = refrigerant_v1("R290").expect("R290 by str");
    assert_eq!(r290, r290_str);
    assert_eq!(r290.medium().as_str(), "refrigerant-v1/R290");
    assert_eq!(r290.enthalpy_reference().as_str(), ENTHALPY_REF_IIR_273K);
    assert_eq!(r290.quantities(), &[sq("R290")]);

    let r404a = refrigerant_v1(RefrigerantSpecies::R404A).expect("R404A");
    assert_ne!(r290.medium(), r404a.medium());
    for species in [
        RefrigerantSpecies::R290,
        RefrigerantSpecies::R404A,
        RefrigerantSpecies::R448A,
        RefrigerantSpecies::R134a,
        RefrigerantSpecies::R744,
    ] {
        let basis = refrigerant_v1(species).expect("canonical refrigerant");
        assert_eq!(basis.enthalpy_reference().as_str(), ENTHALPY_REF_IIR_273K);
        assert_eq!(basis.quantities(), &[sq(species.as_str())]);
    }

    // Planted negative: invalid refrigerant identifier is refused cleanly.
    assert!(matches!(
        refrigerant_v1(""),
        Err(ContractViolation::InvalidStreamBasis { .. })
    ));
    assert!(matches!(
        refrigerant_v1("R 290"),
        Err(ContractViolation::InvalidStreamBasis { .. })
    ));
}

#[test]
fn multi_basis_port_layout_unifies_gas_liquid_refrigerant_and_subset_embedder() {
    let gas_port = PortSpec::identified_stream(
        StableId::new("gas").expect("id"),
        PortRole::FlowIn,
        kitchen_gas_v1().expect("gas"),
    )
    .expect("gas port");
    let liquid_port = PortSpec::identified_stream(
        StableId::new("liquid").expect("id"),
        PortRole::FlowIn,
        kitchen_liquid_v1().expect("liquid"),
    )
    .expect("liquid port");
    let ports = [gas_port.clone(), liquid_port.clone()];
    let layout = PortLayout::new(&ports).expect("multi-basis gas+liquid layout");
    assert!(layout.has_identified_streams());
    assert_eq!(layout.carried_len(), 15);
    assert_eq!(layout.port_carried_slots(0), &[0, 1, 2, 3, 4, 5, 6, 7, 8]);
    assert_eq!(layout.port_carried_slots(1), &[0, 1, 9, 10, 11, 12, 13, 14]);
    assert_eq!(layout.carried_slot_of(&sq("H2O")), Some(0));
    assert_eq!(layout.carried_slot_of(&sq("CO2")), Some(2));
    assert_eq!(layout.carried_slot_of(&sq("triglyceride")), Some(9));
    assert_eq!(layout.carried_slot_of(&sq("glycerol")), Some(11));
    assert_eq!(layout.port_local_for_carried(0, 9), None);
    assert_eq!(layout.port_local_for_carried(1, 9), Some(2));

    // Refrigerant + air heat exchanger: disjoint media and species across two
    // enthalpy datums (`iir-273.15K` and `janaf-298.15K-formation`) are admitted.
    let ref_port = PortSpec::identified_stream(
        StableId::new("refrigerant").expect("id"),
        PortRole::FlowIn,
        refrigerant_v1(RefrigerantSpecies::R290).expect("R290"),
    )
    .expect("ref port");
    let hx_layout =
        PortLayout::new(&[ref_port, gas_port.clone()]).expect("disjoint refrigerant+air HX layout");
    assert_eq!(hx_layout.carried_len(), 10);
    assert_eq!(hx_layout.port_carried_slots(0), &[0]);
    assert_eq!(
        hx_layout.port_carried_slots(1),
        &[1, 2, 3, 4, 5, 6, 7, 8, 9]
    );

    // Subset -> superset embedder with reversed species order:
    // port 0 carries `[N2, O2]` while port 1 carries `kitchen_gas_v1` where
    // `O2` is local 3 and `N2` is local 4.
    let dry_air = StreamBasis::new(
        StableId::new("dry-air-v1").expect("id"),
        StableId::new(ENTHALPY_REF_JANAF_298K_FORMATION).expect("id"),
        vec![sq("N2"), sq("O2")],
    )
    .expect("dry air");
    let embed_ports = [
        PortSpec::identified_stream(
            StableId::new("subset").expect("id"),
            PortRole::FlowIn,
            dry_air,
        )
        .expect("subset"),
        PortSpec::identified_stream(
            StableId::new("superset").expect("id"),
            PortRole::EffortIn,
            kitchen_gas_v1().expect("gas"),
        )
        .expect("superset"),
    ];
    let embed_layout = PortLayout::new(&embed_ports).expect("embedder layout");
    assert_eq!(embed_layout.carried_len(), 9);
    // Canonical order begins with port 0's `[N2, O2]`, then remaining 7 of kitchen_gas_v1.
    assert_eq!(embed_layout.carried_slot_of(&sq("N2")), Some(0));
    assert_eq!(embed_layout.carried_slot_of(&sq("O2")), Some(1));
    assert_eq!(embed_layout.port_local_for_carried(0, 0), Some(0));
    assert_eq!(embed_layout.port_local_for_carried(1, 0), Some(4));
    assert_eq!(embed_layout.port_local_for_carried(0, 1), Some(1));
    assert_eq!(embed_layout.port_local_for_carried(1, 1), Some(3));

    // Verify `audit_carried_step` routes N2 from port 0 local 0 and port 1 local 4
    // into the same canonical slot 0 (zero storage: net transfer cancels exactly).
    let mut inputs = vec![0.0; embed_layout.input_len()];
    let mut outputs = vec![0.0; embed_layout.output_len()];
    // Port 0 (`FlowIn`, width 4): +0.7 kg/s N2, +0.3 kg/s O2 into embedder.
    inputs[0..4].copy_from_slice(&[1.0, 0.0, 0.7, 0.3]);
    // Port 1 (`EffortIn`, width 11): outputs carry flows into embedder (-0.3 O2 at local 3, -0.7 N2 at local 4).
    let p1_out = embed_layout.output_range(1);
    outputs[p1_out.start] = -1.0;
    outputs[p1_out.start + 2 + 3] = -0.3;
    outputs[p1_out.start + 2 + 4] = -0.7;

    let n2_audit = audit_carried_step(
        &embed_ports,
        &embed_layout,
        0.5,
        &inputs,
        &outputs,
        0,
        Some(0.0),
        Some(0.0),
    )
    .expect("N2 balances")
    .expect("measured");
    assert_eq!(n2_audit.port_in, 0.0);
    assert_eq!(n2_audit.balance_defect, 0.0);

    let o2_audit = audit_carried_step(
        &embed_ports,
        &embed_layout,
        0.5,
        &inputs,
        &outputs,
        1,
        Some(0.0),
        Some(0.0),
    )
    .expect("O2 balances")
    .expect("measured");
    assert_eq!(o2_audit.port_in, 0.0);
    assert_eq!(o2_audit.balance_defect, 0.0);
}

#[test]
fn datum_mismatch_dimension_conflict_and_mixed_identified_are_refused() {
    // Planted negative 1: two ports sharing `H2O` across incompatible enthalpy datums.
    let if97_water = StreamBasis::new(
        StableId::new("steam-water-v1").expect("id"),
        StableId::new("iapws-if97-273.16K").expect("id"),
        vec![sq("H2O")],
    )
    .expect("if97");
    let gas_port = PortSpec::identified_stream(
        StableId::new("gas").expect("id"),
        PortRole::FlowIn,
        kitchen_gas_v1().expect("gas"),
    )
    .expect("gas");
    let steam_port = PortSpec::identified_stream(
        StableId::new("steam").expect("id"),
        PortRole::FlowIn,
        if97_water,
    )
    .expect("steam");
    assert!(matches!(
        PortLayout::new(&[gas_port.clone(), steam_port]),
        Err(ContractViolation::StreamDatumMismatch { ref a, ref b, .. })
            if a == "gas" && b == "steam"
    ));

    // Planted negative 2: same medium with empty quantities and mismatched enthalpy datum.
    let a = PortSpec::identified_stream(
        StableId::new("in").expect("id"),
        PortRole::FlowIn,
        StreamBasis::new(
            StableId::new("pure-water").expect("id"),
            StableId::new("iapws-if97-273.16K").expect("id"),
            vec![],
        )
        .expect("a"),
    )
    .expect("port a");
    let b = PortSpec::identified_stream(
        StableId::new("out").expect("id"),
        PortRole::FlowIn,
        StreamBasis::new(
            StableId::new("pure-water").expect("id"),
            StableId::new(ENTHALPY_REF_JANAF_298K_FORMATION).expect("id"),
            vec![],
        )
        .expect("b"),
    )
    .expect("port b");
    assert!(matches!(
        PortLayout::new(&[a, b]),
        Err(ContractViolation::StreamDatumMismatch { .. })
    ));

    // Planted negative 3: conflicting SI dimensions for the same named identity across media.
    let p_mass = PortSpec::identified_stream(
        StableId::new("m1").expect("id"),
        PortRole::FlowIn,
        StreamBasis::new(
            StableId::new("medium-a").expect("id"),
            StableId::new(ENTHALPY_REF_JANAF_298K_FORMATION).expect("id"),
            vec![StreamQuantity::Named {
                id: StableId::new("tracer/x").expect("id"),
                dimensions: Mass::DIMS,
            }],
        )
        .expect("b1"),
    )
    .expect("p1");
    let p_dimless = PortSpec::identified_stream(
        StableId::new("m2").expect("id"),
        PortRole::FlowIn,
        StreamBasis::new(
            StableId::new("medium-b").expect("id"),
            StableId::new(ENTHALPY_REF_JANAF_298K_FORMATION).expect("id"),
            vec![StreamQuantity::Named {
                id: StableId::new("tracer/x").expect("id"),
                dimensions: Dims::NONE,
            }],
        )
        .expect("b2"),
    )
    .expect("p2");
    assert!(matches!(
        PortLayout::new(&[p_mass, p_dimless]),
        Err(ContractViolation::StreamCoordinate { carried: 0, .. })
    ));

    // Planted negative 4: mixing identified and unidentified stream ports on one owner.
    let plain =
        PortSpec::stream(StableId::new("raw").expect("id"), PortRole::FlowIn, 2).expect("raw");
    assert!(matches!(
        PortLayout::new(&[gas_port.clone(), plain.clone()]),
        Err(ContractViolation::StreamCoordinate { .. })
    ));
    assert!(matches!(
        PortLayout::new(&[plain, gas_port]),
        Err(ContractViolation::StreamCoordinate { .. })
    ));
}

/// Multi-basis gas+liquid vessel verifying semantic `PortLayout` through `check_component`.
struct MultiBasisVessel {
    ports: [PortSpec; 2],
}

impl MultiBasisVessel {
    fn new() -> Self {
        Self {
            ports: [
                PortSpec::identified_stream(
                    StableId::new("gas").expect("id"),
                    PortRole::FlowIn,
                    kitchen_gas_v1().expect("gas"),
                )
                .expect("gas"),
                PortSpec::identified_stream(
                    StableId::new("liquid").expect("id"),
                    PortRole::FlowIn,
                    kitchen_liquid_v1().expect("liquid"),
                )
                .expect("liquid"),
            ],
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
struct MultiBasisState {
    mass_kg: f64,
    energy_j: f64,
    /// Canonical 15-slot union: 9 gas + 6 additional liquid species.
    species_kg: [f64; 15],
}

impl Component for MultiBasisVessel {
    type State = MultiBasisState;
    type Error = Cancelled;

    fn ports(&self) -> &[PortSpec] {
        &self.ports
    }

    fn class(&self) -> Class {
        Class::ExactLinear
    }

    fn stored_energy_j(&self, state: &Self::State) -> Result<f64, Cancelled> {
        Ok(state.energy_j)
    }

    fn stored_mass_kg(&self, state: &Self::State) -> Result<Option<f64>, Cancelled> {
        Ok(Some(state.mass_kg))
    }

    fn stored_carried_quantity(
        &self,
        state: &Self::State,
        carried: usize,
    ) -> Result<Option<f64>, Cancelled> {
        Ok(state.species_kg.get(carried).copied())
    }

    fn propose(
        &self,
        old: &Self::State,
        dt_s: f64,
        inputs: &[f64],
        new: &mut Self::State,
        outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<Proposal, Cancelled> {
        cx.checkpoint()?;
        let layout = PortLayout::new(&self.ports).expect("layout");
        let g = &inputs[layout.input_range(0)];
        let l = &inputs[layout.input_range(1)];
        let dm = dt_s * (g[0] + l[0]);
        let de = dt_s * (g[1] + l[1]);
        let mut species_kg = old.species_kg;
        for (local, &slot) in layout.port_carried_slots(0).iter().enumerate() {
            species_kg[slot] += dt_s * g[2 + local];
        }
        for (local, &slot) in layout.port_carried_slots(1).iter().enumerate() {
            species_kg[slot] += dt_s * l[2 + local];
        }
        *new = MultiBasisState {
            mass_kg: old.mass_kg + dm,
            energy_j: old.energy_j + de,
            species_kg,
        };
        outputs.fill(0.0);
        outputs[0] = 1.01325e5;
        outputs[layout.output_range(1).start] = 1.01325e5;
        let tol = 64.0 * f64::EPSILON * (old.energy_j.abs() + new.energy_j.abs() + de.abs() + 1.0);
        Ok(Proposal::Step(Receipt::lossless(de, tol)))
    }
}

#[test]
fn multi_basis_vessel_passes_component_conformance() {
    let vessel = MultiBasisVessel::new();
    let layout = PortLayout::new(vessel.ports()).expect("layout");
    let start = MultiBasisState {
        mass_kg: 10.0,
        energy_j: 5.0e5,
        species_kg: [
            4.0, 0.5, 0.1, 0.2, 0.7, 0.0, 0.0, 0.0, 0.0, 3.0, 0.2, 0.1, 0.4, 0.5, 0.3,
        ],
    };
    let stale = MultiBasisState {
        mass_kg: 99.0,
        energy_j: 9.0e6,
        species_kg: [9.0; 15],
    };
    let mut inputs = vec![0.0; layout.input_len()];
    // Gas port: H2O leaves (-0.02 kg/s), CO2 enters (+0.005 kg/s).
    inputs[0] = -0.015;
    inputs[1] = -300.0;
    inputs[2] = -0.02; // H2O
    inputs[4] = 0.005; // CO2
    // Liquid port: H2O enters (+0.03 kg/s), triglyceride enters (+0.01 kg/s), glycerol enters (+0.002 kg/s).
    let l0 = layout.input_range(1).start;
    inputs[l0] = 0.042;
    inputs[l0 + 1] = 800.0;
    inputs[l0 + 2] = 0.03; // H2O (shared slot 0!)
    inputs[l0 + 4] = 0.01; // triglyceride (slot 9!)
    inputs[l0 + 6] = 0.002; // glycerol (slot 11!)
    with_cx(|cx| {
        check_component(
            &vessel,
            &Case {
                state: &start,
                stale: &stale,
                dt_s: 0.25,
                inputs: &inputs,
            },
            cx,
        )
        .expect("multi-basis gas+liquid component passes conformance");

        // Also explicitly audit every canonical carried slot 0..layout.carried_len() (all 15 slots,
        // including liquid-only slots 9..15 such as triglyceride, ffa, glycerol, and solutes).
        let mut new_state = stale.clone();
        let mut outputs = vec![0.0; layout.output_len()];
        let proposal = vessel
            .propose(&start, 0.25, &inputs, &mut new_state, &mut outputs, cx)
            .expect("propose");
        assert!(matches!(proposal, Proposal::Step(_)));
        for carried in 0..layout.carried_len() {
            let old = vessel
                .stored_carried_quantity(&start, carried)
                .expect("old");
            let new = vessel
                .stored_carried_quantity(&new_state, carried)
                .expect("new");
            let audit = audit_carried_step(
                vessel.ports(),
                &layout,
                0.25,
                &inputs,
                &outputs,
                carried,
                old,
                new,
            )
            .expect("canonical carried slot balances")
            .expect("measured");
            assert!(
                audit.balance_defect.abs() <= 1.0e-12,
                "slot {carried} defect {}",
                audit.balance_defect
            );
        }
    });
}

/// Full reactive + multi-basis step audit directly exercising the KM6.1a
/// `fs-ports` functions (`propose`, `audit_step`, `audit_mass_step`,
/// `carried_production`, `audit_carried_step_with_production`,
/// `audit_carried_reactions`, and `admit`).
fn audit_reactive_step<C>(
    component: &C,
    start: &C::State,
    stale: &C::State,
    dt_s: f64,
    inputs: &[f64],
    cx: &Cx<'_>,
) -> Result<(), ContractViolation>
where
    C: Component,
    C::State: Clone + PartialEq + std::fmt::Debug,
    C::Error: std::fmt::Debug,
{
    let ports = component.ports();
    let layout = PortLayout::new(ports)?;
    let mut new_state = stale.clone();
    let mut outputs = vec![f64::NAN; layout.output_len()];
    let proposal = component
        .propose(start, dt_s, inputs, &mut new_state, &mut outputs, cx)
        .expect("owner propose succeeded");
    let Proposal::Step(receipt) = proposal else {
        panic!("expected Proposal::Step in reactive audit");
    };
    let e_old = component.stored_energy_j(start).expect("old energy");
    let e_new = component.stored_energy_j(&new_state).expect("new energy");
    audit_step(
        ports, &layout, dt_s, inputs, &outputs, &receipt, e_old, e_new,
    )?;
    let m_old = component.stored_mass_kg(start).expect("old mass");
    let m_new = component.stored_mass_kg(&new_state).expect("new mass");
    audit_mass_step(ports, &layout, dt_s, inputs, &outputs, m_old, m_new)?;

    let mut productions = Vec::with_capacity(layout.carried_len());
    for carried in 0..layout.carried_len() {
        let old = component
            .stored_carried_quantity(start, carried)
            .expect("old carried");
        let new = component
            .stored_carried_quantity(&new_state, carried)
            .expect("new carried");
        let prod = component
            .carried_production(start, &new_state, dt_s, carried)
            .expect("carried production");
        productions.push(prod);
        audit_carried_step_with_production(
            ports, &layout, dt_s, inputs, &outputs, carried, old, new, prod,
        )?;
    }
    audit_carried_reactions(&layout, &productions, component.reaction_basis())?;
    component
        .admit(start, &new_state, &receipt)
        .expect("admit succeeded");
    Ok(())
}

/// Reacting methane burner (`CH4 + 2 O2 -> CO2 + 2 H2O`) with injectable faults.
struct MethaneBurner {
    ports: [PortSpec; 1],
    elemental: ElementalMatrix,
    molar_masses: Vec<(SpeciesId, MolarMass)>,
    /// Molar reaction rate [mol/s] of `CH4 + 2 O2 -> CO2 + 2 H2O`.
    xi_dot_mol_s: f64,
    /// Optional planted imbalance added to `CO2` production [kg/s].
    fault_co2_kg_s: f64,
    /// Optional planted compensating shift added to `H2O` production [kg/s]
    /// (keeps `sum(m_dot) == 0` while breaking elemental balance!).
    fault_h2o_kg_s: f64,
    expose_basis: bool,
}

impl MethaneBurner {
    // Consistent atomic weights: C=12.011, H=1.008, O=15.999 g/mol.
    const M_H2O: f64 = 0.018_015;
    const M_CO2: f64 = 0.044_009;
    const M_O2: f64 = 0.031_998;
    const M_CH4: f64 = 0.016_043;

    fn new(xi_dot_mol_s: f64) -> Self {
        let elemental = ElementalMatrix::new(
            vec![el("C"), el("H"), el("O")],
            vec![sp("CH4"), sp("O2"), sp("CO2"), sp("H2O")],
            vec![
                vec![1, 0, 1, 0], // C
                vec![4, 0, 0, 2], // H
                vec![0, 2, 2, 1], // O
            ],
        )
        .expect("elemental matrix");
        let molar_masses = vec![
            (sp("CH4"), MolarMass::new(Self::M_CH4)),
            (sp("O2"), MolarMass::new(Self::M_O2)),
            (sp("CO2"), MolarMass::new(Self::M_CO2)),
            (sp("H2O"), MolarMass::new(Self::M_H2O)),
        ];
        Self {
            ports: [PortSpec::identified_stream(
                StableId::new("gas").expect("id"),
                PortRole::FlowIn,
                kitchen_gas_v1().expect("gas"),
            )
            .expect("gas port")],
            elemental,
            molar_masses,
            xi_dot_mol_s,
            fault_co2_kg_s: 0.0,
            fault_h2o_kg_s: 0.0,
            expose_basis: true,
        }
    }

    fn rate_for_slot(&self, carried: usize) -> f64 {
        // kitchen_gas_v1 order: [0:H2O, 1:C2H5OH, 2:CO2, 3:O2, 4:N2, 5:CH4, 6:C3H8, 7:CO, 8:grease_vapor]
        match carried {
            0 => 2.0 * self.xi_dot_mol_s * Self::M_H2O + self.fault_h2o_kg_s,
            2 => 1.0 * self.xi_dot_mol_s * Self::M_CO2 + self.fault_co2_kg_s,
            3 => -2.0 * self.xi_dot_mol_s * Self::M_O2,
            5 => -1.0 * self.xi_dot_mol_s * Self::M_CH4,
            _ => 0.0,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
struct BurnerState {
    mass_kg: f64,
    energy_j: f64,
    species_kg: [f64; 9],
}

impl Component for MethaneBurner {
    type State = BurnerState;
    type Error = Cancelled;

    fn ports(&self) -> &[PortSpec] {
        &self.ports
    }

    fn class(&self) -> Class {
        Class::ExactLinear
    }

    fn stored_energy_j(&self, state: &Self::State) -> Result<f64, Cancelled> {
        Ok(state.energy_j)
    }

    fn stored_mass_kg(&self, state: &Self::State) -> Result<Option<f64>, Cancelled> {
        Ok(Some(state.mass_kg))
    }

    fn stored_carried_quantity(
        &self,
        state: &Self::State,
        carried: usize,
    ) -> Result<Option<f64>, Cancelled> {
        Ok(state.species_kg.get(carried).copied())
    }

    fn carried_production(
        &self,
        _old: &Self::State,
        _new: &Self::State,
        _dt_s: f64,
        carried: usize,
    ) -> Result<Option<f64>, Cancelled> {
        let rate = self.rate_for_slot(carried);
        Ok((rate != 0.0).then_some(rate))
    }

    fn reaction_basis(&self) -> Option<(&ElementalMatrix, &[(SpeciesId, MolarMass)])> {
        self.expose_basis
            .then_some((&self.elemental, &self.molar_masses))
    }

    fn propose(
        &self,
        old: &Self::State,
        dt_s: f64,
        inputs: &[f64],
        new: &mut Self::State,
        outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<Proposal, Cancelled> {
        cx.checkpoint()?;
        let mut species_kg = old.species_kg;
        for (slot, mass) in species_kg.iter_mut().enumerate() {
            *mass += dt_s * (inputs[2 + slot] + self.rate_for_slot(slot));
        }
        let de = dt_s * inputs[1];
        *new = BurnerState {
            mass_kg: old.mass_kg + dt_s * inputs[0],
            energy_j: old.energy_j + de,
            species_kg,
        };
        outputs.fill(0.0);
        outputs[0] = 1.01325e5;
        let tol = 64.0 * f64::EPSILON * (old.energy_j.abs() + new.energy_j.abs() + de.abs() + 1.0);
        Ok(Proposal::Step(Receipt::lossless(de, tol)))
    }
}

#[test]
fn reactive_methane_combustion_passes_conformance_and_rejects_stoichiometry_faults() {
    let start = BurnerState {
        mass_kg: 1.0,
        energy_j: 2.0e5,
        species_kg: [0.05, 0.0, 0.05, 0.25, 0.55, 0.10, 0.0, 0.0, 0.0],
    };
    let stale = BurnerState {
        mass_kg: 9.0,
        energy_j: 9.0e6,
        species_kg: [1.0; 9],
    };
    let inputs = [0.0; 11];

    with_cx(|cx| {
        // Positive: exact stoichiometry passes full reactive step audit cleanly.
        let clean = MethaneBurner::new(0.05);
        audit_reactive_step(&clean, &start, &stale, 0.1, &inputs, cx)
            .expect("balanced CH4 combustion passes reactive step audit");

        // Planted negative 1: mass-preserving stoichiometric violation (`+CO2`, `-H2O` by equal mass).
        let mut mass_preserving_fault = MethaneBurner::new(0.05);
        mass_preserving_fault.fault_co2_kg_s = 1.0e-4;
        mass_preserving_fault.fault_h2o_kg_s = -1.0e-4;
        let err = audit_reactive_step(&mass_preserving_fault, &start, &stale, 0.1, &inputs, cx)
            .expect_err("stoichiometric imbalance must be rejected");
        assert!(
            matches!(
                err,
                ContractViolation::ElementalImbalance { ref element, .. }
                    if element == "C"
            ),
            "unexpected error: {err}"
        );

        // Planted negative 2: single-species stoichiometric fault (deterministically ElementalImbalance).
        let mut single_fault = MethaneBurner::new(0.05);
        single_fault.fault_co2_kg_s = 1.0e-4;
        let err = audit_reactive_step(&single_fault, &start, &stale, 0.1, &inputs, cx)
            .expect_err("single-species imbalance must be rejected");
        assert!(
            matches!(err, ContractViolation::ElementalImbalance { .. }),
            "unexpected error: {err}"
        );

        // Planted negative 3: nonzero production without `reaction_basis` is refused.
        let mut missing_basis = MethaneBurner::new(0.05);
        missing_basis.expose_basis = false;
        let err = audit_reactive_step(&missing_basis, &start, &stale, 0.1, &inputs, cx)
            .expect_err("missing reaction_basis must be rejected");
        assert!(
            matches!(err, ContractViolation::ReactionBasis { .. }),
            "unexpected error: {err}"
        );
    });

    // Planted negative 4: inconsistent molar masses where `A * (m_dot / M) == 0`
    // artificially while `sum(m_dot) != 0` is caught by `ReactionMassImbalance`.
    let burner = MethaneBurner::new(0.05);
    let layout = PortLayout::new(burner.ports()).expect("layout");
    let fake_molar_masses = vec![
        (sp("CH4"), MolarMass::new(0.020)), // wrong M_CH4!
        (sp("O2"), MolarMass::new(MethaneBurner::M_O2)),
        (sp("CO2"), MolarMass::new(MethaneBurner::M_CO2)),
        (sp("H2O"), MolarMass::new(MethaneBurner::M_H2O)),
    ];
    let mut productions = vec![None; layout.carried_len()];
    productions[5] = Some(-0.05 * 0.020); // -0.05 mol/s under fake M_CH4 -> A*n_dot == 0, sum(m_dot) != 0!
    productions[3] = Some(-0.10 * MethaneBurner::M_O2);
    productions[2] = Some(0.05 * MethaneBurner::M_CO2);
    productions[0] = Some(0.10 * MethaneBurner::M_H2O);
    assert!(matches!(
        audit_carried_reactions(
            &layout,
            &productions,
            Some((&burner.elemental, &fake_molar_masses)),
        ),
        Err(ContractViolation::ReactionMassImbalance { .. })
    ));

    // Planted negative 5: non-positive and duplicate molar masses are refused.
    let bad_zero = vec![
        (sp("CH4"), MolarMass::new(0.0)),
        (sp("O2"), MolarMass::new(MethaneBurner::M_O2)),
        (sp("CO2"), MolarMass::new(MethaneBurner::M_CO2)),
        (sp("H2O"), MolarMass::new(MethaneBurner::M_H2O)),
    ];
    assert!(matches!(
        audit_carried_reactions(&layout, &[None; 9], Some((&burner.elemental, &bad_zero))),
        Err(ContractViolation::ReactionBasis { .. })
    ));
}

/// Oil hydrolysis reactor (`triglyceride + 3 H2O -> 3 ffa + glycerol`) on `kitchen_liquid_v1`.
struct OilHydrolysisReactor {
    ports: [PortSpec; 1],
    elemental: ElementalMatrix,
    molar_masses: Vec<(SpeciesId, MolarMass)>,
    xi_dot_mol_s: f64,
    omit_glycerol: bool,
}

impl OilHydrolysisReactor {
    // Triolein C57H104O6 + 3 H2O -> 3 Oleic FFA C18H34O2 + Glycerol C3H8O3
    // Using consistent atomic weights: C=12.011, H=1.008, O=15.999 g/mol.
    const M_H2O: f64 = 0.018_015;
    const M_TRIGLYCERIDE: f64 = 0.885_453;
    const M_FFA: f64 = 0.282_468;
    const M_GLYCEROL: f64 = 0.092_094;

    fn new(xi_dot_mol_s: f64, omit_glycerol: bool) -> Self {
        let elemental = ElementalMatrix::new(
            vec![el("C"), el("H"), el("O")],
            vec![sp("triglyceride"), sp("H2O"), sp("ffa"), sp("glycerol")],
            vec![
                vec![57, 0, 18, 3],  // C: 57 = 3*18 + 3
                vec![104, 2, 34, 8], // H: 104 + 6 = 3*34 + 8 = 110
                vec![6, 1, 2, 3],    // O: 6 + 3 = 3*2 + 3 = 9
            ],
        )
        .expect("hydrolysis elemental matrix");
        let molar_masses = vec![
            (sp("triglyceride"), MolarMass::new(Self::M_TRIGLYCERIDE)),
            (sp("H2O"), MolarMass::new(Self::M_H2O)),
            (sp("ffa"), MolarMass::new(Self::M_FFA)),
            (sp("glycerol"), MolarMass::new(Self::M_GLYCEROL)),
        ];
        Self {
            ports: [PortSpec::identified_stream(
                StableId::new("oil").expect("id"),
                PortRole::FlowIn,
                kitchen_liquid_v1().expect("liquid"),
            )
            .expect("oil port")],
            elemental,
            molar_masses,
            xi_dot_mol_s,
            omit_glycerol,
        }
    }

    fn rate_for_slot(&self, carried: usize) -> f64 {
        // kitchen_liquid_v1: [0:H2O, 1:C2H5OH, 2:triglyceride, 3:ffa, 4:glycerol, ...]
        match carried {
            0 => -3.0 * self.xi_dot_mol_s * Self::M_H2O,
            2 => -1.0 * self.xi_dot_mol_s * Self::M_TRIGLYCERIDE,
            3 => 3.0 * self.xi_dot_mol_s * Self::M_FFA,
            4 if !self.omit_glycerol => 1.0 * self.xi_dot_mol_s * Self::M_GLYCEROL,
            _ => 0.0,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
struct OilState {
    mass_kg: f64,
    energy_j: f64,
    species_kg: [f64; 8],
}

impl Component for OilHydrolysisReactor {
    type State = OilState;
    type Error = Cancelled;

    fn ports(&self) -> &[PortSpec] {
        &self.ports
    }

    fn class(&self) -> Class {
        Class::ExactLinear
    }

    fn stored_energy_j(&self, state: &Self::State) -> Result<f64, Cancelled> {
        Ok(state.energy_j)
    }

    fn stored_mass_kg(&self, state: &Self::State) -> Result<Option<f64>, Cancelled> {
        Ok(Some(state.mass_kg))
    }

    fn stored_carried_quantity(
        &self,
        state: &Self::State,
        carried: usize,
    ) -> Result<Option<f64>, Cancelled> {
        Ok(state.species_kg.get(carried).copied())
    }

    fn carried_production(
        &self,
        _old: &Self::State,
        _new: &Self::State,
        _dt_s: f64,
        carried: usize,
    ) -> Result<Option<f64>, Cancelled> {
        let rate = self.rate_for_slot(carried);
        Ok((rate != 0.0).then_some(rate))
    }

    fn reaction_basis(&self) -> Option<(&ElementalMatrix, &[(SpeciesId, MolarMass)])> {
        Some((&self.elemental, &self.molar_masses))
    }

    fn propose(
        &self,
        old: &Self::State,
        dt_s: f64,
        inputs: &[f64],
        new: &mut Self::State,
        outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<Proposal, Cancelled> {
        cx.checkpoint()?;
        let mut species_kg = old.species_kg;
        for (slot, mass) in species_kg.iter_mut().enumerate() {
            *mass += dt_s * (inputs[2 + slot] + self.rate_for_slot(slot));
        }
        let de = dt_s * inputs[1];
        *new = OilState {
            mass_kg: old.mass_kg + dt_s * inputs[0],
            energy_j: old.energy_j + de,
            species_kg,
        };
        outputs.fill(0.0);
        outputs[0] = 1.01325e5;
        let tol = 64.0 * f64::EPSILON * (old.energy_j.abs() + new.energy_j.abs() + de.abs() + 1.0);
        Ok(Proposal::Step(Receipt::lossless(de, tol)))
    }
}

#[test]
fn reactive_oil_hydrolysis_closes_atom_for_atom_with_glycerol() {
    let start = OilState {
        mass_kg: 10.0,
        energy_j: 1.0e6,
        species_kg: [0.5, 0.0, 9.4, 0.05, 0.05, 0.0, 0.0, 0.0],
    };
    let stale = OilState {
        mass_kg: 50.0,
        energy_j: 5.0e6,
        species_kg: [2.0; 8],
    };
    let inputs = [0.0; 10];
    with_cx(|cx| {
        let valid = OilHydrolysisReactor::new(1.0e-3, false);
        audit_reactive_step(&valid, &start, &stale, 1.0, &inputs, cx)
            .expect("oil hydrolysis with glycerol closes atom-for-atom");

        let broken = OilHydrolysisReactor::new(1.0e-3, true);
        let err = audit_reactive_step(&broken, &start, &stale, 1.0, &inputs, cx)
            .expect_err("omitting glycerol must fail elemental conservation");
        assert!(
            matches!(err, ContractViolation::ElementalImbalance { .. }),
            "unexpected error: {err}"
        );
    });
}
