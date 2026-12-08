//! Domain-neutrality regression guard for `fs-system` (bead `frankensim-rc-1109-root-3gc12.10.6`).
//!
//! All 9 commercial kitchen `Component`s (`ModulatedConductance`, `PourValve`,
//! `StreamBasisEmbedder`, `EnthalpyDatumAdapter`, `HighLimitThermostat`,
//! `DryBoilCutoff`, `BreakerPanelComponent`, `UtilityDemandMeterComponent`,
//! `GasManifoldComponent`) and their full G0/G3 conformance, tangent,
//! conservation, and physics tests live in the standalone L3 domain crate
//! `crates/fs-kitchen` (`crates/fs-kitchen/tests/kitchen_elements.rs`).
//!
//! This test file is retained in place (rather than deleted) in compliance with
//! AGENTS.md RULE 1 pending explicit owner deletion approval.

#[test]
fn fs_system_kernel_remains_domain_neutral_without_kitchen_symbols() {
    let elements_rs = include_str!("../src/elements.rs");
    assert!(
        !elements_rs.contains("mod kitchen"),
        "fs-system::elements must remain domain-neutral (kitchen components live in crate `fs-kitchen`)"
    );
    let lib_rs = include_str!("../src/lib.rs");
    assert!(
        !lib_rs.contains("kitchen"),
        "fs-system root must not re-export kitchen domain modules"
    );
}
