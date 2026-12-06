//! Consolidated `fs-material` `hyperelasticity_soft` integration tests (bead 3gc12.10.2).

#[cfg(feature = "frozen-active-tissue")]
#[path = "../active_tissue.rs"]
mod active_tissue;
#[path = "../elastic_strain_domain.rs"]
mod elastic_strain_domain;
#[path = "../felt_creep.rs"]
mod felt_creep;
#[path = "../felt_rate.rs"]
mod felt_rate;
#[path = "../felt_rate_prony.rs"]
mod felt_rate_prony;
#[path = "../hyper_acoustic.rs"]
mod hyper_acoustic;
#[path = "../hyper_discrete_bulk.rs"]
mod hyper_discrete_bulk;
#[path = "../hyper_discrete_bulk_reference.rs"]
mod hyper_discrete_bulk_reference;
#[path = "../hyper_discrete_gradient.rs"]
mod hyper_discrete_gradient;
#[path = "../hyper_discrete_gradient_reference.rs"]
mod hyper_discrete_gradient_reference;
#[path = "../hyper_incompressible_plane_stress.rs"]
mod hyper_incompressible_plane_stress;
#[path = "../hyper_incompressible_thermoelastic_plane_stress.rs"]
mod hyper_incompressible_thermoelastic_plane_stress;
#[path = "../hyper_mixed.rs"]
mod hyper_mixed;
#[path = "../hyper_plane_stress.rs"]
mod hyper_plane_stress;
#[path = "../hyper_reference.rs"]
mod hyper_reference;
#[path = "../hyper_reference_plane_stress.rs"]
mod hyper_reference_plane_stress;
#[path = "../hyper_simo_taylor.rs"]
mod hyper_simo_taylor;
#[path = "../hyper_thermoelastic.rs"]
mod hyper_thermoelastic;
#[path = "../hyper_thermoelastic_plane_stress.rs"]
mod hyper_thermoelastic_plane_stress;
#[path = "../hyperelastic_gent.rs"]
mod hyperelastic_gent;
#[path = "../hyperelastic_ogden_hgo.rs"]
mod hyperelastic_ogden_hgo;
#[path = "../tensile_hyperelastic.rs"]
mod tensile_hyperelastic;
#[path = "../tissue_pack.rs"]
mod tissue_pack;
#[path = "../wool_felt_strain.rs"]
mod wool_felt_strain;
