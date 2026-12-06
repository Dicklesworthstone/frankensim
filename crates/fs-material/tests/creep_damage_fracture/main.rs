//! Consolidated `fs-material` `creep_damage_fracture` integration tests (bead 3gc12.10.2).

#[path = "../brittle_initiation.rs"]
mod brittle_initiation;
#[path = "../brittle_mean_small_strain.rs"]
mod brittle_mean_small_strain;
#[path = "../brittle_path.rs"]
mod brittle_path;
#[path = "../brittle_rate.rs"]
mod brittle_rate;
#[path = "../brittle_release.rs"]
mod brittle_release;
#[path = "../brittle_source.rs"]
mod brittle_source;
#[path = "../brittle_temperature.rs"]
mod brittle_temperature;
#[path = "../cohesive_damaged_compression.rs"]
mod cohesive_damaged_compression;
#[path = "../cohesive_relaxation_weak.rs"]
mod cohesive_relaxation_weak;
#[path = "../cohesive_source.rs"]
mod cohesive_source;
#[cfg(feature = "frozen-material-references")]
#[path = "../compression_reference.rs"]
mod compression_reference;
#[path = "../creep.rs"]
mod creep;
#[path = "../creep_expansion.rs"]
mod creep_expansion;
#[path = "../creep_expansion_uniaxial.rs"]
mod creep_expansion_uniaxial;
#[path = "../creep_hardening.rs"]
mod creep_hardening;
#[path = "../creep_plastic.rs"]
mod creep_plastic;
#[path = "../creep_plastic_source.rs"]
mod creep_plastic_source;
#[path = "../creep_plastic_uniaxial.rs"]
mod creep_plastic_uniaxial;
#[path = "../creep_source.rs"]
mod creep_source;
#[path = "../creep_thermal.rs"]
mod creep_thermal;
#[path = "../creep_thermal_softening.rs"]
mod creep_thermal_softening;
#[path = "../creep_uniaxial.rs"]
mod creep_uniaxial;
#[path = "../ductile_completion.rs"]
mod ductile_completion;
#[path = "../ductile_evolution_source.rs"]
mod ductile_evolution_source;
#[path = "../ductile_johnson_cook_source.rs"]
mod ductile_johnson_cook_source;
#[path = "../ductile_section.rs"]
mod ductile_section;
#[path = "../ductile_source.rs"]
mod ductile_source;
#[path = "../ductile_uniaxial.rs"]
mod ductile_uniaxial;
#[path = "../fatigue_centre_crack.rs"]
mod fatigue_centre_crack;
#[path = "../fatigue_crack_geometry.rs"]
mod fatigue_crack_geometry;
#[path = "../fatigue_crack_growth.rs"]
mod fatigue_crack_growth;
#[path = "../fatigue_crack_source.rs"]
mod fatigue_crack_source;
#[path = "../fatigue_fatemi_socie_source.rs"]
mod fatigue_fatemi_socie_source;
#[path = "../fatigue_findley_source.rs"]
mod fatigue_findley_source;
#[path = "../fatigue_source.rs"]
mod fatigue_source;
#[path = "../fatigue_strain_source.rs"]
mod fatigue_strain_source;
#[path = "../fatigue_walker.rs"]
mod fatigue_walker;
#[path = "../fatigue_walker_source.rs"]
mod fatigue_walker_source;
#[path = "../fatigue_walker_stress_life.rs"]
mod fatigue_walker_stress_life;
#[path = "../tensile_strength.rs"]
mod tensile_strength;
