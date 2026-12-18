//! Consolidated `fs-lbm` `lbm_d3q_lattice3` integration tests (bead 3gc12.10.2).

#[path = "../d3q19_battery.rs"]
mod d3q19_battery;
#[path = "../d3q19_boundaries.rs"]
mod d3q19_boundaries;
#[path = "../d3q19_coupled.rs"]
mod d3q19_coupled;
#[path = "../d3q19_freesurface3.rs"]
mod d3q19_freesurface3;
#[path = "../d3q19_simd_battery.rs"]
mod d3q19_simd_battery;
#[path = "../d3q19_sparse.rs"]
mod d3q19_sparse;
#[path = "../d3q19_wall_wave.rs"]
mod d3q19_wall_wave;
#[path = "../d3q27_battery.rs"]
mod d3q27_battery;
#[path = "../forced_moving_sgs.rs"]
mod forced_moving_sgs;
#[path = "../lagrangian_forcing.rs"]
mod lagrangian_forcing;
#[path = "../lagrangian_sgs.rs"]
mod lagrangian_sgs;
#[path = "../lattice3_finite_wall.rs"]
mod lattice3_finite_wall;
#[path = "../lattice3_initialization.rs"]
mod lattice3_initialization;
#[path = "../lattice3_moving_walls.rs"]
mod lattice3_moving_walls;
#[path = "../lattice3_open_boundaries.rs"]
mod lattice3_open_boundaries;
#[path = "../lattice3_resistance.rs"]
mod lattice3_resistance;
#[path = "../nsf3_battery.rs"]
mod nsf3_battery;
#[path = "../nsf3_bulk_viscosity.rs"]
mod nsf3_bulk_viscosity;
#[path = "../nsf3_characteristic_trial.rs"]
mod nsf3_characteristic_trial;
#[path = "../nsf3_gravity.rs"]
mod nsf3_gravity;
#[path = "../nsf3_hydrostatic.rs"]
mod nsf3_hydrostatic;
#[path = "../nsf3_open_boundaries.rs"]
mod nsf3_open_boundaries;
#[path = "../nsf3_qualification.rs"]
mod nsf3_qualification;
#[path = "../nsf3_sgs.rs"]
mod nsf3_sgs;
#[path = "../nsf3_thermochemical.rs"]
mod nsf3_thermochemical;
#[path = "../sgs3_rungs.rs"]
mod sgs3_rungs;
#[path = "../uniform_forcing3.rs"]
mod uniform_forcing3;
#[path = "../vreman_sgs.rs"]
mod vreman_sgs;
