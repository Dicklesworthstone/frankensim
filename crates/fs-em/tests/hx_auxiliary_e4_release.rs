//! Release-built E4 Hiptmair–Xu / AMS auxiliary-space preconditioner suite
//! (`frankensim-ext-solver-hx-preconditioner-12l2`), exercising the production
//! `fs_solver::HiptmairXuPreconditioner` and `fs_solver::solve_hx_spd` against
//! real `fs_feec` 3-D complexes without pulling `fs-solver`'s unrelated `fs-opdsl`/`fs-couple`
//! dev-dependency graph.

#[path = "../../fs-solver/tests/hx_e4/mod.rs"]
mod hx_e4;
