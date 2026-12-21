//! Contact geometry and probe layout for the study grip.
pub(super) use fs_biomech::pulp::layered::{Contact, Mesh, Pad};

const _: () = assert!(super::grip::DT == fs_biomech::pulp::layered::STEP_S);

// The effective seat rises 180 µm from centre to edge (about two degrees).
pub(super) fn seat() -> Mesh {
    Mesh::new(0.00018)
}

pub(super) const BODY: usize = 275;
pub(super) const COLUMNS: usize = 8 * 3;
pub(super) const ORAL: usize = BODY + 12 * COLUMNS;
pub(super) const PEAK: usize = ORAL + 11;
pub(super) const REPORT: usize = PEAK + 2;
