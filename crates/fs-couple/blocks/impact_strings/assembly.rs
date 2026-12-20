// Shared native assembly. The command, exterior-acoustics observer and mesh
// importers use precisely the same force, attachment and pressure operators.
#[path = "geometry.rs"] mod geometry;
#[path = "linear.rs"] pub(crate) mod linear;
#[path = "board.rs"] mod board;
#[path = "board_geometry.rs"] mod board_geometry;
#[path = "crowned_board.rs"] mod crowned_board;
#[path = "ribbed_panel.rs"] mod ribbed_panel;
#[path = "course_cards.rs"] mod course_cards;
use ribbed_panel as steinway_d;
use course_cards as steinway_scale;
#[path = "performance.rs"] mod performance;
use fs_couple::fiber_pad as felt;
#[path = "engine.rs"] pub(crate) mod engine;
#[path = "microphone.rs"] mod microphone;
#[path = "audio.rs"] pub(crate) mod audio;
#[path = "hammer_materials.rs"] mod hammer_materials;
#[path = "ambient.rs"] mod ambient;
