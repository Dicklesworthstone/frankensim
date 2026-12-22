# fs-runtime-wasm Contract

## Purpose and layer
`fs-runtime-wasm` (layer `L6`, HELM; standalone nested workspace) exposes `fs_runtime::AssemblyRuntime` across `wasm-bindgen` for browser, AudioWorklet, and Node hosts while keeping `wasm-bindgen` out of the native workspace dependency graph.

## Public types and semantics
- `WasmRuntime::load(fsim_bytes, pack_bytes, pack_lengths, seed_override)`: decodes canonical `.fsim` source and length-framed `FSMCDPK\0`/`FSINTPK\0` card packs through `fs-fsim` and lowers through `fs-runtime`.
- `WasmRuntime::load_with_config(..., precision, rung_index)` (`3gc12.15.5`):
  lowers the same `Component`s under declared `"f64"`, `"f32"`, or `"mixed"`
  precision and optional `LadderIndex(rung_index)` (refusing unknown precision
  names as `invalid-precision`); `precision()` and `chosen_rungs()` expose the
  active configuration as a string and canonical JSON array.
- `inputs()`, `set_input()`, `set_input_by_name()`, `probes()`, `snapshot_len()`, `read_probes()`, `step()`, `render_f32()`, `ledger()`, `take_refusal()`, `is_halted()`, `time_s()`, `steps()`.
- `microphone_clock(probe_index)` exposes the native receiver's `dtS` in seconds
  and integer `substeps` per pressure sample in a JSON object. It returns
  `undefined` for other probes. Read this metadata once outside audio callbacks.
- `checkpoint() -> WasmCheckpoint`, `restore(&checkpoint)`: reusable same-runtime
  rewind of physics, ledger, inputs, sensor history, event limits and halt state.
  `WasmCheckpoint` exposes `time_s()`, `steps()` and `is_halted()`. Foreign images
  refuse without mutation. Capture and restore allocate outside AudioWorklet
  callbacks; these objects are not serialized saves and should be freed by the
  JavaScript host when no longer needed.

- **`robotics` opt-in feature (`WasmRoboticsScene`, `WasmRoboticsCheckpoint`)**:
  wraps `fs_runtime::robotics_import::LoadedRoboticsScene` for browser/Node hosts
  with zero bloat to the default `WasmRuntime` build. Exposes `from_mjcf`,
  `from_urdf`, `from_mjz`, `scene_summary_json`, `step_ctrl`, `step_ctrl_default`,
  `step_interactive_frame` (driven by `StepControl` and recording into an `O(1)`
  4 MiB `SimHistory` ring), `set_paused`/`is_paused`/`request_single_step`/`set_speed_scale`,
  `scrub_history_to`/`scrub_history_by`, `qpos`/`qvel`/`actuator_activations`/
  `link_poses_flat`/`evaluate_sensors`, delayed/multi-rate/noisy sensor bank controls (`has_delayed_sensors`, `configure_delayed_sensors`, `delayed_sensors`, `delayed_sensors_noisy`, auto-wired from MJCF `<sensor nsample/delay/interval/interp/noise>` and saved in `checkpoint`/`restore`), kinematic mocap controls (`nmocap`,
  `mocap_poses_flat`, `mocap_pose`, `set_mocap_pose`, `reset_mocap_pose`),
  `reset_to_neutral`/`reset_to_keyframe`, `checkpoint`/`restore`,
  `render_depth_camera`, `render_camera_rgb`, `render_camera_normals`,
  `render_camera_segmentation`, `render_stereo_depth`, `pick_camera_pixel`,
  `raycast_from_site`, `geom_distance`/`body_distance`,
  `last_contact_count`/`last_contacts_flat`,
  `evaluate_touch_grid_at_site`/`evaluate_tactile_taxels_at_site`,
  live runtime controls (`set_geom_adhesion`, `set_geom_surface_velocity`,
  `geom_friction`, `set_geom_sliding_friction`, `actuator_gain`, `actuator_kv`,
  `set_actuator_gain`, `set_actuator_kv`,
  `set_gravity`, `set_fluid_medium`, `fluid_medium_json`,
  `set_equality_active`, `apply_paused_drag_delta`, `begin_live_drag`,
  `move_live_drag`, `rotate_live_drag`, `end_live_drag`, `is_live_drag_active`),
  operational-space / whole-body control queries (`body_pose`, `geom_pose`,
  `site_pose`, `body_jacobian_flat`, `site_jacobian_flat`, `site_jacobian_dot_flat`,
  `geom_jacobian_flat`, `subtree_com_jacobian_flat`, `subtree_angmom_matrix_flat`,
  `full_mass_matrix`, `solve_mass_matrix`, `bias_forces`, `inverse_dynamics_rne`),
  MuJoCo split stepping and non-mutating linearization/inverse-dynamics derivatives
  (`step1`, `step2_ctrl`, `smooth_vel_jacobian_flat`, `transition_fd_json`,
  `inverse_fd_json`),
  canonical copy-back export (`export_mjcf`, `export_mjz`),
  electromechanical joint drivetrain presets, coupled 2-DoF differential actuator
  pairs, shared DC battery bus & telemetry
  (`attach_drivetrain_preset`, `drivetrain_count`, `set_drivetrain_torque_command`,
  `set_drivetrain_current_command`, `set_drivetrain_pd_command`,
  `set_drivetrain_torque_feedback_pd_command`,
  `set_drivetrain_brake_hold`, `drivetrain_telemetry_json`,
  `attach_differential_drivetrain_preset`, `differential_drivetrain_count`,
  `set_differential_drivetrain_torque_command`,
  `set_differential_drivetrain_pd_command`,
  `differential_drivetrain_telemetry_json`,
  `attach_shared_dc_bus_preset`, `shared_dc_bus_telemetry_json` with automatic
  `SimHistory` resize and 0-ULP timeline scrubbing),
  and canonical JSON `debug_scene_json` overlays.
- **`robotics-flex` opt-in feature (`WasmFlexRoboticsScene`, `WasmFlexRoboticsCheckpoint`)**:
  wraps `fs_runtime::robotics_flex::LoadedFlexRoboticsScene` (mixed 1D Bergou/Bishop-frame
  DER rods, 2D curved-rest $CR_1$ shells with L8 dynamic-BVH self-collision, and 3D
  hyperelastic tetrahedral solids under two-way rigid contact and multi-flex
  deformable-to-deformable contact)
  for browser/Three.js/Node hosts. Exposes `from_mjcf`, `from_mjz`, `nflex`,
  `flex_summary_json`, `flex_index`, `flex_dim`, `flex_is_rod`, `flex_is_shell`, `flex_node_count`,
  `flex_positions_flat`, `flex_velocities_flat`, `flex_surface_triangles_flat`,
  `flex_center_of_mass`, `last_flex_reaction_qfrc`, `last_step_summary_json`,
  K7 pneumatic closed-cavity polytropic gas (`attach_flex_cavity_gas`,
  `attach_flex_cavity_gas_at_current_volume`, `set_flex_cavity_gas_card`,
  `detach_flex_cavity_gas`, `flex_cavity_gas_state_json`),
  interactive 3D deformable picking and spring-damper nodal manipulation
  (`raycast_flex_json`, `pick_flex_camera_pixel_json`, `set_flex_spring_drag`,
  `clear_flex_spring_drag`, `is_flex_spring_drag_active`,
  `set_flex_node_external_force`, `clear_flex_external_forces`),
  Z-buffered deformable+rigid VLA camera rendering (`render_depth_camera`,
  `render_camera_rgb`, `render_camera_normals`, `render_camera_segmentation`,
  `render_stereo_depth`, `flex_segmentation_id_offset`), runtime appearance,
  gravity & contact-bitmask controls (`set_flex_rgba`, `set_flex_contact_mask`,
  `flex_friction`, `set_flex_friction`,
  `set_gravity`, `set_fluid_medium`, `fluid_medium_json`, `geom_friction`,
  `set_geom_sliding_friction`, `set_geom_adhesion`, `set_geom_surface_velocity`,
  `set_equality_active`, `actuator_gain`, `actuator_kv`, `set_actuator_gain`,
  `set_actuator_kv`), contact telemetry & tactile grids (`last_contact_count`,
  `last_contacts_flat`, `last_flex_contact_count`, `last_flex_contacts_flat`,
  `evaluate_touch_grid_at_site`, `evaluate_tactile_taxels_at_site`), viewport, pose & copy-back studio parity
  (`body_pose`, `geom_pose`, `site_pose`, `camera_pose`, `camera_info_json`,
  `custom_data_json`, `body_jacobian_flat`, `site_jacobian_flat`,
  `site_jacobian_dot_flat`, `geom_jacobian_flat`, `subtree_com_jacobian_flat`,
  `subtree_angmom_matrix_flat`, `full_mass_matrix`, `solve_mass_matrix`,
  `bias_forces`, `inverse_dynamics_rne`, `export_mjcf`, `export_mjz`, `debug_scene_json` emitting
  live `StressTriangle` strain heatmaps, flex contact friction cones, pins, and
  drag arrows),
  `step_ctrl`, `step_ctrl_default`, `step_interactive_frame`,
  `set_paused`/`is_paused`/`request_single_step`/`set_speed_scale`,
  `history_len`/`history_cursor`/`scrub_history_to`/`scrub_history_by` (bounded
  0-ULP branch-on-resume rigid+deformable timeline scrubbing),
  `set_two_way_rigid_coupling`,
  `set_enable_self_collision`, `set_enable_flex_to_flex_contact`,
  `set_mocap_pose`/`reset_mocap_pose`, `qpos`/`qvel`/`link_poses_flat`/
  `evaluate_sensors` (deformable-aware `<touch>` + `<rangefinder>` + `<tactile>` + rigid sensors),
  delayed/multi-rate/noisy sensor bank controls (`has_delayed_sensors`,
  `configure_delayed_sensors`, `delayed_sensors`, `delayed_sensors_noisy`),
  `reset_to_neutral`/`reset_to_keyframe`,
  electromechanical joint drivetrain presets, shared DC battery bus & telemetry
  (`attach_drivetrain_preset`, `drivetrain_count`, `set_drivetrain_torque_command`,
  `set_drivetrain_current_command`, `set_drivetrain_pd_command`,
  `set_drivetrain_torque_feedback_pd_command`,
  `set_drivetrain_brake_hold`, `drivetrain_telemetry_json`,
  `attach_shared_dc_bus_preset`, `shared_dc_bus_telemetry_json` with timeline
  history reset), and
  0-ULP `checkpoint`/`restore`.

### Fixed-support instrument

With `performance`, `WasmPluckedBank.load(geometry, ports, seed)` admits the
112 × 13 SI wire rows and matching fixed-support table through
`fs_runtime::PluckedBank`. Four components advance the flexural
detents, spans, bridge projections and 128 board modes on one `fs-system`
clock. Call `key(midi, velocity, ranks)` before the next sample (36–91,
0–1, two-bit register mask). Zero velocity releases a key. Key 0 releases all.
`render(left, right)` accepts equal Float32 channels of up to 128 frames at
48 kHz with 3 Pa per full scale. `steps()` counts accepted samples.

`energies_j()` returns wire energy, board energy, drive work on each in
that order, physical dissipation, discarded tails and signed ledger defect.
The board is a one-way observation driven by an independent source. Support
losses already enter the span poles. The two work entries cannot be summed
as a player's work on a closed instrument. This path excludes moving supports,
finger-operated levers and the enclosed air of the full concert model.
Admission, command and step failures throw `RuntimeRefusal` JSON strings
with codes `bank-construction`, `bank-key` and `bank-render`. A cancelled
browser render terminates its worker and publishes no partial file.

## Invariants
Pure Rust (`#![forbid(unsafe_code)]`); delegates physics, lowering, energy accounting, and admission to `fs-runtime`, `fs-fsim`, `fs-system` and the opted-in physics owners. `slice_packs` validates pack counts (`<= MAX_PACKS = 128`), byte ranges, and exact consumption before forwarding to `AssemblyRuntime::load`.

## Error model
`WasmRuntime` refusals cross JS as canonical `RuntimeRefusal::to_json()` strings (`Err(String)` on fallible calls, `take_refusal()` once after `render_f32` halts with exact silence).

## Determinism class
Deterministic (`ExecMode::Deterministic`); `tests/runtime.test.mjs` verifies 0-ULP IEEE-754 parity against native `fs-runtime` on `forced_oscillator.fsim` (50 stepped frames, mid-run `set_input_by_name`, and `render_f32`).

## Cancellation behavior
Delegates to `AssemblyRuntime`'s private `CancelGate::new_clock_free()`; no `WasmRuntime` API requests cancellation, so every step ends in completion or a JSON refusal.

## Unsafe boundary
`#![forbid(unsafe_code)]`. Zero `unsafe` blocks.

## Feature flags
- Default (`default = []`): exposes `WasmRuntime` and `WasmCheckpoint` only (zero robotics deps).
- `performance` enables the offline `WasmPluckedBank` API. To compare the K.208
  keyboard and kernel, pass `--kernel <wasm-bindgen --target web output directory>`
  to the instrument lab's `tools/k208_build.mjs` with a fixed-support export.
- `gallery` enables the existing `fs-runtime` conduction, CHT, nuclear,
  aerodynamics and machine slices for Observatory assemblies. It adds no JavaScript API.
  Each draft still passes through the same kernel admission and refusal paths.
- `robotics`: enables `WasmRoboticsScene` and `WasmRoboticsCheckpoint` via `fs-runtime/robotics-import`.
- `robotics-flex`: enables `WasmFlexRoboticsScene` and `WasmFlexRoboticsCheckpoint` via `robotics` + `fs-runtime/robotics-flex`.
`wasm-bindgen` is confined to `cfg(target_arch = "wasm32")`.

## Conformance tests
Native unit tests in `src/lib.rs`, `src/robotics.rs`, and `src/robotics_flex.rs`, plus `node --test tests/runtime.test.mjs` and `node --test tests/robotics.test.mjs` against real `wasm-bindgen --target nodejs` builds across `default`, `robotics`, and `robotics-flex` feature sets.
- `tests/runtime.test.mjs` verifies dynamic descriptor lookup, bit-for-bit parity on `forced_oscillator.fsim`, `render_f32`, ledger closure, `drum_strike.fsim`, `elevator.fsim`, and halt/refusal once-delivery.
- `tests/robotics.test.mjs` verifies explicit feature-gate export boundaries (`default` vs `robotics` vs `robotics-flex`), step-by-step body pose and sensor channel parity against checked-in native Rust reference trajectories (`tests/fixtures/rigid_optimus_arm.xml` and `tests/fixtures/flex_optimus_sponge.xml`), 0-ULP same-instance checkpoint restore/replay and branch-on-resume, and canonical JSON refusal codes for malformed MJCF/URDF/`.mjz` imports, invalid controls, and cross-instance foreign checkpoints (`checkpoint-restore-refused` without state mutation).

## No-claim boundaries
Runtime transport only; scientific validity belongs to the admitted assembly and cards.
