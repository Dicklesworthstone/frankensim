#!/usr/bin/env bash
# IRP S1 structural subset, following material_sources.sh receipt conventions.
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)"
readonly REPO_ROOT
readonly BUILD_JOBS=2
readonly -a EIGEN_BINARIES=(nested_dissection direct_casebook parallel_windows cross_isa_golden modal_casebook)
readonly -a STRUCTURAL_BINARIES=(
  tet10 fs_solid_lib rod_dynamics shell_obstacle_course planar_outline arched_outline_shell
  hex visco_elements nested_dissection parallel_windows solid_parts tet_improve
  gmsh_high_order step_import shell_solid_crosscheck
  nonlinear_eigen fs_la_lib fs_bem_lib bem_loaded_plate_modes
  laminate_sections laminate_shell
)
readonly EIGEN_ALLOCATOR='glibc.malloc.hugetlb=1:glibc.malloc.arena_max=1'
readonly -a EXPECTED_TESTS=(
  g1_mms_orders_isotropic_and_rotated_orthotropic
  g1_curved_boundary_projection_reduces_geometry_error
  g2_cooks_membrane_plane_strain_equivalent
  g2_macneal_harder_straight_cantilever
  g1_free_free_bar_eigen_ladder
)
readonly REDUCE_TEST='reduce::reduce_tests::rl_005_tet10_cantilever_card'
# M1.1-W1a (modal ZOH core moved to fs-modal::time): the cap test and the bitwise witnesses it must not move.
readonly MODAL_TIME_TEST='g0_mode_cap_4096_admitted_4097_refused'
# M1.3-W2a linear orthotropic viscoelastic TET10 elements: the G1 Prony
# ladder and complex-stiffness checks, and the G3 rotation metamorphic.
readonly -a VISCO_TESTS=(
  g1_prony_ladder_modal_loss_certified
  g1_time_domain_element_force_matches_complex_stiffness
  g3_rotation_metamorphic
)
readonly -a ND_TESTS=(
  g0_nd_is_a_permutation_and_separators_separate
  g0_nd_deterministic_repeat_bitwise
  g0_nd_leaf_size_bounds
  g0_factor_budget_cap_and_cap_plus_one
  g1_nd_inertia_matches_analytic_3d_grid
)
readonly -a WINDOW_TESTS=(
  g1_parallel_windows_certified_and_thread_invariant
  g1_one_symbolic_analysis_serves_all_shifts
  g0_window_count_cap_and_cap_plus_one
  g4_cancellation_drains_and_returns_cancelled
)
readonly -a HEX_TESTS=(
  g1_roller_block_exact_p_modes_order
  g2_slender_square_bar_free_free_vs_timoshenko
  g3_hex27_vs_tet10_same_bar
)
readonly -a OUTLINE_TESTS=(
  g0_cdt_conforms_to_outline_and_holes
  g0_quality_bound
  g1_curved_outline_chord_ladder
)
readonly -a ARCHING_TESTS=(
  g0_arching_surface_from_parameters
  g1_plate_with_hole_modes_converge
  g1_annular_tensioned_film_matches_bessel_roots
)
# M1.3-W4: generated and imported solid parts reach audited, curved TET10 meshes.
readonly -a SOLID_PARTS_TESTS=(
  g1_undercut_bar_with_nodal_holes_from_parameters
  g1_bridge_outline_with_holes_extruded
  g0_profile_generator_is_deterministic_and_closed
  g0_refuses_self_intersecting_outline_and_missing_reference_state
  g0_policy_cap_and_cap_plus_one
)
readonly -a TET_IMPROVE_TESTS=(
  g0_flip23_valid_and_nonconvex_refused
  g0_flip32_removes_a_degree_three_edge
  g0_inverted_interior_vertex_is_untangled_and_boundary_frozen
  g0_refusals
)
readonly -a GMSH_TESTS=(
  g0_tet10_hex20_hex27_round_trip
  g0_midside_nodes_at_midpoints_pin_ordering
  g0_unknown_type_refuses
  g0_element_cap_and_cap_plus_one
  g1_imported_mesh_promotes_and_assembles
  g0_promotion_refuses_undeclared_and_unsupported
)
readonly STEP_TEST='g1_step_tessellation_reaches_volume_mesh'
# M1.2-W1c: MITC3+ and DKT against a TET10 reference on real spruce.
readonly -a CROSSCHECK_TESTS=(
  g0_symmetry_class_merge_recovers_full_model_spectrum
  g0_mac_pairing_refuses_ambiguous_pairs
  g1_3d_reference_ladder_converges
  g2_shear_shell_matches_3d_reference_2_to_8_khz
  g2_dkt_deviation_table_and_refusal_band
  g1_isotropic_thin_plate_three_way_agreement
)
readonly -a SHELL_TESTS=(
  g2_scordelis_lo_roof
  g2_pinched_cylinder_with_diaphragms
  g2_pinched_hemisphere_18deg_hole
  g2_pinched_hemisphere_full
  g2_obstacle_course_distorted_meshes
  g0_drilling_alpha_insensitivity
  report_dkt_rung_on_obstacle_course
)
readonly QUADRATIC_TEST=g1_beyn_matches_quadratic_dense_truth
readonly LAMBERT_TEST=g1_lambert_w_spectrum_has_a_live_exponential_quadrature_ladder
readonly -a COMPLEX_BEM_TESTS=(
  g0_positive_real_axis_is_original_operator_bitwise
  g1_complex_pulsating_sphere_converges_to_outgoing_analytic_impedance
)
readonly -a LOADED_PLATE_TESTS=(
  g2_source_owned_plate_pole_and_contour_agree_in_original_equations
  g1_panel_and_source_modal_axes_are_independent_and_live
)
# M1.1-W4b: geometrically exact Cosserat rod dynamics on SO(3)/SE(3).
readonly -a ROD_DYNAMICS_TESTS=(
  g1_end_moment_rollup_to_circle
  g2_bathe_bolourchi_45_degree_bend
  g0_g1_free_flight_energy_momentum
)
# M1.2-W7: laminate (layered) sections and varnish trend on orthotropic spruce shells.
readonly -a LAMINATE_SECTION_TESTS=(
  g0_single_layer_reduces_to_homogeneous_bitwise
  g0_symmetric_layup_has_zero_b
  g1_bimaterial_abd_closed_form
  g0_transverse_shear_from_layers
  g1_complex_abd_passivity
)
readonly -a LAMINATE_SHELL_TESTS=(
  g1_b_coupling_static_curvature
  g2_varnish_trend_schelleng_1968
)

list() {
  local test
  for test in "${EXPECTED_TESTS[@]}"; do printf 'fs-solid:tet10::%s\n' "$test"; done
  for test in "${VISCO_TESTS[@]}"; do printf 'fs-solid:visco_elements::%s\n' "$test"; done
  printf 'fs-solid:lib::%s\n' "$REDUCE_TEST"
  for test in "${HEX_TESTS[@]}"; do printf 'fs-solid:hex::%s\n' "$test"; done
  for test in "${SHELL_TESTS[@]}"; do printf 'fs-plate:shell_obstacle_course::%s\n' "$test"; done
  for test in "${OUTLINE_TESTS[@]}"; do printf 'fs-mesh:planar_outline::%s\n' "$test"; done
  for test in "${SOLID_PARTS_TESTS[@]}"; do printf 'fs-mesh:solid_parts::%s\n' "$test"; done
  for test in "${TET_IMPROVE_TESTS[@]}"; do printf 'fs-mesh:tet_improve::%s\n' "$test"; done
  for test in "${GMSH_TESTS[@]}"; do printf 'fs-io:gmsh_high_order::%s\n' "$test"; done
  printf 'fs-io:step_import::%s\n' "$STEP_TEST"
  for test in "${CROSSCHECK_TESTS[@]}"; do printf 'fs-couple:shell_solid_crosscheck::%s\n' "$test"; done
  for test in "${ARCHING_TESTS[@]}"; do printf 'fs-plate:arched_outline_shell::%s\n' "$test"; done
  for test in "${ND_TESTS[@]}" g1_nd_fill_beats_amd_on_3d_grids; do printf 'fs-sparse:nested_dissection::%s\n' "$test"; done
  for test in "${WINDOW_TESTS[@]}" g2_million_dof_window_timing_receipt report_elastic_p1_tet10_fill; do printf 'fs-modal:parallel_windows::%s\n' "$test"; done
  printf 'fs-modal:nonlinear_eigen::%s\n' "$QUADRATIC_TEST"
  printf 'fs-la:lib::nonlinear_eig::beyn::tests::%s\n' "$LAMBERT_TEST"
  for test in "${COMPLEX_BEM_TESTS[@]}"; do printf 'fs-bem:lib::helmholtz::laplace::complex::tests::%s\n' "$test"; done
  for test in "${LOADED_PLATE_TESTS[@]}"; do printf 'fs-couple:bem_loaded_plate_modes::%s\n' "$test"; done
  for test in "${ROD_DYNAMICS_TESTS[@]}"; do printf 'fs-solid:rod_dynamics::%s\n' "$test"; done
  for test in "${LAMINATE_SECTION_TESTS[@]}"; do printf 'fs-material:laminate_sections::laminate_section::%s\n' "$test"; done
  for test in "${LAMINATE_SHELL_TESTS[@]}"; do printf 'fs-plate:laminate_shell::%s\n' "$test"; done
  printf 'fs-modal:lib::time::tests::%s\n' "$MODAL_TIME_TEST"
  printf 'fs-couple:bakeoff_string::string_bakeoff_receipt_is_reproduced_and_golden_pinned\n'
  printf 'fs-couple:bakeoff_dispersion::committed_dispersion_receipt_decides_and_modal_rows_are_untouched\n'
  printf 'engine-piano:clone::a_copy_renders_what_the_original_would\n'
  printf 'engine-piano:audio_rate::factor_one_retains_the_original_pressure_and_float_bits\n'
}

check() {
  local test
  for test in "${ND_TESTS[@]}" g1_nd_fill_beats_amd_on_3d_grids; do
    grep -Fq "fn ${test}(" "${REPO_ROOT}/crates/fs-sparse/tests/nested_dissection.rs" || return 1
  done
  for test in "${WINDOW_TESTS[@]}" g2_million_dof_window_timing_receipt report_elastic_p1_tet10_fill; do
    grep -Fq "fn ${test}(" "${REPO_ROOT}/crates/fs-modal/tests/parallel_windows.rs" || return 1
  done
  for test in "${VISCO_TESTS[@]}"; do
    grep -Fq "fn ${test}(" "${REPO_ROOT}/crates/fs-solid/tests/visco_elements.rs" || {
      printf 'missing test: %s\n' "$test" >&2; return 1;
    }
  done
  for test in "${EXPECTED_TESTS[@]}"; do
    grep -Fq "fn ${test}(" "${REPO_ROOT}/crates/fs-solid/tests/tet10.rs" || {
      printf 'missing test: %s\n' "$test" >&2; return 1;
    }
  done
  grep -Fq 'fn rl_005_tet10_cantilever_card(' "${REPO_ROOT}/crates/fs-solid/src/reduce/tests.rs"
  for test in "${HEX_TESTS[@]}"; do
    grep -Fq "fn ${test}(" "${REPO_ROOT}/crates/fs-solid/tests/hex.rs" || return 1
  done
  for test in "${SHELL_TESTS[@]}"; do
    grep -Fq "fn ${test}(" "${REPO_ROOT}/crates/fs-plate/tests/shell_obstacle_course.rs" || {
      printf 'missing shell test: %s\n' "$test" >&2; return 1;
    }
  done
  for test in "${OUTLINE_TESTS[@]}"; do
    grep -Fq "fn ${test}(" "${REPO_ROOT}/crates/fs-mesh/tests/planar_outline.rs" || return 1
  done
  for test in "${ARCHING_TESTS[@]}"; do
    grep -Fq "fn ${test}(" "${REPO_ROOT}/crates/fs-plate/tests/arched_outline_shell.rs" || return 1
  done
  for test in "${SOLID_PARTS_TESTS[@]}"; do
    grep -Fq "fn ${test}(" "${REPO_ROOT}/crates/fs-mesh/tests/solid_parts.rs" || { printf 'missing test: %s\n' "$test" >&2; return 1; }
  done
  for test in "${TET_IMPROVE_TESTS[@]}"; do
    grep -Fq "fn ${test}(" "${REPO_ROOT}/crates/fs-mesh/tests/tet_improve.rs" || { printf 'missing test: %s\n' "$test" >&2; return 1; }
  done
  for test in "${GMSH_TESTS[@]}"; do
    grep -Fq "fn ${test}(" "${REPO_ROOT}/crates/fs-io/tests/gmsh_high_order.rs" || { printf 'missing test: %s\n' "$test" >&2; return 1; }
  done
  grep -Fq "fn ${STEP_TEST}(" "${REPO_ROOT}/crates/fs-io/tests/step_import.rs" || { printf 'missing test: %s\n' "$STEP_TEST" >&2; return 1; }
  for test in "${CROSSCHECK_TESTS[@]}"; do
    grep -Fq "fn ${test}(" "${REPO_ROOT}/crates/fs-couple/tests/shell_solid_crosscheck.rs" || { printf 'missing test: %s\n' "$test" >&2; return 1; }
  done
  grep -Fq "fn ${QUADRATIC_TEST}(" "${REPO_ROOT}/crates/fs-modal/tests/nonlinear_eigen.rs" || return 1
  grep -Fq "fn ${LAMBERT_TEST}(" "${REPO_ROOT}/crates/fs-la/src/nonlinear_eig/beyn_tests.rs" || return 1
  for test in "${COMPLEX_BEM_TESTS[@]}"; do
    grep -Fq "fn ${test}(" "${REPO_ROOT}/crates/fs-bem/src/helmholtz_complex/tests.rs" || { printf 'missing test: %s\n' "$test" >&2; return 1; }
  done
  for test in "${LOADED_PLATE_TESTS[@]}"; do
    grep -Fq "fn ${test}(" "${REPO_ROOT}/crates/fs-couple/tests/bem_loaded_plate_modes.rs" || { printf 'missing test: %s\n' "$test" >&2; return 1; }
  done
  for test in "${ROD_DYNAMICS_TESTS[@]}"; do
    grep -Fq "fn ${test}(" "${REPO_ROOT}/crates/fs-solid/tests/rod_dynamics.rs" || { printf 'missing rod_dynamics test: %s\n' "$test" >&2; return 1; }
  done
  for test in "${LAMINATE_SECTION_TESTS[@]}"; do
    grep -Fq "fn ${test}(" "${REPO_ROOT}/crates/fs-material/tests/laminate_section.rs" || { printf 'missing laminate_section test: %s\n' "$test" >&2; return 1; }
  done
  for test in "${LAMINATE_SHELL_TESTS[@]}"; do
    grep -Fq "fn ${test}(" "${REPO_ROOT}/crates/fs-plate/tests/laminate_shell.rs" || { printf 'missing laminate_shell test: %s\n' "$test" >&2; return 1; }
  done
  grep -Fq "fn ${MODAL_TIME_TEST}(" "${REPO_ROOT}/crates/fs-modal/src/time.rs" || { printf 'missing test: %s\n' "$MODAL_TIME_TEST" >&2; return 1; }
  grep -Fq 'fn string_bakeoff_receipt_is_reproduced_and_golden_pinned(' "${REPO_ROOT}/crates/fs-couple/tests/bakeoff_string.rs" || return 1
  grep -Fq 'fn committed_dispersion_receipt_decides_and_modal_rows_are_untouched(' "${REPO_ROOT}/crates/fs-couple/tests/bakeoff_dispersion.rs" || return 1
  grep -Fq 'fn a_copy_renders_what_the_original_would(' "${REPO_ROOT}/apps/instrument-lab/engine-piano/tests/clone.rs" || return 1
  grep -Fq 'fn factor_one_retains_the_original_pressure_and_float_bits(' "${REPO_ROOT}/apps/instrument-lab/engine-piano/tests/audio_rate.rs" || return 1
  printf 'IRP S1: solid, shell, outline, arching and solid-part cases present\n'
}

run() {
  check
  # This swarm uses central Linux verification. Never start a Cargo workload
  # on the disk-constrained Mac, including an accidental RCH local fallback.
  if [[ "$(uname -s)" == Darwin ]]; then
    printf 'IRP S1 --run belongs to the central Linux verification host\n' >&2
    return 2
  fi
  local bin_dir="${1:-}" output_dir started git_head host producer_exit=0 test missing=0
  output_dir="$(mktemp -d "${IRP_S1_RECEIPT_BASE:-${TMPDIR:-/tmp}}/frankensim-irp-s1.XXXXXX")"
  output_dir="$(cd "$output_dir" && pwd -P)"
  started="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  git_head="$(source_head)" || return $?
  host="$(uname -n)"
  printf 'IRP S1 live receipt: %s\n' "$output_dir"
  if [[ -n "$bin_dir" ]]; then
    bin_dir="$(cd "$bin_dir" && pwd -P)"
    for test in "${STRUCTURAL_BINARIES[@]}"; do
      if [[ ! -x "$bin_dir/$test" ]] || ! awk -v name="$test" '$2 == name { found=1 } END { exit !found }' "$bin_dir/SHA256SUMS"; then
        printf 'Missing checked structural executable %s\n' "$test" >&2
        return 2
      fi
    done
    (cd "$bin_dir" && sha256sum --strict -c SHA256SUMS)
    cp "$bin_dir/SHA256SUMS" "$output_dir/"
  fi
  printf 'host=%s\ngit_head=%s\nstarted_utc=%s\n' "$host" "$git_head" "$started" >"$output_dir/command.txt"
  export CARGO_BUILD_JOBS="$BUILD_JOBS"
  export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-${RCH_TARGET_BASE:-${TMPDIR:-/tmp}}/rch_target_frankensim_test}"
  cd "$REPO_ROOT"

  structural_stage() {
    local name="$1" binary="$2" profile="$3" package="$4" kind="$5" target="$6" status=0
    shift 6
    local -a command
    if [[ -n "$bin_dir" ]]; then binary="$bin_dir/$name"; fi
    if [[ -n "$binary" ]]; then
      command=("$binary")
    else
      command=("${CARGO:-cargo}" test --locked -j "$BUILD_JOBS" -p "$package")
      if [[ "$profile" == release ]]; then command+=(--release); fi
      command+=("$kind")
      if [[ -n "$target" ]]; then command+=("$target"); fi
      command+=(--)
    fi
    command+=(--exact --test-threads=1 --show-output "$@")
    # AGENTS.md RULE 1.1: every stage runs under a wall limit of one hour or less.
    local -a limit=()
    if command -v timeout >/dev/null 2>&1; then limit=(timeout "${IRP_S1_STAGE_TIMEOUT_S:-3500}"); fi
    { printf '%q ' ${limit[@]+"${limit[@]}"} "${command[@]}"; printf '\n'; } >>"$output_dir/command.txt"
    ${limit[@]+"${limit[@]}"} "${command[@]}" >>"$output_dir/stdout.log" 2>>"$output_dir/stderr.log" || status=$?
    printf 'IRP S1 stage %s exit=%s\n' "$name" "$status"
    if [[ "$status" -ne 0 ]]; then producer_exit="$status"; fi
  }

  structural_stage tet10 "${IRP_S1_TET10_BIN:-}" debug fs-solid --test tet10 "${EXPECTED_TESTS[@]}"
  structural_stage fs_solid_lib "${IRP_S1_LIB_BIN:-}" debug fs-solid --lib '' "$REDUCE_TEST"
  structural_stage shell_obstacle_course "${IRP_S1_SHELL_BIN:-}" debug fs-plate --test shell_obstacle_course "${SHELL_TESTS[@]}"
  structural_stage planar_outline "${IRP_S1_OUTLINE_BIN:-}" debug fs-mesh --test planar_outline "${OUTLINE_TESTS[@]}"
  structural_stage arched_outline_shell "${IRP_S1_ARCHING_BIN:-}" debug fs-plate --test arched_outline_shell "${ARCHING_TESTS[@]}"
  structural_stage hex "${IRP_S1_HEX_BIN:-}" debug fs-solid --test hex "${HEX_TESTS[@]}"
  structural_stage visco_elements "${IRP_S1_VISCO_BIN:-}" release fs-solid --test visco_elements "${VISCO_TESTS[@]}"
  structural_stage nested_dissection '' debug fs-sparse --test nested_dissection "${ND_TESTS[@]}"
  structural_stage parallel_windows '' debug fs-modal --test parallel_windows "${WINDOW_TESTS[@]}"
  # These ladders require release optimization even with no staged executable.
  structural_stage solid_parts '' release fs-mesh --test solid_parts "${SOLID_PARTS_TESTS[@]}"
  structural_stage tet_improve '' release fs-mesh --test tet_improve "${TET_IMPROVE_TESTS[@]}"
  structural_stage gmsh_high_order '' debug fs-io --test gmsh_high_order "${GMSH_TESTS[@]}"
  structural_stage step_import '' debug fs-io --test step_import "$STEP_TEST"
  structural_stage shell_solid_crosscheck '' release fs-couple --test shell_solid_crosscheck "${CROSSCHECK_TESTS[@]}"
  structural_stage nonlinear_eigen '' release fs-modal --test nonlinear_eigen "$QUADRATIC_TEST"
  local lambert="nonlinear_eig::beyn::tests::$LAMBERT_TEST"
  local -a complex_bem=("${COMPLEX_BEM_TESTS[@]/#/helmholtz::laplace::complex::tests::}")
  structural_stage fs_la_lib '' release fs-la --lib '' "$lambert"
  structural_stage fs_bem_lib '' release fs-bem --lib '' "${complex_bem[@]}"
  structural_stage bem_loaded_plate_modes '' release fs-couple --test bem_loaded_plate_modes "${LOADED_PLATE_TESTS[@]}"
  structural_stage rod_dynamics "${IRP_S1_ROD_DYNAMICS_BIN:-}" release fs-solid --test rod_dynamics "${ROD_DYNAMICS_TESTS[@]}"
  local -a laminate_sections=("${LAMINATE_SECTION_TESTS[@]/#/laminate_section::}")
  structural_stage laminate_sections '' debug fs-material --test laminate_sections "${laminate_sections[@]}"
  structural_stage laminate_shell '' debug fs-plate --test laminate_shell "${LAMINATE_SHELL_TESTS[@]}"

  for test in "${ND_TESTS[@]}" "${WINDOW_TESTS[@]}" "${SOLID_PARTS_TESTS[@]}" "${TET_IMPROVE_TESTS[@]}" "${GMSH_TESTS[@]}" "$STEP_TEST" "${CROSSCHECK_TESTS[@]}" "$QUADRATIC_TEST" "$lambert" "${complex_bem[@]}" "${LOADED_PLATE_TESTS[@]}" "${ROD_DYNAMICS_TESTS[@]}" "${laminate_sections[@]}" "${LAMINATE_SHELL_TESTS[@]}"; do
    if ! grep -Fqx "test ${test} ... ok" "${output_dir}/stdout.log" "${output_dir}/stderr.log"; then missing=1; fi
  done
  for test in "${EXPECTED_TESTS[@]}" "${VISCO_TESTS[@]}" "$REDUCE_TEST" "${SHELL_TESTS[@]}" "${OUTLINE_TESTS[@]}" "${ARCHING_TESTS[@]}" "${HEX_TESTS[@]}"; do
    if ! grep -Fqx "test ${test} ... ok" "${output_dir}/stdout.log" "${output_dir}/stderr.log"; then
      printf 'missing or failed: %s\n' "$test" >&2; missing=1
    fi
  done
  if ! grep -Eq '^test result: ok\. [1-9][0-9]* passed' "${output_dir}/stdout.log" "${output_dir}/stderr.log"; then missing=1; fi
  python3 -I - "$output_dir" "$host" "$git_head" "$started" "$producer_exit" "$missing" \
    "$QUADRATIC_TEST" "$LAMBERT_TEST" "${COMPLEX_BEM_TESTS[@]}" "${LOADED_PLATE_TESTS[@]}" <<'PY'
import datetime
import json
import pathlib
import sys
directory = pathlib.Path(sys.argv[1])
host, head, started = sys.argv[2:5]
producer_exit, missing = map(int, sys.argv[5:7])
nonlinear_expected = set(sys.argv[7:])
command = (directory / "command.txt").read_text()
events = []
for name in ("stdout.log", "stderr.log"):
    for line in (directory / name).read_text(errors="replace").splitlines():
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if not isinstance(row, dict) or row.get("suite") != "irp-s1":
            continue
        row.update(host=host, git_head=head, command=command,
                   utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
        events.append(row)
with (directory / "events.jsonl").open("w") as output:
    for event in events:
        output.write(json.dumps(event, allow_nan=False) + "\n")
nonlinear_tests = [
    row.get("test") for row in events
    if row.get("bead") == "M1.5-W2" and row.get("verdict") == "pass"
]
if len(nonlinear_tests) != len(nonlinear_expected) or set(nonlinear_tests) != nonlinear_expected:
    print("missing or duplicate nonlinear evidence", file=sys.stderr)
    missing = 1
passed = producer_exit == 0 and missing == 0 and bool(events)
summary = dict(schema="frankensim.irp-s1-structures.e2e.v1", host=host,
               git_head=head, started_utc=started, producer_exit=producer_exit,
               missing_or_failed=missing, events=len(events),
               command_file="command.txt", stdout_log="stdout.log",
               stderr_log="stderr.log", events_log="events.jsonl",
               verdict="pass" if passed else "failed")
(directory / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
sys.exit(0 if passed else 1)
PY
}

# M1.1-W1a lift-parity stage. Runs each declared render command from binaries built at ONE commit and prints one JSON line per
# fixture. Run it at the parent export and at the change commit on the same host, then compare with --compare.
#   IRP_S1_MUSIC_RENDER_BIN  music_render        IRP_S1_GRAND_PIANO_BIN  grand_piano example
#   IRP_S1_PIANO_RENDER_BIN  engine-piano render example
renders() {
  local out="${1:?usage: $0 --renders OUT.jsonl}"
  [[ "$(uname -s)" != Darwin ]] || { echo 'IRP S1 --renders belongs to the central Linux verification host' >&2; return 2; }
  local music="${IRP_S1_MUSIC_RENDER_BIN:?set IRP_S1_MUSIC_RENDER_BIN}" piano="${IRP_S1_GRAND_PIANO_BIN:?set IRP_S1_GRAND_PIANO_BIN}"
  local live="${IRP_S1_PIANO_RENDER_BIN:?set IRP_S1_PIANO_RENDER_BIN}" work head host
  work="$(mktemp -d "${IRP_S1_RECEIPT_BASE:-${TMPDIR:-/tmp}}/frankensim-irp-s1-renders.XXXXXX")"
  head="$(git -C "$REPO_ROOT" rev-parse HEAD 2>/dev/null || echo unknown)"
  host="$(uname -n)"
  : >"$out"
  printf '0,note_on,60,2.5\n192000,note_off,60,0\n' >"$work/c4_held.csv"
  emit() {
    local fixture="$1" wav="$2" started="$3"; shift 3
    python3 -I - "$fixture" "$wav" "$started" "$head" "$host" "$*" >>"$out" <<'PY'
import hashlib, json, os, sys, time
fixture, wav, started, head, host, command = sys.argv[1:7]
data = open(wav, 'rb').read() if os.path.exists(wav) else b''
row = dict(suite='irp-s1', bead='M1.1-W1a', fixture=fixture, command=command, wav_sha256=hashlib.sha256(data).hexdigest(),
           bytes=len(data), seconds=round(time.time() - float(started), 3), host=host, git_head=head)
side = os.path.splitext(wav)[0] + '.provenance.json'
if os.path.exists(side):
    row['wav_blake3'] = json.load(open(side)).get('wav_blake3')
print(json.dumps(row, allow_nan=False))
PY
  }
  local t
  t="$(date +%s.%N)"; "$music" string "$work/string.wav" --seconds 0.25 >/dev/null; emit music-string "$work/string.wav" "$t" "$music" string --seconds 0.25
  t="$(date +%s.%N)"; "$piano" --note 69 --duration 0.1 --modes 12 --render "$work/piano-smoke.wav" >/dev/null; emit piano-smoke "$work/piano-smoke.wav" "$t" "$piano" --note 69 --duration 0.1 --modes 12
  t="$(date +%s.%N)"; "$live" "$work/c4_held.csv" 5 "$work/c4_held.wav" >/dev/null; emit c4_held-r32 "$work/c4_held.wav" "$t" "$live" c4_held.csv 5
}

# Compares two --renders outputs fixture by fixture: identical or drifted. Any drift (or a missing fixture) fails; it is never re-baselined.
compare() {
  python3 -I - "${1:?usage: $0 --compare BEFORE.jsonl AFTER.jsonl}" "${2:?usage: $0 --compare BEFORE.jsonl AFTER.jsonl}" <<'PY'
import json, sys
def load(path):
    rows = {}
    for line in open(path):
        line = line.strip()
        if line:
            row = json.loads(line)
            rows[row['fixture']] = row
    return rows
before, after = load(sys.argv[1]), load(sys.argv[2])
bad = 0
for fixture in sorted(set(before) | set(after)):
    a, b = before.get(fixture), after.get(fixture)
    same = bool(a and b and a['wav_sha256'] == b['wav_sha256'] and a.get('wav_blake3') == b.get('wav_blake3') and a['bytes'] == b['bytes'] and a['bytes'] > 0)
    bad += not same
    print(json.dumps(dict(fixture=fixture, before=a and a['wav_sha256'], after=b and b['wav_sha256'], verdict='identical' if same else 'drifted')))
sys.exit(1 if bad else 0)
PY
}

source_head() {
  local head
  head="$(git -C "$REPO_ROOT" rev-parse --verify HEAD 2>/dev/null || printf '%s' "${IRP_S1_SOURCE_HEAD:-}")"
  [[ "$head" =~ ^[0-9a-f]{40}$ ]] || { printf 'Record the source base HEAD with IRP_S1_SOURCE_HEAD for a Linux source export\n' >&2; return 2; }
  printf '%s\n' "$head"
}

capped_eigen_command() {
  local cpu_quota="$1"
  shift
  # Expansions inside bash -c belong to the process in the scope.
  # shellcheck disable=SC2016
  systemd-run --user --scope --quiet -p MemoryMax=16G -p MemorySwapMax=0 \
    -p "CPUQuota=$cpu_quota" -p OOMPolicy=continue bash -c '
      set -euo pipefail
      group="$(awk -F: '\''$1 == "0" { print $3 }'\'' /proc/self/cgroup)"
      test -n "$group"
      ledger="/sys/fs/cgroup$group"
      memory="$(cat "$ledger/memory.max")"
      swap="$(cat "$ledger/memory.swap.max")"
      printf "memory.max=%s memory.swap.max=%s\n" "$memory" "$swap"
      test "$memory" = 17179869184
      test "$swap" = 0
      printf "command="
      printf "%q " "$@"
      printf "\n"
      status=0
      /usr/bin/time -f "wall_s=%e user_s=%U sys_s=%S max_rss_kib=%M" \
        timeout -k 5 3500 "$@" || status=$?
      printf "runner_exit=%s memory.peak=%s\n" "$status" "$(cat "$ledger/memory.peak")"
      cat "$ledger/memory.events"
      test "$status" -eq 0 || exit "$status"
      awk '\''($1 == "oom" || $1 == "oom_kill") && $2 != 0 { failed=1 } END { exit failed }'\'' "$ledger/memory.events"
    ' irp-s1 "$@"
}

build_eigen_scale() {
  local bin_dir="${1:?pass a new output directory}" head name
  [[ "$(uname -s)" == Linux ]] || { printf 'Build IRP .67 on a Linux verification worker\n' >&2; return 2; }
  head="$(source_head)" || return $?
  mkdir "$bin_dir"
  bin_dir="$(cd "$bin_dir" && pwd -P)"
  cd "$REPO_ROOT"
  {
    printf 'source_base_head=%s\n' "$head"
    sha256sum Cargo.lock .cargo/config.toml crates/fs-sparse/src/direct.rs \
      crates/fs-sparse/src/fma/mod.rs crates/fs-modal/src/lib.rs \
      crates/fs-modal/src/windows.rs crates/fs-modal/tests/parallel_windows.rs
    "${RUSTC:-rustc}" -vV
  } >"$bin_dir/build-info.txt"
  local -a targets=()
  for name in "${EIGEN_BINARIES[@]}"; do targets+=(--test "$name"); done
  # This profile matches the release optimization level used for the capped
  # scale run and bounds compiler parallelism and link memory.
  capped_eigen_command 400% env CARGO_PROFILE_RELEASE_DEBUG=0 CARGO_PROFILE_RELEASE_LTO=false \
    CARGO_PROFILE_RELEASE_CODEGEN_UNITS=4 RUSTFLAGS='-Z threads=2 -Z no-parallel-backend' \
    "${CARGO:-cargo}" test --release --locked -j "$BUILD_JOBS" -p fs-sparse -p fs-modal \
    "${targets[@]}" --no-run --message-format=json 2>&1 | tee "$bin_dir/build.log"
  python3 -I - "$bin_dir" "${EIGEN_BINARIES[@]}" <<'PY'
import json
import pathlib
import shutil
import sys

directory = pathlib.Path(sys.argv[1])
expected = set(sys.argv[2:])
found = {}
for line in (directory / "build.log").read_text().splitlines():
    if not line.startswith("{"):
        continue
    row = json.loads(line)
    target = row.get("target", {})
    name = target.get("name")
    if row.get("reason") == "compiler-artifact" and row.get("executable") and name in expected and "test" in target.get("kind", []):
        if name in found:
            sys.exit(f"multiple executables for {name}")
        found[name] = row["executable"]
if set(found) != expected:
    sys.exit(f"missing release executables: {sorted(expected - set(found))}")
for name, path in found.items():
    shutil.copy2(path, directory / name)
PY
  (cd "$bin_dir" && sha256sum "${EIGEN_BINARIES[@]}" build-info.txt > SHA256SUMS)
}

run_eigen_scale() {
  local bin_dir="${1:-}" output_dir name host cpu="${IRP_S1_EIGEN_CPU:-20}"
  host="$(hostname -s)"
  if [[ "$(uname -s)" != Linux || "$host" != thinkstation1 ]]; then
    printf 'Run the IRP .67 scale fixtures on ts1 (thinkstation1)\n' >&2
    return 2
  fi
  [[ "$cpu" =~ ^[0-9]+$ ]] || { printf 'IRP_S1_EIGEN_CPU must select one CPU\n' >&2; return 2; }
  output_dir="$(mktemp -d "${IRP_S1_RECEIPT_BASE:-${TMPDIR:-/tmp}}/frankensim-irp-s1-eigen.XXXXXX")"
  printf 'IRP .67 release receipts: %s\n' "$output_dir"
  if [[ -z "$bin_dir" ]]; then
    bin_dir="$output_dir/binaries"
    build_eigen_scale "$bin_dir"
  fi
  bin_dir="$(cd "$bin_dir" && pwd -P)"
  (cd "$bin_dir" && sha256sum -c SHA256SUMS)
  cp "$bin_dir/build-info.txt" "$bin_dir/SHA256SUMS" "$output_dir/"
  local -a tests
  for name in "${EIGEN_BINARIES[@]}"; do
    tests=(--nocapture --test-threads 1)
    if [[ "$name" == parallel_windows ]]; then tests+=(--skip g2_million_dof_window_timing_receipt); fi
    capped_eigen_command 800% env "HOSTNAME=$host" "$bin_dir/$name" "${tests[@]}" 2>&1 | tee "$output_dir/$name.log"
  done
  capped_eigen_command 100% taskset -c "$cpu" env "HOSTNAME=$host" "GLIBC_TUNABLES=$EIGEN_ALLOCATOR" \
    "$bin_dir/parallel_windows" --exact g2_million_dof_window_timing_receipt \
    --test-threads 1 --nocapture 2>&1 | tee "$output_dir/windows-scale.log"
  python3 -I - "$output_dir" "${EIGEN_BINARIES[@]}" <<'PY'
import json
import math
import pathlib
import platform
import re
import sys

out = pathlib.Path(sys.argv[1])
base_head = (out / "build-info.txt").read_text().splitlines()[0].split("=", 1)[1]
rows = []
for name in [*sys.argv[2:], "windows-scale"]:
    text = (out / (name + ".log")).read_text()
    assert re.search(r"^test result: ok\. [1-9][0-9]* passed", text, re.M), name
    run = re.search(r"^runner_exit=0 memory\.peak=(\d+)$", text, re.M)
    elapsed = re.search(r"^wall_s=(\d+(?:\.\d+)?) ", text, re.M)
    assert run and elapsed and 0 < int(run[1]) <= 16 * 1024**3 and float(elapsed[1]) <= 3600, name
    assert "memory.max=17179869184 memory.swap.max=0" in text, name
    assert all(re.search(rf"^{event} 0$", text, re.M) for event in ("oom", "oom_kill")), name
    for line in text.splitlines():
        at = line.find('{"suite":"irp-s1"')
        if at < 0:
            continue
        row = json.loads(line[at:])
        row.update(source_base_head=base_head, host=platform.node(), profile="release",
                   native_exit_code=0, peak_charged_bytes=int(run[1]), process_wall_s=float(elapsed[1]))
        rows.append(row)
nd = [row for row in rows if row.get("test") == "g1_nd_fill_beats_amd_on_3d_grids"]
assert sorted(row["inputs"]["n"] for row in nd) == [27000, 91125, 216000]
assert all(row["verdict"] == "pass" for row in nd)
assert len([row for row in rows if row.get("test") == "report_elastic_p1_tet10_fill"]) == 4
scale = [row for row in rows if row.get("test") == "g2_million_dof_window_timing_receipt"]
assert sorted(row["inputs"]["fixture"] for row in scale) == ["elastic-block-1e5", "grid3d-1e6"]
for row in scale:
    fixture, n = row["inputs"]["fixture"], row["inputs"]["n"]
    assert n == (1000000 if fixture == "grid3d-1e6" else 104544), fixture
    counts = row["observed"]["counts"]
    assert sum(counts) > 0 and (fixture != "grid3d-1e6" or counts == [1]), fixture
    assert row["observed"]["peak_bytes"] <= row["inputs"]["memory_budget_bytes"], fixture
    halfwidth = row["observed"]["max_rel_halfwidth"]
    assert row["verdict"] == "pass" and math.isfinite(halfwidth) and 0 <= halfwidth <= 1e-8, fixture
    assert row["receipt"]["endpoint_factorizations"] == 2 and row["receipt"]["pencil_symbolic_analyses"] == 1, fixture
with (out / "events.jsonl").open("x") as f:
    for row in rows:
        f.write(json.dumps(row, allow_nan=False) + "\n")
PY
}

case "${1:---check}" in
  --list) list ;;
  --check) check ;;
  --run) run "${2:-}" ;;
  --build-eigen-scale) build_eigen_scale "${2:-}" ;;
  --run-eigen-scale) run_eigen_scale "${2:-}" ;;
  --renders) renders "${2:-}" ;;
  --compare) compare "${2:-}" "${3:-}" ;;
  *) printf 'usage: %s [--list|--check|--run [BIN_DIR]|--build-eigen-scale BIN_DIR|--run-eigen-scale [BIN_DIR]|--renders OUT.jsonl|--compare BEFORE.jsonl AFTER.jsonl]\n' "$0" >&2; exit 2 ;;
esac
