#!/usr/bin/env bash
# Focused source-pack compiler/store/consumer E2E receipt.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)"
readonly REPO_ROOT
MATERIAL_SOURCE_HOST="$(uname -n)"
MATERIAL_SOURCE_GIT_HEAD="$(git -C "$REPO_ROOT" rev-parse HEAD)"
readonly MATERIAL_SOURCE_HOST MATERIAL_SOURCE_GIT_HEAD
readonly -a PACK_TESTS=(
  "g2_g3_redigitized_metal_source_bounds_reach_consumers"
  "g2_cli_compiles_irp_brass_alloy_temper_tranche_with_derived_gates"
  "g2_horn_treatment_drives_the_modal_bell_section"
  "g2_c2600_h_keeps_the_heating_resonances_and_decay_paired"
  "g1_g3_permair_s5_reproduces_the_tensile_hold_from_a_reopened_card"
  "g1_g3_hongda_foam_reproduces_the_measured_compression_path"
  "g1_g3_template_stripped_gold_and_silver_reach_conductor_fresnel"
  "g1_g3_water_transfers_thawed_liquid_to_steam_and_back"
  "g2_plated_brass_coupon_carries_load_in_two_separate_layers"
  "g2_braided_cord_extension_is_one_catalogue_point"
  "common_material_acquisition::g1_g3_sourced_nasa9_mixture_reaches_duct_radiation_cavity"
  "common_material_acquisition::g2_g3_sourced_nasa9_species_match_janaf"
  "common_material_acquisition::g2_sourced_humid_air_sound_speed_vs_cramer"
  "common_material_acquisition::g3_sourced_thermochemical_record_parses_through_shared_gas_reader"
  "common_material_acquisition::g0_g3_cryogenic_aluminum_copper_curves_and_discovery"
  "common_material_acquisition::g0_g3_iapws_liquid_water_curves_and_discovery"
  "common_material_acquisition::g1_g3_sourced_water_conduction_at_two_states"
  "common_material_acquisition::g1_g3_sourced_liquid_water_enthalpy_heating"
  "common_material_acquisition::g1_g3_sourced_stainless_store_to_conduction"
  "common_material_acquisition::g1_g3_sourced_warm_316_reaches_conduction"
  "common_material_acquisition::g0_g3_stainless_thermomechanical_envelope"
  "common_material_acquisition::g1_g3_sourced_silicon_tensor_reaches_oriented_solid"
  "common_material_acquisition::g1_g3_sourced_fpl_tonewood_ratios_reach_orthotropic_state"
  "common_material_acquisition::g1_g3_sourced_dry_air_reaches_acoustic_loss"
  "common_material_acquisition::g1_g3_sourced_metal_profiles_reach_thermoelastic_plate"
  "common_material_acquisition::g1_g3_sourced_conductors_reach_circuit_dissipation"
  "common_material_acquisition::g1_g3_sourced_humid_air_reaches_acoustic_transport"
  "common_material_acquisition::g1_g3_sourced_glycols_reach_heat_and_flow"
  "common_material_acquisition::g1_g3_sourced_mineral_oil_reaches_heat_and_flow"
  "common_material_acquisition::g0_g3_sourced_ensinger_tecafine_pe300_natural_2017_observations"
  "glass_reference::g1_g3_glass_reference_profiles_reach_heat"
  "glass_reference::g1_g3_veer_glass_failure_ranks_retain_protocol_and_reading_bounds"
  "glass_reference::g1_g3_borofloat_spectrum_reaches_the_slab_and_cie_observer"
  "common_material_acquisition::g1_g3_source_card_slab_proteus_pp"
  "common_material_acquisition::g1_g3_polymer_reference_comparison_reaches_heat"
  "common_material_acquisition::g1_g3_housing_polymers_source_card_slab"
)

TEST_DIR=xtask/tests
if [[ "${1:-}" == --store ]]; then
  TEST_DIR=crates/fs-matdb-store/tests
  case "${2:-}" in
    asphalt)
      readonly TEST_SUITE=asphalt_pavement_b12
      readonly -a EXPECTED_TESTS=(b12_store_reopen_discover_separates_binder_and_pavement_mixture_states
        b12_pg58s28_binder_aging_wlf_prony_fit_vs_heldout_and_extrapolation_refusal
        b12_ac16_pavement_mixture_prony_wlf_frequency_convention_and_thermal_ramp
        b12_thermal_envelope_pavement_steady_transient_and_missing_cp_refusals
        b12_moisture_air_voids_gradation_and_compaction_state_discipline) ;;
    elastomers)
      readonly TEST_SUITE=compliant_elastomers_tpu_p10
      readonly -a EXPECTED_TESTS=(p10_store_reopen_tpu_prony_unilateral_elastomer_contact_and_recovery
        p10_nr50_nr60_hysteresis_nbr_compatibility_separation_tpu_anisotropy_and_refusals
        p10_neoprene_cr45_cr60_and_nbr45_prony_contact_harmonic_and_refusals
        p10_sbr_hyperelastic_identifiability_payne_and_nr_sbr_plate_modes) ;;
    geotech)
      readonly TEST_SUITE=geotech_granite_quartz_b13
      readonly -a EXPECTED_TESTS=(b13_store_reopen_granite_dkt_fem_and_ordered_glass_granite_impact_restitution
        b13_quartz_anisotropic_thermal_sdirk2_shomate_caloric_and_phase_limit_refusals) ;;
    aerospace)
      readonly TEST_SUITE=aerospace_refractory_metals_m09
      readonly -a EXPECTED_TESTS=(m09_store_reopen_specific_stiffness_dkt_fem_and_az31b_vacuum_contact_wall
        m09_nonlinear_kirchhoff_transient_cryogenic_incandescent_tungsten_and_refusals) ;;
    precious)
      readonly TEST_SUITE=precious_metals_m10
      readonly -a EXPECTED_TESTS=(m10_store_reopen_silver_cubic_anisotropy_dkt_fem_and_precious_metal_mechanics
        m10_thermal_kirchhoff_caloric_thermochemistry_and_refusals) ;;
    solder)
      readonly TEST_SUITE=solder_phase_creep_a02
      readonly -a EXPECTED_TESTS=(a02_store_reopen_sac305_and_sn63pb37_phase_transitions_and_heating_vs_cooling_hysteresis
        a02_sn63pb37_mei_shear_holds_keep_the_measured_stress_and_temperature_together
        a02_hsu2013_sac305_shear_and_tensile_creep_history_diagnostic_fit_and_refusals) ;;
    adhesives)
      readonly TEST_SUITE=adhesives_sealants_a03
      readonly -a EXPECTED_TESTS=(a03_store_reopen_cured_epoxy_volkersen_lap_joint_moisture_and_bulk_vs_joint_refusals
        a03_silicone_dma_ordered_shear_interface_and_bondline_thermal_conduction) ;;
    magnets)
      readonly TEST_SUITE=magnetic_materials_m12
      readonly -a EXPECTED_TESTS=(m12_electrical_steel_three_m19_decks_non_fusion_and_steinmetz_loss_separation
        m12_permanent_magnets_hot_n42_vs_cold_y30_source_conflict_and_eq2_identity) ;;
    polyolefins)
      readonly TEST_SUITE=polyolefin_pvc_p04
      readonly -a EXPECTED_TESTS=(p04_store_reopen_rigid_pvcu_vs_ldpe_plate_modes_dsc_and_cellular_pvc_separation
        p04_pvc_cable_nonlinear_kirchhoff_fsri_ldpe_pvc_vinyl_transient_and_abbasgholi_polyolefins) ;;
    steels)
      readonly TEST_SUITE=structural_steels_m05
      readonly -a EXPECTED_TESTS=(m05_store_reopen_a572_a500_a615_discovery_rate_elevation_and_rebar_flexural_capacity
        m05_uniaxial_j2_loading_unloading_hardening_work_balance_and_refusals) ;;
    mild_steels)
      readonly TEST_SUITE=mild_steels_m04
      readonly -a EXPECTED_TESTS=(m04_a36_and_1018_reopen_convert_units_and_enforce_process_isolation
        m04_plate_bending_and_modal_substitution_across_a36_1018_and_nist_temperature
        m04_thermal_conduction_transient_substitution_and_missing_density_refusal
        m04_primary_a36_plate_spec_vs_cert_vs_coupon_plasticity_and_ornl_cte
        m04_primary_1018_cold_drawn_bar_j2_plasticity_and_lcf_coffin_manson) ;;
    brass_bronze)
      readonly TEST_SUITE=brass_bronze_m08
      readonly -a EXPECTED_TESTS=(m08_store_reopen_discover_four_alloys_and_damping_isolation
        m08_plate_bending_modal_and_thermal_expansion_across_c26000_c28000_c51000_c93200
        m08_thermal_kirchhoff_conduction_transient_diffusion_and_missing_cp_refusals
        m08_bearing_bronze_ordered_interfaces_lubrication_contrast_and_bulk_friction_refusals) ;;
    soft_sheets)
      readonly TEST_SUITE=soft_sheets_felt_leather_a07
      readonly -a EXPECTED_TESTS=(a07a_leather_permair_s5_tensile_hold_energy_balance_heldout_series_and_refusals
        a07_wool_and_hammer_felt_hysteresis_loops_areal_density_and_rate_refusals
        a07_glass_fabric_polyester_anisotropic_conduction_and_cryogenic_expansion
        a07_cotton_woven_fast_and_kes_orthotropic_bending_dkt_hysteresis_and_refusals
        a07_polyester_woven_high_tenacity_and_cft_aging_mechanics_and_refusals) ;;
    pcb)
      readonly TEST_SUITE=pcb_electrothermal_a08
      readonly -a EXPECTED_TESTS=(a08_store_reopen_coupled_pcb_conductor_solder_adhesive_contrast_and_expansion
        a08_ordered_copper_contact_interface_epoxy828_and_pcb_stackup_homogenization
        a08_refusals_overheating_ood_swapped_interface_and_incompatible_construction) ;;
    glass)
      readonly TEST_SUITE=glass_optics_fracture_b02
      readonly -a EXPECTED_TESTS=(b02_store_reopen_borofloat_dispersion_and_glass_plate_flexure_vs_veer_fracture_treatments
        b02_glass_nonlinear_kirchhoff_conduction_transient_and_thermal_shock_contrast) ;;
    rubber_contact)
      TEST_DIR=xtask/tests
      readonly TEST_SUITE=rubber_contact_p12
      readonly -a EXPECTED_TESTS=(p12_store_reopen_discovery_and_bulk_elastomer_unilateral_contact_cycle
        p12_ordered_rouleau_wlf_shear_interface_from_reopened_store
        p12_ordered_sandeep_glass_rubber_impact_from_reopened_store
        p12_refusals_swapped_counterface_wrong_compound_and_out_of_domain) ;;
    electronics)
      readonly TEST_SUITE=alumina_silicon_a04
      readonly -a EXPECTED_TESTS=(a04_store_reopen_silicon_cubic_anisotropy_dkt_fem_and_alumina_bilayer_thermal_bow
        a04_si_alumina_nonlinear_thermal_stack_shomate_caloric_and_munro_gap_refusal) ;;
    laminates)
      readonly TEST_SUITE=laminate_composites_a05
      readonly -a EXPECTED_TESTS=(a05_store_reopen_cfrp_im7_8552_layup_rotation_dkt_fem_and_deterministic_replay
        a05_store_reopen_gfrp_s2_glass_dry_vs_hot_wet_bracket_expansion_and_refusals) ;;
    plywood)
      readonly TEST_SUITE=plywood_osb_panels_b04
      readonly -a EXPECTED_TESTS=(b04_store_reopen_plywood_and_osb_directional_strips_layup_anisotropy_and_refusals
        b04_plywood_and_osb_moisture_steady_and_fsri_sdirk2_transient_thermal) ;;
    mdf)
      readonly TEST_SUITE=mdf_particleboard_b06
      readonly -a EXPECTED_TESTS=(b06_store_reopen_mdf_and_particleboard_flexural_wet_boil_degradation_and_refusals
        b06_fsri_dried_vs_unconditioned_mdf_particleboard_and_egger_thermal_envelope) ;;
    lumber)
      readonly TEST_SUITE=lumber_douglas_fir_pine_b03
      readonly -a EXPECTED_TESTS=(b03_store_reopen_douglas_fir_and_loblolly_pine_orthotropic_dkt_fem_and_shrinkage
        b03_lumber_thermal_kirchhoff_conduction_and_moisture_grade_refusals) ;;
    treated)
      readonly TEST_SUITE=treated_lumber_b05
      readonly -a EXPECTED_TESTS=(b05_store_reopen_accoya_treated_vs_untreated_dimensional_stability_bending_and_thermal) ;;
    timber)
      readonly TEST_SUITE=engineered_timber_b07
      readonly -a EXPECTED_TESTS=(b07_store_reopen_lvl_parallel_vs_cross_bonded_strip_glulam_thermal_and_refusals
        b07_sourced_fpl_clt_5ply_vs_glulam_5lam_rolling_shear_and_dkt_fem_modes) ;;
    bending)
      TEST_DIR=xtask/tests
      readonly TEST_SUITE=lumber_panel_b14a
      readonly -a EXPECTED_TESTS=(b14a_b03_lumber_3d_oriented_continuum_solid_source_and_rotated_frames
        b14a_b03_lumber_orthotropic_dkt_plate_modes_and_fixed_geometry_vs_fixed_mass
        b14a_b04_plywood_and_osb_directional_bending_and_2d_continuum_refusal
        b14a_wrong_grade_layup_thickness_and_moisture_refusals) ;;
    envelope)
      TEST_DIR=xtask/tests
      readonly TEST_SUITE=building_heat_b14b
      readonly -a EXPECTED_TESTS=(b14b_store_reopen_discovery_and_four_layer_steady_building_wall
        b14b_material_and_thickness_substitution_plus_k_only_steady_vs_transient_refusal
        b14b_transient_four_layer_sdirk2_and_dried_vs_unconditioned_gypsum_contrast
        b14b_unsupported_moisture_temperature_and_thickness_refusals) ;;
    *) printf 'choose --store asphalt|elastomers|rubber_contact|geotech|aerospace|precious|magnets|polyolefins|steels|mild_steels|solder|adhesives|electronics|pcb|laminates|soft_sheets|glass|plywood|mdf|lumber|treated|timber|bending|envelope\n' >&2; exit 2 ;;
  esac
  shift 2
elif [[ "${1:-}" == --polymers ]]; then
  shift
  readonly TEST_SUITE=polymer_materials_followthrough
  readonly -a EXPECTED_TESTS=(
    reopened_slab_cards_keep_mechanical_and_thermal_moisture_states_separate
    reopened_printed_coupons_drive_three_point_bending
    reopened_printed_plates_reproduce_the_guarded_hot_plate_intervals
  )
else
  readonly TEST_SUITE=matdb_pack_cli
  readonly -a EXPECTED_TESTS=("${PACK_TESTS[@]}")
fi
readonly TEST_FILE="${REPO_ROOT}/${TEST_DIR}/${TEST_SUITE}.rs"

usage() {
  printf 'usage: %s [--polymers | --store asphalt|elastomers|rubber_contact|geotech|aerospace|precious|magnets|polyolefins|steels|mild_steels|brass_bronze|solder|adhesives|electronics|pcb|laminates|soft_sheets|glass|plywood|mdf|lumber|treated|timber|bending|envelope] [--list|--check|--run]\n' "$0" >&2
}

list_cases() {
  printf '%s\n' "${EXPECTED_TESTS[@]}"
}

check() {
  [[ -f "$TEST_FILE" ]] || { printf 'missing %s\n' "$TEST_FILE" >&2; return 1; }
  if [[ -n "${MATDB_PACK_TEST_BIN:-}" ]]; then
    [[ -x "$MATDB_PACK_TEST_BIN" ]] || { printf 'MATDB_PACK_TEST_BIN is not executable\n' >&2; return 1; }
  elif [[ "$TEST_DIR" == xtask/tests ]]; then
    command -v rch >/dev/null || { printf 'rch is required for --run\n' >&2; return 1; }
    command -v cargo >/dev/null || { printf 'cargo is required for --run\n' >&2; return 1; }
    rch exec --help 2>&1 | grep -Fq -- '--no-self-healing' || {
      printf 'rch exec lacks --no-self-healing\n' >&2; return 1;
    }
  fi
  local test
  for test in "${EXPECTED_TESTS[@]}"; do
    grep -Fq "fn ${test##*::}" "$TEST_FILE" || {
      printf 'expected test missing: %s\n' "$test" >&2
      return 1
    }
  done
  printf 'material_sources check: %s expected tests present\n' "${#EXPECTED_TESTS[@]}"
}

write_summary() {
  local output_dir="$1" producer_exit="$2" verdict="$3"
  {
    printf '{\n  "schema":"frankensim.material-sources.e2e.v1",\n'
    printf '  "started_utc":"%s",\n' "$STARTED_UTC"
    printf '  "host":"%s",\n  "git_head":"%s",\n' "$MATERIAL_SOURCE_HOST" "$MATERIAL_SOURCE_GIT_HEAD"
    printf '  "producer_exit":%s,\n' "$producer_exit"
    printf '  "verdict":"%s",\n' "$verdict"
    printf '  "command_file":"command.txt",\n  "stdout_log":"stdout.log",\n'
    printf '  "stderr_log":"stderr.log",\n  "events_log":"events.jsonl",\n'
    printf '  "expected_tests":[\n'
    local index
    for index in "${!EXPECTED_TESTS[@]}"; do
      printf '    "%s"%s\n' "${EXPECTED_TESTS[$index]}" \
        "$([[ "$index" -eq $((${#EXPECTED_TESTS[@]} - 1)) ]] && printf '' || printf ',')"
    done
    printf '  ]\n}\n'
  } >"${output_dir}/summary.json"
}

run() {
  check
  # Each store test invokes this checkout's target/debug/xtask by absolute path.
  if [[ "$TEST_DIR" != xtask/tests ]] && [[ -z "${MATDB_PACK_TEST_BIN:-}" || ! -x "$REPO_ROOT/target/debug/xtask" ]]; then
    printf 'Need target/debug/xtask and MATDB_PACK_TEST_BIN pointing to the fs-matdb-store %s test binary\n' "$TEST_SUITE" >&2
    return 1
  fi
  local output_dir started command_source producer_exit missing=0 test
  output_dir="$(mktemp -d "${TMPDIR:-/tmp}/frankensim-material-sources.XXXXXX")"
  started="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  STARTED_UTC="$started"
  export STARTED_UTC
  printf '{"utc":"%s","event":"start","host":"%s","git_head":"%s","expected_test_count":%s}\n' \
    "$started" "$MATERIAL_SOURCE_HOST" "$MATERIAL_SOURCE_GIT_HEAD" "${#EXPECTED_TESTS[@]}" >"${output_dir}/events.jsonl"

  local -a command
  if [[ -n "${MATDB_PACK_TEST_BIN:-}" ]]; then
    command=("$MATDB_PACK_TEST_BIN" --exact --test-threads=1 --show-output "${EXPECTED_TESTS[@]}")
    command_source="supplied-native-test-binary"
  elif [[ "$TEST_SUITE" != matdb_pack_cli ]]; then
    export RCH_REQUIRE_REMOTE=1
    command=(timeout 3000 rch exec --require-remote --no-self-healing -- env \
      "CARGO_TARGET_DIR=${RCH_TARGET_BASE:-${TMPDIR:-/tmp}}/rch_target_frankensim_test" \
      cargo +nightly-2026-07-06 test --offline --locked -j 1 -p xtask --test "$TEST_SUITE" -- \
      --exact --test-threads=1 --show-output "${EXPECTED_TESTS[@]}")
    command_source="rch-required-remote-cargo"
  else
    export RCH_REQUIRE_REMOTE=1
    command=(rch exec --no-self-healing -- env \
      "CARGO_TARGET_DIR=${RCH_TARGET_BASE:-${TMPDIR:-/tmp}}/rch-greenosprey-study" \
      cargo +nightly-2026-07-06 test --locked -j 4 -p xtask --features material-optics --test matdb_pack_cli -- \
      --exact --test-threads=1 --show-output "${EXPECTED_TESTS[@]}")
    command_source="rch-required-remote-cargo"
  fi
  {
    printf 'utc=%s\nsource=%s\nRCH_REQUIRE_REMOTE=%s\ncommand=' \
      "$started" "$command_source" "${RCH_REQUIRE_REMOTE:-unset}"
    printf '%q ' "${command[@]}"
    printf '\n'
  } >"${output_dir}/command.txt"
  printf 'material source E2E receipt (live logs): %s\n' "$output_dir"

  set +e
  (cd "$REPO_ROOT" && "${command[@]}") >"${output_dir}/stdout.log" 2>"${output_dir}/stderr.log"
  producer_exit=$?
  set -e
  printf '{"utc":"%s","event":"producer-exit","status":%s}\n' \
    "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$producer_exit" >>"${output_dir}/events.jsonl"

  for test in "${EXPECTED_TESTS[@]}"; do
    # RCH can relay both remote streams on its stderr; native libtest uses
    # stdout. Require the complete result line in either retained stream.
    if ! grep -Fqx "test ${test} ... ok" "${output_dir}/stdout.log" "${output_dir}/stderr.log"; then
      printf '{"utc":"%s","event":"expected-test-missing-or-failed","test":"%s"}\n' \
        "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$test" >>"${output_dir}/events.jsonl"
      missing=1
    fi
  done
  if ! grep -Eq '^test result: ok\. [1-9][0-9]* passed' "${output_dir}/stdout.log" "${output_dir}/stderr.log"; then
    missing=1
  fi

  if [[ "$producer_exit" -eq 0 && "$missing" -eq 0 ]]; then
    write_summary "$output_dir" "$producer_exit" "pass"
    printf 'material source E2E passed; receipt: %s\n' "$output_dir"
    return 0
  fi
  write_summary "$output_dir" "$producer_exit" "failed"
  printf 'material source E2E failed; retained receipt: %s\n' "$output_dir" >&2
  tail -n 80 "${output_dir}/stdout.log"
  tail -n 80 "${output_dir}/stderr.log" >&2
  if (( producer_exit != 0 )); then return "$producer_exit"; fi
  return 1
}

# A misplaced suite flag must not silently launch the full pack suite.
if (( $# > 1 )); then usage; exit 2; fi
case "${1:---check}" in
  --list) list_cases ;;
  --check) check ;;
  --run) run ;;
  *) usage; exit 2 ;;
esac
