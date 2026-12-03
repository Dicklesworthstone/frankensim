//! The native entry point must use the same original physical owners and PCM.
use super::{directory, success};
use fs_couple::nsf_dg::performance::file::ResolvedDgFilePerformance;
use fs_couple::nsf_dg::thermoviscous::performance::file::ResolvedThermoviscousDgInput;
use fs_couple::pcm_wav::encode_pcm16_wav;
use fs_couple::pcm_wav::observation::{DecimatedRenderer, PressureRenderer};
use fs_exec::CancelGate;
use fs_material::gas_species::input::{ThermochemicalPhase, ThermochemicalSources};
use std::process::Command;
use std::sync::Arc;

#[path = "../../src/render/schedule/reed/field_input/tests/support.rs"]
mod support;
// Reuse the existing strict receipt reader; no extra runtime dependency or
// second JSON grammar is needed to verify the native application's output.
#[path = "../../../fs-cli/src/json_read.rs"]
#[allow(dead_code)]
mod json;

fn input() -> String {
    include_str!("../../examples/resolved-dg.performance")
        .replace("output 2048 20", "output 256 0.1")
        .replace("boundary 3\nhold 128 -0.1\nhold 256 0.1\nhold 2048 0", "boundary 2\nhold 128 -0.1\nhold 256 0")
}

fn side_aperture_input() -> String {
    include_str!("../../examples/resolved-dg-side-aperture.performance")
        .replace("output 2048 20", "output 256 0.1")
        .replace("boundary pressure 3\nhold 128 20\nhold 256 -20\nhold 2048 0",
            "boundary pressure 2\nhold 128 20\nhold 256 0")
}

#[test]
fn resolved_cli_keeps_original_pressure_decimation_and_physical_source_receipts() {
    let dir = directory();
    // Temperature changes the ORIGINAL lattice/DG clock at the same mesh and
    // microphone timing. No field dimensions, source duration or output gain
    // change in the second description.
    for (case, text) in [input(), input().replace("gas dry-air 300 100000", "gas dry-air 310 100000"), side_aperture_input()]
        .into_iter().enumerate()
    {
        let source = ResolvedDgFilePerformance::from_bytes(text.as_bytes(), 37,
            Arc::new(CancelGate::new_clock_free())).unwrap();
        let info = source.info();
        let dt = source.renderer().system().load().propagator().dt();
        let mut renderer = DecimatedRenderer::new(source.into_renderer(), info.sample_rate_hz, 48000, 37).unwrap();
        let mut pressure = vec![0.0; renderer.output_samples_for(info.samples).unwrap() as usize];
        for chunk in pressure.chunks_mut(37) { renderer.block(chunk).unwrap(); }
        let expected = encode_pcm16_wav(&pressure, 48000, info.full_scale_pa).unwrap().0;
        let input = dir.join(format!("resolved-{case}.performance"));
        std::fs::write(&input, &text).unwrap();
        for block in [1, 37] {
            let output = dir.join(format!("resolved-{case}-{block}.wav"));
            let result = Command::new(env!("CARGO_BIN_EXE_music_render"))
                .arg("resolved").arg(&input).arg(&output)
                .args(["--block", &block.to_string(), "--decimate", "--self-contained"])
                .output().unwrap();
            success(result);
            assert_eq!(std::fs::read(&output).unwrap(), expected);
            let metadata = std::fs::read_to_string(output.with_extension("provenance.json")).unwrap();
            for token in ["\"fixture\":\"resolved-dg-input\"", "\"resolved_input\":{",
                "original-NsfGrid3-D3Q27", "\"solid_cells\":4", "\"pressure_point\":\"baffled-outlet\"",
                "\"observer_gas\":{", "numerical-fixture-Cramer2012", "\"sample_rate_hz\":48000",
                "\"observation_sample_rate_hz\":96000", "\"kernel_support_observation_samples\":",
                "\"declared_physical_intervals\":", "\"bandlimited_antialias_filter\":false"]
            {
                assert!(metadata.contains(token), "{token}: {metadata}");
            }
            assert!(metadata.contains(&format!("\"nsf_dt_s\":{dt:e}")));
            if case == 2 {
                let receipt = json::JsonValue::parse(&metadata).unwrap();
                let resolved = receipt.get("resolved_input").unwrap();
                let observation = resolved.get("reservoir_observation").unwrap();
                assert_eq!(observation.f64_field("aperture"), Some(0.0));
                assert_eq!(observation.str_field("kind"), Some("original-tile-continuum-flow-Rayleigh"));
                let grid_cells = json::JsonValue::parse("[[5,2,1]]").unwrap();
                assert_eq!(observation.get("grid_cells"), Some(&grid_cells));
                assert!(resolved.get("bore_observation_scope").is_some());
                let [aperture] = resolved.get("reservoir_apertures").unwrap().as_array().unwrap() else {
                    panic!("the side aperture fixture declares exactly one reservoir");
                };
                assert_eq!(aperture.f64_field("aperture"), Some(0.0));
                assert_eq!(aperture.str_field("kind"), Some("prescribed-exterior-ghost-state"));
                assert_eq!(aperture.f64_field("cell_count"), Some(1.0));
                for (key, field, unit) in [
                    ("mass_account", "reservoir_exchanges[aperture].mass_out_kg", "kg"),
                    ("energy_account", "reservoir_exchanges[aperture].total_energy_out_j", "J"),
                ] {
                    let account = aperture.get(key).unwrap();
                    assert_eq!(account.str_field("field"), Some(field));
                    assert_eq!(account.str_field("unit"), Some(unit));
                    assert_eq!(account.str_field("positive"), Some("out of resolved fluid"));
                }
            }
        }
    }
}

#[test]
fn resolved_route_refuses_a_different_source_or_unqualified_acceptance_before_audio() {
    let dir = directory();
    for (case, text, flags, expected) in [
        (0, include_str!("../../examples/flue-dg.performance").to_owned(), vec![], "requires frankensim-resolved-dg"),
        (1, input(), vec!["--acceptance"], "requires source geometry"),
        (2, input().replace("gas dry-air 300 100000", "gas thermochemical 300 100000 mole 1 N2 1"),
            vec![], "original thermochemical source packs"),
    ] {
        let input = dir.join(format!("refused-{case}.performance"));
        let output = dir.join(format!("refused-{case}.wav"));
        std::fs::write(&input, text).unwrap();
        let result = Command::new(env!("CARGO_BIN_EXE_music_render"))
            .arg("resolved").arg(&input).arg(&output).arg("--decimate").args(flags).output().unwrap();
        assert!(!result.status.success());
        let message = format!("{}{}", String::from_utf8_lossy(&result.stdout), String::from_utf8_lossy(&result.stderr));
        assert!(message.contains(expected), "{message}");
        assert!(!output.exists());
        assert!(!output.with_extension("provenance.json").exists());
    }
}

#[test]
fn both_aperture_roles_survive_native_render_and_sidecar_on_either_face() {
    let dir = directory();
    for high in [false, true] {
        let text = include_str!("../../examples/resolved-dg-split-aperture.performance")
            .replace("output 2048 20", "output 4 20")
            .replace("characteristic 0 high", if high { "characteristic 0 high" } else { "characteristic 0 low" })
            .replace("coupled_patch 1 2 1 2 pressure 0",
                "coupled_patch 1 2 1 2 characteristic 0\nsource_patch 0 2 0 1 pressure 0")
            .replace("boundary pressure 3\nhold 128 20\nhold 256 -20\nhold 2048 0",
                "boundary pressure 1\nhold 4 0");
        let source = ResolvedDgFilePerformance::from_bytes(text.as_bytes(), 4,
            Arc::new(CancelGate::new_clock_free())).unwrap();
        assert_eq!(source.renderer().system().coupled_face_is_high(), high);
        let info = source.info();
        let mut renderer = DecimatedRenderer::new(source.into_renderer(), info.sample_rate_hz, 48_000, 4).unwrap();
        let mut pressure = vec![0.0; renderer.output_samples_for(info.samples).unwrap() as usize];
        renderer.block(&mut pressure).unwrap();
        let expected = encode_pcm16_wav(&pressure, 48_000, info.full_scale_pa).unwrap().0;
        let input = dir.join(format!("two-apertures-{high}.performance"));
        let output = dir.join(format!("two-apertures-{high}.wav"));
        std::fs::write(&input, text).unwrap();
        success(Command::new(env!("CARGO_BIN_EXE_music_render"))
            .arg("resolved").arg(&input).arg(&output)
            .args(["--block", "3", "--decimate", "--self-contained"]).output().unwrap());
        assert_eq!(std::fs::read(&output).unwrap(), expected);
        let metadata = std::fs::read_to_string(output.with_extension("provenance.json")).unwrap();
        let coupled = metadata.split("\"coupled_patch\":{").nth(1).unwrap()
            .split("\"source_patch\":{").next().unwrap();
        let source = metadata.split("\"source_patch\":{").nth(1).unwrap()
            .split("\"external_boundary\":{").next().unwrap();
        assert!(coupled.contains(&format!("\"high_face\":{high}")));
        assert!(source.contains(&format!("\"high_face\":{}", !high)));
        assert!(coupled.contains("\"start\":[1,1],\"end\":[2,2]"));
        assert!(source.contains("\"start\":[0,0],\"end\":[2,1]"));
        assert!(coupled.contains("\"kind\":\"incoming-characteristic\""));
        assert!(source.contains("\"kind\":\"prescribed-pressure-offset\""));
    }
}

#[test]
fn resolved_command_accepts_native_thermoviscous_field_schema() {
    let dir = directory();
    let text = include_str!("../../examples/resolved-thermoviscous.performance")
        .replace("output 1920 1", "output 16 1")
        .replace("boundary pressure-temperature 4\nramp 384 0 293.15 20 295\nhold 768 20 295\nramp 1152 20 295 0 293.15\nhold 1920 0 293.15",
            "boundary pressure-temperature 1\nhold 16 0 293.15");
    let input = dir.join("resolved-thermoviscous.performance");
    let output = dir.join("resolved-thermoviscous.wav");
    std::fs::write(&input, text).unwrap();
    success(Command::new(env!("CARGO_BIN_EXE_music_render"))
        .arg("resolved").arg(&input).arg(&output)
        .args(["--block", "4", "--decimate", "--self-contained"]).output().unwrap());
    assert!(output.exists());
    let metadata = std::fs::read_to_string(output.with_extension("provenance.json")).unwrap();
    let receipt = json::JsonValue::parse(&metadata)
        .expect("native sidecar must be a JSON object, not escaped JSON text");
    assert!(receipt.get("resolved_thermoviscous_input").unwrap().get("interface").is_none());
    for token in ["\"fixture\":\"resolved-thermoviscous-input\"",
        "\"resolved_thermoviscous_input\":{", "\"resolved_input\":{",
        "frankensim-resolved-thermoviscous-dg-performance-v1",
        "\"vertices\":8", "\"tetrahedra\":6",
        "original nonlinear NSF source into complete 3-D thermoviscous field"]
    {
        assert!(metadata.contains(token), "{token}: {metadata}");
    }
}

#[test]
fn resolved_uniform_effort_reaches_the_native_field_and_cli_receipt() {
    let text = include_str!("../../examples/resolved-thermoviscous.performance")
        .replace("field_connect 0 1\n", "field_connect 0 1\nfield_interface uniform-effort -50 50\n")
        .replace("output 1920 1", "output 8 1")
        .replace("observation baffled 0 0 0.1 4 16 2000", "observation inlet-pressure")
        .replace("boundary pressure-temperature 4\nramp 384 0 293.15 20 295\nhold 768 20 295\nramp 1152 20 295 0 293.15\nhold 1920 0 293.15",
            "boundary pressure-temperature 1\nhold 8 0.25 293.15");
    let gate = || Arc::new(CancelGate::new_clock_free());
    let reversed = text.replace("uniform-effort -50 50", "uniform-effort 50 -50");
    assert!(matches!(ResolvedThermoviscousDgInput::from_bytes(reversed.as_bytes(), 8, gate()),
        Err(error) if error.to_string().contains("ordered pressure bracket")));
    let source = ResolvedThermoviscousDgInput::from_bytes(text.as_bytes(), 8, gate()).unwrap();
    assert_eq!(source.info().uniform_effort_bracket_pa, Some([-50.0, 50.0]));
    let expected = source.with_physical_renderer(|renderer, info| {
        let mut pressure;
        {
            let mut decimated = DecimatedRenderer::new(&mut *renderer, info.sample_rate_hz, 48_000, 8).unwrap();
            pressure = vec![0.0; decimated.output_samples_for(info.samples).unwrap() as usize];
            decimated.block(&mut pressure).unwrap();
        }
        assert!(pressure.iter().any(|value| value.abs() > 0.0));
        let frame = renderer.last_frame().unwrap();
        let fs_lbm::nsf3::NsfBoundaryDrive::PressureOffset(held) = frame.coupled_boundary_drive else {
            panic!("authored field must hold pressure at the resolved interface");
        };
        assert!((-50.0..=50.0).contains(&held));
        let limits = renderer.system().limits();
        let scale = frame.field_exchange.acoustic_pressure_work_out_j.abs() + frame.inlet_work_j.abs();
        assert!(frame.acoustic_work_residual_j.abs() <= limits.projection_absolute_tolerance_j
            + limits.projection_relative_tolerance * scale);
        Ok(encode_pcm16_wav(&pressure, 48_000, info.full_scale_pa).unwrap().0)
    }).unwrap();

    let dir = directory();
    let input = dir.join("uniform-effort.performance");
    let output = dir.join("uniform-effort.wav");
    std::fs::write(&input, text).unwrap();
    success(Command::new(env!("CARGO_BIN_EXE_music_render"))
        .arg("resolved").arg(&input).arg(&output)
        .args(["--block", "1", "--decimate", "--self-contained"]).output().unwrap());
    assert_eq!(std::fs::read(&output).unwrap(), expected);
    let metadata = std::fs::read_to_string(output.with_extension("provenance.json")).unwrap();
    let receipt = json::JsonValue::parse(&metadata).unwrap();
    let interface = receipt.get("resolved_thermoviscous_input").unwrap().get("interface").unwrap();
    assert_eq!(interface.str_field("kind"), Some("uniform-effort"));
    let bracket = interface.get("pressure_bracket_pa").unwrap().as_array().unwrap();
    assert_eq!(bracket.iter().map(json::JsonValue::as_f64).collect::<Vec<_>>(),
        [Some(-50.0), Some(50.0)]);
}

#[test]
fn native_thermoviscous_breath_keeps_attached_gas_owners_and_original_microphone_pcm() {
    let dir = directory();
    let packs = support::packs("custom-breath", 0.028, 3.5, 200.0);
    let names = ["species.pack", "nasa9.pack", "transport.pack"];
    for (name, bytes) in names.into_iter().zip([
        packs.species.to_bytes(), packs.nasa9.to_bytes(), packs.transport.to_bytes(),
    ]) { std::fs::write(dir.join(name), bytes).unwrap(); }
    let text = include_str!("../../examples/resolved-thermoviscous-breath.performance")
        .replace("output 1920 1", "output 384 1")
        .replace("boundary finite-reservoir-actuation 0 0.01 4\nramp 384 0 0 -1e-7 0.0005\nhold 768 -1e-7 0.0005\nramp 1152 -1e-7 0.0005 1e-7 0\nhold 1920 1e-7 0",
            "boundary finite-reservoir-actuation 0 0.01 1\nhold 384 -1e-7 0.0005")
        .replace("mixture 300 95000 mole 4 N2 0.75 O2 0.20 CO2 0.04 H2O 0.01",
            "thermochemical 300 95000 mole 1 custom-breath 1")
        .replace("\nbulk_viscosity", "\nenergy_solve 1e-8 96\nbulk_viscosity");
    let bindings = [packs.binding()];
    let sources = ThermochemicalSources {
        species: &bindings, water_species: None, phase: ThermochemicalPhase::FrozenGas,
    };
    let reference = ResolvedThermoviscousDgInput::from_bytes_with_sources(text.as_bytes(), 37,
        Arc::new(CancelGate::new_clock_free()), Some(&sources),
        |_| Err("fixture has no material wall".into())).unwrap();
    let expected = reference.with_renderer(|renderer, info| {
        let mut observed = DecimatedRenderer::new(renderer, info.sample_rate_hz, 48000, 37).unwrap();
        let mut pressure = vec![0.0; observed.output_samples_for(info.samples).unwrap() as usize];
        for chunk in pressure.chunks_mut(37) { observed.block(chunk).unwrap(); }
        assert!(pressure.iter().all(|p| p.is_finite()));
        assert!(pressure.iter().any(|p| *p != 0.0));
        Ok(encode_pcm16_wav(&pressure, 48000, info.full_scale_pa).unwrap().0)
    }).unwrap();
    std::fs::write(dir.join("input.performance"), text).unwrap();
    for block in [1, 37] {
        let output_name = format!("thermoviscous-{block}-\"source\".wav");
        let mut command = Command::new(env!("CARGO_BIN_EXE_music_render"));
        command.current_dir(&dir).args(["resolved", "input.performance", &output_name,
            "--block", &block.to_string(), "--decimate", "--self-contained",
            "--gas-component", names[0], names[1], names[2], "--gas-water", "none",
            "--gas-phase", "frozen"]);
        for name in names { command.args(["--attached-source", name]); }
        let result = command.output().unwrap();
        let status = json::JsonValue::parse(std::str::from_utf8(&result.stdout).unwrap()).unwrap();
        assert_eq!(status.str_field("verdict"), Some("rendered"));
        assert_eq!(status.str_field("wav"), Some(output_name.as_str()));
        success(result);
        let output = dir.join(&output_name);
        assert_eq!(std::fs::read(&output).unwrap(), expected);
        let metadata = std::fs::read_to_string(output.with_extension("provenance.json")).unwrap();
        let receipt = json::JsonValue::parse(&metadata).unwrap();
        assert_eq!(receipt.str_field("fixture"), Some("resolved-thermoviscous-input"));
        let source = receipt.get("resolved_input").unwrap();
        assert_eq!(source.get("finite_reservoir").unwrap().str_field("source_kind"), Some("thermochemical"));
        assert!(source.get("reservoir_observation").is_some());
        assert!(source.get("observer_gas").unwrap().as_object().is_some());
        assert!(metadata.contains(&packs.transport.content_hash().to_hex()));
        assert!(metadata.contains(&packs.nasa9.content_hash().to_hex()));
    }
    // A pack on disk is not an admission to a restricted request.
    let refused = Command::new(env!("CARGO_BIN_EXE_music_render"))
        .current_dir(&dir).args(["resolved", "input.performance", "unlisted.wav",
            "--decimate", "--self-contained", "--gas-component", names[0], names[1], names[2],
            "--gas-water", "none", "--gas-phase", "frozen"])
        .output().unwrap();
    assert!(!refused.status.success());
    assert!(String::from_utf8_lossy(&refused.stdout).contains("--self-contained refuses external gas source files"));
    assert!(!dir.join("unlisted.wav").exists());
    assert!(!dir.join("unlisted.provenance.json").exists());
}
