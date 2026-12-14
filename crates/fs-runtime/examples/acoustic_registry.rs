//! Small acoustic registry example. Prints physical state, not microphone audio.
//! Run: cargo run -p fs-runtime --example acoustic_registry

use std::collections::BTreeMap;
use std::error::Error;

use fs_qty::Dims;
use fs_runtime::{AcousticInputSpec, AssemblyRuntime};
use fs_system::{AcousticAssemblySpec, AcousticMemberSpec, CardStore};

fn main() -> Result<(), Box<dyn Error>> {
    let spec = AcousticAssemblySpec {
        name: "plucked_string_and_helmholtz".to_owned(),
        sample_rate_hz: 48_000,
        ambient_temperature_k: 293.15,
        ambient_pressure_pa: 101_325.0,
        members: vec![
            AcousticMemberSpec {
                name: "string".to_owned(),
                family: "string".to_owned(),
                material_card: None,
                parameters: BTreeMap::from([
                    ("length_m".to_owned(), (0.65, Dims([1, 0, 0, 0, 0, 0]))),
                    ("tension_n".to_owned(), (72.0, Dims([1, 1, -2, 0, 0, 0]))),
                    ("linear_density_kg_m".to_owned(), (0.0004, Dims([-1, 1, 0, 0, 0, 0]))),
                    ("modal_damping_n_s_m".to_owned(), (0.012, Dims([0, 1, -1, 0, 0, 0]))),
                    ("mode_count".to_owned(), (8.0, Dims([0; 6]))),
                    ("pluck_fraction".to_owned(), (0.3, Dims([0; 6]))),
                    ("pluck_displacement_m".to_owned(), (0.001, Dims([1, 0, 0, 0, 0, 0]))),
                ]),
                coupled_to: None,
            },
            AcousticMemberSpec {
                name: "cavity".to_owned(),
                family: "cavity".to_owned(),
                material_card: None,
                parameters: BTreeMap::from([
                    ("acoustic_compliance_m5_n".to_owned(), (1.2e-7, Dims([4, -1, 2, 0, 0, 0]))),
                    ("initial_pressure_pa".to_owned(), (100.0, Dims([-1, 1, -2, 0, 0, 0]))),
                ]),
                coupled_to: None,
            },
            AcousticMemberSpec {
                name: "neck".to_owned(),
                family: "duct".to_owned(),
                material_card: None,
                parameters: BTreeMap::from([
                    ("acoustic_inertance_kg_m4".to_owned(), (18.0, Dims([-4, 1, 0, 0, 0, 0]))),
                    ("viscothermal_resistance".to_owned(), (500.0, Dims([-4, 1, -1, 0, 0, 0]))),
                ]),
                coupled_to: Some("cavity".to_owned()),
            },
        ],
    };
    let inputs = [
        AcousticInputSpec {
            name: "string_force".to_owned(), member: "string".to_owned(),
            dims: Dims([1, 1, -2, 0, 0, 0]), default_value: 0.0,
        },
        AcousticInputSpec {
            name: "neck_pressure".to_owned(), member: "neck".to_owned(),
            dims: Dims([-1, 1, -2, 0, 0, 0]), default_value: 0.0,
        },
    ];
    let mut runtime = AssemblyRuntime::from_acoustic_spec_inputs(&spec, &CardStore::new(), &inputs, 7)?;
    let q = runtime.probes().probe("string.modal-displacement").ok_or("missing string probe")?.offset;
    let p = runtime.probes().probe("cavity.pressure-perturbation").ok_or("missing pressure probe")?.offset;
    let u = runtime.probes().probe("neck.volume-flow").ok_or("missing flow probe")?.offset;
    let mut values = vec![0.0; runtime.snapshot_len()];
    let dt = 1.0 / f64::from(spec.sample_rate_hz);
    println!("time_s,string_mode_1_m,cavity_pressure_perturbation_pa,neck_volume_flow_m3_s,next_force_n,next_pressure_pa");
    for frame in 0..=128 {
        let force_n = if frame < 32 { 0.1 } else { 0.0 };
        let pressure_pa = if (48..80).contains(&frame) { 100.0 } else { 0.0 };
        runtime.set_input_by_name("string_force", force_n)?;
        runtime.set_input_by_name("neck_pressure", pressure_pa)?;
        if frame % 8 == 0 {
            runtime.read_probes(&mut values)?;
            println!("{:.9},{:.12e},{:.12e},{:.12e},{force_n},{pressure_pa}", runtime.time_s(), values[q], values[p], values[u]);
        }
        if frame < 128 {
            runtime.step(dt)?;
        }
    }
    Ok(())
}
