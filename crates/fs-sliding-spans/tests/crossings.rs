//! A travelling cleaning belt bears on a tensioned guide wire. The support
//! is a damped machine frame. No score, audio callback or hand is involved.
use fs_sliding_spans::{Band, Cable, Invalid, Pivot, RATE, SpanNetwork, rosin::Layer};
use std::f64::consts::PI;

const BAND: Band = Band {
    length_m: 0.4,
    width_m: 0.008,
    strip_mass_kg: 0.006,
    density_kg_m3: 1200.,
    strip_tension_n: 42.,
    fibres_per_strip: 180,
    young_pa: 2.5e9,
    viscosity_pa_s: 1e5,
    quality: 12.,
    retained_modes: 32,
    flattening_load_n: 4.,
};

const LINE: Cable = Cable {
    length_m: 0.53,
    tension_n: 100.,
    kg_per_m: 0.0016,
    bending_rigidity_nm2: 2e-5,
    distance_to_support_m: 0.14,
    torsional_wave_speed_m_s: 2400.,
    torsional_impedance_referred_to_surface_ns_m: 1.5,
    twist_quality: 16.,
    offset_along_band_m: 0.,
    return_length_m: 0.085,
    sleeve: None,
    pivot_reflectivity: 0.99,
    anchor_reflectivity: 0.98,
    spreading: 0.1,
};

fn fixture() -> SpanNetwork {
    let pivot = Pivot {
        length_m: 0.16,
        volume_m3: 2.1e-5,
        density_kg_m3: 2700.,
    };
    let modes = [
        [850., 15., 0.4, 0., 0., 0., 0., 0., 0., 0.],
        [650., 7., 0., 0., 0., 0., -0.6, 0., 0., 0.],
    ];
    SpanNetwork::new(BAND, pivot, &[LINE], &modes, Layer::reference()).unwrap()
}

#[test]
fn g1_belt_first_reaction_matches_collocated_mobility() {
    let mut rig = fixture();
    let load = 2.5;
    let step = rig.advance(0.2, 0., &[load]).unwrap();
    // At midspan the even sine modes vanish. The mass normalization
    // of each odd mode is 2/m and the initial velocities are zero.
    let area = BAND.strip_mass_kg / (BAND.density_kg_m3 * BAND.length_m);
    let ei = BAND.young_pa * area * area / (4. * PI * BAND.fibres_per_strip as f64);
    let belt: f64 = (1..=BAND.retained_modes)
        .step_by(2)
        .map(|n| {
            let k = PI * n as f64 / BAND.length_m;
            let w2 = (BAND.strip_tension_n * k * k + ei * k.powi(4)) * BAND.length_m
                / BAND.strip_mass_kg;
            (2. / BAND.strip_mass_kg) / (2. * RATE + w2.sqrt() / BAND.quality + w2 / (2. * RATE))
        })
        .sum();
    let line = 0.5 / (LINE.tension_n * LINE.kg_per_m).sqrt();
    assert!((step.normal_reaction_n[0] - load * belt / (belt + line)).abs() < 1e-13);
    assert_eq!(step.force_n, [0.; 8]);
    assert_eq!(step.traction_n, [0.; 4]);
    assert_eq!(step.temperature_rise_k, [0.; 4]);
}

#[test]
fn g3_moving_belt_drives_the_frame_only_through_contact() {
    let mut rig = fixture();
    assert!(matches!(rig.advance(0., 0., &[1.]), Err(Invalid::Drive)));
    let run = |rig: &mut SpanNetwork, load| {
        let mut energy = 0.;
        let mut heat = 0_f64;
        for i in 0..2400 {
            let x = 0.18 + 0.25 * i as f64 / RATE;
            let step = rig.advance(x, 0.25, &[load]).unwrap();
            energy += step.force_n[0].powi(2);
            heat = heat.max(step.temperature_rise_k[0]);
            assert!(step.normal_reaction_n[0] >= 0.);
            assert!(step.velocity_m_s.iter().all(|v| v.is_finite()));
        }
        (energy, heat)
    };
    let response = run(&mut rig, 1.);
    assert!(response.0 > 0. && response.1 > 0.);
    rig.reset().unwrap();
    assert_eq!(run(&mut rig, 0.), (0., 0.));
    rig.reset().unwrap();
    assert_eq!(run(&mut rig, 1.), response);
}
