//! A travelling cleaning belt bears on a tensioned guide wire. The support
//! is a damped machine frame. No score, audio callback or hand is involved.
use fs_biomech::digit::Digit;
use fs_sliding_spans::passing::{Course, Passing};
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
    tension_loss_factor: 0.,
    bending_loss_factor: 0.,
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
fn g1_long_hoist_rope_echo_reaches_a_rigid_bracket() {
    // The load is split equally between two rollers 10 ticks apart.
    // In the zero-flexure limit the two impulses return unchanged with
    // reversed sign after reflection from the far clamp. The near clamp
    // sends nothing into the slack return leg.
    let cable = Cable {
        length_m: 1.25,
        tension_n: 250.,
        kg_per_m: 0.025,
        bending_rigidity_nm2: 0.,
        distance_to_support_m: 0.1,
        return_length_m: 0.2,
        anchor_reflectivity: 1.,
        spreading: 0.,
        torsional_wave_speed_m_s: 0.,
        torsional_impedance_referred_to_surface_ns_m: 0.,
        twist_quality: 0.,
        ..LINE
    };
    let samples = RATE * (cable.kg_per_m / cable.tension_n).sqrt();
    let band = Band {
        width_m: 10. * 3_f64.sqrt() / samples,
        ..BAND
    };
    let pivot = Pivot {
        length_m: 0.25,
        volume_m3: 0.0001,
        density_kg_m3: 2700.,
    };
    let mut frame = [0.; 10];
    frame[0] = 400.;
    let mut rig = SpanNetwork::new(band, pivot, &[cable], &[frame], Layer::reference()).unwrap();
    let t = (samples * cable.distance_to_support_m).round() as usize;
    let echo = (2. * samples * cable.length_m).round() as usize - t;
    for step in 0..=echo + 10 {
        if step < 2 {
            rig.push(0, [if step == 0 { 2. } else { 0. }, 0.]).unwrap();
        }
        let expected = if step.abs_diff(t) == 5 {
            1.
        } else if step.abs_diff(echo) == 5 {
            -1.
        } else {
            0.
        };
        let force = rig.advance(0.21, 0., &[0.]).unwrap().force_n[0];
        assert!((force - expected).abs() < 1e-10, "step {step}, got {force}");
    }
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

#[test]
fn g1_released_guide_wire_rings_down_at_its_materials_rate() {
    // Drag the belt along a wire stiffer in bending, lift it, and follow
    // single partials in the force on the frame. The wire's ends and the
    // frame take the same share from two wires that differ in nothing but
    // their material. What is left is ω/2Q, with
    // 1/Q = (T k² η_T + EI k⁴ η_B)/(μω²). No decay rate is an input.
    const HOP: usize = 7200;
    let (stretch, bend) = (0.0006, 0.09);
    let wire = |loss: [f64; 2]| Cable {
        bending_rigidity_nm2: 2e-4,
        tension_loss_factor: loss[0],
        bending_loss_factor: loss[1],
        spreading: 0.,
        ..LINE
    };
    let ring = |cable: Cable| {
        let pivot = Pivot {
            length_m: 0.16,
            volume_m3: 2.1e-5,
            density_kg_m3: 2700.,
        };
        let modes = [[850., 15., 0.4, 0., 0., 0., 0., 0., 0., 0.]];
        let mut rig = SpanNetwork::new(BAND, pivot, &[cable], &modes, Layer::reference()).unwrap();
        for i in 0..1800 {
            let x = 0.18 + 0.25 * i as f64 / RATE;
            rig.advance(x, 0.25, &[1.5]).unwrap();
        }
        (0..960 + 3 * HOP)
            .map(|_| rig.advance(0.19, 0., &[0.]).unwrap().force_n[0])
            .collect::<Vec<_>>()
    };
    // Amplitude of a partial in one Hann window.
    let level = |force: &[f64], hz: f64| {
        let (mut re, mut im) = (0., 0.);
        for (i, f) in force.iter().enumerate() {
            let window = (PI * i as f64 / force.len() as f64).sin().powi(2);
            let (s, c) = (2. * PI * hz * i as f64 / RATE).sin_cos();
            re += window * f * c;
            im += window * f * s;
        }
        re.hypot(im)
    };
    let plain = ring(wire([0.; 2]));
    let heavy = ring(wire([stretch, bend]));
    let (tension, mu, ei) = (LINE.tension_n, LINE.kg_per_m, 2e-4);
    for n in [5., 9., 14.] {
        // The ends move a little. Look for the partial near n half waves.
        let k0 = n * PI / LINE.length_m;
        let guess = ((tension * k0 * k0 + ei * k0.powi(4)) / mu).sqrt() / (2. * PI);
        let late = 960 + HOP..960 + 3 * HOP;
        let hz = (-60..=60)
            .map(|j| guess * (1. + j as f64 * 2e-4 * 9. / n))
            .max_by(|a, b| {
                level(&heavy[late.clone()], *a).total_cmp(&level(&heavy[late.clone()], *b))
            })
            .unwrap();
        let w = 2. * PI * hz;
        let k2 = ((tension * tension + 4. * ei * mu * w * w).sqrt() - tension) / (2. * ei);
        let share = (tension * k2 * stretch + ei * k2 * k2 * bend) / (mu * w * w);
        let rate = |force: &[f64]| {
            let early = level(&force[960..960 + 2 * HOP], hz);
            (early / level(&force[late.clone()], hz)).ln() * RATE / HOP as f64
        };
        let extra = rate(&heavy) - rate(&plain);
        let expected = 0.5 * w * share;
        // A kernel of 24 pairs is itself 0.6 percent under the law at the
        // fifth partial, 8.8 percent over it at the ninth and 1.4 percent
        // under it at the fourteenth.
        assert!(
            (extra / expected - 1.).abs() < 0.1,
            "partial {n}: {extra} against {expected} per second"
        );
    }
    let active = wire([-1e-4, 0.]);
    let pivot = Pivot {
        length_m: 0.16,
        volume_m3: 2.1e-5,
        density_kg_m3: 2700.,
    };
    let modes = [[850., 15., 0.4, 0., 0., 0., 0., 0., 0., 0.]];
    assert!(SpanNetwork::new(BAND, pivot, &[active], &modes, Layer::reference()).is_err());
}

#[test]
fn g1_side_push_moves_a_wire_against_its_impedance_alone() {
    // Until the nearer support answers, a wire yields to a force at
    // F / (2 sqrt(T mu)) in either plane, and the frame feels nothing.
    let mut rig = fixture();
    let force = [0.8, -0.3];
    assert!(rig.push(1, force).is_err() && rig.push(0, [f64::NAN, 0.]).is_err());
    assert!(rig.moving(1).is_none());
    rig.push(0, force).unwrap();
    let way = (LINE.distance_to_support_m - 0.5 * BAND.width_m)
        * (LINE.kg_per_m / LINE.tension_n).sqrt()
        * RATE;
    let yielding = 0.5 / (LINE.tension_n * LINE.kg_per_m).sqrt();
    for step in 0..(1.6 * way) as usize {
        let out = rig.advance(0.2, 0., &[0.]).unwrap();
        if (step as f64) < 0.8 * way {
            assert_eq!(out.force_n, [0.; 8]);
        }
        // The two edges of the contact share the force.
        if step > 16 {
            for (v, f) in rig.moving(0).unwrap().into_iter().zip(force) {
                assert!((v - f * yielding).abs() < 1e-9, "step {step}: {v}");
            }
        }
    }
}

#[test]
fn g1_passing_pad_raises_no_partial_with_a_node_where_it_pulled() {
    // Flick a guide wire at a quarter of its length with a fingertip.
    // Whatever the pad's grip and the time it lets go, the fourth
    // partial has a node there. At a fifth of the length it must sound.
    let card = [
        0.045, 0.025, 0.020, 0.01927, 0.00603, 0.00613, 0.0154, 0.0107, 0.0076, 0.0167, 0.009, 0.,
        0.0074, 0.00111, 0.0046, 0.00052, 3e9, 0.0042, 0.00063, 0.00024, 0.69,
    ];
    let pose = [-0.35, -0.95, -1.3, 0.5 * PI, 1.2, 0.];
    let digit = Digit::new(&card, pose, false, false).unwrap();
    let course = |hook| Course {
        hook,
        speed: 0.4,
        rise: 1.2,
    };
    for wrong in [0., digit.radius(), f64::NAN] {
        assert!(Passing::new(digit, course(wrong)).is_none());
    }
    let flick = |hook, place| {
        let wire = Cable {
            distance_to_support_m: place * LINE.length_m,
            ..LINE
        };
        let pivot = Pivot {
            length_m: 0.16,
            volume_m3: 2.1e-5,
            density_kg_m3: 2700.,
        };
        let modes = [[850., 15., 0.4, 0., 0., 0., 0., 0., 0., 0.]];
        let mut rig = SpanNetwork::new(BAND, pivot, &[wire], &modes, Layer::reference()).unwrap();
        let mut pad = Passing::new(digit, course(hook)).unwrap();
        let (mut pull, mut held) = (0_f64, 0);
        while !pad.over() {
            let [side, load] = rig.moving(0).unwrap();
            let [f, g] = pad.step(1. / RATE, [side, -load]);
            rig.push(0, [f, -g]).unwrap();
            rig.advance(0.2, 0., &[0.]).unwrap();
            if !pad.released() {
                pull = pull.max(pad.line()[0]);
                held += 1;
            }
            assert!(held < 24000, "the wire was never let go");
        }
        assert_eq!(pad.force(), [0.; 2]);
        let ring: Vec<_> = (0..24000)
            .map(|_| rig.advance(0.2, 0., &[0.]).unwrap().force_n[0])
            .collect();
        (pull, ring)
    };
    let fundamental = 0.5 / LINE.length_m * (LINE.tension_n / LINE.kg_per_m).sqrt();
    let fourth = |ring: &[f64]| {
        (-3..=3)
            .map(|d| {
                let hz = 4. * fundamental + 2. * f64::from(d);
                let (mut re, mut im) = (0., 0.);
                for (i, f) in ring.iter().enumerate() {
                    let window = (PI * i as f64 / ring.len() as f64).sin().powi(2);
                    let (s, c) = (2. * PI * hz * i as f64 / RATE).sin_cos();
                    re += window * f * c;
                    im += window * f * s;
                }
                re.hypot(im)
            })
            .fold(0., f64::max)
    };
    let mut before = 0.;
    for hook in [0.002, 0.004, 0.006] {
        let (pull, ring) = flick(hook, 0.25);
        // A deeper reach takes the wire further before it is lost.
        assert!(pull > before + 3e-4 && pull < 0.008, "{hook}: {pull}");
        before = pull;
        let (node, sounding) = (fourth(&ring), fourth(&flick(hook, 0.2).1));
        assert!(node < 0.1 * sounding, "{hook}: {node} {sounding}");
    }
}
