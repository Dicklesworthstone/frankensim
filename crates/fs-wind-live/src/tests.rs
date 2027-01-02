use super::*;
use profile::fingering;
use std::f64::consts::TAU;

#[test]
fn g0_mould_and_soaked_strip_are_independent() {
    let original = profile::CONSERVATOIRE_WET.lower(false);
    let cast = profile::CONSERVATOIRE_CAST.lower(false);
    let soaked = profile::CONSERVATOIRE_SOAKED.lower(false);
    let split = profile::CONSERVATOIRE_SOAKED_SPLIT.lower(false);
    assert_eq!(split.noise, original.noise);
    assert_eq!(split.reed, soaked.reed);
    assert_eq!(split.pinched, soaked.pinched);
    assert_eq!(
        split.integrals(0., split.length),
        soaked.integrals(0., soaked.length)
    );
    assert_ne!(split.noise[1], soaked.noise[1]);
    assert_eq!(cast.reed, original.reed);
    assert_eq!(original.oval_loss(0.), None);
    assert_eq!(cast.oval_loss(0.051), None);
    let (wall, dc) = cast.oval_loss(0.).unwrap();
    // Independent bounds for an ellipse of area 2.5 mm² and major
    // diameter 6.5 mm. Perimeter lies between 4a and 4(a+b).
    let a = 3.25;
    let b = 2.5 / (0.5 * TAU * a);
    let perimeter = (wall * 2. * TAU * 2.5).sqrt();
    assert!(4. * a < perimeter && perimeter < 4. * (a + b));
    assert!((dc - (a * a + b * b) / (2. * a * b)).abs() < 1e-12);
    assert_ne!(cast.integrals(0., 0.072), original.integrals(0., 0.072));
    for p in [&cast, &soaked] {
        assert_eq!(p.noise[0], original.noise[0]);
        assert!((0.5 * TAU * p.noise[1].powi(2) * 1e6 - 2.5).abs() < 1e-12);
        assert_eq!(p.length, original.length);
        assert_eq!(p.pieces.len(), 30);
        assert_eq!(
            p.integrals(0.072, p.length),
            original.integrals(0.072, p.length)
        );
        let shoulder = p.pieces[9];
        assert!((shoulder.x1 - 0.028).abs() < 1e-14);
        for (r, area) in [(shoulder.r0, 6.6), (shoulder.r1, 4.)] {
            assert!((0.5 * TAU * r * r * 1e6 - area).abs() < 1e-12);
        }
    }
    let ratio = (1406.77 * 5.82 / 8.5 + 3187.32) / (1406.77 + 3187.32);
    let added = 0.5 * 3.2131e-6 * (1078. / 880. - 1.);
    let bare = 0.5 * 3.2131e-6;
    // Wet cane: measured loss 0.0084 along the grain, twice the card's
    // 0.04 across the arch, shared out by stiffness.
    let bend = 1406.77 * 5.82 / 8.5;
    let wet = 0.5 * (0.0084 * bend + 0.08 * 3187.32) / (bend + 3187.32);
    let check = |a: &[f64], b: &[f64]| {
        assert!((b[0] / a[0] - ratio).abs() < 1e-12);
        assert!((b[2] / a[2] - ratio).abs() < 1e-12);
        // Lip mass and lip drag against the card's guesses.
        let drag = |r: &[f64], cane: f64| 2. * (r[3] - cane) * (r[1] * r[2]).sqrt();
        let lips = (b[1] - bare - added) / (a[1] - bare);
        [lips, drag(b, wet) / drag(a, 0.04)]
    };
    // A separate calculation in Python, on a grid a hundred times finer.
    let easy = check(&cast.reed[2..6], &soaked.reed[2..6]);
    let firm = check(&cast.pinched.unwrap()[1..], &soaked.pinched.unwrap()[1..]);
    for (got, want) in easy.iter().zip([0.9390, 2.0802]) {
        assert!((got / want - 1.).abs() < 0.02, "{easy:?}");
    }
    for (got, want) in firm.iter().zip([0.6408, 1.1424]) {
        assert!((got / want - 1.).abs() < 0.02, "{firm:?}");
    }
}

#[test]
fn g0_leaves_solved_as_shells_carry_their_lips() {
    let p = profile::CONSERVATOIRE_SCRAPED.lower(false);
    let wet = profile::CONSERVATOIRE_SOAKED.lower(false);
    // The same loads worked out in Python from the card's inputs: closing
    // pressure, mass, stiffness and damping, easy and then firm.
    let easy: [f64; 4] = [7136.8, 5.677e-6, 339., 0.3433];
    let firm: [f64; 4] = [4631.6, 2.422e-6, 330., 0.2338];
    let near = |got: &[f64], want: [f64; 4]| {
        for (g, w) in got.iter().zip(want) {
            assert!((g / w - 1.).abs() < 2e-3, "{got:?}");
        }
    };
    near(&p.reed[2..6], easy);
    near(&p.pinched.unwrap()[1..], firm);
    // Neither opening is a number of the leaves, and a tongue does not
    // grow lighter because the reed is easier to close.
    assert_eq!(p.reed[0], wet.reed[0]);
    assert_eq!(p.pinched.unwrap()[0], wet.pinched.unwrap()[0]);
    assert!(p.tongue_force > 4. * p.reed[4] * p.reed[0]);
    // The body below the well is the same instrument.
    assert_eq!(p.length, wet.length);
    assert_eq!(p.integrals(0.072, p.length), wet.integrals(0.072, p.length));
    // Cast cane is oval. The staple is round.
    assert_eq!(p.oval_loss(0.004), wet.oval_loss(0.004));
    assert_eq!(p.oval_loss(0.04), None);
}

/// A reed on its staple, sounded without lips or oboe. Makers trim it
/// until it crows a C. No part of the oboe or of its playing enters.
#[test]
fn g2_reed_alone_crows_near_c() {
    let p = profile::CONSERVATOIRE_SCRAPED.lower(false);
    let card = include_str!(
        "../../../data/instruments/geometry/oboe-conservatoire-loree-authored-v1/reed-blade-derivation.tsv"
    );
    let value = |key: &str| -> f64 {
        let row = card.lines().find(|l| l.split('\t').next() == Some(key));
        row.unwrap().split('\t').nth(1).unwrap().parse().unwrap()
    };
    let (c, rho) = (347., 1.15);
    // Pressure at the open end when the leaves breathe with one pascal. It
    // vanishes, but for the mass of air outside, where the reed resonates.
    let end = |give: f64, f: f64| {
        let w = TAU * f;
        let (mut pressure, mut flow) = (1., -w * give);
        for piece in p.pieces.iter().filter(|q| q.x1 < 0.0651) {
            let n = 200;
            let step = (piece.x1 - piece.x0) / n as f64;
            for i in 0..n {
                let area = 0.5 * TAU * piece.radius(piece.x0 + (i as f64 + 0.5) * step).powi(2);
                let z = rho * c / area;
                let (s, k) = (w * step / c).sin_cos();
                (pressure, flow) = (pressure * k + z * s * flow, flow * k - s / z * pressure);
            }
        }
        let r = p.pieces.iter().find(|q| q.x1 > 0.0649).unwrap().r1;
        pressure + w * rho * 0.61 * r / (0.5 * TAU * r * r) * flow
    };
    let crow = |give: f64| (300..3000).find(|&f| end(give, f as f64) <= 0.).unwrap() as f64;
    let cents = |f: f64| 1200. * (f / 1046.5).log2();
    // m³ taken in per pascal by the bare leaves.
    let give = value("shell-free-swept-area").powi(2) / value("shell-free-stiffness");
    assert!(cents(crow(give)).abs() < 100., "{}", cents(crow(give)));
    // The template's full scrape, 374 N/m and 20.9 mm², is too stiff.
    assert!(cents(crow(2.09e-5_f64.powi(2) / 374.)) > 120.);
}

#[cfg(feature = "fine-grid")]
#[test]
fn g3_soaked_reed_holds_the_lower_register() {
    let tone = sustain(
        Setup {
            description: profile::CONSERVATOIRE_SOAKED,
            tapered_reed: false,
            separated_jet: true,
            side_loss: true,
            // As examples/partita.rs plays it: pads over the open holes
            // and a mouth behind the reed.
            pads: PadModel::EqualArea,
            voicing: profile::CONSERVATOIRE_TRACT,
            ..Setup::default()
        },
        7697408,
        5400.,
        0.00026,
    );
    let inlet: Vec<_> = tone[14400..].iter().map(|s| s.inlet).collect();
    let fundamental = peak(&inlet, 400, 480);
    assert!((430.0..455.0).contains(&fundamental), "{fundamental}");
    assert!(amplitude(&inlet, fundamental) > 1000.);
    assert!(amplitude(&inlet, fundamental) > amplitude(&inlet, 2. * fundamental));
}

#[test]
fn g3_double_reed_material_and_recut() {
    let cane = profile::CONSERVATOIRE_WET.lower(false);
    let metal = profile::CONSERVATOIRE_GOLD.lower(false);
    let foil = profile::CONSERVATOIRE_FOIL.lower(false);
    for p in [&metal, &foil] {
        assert_eq!(p.length, cane.length);
        assert_eq!(p.tongue_force, cane.tongue_force);
        let face = |v: [f64; 10]| v[0] * v[4] / v[2];
        assert!((face(cane.reed) - face(p.reed)).abs() < 1e-16);
        let [h, pm, _, k, _] = p.pinched.unwrap();
        assert!((h * k / pm - 2950. * 0.00024 / 16800.).abs() < 1e-16);
    }
    assert!((metal.reed[3] * 1e6 - 32.83195).abs() < 1e-8);
    assert!((metal.reed[4] - 202758.89).abs() < 0.01);
    assert_eq!(metal.slit, cane.slit);
    assert!((foil.slit * 13600. - cane.slit * 880.).abs() < 1e-14);
    for i in 2..=4 {
        assert!((foil.reed[i] / cane.reed[i] - 1.).abs() < 1e-12);
    }
    assert!(foil.reed[5] < cane.reed[5]);
}

#[cfg(feature = "fine-grid")]
#[test]
fn g3_gold_reed_discriminates_airflow_from_vibration() {
    let measure = |description| {
        let mut voice = Voice::new(Setup {
            description,
            tapered_reed: false,
            separated_jet: true,
            side_loss: true,
            ..Setup::default()
        })
        .unwrap();
        voice.gesture(7696384, 7900., 0.00036, 0.).unwrap();
        voice.lip_support(0.1).unwrap();
        let (mut lo, mut hi, mut air) = (f64::INFINITY, f64::NEG_INFINITY, 0.);
        for frame in 0..12000 {
            let r = voice.sample().unwrap().reed;
            if frame >= 9600 {
                lo = lo.min(r.gap);
                hi = hi.max(r.gap);
                air += r.jet;
            }
        }
        (hi - lo, air)
    };
    let cane = measure(profile::CONSERVATOIRE_WET);
    let rigid = measure(profile::CONSERVATOIRE_GOLD);
    let foil = measure(profile::CONSERVATOIRE_FOIL);
    assert!(cane.0 > 1e-4 && foil.0 > 1e-4);
    assert!(rigid.0 < 0.01 * cane.0 && rigid.1 > cane.1);
}

#[test]
fn g1_control_integral() {
    // One 25 ms interval, deliberately cut across the 128-frame packets.
    let d = Drive {
        period: 1200,
        pressure: [408., 1713.],
        opening: [0.00041, 0.00048],
    };
    let mut impulse = 0.;
    let mut gap_time = 0.;
    for frame in 0..d.period {
        for sub in 0..STEPS {
            let (p, y) = d.at(frame, sub);
            impulse += p * DT;
            gap_time += y * DT;
        }
    }
    assert!((impulse / (0.025 * 1060.5) - 1.).abs() < 1e-9);
    assert!((gap_time / (0.025 * 0.000445) - 1.).abs() < 1e-9);
}

// G0/G1. Compare the frustum's exact compliance and inertance factors
// against independent midpoint slices through each physical chimney.
#[test]
fn chimney_cuts() {
    for (description, count) in [
        (profile::ORIGINAL, 0),
        (profile::HYBRID, 0),
        (profile::CLT051, 10),
        (profile::CLT077_078, 21),
        (profile::HYBRID_051, 10),
        (profile::HYBRID_077_078, 21),
    ] {
        let p = description.lower(true);
        assert_eq!(p.holes.iter().filter(|h| h.cut > 0.).count(), count);
        for h in p.holes {
            let (volume, mass) = h.cut_lengths();
            if h.cut == 0. {
                assert_eq!((h.inlet, volume, mass), (h.radius, 0., 0.));
                continue;
            }
            assert!(volume > 0. && mass > 0. && h.cut <= 0.5 * h.chimney);
            let mut last = f64::INFINITY;
            for n in [16, 32, 64] {
                let dx = h.chimney / n as f64;
                let (mut v, mut m) = (0., 0.);
                for i in 0..n {
                    let x = (i as f64 + 0.5) * dx;
                    let r = h.radius + (h.cut - x).max(0.) * 20_f64.to_radians().tan();
                    let a = (r / h.radius).powi(2);
                    v += dx * (a - 1.);
                    m += dx * (1. - 1. / a);
                }
                let error = (v / volume - 1.).abs().max((m / mass - 1.).abs());
                assert!(error < last / 3.9);
                last = error;
            }
            assert!(last < 0.001);
        }
    }
}

// G0/G3. Change the barrel and main bore, preserving the key seats and
// downstream flare. Reference positions below are from the barrel entry.
#[test]
fn measured_diameters_and_estimated_transitions() {
    for pull in [false, true] {
        let host = profile::ORIGINAL.lower(pull);
        for d in [profile::HYBRID_051, profile::HYBRID_077_078.yamaha_4c()] {
            let mut p = d.lower(pull);
            p.resolve_chamber();
            assert!((p.barrel_span + 2. * profile::BARREL_SOCKET - 0.066).abs() < 1e-14);
            let length = p.length - p.barrel;
            assert!((length - (host.length - host.barrel) - 0.001).abs() < 1e-13);
            for (x, diameter) in [(1., 14.95), (49.9, 14.89), (80., 14.84), (320., 14.62)] {
                let at = p.barrel + x * 0.001;
                let s = p.pieces.iter().find(|s| s.x0 < at && at < s.x1).unwrap();
                assert!((2. * s.radius(at) * 1000. - diameter).abs() < 1e-10);
            }
            for (a, b) in p.holes.iter().zip(&host.holes) {
                assert!((a.x - p.barrel - (b.x - host.barrel) - 0.001).abs() < 1e-13);
                assert!((a.bore + a.chimney - b.bore - b.chimney).abs() < 1e-13);
                let s = p
                    .pieces
                    .iter()
                    .find(|s| s.x0 <= a.x && a.x <= s.x1)
                    .unwrap();
                assert!((a.bore - s.radius(a.x)).abs() < 1e-13);
            }
            let v = p.integrals(p.length - 0.2, p.length).0;
            assert!((v - host.integrals(host.length - 0.2, host.length).0).abs() < 1e-16);
        }
    }
}

// G0: compare the independent station and chimney table with the real card.
#[test]
fn dimensions_and_chart() {
    let dims = include_str!(
        "../../../data/instruments/geometry/clarinet-buffet-prestige-1981-taillard2016/dimensions.tsv"
    );
    for pulled in [false, true] {
        let p = profile::ORIGINAL.lower(pulled);
        let mut x = 0.0;
        let mut stations = 0;
        let mut checks = 0;
        for row in dims.lines().skip(2) {
            let fields: Vec<_> = row.split('\t').collect();
            let val: f64 = fields[3].parse().unwrap();
            match fields[0] {
                "bore" if fields[2] == "axial-position" => x = val + p.barrel,
                "bore" => {
                    assert!(p.pieces.iter().any(|s| (s.x0 - x).abs() < 1e-12
                        && (2.0 * s.r0 - val).abs() < 1e-12
                        || (s.x1 - x).abs() < 1e-12 && (2.0 * s.r1 - val).abs() < 1e-12));
                    stations += 1;
                }
                "tone-holes" => {
                    let h = p.holes[fields[1][5..].parse::<usize>().unwrap() - 1];
                    let actual = match fields[2] {
                        "axial-position" => h.x - p.barrel,
                        "min-diameter" => 2.0 * h.radius,
                        "chimney-height" => h.chimney,
                        _ => unreachable!(),
                    };
                    assert!((actual - val).abs() < 1e-12);
                    checks += 1;
                }
                _ => {}
            }
        }
        assert_eq!((stations, checks), (64, 72));
        assert!((p.integrals(0.0, p.pieces[1].x1).0 - 11.2e-6).abs() < 1e-13);
    }
    assert_eq!(fingering(0), Some(0));
    assert_eq!(fingering(12), Some(1 << 23));
    assert_eq!(fingering(21), Some(3));
    assert_eq!(fingering(33), None);
    // The register vent is the only change in the paired fingerings.
    for (low, high) in (0..9).zip(12..21).chain((21..26).zip(28..33)) {
        assert_eq!(fingering(low).unwrap() ^ fingering(high).unwrap(), 1 << 23);
    }
}

// G0/G3. Neither the short cylinder nor the pull can silently move the
// Y250 holes. The cylinder trades length for the same acoustic compliance.
#[test]
fn four_c_geometry() {
    for pull in [false, true] {
        let mut p = profile::HYBRID.yamaha_4c().lower(pull);
        let volume = p.integrals(0., p.pieces[1].x1).0;
        let length = p.length - p.barrel;
        p.resolve_chamber();
        let shift = if pull { 0.00279 } else { 0. };
        assert!((p.barrel - 0.0897 - shift).abs() < 1e-14);
        assert!((p.length - p.barrel - length).abs() < 1e-14);
        assert!((p.holes[23].x - 0.1565 - shift).abs() < 1e-14);
        assert!((p.holes[0].x - 0.5441 - shift).abs() < 1e-14);
        assert!(p.pieces.iter().all(|s| s.x1 > s.x0));
        assert!(
            p.pieces
                .windows(2)
                .all(|w| (w[0].x1 - w[1].x0).abs() < 1e-14)
        );
        let cone = p.pieces[6];
        assert!((cone.x0 - 0.038).abs() < 1e-14);
        assert_eq!((cone.r0, cone.r1), (0.007, 0.00765));
        assert!((p.integrals(0., 0.0897).0 - volume).abs() < 1e-18);
        assert!((0.5 * TAU * p.pieces[0].r0.powi(2) - 0.012 * 0.00105).abs() < 1e-18);
        assert!((0.5 * TAU * p.pieces[4].r1.powi(2) - 0.008 * 0.015).abs() < 1e-18);
        assert_eq!(p.blade.facing(0.019), 0.);
        assert!(p.blade.facing(0.0185) > 0.);
    }
}

// G0 / G3: the survey is measured from the physical tip, not the end
// of the entrance cylinder. An extra pull translates the whole lattice.
#[test]
fn surveyed_lattice_has_one_datum() {
    for (pull, shift) in [(false, 0.), (true, 0.00279)] {
        let original = profile::ORIGINAL.lower(pull);
        let mut p = profile::HYBRID.lower(pull);
        assert_eq!(original.length, p.length);
        assert_eq!(original.integrals(0., p.barrel), p.integrals(0., p.barrel));
        assert_eq!(
            original.integrals(p.length - 0.07, p.length),
            p.integrals(p.length - 0.07, p.length)
        );
        p.resolve_chamber();
        let vent = p.holes[23];
        assert!((vent.x - 0.15650 - shift).abs() < 1e-12);
        assert_eq!(
            (vent.radius, vent.chimney, vent.bore),
            (0.0015, 0.0125, 0.00753)
        );
        assert!((p.holes[0].x - 0.5441 - shift).abs() < 1e-12);
        for h in p.holes {
            assert!(p.pieces.iter().any(|s| s.x0 == h.x && s.r0 == h.bore));
            assert!(p.pieces.iter().any(|s| s.x1 == h.x && s.r1 == h.bore));
        }
    }
}

// G0: the section reconstruction must conserve the measured volume and
// leave every hole on the original barrel datum. No source in the throat.
#[test]
fn window_projection_conserves_flow() {
    for pulled in [false, true] {
        let mut p = profile::ORIGINAL.lower(pulled);
        let positions = p.holes.map(|h| h.x - p.barrel);
        p.resolve_chamber();
        assert!((p.pieces[7].x1 - 0.0896).abs() < 1e-13);
        assert!((p.integrals(0., p.pieces[7].x1).0 - 11.2e-6).abs() < 1e-13);
        for (h, x) in p.holes.iter().zip(positions) {
            assert!((h.x - p.barrel - x).abs() < 1e-13);
        }
        let dx = p.length / CELLS as f64;
        let weights = p.window_weights(dx);
        assert!(weights.iter().all(|&w| w >= 0.));
        assert!((weights.iter().sum::<f64>() - 1.).abs() < 1e-13);
        assert!((weights.len() as f64 - 0.5) * dx < p.pieces[6].x0);
    }
}

// G0. Reconstruct the pressure drop independently from the reed force
// and from channel velocity, including the sign of any reverse flow.
#[test]
fn aperture_balance() {
    let mut voice = Voice::new(Setup {
        tapered_chamber: true,
        turbulence: false,
        unsteady: false,
        ..Setup::default()
    })
    .unwrap();
    voice.gesture(0, 1800., 0.0004, 0.).unwrap();
    let gas = voice.geometry.medium(0.);
    for _ in 0..8000 {
        let s = voice.sample().unwrap();
        let dp = s.mouth - s.inlet;
        let h = s.reed.gap;
        assert!((dp + s.reed.pressure_force / voice.reed.face).abs() < 1e-6);
        if h > 0. {
            let v = s.reed.jet / (voice.geometry.reed[1] * h);
            let viscous = 12. * gas.nu * voice.geometry.slit / h.powi(2);
            assert!((gas.density * v * (0.5 * v.abs() + viscous) - dp).abs() < 1e-6);
        } else {
            assert_eq!(s.reed.jet, 0.);
        }
    }
}

fn amplitude(samples: &[f64], hz: f64) -> f64 {
    let a = TAU * hz / SAMPLE_RATE as f64;
    let coeff = 2.0 * a.cos();
    let (mut b, mut c) = (0.0, 0.0);
    for &x in samples {
        (b, c) = (x + coeff * b - c, b);
    }
    2.0 * (b * b + c * c - coeff * b * c).max(0.0).sqrt() / samples.len() as f64
}

fn peak(data: &[f64], min: usize, max: usize) -> f64 {
    let strongest = (min..=max)
        .max_by(|&a, &b| amplitude(data, a as f64).total_cmp(&amplitude(data, b as f64)))
        .unwrap() as f64;
    let offset = (-6..=6)
        .max_by(|&a, &b| {
            amplitude(data, strongest + 0.1 * a as f64)
                .total_cmp(&amplitude(data, strongest + 0.1 * b as f64))
        })
        .unwrap();
    strongest + offset as f64 * 0.1
}

fn sustain(setup: Setup, pads: u32, drive: f64, rest: f64) -> Vec<Sample> {
    let mut voice = Voice::new(setup).unwrap();
    voice.gesture(pads, drive, rest, 0.2).unwrap();
    (0..SAMPLE_RATE * 3 / 5)
        .map(|i| {
            if i == SAMPLE_RATE * 35 / 1000 {
                voice.gesture(pads, drive, rest, 0.0).unwrap();
            }
            let s = voice.sample().unwrap();
            assert!(
                s.inlet.abs() < 20000.0 && s.microphone.abs() < 100.0,
                "at {i} {s:?}"
            );
            s
        })
        .collect()
}

#[test]
fn measured_bore_speaks() {
    // G2/G3. Normal fingerings from the independent chart. Do not search for
    // the nearest partial to the written pitch, failures of register matter.
    let mut lowest = 0.0;
    for (index, expected) in [(0, 146.83), (3, 196.0), (7, 293.66), (12, 440.0)] {
        let data = sustain(Setup::default(), fingering(index).unwrap(), 1800.0, 0.0004);
        let mid = data.len() / 2;
        let mouth: Vec<_> = data[mid..].iter().map(|s| s.inlet).collect();
        let mic: Vec<_> = data[mid..].iter().map(|s| s.microphone).collect();
        let f = peak(&mouth, 80, 1600);
        eprintln!(
            "chart {index}, strongest {f} Hz, {:.2} Pa source, {:.5} Pa mic, 3rd {:.5} Pa",
            amplitude(&mouth, f),
            amplitude(&mic, f),
            amplitude(&mic, 3.0 * f)
        );
        assert!((1200.0 * (f / expected).log2()).abs() < 100.0);
        assert!(amplitude(&mouth, f) > 100.0 && amplitude(&mic, f) > 0.01);
        if index == 0 {
            lowest = f;
            assert!(amplitude(&mic, 3.0 * f) > amplitude(&mic, 2.0 * f));
        }
        if index == 12 {
            assert!((f / lowest - 3.0).abs() < 0.1);
        }
    }
}

#[test]
fn g2_airway_input_impedance() {
    use crate::air::Tract;
    // No reed, blowing pressure or instrument. Equal successive midpoint
    // fluxes leave the lossless mouth end correction at zero velocity.
    // Aw and Ee are approximate reads from the simulation curves of
    // Fritz & Wolfe, Figs. 10–11. MRI references are independent cascades
    // of continuous tubes, Kaburagi et al. Eqs. 1–4, at room conditions.
    // All 24 original lengths, lumped glottal mass with lower-airway loss,
    // Y_terminal = s C_lung + (100 + 2500/s) C_static. No staggered cells or pole fit.
    // Values: first and strongest upper peak (Hz), upper peak (MPa s/m³).
    for (v, label, low, high, upper_mag) in [
        (Voicing::Aw, "aw", 250., 2540., 7.7),
        (Voicing::Ee, "ee", 280., 980., 71.),
        (Voicing::Open, "MRI A", 260., 2239., 11.1),
        (Voicing::BLongMid, "MRI B long mid", 236., 829., 103.4),
        (Voicing::BShortMid, "MRI B short mid", 227., 934.5, 85.5),
        (Voicing::BLongHigh, "MRI B long high", 230., 1230., 50.9),
        (Voicing::BShortHigh, "MRI B short high", 233.5, 1428.5, 92.5),
    ] {
        let mut t = Tract::new(Gas::room(), DT, v, true).unwrap();
        let mut ir = Vec::new();
        for n in 0..SAMPLE_RATE / 4 {
            let mut sum = 0.;
            for i in 0..STEPS {
                let (p, z) = t.prepare(DT);
                let u = if n == 0 && i < 2 { 1e-8 } else { 0. };
                sum += p - z * u;
                t.accept(u);
            }
            ir.push(sum);
        }
        let fitted = matches!(v, Voicing::Aw | Voicing::Ee);
        let f = peak(&ir, 90, if fitted { 450 } else { 340 });
        let mag = amplitude(&ir, f) * ir.len() as f64 / 4e-8;
        let second = peak(&ir, 650, 2900);
        let mag2 = amplitude(&ir, second) * ir.len() as f64 / 4e-8 / 1e6;
        eprintln!(
            "airway {label} first peak {f} Hz, {:.2} MPa s/m³, upper {second} Hz {mag2:.2}",
            mag / 1e6
        );
        assert!(ir.iter().all(|v| v.is_finite()));
        let tol = if fitted { 0.06 } else { 0.01 };
        assert!((f / low - 1.).abs() < tol && (second / high - 1.).abs() < tol);
        if fitted {
            assert!((0.5..2.).contains(&(mag2 / upper_mag)) && (3e6..10e6).contains(&mag));
        } else {
            assert!((mag2 / upper_mag - 1.).abs() < 0.05);
        }
    }
}

#[test]
fn g0_g3_bronchial_volume_mass_and_glottal_drag() {
    let gas = Gas::room();
    for step in [DT, 0.5 * DT] {
        let (_, cells) = profile::lower_airway(2. * gas.c() * step);
        let volume = cells.iter().map(|c| c[0]).sum::<f64>();
        let inv_area = cells.iter().map(|c| c[1] + c[2]).sum::<f64>();
        assert!((volume - 0.0014783561766343691).abs() < 1e-14);
        assert!((inv_area - 891.0012281200917).abs() < 1e-8);
    }
    // After regulation the series sqrt losses vanish at DC. The signed
    // steady pressure drop must remain at the participant's glottis.
    for (v, area, flow) in [
        (Voicing::Open, 22e-6, 0.00025_f64),
        (Voicing::BLongLow, 24e-6, -0.0003),
    ] {
        let mut t = air::Tract::new(gas, DT, v, true).unwrap();
        let mut pressure = 0.;
        for _ in 0..SAMPLE_RATE * STEPS * 2 / 3 {
            let (p, z) = t.prepare(DT);
            pressure = p - z * flow;
            t.accept(flow);
        }
        let expected = -0.5 * gas.density * flow.abs() * flow / (area * area);
        assert!(
            (pressure / expected - 1.).abs() < 0.01,
            "{pressure} vs {expected} Pa"
        );
    }
}

#[test]
fn paired_configuration_limits() {
    let setup = Setup {
        description: profile::CONSERVATOIRE,
        tapered_reed: false,
        separated_jet: true,
        side_loss: true,
        ..Setup::default()
    };
    for incompatible in [
        Setup {
            interaction: true,
            ..setup
        },
        Setup {
            tapered_reed: true,
            ..setup
        },
    ] {
        assert!(matches!(Voice::new(incompatible), Err(Refusal::Reed)));
    }
    if RESOLUTION == 1 {
        assert!(matches!(Voice::new(setup), Err(Refusal::Reed)));
        return;
    }
    let mut voice = Voice::new(setup).unwrap();
    assert_eq!(voice.lip_support(1.1), Err(Refusal::Reed));
    assert_eq!(
        voice.gesture(1 << 23, 9000., 0.00035, 0.),
        Err(Refusal::Pads)
    );
    assert_eq!(
        voice.gesture(0, 12001., 0.00035, 0.),
        Err(Refusal::Pressure)
    );
    // G0. No pressure and no aperture change must leave the column silent.
    for _ in 0..1024 {
        assert_eq!(voice.sample().unwrap().microphone, 0.);
    }
}

#[cfg(feature = "fine-grid")]
#[test]
fn g3_partial_key_and_advanced_clamp() {
    let mut v = Voice::new(Setup {
        description: profile::CONSERVATOIRE_WET,
        tapered_reed: false,
        separated_jet: true,
        side_loss: true,
        ..Setup::default()
    })
    .unwrap();
    v.observe_outlets();
    v.gesture(1 << 7, 6000., 0.00033, 0.).unwrap();
    v.shade(7, 0.75).unwrap();
    for (i, u) in [(6, 0.5), (23, 0.5), (7, f64::NAN), (7, -0.1), (7, 1.1)] {
        assert_eq!(v.shade(i, u), Err(Refusal::Pads));
    }
    v.lip_support(2.25).unwrap();
    assert_eq!(v.lip_support(2.51), Err(Refusal::Reed));
    for i in 1..=2400 {
        let s = v.sample().unwrap();
        assert!(s.power.iter().all(|p| p.is_finite()) && s.power[2] >= 0.);
        if i == 240 {
            assert!((v.lifts()[7] - 0.5).abs() < 1e-12);
        }
    }
    assert_eq!(v.lifts()[7], 0.84375);
    assert_eq!(v.section(0.)[4], 2.25);
    v.gesture(1 << 7, 6000., 0.00033, 0.).unwrap();
    for _ in 0..121 {
        v.sample().unwrap();
    }
    assert_eq!(v.lifts()[7], 1.);
}

#[cfg(feature = "fine-grid")]
#[test]
fn paired_staple_and_upper_load() {
    // G0/G3. Test both end members of the authored lip load in isolation.
    // Do not switch models in a performance or assume register selection.
    for pinch in [false, true] {
        let setup = Setup {
            description: profile::CONSERVATOIRE,
            tapered_reed: false,
            separated_jet: true,
            side_loss: true,
            ..Setup::default()
        };
        let mut voice = Voice::new(setup).unwrap();
        let air = voice.geometry.medium(0.);
        let rest = if pinch { 0.00024 } else { 0.00036 };
        assert_eq!(voice.lip_support(f64::NAN), Err(Refusal::Reed));
        voice.lip_support(if pinch { 1. } else { 0. }).unwrap();
        voice.gesture(7692833, 0., rest, 0.).unwrap();
        for _ in 0..1920 {
            voice.sample().unwrap();
        }
        let area = voice.reed.face;
        let expected = if pinch {
            2950. * 0.00024 / 16800.
        } else {
            2297. * 0.00036 / 14894.
        };
        assert!((area - expected).abs() < 1e-15);
        voice.gesture(7692833, 11400., rest, 0.).unwrap();
        let mut inlet = Vec::new();
        let mut recovered = 0_f64;
        for i in 0..19200 {
            let s = voice.sample().unwrap();
            let recovery = 0.4 * air.density * (s.reed.jet.max(0.) / 4e-6).powi(2);
            let error = s.mouth - s.inlet + recovery + s.reed.pressure_force / area;
            assert!(error.abs() < 1e-6, "{error} Pa");
            recovered = recovered.max(recovery);
            if i >= 12000 {
                inlet.push(s.inlet);
            }
        }
        assert!(recovered > 1.);
        let f = peak(&inlet, 200, 2000);
        if pinch {
            assert!((f - 1244.51).abs() < 36., "{f} Hz");
        }
        eprintln!("pinched {pinch}, peak {f} Hz, max recovery {recovered} Pa");
    }
}

#[cfg(feature = "fine-grid")]
#[test]
fn paired_closure_and_continuity() {
    // G2/G3/G5. Same E5 after rest or a sounding A5. The observer
    // must be passive, the incoming field must survive a change of keys.
    fn run(history: bool, observe: bool) -> (Vec<f64>, usize, f64) {
        let mut v = Voice::new(Setup {
            description: profile::CONSERVATOIRE,
            tapered_reed: false,
            separated_jet: true,
            side_loss: true,
            ..Setup::default()
        })
        .unwrap();
        if observe {
            v.observe_outlets();
        }
        let mut dest = [0.; 24];
        let (mut sound, mut closed, mut activity) = (Vec::new(), 0, 0_f64);
        v.gesture(7693313, if history { 10600. } else { 0. }, 0.00035, 0.)
            .unwrap();
        for _ in 0..9600 {
            v.sample().unwrap();
        }
        v.gesture(7471108, 9300., 0.00035, 0.73).unwrap();
        for i in 0..16800 {
            if i == 2880 {
                v.gesture(7471108, 9300., 0.00035, 0.).unwrap();
            }
            let s = v.sample().unwrap();
            if i > 9600 && s.reed.gap <= 0. {
                closed += 1;
            }
            sound.push(s.microphone);
            if observe {
                v.sources(&mut dest);
                activity += dest.iter().map(|x| x * x).sum::<f64>();
            }
        }
        (sound, closed, activity)
    }
    let (attack, closed, energy) = run(false, true);
    assert!(energy > 0. && closed > 0 && closed < 7200);
    assert_eq!(attack, run(false, false).0);
    assert_ne!(attack[..1024], run(true, true).0[..1024]);
    let f = peak(&attack[9600..], 250, 1250);
    assert!((f - 659.26).abs() < 20., "radiated peak {f} Hz");
}

#[test]
fn curved_duct_short_open_chimneys() {
    // G0. A small incident pulse must decay even with the shortest
    // chimneys open, both at the concert and at the interactive clock.
    let setup = profile::curved_setup(false);
    let mut p = setup.description.lower(false);
    p.set_rise(setup.pads);
    let mut line = Column::new(&p, CELLS, DT, setup);
    let mut maxima = [0.0_f64; 2];
    let frames = SAMPLE_RATE / 5 * STEPS;
    for i in 0..frames {
        line.step(&[1.; HOLES], |_, _| Some(if i == 0 { 1e-10 } else { 0. }))
            .unwrap();
        let inlet = line.pressure(0).abs();
        assert!(inlet < 1., "sample {i}, {inlet} Pa");
        let max = &mut maxima[i * 2 / frames];
        *max = max.max(inlet);
    }
    assert!(maxima[0] > 0. && maxima[1] < maxima[0] * 0.01, "{maxima:?}");
}

#[test]
fn curved_duct_low_impedance_peaks() {
    // Chen et al., Acoustics Australia 37 (2009), pp. 18–19, Fig. 3.
    // Their measurement head loads the inlet with the equivalent volume
    // of a compliant reed. Couple that compliance at the midpoint.
    let setup = Setup {
        room_air: true,
        ..profile::curved_setup(false)
    };
    let p = setup.description.lower(false);
    assert!((p.integrals(0., 0.044).0 - 2.25e-6).abs() < 1e-16);
    for j in 0..=HOLES + 1 {
        let (at, normal) = profile::outlet_pose(&p, j).unwrap();
        assert!((normal.iter().map(|x| x * x).sum::<f64>() - 1.).abs() < 1e-12);
        if j == HOLES {
            // Bell points forward, 36° off the upward vertical.
            assert!((normal[1] - 36_f64.to_radians().cos()).abs() < 1e-10);
            assert!(at[0] > 0.1 && at[1] < -0.2);
        } else if j == HOLES + 1 {
            assert_eq!(at, [0.; 3]);
        }
    }
    assert!(profile::outlet_pose(&p, HOLES + 2).is_none());
    let face = p.reed[0] * p.reed[4] / p.reed[2];
    let compliance = face * face / p.reed[4];
    assert!((1.2e-6..=1.9e-6).contains(&(compliance * Gas::room().bulk)));
    let gain = 2. * compliance / DT;
    let mut line = Column::new(&p, CELLS, DT, setup);
    let mut prev = 0.;
    let mut history = Vec::new();
    for n in 0..SAMPLE_RATE * STEPS / 5 {
        let drive = if n == 0 { 1e-9 } else { 0. };
        let at = line
            .step(&[0.; HOLES], |free, z| {
                Some((drive + gain * (prev - free)) / (1. + z * gain))
            })
            .unwrap();
        prev = 2. * at - prev;
        if n % STEPS == 0 {
            assert!(
                prev.is_finite() && prev.abs() < 10.,
                "sample {n} pressure {prev}"
            );
            history.push(prev);
        }
    }
    for measured in [207, 411, 606, 824, 1063, 1305] {
        let observed = peak(&history, measured - 80, measured + 80);
        eprintln!("{measured} Hz on the straight soprano, {observed} Hz on this curve");
        assert!((observed - measured as f64).abs() < 0.06 * measured as f64);
    }
}

#[cfg(all(feature = "fine-grid", not(target_arch = "wasm32")))]
#[test]
fn curved_duct_attacks_replay_and_metal_swap() {
    fn run(gold: bool, blow: bool) -> Vec<[f64; 5]> {
        let setup = profile::curved_setup(gold);
        let mut voice = profile::jacketed(setup).unwrap();
        let mut body = Performer::keyed(&voice, setup.description).unwrap();
        assert!(body.posture(0.00094, None, Some(0.025)));
        voice.voice_to(Voicing::BLongLow);
        let finger = 0xd00008;
        assert_eq!(voice.gesture(1 << 24, 0., 0.00055, 0.), Err(Refusal::Pads));
        let mut rows = Vec::new();
        for f in 0..SAMPLE_RATE / 4 {
            if f == 0 || f == 2400 {
                let tongue = if f == 0 && blow { 0.26 } else { 0. };
                let effort = if blow { 1890. } else { 0. };
                voice.gesture(finger, effort, 0.000579, tongue).unwrap();
                voice.lip_support(0.04).unwrap();
                body.command(&voice);
            }
            let s = body.sample(&mut voice, |_, _, _| {}).unwrap();
            let q = voice.lifts();
            assert!((0.0..=1.).contains(&(q[0] + q[3])));
            assert_eq!(q[15], q[16].min(q[17]).min(q[18]));
            assert!(s.power[2] >= 0.);
            rows.push([s.inlet, s.microphone, s.reed.gap, s.reed.tongue, q[3]]);
        }
        rows
    }
    let ordinary = run(false, true);
    assert_eq!(ordinary, run(false, true));
    let metal = run(true, true);
    for k in [0, 1, 2, 4] {
        assert!(ordinary.iter().zip(&metal).any(|(a, b)| a[k] != b[k]));
    }
    for rows in [ordinary, metal] {
        // Positive opens the channel. The tongue pushes toward the seat.
        assert!(rows[2000][3] < -0.01);
        assert_eq!(rows[6000][3], 0.);
        assert!(rows.last().unwrap()[4] > 0.98);
        let tail: Vec<_> = rows[6000..].iter().map(|r| r[0]).collect();
        let f = peak(&tail, 450, 620);
        assert!(
            (f - 523.25).abs() < 17. && amplitude(&tail, f) > 100.,
            "{f} Hz"
        );
    }
    // Even without blowing, the 21 µm jaw adjustment sweeps a small
    // volume. After the gesture it decays below 20 µPa at both ports.
    let quiet = run(false, false);
    assert!(quiet.iter().any(|r| r[0] != 0.));
    assert!(
        quiet[6000..]
            .iter()
            .all(|r| r[0].abs() < 2e-5 && r[1].abs() < 2e-5)
    );
}

#[test]
fn curved_duct_shortening_projects_the_moving_face() {
    for foil in [false, true] {
        let mut voice = Voice::new(profile::curved_setup(foil)).unwrap();
        voice.lip_support(1.).unwrap();
        for _ in 0..SAMPLE_RATE / 20 {
            voice.sample().unwrap();
        }
        let face = voice.reed.face;
        voice.lip_support(2.8).unwrap();
        assert_eq!(voice.lip_support(2.81), Err(Refusal::Reed));
        for _ in 0..SAMPLE_RATE / 20 {
            voice.sample().unwrap();
        }
        // The integral of the bending shape on a 9.2 mm span relative
        // to the same shape over 11 mm. Refusal kept the prior target.
        assert!((voice.reed.face / face - 9.2 / 11.).abs() < 1e-12);
    }
}

#[test]
fn curved_duct_leaf_work() {
    // Constant clamp and no moving tongue. Sum all external midpoint
    // work on the leaf. Compare against its independently reconstructed
    // kinetic energy, including the intervals spent on the facing.
    let mut voice = Voice::new(profile::curved_setup(false)).unwrap();
    voice.gesture(0xd00008, 1910., 0.000579, 0.).unwrap();
    let mass = voice.geometry.reed[3];
    let (mut speed, mut work, mut throughput, mut contact) = (0., 0., 0., 0.);
    for _ in 0..SAMPLE_RATE / 8 {
        voice
            .integrate::<true>(None, |_, reading, _| {
                let v = reading.velocity;
                work += DT * v * reading.resultant();
                throughput += DT * (v * reading.pressure_force).abs();
                contact += DT * (v * reading.contact).abs();
                speed = 2. * v - speed;
            })
            .unwrap();
    }
    assert!(throughput > 1e-6 && contact > 1e-7);
    let residual = (work - 0.5 * mass * speed * speed).abs() / throughput;
    assert!(residual < 1e-9, "leaf work residual {residual}");
}

#[test]
fn conical_branch_register() {
    // G2/G3. Independent 10 Hz fs-duct TMM spectra (passive-impedance/
    // oboe-g{4,5}.json). Test the first two peaks, including a negative
    // control: opening the tiny first vent must move the low peak alone
    // by much more than the 2nd. Different bell and exterior models.
    let setup = Setup {
        description: profile::CONSERVATOIRE,
        room_air: true,
        side_loss: true,
        ..Setup::default()
    };
    let p = setup.description.lower(false);
    assert_eq!((p.pieces.len(), p.ports), (16, 23));
    assert_eq!(p.holes[2].radius, 0.000405);
    let mut lifts = [0.; HOLES];
    for j in [13, 14, 15, 17, 19, 21, 22, 23] {
        lifts[j - 1] = 1.;
    }
    for (vent, expected) in [(0., [420., 910.]), (1., [560., 920.])] {
        lifts[2] = vent;
        // At the base clock the open-vent peak missed by 58 Hz.
        // Require the same bound on the performance grid and twice it.
        for refine in [2 / RESOLUTION, 4 / RESOLUTION] {
            let mut line = Column::new(&p, CELLS * refine, DT / refine as f64, setup);
            let mut ir = Vec::new();
            for frame in 0..SAMPLE_RATE / 5 {
                for j in 0..STEPS * refine {
                    line.step(&lifts, |_, _| Some(if frame + j == 0 { 1e-11 } else { 0. }))
                        .unwrap();
                }
                ir.push(line.pressure(0));
            }
            assert!(ir.iter().all(|v| v.is_finite() && v.abs() < 100.));
            let f = [peak(&ir, 300, 700), peak(&ir, 700, 1100)];
            eprintln!("refine={refine} vent={vent}, peaks {f:?} Hz");
            for (observed, target) in f.into_iter().zip(expected) {
                assert!((observed - target).abs() < 25., "{observed} vs {target} Hz");
            }
        }
    }
}

#[test]
fn passive_bore_and_reversal() {
    // G1/G3. Drive the reed-free input with one small flow pulse. The
    // receiver, blowing and musical labels are absent from this experiment.
    let mut resonances = Vec::new();
    for (pull, refine) in [(false, 1), (true, 1), (false, 2)] {
        let p = profile::ORIGINAL.lower(pull);
        let mut bore = Column::new(
            &p,
            CELLS * refine,
            DT / refine as f64,
            Setup {
                room_air: true,
                ..Setup::default()
            },
        );
        let mut ir = Vec::new();
        for i in 0..(SAMPLE_RATE / 3) {
            for j in 0..STEPS * refine {
                bore.step(&[0.0; HOLES], |_, _| {
                    Some(if i == 0 && j == 0 { 1e-6 } else { 0.0 })
                })
                .unwrap();
            }
            ir.push(bore.pressure(0));
        }
        let f = peak(&ir, 90, 250);
        resonances.push(f);
        eprintln!("passive, pull={pull}, mesh x{refine}: {f} Hz");
        // UNSW measured a different Yamaha Custom CX, so this tests the
        // physical scale only. It is not an accuracy band for our specimen.
        assert!((1200.0 * (f / 150.7).log2()).abs() < 100.0);
        assert!(ir[ir.len() - 480..].iter().all(|v| v.abs() < 0.001));
    }
    assert!(resonances[1] < resonances[0]);
    assert!((resonances[2] - resonances[0]).abs() < 0.5);
}

#[cfg(all(feature = "fine-grid", not(target_arch = "wasm32")))]
#[test]
fn g5_observing_the_reed_preserves_the_frame_and_all_sources() {
    let start = || {
        let mut voice = Voice::new(Setup {
            description: profile::CONSERVATOIRE_WET,
            tapered_reed: false,
            side_loss: true,
            separated_jet: true,
            ..Setup::default()
        })
        .unwrap();
        voice.observe_outlets();
        voice.gesture(7667716, 7000., 0.00038, 0.).unwrap();
        voice
    };
    let (mut a, mut b) = (start(), start());
    let mut moved = false;
    let expected = if cfg!(feature = "five-substeps") {
        5
    } else {
        6
    };
    for _ in 0..4800 {
        let mut steps = 0;
        let mut last = (0., 0.);
        let u = a.sample().unwrap();
        let v = b
            .sample_observed(|_, r, p| {
                steps += 1;
                last = (r.gap, p);
                moved |= r.velocity.abs() > 0.001;
            })
            .unwrap();
        assert_eq!(steps, expected);
        assert_eq!(last, (u.reed.gap, u.inlet));
        assert_eq!((u.power, u.microphone), (v.power, v.microphone));
        let (mut x, mut y) = ([0.; 24], [0.; 24]);
        a.sources(&mut x);
        b.sources(&mut y);
        assert_eq!(x, y);
    }
    assert!(moved);
}

#[test]
fn cancellation_silence_and_invalid_gestures() {
    let mut v = Voice::new(Setup::default()).unwrap();
    assert!(matches!(
        Voice::new(Setup {
            microphone_m: f64::NAN,
            ..Setup::default()
        }),
        Err(Refusal::Distance)
    ));
    for err in [
        v.gesture(1 << 24, 1234.0, 4e-4, 0.0),
        v.gesture(1, f64::NAN, 4e-4, 0.0),
        v.gesture(2, 1100.0, 0.0, 0.0),
        v.gesture(3, 4000.0, 4e-4, 0.3),
    ] {
        assert!(err.is_err());
    }
    for _ in 0..480 {
        assert_eq!(v.sample().unwrap().microphone, 0.0);
    }
    assert_eq!(*v.lifts(), [0.0; HOLES]);
    v.gesture(0, 1800.0, 4e-4, 0.0).unwrap();
    for _ in 0..9600 {
        v.sample().unwrap();
    }
    v.gesture(1 << 23, 1800.0, 4e-4, 0.0).unwrap();
    for _ in 0..240 {
        v.sample().unwrap();
    }
    assert!((v.lifts()[23] - 0.5).abs() < 1e-10);
    for _ in 0..9600 {
        v.sample().unwrap();
    }
    assert!(v.outlet(23).abs() > 0.0);
    assert_eq!(v.outlet(22), 0.0);
    v.gesture(1 << 23, 0.0, 4e-4, 0.0).unwrap();
    for _ in 0..24000 {
        v.sample().unwrap();
    }
    for _ in 0..480 {
        assert!(v.sample().unwrap().microphone.abs() < 1e-5);
    }
}

#[test]
fn g2_breath_let_go_from_high_pressure_falls_by_its_share() {
    // The tongue seals the reed, so only the muscles set the pressure.
    let fall = |from: f64, to: f64, ms: usize| {
        let mut v = Voice::new(Setup::default()).unwrap();
        let tongue = v.geometry.tongue_force;
        v.gesture(0, from, 0.0004, tongue).unwrap();
        for _ in 0..SAMPLE_RATE / 5 {
            v.sample().unwrap();
        }
        assert_eq!(v.pressure, from);
        for frame in 0..48 * ms {
            // The player's plan comes in rows of 5 ms and falls faster.
            if frame % 240 == 0 {
                v.gesture(0, to * (1. - 1e-6 * frame as f64), 0.0004, tongue)
                    .unwrap();
            }
            v.sample().unwrap();
        }
        (from - v.pressure) / from
    };
    // Measured on people: 7.1 (0.8) % of the peak in 10 ms.
    assert!((fall(4_800., 1_000., 10) - 0.071).abs() < 1e-6);
    assert!((fall(4_800., 1_000., 40) - 0.284).abs() < 1e-6);
    // Below 4.2 kPa the older assumption is the faster one, and stands.
    assert!((fall(1_800., 100., 30) - 0.5).abs() < 1e-6);
}

#[test]
fn moving_the_microphone_does_not_change_the_instrument() {
    // G3/G5. No per-distance gain matching. The all-closed bell is the only
    // source, so doubling distance should halve the amplitude.
    let a = sustain(Setup::default(), 0, 1800.0, 0.0004);
    let b = sustain(
        Setup {
            microphone_m: 1.0,
            ..Setup::default()
        },
        0,
        1800.0,
        0.0004,
    );
    let compact = sustain(
        Setup {
            directional: false,
            ..Setup::default()
        },
        0,
        1800.,
        0.0004,
    );
    let mut energies = [0.0; 4];
    for (i, (u, v)) in a.iter().zip(&b).enumerate() {
        let w = &compact[i];
        assert_eq!(u.broadside, v.broadside);
        assert_eq!(u.bell_pressure, [u.microphone, u.broadside]);
        assert_eq!(
            (u.inlet, u.reed.gap, u.bell_flow),
            (w.inlet, w.reed.gap, w.bell_flow)
        );
        assert_eq!(
            (u.inlet, u.reed.gap, u.bell_flow),
            (v.inlet, v.reed.gap, v.bell_flow)
        );
        if i > a.len() / 2 {
            energies[0] += u.microphone.powi(2);
            energies[1] += v.microphone.powi(2);
            energies[2] += w.microphone.powi(2);
            energies[3] += w.broadside.powi(2);
        }
    }
    assert!(((energies[0] / energies[1]).sqrt() - 2.0).abs() < 0.03);
    assert!(((energies[2] / energies[3]).sqrt() - 0.45 / 0.50).abs() < 0.02);
    // The directional end remains close to omnidirectional at the low
    // fundamental, with high partials concentrated along the axis.
    let window = |axis: bool| {
        a[a.len() / 2..]
            .iter()
            .enumerate()
            .map(|(i, s)| {
                let taper = 0.5 - 0.5 * (TAU * i as f64 / (a.len() / 2 - 1) as f64).cos();
                taper * if axis { s.microphone } else { s.broadside }
            })
            .collect::<Vec<_>>()
    };
    let axial = window(true);
    let side = window(false);
    let f = peak(&axial, 130, 165);
    let directivity = |hz| 0.45 * amplitude(&side, hz) / (0.5 * amplitude(&axial, hz));
    assert!((directivity(f) - 1.).abs() < 0.02);
    let high = 27. * f;
    assert!(amplitude(&axial, high) > 1e-6);
    assert!(
        (0.25..0.42).contains(&directivity(high)),
        "{high} Hz: {}",
        directivity(high)
    );
}

// G2. A force on the air of a duct with a blind end, as a fan exerts it,
// sends out sin(kx) of a wave from the place x, a volume source cos(kx).
// Whatever the far end opens into cancels between two places. Damped
// complex frequencies s = sigma + i omega make them sinh and cosh of sx/c.
// These leave out the wall losses, at most 0.2 % of the wavenumber here.
#[test]
fn g2_a_force_on_the_air_of_a_blind_duct() {
    let mut duct = profile::ORIGINAL.lower(false);
    let length = duct.length;
    duct.ports = 0;
    duct.pieces = vec![profile::Frustum {
        x0: 0.,
        x1: length,
        r0: 0.05,
        r1: 0.05,
    }];
    let setup = Setup {
        room_air: true,
        ..Setup::default()
    };
    let places = [CELLS / 19, CELLS / 4];
    let ring = |cell: usize| {
        let mut air = Column::new(&duct, CELLS, DT, setup);
        air.expose(cell + 1);
        air.thrust[cell] = 1.;
        (0..SAMPLE_RATE * STEPS / 10)
            .map(|_| {
                air.step(&[0.; HOLES], |_, _| Some(0.)).unwrap();
                air.thrust[cell] = 0.;
                air.bell_flow
            })
            .collect::<Vec<_>>()
    };
    let heard = places.map(ring);
    let c = Gas::room().c();
    let sigma = 300.;
    for hz in [200., 700., 1500.] {
        let omega = TAU * hz;
        let answer = |y: &[f64]| {
            y.iter().enumerate().fold([0.; 2], |[re, im], (i, v)| {
                let t = i as f64 * DT;
                let a = v * (-sigma * t).exp();
                [re + a * (omega * t).cos(), im - a * (omega * t).sin()]
            })
        };
        let [near, far] = [answer(&heard[0]), answer(&heard[1])];
        let times = |[a, b]: [f64; 2], [x, y]: [f64; 2]| [a * x - b * y, a * y + b * x];
        // Relative distance of near / far from f(near) / f(far).
        let miss = |f: fn(f64, f64) -> [f64; 2]| {
            let at = places.map(|i| {
                let t = (i as f64 + 0.5) * length / CELLS as f64 / c;
                f(sigma * t, omega * t)
            });
            let (l, r) = (times(near, at[1]), times(far, at[0]));
            (l[0] - r[0]).hypot(l[1] - r[1]) / r[0].hypot(r[1])
        };
        let force = miss(|a, b| [a.sinh() * b.cos(), a.cosh() * b.sin()]);
        let volume = miss(|a, b| [a.cosh() * b.cos(), a.sinh() * b.sin()]);
        assert!(force < 0.01 && volume > 0.5, "{hz} Hz: {force} {volume}");
    }
}

// G3/G5. Below the threshold of oscillation only the breath's turbulence
// sounds. At 6.3 to 7.9 kHz a plane-wave model of the same column, written
// separately in the frequency domain, puts a force in the pocket 21 to 28 dB
// above the same fluctuation in the slit, whose impedance hides it there.
// A slow push drives the stream as well from the pocket as from the slit: the
// part of the stream that crosses it directly, the 0.44 that has joined
// before it through the suction left behind. That suction also closes the
// reed. By the steady flows the free reed passes 0.81 of the change that a
// fixed opening would at 300 Pa and 0.28 at 900 Pa, so that 0.84 and 0.47 of
// the power remain. Without the direct part it would be 0.13 and 0.02.
#[test]
fn g3_mixing_turbulence_leaves_the_pocket() {
    let setup = Setup {
        tapered_chamber: true,
        ..Setup::default()
    };
    let hiss = |breath: f64, in_slit: bool| {
        let mut voice = Voice::new(setup).unwrap();
        assert_eq!(voice.column.thrust.len(), voice.eddies.len());
        assert!(voice.eddies.len() > 1);
        if in_slit {
            voice.column.expose(0);
        }
        voice
            .gesture(fingering(20).unwrap(), breath, 4e-4, 0.)
            .unwrap();
        (0..SAMPLE_RATE)
            .map(|_| voice.sample().unwrap().microphone)
            .skip(SAMPLE_RATE / 2)
            .collect::<Vec<_>>()
    };
    let power = |y: &[f64], lo: usize, hi: usize| {
        (lo..hi)
            .step_by(6)
            .map(|hz| amplitude(y, hz as f64).powi(2))
            .sum::<f64>()
    };
    for (breath, expected) in [(300., 0.7..1.1), (900., 0.4..0.65)] {
        let [slit, pocket] = [true, false].map(|in_slit| hiss(breath, in_slit));
        let gain = |lo, hi| power(&pocket, lo, hi) / power(&slit, lo, hi);
        let (low, high) = (gain(300, 800), gain(6300, 7900));
        assert!(expected.contains(&low), "{breath} Pa: low {low}");
        assert!((40.0..4000.0).contains(&high), "{breath} Pa: high {high}");
    }
    // Far apart, the places share one law and one strength but not their
    // eddies, and the first has the stream of a single place. Close together
    // they are that single place.
    let mut idle = Voice::new(setup).unwrap();
    let mut jets = [(1, 0.), (2, 1.), (2, 0.)]
        .map(|(places, crossing)| jet::Jet::new(&idle.geometry, 1.2, places, crossing));
    let mut sums = [0.; 3];
    for _ in 0..SAMPLE_RATE {
        let (mut whole, mut out, mut near) = ([0.; 1], [0.; 2], [0.; 2]);
        jets[0].pressures(50., 5e-6, &mut whole);
        jets[1].pressures(50., 5e-6, &mut out);
        jets[2].pressures(50., 5e-6, &mut near);
        assert_eq!(near, [0., whole[0]]);
        assert!((out[0] * 2f64.sqrt() - whole[0]).abs() < 1e-9);
        sums[0] += out[0] * out[0];
        sums[1] += out[1] * out[1];
        sums[2] += out[0] * out[1];
    }
    assert!((sums[0] / sums[1] - 1.).abs() < 0.1, "{sums:?}");
    assert!(sums[2].abs() < 0.05 * sums[0], "{sums:?}");
    // No breath, no force.
    for _ in 0..64 {
        assert_eq!(idle.sample().unwrap().microphone, 0.);
    }
    assert!(idle.column.thrust.iter().all(|&p| p == 0.));
}
