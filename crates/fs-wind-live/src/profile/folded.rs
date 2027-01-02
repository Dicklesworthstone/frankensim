//! A folded duct, opposed flexible leaves and a ten-digit player.
//! Stations follow the air, not the height of the case. Bends contribute
//! their true length. The observer folds the outlets back into the room.
use super::{BladeStock, Description, Frustum, HOLES, Hole, ORIGINAL, Profile, numbers};
use crate::{
    Blade, PadModel, Setup, Voice, Voicing,
    blade::alloy,
    keybank::KeyBank,
    respiratory::{Boundary, Grip},
};
use std::f64::consts::PI;

#[cfg(all(
    feature = "folded-player",
    any(test, all(target_arch = "wasm32", not(feature = "direct-contact")))
))]
mod packet;

pub const FOLDED: Description = Description {
    performance: include_str!("../../../../data/instruments/descriptions/bassoon/studio.tsv"),
    bore: Some(include_str!(
        "../../../../data/instruments/geometry/bassoon-folded-v1/bore.tsv"
    )),
    lattice: Some(include_str!(
        "../../../../data/instruments/geometry/bassoon-folded-v1/ports.tsv"
    )),
    // x and area in mm, mm². The last 10 mm overlap the bocal.
    channel: &[(0., 11.), (15., 36.), (27., 39.), (42., 24.)],
    widths: &[14.5, 10.2, 7.2, 4.9],
    ..ORIGINAL
};

pub fn setup(metal: bool) -> Setup {
    Setup {
        description: Description {
            stock: metal.then_some(BladeStock::Foil),
            ..FOLDED
        },
        tapered_reed: false,
        separated_jet: true,
        side_loss: true,
        pads: PadModel::EqualArea,
        voicing: Voicing::Open,
        mri_airway: true,
        ..Setup::default()
    }
}

/// Apply the short reattaching throat described by the performance card.
pub fn diffuser(v: Voice) -> Result<Voice, crate::Refusal> {
    let [contraction, loss, area] = row(FOLDED.performance, "diffuser");
    v.mixed_intake(contraction, loss, area)
}

fn row<const N: usize>(card: &str, tag: &str) -> [f64; N] {
    let mut lines = card
        .lines()
        .filter(|s| s.split_once('\t').is_some_and(|(k, _)| k == tag));
    let result = numbers(lines.next().expect("missing paired valve parameter"));
    assert!(lines.next().is_none());
    result
}

pub(super) fn lower(d: Description) -> Profile {
    let contour = d
        .channel
        .iter()
        .map(|&(x, a)| (0.001 * x, 0.001 * (a / PI).sqrt()))
        .chain(
            d.bore
                .unwrap()
                .lines()
                .filter(|s| !s.starts_with('#'))
                .map(|s| {
                    let [mm, diameter] = numbers(s);
                    (TIP + mm * 0.001, diameter * 0.0005)
                }),
        )
        .collect::<Vec<_>>();
    let pieces = contour
        .windows(2)
        .map(|pair| {
            let [(x0, r0), (x1, r1)] = [pair[0], pair[1]];
            assert!(x1 > x0 && r0 > 0. && r1 > 0.);
            Frustum { x0, x1, r0, r1 }
        })
        .collect::<Vec<_>>();
    let length = pieces.last().unwrap().x1;
    let mut ports = d.lattice.unwrap().lines().filter(|s| !s.starts_with('#'));
    let holes = std::array::from_fn(|i| {
        let mut fields = ports.next().unwrap().splitn(7, '\t');
        assert_eq!(fields.next().unwrap().parse::<usize>().unwrap(), i);
        let [mm, diameter, height, cover, angle] =
            std::array::from_fn(|_| fields.next().unwrap().parse::<f64>().unwrap());
        assert!(fields.next().is_some() && angle.is_finite());
        let x = TIP + 0.001 * mm;
        let bore = pieces[pieces.partition_point(|p| p.x1 < x)].radius(x);
        let radius = 0.0005 * diameter;
        assert!(x > TIP && radius > 0. && radius < bore && height > 0.);
        assert!(cover == 0. || cover > diameter);
        Hole {
            x,
            radius,
            chimney: height * 0.001,
            bore,
            inlet: radius,
            cut: 0.,
            azimuth: angle.to_radians(),
            pad_radius: cover * 0.0005,
            rise: radius,
        }
    });
    assert!(ports.next().is_none());
    let mut gas = Description::gas_stations(include_str!(
        "../../../../data/instruments/descriptions/bassoon/description.tsv"
    ));
    let base = gas.last().unwrap().0;
    for (x, _) in &mut gas {
        *x *= length / base;
    }

    let [face, width, rest, mut mass, k, mut z] = row(d.performance, "pair");
    let [span, firm] = row(d.performance, "support");
    let [cp, area, mut slit, skew, impact, arch] = row(d.performance, "slot");
    let [tongue_force, rise, seed] = row(d.performance, "touch");
    if d.stock.is_some() {
        // Two spaced leaves, bending together. Each skin is as heavy
        // as the original wet reed. Solve for the distance between
        // centroids at equal EI using the parallel axis theorem. All
        // three lengths are fractions of the local cane thickness.
        let cane = include_str!(
            "../../../../data/matdb/seed-v1/cane-arundo-wetdry-obataya-jws1999/properties.tsv"
        );
        let wet = |key, unit| alloy::scalar(cane, key, unit).unwrap();
        let gold = |key, unit| alloy::scalar(alloy::CARD, key, unit).unwrap();
        let gauge = wet("density-untreated-wet", "kg/m^3") / gold("density", "kg/m^3");
        let inertia = wet("e-l-untreated-wet", "Pa") / gold("young", "Pa");
        let centres = ((inertia - 2. * gauge.powi(3)) / (6. * gauge)).sqrt();
        assert!(centres > gauge);
        let external = (2. * z - wet("eta-l-untreated-wet", "1")) * (mass * k).sqrt();
        mass *= 2. * gold("density", "kg/m^3") * gauge / wet("density-untreated-wet", "kg/m^3");
        z = 0.5 * (external / (mass * k).sqrt() + gold("loss", "1"));
        slit *= centres + gauge;
    }
    let stiff = k / span.powi(3);
    Profile {
        widths: d.widths,
        edge: [skew, impact / 2.],
        arch: Some(arch),
        pieces,
        ports: HOLES,
        holes,
        length,
        gas,
        recovery: Some((cp, area)),
        pinched: Some([firm, stiff * firm / (face * span), mass * span, stiff, z]),
        reed: [
            rest,
            width,
            k * rest / face,
            mass,
            k,
            z,
            k * rest / (2. * slit).powi(2),
            2.,
            0.,
            0.,
        ],
        noise: [seed, contour[0].1],
        slit,
        tongue_force,
        tongue_slew: tongue_force / rise,
        barrel: 0.,
        barrel_span: 0.,
        mouthpiece_length: 0.,
        window_width: None,
        blade: Blade::reference(face),
    }
}

pub const TIP: f64 = 0.045;

/// Location of a station in the assembled instrument. The return leg
/// shares a common joint with the descending leg up to the two sockets.
/// All coordinates in metres. Y is up and Z faces the audience.
pub struct Route {
    pub socket: f64,
    pub fork: f64,
    pub bend: [f64; 2],
    pub long: f64,
    pub bell: f64,
    pub end: f64,
    pub outside: Vec<[f64; 2]>,
    crook: [f64; 7],
}

impl Route {
    pub fn assemble() -> Self {
        let contour = FOLDED.bore.unwrap();
        let last = |tag| {
            let [x, _] = numbers(
                contour
                    .lines()
                    .rev()
                    .find(|l| l.split_once('\t').is_some_and(|(part, _)| part == tag))
                    .unwrap(),
            );
            TIP + x * 0.001
        };
        let outside =
            include_str!("../../../../data/instruments/geometry/bassoon-folded-v1/outside.tsv")
                .lines()
                .filter(|l| !l.starts_with('#'))
                .map(|s| {
                    let [x, r] = numbers(s);
                    [TIP + x * 0.001, r * 0.001]
                })
                .collect();
        Self {
            socket: last("bocal"),
            fork: last("wing"),
            bend: [last("boot"), last("bend")],
            long: last("return"),
            bell: last("long"),
            end: last("bell"),
            outside,
            crook: row(FOLDED.performance, "crook"),
        }
    }

    pub fn radius(&self, x: f64) -> f64 {
        let i = self
            .outside
            .partition_point(|p| p[0] < x)
            .clamp(1, self.outside.len() - 1);
        let [[a, u], [b, v]] = [self.outside[i - 1], self.outside[i]];
        u + (v - u) * ((x - a) / (b - a)).clamp(0., 1.)
    }

    /// Locations of the sources in the recital room, m. Twenty-four
    /// branches followed by bell and mouth. The instrument leans 12°.
    pub fn source(&self, p: &Profile, i: usize) -> [f64; 3] {
        let [x, y, z] = if i == p.ports + 1 {
            self.axis(0.)
        } else if i == p.ports {
            self.axis(p.length)
        } else {
            self.mouth(i, p.holes[i])
        };
        let (s, c) = 12_f64.to_radians().sin_cos();
        [6.30 + x * c - y * s, 3.53 + z, 0.46 + y * c + x * s]
    }

    pub fn axis(&self, x: f64) -> [f64; 3] {
        let [inlet, outlet] = self.bend;
        let r = (outlet - inlet) / PI;
        if x >= outlet {
            let run = (x - self.long).max(0.);
            return [
                -r - 0.01 * run,
                x - outlet + run * (0.9999_f64.sqrt() - 1.),
                0.,
            ];
        }
        if x >= inlet {
            let a = (x - inlet) / r;
            return [r * a.cos(), -r * a.sin(), 0.];
        }
        let wing = (self.fork - x.max(self.socket)).max(0.);
        let mut p = [
            r + 0.027 * wing,
            inlet - x.max(self.socket) + wing * ((1. - 0.027_f64.powi(2)).sqrt() - 1.),
            0.,
        ];
        if x < self.socket {
            let [root, r1, angle, straight, r2, tip, yaw] = self.crook;
            let (a, b) = (angle.to_radians(), tip.to_radians());
            let s = self.socket - x;
            let u = ((s - root) / r1).clamp(0., a);
            let middle = s - root - a * r1;
            let v = a - ((middle - straight) / r2).clamp(0., a - b);
            let end = (middle - straight - (a - b) * r2).max(0.);
            let d = r1 * (1. - u.cos())
                + a.sin() * middle.clamp(0., straight)
                + r2 * (v.cos() - a.cos())
                + b.sin() * end;
            p[0] += d * yaw.to_radians().cos();
            p[2] -= d * yaw.to_radians().sin();
            p[1] += s.min(root)
                + r1 * u.sin()
                + a.cos() * middle.clamp(0., straight)
                + r2 * (a.sin() - v.sin())
                + b.cos() * end;
        }
        p
    }

    /// Inclined drillings bring the finger holes nearer one another.
    /// Port azimuth points outwards from the axis of its own leg.
    pub fn mouth(&self, i: usize, hole: Hole) -> [f64; 3] {
        let mut p = self.axis(hole.x);
        let d = self.radius(hole.x).max(hole.bore + 0.001);
        p[0] += d * hole.azimuth.sin();
        p[2] += d * hole.azimuth.cos();
        let incline = ((hole.bore + hole.chimney).powi(2) - d * d).max(0.).sqrt();
        p[1] += match i {
            3 | 7 | 8 => -incline,
            5 | 11 => incline,
            _ => 0.,
        };
        p
    }
}

/// The metal sections can be replaced along with the wooden body.
#[cfg(not(target_arch = "wasm32"))]
pub fn instrument(spec: Setup) -> Option<Voice> {
    use super::RingStock;
    let route = Route::assemble();
    let [density, radial, hoop, nu, loss] = row(spec.description.performance, "shell");
    let timber = RingStock {
        density,
        radial,
        hoop,
        cross: -nu / radial,
        loss,
    };
    let [density, hoop, nu, loss] = row(spec.description.performance, "alloy");
    let tube = RingStock {
        density,
        radial: hoop,
        hoop,
        cross: -nu / hoop,
        loss,
    };
    let gold = RingStock::yellow_gold().ok()?;
    Voice::sectioned(
        spec,
        |x| {
            if spec.description.stock.is_some() {
                gold
            } else if x <= route.socket || (route.bend[0]..=route.bend[1]).contains(&x) {
                tube
            } else {
                timber
            }
        },
        TIP,
        &route.outside,
    )
}

pub(crate) fn contacts(v: &Voice) -> Option<(KeyBank<10>, Boundary)> {
    if v.geometry.ports != HOLES || v.geometry.recovery.is_none() {
        return None;
    }
    let [mep_pa, seal_fraction, upper, lower, arm, backing, travel] =
        row(FOLDED.performance, "grip");
    let mut airway = Boundary::new(
        v,
        Grip {
            mep_pa,
            seal_fraction,
            upper,
            lower,
            arm,
            backing,
            travel,
        },
    )?;
    if !airway.ready(0.001, Some(0.8), Some(0.035)) {
        return None;
    }
    let keys = include!("../../../../data/instruments/descriptions/bassoon/studio-touch.rs");
    let mut hands = KeyBank::new(v, keys);
    let original = row::<6>(FOLDED.performance, "pair")[3];
    if v.geometry.reed[3] != original {
        let rho = alloy::scalar(alloy::CARD, "density", "kg/m^3").ok()?;
        let base = row::<4>(FOLDED.performance, "alloy")[0];
        for (port, ..) in keys {
            if v.geometry.holes[port].pad_radius > 0. {
                hands.slider(port, 0.004 * rho / base);
            }
        }
    }
    Some((hands, airway))
}

/// Inlet, blade kinematics, loads and flow in SI at a single audio frame.
pub fn aperture(v: &Voice, s: crate::Sample) -> [f32; 16] {
    let r = s.reed;
    let [height, share, _, gap, support, area] = v.section(r.gap);
    [
        s.inlet,
        s.mouth,
        s.breath,
        r.gap,
        height,
        share,
        gap,
        support,
        area,
        r.velocity,
        r.pressure_force,
        r.spring,
        r.damping,
        r.contact,
        r.tongue,
        r.jet,
    ]
    .map(|x| x as f32)
}

/// Shared projection of the acoustic state. The caller supplies the
/// contact, intake and wall readouts and accumulates the three powers
/// and mean square pressure over the interval represented by this row.
pub fn project(v: &Voice, s: crate::Sample, averages: [f64; 4], row: &mut [f32; 256]) {
    for i in 0..HOLES {
        row[66 + i] = v.lifts()[i] as f32;
        row[90 + i] = v.chimney_pressure(i) as f32;
        row[114 + i] = v.outlet(i) as f32;
    }
    for i in 0..38 {
        let j = i * (crate::CELLS / 38);
        row[138 + i] = v.pressure(j) as f32;
        row[176 + i] = v.axial_flow(j) as f32;
    }
    let air = v.airway();
    let n = air.oral().count();
    for i in 0..14 {
        if let Some((_, p)) = air.oral().nth(i * n / 14) {
            row[214 + i] = p as f32;
        }
    }
    row[246..250].copy_from_slice(&averages.map(|x| x as f32));
    row[249] = row[249].sqrt();
    row[250..].copy_from_slice(
        &[
            s.reed.jet,
            s.reed.gap,
            s.breath,
            s.mouth,
            air.glottis_flow_m3_s,
            s.bell_flow,
        ]
        .map(|x| x as f32),
    );
}

#[cfg(not(target_arch = "wasm32"))]
pub fn player(v: &Voice) -> Option<crate::Performer<10>> {
    let (hands, airway) = contacts(v)?;
    Some(crate::Performer::from_parts(v, hands, airway))
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use super::*;

    #[test]
    fn folding_the_column_preserves_acoustic_distance() {
        let route = Route::assemble();
        let profile = FOLDED.lower(false);
        assert_eq!(route.end, profile.length);
        let distance = |a: [f64; 3], b: [f64; 3]| {
            a.into_iter()
                .zip(b)
                .map(|(x, y)| (x - y).powi(2))
                .sum::<f64>()
                .sqrt()
        };
        let mut sum = 0.;
        let mut prev = route.axis(0.);
        for i in 1..=10000 {
            let p = route.axis(route.end * (i as f64 / 10000.));
            sum += distance(prev, p);
            prev = p;
        }
        assert!((sum - route.end).abs() < 0.00001, "arc length {sum}");
        assert!(prev[1] > 1.28 && prev[1] < 1.30);
        let [a, b] = route.bend;
        assert!((distance(route.axis(a), route.axis(b)) * PI - 2. * (b - a)).abs() < 1e-12);
        for (i, p) in profile.holes.iter().enumerate() {
            let delta = distance(route.axis(p.x), route.mouth(i, *p));
            assert!(delta > p.bore && delta <= 0.05, "port {i}");
        }
    }

    #[test]
    fn repeated_breath_starts_an_oscillation_and_the_vent_changes_it() {
        // No frequency, phase, noise sample or pitch correction in the drive.
        let run = |vent: u32, metal| {
            let mut column = diffuser(instrument(setup(metal)).unwrap()).unwrap();
            let mut hands = player(&column).unwrap();
            let mut samples = Vec::new();
            let mut max_force = 0_f64;
            for (frames, p, tongue) in [(1920, 0., 0.29), (3600, 4439., 0.29), (11300, 4439., 0.)] {
                column
                    .gesture(14674435 | vent, p, 0.000441, tongue)
                    .unwrap();
                column.lip_support(0.434).unwrap();
                hands.command(&column);
                for _ in 0..frames {
                    let s = hands.sample(&mut column, |_, _, _| {}).unwrap();
                    max_force = max_force.max(s.reed.tongue.abs());
                    samples.push(s.inlet);
                }
            }
            let mut row = [0.; 66];
            hands.read(&column, &mut row);
            assert!(max_force > 0. && row[..50].chunks_exact(5).any(|p| p[2] > 0.));
            samples
        };
        let original = run(0, false);
        assert_eq!(original, run(0, false));
        let metal = run(0, true);
        let vented = run(4, false);
        // Count cycles over the final 150 ms. A two-cycle margin admits
        // variation with pressure and discretisation but rejects an octave.
        let tail = &original[original.len() - 7200..];
        let crossings = tail.windows(2).filter(|w| w[0] <= 0. && w[1] > 0.).count();
        assert!((33..=37).contains(&crossings), "B flat, {crossings} cycles");
        for variant in [&vented, &metal] {
            assert!(variant.iter().all(|x| x.is_finite()));
            assert!(
                original
                    .iter()
                    .zip(variant)
                    .any(|(x, y)| (x - y).abs() > 100.)
            );
        }
    }
}
