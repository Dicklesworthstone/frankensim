//! Lower a single flexible leaf and a flaring, keyed duct from SI cards.
//! The pitch chart is for players only. No pitch reaches the air column.
use super::{BladeStock, Description, Frustum, Gas, HOLES, Hole, ORIGINAL, Profile, numbers};
use crate::{Blade, PadModel, Setup, Voicing, blade::alloy};
use std::f64::consts::{PI, TAU};

pub const CURVED: Description = Description {
    performance: include_str!("../../../../data/instruments/descriptions/saxophone/soprano.tsv"),
    bore: Some(include_str!(
        "../../../../data/instruments/geometry/saxophone-soprano-curved-v1/bore.tsv"
    )),
    lattice: Some(include_str!(
        "../../../../data/instruments/geometry/saxophone-soprano-curved-v1/ports.tsv"
    )),
    ..ORIGINAL
};

pub const CURVED_FOIL: Description = Description {
    stock: Some(BladeStock::Foil),
    ..CURVED
};

pub const CURVED_KEYS: &str = include_str!(
    "../../../../data/instruments/geometry/saxophone-soprano-curved-v1/fingerings.tsv"
);

/// Centreline and turning angle, parameterised by actual bore length.
/// Positive x points forward, y up, z across the player's body. Angles
/// on the card run from the downward vertical towards the audience.
fn frame(at: f64) -> Option<(f64, f64, f64)> {
    if !at.is_finite() || at < 0. {
        return None;
    }
    let path =
        include_str!("../../../../data/instruments/geometry/saxophone-soprano-curved-v1/path.tsv");
    let mut rows = path.lines().filter(|s| !s.starts_with('#')).map(|s| {
        let [mm, degrees] = numbers(s);
        (mm * 0.001, degrees.to_radians())
    });
    let (mut s, mut a) = rows.next().unwrap();
    let (mut x, mut y) = (0., 0.);
    for (end, b) in rows {
        assert!(end > s);
        let step = at.min(end) - s;
        let curvature = (b - a) / (end - s);
        let next = a + curvature * step;
        if curvature == 0. {
            x += step * a.sin();
            y -= step * a.cos();
        } else {
            x += (a.cos() - next.cos()) / curvature;
            y += (a.sin() - next.sin()) / curvature;
        }
        if at <= end + 1e-12 {
            return Some((x, y, next));
        }
        a = b;
        s = end;
    }
    None
}

/// Positions and outward normals of the outlets, in flux-stream order.
/// The bell follows the chimneys and the breath intake is last.
/// Returns `None` for a port or station outside this design.
pub fn outlet_pose(profile: &Profile, index: usize) -> Option<([f64; 3], [f64; 3])> {
    if profile.ports != HOLES || index > HOLES + 1 {
        return None;
    }
    if index >= profile.ports {
        let (x, y, a) = frame(if index == profile.ports {
            profile.length
        } else {
            0.
        })?;
        return Some(([x, y, 0.], [a.sin(), -a.cos(), 0.]));
    }
    let h = profile.holes[index];
    let (x, y, a) = frame(h.x)?;
    let (side, front) = h.azimuth.sin_cos();
    let n = [a.cos() * front, a.sin() * front, side];
    let r = h.bore + h.chimney;
    Some(([x + r * n[0], y + r * n[1], r * n[2]], n))
}

pub fn curved_setup(gold: bool) -> Setup {
    Setup {
        description: if gold { CURVED_FOIL } else { CURVED },
        tapered_reed: false,
        separated_jet: true,
        side_loss: true,
        pads: PadModel::EqualArea,
        voicing: Voicing::AShortLow,
        mri_airway: true,
        ..Setup::default()
    }
}

#[cfg(all(
    feature = "fine-grid",
    any(test, not(target_arch = "wasm32"), not(feature = "direct-contact"))
))]
pub(crate) fn lever_player(
    voice: &crate::Voice,
    card: Description,
) -> Option<(crate::keybank::KeyBank<9>, crate::respiratory::Boundary)> {
    if !card.single_flap()
        || voice.geometry.ports != HOLES
        || voice.geometry.recovery.is_some()
        || voice.geometry.pinched.is_none()
    {
        return None;
    }
    let density = alloy::scalar(alloy::CARD, "density", "kg/m^3").ok()?;
    let [_, brass, ..] = row::<5>(CURVED.performance, "wall");
    let mass = 0.004
        * if card.stock.is_some() {
            density / brass
        } else {
            1.
        };
    include!("../../../../data/instruments/descriptions/saxophone/soprano-touch.rs")
}

/// The sheet follows the volume-equivalent radius of each cell. This
/// keeps the specified gauge even at a shoulder or abrupt terminal flare.
#[cfg(not(target_arch = "wasm32"))]
pub fn jacketed(setup: Setup) -> Option<crate::Voice> {
    use super::RingStock;
    let card = setup.description;
    if !card.single_flap() {
        return None;
    }
    let [thickness, density, hoop, nu, loss] = row(card.performance, "wall");
    let stock = if card.stock.is_some() {
        RingStock::yellow_gold().ok()?
    } else {
        RingStock {
            radial: hoop,
            hoop,
            density,
            cross: -nu / hoop,
            loss,
        }
    };
    let p = card.lower(false);
    let dx = p.length / crate::CELLS as f64;
    let mut outside = Vec::new();
    for i in 0..=crate::CELLS {
        let s = i as f64 * dx;
        let area = p.integrals(s - dx * 0.5, s + dx * 0.5).0 / dx;
        outside.push([s, (area / PI).sqrt() + thickness]);
    }
    outside.last_mut()?[0] = p.length;
    crate::Voice::sleeved(setup, stock, p.mouthpiece_length, &outside)
}

fn row<const N: usize>(card: &str, name: &str) -> [f64; N] {
    let mut rows = card
        .lines()
        .filter(|s| s.split_once('\t').is_some_and(|(k, _)| k == name));
    let values = numbers(rows.next().expect("missing flap card row"));
    assert!(rows.next().is_none());
    values
}

impl Description {
    /// Extra stroke on the 11 mm effective span after the second load.
    pub(crate) fn clamp_travel_mm(self) -> f64 {
        if !self.single_flap() {
            return 1.5;
        }
        let [advance] = row(self.performance, "advance");
        assert!((0.0..0.011).contains(&advance));
        1000. * advance
    }
}

pub(super) fn lower(card: Description) -> Profile {
    let [volume, neck] = row(card.performance, "chamber");
    let mut bore = card.bore.unwrap().lines().filter(|s| !s.starts_with('#'));
    let [origin, diameter] = numbers(bore.next().unwrap());
    assert_eq!(origin, 0.);
    let r = diameter * 0.0005;
    // The frustum's two ends and axial length preserve the measured
    // internal length, volume and join diameter simultaneously.
    let tip = (12. * volume / (PI * neck) - 3. * r * r).sqrt() * 0.5 - r * 0.5;
    assert!(tip > 0.);
    let mut pieces = vec![Frustum {
        x0: 0.,
        x1: neck,
        r0: tip,
        r1: r,
    }];
    for line in bore {
        let [mm, d] = numbers(line);
        let last = pieces.last().unwrap();
        let x1 = neck + 0.001 * mm;
        assert!(x1 > last.x1 && d > 0.);
        pieces.push(Frustum {
            x0: last.x1,
            x1,
            r0: last.r1,
            r1: d * 0.0005,
        });
    }
    let length = pieces.last().unwrap().x1;
    let mut ports = card
        .lattice
        .unwrap()
        .lines()
        .filter(|s| !s.starts_with('#'));
    let holes = std::array::from_fn(|i| {
        let line = ports.next().unwrap();
        let (data, _) = line.rsplit_once('\t').unwrap();
        let [mm, diameter, height, pad, degrees] = numbers(data);
        assert_eq!(
            data.split_once('\t').unwrap().0.parse::<usize>().unwrap(),
            i
        );
        let x = neck + 0.001 * mm;
        let bore = pieces[pieces.partition_point(|p| p.x1 <= x)].radius(x);
        let radius = 0.0005 * diameter;
        assert!(x > neck && radius > 0. && radius < bore && height > 0. && pad > diameter);
        Hole {
            x,
            radius,
            chimney: height * 0.001,
            bore,
            inlet: radius,
            cut: 0.,
            azimuth: degrees.to_radians(),
            pad_radius: pad * 0.0005,
            rise: radius,
        }
    });
    assert!(ports.next().is_none());
    let [hot, cold] = row(card.performance, "gas");
    let gas = vec![
        (0., Gas::mixture(hot, 0.0289, 29.5)),
        (length, Gas::mixture(cold, 0.0289, 29.5)),
    ];
    let [h, width, face, sheet, resonant, damping] = row(card.performance, "mode");
    let [pinch, span] = row(card.performance, "brace");
    let [contact, seat, slit, tilt, loss] = row(card.performance, "seat");
    let [patch, tongue_force, ramp] = row(card.performance, "touch");
    let k = face * sheet * (TAU * resonant).powi(2);
    let mut mass = face * sheet;
    let mut drag = 2. * damping * (k * mass).sqrt();
    let mut channel = slit;
    if card.stock.is_some() {
        let cane = include_str!(
            "../../../../data/matdb/seed-v1/cane-arundo-wetdry-obataya-jws1999/properties.tsv"
        );
        let wet = |key, unit| alloy::scalar(cane, key, unit).unwrap();
        let metal = |key, unit| alloy::scalar(alloy::CARD, key, unit).unwrap();
        // Equal flexural rigidity. A longitudinally webbed box section
        // of outside gauge H and cavity height h carries area proportional
        // to H - (1-web)h, but inertia proportional to H³ - (1-web)h³.
        // The air meets H, not the smaller mass-equivalent gauge.
        let [scale, web] = row(card.performance, "webbed");
        let ratio = wet("e-l-untreated-wet", "Pa") / metal("young", "Pa");
        let inner = ((scale.powi(3) - ratio) / (1. - web)).cbrt();
        assert!((0.0..1.).contains(&web) && (0.0..scale).contains(&inner));
        channel *= scale;
        let equivalent = channel - slit * (1. - web) * inner;
        // Project only the stock difference. The remaining inertia and
        // drag of the loaded mode are carried by the supporting tissues.
        drag -= wet("eta-l-untreated-wet", "1") * (k * mass).sqrt();
        mass += 0.236
            * face
            * (equivalent * metal("density", "kg/m^3")
                - slit * wet("density-untreated-wet", "kg/m^3"));
        drag += metal("loss", "1") * (k * mass).sqrt();
    }
    let z = drag / (2. * (k * mass).sqrt());
    let firm = k / span.powi(3);
    Profile {
        widths: &[],
        edge: [tilt, loss],
        arch: None,
        ports: HOLES,
        recovery: None,
        pinched: Some([pinch, firm * pinch / (face * span), mass * span, firm, z]),
        pieces,
        holes,
        length,
        gas,
        blade: Blade::reference(patch),
        barrel: neck,
        barrel_span: 0.,
        mouthpiece_length: neck,
        window_width: None,
        reed: [h, width, k * h / face, mass, k, z, contact, 2., seat, 0.],
        tongue_force,
        tongue_slew: tongue_force / ramp,
        slit: channel,
        noise: [1969., tip],
    }
}
