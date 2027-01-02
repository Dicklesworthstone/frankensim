//! Lower the same duct primitives used by fs-duct. Keep their exact breakpoints
//! for geometry. Short measured sections do not set the audio step size.
use fs_biomech::vibration::THIGH_SKIN;
use std::f64::consts::PI;

mod flared;
#[cfg(all(
    feature = "fine-grid",
    any(test, not(target_arch = "wasm32"), not(feature = "direct-contact"))
))]
pub mod folded;
#[cfg(not(target_arch = "wasm32"))]
pub use flared::jacketed;
#[cfg(all(
    feature = "fine-grid",
    any(test, not(target_arch = "wasm32"), not(feature = "direct-contact"))
))]
pub(crate) use flared::lever_player;
pub use flared::{CURVED, CURVED_FOIL, CURVED_KEYS, curved_setup, outlet_pose};
mod straight;
#[cfg(feature = "fine-grid")]
pub mod player;
pub use straight::{DUDUK, DUDUK_GOLD, DUDUK_LOW, duduk_setup};
#[cfg(feature="fine-grid")]
pub use straight::duduk_player;

pub const CARD: &str = include_str!(
    "../../../data/instruments/descriptions/clarinet/performances/BbClar.mf.D3.performance"
);
pub const CHART: &str = include_str!(
    "../../../data/instruments/geometry/clarinet-buffet-prestige-1981-taillard2016/fingerings.tsv"
);
// Interpret the UNSW diagrams in Buffet hole numbers. Keep the inferred
// fingerings separate from the 21 printed normal fingerings, in both hosts.
const ADDITIONAL: &str = include_str!(
    "../../../data/instruments/descriptions/clarinet/performances/chromatic-fingerings.tsv"
);
pub const HOLES: usize = 24;

/// Authored double-reed specimen. Holes numbered from tip to bell.
pub const CONSERVATOIRE: Description = Description {
    performance: include_str!(
        "../../../data/instruments/descriptions/oboe/description-conservatoire-v1.tsv"
    ),
    ..ORIGINAL
};

/// Experimental double-reed edge card. Uniform offsets across the
/// equivalent width, ± one estimated tip gauge. χ = 1 s/m corresponds
/// to e ≈ 0.594 at 1 m/s for an isolated Hunt–Crossley impact.
/// Both are hypotheses about uneven, wet cane, not measurements.
pub const CONSERVATOIRE_WET: Description = Description {
    edge: [60e-6, 1.0],
    ..CONSERVATOIRE
};

/// Substitute the measured channel up to the cork, keeping the same
/// blades, body, fingering and gas. Hybrid specimen for a controlled trial.
pub const CONSERVATOIRE_CAST: Description = Description {
    channel: &REED_MOULD,
    widths: &MOULD_WIDTH,
    inlet_jet: true,
    ..CONSERVATOIRE_WET
};

/// Same shaped channel, with the axial bending and mass of soaked cane.
///
/// The blades are arched across the tip and touch at both corners at rest.
/// A shallow orthotropic shell of the cast reed (Almeida et al. 2007, tip
/// 7.1 mm wide, 2.5 mm² open) shows how the arch closes. Lips on the
/// scrape press it flat. Breath pressure leaves a share of its closing as
/// arch: 0.57, 0.49, 0.40 and 0.26 for corners 0.4, 0.5, 0.6 and 0.75 as
/// thick as the centre. No gauge reading of this reed exists, so the
/// scrape is a choice among four oboe profiling templates on sale. Their
/// tips are 0.065, 0.045, 0.025 and -0.005 mm thinner at the sides than
/// in the middle (Reeds 'n Stuff US 024, 033, 014 and 028,
/// https://hodgeproductsinc.com/reed-machines-oboe-profiling-machine/).
/// This one has corners 0.06 mm thinner than a middle of 0.10 mm. It was
/// chosen by ear over the flatter 0.45, which sounded glassy, so the
/// treble of this reed confirms nothing.
///
/// Both lips rest on the scrape. Teachers let 1.6 to 3.2 mm of the tip
/// into the mouth (Embou-Sure, page 8, 1/16 to 1/8 inch). Here an easy embouchure
/// lets in 2 mm and a firm one the full 3.2, an assumption of this player.
/// The load of living skin there replaces the wet card's guesses of lip
/// mass and lip loss. No measurement of lips was found. These are the
/// values of a thigh, the softer of two sites in one study. With the
/// other, a forearm, the highest notes barely speak. A second study of
/// forearms (Kearney et al. 2015, doi:10.1088/0031-9155/60/17/6975, 18.1
/// kPa and 2.0 Pa s up to 1 kHz) would give the easy bite the same damping
/// within 5 % and 15 % less mass. See `Profile::rest_lips`.
pub const CONSERVATOIRE_SOAKED: Description = Description {
    stock: Some(BladeStock::Soaked),
    edge: [0., 1.],
    arch: Some(0.565),
    lips: Some([0.002, 0.0032]),
    ..CONSERVATOIRE_CAST
};

/// A second reed for the same body: a thinner scrape on a measured staple.
///
/// The wet card sweeps 55.5 mm² for each metre its slit closes, a number
/// without a source. That makes the reed yield like 190 mm³ of air, twice
/// what its lips allow, and pulls every note of the scale by a different
/// amount. Here the same arched shell that gives the slit its shape also
/// gives the leaves: 17.1 mm² swept, their stiffness under an easy and a
/// firm bite, the cane that moves and the part of the lips it carries.
/// The rows `shell-` of the derivation card hold them with their inputs.
///
/// One input is a choice: the scrape is 0.9 as thick as the template's.
/// Reed makers test a finished reed by its crow, a C sounded without lips
/// or oboe. With the full scrape this reed would crow above it. The test
/// `g2_reed_alone_crows_near_c` holds that, and no recording was used.
pub const CONSERVATOIRE_SCRAPED: Description = Description {
    channel: &STAPLED,
    widths: MOULD_WIDTH.split_at(9).0,
    shell: true,
    stroke: Some(0.827),
    arch: Some(0.565),
    edge: [0., 1.],
    ..CONSERVATOIRE_CAST
};

/// Normal (non-overtone) posture from Kaburagi et al., figure 5.
/// The long tube identifies the MRI experiment, not an extra bore.
/// A wind player's proxy, not a measurement of the performer.
pub const CONSERVATOIRE_TRACT: crate::Voicing = crate::Voicing::BLongLow;

/// Reproduce the earlier noise source using the blade split section
/// on the same mould. Control for the expansion-area substitution.
pub const CONSERVATOIRE_SOAKED_SPLIT: Description = Description {
    inlet_jet: false,
    ..CONSERVATOIRE_SOAKED
};

// Almeida, Vergez & Caussé (2007), https://arxiv.org/abs/physics/0607011
// Fig. 14, approximate readings of the bottom trace (mm, mm²). Section
// IV B gives the 4 mm² constriction at 28 mm. Preserve the shoulder over
// a short frustum. Join the last reading to the authored 72 mm socket.
const REED_MOULD: [(f64, f64); 17] = [
    (0., 2.5),
    (2.5, 2.8),
    (3., 2.5),
    (5., 3.4),
    (10., 4.4),
    (15., 4.6),
    (18., 5.5),
    (23., 6.3),
    (25., 5.9),
    (27.5, 6.6),
    (28., 4.),
    (34., 4.9),
    (42., 6.5),
    (50., 8.7),
    (60., 11.2),
    (65., 12.8),
    (69., 14.3),
];

// Width readings (mm) from the dashed trace in the same mould, at the first
// stations of REED_MOULD. Beyond 50 mm height and width coincide on the plot.
const MOULD_WIDTH: [f64; 14] = [
    6.5, 6.5, 6.5, 6.5, 6.5, 6.0, 5.7, 4.8, 4., 3.6, 2.8, 3., 3.2, 3.4,
];

// The cast cane to 23 mm, then the staple of a 1962 Mönnig oboe, which has
// no waist: 1.74 mm across at 7 mm, widening evenly to 4.8 mm at 65 mm
// (Nederveen, Acoustical Aspects of Woodwind Instruments, 1969). Below its
// end the well steps back to the bore. The staple is taken as round.
const STAPLED: [(f64, f64); 12] = [
    (0., 2.5),
    (2.5, 2.8),
    (3., 2.5),
    (5., 3.4),
    (10., 4.4),
    (15., 4.6),
    (18., 5.5),
    (23., 6.3),
    (25., 5.682),
    (65., 18.096),
    (65.2, 18.096),
    (67., 12.566),
];

/// Same playing geometry and air. This selects the blade stock. The
/// native column can also load the barrel through `Voice::sleeved`.
pub const CONSERVATOIRE_GOLD: Description = Description {
    stock: Some(BladeStock::Gold),
    ..CONSERVATOIRE_WET
};

/// Redesign only the blade section to recover the cane's moving mass
/// and static compliance. Internal loss and the jet path still change.
pub const CONSERVATOIRE_FOIL: Description = Description {
    stock: Some(BladeStock::Foil),
    ..CONSERVATOIRE_WET
};

/// Plane-stress material of a cylindrical pressure vessel. The radial
/// and circumferential axes are principal directions.
#[cfg(not(target_arch = "wasm32"))]
#[derive(Clone, Copy)]
pub struct RingStock {
    pub density: f64, // kg/m³
    pub radial: f64,  // Young's modulus, Pa
    pub hoop: f64,    // Young's modulus, Pa
    pub cross: f64,   // reciprocal off-diagonal compliance, 1/Pa
    pub loss: f64,    // inverse Q at the breathing resonance
}

#[cfg(not(target_arch = "wasm32"))]
impl RingStock {
    pub const GRENADILLA: Self =
        include!("../../../data/instruments/descriptions/oboe/grenadilla.rs");

    pub fn yellow_gold() -> Result<Self, crate::Refusal> {
        use crate::blade::alloy::{CARD, scalar};
        let hoop = scalar(CARD, "young", "Pa")?;
        Ok(Self {
            density: scalar(CARD, "density", "kg/m^3")?,
            radial: hoop,
            hoop,
            cross: -scalar(CARD, "nu", "1")? / hoop,
            loss: scalar(CARD, "loss", "1")?,
        })
    }
}

#[derive(Clone, Copy)]
enum BladeStock {
    Gold,
    Foil,
    Soaked,
}

/// An immutable performance with optional lattice or chimney measurements.
/// All variants use the same hole numbering and fingering chart.
#[derive(Clone, Copy)]
pub struct Description {
    stock: Option<BladeStock>,
    channel: &'static [(f64, f64)],
    /// Widest inside width at the first stations of `channel`, mm. Round
    /// after the last one.
    widths: &'static [f64],
    /// Leaves from the derivation card's `shell-` rows, with their lips.
    shell: bool,
    /// Force of the tongue's fullest stroke, N, where it is not the force
    /// that holds the slit shut. A tongue weighs the same on any reed.
    stroke: Option<f64>,
    inlet_jet: bool,
    yielding_pair: bool,
    edge: [f64; 2],
    /// Arched leaves whose corners just touch at rest: the share of a
    /// closing by pressure that stays as arch. See slot.rs.
    arch: Option<f64>,
    /// How much of the tip is inside the mouth, m, for an easy and a firm
    /// embouchure. Skin behind it replaces the card's lip mass and loss.
    lips: Option<[f64; 2]>,
    performance: &'static str,
    lattice: Option<&'static str>,
    bore: Option<&'static str>,
    cutting: Option<usize>,
    four_c: bool,
}

pub const ORIGINAL: Description = Description {
    stock: None,
    channel: &[],
    widths: &[],
    shell: false,
    stroke: None,
    inlet_jet: false,
    yielding_pair: false,
    edge: [0.; 2],
    arch: None,
    lips: None,
    performance: CARD,
    lattice: None,
    bore: None,
    cutting: None,
    four_c: false,
};

// Moers & Kergomard, Appendix A. Neither the ends of the instrument nor
// inter-hole stations were surveyed. This is a controlled hybrid.
pub const HYBRID: Description = Description {
    lattice: Some(include_str!(
        "../../../data/instruments/geometry/clarinet-yamaha-y250-moers2011/dimensions.tsv"
    )),
    ..ORIGINAL
};

/// Greenham's observed undercuts on the Prestige lattice. Only the cuts
/// and replacement pad sizes come from the R13, not the host instrument.
pub const CLT051: Description = Description {
    cutting: Some(2),
    ..ORIGINAL
};
pub const CLT077_078: Description = Description {
    cutting: Some(3),
    ..ORIGINAL
};

// Separate specimens. Keep the cut-only cases as controls on the original
// bore. The hybrid below also replaces the barrel and two central diameters.
const R13: &str = include_str!("../../../data/instruments/descriptions/clarinet/r13-bore.tsv");
pub const HYBRID_051: Description = Description {
    bore: Some(R13),
    ..CLT051
};
pub const HYBRID_077_078: Description = Description {
    bore: Some(R13),
    ..CLT077_078
};

#[derive(Clone, Copy, Debug)]
pub struct Frustum {
    pub x0: f64,
    pub x1: f64,
    pub r0: f64,
    pub r1: f64,
}

impl Frustum {
    pub(crate) fn radius(self, x: f64) -> f64 {
        self.r0 + (self.r1 - self.r0) * ((x - self.x0) / (self.x1 - self.x0))
    }

    fn volume(length: f64, a: f64, b: f64) -> f64 {
        PI * length * (a * a + a * b + b * b) / 3.0
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Hole {
    pub x: f64,
    /// Minimum (outer) radius, also the radius of the radiating aperture.
    pub radius: f64,
    pub chimney: f64,
    pub bore: f64,
    /// Radius at the bore wall and depth to the straight part, in metres.
    pub inlet: f64,
    pub cut: f64,
    /// Radians from the front towards +y. Estimated from keywork, not
    /// present in the axial bore survey.
    pub azimuth: f64,
    /// Contemporary replacement-part proxy. Zero denotes a finger hole.
    pub pad_radius: f64,
    /// Clearance between chimney and centre of the fully raised pad (m).
    pub rise: f64,
}

impl Hole {
    /// Extra volume / S and reduction in S ∫dx/A, referred to the straight
    /// chimney area S. The integral for a frustum is depth / (π r₀ r₁).
    pub(crate) fn cut_lengths(self) -> (f64, f64) {
        let k = self.inlet / self.radius;
        (
            self.cut * (k - 1.0) * (k + 2.0) / 3.0,
            self.cut * (1.0 - 1.0 / k),
        )
    }

    /// Acoustic mouth in the same axial, lateral and front coordinates as
    /// the receivers. The outside of the chimney is the emitting port.
    pub fn centre(self) -> [f64; 3] {
        let radius = self.bore + self.chimney;
        let (sin, cos) = self.azimuth.sin_cos();
        [self.x, radius * sin, radius * cos]
    }
}

// Rounded outer lip in the drawing. The specimen's saddle is unmeasured.
pub const RIM_WIDTH: f64 = 0.00105;
// The first 28.9 mm of the seated profile run between tenon ends.
// Assume equal sockets in a nominal 65 mm RC barrel for the outer shell.
pub const BARREL_SPAN: f64 = 0.0289;
pub const BARREL_SOCKET: f64 = (0.065 - BARREL_SPAN) / 2.;
const WINDOW: f64 = 0.031;
const THROAT: f64 = 0.038;

#[derive(Clone, Copy)]
pub(crate) struct Gas {
    pub density: f64,
    pub bulk: f64,
    pub nu: f64,
}

impl Gas {
    // Ideal mixtures at the card pressure, room-temperature molar heat capacities.
    // Transport uses Sutherland's dry air approximation throughout.
    fn mixture(t: f64, molar_mass: f64, cp: f64) -> Self {
        let r = 8.314_462_618;
        let density = 101_325.0 * molar_mass / (r * t);
        let bulk = 101_325.0 * cp / (cp - r);
        let nu = 1.458e-6 * t.sqrt() * t / ((t + 110.4) * density);
        Self { density, bulk, nu }
    }

    pub fn room() -> Self {
        Self::mixture(293.15, 0.028965, 29.12)
    }

    pub fn c(self) -> f64 {
        (self.bulk / self.density).sqrt()
    }
}

pub struct Profile {
    widths: &'static [f64],
    pub(crate) edge: [f64; 2],
    pub(crate) arch: Option<f64>,
    /// Active prefix of the fixed-capacity gesture and receiver arrays.
    pub ports: usize,
    pub(crate) recovery: Option<(f64, f64)>,
    pub(crate) pinched: Option<[f64; 5]>,
    pub pieces: Vec<Frustum>,
    pub blade: crate::Blade,
    /// Source hole number minus one. The clarinet counts from the bell,
    /// the Conservatoire body from the tip. Only the first ports are active.
    pub holes: [Hole; HOLES],
    pub length: f64,
    pub barrel: f64,
    pub barrel_span: f64,
    pub(crate) mouthpiece_length: f64,
    window_width: Option<[f64; 2]>,
    pub(crate) reed: [f64; 10],
    pub(crate) tongue_force: f64,
    pub(crate) tongue_slew: f64,
    pub(crate) slit: f64,
    pub(crate) noise: [f64; 2],
    gas: Vec<(f64, Gas)>,
}

/// One value of the reed's derivation card.
fn cane(key: &str) -> f64 {
    include_str!(
        "../../../data/instruments/geometry/oboe-conservatoire-loree-authored-v1/reed-blade-derivation.tsv"
    )
    .lines()
    .find_map(|line| {
        let (name, fields) = line.split_once('\t')?;
        if name != key {
            return None;
        }
        fields.split('\t').next()?.parse::<f64>().ok()
    })
    .expect("blade mechanics card")
}

// The only input text is the checked-in immutable performance. A schema change
// must fail the build's tests instead of silently using another instrument.
fn numbers<const N: usize>(line: &str) -> [f64; N] {
    let mut fields = line.split_ascii_whitespace().skip(1);
    let row = std::array::from_fn(|_| {
        let x: f64 = fields.next().expect("card field").parse().expect("number");
        assert!(x.is_finite() && x >= 0.0);
        x
    });
    assert!(fields.next().is_none());
    row
}

impl Description {
    pub(crate) fn single_flap(self) -> bool {
        self.performance.starts_with("frankensim.flap-duct.v1")
    }

    /// On an opposed valve, treat the indentation and impact coefficients
    /// as those of each edge against a rigid anvil. A single blade resting
    /// against a rigid lay is unchanged.
    #[must_use]
    pub const fn yielding_pair(mut self) -> Self {
        self.yielding_pair = true;
        self
    }

    pub(crate) fn paired(self) -> bool {
        self.performance
            .starts_with("frankensim.wind-description.v1")
    }

    pub(crate) fn folded(self) -> bool {
        self.performance
            .starts_with("frankensim.wind-description.v1\tfolded")
    }

    fn gas_stations(card: &str) -> Vec<(f64, Gas)> {
        card.lines()
            .filter(|l| l.starts_with("bore.gas_station."))
            .map(|l| {
                let [s, t, n, o, ar, co2, water] =
                    numbers(&format!("gas {}", l.split('\t').nth(1).unwrap()));
                let m = 28.0134 * n + 31.9988 * o + 39.948 * ar + 44.0095 * co2 + 18.0153 * water;
                let cp = 29.12 * n + 29.38 * o + 20.79 * ar + 37.13 * co2 + 33.58 * water;
                (s, Gas::mixture(t, m * 0.001, cp))
            })
            .collect()
    }

    // Identical blades: each travels half the relative gap. The card
    // already halves the single-blade mass and stiffness. Pressure acts
    // on the common area once, including for displaced volume.
    fn lower_pair(self) -> Profile {
        let dims = include_str!(
            "../../../data/instruments/geometry/oboe-conservatoire-loree-authored-v1/dimensions.tsv"
        );
        let value = |name: &str| -> f64 {
            self.performance
                .lines()
                .filter_map(|l| l.split_once('\t'))
                .find(|(k, _)| *k == name)
                .unwrap()
                .1
                .split('\t')
                .next()
                .unwrap()
                .parse()
                .unwrap()
        };
        let mut rows = dims.lines().skip(2);
        let mut next = |part: &str, id: &str, q: &str| -> f64 {
            let mut f = rows.next().unwrap().split('\t');
            assert_eq!(f.next(), Some(part));
            assert!(f.next().unwrap().starts_with(id));
            assert_eq!(f.next(), Some(q));
            let v = f.next().unwrap().parse::<f64>().unwrap();
            assert_eq!(f.next(), Some("m"));
            assert!(v.is_finite() && v >= 0.);
            v
        };
        let stations: [_; 17] = std::array::from_fn(|_| {
            (
                next("bore", "station-", "axial-position"),
                next("bore", "station-", "diameter") / 2.,
            )
        });
        // Integrate the equivalent-area sections at the original stations,
        // including the sub-cell step into the staple. No resampling to dx.
        let hybrid;
        let contour = if self.channel.is_empty() {
            &stations[..]
        } else {
            hybrid = self
                .channel
                .iter()
                .map(|&(mm, area)| (mm * 1e-3, (area / PI).sqrt() * 1e-3))
                .chain(stations.iter().copied().filter(|&(x, _)| x >= 0.072))
                .collect::<Vec<_>>();
            &hybrid[..]
        };
        let pieces: Vec<_> = contour
            .windows(2)
            .map(|w| {
                let [(x0, r0), (x1, r1)] = [w[0], w[1]];
                assert!(x1 > x0 && r0 > 0. && r1 > 0.);
                Frustum { x0, r0, x1, r1 }
            })
            .collect();
        let length = pieces.last().unwrap().x1;
        let mut holes = Vec::new();
        for i in 1..=23 {
            let id = format!("hole-{i:02}");
            let mut read = |q| next("tone-holes", &id, q);
            let x = read("axial-position");
            let radius = read("hole-diameter") / 2.;
            let chimney = read("hole-length-shortest");
            let bore = pieces.iter().find(|f| x <= f.x1).unwrap().radius(x);
            assert!(radius > 0. && radius < bore && chimney > 0.);
            // Authored back vents and side keys. Separate the B-flat pair.
            let azimuth = match i {
                1..=3 => PI,
                9 => -0.4,
                10 => 0.4,
                4 | 5 | 12 | 16 | 18 | 20 => PI / 2.,
                _ => 0.,
            };
            holes.push(Hole {
                x,
                radius,
                chimney,
                bore,
                inlet: radius,
                cut: 0.,
                azimuth,
                pad_radius: radius + 0.0015,
                rise: radius,
            });
        }
        assert!(rows.all(|r| !r.starts_with("tone-holes\t") && !r.starts_with("bore\t")));
        let ports = holes.len();
        holes.resize(HOLES, holes[ports - 1]);
        let gas = Self::gas_stations(self.performance);
        assert_eq!(gas.len(), 14);
        let rest = value("reed.rest_opening_m");
        let k = value("reed.stiffness_n_m");
        let closing = value("reed.closing_pressure_pa");
        // Estimated contact at one tip thickness (60 µm) per yielding
        // surface. Two identical edges in series carry the same force.
        // Each sees half the indentation and half the relative velocity,
        // including during partial contact across the skew edge.
        let force = k * rest;
        let faces = if self.yielding_pair { 2. } else { 1. };
        let [skew, loss] = self.edge;
        let mut pair = Profile {
            widths: self.widths,
            edge: [skew, loss / faces],
            arch: self.arch,
            pieces,
            ports,
            holes: holes.try_into().unwrap(),
            length,
            gas,
            recovery: Some((
                value("reed.staple_recovery_cp"),
                value("reed.staple_recovery_area_m2"),
            )),
            pinched: Some([
                value("at.eb6.reed.rest_opening_m"),
                value("at.eb6.reed.closing_pressure_pa"),
                value("at.eb6.reed.mass_kg"),
                value("at.eb6.reed.stiffness_n_m"),
                value("at.eb6.reed.damping_ratio"),
            ]),
            reed: [
                rest,
                value("reed.width_m"),
                closing,
                value("reed.mass_kg"),
                k,
                value("reed.damping_ratio"),
                force / (faces * 60e-6_f64).powi(2),
                2.,
                0.,
                0.,
            ],
            noise: [
                value("reed.constriction_noise_seed"),
                // Jet::pressure computes the sudden expansion just past
                // the slit. The mould replaces that receiving area too.
                if self.inlet_jet {
                    contour[0].1
                } else {
                    value("reed.constriction_noise_duct_radius_m")
                },
            ],
            slit: 60e-6,
            tongue_force: force,
            tongue_slew: force / 0.005,
            barrel: 0.,
            barrel_span: 0.,
            mouthpiece_length: 0.,
            window_width: None,
            // The beam is never used for a symmetric pair.
            blade: crate::Blade::reference(26e-6),
        };
        if self.shell {
            pair.lip_shells();
            pair.reed[6] = pair.reed[4] * pair.reed[0] / (faces * 60e-6_f64).powi(2);
        }
        if let Some(full) = self.stroke {
            pair.tongue_force = full;
            pair.tongue_slew = full / 0.005;
        }
        if let Some(bite) = self.lips {
            pair.rest_lips(bite);
        }
        if let Some(card) = self.stock {
            pair.substitute_blades(card);
        }
        pair
    }

    /// Substitute the estimated Yamaha 4C independently of the body.
    pub const fn yamaha_4c(mut self) -> Self {
        self.four_c = true;
        self
    }

    pub fn lower(self, use_card_pull: bool) -> Profile {
        #[cfg(all(
            feature = "fine-grid",
            any(test, not(target_arch = "wasm32"), not(feature = "direct-contact"))
        ))]
        if self.folded() {
            return folded::lower(self);
        }
        if self.single_flap() {
            return flared::lower(self);
        }
        if self.performance == DUDUK.performance {
            return straight::lower(self);
        }
        if self.paired() {
            return self.lower_pair();
        }
        let mut lines = self.performance.lines();
        assert_eq!(lines.next(), Some("frankensim-reed-performance-v1"));
        let reed = numbers(lines.find(|l| l.starts_with("reed ")).unwrap());
        let [slit] = numbers(lines.next().unwrap());
        let [patch, _, tongue_force, _, release] =
            numbers(lines.find(|l| l.starts_with("tongue_contact ")).unwrap());
        assert!(tongue_force > 0. && release > 0.);
        let tongue_slew = tongue_force / release;
        let blade = crate::Blade::reference(patch);
        let noise = numbers(
            self.performance
                .lines()
                .find(|l| l.starts_with("constriction_noise "))
                .unwrap(),
        );
        let [count] = numbers(lines.find(|l| l.starts_with("segments ")).unwrap());
        let mut x = 0.0;
        let mut pieces = Vec::new();
        let mut holes = Vec::new();
        let mut shift = 0.0;
        let mut barrel = 0.0;
        for i in 0..count as usize {
            let line = lines.next().unwrap();
            let (r0, r1, length) = match line.split_ascii_whitespace().next().unwrap() {
                "cylinder" => {
                    let [r, length] = numbers(line);
                    (r, r, length)
                }
                "cone" => {
                    let [a, b, length] = numbers(line);
                    (a, b, length)
                }
                "hole" => {
                    let [radius, chimney, bore, open] = numbers(line);
                    assert!(radius > 0.0 && chimney > 0.0 && bore > radius && open == 0.0);
                    holes.push(Hole {
                        x,
                        radius,
                        chimney,
                        bore,
                        inlet: radius,
                        cut: 0.,
                        azimuth: 0.,
                        pad_radius: 0.,
                        rise: 0.,
                    });
                    continue;
                }
                _ => panic!("unsupported duct primitive"),
            };
            assert!(r0 > 0.0 && r1 > 0.0 && length > 0.0);
            if i == 2 {
                assert_eq!(length, 0.00279);
                barrel = x;
                if !use_card_pull {
                    shift = length;
                    continue;
                }
                barrel += length;
            }
            pieces.push(Frustum {
                x0: x,
                x1: x + length,
                r0,
                r1,
            });
            x += length;
        }
        holes.reverse();
        // Buffet Crampon RC Prestige spares, MOL 07-2020, pp. 1, 3, 5.
        // The catalogue gives diameters, not their assignment on this
        // 1981 specimen. Match by joint, vent size and the seven bare holes.
        const DEGREES: [f64; HOLES] = [
            61., -55., 61., -55., 10., 10., -74., 10., 10., -52., 11., -58., 87., 11., 11., 11.,
            -58., 184., 11., 84., 11., -58., -58., 184.,
        ];
        for (i, h) in holes.iter_mut().enumerate() {
            h.azimuth = DEGREES[i].to_radians();
            h.pad_radius = 0.0005
                * match i + 1 {
                    1..=3 => 17.,
                    4 => 15.5,
                    5 | 6 | 8 | 11 | 14 | 16 | 18 => 0.,
                    7 | 9 => 12.5,
                    24 => 8.5,
                    _ => 10.,
                };
            h.rise = h.radius;
        }
        assert_eq!(
            lines.next(),
            Some("gas_field continuous 8 14 mole 5 N2 O2 Ar CO2 H2O")
        );
        let gas: Vec<_> = lines
            .take_while(|l| l.starts_with("gas_station "))
            .map(|l| {
                let [s, t, n, o, ar, co2, water] = numbers(l);
                let m = 28.0134 * n + 31.9988 * o + 39.948 * ar + 44.0095 * co2 + 18.0153 * water;
                let cp = 29.12 * n + 29.38 * o + 20.79 * ar + 37.13 * co2 + 33.58 * water;
                (
                    if s >= barrel + shift { s - shift } else { s },
                    Gas::mixture(t, m * 0.001, cp),
                )
            })
            .collect();
        assert_eq!(gas.len(), 14);
        let mut profile = Profile {
            edge: self.edge,
            arch: self.arch,
            ports: HOLES,
            recovery: None,
            widths: &[],
            pinched: None,
            pieces,
            holes: holes.try_into().unwrap(),
            length: x,
            barrel,
            barrel_span: BARREL_SPAN,
            mouthpiece_length: 0.0896, // Taillard & Sanchez, section 2.3
            window_width: None,
            gas,
            reed,
            slit,
            noise,
            blade,
            tongue_force,
            tongue_slew,
        };
        if self.four_c {
            profile.fit_four_c();
        }
        if let Some(table) = self.lattice {
            profile.insert_lattice(table);
        }
        if let Some(table) = self.bore {
            profile.replace_bore(table);
        }
        if let Some(column) = self.cutting {
            profile.cut_chimneys(column);
        }
        profile
    }
}

impl Profile {
    /// Loss of a channel wider than it is high, against a round one of the
    /// same area: at the wall layer, and for slow flow.
    pub(crate) fn oval_loss(&self, x: f64) -> Option<(f64, f64)> {
        let wide = self.widths;
        let i = self
            .pieces
            .iter()
            .take(wide.len().saturating_sub(1))
            .position(|p| x < p.x1)?;
        let p = self.pieces[i];
        let a = 0.0005 * (wide[i] + (wide[i + 1] - wide[i]) * (x - p.x0) / (p.x1 - p.x0));
        let b = p.radius(x).powi(2) / a;
        // Leading boundary layer scales as perimeter/area. Average the
        // elliptic arc element on one quadrant at construction, then
        // square the ratio for the inverse radial diffusion time.
        let mean = (0..32)
            .map(|j| {
                let (s, c) = (PI * (j as f64 + 0.5) / 64.).sin_cos();
                (a * s).hypot(b * c)
            })
            .sum::<f64>()
            / 32.;
        // Steady resistance follows from the parabolic Poiseuille
        // solution 1 - (y/a)^2 - (z/b)^2, giving 4ν(a⁻² + b⁻²).
        Some((mean * mean / (a * b), 0.5 * (a / b + b / a)))
    }

    /// Exchange the card's lip mass and lip loss for the load that living
    /// skin puts on a patch of that size, at the frequency the loaded blade
    /// ends up with. The blade moves as the tapered beam behind the
    /// derivation card: 0.06 mm at the tip, 0.48 at the heart, 0.58 at the
    /// back of an 11 mm scrape. A heart 5.3 mm behind the tip returns that
    /// card's 3.21 mg. A lip on the slower part of the blade weighs less.
    fn rest_lips(&mut self, [easy, firm]: [f64; 2]) {
        use crate::blade::{N, mode};
        const SCRAPE: f64 = 0.011;
        const HEART: f64 = 0.0053;
        const LIP: f64 = 0.006;
        // The slot closes by the motion of both blades. Each carries a lip.
        const BARE: f64 = 0.5 * 3.2131e-6;
        let place = |i: usize| (i as f64 + 0.5) * SCRAPE / N as f64;
        let width = |x: f64| 0.0071 - 0.0019 * x / SCRAPE;
        let shape = mode(&core::array::from_fn(|i| {
            let x = place(i);
            let thick = if x < HEART {
                0.06 + 0.42 * x / HEART
            } else {
                0.48 + 0.10 * (x - HEART) / (SCRAPE - HEART)
            };
            [width(x) * thick, width(x) * thick.powi(3)]
        }));
        let load = |tip: f64, m: &mut f64, k: f64, z: &mut f64| {
            let (mut area, mut moving) = (0., 0.);
            for i in (0..N).filter(|&i| (tip..=tip + LIP).contains(&place(i))) {
                let strip = width(place(i)) * SCRAPE / N as f64;
                area += strip;
                moving += strip * (0.5 * (shape[i] + shape[i + 1])).powi(2);
            }
            let share = 0.5 * moving / area;
            let mut skin = THIGH_SKIN.patch(area, (k / *m).sqrt());
            for _ in 0..40 {
                *m = BARE + share * skin.mass;
                skin = THIGH_SKIN.patch(area, (k / *m).sqrt());
            }
            *z = 0.5 * share * skin.resistance / (*m * k).sqrt() + 0.04;
        };
        let [.., m, k, z] = &mut self.reed[..6] else {
            unreachable!()
        };
        load(easy, m, *k, z);
        if let Some([.., m, k, z]) = &mut self.pinched {
            load(firm, m, *k, z);
        }
    }

    /// Put lips on leaves that were solved as arched shells. A shell yields
    /// `gap` under the pressure k gap / S, with S the area it sweeps for
    /// each metre of mean opening. The skin on the scrape adds its share of
    /// mass and drag at the frequency the loaded leaves end up with.
    fn lip_shells(&mut self) {
        let patch = cane("shell-lip-patch");
        let swept = cane("shell-swept-area");
        let loss = cane("shell-cane-loss");
        let leaves = |gap: f64, k: f64, moving: f64, share: f64| {
            let mut m = moving;
            let mut skin = THIGH_SKIN.patch(patch, (k / m).sqrt());
            for _ in 0..80 {
                m = moving + share * skin.mass;
                skin = THIGH_SKIN.patch(patch, (k / m).sqrt());
            }
            let zeta = share * skin.resistance / (2. * (m * k).sqrt()) + loss / 2.;
            [k * gap / swept, m, k, zeta]
        };
        let easy = leaves(
            self.reed[0],
            cane("shell-stiffness-easy"),
            cane("shell-moving-cane-easy"),
            cane("shell-lip-share-easy"),
        );
        self.reed[2..6].copy_from_slice(&easy);
        if let Some([gap, firm @ ..]) = &mut self.pinched {
            *firm = leaves(
                *gap,
                cane("shell-stiffness-firm"),
                cane("shell-moving-cane-firm"),
                cane("shell-lip-share-firm"),
            );
        }
    }

    /// G3. The axial bending term scales with E longitudinal,
    /// the curved shell term with E transverse. Preserve lip mass and viscous
    /// resistance (the cane card attributes 0.04 of zeta to the material),
    /// the tongue force, the projected area and the wet contact law.
    fn substitute_blades(&mut self, cut: BladeStock) {
        let reference = cane;
        use crate::blade::alloy;
        let bend = reference("k_bend_single");
        let arch = reference("k_shell_single");
        let bare = 0.5 * reference("m_blade_eff_bare");
        if matches!(cut, BladeStock::Soaked) {
            // Obataya (1999), untreated strips after a week in water. No
            // transverse modulus in this experiment. Keep the arch term
            // and its loss, weighting the two losses by stored energy.
            let wet = include_str!(
                "../../../data/matdb/seed-v1/cane-arundo-wetdry-obataya-jws1999/properties.tsv"
            );
            let scalar =
                |key, units| alloy::scalar(wet, key, units).expect("wet cane scalar and units");
            let axial = bend * scalar("e-l-untreated-wet", "Pa") / reference("E_L_wet");
            let density = scalar("density-untreated-wet", "kg/m^3") / reference("rho_wet");
            let eta = scalar("eta-l-untreated-wet", "1");
            let loss = (eta * axial + 2. * 0.04 * arch) / (axial + arch);
            self.load_blades((axial + arch) / (bend + arch), bare * (density - 1.), loss);
            return;
        }
        let scalar =
            |key, units| alloy::scalar(alloy::CARD, key, units).expect("alloy scalar and units");
        let e = scalar("young", "Pa");
        let density = scalar("density", "kg/m^3") / reference("rho_wet");
        let b = bend / reference("E_L_wet");
        let a = arch / reference("E_T_wet");
        // At thickness scale t and relative curvature c, axial rigidity
        // varies as t³, arch rigidity as t c². The foil holds rho*t and
        // the sum of both rigidities fixed. No musical observation enters.
        let (t, c) = if matches!(cut, BladeStock::Foil) {
            let t = density.recip();
            let c = (((bend + arch) / e - b * t.powi(3)) / (a * t)).sqrt();
            (t, c)
        } else {
            (1., 1.)
        };
        let ratio = e * (b * t.powi(3) + a * t * c * c) / (bend + arch);
        let added = bare * (density * t - 1.);
        self.slit *= t;
        self.load_blades(ratio, added, scalar("loss", "1"));
    }

    fn load_blades(&mut self, ratio: f64, added: f64, loss: f64) {
        let replace = |p: &mut [f64]| {
            let [closing, m, k, z] = p else {
                unreachable!()
            };
            let lip = (*z - 0.04) * (*m * *k).sqrt();
            *m += added;
            *k *= ratio;
            *closing *= ratio;
            *z = lip / (*m * *k).sqrt() + loss / 2.;
        };
        replace(&mut self.reed[2..6]);
        if let Some(load) = &mut self.pinched {
            replace(&mut load[1..]);
        }
    }

    // Splice a partial section survey into an assembled duct. The first
    // section is the working barrel, so only its change of length translates
    // the joints. Hold the top of every chimney fixed relative to the axis.
    fn replace_bore(&mut self, table: &str) {
        let mut x0 = self.barrel;
        let mut sections = Vec::new();
        for row in table.lines().filter(|l| !l.starts_with('#')).skip(1) {
            let [end, a, b] = numbers(row);
            let x1 = self.barrel + end;
            assert!(x1 > x0 && a > 0. && b > 0.);
            sections.push(Frustum {
                x0,
                x1,
                r0: 0.5 * a,
                r1: 0.5 * b,
            });
            x0 = x1;
        }
        let span = sections[0].x1 - self.barrel;
        let shift = span - self.barrel_span;
        let from = self
            .pieces
            .iter()
            .position(|p| p.x0 == self.barrel)
            .unwrap();
        let to = self
            .pieces
            .iter()
            .position(|p| (p.x0 + shift - x0).abs() < 1e-12)
            .expect("survey ends at a host station");
        for p in &mut self.pieces[to..] {
            p.x0 += shift;
            p.x1 += shift;
        }
        self.pieces[to].x0 = x0;
        self.pieces[to].r0 = sections.last().unwrap().r1;
        self.pieces.splice(from..to, sections);
        self.barrel_span = span;
        self.length += shift;
        for (x, _) in &mut self.gas {
            *x += shift * ((*x - self.barrel) / BARREL_SPAN).clamp(0., 1.);
        }
        for h in &mut self.holes {
            h.x += shift;
            let k = self.pieces.partition_point(|p| p.x1 <= h.x);
            let radius = self.pieces[k].radius(h.x);
            h.chimney += h.bore - radius;
            h.bore = radius;
            assert!(h.radius < h.bore && h.chimney > 0.);
        }
    }

    fn fit_four_c(&mut self) {
        // Yamaha Standard Bb/A 4C. The facing length is independent of
        // both the window under the blade and the distance to the clamp.
        self.blade.lay = [0.00105, 0.019];
        // Length from Koiwaya et al. (ISMA 2019), Fig. 2. Estimate the
        // throat position and diameter from Fig. 1. Use the commercial
        // outlet measured by Yoshinaga et al. (2023), p. 2442.
        self.mouthpiece_length = 0.0897;
        // Dotted aperture in Yoshinaga et al., Computers & Fluids 285
        // (2024), Fig. 2, scaled to the 13 mm reed. Use a linear taper
        // between the two ends. Depth variation across the slot is unknown.
        let width = [0.012, 0.008];
        self.window_width = Some(width);
        self.reed[1] = width[0];
        let throat = 0.007;
        let volume = Self::wedge(self.blade.facing(0.), width, throat)
            .iter()
            .map(|s| Frustum::volume(s.x1 - s.x0, s.r0, s.r1))
            .sum::<f64>();
        let entry = volume / (PI * throat * throat);
        let exit = entry + (self.mouthpiece_length - THROAT);
        let old = self.pieces[1].x1;
        self.translate(2, old, exit - old);
        self.pieces[0] = Frustum {
            x0: 0.,
            x1: entry,
            r0: throat,
            r1: throat,
        };
        self.pieces[1] = Frustum {
            x0: entry,
            x1: exit,
            r0: throat,
            r1: 0.00765,
        };
    }

    fn cut_chimneys(&mut self, column: usize) {
        const SURVEY: &str =
            include_str!("../../../data/instruments/descriptions/clarinet/r13-tone-holes.tsv");
        let mut rows = SURVEY.lines().filter(|l| !l.starts_with('#')).skip(1);
        for (i, h) in self.holes.iter_mut().enumerate() {
            let row: Vec<_> = rows.next().unwrap().split('\t').collect();
            assert_eq!(row[0].parse::<usize>().unwrap(), i + 1);
            // Greenham pp. 44, 104, 106. Model the axial cut as a frustum.
            // No guess at lateral-only cuts, metal inserts or missing data.
            let fraction = match row[column] {
                "0" | "2" | "3" | "M" | "-" => 0.,
                "4" => 0.25,
                "4/5" => 0.375,
                "5" | "5*" => 0.5,
                _ => panic!("unsupported undercut class"),
            };
            h.cut = h.chimney * fraction;
            h.inlet = h.radius + h.cut * 20_f64.to_radians().tan();
            assert!(h.inlet < h.bore);
            h.pad_radius = 0.5 * row[4].parse::<f64>().unwrap();
            assert!(h.pad_radius == 0. || h.pad_radius > h.radius);
        }
        assert!(rows.next().is_none());
    }

    fn insert_lattice(&mut self, table: &str) {
        // Axial positions are from the physical reed tip in the assembled
        // survey. Account for any equivalent entrance cylinder or pull once.
        let offset = self.barrel - self.mouthpiece_length;
        let mut lines = table.lines().skip(2);
        for (i, hole) in self.holes.iter_mut().enumerate() {
            let mut read = |quantity: &str| {
                let mut fields = lines.next().unwrap().split('\t');
                assert_eq!(fields.next(), Some("tone-holes"));
                let id = fields.next().unwrap().strip_prefix("hole-").unwrap();
                assert_eq!(id.parse::<usize>().unwrap(), i + 1);
                assert_eq!(fields.next(), Some(quantity));
                let x: f64 = fields.next().unwrap().parse().unwrap();
                assert_eq!(fields.next(), Some("m"));
                assert!(x.is_finite() && x > 0.);
                x
            };
            hole.x = read("axial-position") + offset;
            hole.bore = read("bore-radius");
            hole.chimney = read("chimney-height");
            hole.radius = read("hole-radius");
            hole.inlet = hole.radius;
            assert!(hole.radius < hole.bore);
            hole.rise = hole.radius;
        }
        assert!(lines.next().is_none());
        // Use the same exact conical integrals as the original performance.
        // Preserve every segment outside the two splice intervals.
        let first = self
            .pieces
            .partition_point(|s| s.x1 <= self.holes[HOLES - 1].x);
        let last = self.pieces.partition_point(|s| s.x0 < self.holes[0].x);
        let left = self.pieces[first];
        let right = self.pieces[last - 1];
        let mut sections = Vec::with_capacity(HOLES + 1);
        let (mut x0, mut r0) = (left.x0, left.r0);
        for (x1, r1) in self
            .holes
            .iter()
            .rev()
            .map(|h| (h.x, h.bore))
            .chain([(right.x1, right.r1)])
        {
            assert!(x1 > x0);
            sections.push(Frustum { x0, x1, r0, r1 });
            (x0, r0) = (x1, r1);
        }
        self.pieces.splice(first..last, sections);
    }

    pub(crate) fn set_rise(&mut self, pads: crate::PadModel) {
        for h in &mut self.holes {
            // The smallest tube is the register vent. Clark Fobes reports
            // 1 mm as a practical low setting for that key.
            if h.pad_radius > 0. && matches!(pads, crate::PadModel::EqualArea) {
                h.rise = (0.5 * h.radius).max(0.001);
            }
        }
    }

    // Approximate the slot by circular sections of the same area. From
    // Koiwaya Fig. 1 the depth is about 15 mm where the baffle turns.
    fn wedge(tip: f64, widths: [f64; 2], throat: f64) -> [Frustum; 6] {
        let x = [0., 0.004, 0.008, 0.016, 0.024, WINDOW, THROAT];
        let r = x.map(|u| {
            if u >= THROAT {
                throat
            } else {
                let width = widths[0] + (widths[1] - widths[0]) * u / WINDOW;
                ((tip + (0.015 - tip) * u / WINDOW) * width / PI).sqrt()
            }
        });
        std::array::from_fn(|i| Frustum {
            x0: x[i],
            x1: x[i + 1],
            r0: r[i],
            r1: r[i + 1],
        })
    }

    /// Replace the equivalent entrance cylinder by area-equivalent frusta.
    pub(crate) fn resolve_chamber(&mut self) {
        let cylinder = self.pieces[0];
        let target = self.integrals(0., cylinder.x1).0;
        let end = if self.window_width.is_some() {
            THROAT
        } else {
            self.mouthpiece_length - (self.pieces[1].x1 - self.pieces[1].x0)
        };
        let shift = end - cylinder.x1;
        let throat = cylinder.r1;
        let tip = self.blade.facing(0.);
        let make = |width| {
            Self::wedge(tip, width, throat)
                .into_iter()
                .chain((end > THROAT).then_some(Frustum {
                    x0: THROAT,
                    x1: end,
                    r0: throat,
                    r1: throat,
                }))
        };
        // M30 has a known volume but no width. The 4C has a width
        // estimate and no volume measurement. Never solve for pitch.
        let width = self.window_width.unwrap_or_else(|| {
            let mut lo = 0.;
            let mut hi = self.reed[1];
            for _ in 0..48 {
                let width = (lo + hi) * 0.5;
                let volume: f64 = make([width; 2])
                    .map(|s| Frustum::volume(s.x1 - s.x0, s.r0, s.r1))
                    .sum();
                if volume < target {
                    lo = width;
                } else {
                    hi = width;
                }
            }
            [hi; 2]
        });
        self.translate(1, cylinder.x1, shift);
        self.pieces.splice(..1, make(width));
        assert!((self.integrals(0., end).0 - target).abs() < 1e-15);
    }

    fn translate(&mut self, first: usize, origin: f64, shift: f64) {
        for s in &mut self.pieces[first..] {
            s.x0 += shift;
            s.x1 += shift;
        }
        self.length += shift;
        self.barrel += shift;
        for h in &mut self.holes {
            h.x += shift;
        }
        for (s, _) in &mut self.gas {
            *s += shift * (*s / origin).min(1.);
        }
    }

    /// Compact mixing approximation. In the wedge underneath the window
    /// the jet turns and spreads. Couple its *net* displaced volume to the
    /// mean pressure over this pocket, leaving the round throat unforced.
    pub(crate) fn window_weights(&self, dx: f64) -> Vec<f64> {
        let volume = self.integrals(0., WINDOW).0;
        (0..=(WINDOW / dx).round() as usize)
            .map(|j| {
                let x = dx * j as f64;
                self.integrals(x - 0.5 * dx, (x + 0.5 * dx).min(WINDOW)).0 / volume
            })
            .collect()
    }

    pub(crate) fn medium(&self, x: f64) -> Gas {
        let j = self
            .gas
            .partition_point(|(s, _)| *s < x)
            .clamp(1, self.gas.len() - 1);
        let (xa, a) = self.gas[j - 1];
        let (xb, b) = self.gas[j];
        let t = ((x - xa) / (xb - xa)).clamp(0.0, 1.0);
        Gas {
            density: a.density + t * (b.density - a.density),
            bulk: a.bulk + t * (b.bulk - a.bulk),
            nu: a.nu + t * (b.nu - a.nu),
        }
    }

    /// Exact integrals of S and 1/S on clipped cylinders / linear-radius cones.
    pub fn integrals(&self, left: f64, right: f64) -> (f64, f64) {
        let (mut volume, mut inv_area) = (0.0, 0.0);
        for piece in &self.pieces {
            let (l, r) = (left.max(piece.x0), right.min(piece.x1));
            if l < r {
                let (a, b) = (piece.radius(l), piece.radius(r));
                volume += Frustum::volume(r - l, a, b);
                inv_area += (r - l) / (PI * a * b);
            }
        }
        (volume, inv_area)
    }
}

/// Weibel's symmetric tree. Saab et al., arXiv:2111.07627, Table 1 B
/// (length, diameter) in mm, same source as fs-couple::upstream_airway.
/// Use the combined area of all 2^j branches and the 0.941 axial factor
/// of Kaburagi et al. §4.1. Order is lung to glottis for the staggered line.
pub(crate) fn lower_airway(min_step: f64) -> (f64, Vec<[f64; 3]>) {
    const LENGTH: [f64; 24] = [
        120., 47.8, 19.1, 7.6, 12.7, 10.7, 9., 7.6, 6.4, 5.4, 4.6, 3.9, 3.3, 2.7, 2.3, 2., 1.7,
        1.4, 1.2, 1., 0.8, 0.7, 0.6, 0.5,
    ];
    const DIAMETER: [f64; 24] = [
        18., 12.21, 8.3, 5.6, 4.5, 3.5, 2.8, 2.3, 1.9, 1.5, 1.3, 1.1, 1., 0.8, 0.7, 0.7, 0.6, 0.5,
        0.5, 0.5, 0.5, 0.4, 0.4, 0.4,
    ];
    // Preserve volume and integrate the two half-cell inertances
    // independently, even when several generations share one cell.
    let total = LENGTH.iter().sum::<f64>() * 0.000941;
    let n = (total / min_step) as usize;
    let dx = total / n as f64;
    let cells = (0..n)
        .map(|i| {
            let left = i as f64 * dx;
            let mid = left + dx * 0.5;
            let right = left + dx;
            let mut x = 0.;
            let mut cell = [0.; 3];
            for j in (0..24).rev() {
                let end = x + LENGTH[j] * 0.000941;
                let area = (1 << j) as f64 * PI * (DIAMETER[j] * 0.0005).powi(2);
                let overlap = |a: f64, b: f64| (end.min(b) - a.max(x)).max(0.);
                cell[0] += area * overlap(left, right);
                cell[1] += overlap(left, mid) / area;
                cell[2] += overlap(mid, right) / area;
                x = end;
            }
            cell
        })
        .collect();
    (total, cells)
}

/// Only pads cross the physics boundary. Note names never enter the solve.
pub fn fingering(index: usize) -> Option<u32> {
    let open = CHART
        .lines()
        .skip(2)
        .chain(ADDITIONAL.lines().skip(2))
        .nth(index)?
        .split('\t')
        .nth(4)?;
    if open == "-" {
        return Some(0);
    }
    open.split(',').try_fold(0, |mask, key| {
        let n = key.parse::<usize>().ok()?;
        if (1..=HOLES).contains(&n) {
            Some(mask | (1 << (n - 1)))
        } else {
            None
        }
    })
}
