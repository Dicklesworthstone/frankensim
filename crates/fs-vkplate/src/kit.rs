//! A standard drum kit built from one solver: every head is a tensioned Mylar film (membrane
//! tension plus the film's own bending stiffness) and every cymbal a free-edged von Karman shallow
//! shell. All numbers below are declared ESTIMATES of ordinary instruments (dimensions from common
//! sizes, film and bronze from handbook values), not measurements of a particular specimen.

use std::sync::LazyLock;

use crate::*;
use crate::coil::{CoilGeometry, CoilWire};
use crate::hertz::sphere_law;
use crate::lossy_mount::LossAngle;
pub use crate::cylinder::{
    CylinderAirMode, bessel_jprime_zeros, cylinder_air_modes,
    cylinder_mode_wall_sigma, cylinder_mode_wall_sigma_parts,
};
#[cfg(test)]
use crate::cylinder::cylinder_port_shape;
use crate::kit_card;
use crate::materials::KitMaterials;

pub const OUT_RATE: f64 = 48_000.0;

/// Effective tip mass of a hickory stick in a short impact, loaded from `salamander-kit.preset.tsv`.
pub static STICK_TIP_KG: LazyLock<f64> = LazyLock::new(|| kit_card::shipped().stick_tip_kg);

/// Default hi-hat stick-tip radius used by native and live impacts [m], loaded from `salamander-kit.preset.tsv`.
pub static HIHAT_STICK_TIP_RADIUS_M: LazyLock<f64> =
    LazyLock::new(|| kit_card::shipped().hihat_fitted_stick_tip_radius_m);

/// B20 cymbal bronze (E Pa, nu, rho kg/m^3), loaded from `salamander-kit.preset.tsv`.
pub static BRONZE: LazyLock<(f64, f64, f64)> = LazyLock::new(|| kit_card::shipped().bronze);

/// CuSn8 (EN CW453K, UNS C52100), Paiste's "2002 bronze" (E Pa, nu, rho kg/m^3),
/// loaded from `salamander-kit.preset.tsv`.
pub static CUSN8: LazyLock<(f64, f64, f64)> = LazyLock::new(|| kit_card::shipped().cusn8);

pub struct Piece {
    pub instrument: Instrument,
    /// Steps per output frame; 0 for a clock slower than the output ([`slow_clock`]), which only a [`crate::live::Live`] reads.
    pub oversample: usize,
    /// Seconds of simulation to discard at the start (the snare wires' load coming on, hi-hat closing).
    pub settle: f64,
    pub notes: Vec<String>,
}

#[derive(Clone, Copy, Debug)]
pub struct Head {
    pub thickness: f64,
    pub tension: f64,
    pub t60: [(f64, f64); 2],
}

/// Snare wires: coiled steel strands under the resonant head, pressed up into it by the strainer.
/// Spacing, length, tension, preload and contact are declared, not sourced. So is the strand
/// count, except on the card route, which takes the count printed for its coil
/// (`crate::coil::CANOPUS_VINTAGE_STRANDS`; see `card_drum`). Without
/// a sourced wire (`KitMaterials::with_snare_wire`) each strand is a plain string of the fitted
/// `mass_per_m` and `t60` (FITTED_WIRES_RECEIPT); with one it is the coil `coil` of that steel
/// (`crate::coil`), and `mass_per_m` and `t60` are unused. Strands projected onto the same
/// membrane row share one displacement, with their mass, stiffness, preload and contact forces
/// added. Coarsening the membrane therefore retains the declared number of strands.
#[derive(Clone, Copy, Debug)]
pub struct Wires {
    pub strands: i32,
    pub spacing: f64,
    pub length: f64,
    pub mass_per_m: f64,
    pub tension: f64,
    pub preload_per_m: f64,
    pub t60: f64,
    /// The wire-head contact law; a coil of a bound steel keeps only its loss and computes the
    /// stiffness (`coil::turn_contact`).
    pub contact: Law,
    pub coil: CoilGeometry,
}

impl Wires {
    pub fn estimated() -> Wires {
        kit_card::shipped().wires_estimated
    }

    /// One resolved displacement per membrane row, retaining every identical strand's load.
    /// This is the symmetric motion of collocated strands, not a reduction in their count
    /// (frankensim-0nxhr). Rows retain their first-occurrence order.
    fn rows(&self, h: f64) -> Vec<(i64, usize)> {
        let mut rows: Vec<(i64, usize)> = vec![];
        for strand in 0..self.strands {
            let row = self.row_of(strand, h);
            if let Some((_, count)) = rows.iter_mut().find(|(existing, _)| *existing == row) {
                *count += 1;
            } else {
                rows.push((row, 1));
            }
        }
        rows
    }

    /// The membrane row that `strand` lies on.
    fn row_of(&self, strand: i32, h: f64) -> i64 {
        let y = (strand as f64 - (self.strands as f64 - 1.0) / 2.0) * self.spacing;
        (y / h).round() as i64
    }

    /// What the strands of one row pull and press together, in strands of the mean pull: the sum of
    /// their `shares`, or simply their number when all pull alike.
    fn pull_of(&self, row: i64, count: usize, h: f64, shares: Option<&[f64; STRANDS]>) -> f64 {
        shares.map_or(count as f64, |shares| {
            (0..self.strands).zip(shares).filter(|&(strand, _)| self.row_of(strand, h) == row).map(|(_, share)| share).sum()
        })
    }
}

/// How many strands the card route's wires have.
pub const STRANDS: usize = crate::coil::CANOPUS_VINTAGE_STRANDS as usize;

/// Carried by every drum whose snare wires are the fitted strings.
pub const FITTED_WIRES_RECEIPT: &str = "snare wires: fitted to a recording (96ccf8f1b), not physics: plain strings with a declared mass per length and one T60, no coil bending and no material or air loss law";

#[derive(Clone, Copy)]
pub struct DrumSpec {
    pub name: &'static str,
    pub radius: f64,
    pub depth: f64,
    pub batter: Head,
    pub reso: Head,
    pub grid: f64,
    pub oversample: usize,
    pub strike_xy: (f64, f64),
    /// (mass kg, law, footprint radius m)
    pub striker: (f64, Law, f64),
    pub muffle: Option<(f64, f64, f64, f64)>,
    pub wires: Option<Wires>,
    /// Front-head port radius (kick drums), m.
    pub port: Option<f64>,
    /// Declared dimensionless K in dp = rho K (Q/A)|Q/A|/2. Zero disables
    /// quasi-steady separated-flow loss; no value is inferred from geometry.
    pub port_flow_loss: f64,
    pub mic: [f64; 3],
    /// The floor, in the drum's frame (the batter head at the origin; None: free field).
    pub floor: Option<Floor>,
    /// Where the tensions, strike point, stick and (kick) beater, pillow and microphone come
    /// from. It joins the notes of every drum built from the spec.
    pub provenance: &'static str,
    /// Opt-in: the heads' compact dipole radiation (`HeadDipole`). None leaves the render untouched.
    pub head_dipole: Option<HeadDipole>,
    /// Opt-in (MB 22635), card route only: the pillow as a porous layer on each head from a
    /// measured card (`crate::pillow`), in place of the muffle dashpot. `card_drum` drops the
    /// dashpot when a pillow is given; `build_drum` refuses the two together. None leaves the
    /// render untouched.
    pub pillow: Option<crate::pillow::Pillow>,
    /// Card route only: the load the strainer presses each strand against the head with [N/m], a setting of
    /// whoever plays. None keeps the card's declared estimate.
    pub strand_load_per_m: Option<f64>,
    /// Card route only: the tension the strainer holds each strand at [N]. None keeps the card's declared estimate.
    pub strand_tension_n: Option<f64>,
    /// Each strand's pull as a multiple of the tension, from -y to +y. Strands soldered to
    /// two common plates are never quite equally long, and the shorter ones pull harder. Such a strand also
    /// presses harder on the head, by the same factor: the strainer turns every strand by the same angle.
    /// Strands on one membrane row still share one motion, under the sum of their pulls.
    pub strand_pulls: Option<[f64; STRANDS]>,
    /// Whether a strand thrown off the head pulls back harder the further it bows, as a spring between two
    /// ends that stay where they are ([`crate::coil::CoilWire::stretch_n`]).
    pub strands_stretch: bool,
    /// The tensions its player has given the struck head and the other one [N/m]; None keeps the card's.
    pub head_tensions: Option<[f64; 2]>,
    /// Card route only: another solid its heads and wires are drawn from, at the cards' thickness.
    pub thin_parts: Option<crate::materials::ThinSolid>,
    /// Card route only: the loss tangent in bending of the struck sheet and of the other one, coat and all, in place
    /// of their film cards' curves ([`crate::materials::KitMaterials::heads_lose`]).
    pub head_losses: [Option<f64>; 2],
    /// Whether the heads load on the gas as on a body that stands free ([`crate::radiation::FREE_STANDING_TABLE`]),
    /// where sound passes round the rim; otherwise as in a wide wall.
    pub free_standing: bool,
    /// Whether a head stretches where it slopes ([`Body::attach_held_stretch`]), or by one mean over all of it.
    pub local_stretch: bool,
}

/// What the build needs for the heads' compact dipole radiation (`crate::RadDipole`).
#[derive(Clone, Copy, Debug)]
pub struct HeadDipole {
    /// The dipole's length [m], from the piece's closed-body table (`head_dipole_from_table`).
    pub length_m: f64,
    /// The air modes' `f_max` [Hz] when they are attached, so the law's frequency carries their mass.
    pub air_modes_f_max: Option<f64>,
}

/// `HeadDipole` from the piece's closed-body table.
pub fn head_dipole_from_table(text: &str, air_modes_f_max: Option<f64>) -> Result<HeadDipole, String> {
    let length_m = crate::closed_body::ClosedBodyTable::parse(text)?.dipole_length()?;
    Ok(HeadDipole { length_m, air_modes_f_max })
}

/// The lower hybrid [Hz] at small amplitude, the frequency the dipole's law is taken at: both heads' (0,1) shapes,
/// each with its own tension, film mass and piston air mass, on the cavity's stiffness, and with `air_modes_f_max` the
/// mass of the axisymmetric air modes below it. Each mode adds `rho c^2 g^2 / (N (w_m^2 - w^2))` to the two heads'
/// mass matrix, with `g` its overlap with the shape, `N` its volume norm, and sign `(-1)^p` on the far head.
/// This is the membrane's law: it leaves out bending, the wires and the hit, and a port (the build refuses one).
pub fn lower_hybrid_hz(s: &DrumSpec, densities: (f64, f64), gas: &GasState, air_modes_f_max: Option<f64>) -> Result<f64, String> {
    use crate::radiation::{ModeShape, bessel_j};
    let j = ModeShape::new(0, 1).zero;
    let (a, depth) = (s.radius, s.depth);
    let (rho, c) = (gas.density, gas.sound_speed);
    let area = PI * a * a;
    let shape_volume = 2.0 * PI * a * a / j;
    let air = 8.0 * rho * a.powi(3) / 3.0 * (shape_volume / area).powi(2);
    let cavity = rho * c * c / (area * depth) * shape_volume * shape_volume;
    let stiffness = |hd: Head| hd.tension * (j / a).powi(2) * area;
    let k = [stiffness(s.batter) + cavity, cavity, stiffness(s.reso) + cavity];
    let m = [densities.0 * s.batter.thickness * area + air, densities.1 * s.reso.thickness * area + air];
    let modes: Vec<(f64, f64, f64)> = air_modes_f_max
        .map(|f_max| cylinder::Cylinder { radius: a, depth }.modes(c, f_max))
        .transpose()?.unwrap_or_default()
        .into_iter()
        .filter(|md| md.m == 0)
        .map(|md| {
            let g = 2.0 * PI * a * a * j * bessel_j(0, md.alpha) / (j * j - md.alpha * md.alpha);
            (md.omega, rho * c * c * g * g / (md.lambda * area * depth), if md.p % 2 == 1 { -1.0 } else { 1.0 })
        })
        .collect();
    let lowest = |w: f64| {
        let (mut m11, mut m12, mut m22) = (m[0], 0.0, m[1]);
        for &(wm, weight, sign) in &modes {
            let added = weight / (wm * wm - w * w);
            m11 += added;
            m12 += sign * added;
            m22 += added;
        }
        // det(K - lambda M) = 0 for two coordinates; the smaller root, in the form that keeps its digits.
        let det_m = m11 * m22 - m12 * m12;
        let det_k = k[0] * k[2] - k[1] * k[1];
        let b = m11 * k[2] + m22 * k[0] - 2.0 * m12 * k[1];
        (2.0 * det_k / (b + (b * b - 4.0 * det_m * det_k).sqrt())).sqrt() - w
    };
    let first_mode = modes.iter().map(|md| md.0).fold(f64::INFINITY, f64::min);
    let (mut lo, mut hi) = (2.0 * PI, (2.0 * PI * 5000.0_f64).min(first_mode * (1.0 - 1e-6)));
    if !(lowest(lo) > 0.0 && lowest(hi) < 0.0) {
        return Err(format!("head dipole: no lower hybrid of {} between {} and {} Hz", s.name, lo / (2.0 * PI), hi / (2.0 * PI)));
    }
    for _ in 0..100 {
        let mid = 0.5 * (lo + hi);
        if lowest(mid) > 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    Ok(0.5 * (lo + hi) / (2.0 * PI))
}

/// The presets' provenance (ruling 7486). Their head tensions, strike points and stick loss, and
/// the kick's felt crown and pillow, were adopted in 96ccf8f1b because they graded closer to the
/// Salamander overheads. `card_drum` replaces them. The kick's microphone, also adopted there, is
/// the declared overhead since ruling 8318.
pub const FITTED_DRUM_RECEIPT: &str = "drum: fitted to a recording (96ccf8f1b), not physics: head tensions, strike point and stick Hunt-Crossley loss 0.05 s/m; the kick's felt crown and pillow";

/// Carried by a drum whose microphone, and its image in the floor, both lie on the batter's side
/// of the resonant head (the kick's overhead, ruling 8318): the baffled microphone never hears a
/// surface facing away from it.
pub const OVERHEAD_HEARS_BATTER_ONLY_RECEIPT: &str = "overhead hears the batter only: the resonant head faces away and the baffled (Rayleigh) microphone has no path around the shell; its radiation, and the together pair's dipole cancellation, are not modelled";

/// How far the kick's hoops stand beyond its shell radius [m], loaded from `salamander-kit.preset.tsv`.
pub static KICK_HOOP_RISE_M: LazyLock<f64> =
    LazyLock::new(|| kit_card::shipped().kick_hoop_rise_m);

/// The stick's Hunt-Crossley loss [s/m] on the card route, loaded from `salamander-kit.preset.tsv`.
pub static DECLARED_STICK_LOSS_S_M: LazyLock<f64> =
    LazyLock::new(|| kit_card::shipped().declared_stick_loss_s_m);

pub(crate) fn hertz_stick(tip_radius: f64, e_target: f64, nu_target: f64) -> Law {
    let card = kit_card::shipped();
    // hickory tip on the target: K = 4/3 E* sqrt(R)
    sphere_law(tip_radius, card.preset_hickory, (e_target, nu_target), card.fitted_stick_loss_s_m)
}

fn instrument(rate: f64, gas: GasState, materials: Option<&KitMaterials>) -> Result<Instrument, String> {
    match materials {
        Some(materials) => Instrument::with_materials(rate, gas, materials.clone()),
        None => Instrument::with_gas(rate, gas),
    }
}

/// Where a drum head's own loss comes from: the preset's recording-fitted T60
/// (no imported materials), a sourced bending viscosity, or a stated unknown
/// entered as zero.
#[derive(Clone, Copy)]
enum FilmLoss<'a> {
    FittedT60,
    Sourced(&'a PlaneStressViscosity, f64),
    /// No surface loss on the plate: the film loss is a stated unknown, or
    /// the cards' film loss curve, which enters through the head radiation.
    NoSurfaceLoss,
}

fn head_body(
    name: &str,
    drum: &DrumSpec,
    hd: Head,
    elastic: (f64, f64, f64),
    loss: FilmLoss,
    cutouts: &[CircularCutout],
) -> Result<Body, String> {
    let t = hd.thickness;
    let th = move |_r: f64| t;
    let z = |_r: f64| 0.0;
    let spec = PlateSpec {
        radius: drum.radius,
        hole: 0.0,
        grid: drum.grid,
        edge: Edge::Clamped,
        thickness: &th,
        rest_height: &z,
        young: elastic.0,
        poisson: elastic.1,
        density: elastic.2,
        tension: hd.tension,
        bending: true,
        nonlinear: Nonlinear::Berger,
        t60: hd.t60,
        support: None,
        muffle: drum.muffle,
    };
    let mut head = match loss {
        FilmLoss::FittedT60 => Body::perforated_plate(name, &spec, cutouts),
        FilmLoss::Sourced(law, angle) => {
            Body::plate_impl(name, &spec, Some((law, angle)), false, None, cutouts)
        }
        FilmLoss::NoSurfaceLoss => Body::plate_impl(name, &spec, None, false, None, cutouts),
    }?;
    // A head with a hole keeps the mean law.
    if drum.local_stretch && cutouts.is_empty() { head.attach_held_stretch(elastic.0 * t, elastic.1)?; }
    Ok(head)
}

/// Lowest (0,1) membrane frequency of a head, ignoring air (for the radiation resistance).
fn f01(r: f64, hd: Head, density: f64) -> f64 {
    2.405 * (hd.tension / (density * hd.thickness)).sqrt() / (2.0 * PI * r)
}

pub fn drum(s: &DrumSpec, hits: &[(f64, f64)]) -> Result<Piece, String> {
    drum_with_gas(s, hits, standard_gas())
}

/// The same structural data in one material-resolved cavity/exterior gas.
pub fn drum_with_gas(s: &DrumSpec, hits: &[(f64, f64)], gas: GasState) -> Result<Piece, String> {
    build_drum(s, hits, gas, None, false)
}

/// Fixed geometry and installed tension, with both head materials and a
/// spherical striker resolved from source data. The head loss is the selected
/// material bending loss, the head cards' film loss curve (its receipt and the
/// edge loss's stated unknown join the notes), or a declared stated unknown
/// entered as zero (its receipt joins the notes); with none the build refuses with
/// `materials::FILM_LOSS_REFUSAL` instead of keeping the preset's fitted T60.
/// Support/wire laws stay as declared in `s`. The supplied impactor replaces
/// `s.striker` completely.
pub fn drum_with_materials(s: &DrumSpec, hits: &[(f64, f64)], gas: GasState, materials: &KitMaterials) -> Result<Piece, String> {
    build_drum(s, hits, gas, Some(materials), false)
}

/// The kick's receipt on the card route: its beater is the spec's (the card drum's is 88cccbb78's
/// declared felt; see its provenance).
pub const KICK_BEATER_PRESET_RECEIPT: &str = "kick beater: the spec's felt beater (declared estimate, not a material card)";

/// `drum_with_materials` for the kick: heads from the cards, while the drum
/// keeps its declared `s.striker`, a felt beater that no material card
/// describes yet. KICK_BEATER_PRESET_RECEIPT replaces the card striker's tip
/// note, and the card striker is unused.
pub fn kick_with_materials(s: &DrumSpec, hits: &[(f64, f64)], gas: GasState, materials: &KitMaterials) -> Result<Piece, String> {
    let mut piece = build_drum(s, hits, gas, Some(materials), true)?;
    piece.notes.push(kick_pillow_note(s));
    Ok(piece)
}

/// How the kick's receipt on the card route begins: the preset names a pillow,
/// and nothing in the render models one.
pub const KICK_PILLOW_RECEIPT: &str = "kick: pillow not modelled";

/// How the kick's receipt on the card route begins when its pillow is the porous layer.
pub const KICK_PILLOW_LAYER_RECEIPT: &str = "kick: the pillow is a porous layer on each head from a measured card (the pillow lines)";

/// KICK_PILLOW_RECEIPT with what stands in for the pillow: the spec's declared
/// muffle dashpot, if any, which is an estimate and not a pillow model. With
/// the pillow given (`DrumSpec::pillow`), KICK_PILLOW_LAYER_RECEIPT instead.
pub fn kick_pillow_note(s: &DrumSpec) -> String {
    if s.pillow.is_some() {
        return format!("{KICK_PILLOW_LAYER_RECEIPT}; the provenance's declared muffle dashpot is off; the head tensions were set to place the lowest mode without the pillow, whose branch springs on the patch move that mode, and they are not reset for it");
    }
    let stand_in = s.muffle.map_or_else(
        || "no muffle dashpot is declared".to_string(),
        |(_, _, radius, c)| format!("only the preset's declared muffle dashpot ({c} N s/m^3 over a {:.0} mm radius on each head, an estimate) stands in for it", radius * 1e3),
    );
    format!("{KICK_PILLOW_RECEIPT}; {stand_in}; a porous absorber in the heads' near field, from a measured flow resistivity, is a separate unit")
}

fn build_drum(s: &DrumSpec, hits: &[(f64, f64)], gas: GasState, materials: Option<&KitMaterials>, preset_striker: bool) -> Result<Piece, String> {
    if !s.port_flow_loss.is_finite() || s.port_flow_loss < 0.0 || (s.port.is_none() && s.port_flow_loss != 0.0) {
        return Err("drum vent loss needs a vent and a finite nonnegative coefficient K".into());
    }
    if s.port.is_some_and(|radius| !radius.is_finite() || radius <= 0.0 || radius >= 0.4 * s.radius) {
        return Err("drum vent radius must be positive and fit at the declared off-center opening".into());
    }
    if s.pillow.is_some() && s.muffle.is_some() {
        return Err(format!("pillow: {} carries a declared muffle dashpot; the pillow replaces it, and the two are refused together", s.name));
    }
    if s.pillow.is_some() && materials.is_none() {
        return Err(format!("pillow: {} needs the card route; a fitted head's T60 already lumps its loss", s.name));
    }
    if s.pillow.is_some() && s.name != "kick 18x18" {
        return Err(format!("pillow: offered on the kick only, not on {:?}", s.name));
    }
    let (batter_loss, reso_loss) = match materials {
        None => (FilmLoss::FittedT60, FilmLoss::FittedT60),
        Some(m) => match (m.primary_bending_loss(), m.secondary_bending_loss()) {
            (Some((a, angle_a)), Some((b, angle_b))) => (FilmLoss::Sourced(a, angle_a), FilmLoss::Sourced(b, angle_b)),
            _ if m.film_loss_is_stated_unknown() || m.has_film_loss_curve() => (FilmLoss::NoSurfaceLoss, FilmLoss::NoSurfaceLoss),
            _ => return Err(crate::materials::FILM_LOSS_REFUSAL.into()),
        },
    };
    let rate = OUT_RATE * s.oversample as f64;
    let mut ins = instrument(rate, gas, materials)?;
    let mylar = kit_card::shipped().mylar;
    let primary = materials.map_or(mylar, |m| m.surface_elastic(0));
    let secondary = materials.map_or(mylar, |m| m.surface_elastic(1));
    let mut notes = vec![s.provenance.to_string()];
    match materials.and_then(KitMaterials::film_loss_note) {
        Some(film) => notes.extend([film, crate::materials::EDGE_LOSS_STATED_UNKNOWN_RECEIPT.into()]),
        None if matches!(batter_loss, FilmLoss::NoSurfaceLoss) => notes.push(crate::materials::FILM_LOSS_STATED_UNKNOWN_RECEIPT.into()),
        None => {}
    }
    if let Some(m) = materials {
        notes.extend(m.head_reduction_notes());
        notes.push(if preset_striker { KICK_BEATER_PRESET_RECEIPT.into() } else { m.striker_tip_note() });
    }
    let mut batter = head_body(
        &format!("{} batter", s.name),
        s,
        s.batter,
        primary,
        batter_loss,
        &[],
    )?;
    batter.origin = [0.0, 0.0, 0.0];
    batter.facing = 1.0;
    // The vent replaces film. Its geometry also locates the air plug below.
    let opening = s.port.map(|radius| CircularCutout {
        center: [0.0, -0.6 * s.radius],
        radius,
    });
    let mut reso = head_body(
        &format!("{} resonant", s.name),
        s,
        s.reso,
        secondary,
        reso_loss,
        opening.as_slice(),
    )?;
    reso.origin = [0.0, 0.0, -s.depth];
    reso.facing = -1.0;
    if opening.is_some() {
        notes.push(format!("heads: {} batter and {} resonant nodes at {:.1} mm, free vent rim. The added-mass and radiation models retain the full-disc approximation.", batter.n, reso.n, s.grid * 1e3));
    } else {
        notes.push(format!("heads: {} nodes each at {:.1} mm; (0,1) in vacuo {:.0} / {:.0} Hz", batter.n, s.grid * 1e3, f01(s.radius, s.batter, primary.2), f01(s.radius, s.reso, secondary.2)));
    }
    // outside air on each head's volume motion: a baffled piston's radiation mass, 8 rho a^3 / 3
    batter.air_mass = 8.0 * gas.density * s.radius.powi(3) / 3.0;
    reso.air_mass = batter.air_mass;
    let head_dipole = match s.head_dipole {
        None => None,
        Some(_) if matches!(batter_loss, FilmLoss::FittedT60) => {
            return Err(format!("head dipole: {}'s fitted T60 already lumps its radiation in; it needs the card route", s.name));
        }
        Some(_) if s.port.is_some() => {
            return Err(format!("head dipole: {} has a port, which the law's lower hybrid does not carry", s.name));
        }
        Some(d) => {
            let f_ref = lower_hybrid_hz(s, (primary.2, secondary.2), &gas, d.air_modes_f_max)?;
            Some((d, f_ref, RadDipole::compact_resistance(d.length_m, f_ref, &gas)))
        }
    };
    // Without the fitted T60 (which lumped it in), the heads take their exterior
    // resistance, air mass and viscous layer from the baked table, in this gas,
    // whatever the film-loss source. The viscous layer is always attached, so
    // the load retains every shape the grid resolves.
    if !matches!(batter_loss, FilmLoss::FittedT60) {
        let table = crate::radiation::RadiationTable::around(s.free_standing)?;
        // (0,1) stays on the compact monopole below; the volume shapes (0,n>=2)
        // take the baffled load less the monopole's share (each receipt says so), and less the
        // dipole's own-head share when it is attached, or the shape would pay that part twice.
        let compact = RadDamp::monopole(vec![], f01(s.radius, s.batter, primary.2), &gas).resistance
            + head_dipole.map_or(0.0, |(_, _, resistance)| RadDipole::OWN_HEAD_SHARE * resistance);
        let film = materials.filter(|m| m.has_film_loss_curve());
        for (index, head, label, hd, elastic) in [
            (0, &mut batter, "batter", s.batter, primary),
            (1, &mut reso, "resonant", s.reso, secondary),
        ] {
            let coincidence_hz = gas.sound_speed.powi(2) / (2.0 * PI * hd.thickness)
                * (12.0 * elastic.2 * (1.0 - elastic.1 * elastic.1) / elastic.0).sqrt();
            // The card's film loss is the head's own generalized-Maxwell law on its bending
            // operator (every grid mode); the radiation columns keep air mass, radiation and
            // the viscous layer on every shape they retain.
            let mut lines = match film {
                Some(m) => {
                    let law = crate::film::fit(
                        &|hz| m.film_tan_delta(index, hz),
                        m.film_band_hz(index)?,
                        crate::film::matsuzawa_anchor_hz(),
                    )?;
                    head.attach_film_maxwell(law)?
                }
                None => vec![],
            };
            lines.extend(head.attach_head_radiation_with_viscous(
                &table,
                s.radius,
                &gas,
                Some(compact),
                coincidence_hz,
            )?);
            for line in lines {
                notes.push(format!("{label} {line}"));
            }
        }
    }
    // The pillow after the film law and the head radiation, so their receipts read the head without it.
    if let Some(p) = s.pillow {
        let law = crate::pillow::fit(p)?;
        notes.extend(law.receipt());
        for head in [&mut batter, &mut reso] {
            notes.push(head.attach_pillow(&law)?);
        }
    }
    let bi = ins.add(batter);
    let ri = ins.add(reso);
    let port = opening.map(|cut| -> Result<Port, String> {
        let pr = cut.radius;
        let mut q = Port::new(pr, s.reso.thickness, [cut.center[0], cut.center[1], -s.depth], -1.0);
        // small-ka radiation resistance at the Helmholtz frequency of cavity plus port
        let v = PI * s.radius * s.radius * s.depth;
        let fh = gas.sound_speed / (2.0 * PI) * (q.area / (v * q.length)).sqrt();
        q.resistance = gas.density * (2.0 * PI * fh).powi(2) / (2.0 * PI * gas.sound_speed);
        q.set_flow_loss_coefficient(s.port_flow_loss)?;
        notes.push(format!("port {:.0} mm: Helmholtz {fh:.0} Hz with the cavity alone", 2e3 * pr));
        if s.port_flow_loss > 0.0 {
            notes.push(format!("vent separated-flow loss: declared K={}, dp=rho K (Q/A)|Q/A|/2; quasi-steady compact low-Mach closure, no resolved edge flow or jet-noise source; centered pressure work is accumulated in port.dissipated_j", s.port_flow_loss));
        }
        Ok(q)
    }).transpose()?;
    ins.cavities.push(Cavity { heads: vec![bi, ri], volume: PI * s.radius * s.radius * s.depth, port });
    ins.rads.push(RadDamp::monopole(vec![bi, ri], f01(s.radius, s.batter, primary.2), &gas));
    if let Some((d, f_ref, resistance)) = head_dipole {
        ins.rad_dipole = Some(RadDipole { heads: (bi, ri), resistance, radiated_j: 0.0 });
        notes.push(format!(
            "head dipole (opt-in, an estimate): the heads' same-way motion radiates R_d Q^2, Q half the difference of their outward volume velocities, R_d = rho w^4 D^2 / (12 pi c^3) = {resistance:.4e} kg/(m^4 s). D {:.4} m from the closed-body table's low end; w at the membrane-law lower hybrid {f_ref:.2} Hz ({}), fixed, not the rendered line. Each head's own share R_d / 4 comes off the volume shapes' baffled load. Free-field law, no floor",
            d.length_m,
            d.air_modes_f_max.map_or_else(|| "no air-mode mass".to_string(), |f_max| format!("with the axisymmetric air modes below {f_max} Hz")),
        ));
    }
    let mut settle = 0.0;
    if let Some(wr) = s.wires {
        let (mass_per_m, tension, preload_per_m, len) = (wr.mass_per_m, wr.tension, wr.preload_per_m, wr.length);
        // a coil of a bound steel presses the film with its computed Hertz law (the declared loss
        // kept); fitted strings keep the spec's law
        let (coil, contact) = match materials.and_then(|m| m.snare_wire().map(|steel| (m, steel))) {
            Some((m, steel)) => {
                let c = CoilWire::new(&wr.coil, steel, &gas)?;
                let (c, wire) = match m.thin_solid() {
                    Some(solid) => (c.drawn_from(solid), (solid.young_pa, solid.poisson)),
                    None => (c, steel.contact_solid()),
                };
                notes.extend(c.notes(tension)?);
                let Law::Power { mu, .. } = wr.contact;
                let film = m.surface_elastic(1);
                let (law, note) = crate::coil::turn_contact(&wr.coil, wire, (film.0, film.1), s.reso.thickness, s.grid, preload_per_m, mu)?;
                notes.push(note);
                (Some(c), law)
            }
            None => {
                notes.push(FITTED_WIRES_RECEIPT.into());
                (None, wr.contact)
            }
        };
        let h = s.grid;
        // an odd node count puts every wire node on a head node; with an even one the nodes sit on
        // half cells, and rounding them onto the head grid pairs some with one head node and skips
        // the next
        let n = 2 * ((len / h - 1.0) / 2.0).round() as usize + 1;
        let x0 = -(n as f64 - 1.0) * h / 2.0;
        let rows = wr.rows(h);
        for &(row, count) in &rows {
            let copies = count as f64;
            let pull = wr.pull_of(row, count, h, s.strand_pulls.as_ref());
            let y = row as f64 * h;
            let name = format!("wire {row}");
            // Equal strands on the same membrane port have identical motion. Summing M, T,
            // B and the contact law preserves their total force and energy, while T/M, B/M,
            // the bending-energy share and every per-strand decay rate remain unchanged.
            // With unequal pulls the row moves as its strands would if bound together: the
            // total pull and load are kept, the spread among its own strands is not.
            let mut wb = match &coil {
                Some(c) => Body::coil(&name, n, h, copies * c.mass_per_m(), pull * tension, copies * c.bending_n_m2(), &|omega, share| c.decay_rate(omega, share), x0, y)?,
                None => Body::string(&name, n, h, copies * mass_per_m, pull * tension, wr.t60, x0, y),
            };
            if let (true, Some(c)) = (s.strands_stretch, &coil) {
                wb.resist_stretch(copies * c.stretch_n() / ((n + 1) as f64 * h));
            }
            wb.origin = [0.0, 0.0, -s.depth];
            for k in 0..n {
                wb.bias[k] = -pull * preload_per_m * h; // toward the head (outward is +, the head is above)
            }
            let wi = ins.add(wb);
            let Law::Power { k, alpha, mu } = contact;
            let row_contact = Law::Power { k: copies * k, alpha, mu };
            for k in 0..n {
                let x = x0 + k as f64 * h;
                if let Some(hn) = ins.bodies[ri].node_at(x, y) {
                    let mut c = Contact::new(vec![(ri, hn, 1.0)], vec![(wi, k, 1.0)], 0.0, row_contact);
                    c.fixed_point_exit = true;
                    ins.contacts.push(c);
                }
            }
        }
        let count = if coil.is_some() && wr.coil == crate::coil::CANOPUS_VINTAGE && wr.strands == crate::coil::CANOPUS_VINTAGE_STRANDS {
            "the count Canopus prints for the coil, MB 14839"
        } else {
            "declared"
        };
        notes.push(format!("snare: {} strands ({count}) in {} resolved rows of {n} nodes, {} contact points; coincident strands share motion with summed mass, stiffness, preload and contact force", wr.strands, rows.len(), ins.contacts.len()));
        if let Some(shares) = &s.strand_pulls {
            let (least, most) = shares.iter().fold((f64::INFINITY, 0.0_f64), |(a, b), &v| (a.min(v), b.max(v)));
            notes.push(format!("its strands pull {least:.3} to {most:.3} times the {tension} N of the mean, and press the head in the same proportion"));
        }
        settle = 0.25;
    }
    let (m, law, foot) = match materials {
        Some(m) if !preset_striker => (m.striker_mass_kg(), m.impact_law(), 0.0),
        _ => s.striker,
    };
    let st = ins.add(Body::point("striker", m));
    let fp = ins.bodies[bi].footprint(s.strike_xy.0, s.strike_xy.1, foot);
    notes.push(format!("striker {m} kg over {} nodes", fp.len()));
    let mut c = Contact::new(fp.into_iter().map(|(k, w)| (bi, k, w)).collect(), vec![(st, 0, 1.0)], 0.0, law);
    c.active = false;
    ins.contacts.push(c);
    let ci = ins.contacts.len() - 1;
    for &(t, v) in hits {
        ins.strikes.push(Strike { time: t + settle, striker: st, contact: ci, speed: v, clear: 2e-4, done: false });
    }
    let mut mic = Mic::new(s.mic);
    mic.floor = s.floor;
    ins.mics.push(mic);
    // the resonant head, at z = -depth facing -z, reaches the microphone only from beyond it
    let beyond_reso = |p: [f64; 3]| p[2] < -s.depth;
    if !beyond_reso(s.mic) && !s.floor.is_some_and(|f| beyond_reso(f.image(s.mic))) {
        notes.push(OVERHEAD_HEARS_BATTER_ONLY_RECEIPT.into());
    }
    let oversample = if !matches!(batter_loss, FilmLoss::FittedT60) {
        pick_oversample(&mut ins, 0.6)?
    } else { s.oversample };
    ins.validate_bending_loss_clock()?;
    ins.validate_head_radiation()?;
    // last, on the final clock: the wires reach their load at rest, so only the stick starts the drum
    if settle > 0.0 {
        ins.load_from_rest(settle);
    }
    Ok(Piece { instrument: ins, oversample, settle, notes })
}

fn drum_spec_from_card(name: &'static str, wires: Option<Wires>) -> DrumSpec {
    let card = kit_card::shipped();
    let row = &card.drums[name];
    let law = match (row.hertz_tip_radius_m, row.explicit_law) {
        (Some(tip_r), None) => hertz_stick(tip_r, card.mylar.0, card.mylar.1),
        (None, Some(l)) => l,
        _ => panic!("invalid striker spec in kit card for `{name}`"),
    };
    let floor = if row.floor_axis_z {
        Some(floor_z(row.floor_coord))
    } else {
        Some(floor_y(-(row.radius + card.kick_hoop_rise_m)))
    };
    DrumSpec {
        name,
        radius: row.radius,
        depth: row.depth,
        batter: row.batter,
        reso: row.reso,
        grid: row.grid,
        oversample: row.oversample,
        strike_xy: row.strike_xy,
        striker: (row.striker_mass_kg, law, row.striker_footprint_m),
        muffle: row.muffle,
        wires,
        port: None,
        port_flow_loss: 0.0,
        mic: row.mic,
        floor,
        provenance: FITTED_DRUM_RECEIPT,
        head_dipole: None,
        pillow: None,
        strand_load_per_m: None,
        strand_tension_n: None,
        strand_pulls: None,
        strands_stretch: false,
        head_tensions: None,
        thin_parts: None,
        head_losses: [None, None],
        free_standing: false,
        local_stretch: false,
    }
}

pub fn snare() -> DrumSpec {
    drum_spec_from_card("snare 14x6", Some(Wires::estimated()))
}

pub fn snare_wires_off() -> DrumSpec {
    DrumSpec { wires: None, name: "snare 14x6, wires off", ..snare() }
}

pub fn kick() -> DrumSpec {
    drum_spec_from_card("kick 18x18", None)
}

pub fn tom(size_in: f64) -> DrumSpec {
    if size_in <= 12.5 {
        drum_spec_from_card("rack tom 12x7", None)
    } else {
        drum_spec_from_card("floor tom 14x14", None)
    }
}

/// Scale both heads' tension (a drummer's tuning turn), keeping everything else.
pub fn retune(mut s: DrumSpec, factor: f64) -> DrumSpec {
    s.batter.tension *= factor;
    s.reso.tension *= factor;
    s
}

const CARD_DRUM_PROVENANCE: [(&str, &str); 4] = [
    (
        "snare 14x6",
        "drum (card route, ruling 7486): tensions tuned to the recording's pitch, lowest mode 150.4 Hz (Salamander snare2OFF_OH_F_1/_P_2, the snare's own line, 0.10-0.50 s; the late-tail 134.3 Hz line is probably the rack tom ringing, inferred, since no stroke exists with the tom muted); strike point (60, 20) mm, a declared playing-position estimate (88cccbb78); stick Hunt-Crossley loss 0.2 s/m and the wires' tension 2.0 N, preload 0.25 N/m and contact loss 2.0 s/m are declared estimates (88cccbb78); the wires' contact stiffness is computed from the cards (Hertz, elliptical, helix; ruling 7520); 20 strands, the count Canopus prints for its Vintage Snare Wire, the cards' coil (MB 14839; the recorded wires are not named, so that product is assumed); the strands' 0.36 m length and 4 mm spacing are declared (the maker prints neither); the per-strand 2.0 N tension and 0.25 N/m preload are kept, so the total tension and preload of the wires rise 11 % (20/18)",
    ),
    (
        "kick 18x18",
        "drum (card route, ruling 7486): tensions tuned to the recording's pitch, lowest mode 40.6 Hz (Salamander kick_OH_F_1/_P_3, late tail); strike point (0, 20) mm, a declared playing-position estimate (88cccbb78); beater 0.12 kg with a 3 cm felt face (k 1e8 N/m^2.5, mu 0.3 s/m) and the muffle dashpot 25 N s/m^3 standing in for the pillow are declared estimates (88cccbb78); the overhead microphone is a declared estimate 1 m above the shell's top edge, (0, 1.221, 0.1) m with y up, its 0.1 m toward the drummer there to clear the batter's facing test, and the floor is tangent to the hoops at a declared 0.02 m beyond the shell radius (ruling 8318); the nominal 18x18 cylinder overestimates the air volume, the shells being very thick and unlathed (Salamander README); unknowns: whether the front head is ported (no source says, and none is modelled; a trial 102 mm port raised the first together line from 46.9 to 54.9 Hz and added a together line at 21-25 Hz, which the linear lumped model does not predict, perhaps by the strike's amplitude, untested; ruling 8334), and the one-of-a-kind rope tuning, without lugs, so the heads' tension need not be uniform around the rim",
    ),
    (
        "rack tom 12x7",
        "drum (card route, ruling 7486): tensions tuned to the recording's pitch, lowest mode 133.95 Hz with the air modes and head dipole on (Salamander hiTom_OH F and P strokes, 0.80-1.20 s); strike point 0.35 R, a declared playing-position estimate (88cccbb78); stick Hunt-Crossley loss 0.2 s/m, a declared estimate (88cccbb78)",
    ),
    (
        "floor tom 14x14",
        "drum (card route, ruling 7486): tensions tuned to the recording's pitch, lowest mode 60.4 Hz (Salamander loTom_OH_FF_5/_MP_3, late tail); strike point 0.35 R, a declared playing-position estimate (88cccbb78); stick Hunt-Crossley loss 0.2 s/m, a declared estimate (88cccbb78)",
    ),
];

/// The card route's drum (ruling 7486): `preset` with every value 96ccf8f1b adopted by grade
/// replaced from `salamander-kit.preset.tsv`.
pub fn card_drum(preset: &DrumSpec) -> Result<DrumSpec, String> {
    let card_name = if preset.name == "snare 14x6, wires off" { "snare 14x6" } else { preset.name };
    let shipped = kit_card::shipped();
    let card = shipped.card_drums.get(card_name)
        .ok_or_else(|| format!("card_drum: no card values for {:?}", preset.name))?;
    let provenance = CARD_DRUM_PROVENANCE
        .iter()
        .find(|&&(n, _)| n == card_name)
        .map(|&(_, p)| p)
        .ok_or_else(|| format!("card_drum: no provenance text for {:?}", preset.name))?;
    let mut s = DrumSpec { strike_xy: card.strike_xy, provenance, ..*preset };
    let tensions = preset.head_tensions.unwrap_or([card.batter_tension, card.reso_tension]);
    if !tensions.iter().all(|t| t.is_finite() && *t > 0.0) {
        return Err(format!("card_drum: {:?} cannot have heads at {tensions:?} N/m", preset.name));
    }
    [s.batter.tension, s.reso.tension] = tensions;
    if preset.wires.is_some_and(|w| w.coil != crate::coil::CANOPUS_VINTAGE) {
        return Err(format!("card_drum: {:?} has wires of another coil than Canopus Vintage, whose strand count is the only one printed here", preset.name));
    }
    let card_wires = shipped.wires_card;
    s.wires = preset.wires.map(|w| Wires {
        strands: crate::coil::CANOPUS_VINTAGE_STRANDS,
        tension: preset.strand_tension_n.unwrap_or(card_wires.tension),
        preload_per_m: preset.strand_load_per_m.unwrap_or(card_wires.preload_per_m),
        contact: card_wires.contact,
        ..w
    });
    if [preset.strand_load_per_m, preset.strand_tension_n].into_iter().flatten().any(|v| preset.wires.is_none() || !(v.is_finite() && v > 0.0)) {
        return Err(format!("card_drum: a strand's load and tension must be positive and need strands, on {:?}", preset.name));
    }
    if preset.strand_pulls.is_some_and(|shares| preset.wires.is_none() || !shares.iter().all(|v| v.is_finite() && *v > 0.0)) {
        return Err(format!("card_drum: every strand's share of the pull must be positive and needs a strand, on {:?}", preset.name));
    }
    if let Some(mean) = preset.strand_pulls.map(|shares| shares.iter().sum::<f64>() / shares.len() as f64).filter(|mean| (mean - 1.0).abs() > 1e-3) {
        return Err(format!("card_drum: the strands' shares are of their mean pull, so their mean is 1, not {mean}, on {:?}", preset.name));
    }
    if preset.pillow.is_some() && card_name != "kick 18x18" {
        return Err(format!("card_drum: a pillow is offered on the kick only, not on {:?}", preset.name));
    }
    if let Some((mass, law, foot, muffle_c)) = card.kick_beater {
        s.striker = (mass, law, foot);
        s.muffle = if preset.pillow.is_some() {
            None
        } else {
            preset.muffle.map(|(x, y, r, _)| (x, y, r, muffle_c))
        };
    }
    Ok(s)
}

pub struct CymbalSpec {
    pub name: &'static str,
    pub radius: f64,
    pub bow_thickness: f64,
    pub bell_thickness: f64,
    pub bell_radius: f64,
    pub bow_rise: f64,
    pub bell_rise: f64,
    pub grid: f64,
    pub t60: [(f64, f64); 2],
    /// Where the shell's dimensions or loss points come from, when a receipt is owed; it joins the
    /// notes of every cymbal built from the spec.
    pub provenance: Option<&'static str>,
    /// The shell's alloy (E Pa, nu, rho kg/m^3) when no material pack is bound: [`BRONZE`] for
    /// every preset, [`CUSN8`] for the card route's crash and ride.
    pub elastic: (f64, f64, f64),
    /// Whether its short waves run at the sheet's speed on this grid ([`crate::wave_speed`]); no card asks for it.
    pub waves_matched: bool,
}

/// What holds the two shells of a hi-hat: felt whose force leads its squeeze by one angle at every frequency
/// ([`crate::lossy_mount`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HatFelts {
    /// Of the felt under the lower shell [N/m], at [`FELT_STATED_AT_HZ`].
    pub cup_n_m: f64,
    /// Of the clutch's two felts together, above and below the upper shell [N/m], at the same frequency.
    pub clutch_n_m: f64,
    pub loss_tangent: f64,
}

/// The middle of the 50 to 160 Hz over which J. I. Dunlop (J. Acoust. Soc. Am. 88 (1990) 911) found the loss of felt
/// independent of the frequency [Hz].
const FELT_STATED_AT_HZ: f64 = 90.0;
/// Where the angle is held [Hz]: from below the bobbing of a closed pair to where its felts carry next to nothing.
/// Outside Dunlop's band this is an assumption.
const FELT_BAND_HZ: (f64, f64) = (5.0, 5000.0);

/// The stick and rim constants a cymbal or hi-hat is played with (ruling 7486).
#[derive(Clone, Copy, Debug)]
pub struct CymbalInterface {
    /// The stick's Hunt-Crossley loss on bronze without a stick card [s/m].
    pub stick_loss_s_m: f64,
    /// The hi-hat stick's tip radius without a stick card [m].
    pub hat_stick_tip_m: f64,
    /// Two-lobe waviness of the hi-hat rims: the rim gap grows by `w (1 - cos 2 theta)` [m].
    pub hat_rim_waviness_m: f64,
    /// Dry friction coefficient between the hi-hat's rims (`hihat_with_interface`).
    pub hat_rim_friction: f64,
    /// Places at equal steps round the two rims at which they meet edge on edge
    /// ([`Instrument::attach_line_contacts`]); 0 lets them meet only at the grid's nodes.
    pub hat_rim_places: usize,
    /// The felts the two shells of a hi-hat are held by, where they are to lose energy by an angle; None keeps the
    /// declared springs and dashpots.
    pub hat_felts: Option<HatFelts>,
    /// Joins a cymbal's notes when no stick card is bound.
    pub cymbal_receipt: &'static str,
    /// Joins every hi-hat's notes.
    pub hat_receipt: &'static str,
}

/// The presets' interface, loaded from `salamander-kit.preset.tsv` (96ccf8f1b fitted values +
/// cited `BRONZE_RIM_FRICTION`).
pub static FITTED_CYMBAL_INTERFACE: LazyLock<CymbalInterface> = LazyLock::new(|| {
    let card = kit_card::shipped();
    CymbalInterface {
        stick_loss_s_m: card.fitted_stick_loss_s_m,
        hat_stick_tip_m: card.hihat_fitted_stick_tip_radius_m,
        hat_rim_waviness_m: card.hihat_fitted_rim_waviness_m,
        hat_rim_friction: card.bronze_rim_friction,
        hat_rim_places: 0,
        hat_felts: None,
        cymbal_receipt: "cymbal stick: fitted to a recording (96ccf8f1b), not physics: Hunt-Crossley loss 0.05 s/m",
        hat_receipt: "hi-hat: fitted to a recording (96ccf8f1b), not physics: rim loss 0.08 s/m (HIHAT_RIM_LAW), a two-lobe rim waviness of up to 0.15 mm, a 4 mm stick tip and, without a stick card, stick loss 0.05 s/m; rim friction 0.6 (Buckley, Cu-10Sn self-mated; ruling 10862): dry in air, a polished hemispherical pin at 2.5 N and 0.05 m/s (NASA TN D-6912, 1972, fig. 2), a kinetic average only, with no static limit or micro-slip data; the alloy, contact geometry and motion differ from B20 rims",
    }
});

/// The card route's interface, loaded from `salamander-kit.preset.tsv` (88cccbb78 declared
/// estimates + cited `BRONZE_RIM_FRICTION`).
pub static DECLARED_CYMBAL_INTERFACE: LazyLock<CymbalInterface> = LazyLock::new(|| {
    let card = kit_card::shipped();
    CymbalInterface {
        stick_loss_s_m: card.declared_stick_loss_s_m,
        hat_stick_tip_m: card.hihat_declared_stick_tip_radius_m,
        hat_rim_waviness_m: card.hihat_declared_rim_waviness_m,
        hat_rim_friction: card.bronze_rim_friction,
        hat_rim_places: 0,
        hat_felts: None,
        cymbal_receipt: "cymbal stick (ruling 7486): Hunt-Crossley loss 0.2 s/m, a declared estimate (88cccbb78)",
        hat_receipt: "hi-hat (ruling 7486): flat rims, a 5 mm stick tip and stick loss 0.2 s/m, declared estimates (88cccbb78); no rim contact loss (ruling 7865): 88cccbb78's 3.0 s/m stood in for rim friction and no source gives a separate loss at closure, so rim dissipation is the friction alone; rim friction 0.6 (Buckley, Cu-10Sn self-mated; ruling 7520): dry in air, a polished hemispherical pin at 2.5 N and 0.05 m/s (NASA TN D-6912, 1972, fig. 2), not B20 rims; primary values span 0.2-0.6 across contact geometry (Morin 1834: 0.20, a loaded bronze sled on bronze)",
    }
});

/// Dry kinetic friction of tin bronze on itself, loaded from `salamander-kit.preset.tsv`
/// (Buckley 1972 NASA TN D-6912 fig. 2).
pub static BRONZE_RIM_FRICTION: LazyLock<f64> =
    LazyLock::new(|| kit_card::shipped().bronze_rim_friction);

/// 88cccbb78's declared hi-hat rim stiffness with no Hunt-Crossley loss (ruling 7865),
/// loaded from `salamander-kit.preset.tsv`.
pub static DECLARED_HIHAT_RIM_LAW: LazyLock<Law> = LazyLock::new(|| {
    let card = kit_card::shipped();
    Law::Power {
        k: card.hihat_rim_law_k,
        alpha: card.hihat_rim_law_alpha,
        mu: card.hihat_declared_rim_mu_s_m,
    }
});

/// The pitch of the grid whose cell `hihat_rim_law_k` is stated for [m].
const RIM_LAW_CELL_M: f64 = 5.5e-3;

const WASHER: AnnularSupport = AnnularSupport { inner_m: 0.0065, outer_m: 0.02 };

/// Grid points (spacing h) with r in [r0, r1]. A grid too coarse to put four of them in the
/// annulus (a real-time grid) widens r1 to the first ring that does; the caller then spreads the
/// annulus's total stiffness and damping over those nodes. Offline grids never widen.
fn washer_grid(h: f64) -> (f64, usize) {
    let (r0, r1) = (WASHER.inner_m, WASHER.outer_m);
    // At least one point on each half-axis. Only a widened support
    // needs the count. Invalid grids are refused by Body::plate.
    if !h.is_finite() || h <= r1 - r0 { return (r1, 0); }
    let count = |r1: f64| {
        let m = (r1 / h).ceil() as i64 + 1;
        let mut n = 0;
        for j in -m..=m {
            for i in -m..=m {
                let r = h * ((i * i + j * j) as f64).sqrt();
                if r >= r0 && r <= r1 + 1e-12 {
                    n += 1;
                }
            }
        }
        n
    };
    let mut r = r1;
    loop {
        let n = count(r);
        if n >= 4 {
            return (r, n);
        }
        r += 0.25 * h;
    }
}

fn cymbal_body(name: &str, c: &CymbalSpec, elastic: (f64, f64, f64), viscosity: Option<(&PlaneStressViscosity, f64)>) -> Result<Body, String> {
    cymbal_shell(name, c, true, elastic, viscosity)
}

/// A cymbal's thickness at radius `x` outside the bell (the bow law of `cymbal_shell`).
fn bow_thickness(c: &CymbalSpec, x: f64) -> f64 {
    c.bow_thickness * (1.15 - 0.15 * x / c.radius)
}

/// The felt washers' support of a stand-mounted cymbal: (r0, r1, stiffness N/m per m^2,
/// damping N s/m per m^2) over the annulus round the 13 mm centre hole. Authored estimates
/// (~1e5 N/m and ~3 N s/m in all), not felt data.
pub fn felt_support(c: &CymbalSpec) -> (f64, f64, f64, f64) {
    // felt washers clamp the annulus round the 13 mm centre hole
    let (r1, n) = washer_grid(c.grid);
    let mount_scale = if c.radius < 0.15 { 0.25 } else { 1.0 };
    let (ks, cs) = if r1 > WASHER.outer_m {
        let per = WASHER.area_m2() / (n as f64 * c.grid * c.grid);
        (9.0e7 * per * mount_scale, 2.7e3 * per * mount_scale)
    } else {
        (9.0e7 * mount_scale, 2.7e3 * mount_scale)
    };
    (WASHER.inner_m, r1, ks, cs)
}

/// A cymbal's thickness at radius `x` [m]: the bell, a blend over 2 cm, then the bow thinning
/// slightly toward the rim (the law `cymbal_shell` builds every shell with).
fn shell_thickness(c: &CymbalSpec, x: f64) -> f64 {
    let (rb, tb, tw, r) = (c.bell_radius, c.bell_thickness, c.bow_thickness, c.radius);
    let bow = tw * (1.15 - 0.15 * x / r);
    if x <= rb { tb } else if x < rb + 0.02 { let u = (x - rb) / 0.02; tb + (bow - tb) * (3.0 * u * u - 2.0 * u * u * u) } else { bow }
}

/// A cymbal's rest height above its rim at radius `x` [m]: a slightly convex bow plus a raised
/// bell (cosine cap), as `cymbal_shell` builds it.
fn shell_rest_height(c: &CymbalSpec, x: f64) -> f64 {
    let (rb, r, ab, al) = (c.bell_radius, c.radius, c.bow_rise, c.bell_rise);
    let u = (1.0 - x / r).max(0.0);
    let bow = ab * (0.7 * u + 0.3 * u * u);
    let bell = if x < rb { al * 0.5 * (1.0 + (PI * x / rb).cos()) } else { 0.0 };
    bow + bell
}

pub fn shell_mass(c: &CymbalSpec) -> f64 {
    const N: usize = 20_000;
    let (a, r) = (kit_card::shipped().cymbal_hole_radius_m, c.radius);
    let dx = (r - a) / N as f64;
    let slope = |x: f64| (shell_rest_height(c, x + 1e-7) - shell_rest_height(c, x - 1e-7)) / 2e-7;
    (0..N).map(|i| {
        let x = a + (i as f64 + 0.5) * dx;
        shell_thickness(c, x) * 2.0 * PI * x * (1.0 + slope(x).powi(2)).sqrt() * dx
    }).sum::<f64>() * c.elastic.2
}

/// A cymbal shell; `felt` puts it on a stand's felt washers (a hi-hat's top shell hangs from the
/// clutch on the pull rod instead, so all the pedal force reaches the rims).
fn cymbal_shell(name: &str, c: &CymbalSpec, felt: bool, elastic: (f64, f64, f64), viscosity: Option<(&PlaneStressViscosity, f64)>) -> Result<Body, String> {
    let r = c.radius;
    let th = |x: f64| shell_thickness(c, x);
    let z = |x: f64| shell_rest_height(c, x);
    let (r0, r1, ks, cs) = felt_support(c);
    let spec = PlateSpec {
        radius: r, hole: kit_card::shipped().cymbal_hole_radius_m, grid: c.grid, edge: Edge::Free, thickness: &th, rest_height: &z,
        young: elastic.0, poisson: elastic.1, density: elastic.2, tension: 0.0, bending: true,
        nonlinear: Nonlinear::VonKarman, t60: c.t60,
        // felt washers: ~1e5 N/m and ~3 N s/m in all, spread over the clamped annulus
        support: if felt { Some((r0, r1, ks, cs)) } else { None }, muffle: None,
    };
    let mut shell = match viscosity {
        Some((law, angle)) => Body::plate_with_viscosity(name, &spec, law, angle),
        None => Body::plate(name, &spec),
    }?;
    if c.waves_matched {
        let (young, poisson, _) = elastic;
        shell.match_sheet_wave_speed(|x| young * th(x).powi(3) / (12.0 * (1.0 - poisson * poisson)))?;
    }
    Ok(shell)
}

fn cymbal_spec_from_card(card_key: &str, name: &'static str, provenance: Option<&'static str>) -> CymbalSpec {
    let card = kit_card::shipped();
    let row = &card.cymbals[card_key];
    CymbalSpec {
        name,
        radius: row.radius,
        bow_thickness: row.bow_thickness,
        bell_thickness: row.bell_thickness,
        bell_radius: row.bell_radius,
        bow_rise: row.bow_rise,
        bell_rise: row.bell_rise,
        grid: row.grid,
        t60: row.t60,
        provenance,
        elastic: if row.use_cusn8 { card.cusn8 } else { card.bronze },
        waves_matched: false,
    }
}

pub fn splash() -> CymbalSpec {
    cymbal_spec_from_card("splash 8", "splash 8", None)
}

/// The card route's splash, loaded from `salamander-kit.preset.tsv`.
pub fn card_splash() -> CymbalSpec {
    cymbal_spec_from_card("card_splash", "splash 8", Some(CARD_SPLASH_RECEIPT))
}

/// The card splash's receipt: its thicknesses from one weighed specimen, its alloy, and its loss from a recording.
pub const CARD_SPLASH_RECEIPT: &str = "splash: bow 0.406 mm and bell 0.896 mm, the preset's 0.68 mm and 1.50 mm \
scaled by 0.597 so that the declared shape weighs 155 g in CuSn8 (kit::shell_mass): the recorded splash is a Paiste 8-inch \
PST 5 (the Salamander Drumkit's README), and Bonedo's 2014 test weighs that model at 155 g (one source, one specimen, of the \
later version; the same test finds that the splashes lost no weight against the earlier one); the shape stays declared: a \
uniform bell 39 mm in radius blended over 2 cm into a bow that thins from 1.15 times the edge thickness to it at the rim, the \
preset's 8 mm bow and 14 mm bell rises; the T60, 2.4 s at every frequency, is fitted to the recording's two quiet hits \
between 0.6 and 1.2 s after the stroke, less what the solved shell gives to the air and its felts; shell alloy CuSn8 \
(Bonedo: B8, 92 % copper and 8 % tin): E 115 GPa and density 8800 kg/m^3 from the Aurubis (PNA 283) and Matthey (CuSn8 v22E) \
sheets; Poisson's ratio 0.33 declared (printed by neither)";

pub fn crash() -> CymbalSpec {
    cymbal_spec_from_card("crash 18", "crash 18", None)
}

/// The card route's crash, loaded from `salamander-kit.preset.tsv`.
pub fn card_crash() -> CymbalSpec {
    cymbal_spec_from_card("card_crash", "crash 18", Some(CARD_CRASH_RECEIPT))
}

/// The card crash's receipt: its thicknesses from one printed weight, and its alloy.
pub const CARD_CRASH_RECEIPT: &str = "crash (MB 14574): bow 0.892 mm and bell 1.502 mm, the preset's 0.95 mm and 1.60 mm \
scaled by 0.939 so that the declared shape weighs 1472 g in CuSn8 (kit::shell_mass), the weight printed for one Paiste 18-inch \
Innovations Medium Crash (Pocket Percussion's listing: one source, one specimen); the shape stays declared: a uniform bell \
75 mm in radius blended over 2 cm into a bow that thins from 1.15 times the edge thickness to it at the rim, the preset's \
25 mm bow and 15 mm bell rises; the 500 Hz and 10 kHz T60s, 10 s and 2 s, stay declared; shell alloy CuSn8, Paiste's 2002 \
bronze (MB 13551): E 115 GPa and density 8800 kg/m^3 from the Aurubis (PNA 283) and Matthey (CuSn8 v22E) sheets; Poisson's \
ratio 0.33 declared (printed by neither)";

/// The receipt of a CuSn8 shell: which constants are printed and which are kept declared.
pub const CUSN8_SHELL_RECEIPT: &str = "shell alloy CuSn8, Paiste's 2002 bronze (MB 13551): E 115 GPa and density 8800 kg/m^3 \
from the Aurubis (PNA 283) and Matthey (CuSn8 v22E) sheets; Poisson's ratio 0.33 declared (printed by neither)";

pub fn ride() -> CymbalSpec {
    cymbal_spec_from_card(
        "ride 20",
        "ride 20",
        Some("ride: fitted to a recording (96ccf8f1b), not physics: bow 1.65 mm, bell 2.25 mm, 10 kHz T60 3.2 s"),
    )
}

/// The card route's ride (ruling 7486), loaded from `salamander-kit.preset.tsv`.
pub fn card_ride() -> CymbalSpec {
    cymbal_spec_from_card(
        "card_ride",
        "ride 20",
        Some("ride (MB 14574): bow 1.213 mm and bell 1.668 mm, 88cccbb78's declared 1.60 mm and 2.20 mm \
scaled by 0.758 so that the declared shape weighs 2375 g in CuSn8 (kit::shell_mass): Bonedo's 2011 test weighs the first \
generation's Paiste 20-inch PST 5 Medium Ride at 'knapp 2,4 kg', read as 2350-2400 g; the weights printed elsewhere span \
2308-2435 g (scales 0.737-0.777); the shape stays declared: a uniform bell 85 mm in radius blended over 2 cm into a bow that \
thins from 1.15 times the edge thickness to it at the rim, the preset's 22 mm bow and 20 mm bell rises; the 500 Hz and 10 kHz \
T60s, 14 s and 3.0 s, stay declared estimates (88cccbb78); shell alloy CuSn8, Paiste's 2002 bronze (MB 13551): E 115 GPa and \
density 8800 kg/m^3 from the Aurubis (PNA 283) and Matthey (CuSn8 v22E) sheets; Poisson's ratio 0.33 declared (printed by \
neither)"),
    )
}

/// Steps per output frame that a solver may choose from.
const SUBSTEPS: [usize; 10] = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32];

/// Steps per output frame and output frames per step of a solver at `rate` [Hz], one of which is 1; None for a
/// clock that [`crate::live::Live`] cannot read at [`OUT_RATE`].
#[must_use]
pub fn clock_ratio(rate: f64) -> Option<(usize, usize)> {
    let whole = |x: f64, most: f64| (x.fract() == 0.0 && (1.0..=most).contains(&x)).then_some(x as usize);
    whole(rate / OUT_RATE, 32.0).map(|steps| (steps, 1)).or_else(|| whole(OUT_RATE / rate, 4.0).map(|frames| (1, frames)))
}

/// The multiples of `slowest_hz` that can be read at [`OUT_RATE`], as subdivisions for
/// [`Instrument::select_substeps`]: whole fractions of the output rate first, then its multiples.
#[must_use]
pub fn clock_ladder(slowest_hz: f64) -> Vec<usize> {
    match clock_ratio(slowest_hz) {
        Some((_, frames)) if frames > 1 => (1..frames).filter(|n| frames % n == 0).chain(SUBSTEPS.map(|n| n * frames)).collect(),
        _ => SUBSTEPS.to_vec(),
    }
}

/// The first clock from `slowest_hz` up on its ladder that reaches `needed_hz` too.
#[must_use]
pub fn clock_from(slowest_hz: f64, needed_hz: f64) -> f64 {
    clock_ladder(slowest_hz).into_iter().map(|n| slowest_hz * n as f64).find(|&hz| hz >= needed_hz).unwrap_or(slowest_hz)
}

/// Give a piece that has not started the slowest clock from `slowest_hz` up that its structure allows, where the
/// builders start at the output rate. On a coarse grid nothing moves fast enough to need more.
pub fn slow_clock(piece: &mut Piece, slowest_hz: f64) -> Result<(), String> {
    let ins = &mut piece.instrument;
    if ins.step_index != 0 || clock_ratio(slowest_hz).is_none() {
        return Err(format!("a clock from {slowest_hz} Hz up is for a piece at rest, and must divide {OUT_RATE} Hz or be a multiple of it"));
    }
    if !ins.air_modes.is_empty() {
        return Err("the enclosed waves and their wall layers are fitted to the clock they were attached on: choose the clock first".into());
    }
    ins.rate = slowest_hz;
    ins.rate *= ins.select_substeps(slowest_hz, &clock_ladder(slowest_hz), 0.6)? as f64;
    ins.validate_bending_loss_clock()?;
    ins.validate_head_radiation()?;
    if piece.settle > 0.0 { ins.load_from_rest(piece.settle); }
    piece.oversample = (ins.rate / OUT_RATE) as usize;
    piece.notes.push(format!("stepped at {} kHz", ins.rate / 1000.0));
    Ok(())
}

/// Where [`hold_clock`] puts the fastest shapes, as a share of the explicit scheme's bound: under the 0.6 that every
/// clock is chosen by, with room for the losses that are attached afterwards.
const HELD_SHARE: f64 = 0.58;

/// Step a piece that has not started at `clock_hz` even where a few shapes of a curved plate are too fast for that: they
/// are slowed ([`Body::slow_shapes_past`]), and those above half the clock, which it cannot carry at all, no longer ring.
pub fn hold_clock(piece: &mut Piece, clock_hz: f64) -> Result<(), String> {
    let ins = &mut piece.instrument;
    if ins.step_index != 0 || clock_ratio(clock_hz).is_none() {
        return Err(format!("a clock held at {clock_hz} Hz is for a piece at rest, and must divide {OUT_RATE} Hz or be a multiple of it"));
    }
    let others = ins.admission_at((0.0, String::new()), clock_hz).0;
    let limit_hz = (HELD_SHARE * 4.0 * clock_hz * clock_hz - others).sqrt() / (2.0 * PI);
    for body in ins.bodies.iter_mut().filter(|b| b.vk.is_some()) {
        let slowed = body.slow_shapes_past(limit_hz, 0.5 * clock_hz)?;
        piece.notes.push(match (slowed.were_hz.first(), slowed.were_hz.last()) {
            (Some(first), Some(last)) => format!(
                "{}: {} of its {} shapes, of {first:.0} to {last:.0} Hz, were slowed to {limit_hz:.0} Hz by inertia of their own; the {} above {:.0} Hz follow their force without ringing",
                body.name, slowed.were_hz.len(), body.n, slowed.following, 0.5 * clock_hz),
            _ => format!("{}: no shape of it is too fast for {} kHz", body.name, clock_hz / 1000.0),
        });
    }
    slow_clock(piece, clock_hz)?;
    if piece.instrument.rate != clock_hz {
        return Err(format!("something else than a curved plate's fastest shapes asks for {} Hz, so the clock cannot be held at {clock_hz}", piece.instrument.rate));
    }
    Ok(())
}

fn pick_oversample(ins: &mut Instrument, max_ratio: f64) -> Result<usize, String> {
    let os = ins.select_substeps(OUT_RATE, &SUBSTEPS, max_ratio)?;
    ins.rate = OUT_RATE * os as f64;
    Ok(os)
}

#[test]
fn g0_clock_refinement_preserves_the_cfl_margin_and_bounded_refusal() {
    // Two equal string masses have eigenvalues T and 3T when h=rho=1.
    // Choose physical tensions whose exact highest frequency falls between
    // ladder rungs; the oracle does not reuse the power-iteration estimate.
    for (minimum, expected) in [(0.5_f64, Some(1)), (7.0, Some(8)),
        (10.0, Some(12)), (14.0, Some(16)), (20.0, Some(24)),
        (28.0, Some(32)), (40.0, None)] {
        let lambda = 4.0 * 0.6 * (OUT_RATE * minimum).powi(2);
        let mut ins = Instrument::new(OUT_RATE);
        ins.add(Body::string("clock test", 2, 1.0, 1.0, lambda / 3.0,
            f64::INFINITY, 0.0, 0.0));
        let result = pick_oversample(&mut ins, 0.6);
        if let Some(os) = expected {
            assert_eq!(result.unwrap(), os);
            assert_eq!(ins.rate, OUT_RATE * os as f64);
            assert!(lambda / (4.0 * ins.rate.powi(2)) <= 0.6);
        } else {
            assert!(result.unwrap_err().contains("32x oversampling"));
            assert_eq!(ins.rate, OUT_RATE);
        }
    }
}

#[test]
fn g0_link_clock_covers_stiff_springs_and_retimes_dashpots() {
    // Relative motion of two unit masses has stiffness 2K and damping 2C.
    // K dt^2 + 2 C dt < 2 is the analytical leapfrog condition; the kit
    // retains its stricter 0.6 margin, independent of the row-bound code.
    for (spring, damping, expected) in [(1e12, 0.0, 24), (0.0, 2.0 * OUT_RATE, 4)] {
        let mut ins = Instrument::new(OUT_RATE);
        ins.add(Body::point("a", 1.0));
        ins.add(Body::point("b", 1.0));
        ins.links.push(Link { a: (0, 0), b: Some((1, 0)), k: spring, c: damping });
        assert_eq!(pick_oversample(&mut ins, 0.6).unwrap(), expected);
        let ratio = spring / (2.0 * ins.rate.powi(2)) + damping / ins.rate;
        assert!(ratio <= 0.6);
    }
}

#[test]
fn g0_link_clock_refuses_beyond_existing_limit() {
    let mut ins = Instrument::new(OUT_RATE);
    ins.add(Body::point("a", 1.0));
    ins.links.push(Link { a: (0, 0), b: None, k: 1e15, c: 0.0 });
    assert!(pick_oversample(&mut ins, 0.6).unwrap_err().contains("32x oversampling"));
    assert_eq!(ins.rate, OUT_RATE);
}

/// A suspended cymbal struck once per hit: (time s, speed m/s, radius fraction, stick tip radius m).
pub fn cymbal(c: &CymbalSpec, hits: &[(f64, f64, f64, f64)]) -> Result<Piece, String> {
    cymbal_with_gas(c, hits, standard_gas())
}

/// The same plate and contact mechanics with material-resolved propagation.
pub fn cymbal_with_gas(c: &CymbalSpec, hits: &[(f64, f64, f64, f64)], gas: GasState) -> Result<Piece, String> {
    build_cymbal(c, hits, gas, None, &FITTED_CYMBAL_INTERFACE, None)
}

/// The same with the stick's loss from `iface` (the card route passes DECLARED_CYMBAL_INTERFACE).
pub fn cymbal_with_interface(c: &CymbalSpec, hits: &[(f64, f64, f64, f64)], iface: &CymbalInterface) -> Result<Piece, String> {
    build_cymbal(c, hits, standard_gas(), None, iface, None)
}

/// Source-bound shell stiffness/mass and spherical-striker mass/contact.
/// With materials supplied, hit tuple radii remain strike positions; the
/// material binding's tip radius declares the common physical impactor.
pub fn cymbal_with_materials(c: &CymbalSpec, hits: &[(f64, f64, f64, f64)], gas: GasState, materials: &KitMaterials) -> Result<Piece, String> {
    build_cymbal(c, hits, gas, Some(materials), &FITTED_CYMBAL_INTERFACE, None)
}

/// A declared striker: its moving mass [kg], its contact law and, if it crushes, its crush.
pub type Striker = (f64, Law, Option<Crush>);

/// A cymbal of preset bronze struck by a declared striker, the same for every hit (time s, speed
/// m/s, radius fraction). `notes`, the striker's receipts, join the piece's in place of a stick
/// receipt. The shaft strike (`shaft::ShaftStrike`) enters here.
pub fn cymbal_struck_by(c: &CymbalSpec, hits: &[(f64, f64, f64)], gas: GasState, striker: Striker, notes: &[String]) -> Result<Piece, String> {
    // the hit tuple's tip radius is read only by the presets' own stick
    let hits: Vec<_> = hits.iter().map(|&(t, v, rf)| (t, v, rf, f64::NAN)).collect();
    let mut piece = build_cymbal(c, &hits, gas, None, &DECLARED_CYMBAL_INTERFACE, Some(striker))?;
    piece.notes.extend(notes.iter().cloned());
    Ok(piece)
}

/// The plate of a cymbal alone, as [`cymbal`] sets it up.
pub fn cymbal_plate(c: &CymbalSpec) -> Result<Body, String> {
    cymbal_body(c.name, c, c.elastic, None)
}

/// A cymbal's thickness at its free edge [m].
pub fn edge_thickness(c: &CymbalSpec) -> f64 {
    bow_thickness(c, c.radius)
}

fn build_cymbal(c: &CymbalSpec, hits: &[(f64, f64, f64, f64)], gas: GasState, materials: Option<&KitMaterials>, iface: &CymbalInterface, striker: Option<Striker>) -> Result<Piece, String> {
    let mut ins = instrument(OUT_RATE, gas, materials)?;
    let elastic = materials.map_or(c.elastic, |m| m.surface_elastic(0));
    let mut body = cymbal_body(c.name, c, elastic, materials.and_then(KitMaterials::primary_bending_loss))?;
    body.origin = [0.0, 0.0, 0.0];
    let n = body.n;
    let ci = ins.add(body);
    let mass = striker.map_or_else(|| materials.map_or(*STICK_TIP_KG, KitMaterials::striker_mass_kg), |(m, _, _)| m);
    if !(mass.is_finite() && mass > 0.0) {
        return Err(format!("cymbal striker mass must be positive, got {mass} kg"));
    }
    let st = ins.add(Body::point("stick", mass));
    let mut notes = vec![format!("{}: {n} nodes at {:.1} mm", c.name, c.grid * 1e3)];
    notes.extend(c.provenance.map(String::from));
    if materials.is_none() && striker.is_none() {
        notes.push(iface.cymbal_receipt.into());
    }
    for (k, &(t, v, rf, tip)) in hits.iter().enumerate() {
        let fp = ins.bodies[ci].footprint(rf * c.radius, 0.0, 0.0);
        // the stick comes down onto the upper surface: plate on side a
        let law = striker.map_or_else(
            || materials.map_or_else(|| sphere_law(tip, kit_card::shipped().preset_hickory, (elastic.0, elastic.1), iface.stick_loss_s_m), KitMaterials::impact_law),
            |(_, l, _)| l,
        );
        let mut con = Contact::new(fp.into_iter().map(|(n_, w)| (ci, n_, w)).collect(), vec![(st, 0, 1.0)], 0.0, law);
        if let Some((_, _, Some(crush))) = striker {
            con = con.crushing(crush)?;
        }
        con.active = false;
        ins.contacts.push(con);
        ins.strikes.push(Strike { time: t, striker: st, contact: ins.contacts.len() - 1, speed: v, clear: 2e-4, done: false });
        let _ = k;
    }
    let mut mic = Mic::new([0.3, 0.2, 1.0]);
    mic.unbaffled = Some(c.radius);
    ins.mics.push(mic);
    let os = pick_oversample(&mut ins, 0.6)?;
    if let Some((loss, angle)) = ins.bodies[ci].bending_viscosity() {
        notes.push(format!("internal rate {} kHz; sourced Kelvin-Voigt bending loss {}, orientation {angle} rad; independent supports retained",
            OUT_RATE * os as f64 / 1000.0, loss.source().identity()));
    } else {
        let (s0, s1) = ins.bodies[ci].loss();
        notes.push(format!("internal rate {} kHz; loss s0 {s0:.3}/s s1 {s1:.3e} m^2/s", OUT_RATE * os as f64 / 1000.0));
    }
    Ok(Piece { instrument: ins, oversample: os, settle: 0.0, notes })
}

/// Opt-in (MB 14574 (d), a correction): the cymbal `c`'s shell in `p` takes the radiation loss of its
/// own rest modes (`Body::attach_shell_radiation`): loaded up to the grid's resolution limit, six nodes
/// per bending wavelength of a flat plate of the rim's thickness in `c.elastic`, listed up to the
/// output Nyquist; the dipole radius is the microphone's own (`Mic::unbaffled`, the cymbal's radius),
/// the gas the instrument's; the modes of one sector whose overlap exceeds the declared 0.05
/// (`shell_radiation::CLUSTER_OVERLAP`, MB 14957) share their full resistance block. The clock picked at build is kept and re-admitted with the load at the
/// same margin, 0.6. Returns the receipt lines.
pub fn attach_shell_radiation(p: &mut Piece, c: &CymbalSpec) -> Result<Vec<String>, String> {
    let (e, nu, rho) = c.elastic;
    let t = edge_thickness(c);
    let listed_hz = OUT_RATE / 2.0;
    let loaded_hz = resolved_hz(c);
    let gas = p.instrument.gas.clone();
    let body = p.instrument.bodies.iter_mut().find(|b| b.name == c.name)
        .ok_or_else(|| format!("shell radiation: no body named {:?}", c.name))?;
    let mut lines = body.attach_shell_radiation(&gas, c.radius, loaded_hz, listed_hz, crate::shell_radiation::CLUSTER_OVERLAP)?;
    let ratio = still_admitted(p)?;
    lines.insert(1, format!(
        "shell radiation limits: loaded up to {loaded_hz:.0} Hz, six nodes per bending wavelength on the {:.1} mm grid for a flat plate {:.3} mm thick (the rim) in E {:.0} GPa, nu {nu}, rho {rho:.0} kg/m^3; listed up to the output Nyquist; the {:.0} kHz clock re-admitted with the load at ratio {ratio:.4} <= 0.6",
        c.grid * 1e3, t * 1e3, e / 1e9, p.instrument.rate / 1000.0
    ));
    Ok(lines)
}

/// The highest frequency at which the cymbal's grid has six nodes to a bending wavelength of its rim [Hz].
fn resolved_hz(c: &CymbalSpec) -> f64 {
    let (e, nu, rho) = c.elastic;
    let t = edge_thickness(c);
    let d = e * t.powi(3) / (12.0 * (1.0 - nu * nu));
    let kb = 2.0 * PI / (crate::radiation::NODES_PER_WAVELENGTH * c.grid);
    (kb * kb * (d / (rho * t)).sqrt() / (2.0 * PI)).min(OUT_RATE / 2.0)
}

/// How near a piece's clock is to its limit of 1 with the loss it has been given; refused past the margin of 0.6.
fn still_admitted(p: &Piece) -> Result<f64, String> {
    let (lam, who) = p.instrument.admission_rate2();
    let k = 1.0 / p.instrument.rate;
    let ratio = k * k * lam / 4.0;
    if !(ratio <= 0.6) {
        return Err(format!("shell radiation: the {:.0} kHz clock no longer admits {who} with the load (ratio {ratio:.4} > 0.6)", p.instrument.rate / 1000.0));
    }
    Ok(ratio)
}

/// The loss of the sound sent out by all the waves of the cymbal's grid past the limit of [`attach_shell_radiation`],
/// which must come first ([`Body::extend_shell_radiation`]). Returns a receipt line.
pub fn extend_shell_radiation(p: &mut Piece, c: &CymbalSpec) -> Result<String, String> {
    let gas = p.instrument.gas.clone();
    let body = p.instrument.bodies.iter_mut().find(|b| b.name == c.name)
        .ok_or_else(|| format!("shell radiation: no body named {:?}", c.name))?;
    let line = body.extend_shell_radiation(&gas, c.radius, resolved_hz(c))?;
    still_admitted(p)?;
    Ok(line)
}

pub fn hihat_spec() -> (CymbalSpec, CymbalSpec) {
    (
        cymbal_spec_from_card("hi-hat top 14", "hi-hat top 14", None),
        cymbal_spec_from_card("hi-hat bottom 14", "hi-hat bottom 14", None),
    )
}

/// The card route's hi-hat (MB 14574, 14839), loaded from `salamander-kit.preset.tsv`.
pub fn card_hihat_spec() -> (CymbalSpec, CymbalSpec) {
    (
        cymbal_spec_from_card("card_hihat_top", "hi-hat top 14", Some(CARD_HIHAT_RECEIPT)),
        cymbal_spec_from_card("card_hihat_bottom", "hi-hat bottom 14", Some(CARD_HIHAT_RECEIPT)),
    )
}

/// The card hats' receipt: their thicknesses from one retail copy's two printed weights, the model
/// assumed, the alloy, and what the thicker shells do at the rim contact.
pub const CARD_HIHAT_RECEIPT: &str = "hi-hat (MB 14574, 14839): top bow 1.141 mm and bell 1.879 mm, bottom bow 1.413 mm and \
bell 1.798 mm, the preset pair's 0.85 mm / 1.40 mm and 1.10 mm / 1.40 mm scaled by 1.342 and 1.284 so that the declared shapes \
weigh 1100 g and 1300 g in B20 (kit::shell_mass), the top and bottom weights one retailer prints for a Stagg 14-inch SH Regular \
Medium pair, SH-HM14R (timmermuziek.nl, method unstated: one source); the recorded pair is named only 'Stagg 14-inch SH hihat', so \
the SH-HM14R is assumed; Stagg prints B20 (80 % copper, 20 % tin) and the weight class Medium for it, and no weight; the shapes \
stay declared: a uniform bell 55 mm in radius blended over 2 cm into a bow that thins from 1.15 times the edge thickness to it at \
the rim, 15 mm bow and 10 mm bell rises; the 500 Hz and 10 kHz T60s, 8 s and 1.5 s, stay declared; the rim contact keeps its \
law, opening and pedal: the face-to-face opening at the rim is unchanged, and inside the contact annulus the local gap follows \
the thicker shells";

/// Reference-cell normal contact estimate for bronze hi-hat rims, loaded from `salamander-kit.preset.tsv`.
pub static HIHAT_RIM_LAW: LazyLock<Law> = LazyLock::new(|| {
    let card = kit_card::shipped();
    Law::Power {
        k: card.hihat_rim_law_k,
        alpha: card.hihat_rim_law_alpha,
        mu: card.hihat_fitted_rim_mu_s_m,
    }
});

/// Hi-hat: opposing shells on one rod. `gap` is the undeformed face-to-face rim opening [m].
/// Bow clearance follows the supplied profiles; pedal loading deforms them from this geometry.
pub fn hihat(gap: f64, pedal_n: f64, hits: &[(f64, f64)]) -> Result<Piece, String> {
    hihat_scaled(gap, pedal_n, hits, 1.0)
}

/// The same physical hi-hat and rim loss on an explicitly coarsened grid.
pub fn hihat_scaled(gap: f64, pedal_n: f64, hits: &[(f64, f64)], scale: f64) -> Result<Piece, String> {
    // bronze rims pressed together: stiff and lightly damped so rim chatter radiates 4-16 kHz sizzle
    hihat_grid(gap, pedal_n, hits, *HIHAT_RIM_LAW, 0.8, scale)
}

/// The same with an explicit rim contact law and the inner edge of the contact annulus (fraction of the radius).
pub fn hihat_with(gap: f64, pedal_n: f64, hits: &[(f64, f64)], rim: Law, from: f64) -> Result<Piece, String> {
    hihat_grid(gap, pedal_n, hits, rim, from, 1.0)
}

/// The same with grid spacing multiplied by `scale`.
/// The reference-cell rim force law scales with area to preserve traction under refinement.
pub fn hihat_grid(gap: f64, pedal_n: f64, hits: &[(f64, f64)], rim: Law, from: f64, scale: f64) -> Result<Piece, String> {
    hihat_grid_mu(gap, pedal_n, hits, rim, from, scale, *BRONZE_RIM_FRICTION)
}

/// The same with an explicit rim friction coefficient (0: the rims press but do not rub).
pub fn hihat_grid_mu(gap: f64, pedal_n: f64, hits: &[(f64, f64)], rim: Law, from: f64, scale: f64, friction: f64) -> Result<Piece, String> {
    hihat_grid_mu_with_gas(gap, pedal_n, hits, rim, from, scale, friction, standard_gas())
}

/// Opposed plates, their shared contacts and microphones in the same gas state.
pub fn hihat_grid_mu_with_gas(gap: f64, pedal_n: f64, hits: &[(f64, f64)], rim: Law, from: f64, scale: f64, friction: f64, gas: GasState) -> Result<Piece, String> {
    build_hihat(gap, pedal_n, hits, rim, from, scale, friction, gas, None, &FITTED_CYMBAL_INTERFACE, None)
}

/// The kit's own hi-hat (contact annulus from 0.8 R, offline grid) with the rim law `rim` and the
/// stick, rim waviness and rim friction of `iface`. The card route passes DECLARED_HIHAT_RIM_LAW
/// and DECLARED_CYMBAL_INTERFACE.
pub fn hihat_with_interface(gap: f64, pedal_n: f64, hits: &[(f64, f64)], rim: Law, iface: &CymbalInterface) -> Result<Piece, String> {
    build_hihat(gap, pedal_n, hits, rim, 0.8, 1.0, iface.hat_rim_friction, standard_gas(), None, iface, None)
}

/// [`hihat_with_interface`] with the two shells given as (top, bottom) in place of
/// [`hihat_spec`], e.g. each with its T60 pair from print (`shell_loss`). The shells' geometry
/// places the rims and the clutch as before; everything else is built as there.
pub fn hihat_with_interface_and_specs(gap: f64, pedal_n: f64, hits: &[(f64, f64)], rim: Law, iface: &CymbalInterface, specs: (CymbalSpec, CymbalSpec)) -> Result<Piece, String> {
    build_hihat(gap, pedal_n, hits, rim, 0.8, 1.0, iface.hat_rim_friction, standard_gas(), None, iface, Some(specs))
}

#[test]
fn g3_lower_bearing_stays_centred_when_the_shell_extends_past_the_upper_rim() {
    let (mut top, mut bottom) = hihat_spec();
    top.grid *= 4.;
    bottom.grid *= 4.;
    bottom.radius *= 1.09;
    let ins = hihat_with_interface_and_specs(0.002, 0., &[], *HIHAT_RIM_LAW,
        &FITTED_CYMBAL_INTERFACE, (top, bottom)).unwrap().instrument;
    let lower = &ins.bodies[1];
    let cup: Vec<_> = ins.links.iter().filter(|l| l.a.0 == 1 && l.b.is_none())
        .map(|l| lower.xy[l.a.1]).collect();
    assert_eq!(cup.len(), 4);
    for [x, y] in cup {
        assert!((x.hypot(y) - lower.h).abs() < 1e-14);
    }
}

/// Material-resolved opposed shells and impactor. Selected material bending
/// loss replaces surface T60; rim contact, rim friction and support remain
/// explicitly separate input data.
pub fn hihat_grid_mu_with_materials(gap: f64, pedal_n: f64, hits: &[(f64, f64)], rim: Law, from: f64, scale: f64, friction: f64, gas: GasState, materials: &KitMaterials) -> Result<Piece, String> {
    build_hihat(gap, pedal_n, hits, rim, from, scale, friction, gas, Some(materials), &FITTED_CYMBAL_INTERFACE, None)
}

/// `specs`: the (top, bottom) shells, or `None` for [`hihat_spec`].
fn build_hihat(gap: f64, pedal_n: f64, hits: &[(f64, f64)], rim: Law, from: f64, scale: f64, friction: f64, gas: GasState, materials: Option<&KitMaterials>, iface: &CymbalInterface, specs: Option<(CymbalSpec, CymbalSpec)>) -> Result<Piece, String> {
    if !gap.is_finite() || gap < 0.0 {
        return Err(format!("hi-hat: rim opening must be finite and nonnegative, got {gap} m"));
    }
    let (mut ts, mut bs) = specs.unwrap_or_else(hihat_spec);
    let Law::Power { k, alpha, mu } = rim;
    let rim = Law::Power { k: k * scale * scale, alpha, mu };
    ts.grid *= scale;
    bs.grid *= scale;
    // Displacements remain upward; the bottom's bell and bow face away from the top.
    bs.bow_rise = -bs.bow_rise;
    bs.bell_rise = -bs.bell_rise;
    let mut ins = instrument(OUT_RATE, gas, materials)?;
    let primary = materials.map_or(ts.elastic, |m| m.surface_elastic(0));
    let secondary = materials.map_or(bs.elastic, |m| m.surface_elastic(1));
    let mut top = cymbal_shell(ts.name, &ts, false, primary, materials.and_then(KitMaterials::primary_bending_loss))?;
    top.origin = [0.0, 0.0, 0.0];
    let mut bot = cymbal_shell(bs.name, &bs, false, secondary, materials.and_then(KitMaterials::secondary_bending_loss))?;
    // Profiles describe midplanes, while the requested opening is between their faces.
    let rim_half_thickness = 0.5 * (bow_thickness(&ts, ts.radius) + bow_thickness(&bs, bs.radius));
    bot.origin = [0.0, 0.0, -rim_half_thickness - gap];
    let ti = ins.add(top);
    let bi = ins.add(bot);
    // the top hangs from the clutch on the pull rod; the bottom sits on the stand's felt cup
    let rod = ins.add(Body::point("rod", 0.3));
    ins.links.push(Link { a: (rod, 0), b: None, k: 2000.0, c: 20.0 });
    // Preserve the physical totals on both coarse and refined discretizations.
    let clutch = WASHER.nodes(&ins.bodies[ti], [0.;2])?;
    let cup = WASHER.nodes(&ins.bodies[bi], [0.;2])?;
    // Two felt bearings at the estimated mid-radius of the physical annulus.
    // Samejima (2021), doi:10.1250/ast.42.314, measured line stiffness
    // 1.65e5 N/m/m on a crash washer, NOT on this hi-hat. Its transfer here is
    // an estimate, not a fit: each ring gives K_theta = integral(K_line*x^2 ds)
    // = pi*K_line*r^3. Angular damping is unmeasured and remains zero.
    // Keep the existing axial clutch grip, but do not let coarse grid lever
    // arms silently turn it into an increasingly rigid rotational clamp.
    let angular_k = 2.0 * WASHER.tilt_stiffness(1.65e5);
    let felt_area = WASHER.area_m2();
    let (clutch_axial, cup_axial) = match iface.hat_felts {
        // The angle is all of a felt's loss: no dashpot beside it.
        Some(felts) => ([felts.clutch_n_m, 0.0], [felts.cup_n_m, 0.0]),
        None => ([8.0e6, 80.0], [9.0e7 * felt_area, 2.7e3 * felt_area]),
    };
    let first_felt = ins.links.len();
    ins.links.extend(Link::affine_mount(ti,&ins.bodies[ti],&clutch,Some((rod,0)),
        clutch_axial,[angular_k,0.0,angular_k],[0.0;3])?);
    // The lower cup has one effective felt bearing, using the same declared
    // line-stiffness estimate. Integrate its axial foundation over the physical
    // annulus, independent of how many grid nodes represent that annulus.
    ins.links.extend(Link::affine_mount(bi,&ins.bodies[bi],&cup,None,
        cup_axial,
        [0.5*angular_k,0.0,0.5*angular_k],[0.0;3])?);
    let felt_note = match iface.hat_felts {
        None => None,
        Some(HatFelts { cup_n_m, clutch_n_m, loss_tangent }) => {
            let loss = LossAngle { tangent: loss_tangent, stated_at_hz: FELT_STATED_AT_HZ, band_hz: FELT_BAND_HZ };
            let miss = ins.lose_by_an_angle(first_felt..ins.links.len(), loss)?;
            Some(format!("the hi-hat's felts: {cup_n_m:.3e} N/m under the lower shell and {clutch_n_m:.3e} N/m about the upper one at {FELT_STATED_AT_HZ} Hz, loss tangent {loss_tangent} from {} to {} Hz (kept within {:.1} % of the law)", FELT_BAND_HZ.0, FELT_BAND_HZ.1, 100.0 * miss))
        }
    };
    // rim contact between the shells: matching nodes in the outer 20 % of the radius, with the
    // interface's 2-lobe rim waviness (the presets' ~0.15 mm rests the pedal on high spots)
    // Where the edges themselves meet, the last pitch of nodes inside them is theirs.
    let edge = if iface.hat_rim_places == 0 { f64::INFINITY } else { ts.radius - ts.grid };
    let mut pairs = ins.attach_face_contacts(bi, ti, |[x, y]| {
        let r = (x * x + y * y).sqrt();
        if r < from * ts.radius || r > edge {
            return None;
        }
        let cos2 = if r > 0.0 { (x * x - y * y) / (r * r) } else { 1.0 };
        Some(FacePatch {
            lower_thickness_m: bow_thickness(&bs, r),
            upper_thickness_m: bow_thickness(&ts, r),
            clearance_offset_m: iface.hat_rim_waviness_m * (1.0 - cos2),
            normal: rim,
            friction,
        })
    })?.len();
    if iface.hat_rim_places > 0 {
        // The declared stiffness is that of one cell of the reference grid: here each place has its share of the length.
        let arc = std::f64::consts::TAU * ts.radius / iface.hat_rim_places as f64;
        let edge_law = Law::Power { k: k * arc / RIM_LAW_CELL_M, alpha, mu };
        pairs += ins.attach_line_contacts(bi, ti, &crate::places_round(ts.radius, iface.hat_rim_places), |[x, y]| FacePatch {
            lower_thickness_m: bow_thickness(&bs, bs.radius),
            upper_thickness_m: bow_thickness(&ts, ts.radius),
            clearance_offset_m: gap + iface.hat_rim_waviness_m * (1.0 - (x * x - y * y) / (x * x + y * y)),
            normal: edge_law,
            friction,
        })?.len();
    }
    // the pedal pulls the hanging top shell ~1 cm down onto the bottom; let the suspension settle
    let settle = if pedal_n != 0.0 { 0.5 } else { 0.0 };
    if pedal_n != 0.0 {
        ins.drives.push(Drive { body: rod, node: 0, knots: vec![(0.0, 0.0), (0.12, -pedal_n), (1e9, -pedal_n)] });
    }
    let st = ins.add(Body::point("stick", materials.map_or(*STICK_TIP_KG, KitMaterials::striker_mass_kg)));
    for &(t, v) in hits {
        let fp = ins.bodies[ti].footprint(0.85 * ts.radius, 0.0, 0.0);
        let tip = iface.hat_stick_tip_m;
        let law = materials.map_or_else(|| sphere_law(tip, kit_card::shipped().preset_hickory, (primary.0, primary.1), iface.stick_loss_s_m), KitMaterials::impact_law);
        let mut con = Contact::new(fp.into_iter().map(|(n_, w)| (ti, n_, w)).collect(), vec![(st, 0, 1.0)], 0.0, law);
        con.active = false;
        ins.contacts.push(con);
        ins.strikes.push(Strike { time: t + settle, striker: st, contact: ins.contacts.len() - 1, speed: v, clear: 2e-4, done: false });
    }
    let mut mic = Mic::new([0.3, 0.2, 1.0]);
    mic.unbaffled = Some(ts.radius);
    ins.mics.push(mic);
    let os = pick_oversample(&mut ins, 0.6)?;
    let mut notes = vec![format!("hi-hat: {} + {} nodes, {pairs} rim contact pairs (friction {friction}), rim opening {:.2} mm, pedal {pedal_n} N, internal {} kHz", ins.bodies[ti].n, ins.bodies[bi].n, gap * 1e3, OUT_RATE * os as f64 / 1000.0),
                     iface.hat_receipt.into()];
    notes.extend(felt_note);
    // a shell's receipt joins the notes, once when both shells carry the same one (hihat_spec's carry none)
    for p in [ts.provenance, bs.provenance].into_iter().flatten() {
        if !notes.iter().any(|n| n == p) {
            notes.push(p.to_string());
        }
    }
    Ok(Piece { instrument: ins, oversample: os, settle, notes })
}

/// Hear a drum piece's overhead as one closed body on its floor (pexfp.378), from a table baked by
/// fs-bem's `examples/drum_observer.rs` for this drum: refused unless the table's radius, depth and
/// microphone are the spec's bit for bit and `Instrument::attach_closed_body` admits it (clock, gas,
/// floor, head placement). The baffled microphone's batter-only receipt no longer holds; the table's
/// route receipt replaces it.
pub fn attach_closed_body(p: &mut Piece, spec: &DrumSpec, text: &str) -> Result<(), String> {
    let table = crate::closed_body::ClosedBodyTable::parse(text)?;
    if table.radius.to_bits() != spec.radius.to_bits() || table.depth.to_bits() != spec.depth.to_bits() || table.mic != spec.mic {
        return Err(format!(
            "closed-body table {} was baked for radius {} m, depth {} m, microphone {:?}; {} is {} m, {} m, {:?}",
            table.piece, table.radius, table.depth, table.mic, spec.name, spec.radius, spec.depth, spec.mic
        ));
    }
    if p.instrument.mics.len() != 1 {
        return Err(format!("closed-body table {}: a drum piece has one microphone, this one has {}", table.piece, p.instrument.mics.len()));
    }
    let find = |head: &str| p.instrument.bodies.iter().position(|b| b.name == format!("{} {head}", spec.name));
    let (Some(batter), Some(resonant)) = (find("batter"), find("resonant")) else {
        return Err(format!("closed-body table {}: {} has no batter and resonant head bodies", table.piece, spec.name));
    };
    let receipt = p.instrument.attach_closed_body(0, &table, batter, resonant)?;
    p.notes.retain(|n| n != OVERHEAD_HEARS_BATTER_ONLY_RECEIPT);
    p.notes.push(receipt);
    Ok(())
}

/// Replace the kit builder's frozen vent radiation resistance with a causal
/// uniform-piston load. The port's exterior end correction is then represented
/// by that same response, so it is removed from the lumped inertance.
/// Attach before stepping, on the final integration clock. Any additional
/// declared neck resistance must be assigned after this replacement.
pub fn attach_baffled_vent_radiation(piece: &mut Piece) -> Result<String, String> {
    let ins = &mut piece.instrument;
    if ins.step_index != 0 {
        return Err("attach vent radiation before the first integration step".into());
    }
    let mut ports = vec![];
    for (index, cavity) in ins.cavities.iter().enumerate() {
        if let Some(port) = &cavity.port {
            let mut next = port.clone();
            next.enable_baffled_radiation(ins.gas.density, ins.gas.sound_speed, 1.0 / ins.rate)?;
            next.resistance = 0.0; // replaces this builder's resonance-pinned radiation
            ports.push((index, next));
        }
    }
    if ports.is_empty() {
        return Err("baffled vent radiation needs an existing cavity opening".into());
    }
    let count = ports.len();
    for (index, port) in ports {
        ins.cavities[index].port = Some(port);
    }
    Ok(format!("{count} vent(s): causal uniform-piston radiation in an infinite rigid baffle; replaces resonance-pinned resistance and exterior end correction. Positive finite-memory kernel on the {} Hz clock; stored exterior energy and emitted energy are separate. Time refinement still required; no shell diffraction or mutual exterior load. The receiver integrates the same uniform circular aperture in this medium", ins.rate))
}

/// Opt-in (ALL-IN, MB 14741): the drum's enclosed air as the rigid cylinder's acoustic modes below `f_max`
/// (`cylinder_air_modes`), beside the lumped cavity, coupling both heads (`AirModes`). Values: the gas record's
/// density and sound speed and the drum's radius and depth; `f_max` is a declared truncation. The shell is
/// rigid and the air lossless here. Attach each drum's pressure basis once, before the first integration
/// step, whether its cavity is sealed or vented. Returns the receipt line.
pub fn attach_cavity_modes(p: &mut Piece, spec: &DrumSpec, f_max: f64) -> Result<String, String> {
    attach_cavity_modes_with(p, spec, f_max, false)
}

/// `attach_cavity_modes`, and with `wall_loss` (opt-in, MB 15788) each mode also carries the viscothermal
/// boundary-layer loss on shell and heads (`cylinder_mode_wall_sigma_parts`), stepped as Pierce's two layers
/// with their half-order law (`AirLayers`): the viscous layer on the air's kinetic energy, the thermal layer on
/// its potential energy, each loss growing as `sqrt(omega)`. This replaces two earlier forms:
/// - Form B (79988cd3e), a dashpot on the stretch. Below the air modes it charged only about
///   `sigma (omega / omega_m)^4` of the air's kinetic share, a lower bound; above them it overcharged the loss by
///   about `sigma (omega / omega_m)^2` of the air spring's share.
/// - The form landed in 9d3b26242, which damped the air coordinate's own velocity and overcharged it below them.
///
/// The heads count as rigid walls at ambient temperature. Pierce's criteria (10-4.4a, b) hold for the film:
/// its thermal effusivity is about 10^4 times the air's, and a 0.19 mm film is about 10^3 times
/// (10-4.4b)'s bound at 600 Hz. The layers' share of the heads' own motion is not modelled.
///
/// Without `wall_loss` the result is
/// `attach_cavity_modes`'s, bit for bit.
pub fn attach_cavity_modes_with(p: &mut Piece, spec: &DrumSpec, f_max: f64, wall_loss: bool) -> Result<String, String> {
    let find = |head: &str| p.instrument.bodies.iter().position(|b| b.name == format!("{} {head}", spec.name));
    let (Some(batter), Some(resonant)) = (find("batter"), find("resonant")) else {
        return Err(format!("cavity modes: {} has no batter and resonant head bodies", spec.name));
    };
    let index = p.instrument.cavities.iter().position(|cavity| {
        cavity.heads.len() == 2 && cavity.heads.contains(&batter) && cavity.heads.contains(&resonant)
    }).ok_or("cavity modes: missing enclosed air between the two heads")?;
    let (rho, c) = (p.instrument.gas.density, p.instrument.gas.sound_speed);
    let (a, l) = (spec.radius, spec.depth);
    let (slot, modes) = cylinder::Cylinder { radius: a, depth: l }
        .attach(&mut p.instrument, index, f_max, wall_loss)?;
    let air = &p.instrument.air_modes[slot];
    let (nm, ns) = (modes.len(), air.q.len());
    let gas = &p.instrument.gas;
    let sigma = &air.sigma;
    let loss = if let Some(layers) = &air.layers {
        let q = |i: usize| modes[i].omega / (2.0 * sigma[i]);
        let (lo, hi) = (0..nm).fold((0, 0), |(lo, hi), i| (if q(i) < q(lo) { i } else { lo }, if q(i) > q(hi) { i } else { hi }));
        let band: Vec<usize> = (0..nm).filter(|&i| (2000.0..=8000.0).contains(&(modes[i].omega / (2.0 * PI)))).collect();
        let t60 = |i: usize| 3.0 * std::f64::consts::LN_10 / sigma[i];
        let (t_lo, t_hi) = band.iter().fold((f64::INFINITY, 0.0f64), |(x, y), &i| (x.min(t60(i)), y.max(t60(i))));
        let name = |i: usize| format!("({},{},{}) {:.0} Hz", modes[i].m, modes[i].n, modes[i].p, modes[i].omega / (2.0 * PI));
        let share = |i: usize| layers.sigma_viscous[i] / (layers.sigma_viscous[i] + layers.sigma_thermal[i]);
        let (v_lo, v_hi) = (0..nm).fold((1.0f64, 0.0f64), |(x, y), i| (x.min(share(i)), y.max(share(i))));
        format!(
            "shell rigid; viscothermal wall loss (opt-in, MB 15788): Pierce's boundary-layer loss (Acoustics 1981, Eq. (10-4.16)) on the shell and both heads as rigid walls at ambient temperature, from the gas record (mu {:.4e} Pa s, kappa {:.4e} W/(m K), c_p {:.1} J/(kg K), gamma {:.4}): Q {:.0} at {} to {:.0} at {}, T60 {t_lo:.2}-{t_hi:.2} s for the {} modes at 2-8 kHz. Each mode carries Pierce's two layers with their half-order law (sec. 10-4): the viscous layer on the air's kinetic energy, the thermal layer on its potential energy, each loss growing as sqrt(f) away from the mode's own frequency (viscous share {:.0}-{:.0} %). The half-order operators are {} poles fitted over {:.0}-{:.0} Hz on this clock, within {:.1e} (viscous) and {:.1e} (thermal) of the law; the thermal layer softens the air springs at rest by at most {:.2} %. The same passive poles fit the reactive quadrature over the modes' {:.0}-{:.0} Hz range, with relative fit errors {:.1e} (viscous) and {:.1e} (thermal) before exact per-mode loss normalization. The continuum first-order frequency shift is -sigma / (2 pi) Hz; these numerical fit residuals are not coupled-pole error bounds. No loss inside the air, none from the heads' own motion in the layers, and no coupling between modes through the layers. This replaces form B (79988cd3e), a dashpot on the stretch that was a lower bound below the air modes and overcharged the loss above them, and 9d3b26242's form, which overcharged it below them",
            gas.dynamic_viscosity, gas.thermal_conductivity, gas.specific_heat_cp, gas.gamma, q(lo), name(lo), q(hi), name(hi), band.len(),
            100.0 * v_lo, 100.0 * v_hi, layers.xi.len(), layers.band.0, layers.band.1, layers.fit_error.0, layers.fit_error.1, 100.0 * layers.softening,
            layers.resonance_band.0, layers.resonance_band.1, layers.reactance_fit_error.0, layers.reactance_fit_error.1
        )
    } else {
        "shell rigid, air lossless (no boundary-layer loss: a lower bound)".to_string()
    };
    let first: Vec<String> = modes.iter().filter(|md| !md.sine).take(10)
        .map(|md| format!("({},{},{}) {:.0} Hz", md.m, md.n, md.p, md.omega / (2.0 * PI))).collect();
    Ok(format!(
        "cavity modes (opt-in, ALL-IN): the enclosed air as {nm} acoustic modes on {ns} head shapes of a rigid closed-cylinder basis (radius {a} m, depth {l} m; gas rho {rho:.4} kg/m^3, c {c:.2} m/s) from {:.0} to {:.0} Hz (declared truncation {f_max} Hz), coupling both heads and any lumped vent through its aperture-mean pressure beside the lumped (0,0,0) term; the modes replace a vent's interior end correction, and unresolved near-aperture inertia requires cutoff convergence; first: {}; {loss}",
        modes[0].omega / (2.0 * PI), modes[nm - 1].omega / (2.0 * PI), first.join(", ")
    ))
}

/// The declared reference impact speed of the wire's read, loaded from `salamander-kit.preset.tsv`.
pub static WIRE_LOSS_REFERENCE_SPEED_M_S: LazyLock<f64> =
    LazyLock::new(|| kit_card::shipped().wire_loss_reference_speed_m_s);

/// The viscoelastic Hertz retardation time A of one coil turn on the film (.372, MB 14513): the contact's
/// loss tangent (the film card's, times the film's share of the contact compliance) read at the half-period
/// frequency of the elastic Hertz contact of one turn of mass `m_turn` [kg] and stiffness `k_turn`
/// [N/m^1.5] on a rigid film at `v_ref`: t_c = 2.9432 xi0 / v, xi0 = (5 m v^2 / 4K)^(2/5), f = 1 / 2 t_c;
/// A = tan_delta / (2 pi f). Returns (f_ref [Hz], A [s]).
pub fn wire_retardation(m_turn: f64, k_turn: f64, v_ref: f64, tan_delta_contact: f64) -> (f64, f64) {
    let duration = crate::hertz::sphere::duration_s(m_turn, k_turn, v_ref);
    crate::hertz::sphere::loss_reference(duration, tan_delta_contact)
}

/// Measured modal damping of a snare drum's batter head, as a fraction of critical, by mode
/// shape `(m, n, zeta)`, loaded from `salamander-kit.preset.tsv` (Skrodzka, Hojan and Proksza,
/// Archives of Acoustics 31(3) 289-297, 2006, Table 1, p. 292).
pub static SKRODZKA_2006_TABLE_1: LazyLock<[(usize, usize, f64); 6]> =
    LazyLock::new(|| kit_card::shipped().skrodzka_2006_table_1);

/// Opt-in (MB 7247): SKRODZKA_2006_TABLE_1 on a drum's batter head
/// (`Body::attach_shape_damping`), another drum's measured ratios mapped by shape, not by
/// frequency. It is an upper bound: the printed ratios already contain the two-head coupling and
/// radiation this model also carries, and the row adds on top of them. The kit binary offers it
/// on the snare without wires only. Returns the receipt line.
pub fn attach_skrodzka_2006_batter_damping(p: &mut Piece, spec: &DrumSpec) -> Result<String, String> {
    let name = format!("{} batter", spec.name);
    let body = p.instrument.bodies.iter_mut().find(|b| b.name == name)
        .ok_or_else(|| format!("batter shape damping: no body named {name:?}"))?;
    let lines = body.attach_shape_damping(spec.radius, &*SKRODZKA_2006_TABLE_1,
        "Skrodzka, Hojan and Proksza 2006, Archives of Acoustics 31(3), Table 1: a 36 cm steel snare drum, Powerstroke 3 heads both sides, snare state unprinted")?;
    Ok(format!(
        "{}; {}; an UPPER BOUND: the printed ratios, the (0,1)'s 5.07 % above all, already contain the two-head coupling and radiation this model also carries, and this row adds on top of them; the printed (3,2) at 616 Hz lies below the (3,1) at 734 Hz, the reverse of a membrane's order, and is kept as printed, by shape",
        lines[0], lines[1]
    ))
}

/// Opt-in (ALL-IN, MB 14741; .372 rulings 14513): the snare wires' contacts take the viscoelastic Hertz
/// loss (`Contact::retardation_s`) instead of the declared Hunt-Crossley 2 s/m. A comes from the cards
/// (`wire_retardation`): the coil's turn mass and Hertz stiffness, the film card's loss tangent at its
/// band's upper edge (the read lies above it, ruling (b)), the film's share of the contact compliance.
/// One retardation time for shear and bulk is an assumption (with a lossless bulk, Brilliantov's Eq. 4 gives
/// 0.19 tau_E and the E* correspondence 0.89 tau_E). Returns the receipt line.
pub fn attach_viscoelastic_wires(p: &mut Piece, spec: &DrumSpec) -> Result<String, String> {
    let wr = spec.wires.ok_or_else(|| format!("viscoelastic wire contact: {} has no wires", spec.name))?;
    let m = p.instrument.materials.clone().ok_or("viscoelastic wire contact: the drum was built without card materials")?;
    if m.thin_solid().is_some() { return Err("viscoelastic wire contact: it reads the cards' steel and film, and this drum's are drawn from another solid".into()); }
    let steel = m.snare_wire().ok_or("viscoelastic wire contact: no sourced snare wire is bound (fitted strings)")?;
    let gas = p.instrument.gas.clone();
    let coil = crate::coil::CoilWire::new(&wr.coil, steel, &gas)?;
    let film = (m.secondary().young_modulus_pa(), m.secondary().poisson_ratio());
    let card = card_drum(spec)?;
    let wires = card.wires.ok_or("viscoelastic wire contact: the card drum has no wires")?;
    let (law, _) = crate::coil::turn_contact(&wr.coil, steel.contact_solid(), film, spec.reso.thickness, wr.coil.pitch_m, wires.preload_per_m, 0.0)?;
    let Law::Power { k: k_turn, .. } = law;
    let m_turn = coil.mass_per_m() * wr.coil.pitch_m;
    let (_, band_hi) = m.film_band_hz(1)?;
    let tan_film = m.film_tan_delta(1, band_hi)?.ok_or("viscoelastic wire contact: no film loss tangent at the band edge")?;
    let nu_s = crate::coil::STEEL_POISSON_RATIO_ASSUMED;
    let c_steel = crate::hertz::sphere::compliance(steel.young_modulus_pa(), nu_s);
    let c_film = crate::hertz::sphere::compliance(film.0, film.1);
    let share = c_film / (c_steel + c_film);
    let tan_contact = share * tan_film;
    let v_ref = *WIRE_LOSS_REFERENCE_SPEED_M_S;
    let (f_ref, a) = wire_retardation(m_turn, k_turn, v_ref, tan_contact);
    let wire_bodies: Vec<usize> = p.instrument.bodies.iter().enumerate().filter(|(_, b)| b.name.starts_with("wire ")).map(|(i, _)| i).collect();
    let sites: Vec<usize> = p.instrument.contacts.iter().enumerate()
        .filter(|(_, c)| c.b.iter().any(|&(b, _, _)| wire_bodies.contains(&b)))
        .map(|(i, _)| i).collect();
    let count = sites.len();
    if count == 0 {
        return Err("viscoelastic wire contact: no wire contacts".into());
    }
    p.instrument.set_hertz_retardation(&sites, a)
        .map_err(|e| format!("viscoelastic wire contact: {e}"))?;
    Ok(format!(
        "snare wire contact loss (opt-in, ALL-IN; .372 rulings 14513): viscoelastic Hertz F = K (d^1.5 + 1.5 A d^0.5 d') on all {count} wire contacts, replacing the declared Hunt-Crossley 2 s/m; A = {a:.4e} s = tan delta {tan_contact:.5} / (2 pi {f_ref:.1} Hz): the film card's {tan_film:.4} at its band edge {band_hi:.0} Hz (the read lies above the band) times the film's {share:.4} share of the contact compliance (steel E {:.4e} Pa, nu {nu_s} assumed; film E {:.4e} Pa, nu {}), read at the half-period of one turn ({m_turn:.4e} kg, K {k_turn:.4e} N/m^1.5) on a rigid film at the declared v_ref {v_ref} m/s (the log-centre of 0.01-1 m/s; a decade in v_ref moves A by 1.58x); one retardation time for shear and bulk is an assumption (lossless bulk: Brilliantov Eq. 4 gives 0.19 tau_E, the E* correspondence 0.89 tau_E); the model's contacts (a turn against one free head node) last about half as long, so they carry about twice the loss a read at their own duration would give",
        steel.young_modulus_pa(), film.0, film.1
    ))
}

// Even mono float32 data has to fit the 32-bit RIFF length after the header.
const MAX_WAV_SAMPLES: usize = (u32::MAX as usize - 36) / 4;

fn checked_duration(seconds: f64) -> Result<f64, String> {
    if !seconds.is_finite() || seconds <= 0.0 {
        return Err("seconds must be finite and positive".into());
    }
    if seconds * OUT_RATE > MAX_WAV_SAMPLES as f64 {
        return Err("duration exceeds the float32 WAV size limit".into());
    }
    Ok(seconds)
}

/// Parse the output duration in seconds before building an offline kit.
pub fn parse_duration(text: &str) -> Result<f64, String> {
    checked_duration(text.parse().map_err(|_| "expected seconds")?)
}

/// Admit a complete `time_s,speed_m_s` score. Both the CPU and the device
/// cursor must see every stroke in the order in which it was written.
pub fn parse_score(text: &str, seconds: f64) -> Result<Vec<(f64, f64)>, String> {
    checked_duration(seconds)?;
    let mut hits = Vec::new();
    let mut first = true;
    for (line, row) in text.lines().enumerate() {
        if row.trim().is_empty() {
            continue;
        }
        let error = || {
            format!(
                "hits line {}: expected time_s,speed_m_s with strictly increasing times in [0, {seconds}) and finite positive speeds",
                line + 1
            )
        };
        let (time, speed) = row.split_once(',').ok_or_else(error)?;
        let (time, speed) = (time.trim(), speed.trim());
        let header = first && time == "time_s" && speed == "speed_m_s";
        first = false;
        if header {
            continue;
        }
        let t = time.parse::<f64>().map_err(|_| error())?;
        let v = speed.parse::<f64>().map_err(|_| error())?;
        if !(0.0..seconds).contains(&t)
            || !v.is_finite()
            || v <= 0.0
            || hits.last().is_some_and(|&(previous, _)| t <= previous)
        {
            return Err(error());
        }
        hits.push((t, v));
    }
    if hits.is_empty() {
        return Err("hits must contain at least one stroke".into());
    }
    Ok(hits)
}

/// Check the rendered channels before opening a WAV and return peak pressure [Pa].
pub fn validate_pcm(channels: &[Vec<f64>]) -> Result<f64, String> {
    let frames = channels.first().map_or(0, Vec::len);
    if frames == 0 || channels.iter().any(|c| c.len() != frames) {
        return Err("expected nonempty, equal-length pressure channels".into());
    }
    if channels.len() > u16::MAX as usize / 4 || frames > MAX_WAV_SAMPLES / channels.len() {
        return Err("pressure channels exceed the float32 WAV size limit".into());
    }
    let mut peak = 0.0_f64;
    for (channel, samples) in channels.iter().enumerate() {
        for (frame, &sample) in samples.iter().enumerate() {
            // f64::max ignores NaN, and a finite f64 can overflow in the WAV.
            if !(sample as f32).is_finite() {
                return Err(format!(
                    "invalid float32 output at channel {channel}, frame {frame}"
                ));
            }
            peak = peak.max(sample.abs());
        }
    }
    Ok(peak)
}

#[cfg(test)]
mod score_tests {
    use super::*;

    #[test]
    fn g0_score_retains_every_stroke_with_or_without_a_header() {
        for score in [
            "0,2.5\n0.075,1.25\n0.2,4.5",
            "\n time_s, speed_m_s \r\n0,2.5\n\n0.075,1.25\n0.2,4.5\n",
        ] {
            assert_eq!(
                parse_score(score, 0.3).unwrap(),
                [(0.0, 2.5), (0.075, 1.25), (0.2, 4.5)]
            );
        }
    }

    #[test]
    fn g0_invalid_strokes_refuse_the_whole_score_at_the_source_line() {
        for invalid in [
            "typo,4",
            "0.1",
            "0.1,2,extra",
            "0.1,-2",
            "0.1,0",
            "0.1,NaN",
            "0.1,inf",
            "NaN,2",
            "inf,2",
            "-0.1,2",
            "0,2",
            "0.005,2",
            "1,2",
            "time_s,speed_m_s",
        ] {
            let error =
                parse_score(&format!("time_s,speed_m_s\n0.005,2\n{invalid}"), 1.0).unwrap_err();
            assert!(error.contains("line 3"), "{invalid}: {error}");
        }
        for empty in ["", "\n", "time_s,speed_m_s\n"] {
            assert!(
                parse_score(empty, 1.0)
                    .unwrap_err()
                    .contains("at least one stroke")
            );
        }
    }

    #[test]
    fn g0_duration_must_fit_a_finite_render() {
        assert_eq!(parse_duration("0.3").unwrap(), 0.3);
        for invalid in ["0", "-1", "NaN", "inf", "seconds", "1e300"] {
            assert!(parse_duration(invalid).is_err(), "{invalid}");
        }
        for seconds in [0.0, -1.0, f64::NAN, f64::INFINITY, f64::MAX] {
            assert!(parse_score("0.005,2", seconds).is_err());
        }
    }

    #[test]
    fn g0_pcm_checks_every_sample_before_writing() {
        assert_eq!(
            validate_pcm(&[vec![0.0, -1.0, f32::MAX as f64]]).unwrap(),
            f32::MAX as f64
        );
        for invalid in [
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::MAX,
            -f64::MAX,
        ] {
            let error = validate_pcm(&[vec![0.0, 1.0], vec![-0.5, invalid]]).unwrap_err();
            assert!(error.contains("channel 1, frame 1"));
        }
        assert!(validate_pcm(&[]).is_err());
        assert!(validate_pcm(&[vec![]]).is_err());
        assert!(validate_pcm(&[vec![1.0], vec![1.0, 2.0]]).is_err());
    }
}

/// Run a piece for `seconds` of output after its settling time; returns 48 kHz pressure [Pa].
pub fn render(p: &mut Piece, seconds: f64, mut progress: impl FnMut(f64)) -> Vec<Vec<f64>> {
    let ins = &mut p.instrument;
    let nm = ins.mics.len();
    let total = ((seconds + p.settle) * ins.rate).round() as usize;
    let skip = (p.settle * ins.rate).round() as usize;
    // Keep the FIR's left support across the settling boundary. No additional
    // physical steps or output latency are introduced.
    let retained_from = skip.saturating_sub(DECIMATION_RADIUS_FRAMES * p.oversample);
    // A closed-body observer (pexfp.378) delays its microphone by its latency: run that many more
    // steps and keep each channel's own window, so every channel stays on the physical clock.
    // Without one every latency is 0 and this is the plain loop.
    let latency: Vec<usize> = ins.mics.iter().map(Mic::output_latency).collect();
    let extra = latency.iter().copied().max().unwrap_or(0);
    let mut raw = vec![Vec::with_capacity(total - retained_from); nm];
    let mut buf = vec![0.0; nm];
    for s in 0..total + extra {
        ins.step(&mut buf);
        for ((c, v), &l) in raw.iter_mut().zip(&buf).zip(&latency) {
            if s >= retained_from + l && s < total + l {
                c.push(*v);
            }
        }
        if s % 4800 == 0 {
            progress(s as f64 / total as f64);
        }
    }
    raw.iter().map(|c| decimate_from(c, p.oversample, skip - retained_from)).collect()
}

#[cfg(test)]
mod settling_render_tests {
    use super::*;

    #[test]
    fn output_is_a_crop_of_the_continuously_filtered_physical_trajectory() {
        let mut p = hihat_scaled(0.002, 0.0, &[(0.0, 2.5)], 8.0).unwrap();
        // The small test mesh normally needs no oversampling. Refine its
        // clock before the first step so this test actually exercises the FIR.
        p.oversample *= 2;
        p.instrument.rate = OUT_RATE * p.oversample as f64;
        let skip_frames = 1024;
        p.settle = skip_frames as f64 / OUT_RATE;
        let seconds = 512.0 / OUT_RATE;
        let mut control = p.instrument.clone();
        let total = ((seconds + p.settle) * control.rate).round() as usize;
        let mut raw = vec![Vec::new(); control.mics.len()];
        let mut buf = vec![0.0; raw.len()];
        for _ in 0..total {
            control.step(&mut buf);
            for (channel, value) in raw.iter_mut().zip(&buf) { channel.push(*value); }
        }
        let actual = render(&mut p, seconds, |_| {});
        assert_eq!(p.instrument.step_index, control.step_index);
        assert!(actual[0][..16].iter().any(|x| x.abs() > 1e-12));
        for (channel, output) in raw.iter().zip(&actual) {
            let continuous = decimate(channel, p.oversample);
            let skip = skip_frames * p.oversample;
            assert!(channel[skip - 16 * p.oversample..skip].iter().any(|x| x.abs() > 1e-12));
            assert_ne!(decimate(&channel[skip..], p.oversample), continuous[skip_frames..]);
            assert_eq!(output, &continuous[skip_frames..]);
        }
    }

    /// Wires at rest on a head at rest make no sound until the stick lands. The bound comes from the
    /// card, not from a render. A load F on a film of areal mass sigma gives it a volume acceleration
    /// of at most F / sigma. That reaches a microphone at r as at most rho F / (2 pi r sigma), and the
    /// floor's image can double it. Coming on as a raised cosine over T, the load leaves a mode of
    /// frequency f at most 1 / ((2 f T)^2 - 1) of that, a share that only falls with f, so the
    /// assembly's slowest motion, the wire's own fundamental, is the worst case.
    #[test]
    fn a_snare_under_its_wire_load_is_quiet_before_the_strike() {
        let mut spec = card_drum(&snare()).unwrap();
        spec.grid *= 6.0;
        let wires = spec.wires.unwrap();
        let mut p = drum(&spec, &[]).unwrap();
        let load: f64 = p.instrument.bodies.iter().flat_map(|b| &b.bias).map(|b| b.abs()).sum();
        let sigma = kit_card::shipped().mylar.2 * spec.reso.thickness;
        let r = spec.mic.iter().map(|x| x * x).sum::<f64>().sqrt();
        let step_ring = p.instrument.gas().density * load / (PI * r * sigma);
        let slowest = (wires.tension / wires.mass_per_m).sqrt() / (2.0 * wires.length);
        let bound = step_ring / ((2.0 * slowest * p.settle).powi(2) - 1.0);
        let output = render(&mut p, 0.02, |_| {});
        let loudest = output[0].iter().fold(0.0_f64, |m, x| m.max(x.abs()));
        eprintln!("{loudest:.3e} Pa before any strike, bound {bound:.3e} Pa");
        assert!(loudest <= bound, "{loudest} Pa before any strike, against {bound} Pa");
    }

    /// The browser kit plays clones, so the ramp's clock travels with the state: a clone taken while
    /// the load comes on finishes it, and both end on exactly the full load.
    #[test]
    fn a_clone_taken_while_the_load_comes_on_finishes_it() {
        let mut spec = snare();
        spec.grid *= 8.0;
        let p = drum(&spec, &[]).unwrap();
        let steps = (p.settle * p.instrument.rate).round() as usize;
        let full: Vec<Vec<f64>> = p.instrument.bodies.iter().map(|b| b.bias.clone()).collect();
        let mut original = p.instrument;
        let mut out = vec![0.0; original.mics.len()];
        for _ in 0..steps / 2 {
            original.step(&mut out);
        }
        assert!(original.load_is_coming_on());
        let mut clone = original.clone();
        for _ in steps / 2..=steps {
            original.step(&mut out);
            clone.step(&mut out);
        }
        assert!(!original.load_is_coming_on() && !clone.load_is_coming_on());
        for ((a, b), f) in original.bodies.iter().zip(&clone.bodies).zip(&full) {
            assert_eq!(&a.bias, f);
            assert_eq!(&b.bias, f);
            assert_eq!(a.w, b.w);
        }
    }
}

#[cfg(test)]
mod wire_alignment_tests {
    use super::*;

    #[test]
    fn coarse_rows_retain_every_declared_snare_strand() {
        let wires = Wires::estimated();
        // Independently counted from +/-2, +/-6, ..., +/-34 mm.
        assert_eq!(wires.rows(0.021), vec![(-2, 1), (-1, 5), (0, 6), (1, 5), (2, 1)]);
        assert_eq!(wires.rows(0.0245), vec![(-1, 6), (0, 6), (1, 6)]);
        let fine = wires.rows(0.0035);
        assert_eq!(fine.len(), 18);
        assert!(fine.iter().all(|&(_, count)| count == 1));
    }

    /// Twenty strands of which every other pulls a tenth more or less: each row carries the pull and the load of its
    /// own strands, added up by hand from their places, and mass, bending and contact as before. Shares of exactly
    /// one are no change at all.
    #[test]
    fn strands_of_unequal_pull_load_their_own_rows() {
        let shares: [f64; STRANDS] = std::array::from_fn(|i| if i % 2 == 0 { 1.1 } else { 0.9 });
        let build = |strand_pulls| {
            let mut spec = snare();
            spec.grid *= 6.0; // 21 mm: strands 4 mm apart lie on rows of 2, 5, 6, 5 and 2
            let mut wires = spec.wires.unwrap();
            wires.strands = STRANDS as i32;
            spec.wires = Some(wires);
            spec.strand_pulls = strand_pulls;
            (wires, spec.grid, drum(&spec, &[]).unwrap().instrument)
        };
        let ((wires, h, even), (_, _, ones), (_, _, uneven)) = (build(None), build(Some([1.0; STRANDS])), build(Some(shares)));
        let rows = |ins: &crate::Instrument| -> Vec<(String, f64, f64, f64)> {
            ins.bodies.iter().filter(|b| b.name.starts_with("wire ")).map(|b| (b.name.clone(), b.tension, b.bias[0], b.mass[0])).collect()
        };
        assert_eq!(rows(&even), rows(&ones));
        let close = |a: f64, b: f64| assert!((a - b).abs() < 1e-12 * b.abs(), "{a} != {b}");
        let mut pull = 0.0;
        for (even, uneven) in rows(&even).iter().zip(rows(&uneven)) {
            let row: i64 = uneven.0["wire ".len()..].parse().unwrap();
            let own: f64 = (0..STRANDS).filter(|&i| ((i as f64 - 9.5) * wires.spacing / h).round() as i64 == row).map(|i| shares[i]).sum();
            close(uneven.1, own * wires.tension / h);
            close(uneven.2, -own * wires.preload_per_m * h);
            assert_eq!(uneven.3, even.3);
            pull += own;
        }
        close(pull, 20.0);
        assert!(rows(&even).iter().zip(rows(&uneven)).any(|(a, b)| (a.1 - b.1).abs() > 0.01 * a.1), "no row differs");
        // Shares are of the mean pull: twenty that all say one and a half name another mean.
        let (mut spec, wires) = (snare(), snare().wires.unwrap());
        spec.wires = Some(Wires { strands: STRANDS as i32, ..wires });
        spec.strand_pulls = Some([1.5; STRANDS]);
        assert!(card_drum(&spec).is_err_and(|e| e.contains("their mean is 1")));
    }

    #[test]
    fn assembled_snare_rows_preserve_total_mass_preload_and_contact_strength() {
        for scale in [6.0, 7.0] {
            let mut spec = snare();
            spec.grid *= scale;
            let wires = spec.wires.unwrap();
            let piece = drum(&spec, &[]).unwrap();
            let ins = &piece.instrument;
            let bodies: Vec<(usize, &Body)> = ins.bodies.iter().enumerate()
                .filter(|(_, body)| body.name.starts_with("wire ")).collect();
            let copies = if scale == 6.0 { vec![1.0, 5.0, 6.0, 5.0, 1.0] } else { vec![6.0; 3] };
            assert_eq!(bodies.len(), copies.len());
            let close = |a: f64, b: f64| assert!((a - b).abs() < 2e-13 * b.abs().max(1e-20), "{a} != {b}");
            let (mut mass, mut preload) = (0.0, 0.0);
            for ((index, body), count) in bodies.iter().zip(copies) {
                for (&m, &f) in body.mass.iter().zip(&body.bias) {
                    close(m, count * wires.mass_per_m * spec.grid);
                    close(f, -count * wires.preload_per_m * spec.grid);
                    mass += m;
                    preload -= f;
                }
                close(body.tension, count * wires.tension / spec.grid);
                assert!(body.s0.iter().all(|&s| s == 6.907755 / wires.t60));
                let contacts: Vec<&Contact> = ins.contacts.iter()
                    .filter(|c| c.b.iter().any(|&(b, _, _)| b == *index)).collect();
                assert!(!contacts.is_empty());
                let Law::Power { k: stiffness, alpha: exponent, mu: loss } = wires.contact;
                for contact in contacts {
                    let Law::Power { k, alpha, mu } = contact.law;
                    close(k, count * stiffness);
                    assert_eq!((alpha, mu), (exponent, loss));
                }
            }
            let represented_length = wires.strands as f64 * bodies[0].1.n as f64 * spec.grid;
            close(mass, represented_length * wires.mass_per_m);
            close(preload, represented_length * wires.preload_per_m);
        }
    }

    #[test]
    fn every_wire_node_presses_the_head_node_under_it_whatever_the_grid() {
        // The 0.36 m wires span 17.1, 25.7 and 34.3 cells at 6, 4 and 3 times the kit's grid: the
        // rounded counts 17, 26 and 34 put the two even ones on half cells. The kit's own 3.5 mm
        // grid rounds to 103 nodes and keeps them.
        for (scale, nodes) in [(6.0, 17), (4.0, 25), (3.0, 35)] {
            let mut spec = snare();
            spec.grid *= scale;
            let piece = drum(&spec, &[]).unwrap();
            let bodies = &piece.instrument.bodies;
            let wires: Vec<usize> = (0..bodies.len()).filter(|&i| bodies[i].name.starts_with("wire ")).collect();
            assert!(!wires.is_empty());
            for &w in &wires {
                let wire = &bodies[w];
                let mut pressed = vec![];
                for c in piece.instrument.contacts.iter().filter(|c| c.b.iter().any(|&(b, _, _)| b == w)) {
                    let ((head, node, _), (_, k, _)) = (c.a[0], c.b[0]);
                    let (at, under) = (wire.xy[k], bodies[head].xy[node]);
                    assert!(
                        (at[0] - under[0]).abs() < 1e-9 * spec.grid && (at[1] - under[1]).abs() < 1e-9 * spec.grid,
                        "{} node {k} at {at:?} presses the head node at {under:?}",
                        wire.name
                    );
                    pressed.push(node);
                }
                let count = pressed.len();
                pressed.sort_unstable();
                pressed.dedup();
                assert_eq!(pressed.len(), count, "two nodes of {} press one head node", wire.name);
                assert!(2 * count > wire.n, "{} presses the head at {count} of {} nodes", wire.name, wire.n);
                assert_eq!(wire.n, nodes, "{} at {} mm", wire.name, 1e3 * spec.grid);
            }
        }
        let h = snare().grid;
        assert_eq!(2 * ((snare().wires.unwrap().length / h - 1.0) / 2.0).round() as usize + 1, 103);
    }
}

#[cfg(test)]
mod air_mode_tests {
    use super::*;
    use crate::radiation::bessel_j;

    #[test]
    fn vent_pressure_shapes_match_independent_aperture_quadrature() {
        // G1: integrate in coordinates centred on an off-axis opening. The
        // analytic path instead evaluates the cylinder mode at its centre.
        let (a, l, b) = (0.17, 0.15, 0.025);
        let port = Port::new(b, 0.0003, [0.035, -0.08, -l], -1.0);
        let modes = cylinder_air_modes(a, l, 343.0, 3500.0);
        let mut finite_aperture_effect = 0.0_f64;
        for mode in modes.iter().take(35) {
            let (nr, nt) = (80, 96);
            let mut mean = 0.0;
            for ir in 0..nr {
                let r = b * (ir as f64 + 0.5) / nr as f64;
                for it in 0..nt {
                    let angle = 2.0 * PI * (it as f64 + 0.5) / nt as f64;
                    let x = port.pos[0] + r * angle.cos();
                    let y = port.pos[1] + r * angle.sin();
                    let theta = y.atan2(x);
                    let angular = if mode.m == 0 { 1.0 }
                        else if mode.sine { (mode.m as f64 * theta).sin() }
                        else { (mode.m as f64 * theta).cos() };
                    let axial = if mode.p % 2 == 0 { 1.0 } else { -1.0 };
                    mean += r * bessel_j(mode.m, mode.alpha * x.hypot(y) / a) * angular * axial;
                }
            }
            mean *= 2.0 / (b * nr as f64 * nt as f64);
            let exact = cylinder_port_shape(mode, a, &port);
            assert!((mean - exact).abs() < 2e-5, "{mode:?}: quadrature {mean}, analytic {exact}");
            let tiny = Port::new(1e-9, 0.0003, port.pos, -1.0);
            finite_aperture_effect = finite_aperture_effect.max((exact - cylinder_port_shape(mode, a, &tiny)).abs());
            if mode.alpha == 0.0 {
                assert_eq!(exact, if mode.p % 2 == 0 { 1.0 } else { -1.0 });
            }
        }
        assert!(finite_aperture_effect > 0.01, "the fixture must distinguish a finite opening from a point");
    }

    #[test]
    fn cavity_modes_drive_the_vent_and_close_reciprocal_pressure_work() {
        // G0: one moving head, a vent, uniform compression, and two nonuniform
        // pressure modes. Initially only the air is displaced, so a port driven
        // by uniform pressure alone would have exactly zero first acceleration.
        let rate = 96_000.0;
        let dt = 1.0 / rate;
        for (resistance, coefficient, radiation) in [
            (0.0, 0.0, false), (1500.0, 0.0, false), (0.0, 1.7, false), (1500.0, 1.7, false),
            (0.0, 0.0, true), (1500.0, 0.0, true), (0.0, 1.7, true), (1500.0, 1.7, true),
        ] {
            let mut ins = Instrument::new(rate);
            let head = ins.add(Body::point("head", 0.02));
            ins.bodies[head].h = 0.03;
            let mut port = Port::new(0.025, 0.0003, [0.0, 0.0, -0.15], -1.0);
            port.resistance = resistance;
            port.set_flow_loss_coefficient(coefficient).unwrap();
            if radiation { port.enable_baffled_radiation(ins.gas.density, ins.gas.sound_speed, dt).unwrap(); }
            let inertance = ins.gas.density * port.length / port.area;
            ins.cavities.push(Cavity { heads: vec![head], volume: 0.02, port: Some(port) });
            let g = [0.0012, -0.0007];
            let gp = [0.7, -0.5];
            let kappa = [1e8, 3e8];
            let x0 = [2e-8, -1e-8];
            ins.air_modes.push(AirModes {
                kappa: kappa.to_vec(), wt2: vec![(2.0 * PI * 600.0).powi(2), (2.0 * PI * 1900.0).powi(2)],
                x: x0.to_vec(), xp: x0.to_vec(), shape: vec![0, 1],
                heads: vec![(head, g.to_vec(), vec![1.0; 2])], ports: vec![(0, gp.to_vec())],
                y: vec![0.0; 2], q: vec![0.0; 2], sigma: vec![], layers: None,
            });
            assert!(ins.stability().0 < 0.5);
            let energy = |ins: &Instrument| {
                let (b, air) = (&ins.bodies[head], &ins.air_modes[0]);
                let port = ins.cavities[0].port.as_ref().unwrap();
                let previous = port.x - dt * port.u;
                let volume = b.h * b.h * b.w[0] + port.x;
                let old_volume = b.h * b.h * b.wp[0] + previous;
                let mut e = 0.5 * b.mass[0] * ((b.w[0] - b.wp[0]) / dt).powi(2)
                    + 0.5 * inertance * port.u.powi(2)
                    + port.radiation_energy_j()
                    + 0.5 * ins.gas.density * ins.gas.sound_speed.powi(2) / 0.02 * volume * old_volume;
                for m in 0..2 {
                    let stretch = g[m] * b.w[0] + gp[m] * port.x - air.x[m];
                    let old_stretch = g[m] * b.wp[0] + gp[m] * previous - air.xp[m];
                    e += 0.5 * kappa[m] / air.wt2[m] * ((air.x[m] - air.xp[m]) / dt).powi(2)
                        + 0.5 * kappa[m] * stretch * old_stretch;
                }
                e
            };
            let e0 = energy(&ins);
            let (mut dissipated, mut previous_u, mut drift) = (0.0, 0.0, 0.0_f64);
            for step in 0..8000 {
                ins.step(&mut []);
                let port = ins.cavities[0].port.as_ref().unwrap();
                let mean_flow = 0.5 * (previous_u + port.u);
                let velocity = mean_flow / port.area;
                let loss_pressure = resistance * mean_flow + 0.5 * ins.gas.density * coefficient * velocity * velocity.abs();
                if step == 0 {
                    let pressure = (0..2).map(|m| gp[m] * kappa[m] * x0[m]).sum::<f64>();
                    if radiation {
                        assert!(port.du * pressure > 0.0);
                    } else {
                        assert!(((inertance * port.du + loss_pressure) / pressure - 1.0).abs() < 1e-14);
                    }
                }
                dissipated += dt * mean_flow * loss_pressure;
                previous_u = port.u;
                drift = drift.max((energy(&ins) + dissipated + port.radiated_j() - e0).abs() / e0);
                assert!((port.dissipated_j - dissipated).abs() < 1e-12 * e0);
            }
            assert!(drift < 2e-9, "R={resistance} K={coefficient} radiation={radiation}: relative pressure-work drift {drift}");
            if resistance > 0.0 { assert!(dissipated > 0.01 * e0); }
            if radiation { assert!(ins.cavities[0].port.as_ref().unwrap().radiated_j() > 0.01 * e0); }
        }
    }

    #[test]
    fn cavity_mode_clock_includes_vent_inertance() {
        // G0: for one pressure mode the rank-one Gram bound is exact.
        let mut ins = Instrument::new(96_000.0);
        let port = Port::new(0.025, 0.0003, [0.0, 0.0, -0.15], -1.0);
        let inverse_mass = port.area / (ins.gas.density * port.length);
        ins.cavities.push(Cavity { heads: vec![], volume: 0.02, port: Some(port) });
        let before = ins.gas_admission_rate2(ins.rate);
        ins.air_modes.push(AirModes {
            kappa: vec![1e8], wt2: vec![1e7], x: vec![0.0], xp: vec![0.0], shape: vec![0], heads: vec![],
            ports: vec![(0, vec![-0.7])], y: vec![0.0], q: vec![0.0], sigma: vec![], layers: None,
        });
        let term = ins.gas_admission_rate2(ins.rate) - before;
        let expected = 1e7 + 1e8 * 0.7_f64.powi(2) * inverse_mass;
        assert!((term / expected - 1.0).abs() < 1e-14);
        let bound = ins.gas_admission_rate2(ins.rate);
        let port = ins.cavities[0].port.as_mut().unwrap();
        port.resistance = 1e12;
        port.set_flow_loss_coefficient(1e8).unwrap();
        assert_eq!(ins.gas_admission_rate2(ins.rate), bound,
            "centered passive drag must not impose an explicit damping clock");
    }

    #[test]
    fn cavity_attachment_refusals_preserve_sealed_and_vented_continuations() {
        fn displaced(spec: &DrumSpec) -> Piece {
            let mut piece = drum(spec, &[]).unwrap();
            let head = &mut piece.instrument.bodies[0];
            for i in 0..head.n {
                let [x, y] = head.xy[i];
                let displacement = 1e-6 * (1.0 - (x * x + y * y) / spec.radius.powi(2)).max(0.0);
                head.w[i] = displacement;
                head.wp[i] = displacement;
            }
            piece
        }
        fn same_continuation(actual: &mut Instrument, mut reference: Instrument) {
            assert_eq!(actual.step_index, reference.step_index);
            assert_eq!(actual.air_modes.len(), reference.air_modes.len());
            let mut output = vec![0.0; actual.mics.len()];
            let mut expected = output.clone();
            let mut peak = 0.0_f64;
            for _ in 0..64 {
                actual.try_step(&mut output).unwrap();
                reference.try_step(&mut expected).unwrap();
                for (&a, &b) in output.iter().zip(&expected) {
                    assert!(a.is_finite());
                    assert_eq!(a.to_bits(), b.to_bits(), "refusal changed the pressure continuation");
                    peak = peak.max(a.abs());
                }
            }
            assert!(peak > 0.0, "the continuation must exercise a moving, audible head");
            for (a, b) in actual.bodies.iter().zip(&reference.bodies) {
                assert_eq!(a.w, b.w);
                assert_eq!(a.wp, b.wp);
            }
            for (a, b) in actual.air_modes.iter().zip(&reference.air_modes) {
                assert_eq!(a.x, b.x);
                assert_eq!(a.xp, b.xp);
            }
            assert_eq!(actual.cavities[0].port.is_some(), reference.cavities[0].port.is_some());
            if let (Some(a), Some(b)) = (&actual.cavities[0].port, &reference.cavities[0].port) {
                assert_eq!(
                    (a.length, a.interior_end_correction, a.x, a.u),
                    (b.length, b.interior_end_correction, b.x, b.u),
                );
            }
        }
        for port in [None, Some(0.025)] {
            let mut spec = snare();
            spec.wires = None;
            spec.grid = 0.02;
            spec.port = port;
            spec.mic = [0.0, 0.0, 0.05];
            spec.floor = None;
            for (f_max, wall_loss) in [(2500.0, false), (3000.0, true)] {
                let mut duplicate = displaced(&spec);
                attach_cavity_modes_with(&mut duplicate, &spec, f_max, wall_loss).unwrap();
                let reference = duplicate.instrument.clone();
                let error = attach_cavity_modes_with(
                    &mut duplicate, &spec, f_max + 500.0, !wall_loss,
                ).unwrap_err();
                assert!(error.contains("once"), "{error}");
                same_continuation(&mut duplicate.instrument, reference);

                let mut late = displaced(&spec);
                let mut output = vec![0.0; late.instrument.mics.len()];
                late.instrument.try_step(&mut output).unwrap();
                let reference = late.instrument.clone();
                let error = attach_cavity_modes_with(
                    &mut late, &spec, f_max, wall_loss,
                ).unwrap_err();
                assert!(error.contains("before the first integration step"), "{error}");
                same_continuation(&mut late.instrument, reference);
            }
        }
    }

    #[test]
    fn drum_builder_projects_the_actual_vent_and_refuses_an_outside_aperture() {
        let mut spec = snare();
        spec.wires = None;
        spec.port = Some(0.025);
        spec.port_flow_loss = 1.7;
        spec.grid = 0.02;
        let mut piece = drum(&spec, &[]).unwrap();
        let original = piece.instrument.cavities[0].port.as_ref().unwrap().length;
        attach_cavity_modes(&mut piece, &spec, 2500.0).unwrap();
        let air = &piece.instrument.air_modes[0];
        assert_eq!(air.ports.len(), 1);
        let (index, projection) = &air.ports[0];
        let port = piece.instrument.cavities[*index].port.as_ref().unwrap();
        assert_eq!(port.flow_loss_coefficient(), 1.7);
        assert_eq!(port.interior_end_correction, 0.0);
        assert!((port.length - (original - 0.85 * 0.025)).abs() < 1e-15);
        let modes = cylinder_air_modes(spec.radius, spec.depth, piece.instrument.gas.sound_speed, 2500.0);
        assert_eq!(projection.len(), modes.len());
        assert!(modes.iter().zip(projection).any(|(mode, g)| mode.m != 0 && g.abs() > 0.1));
        for (mode, &g) in modes.iter().zip(projection) {
            assert_eq!(g, cylinder_port_shape(mode, spec.radius, port));
        }
        attach_baffled_vent_radiation(&mut piece).unwrap();
        let port = piece.instrument.cavities[0].port.as_ref().unwrap();
        assert!(port.has_baffled_radiation());
        assert_eq!(port.resistance, 0.0);
        assert_eq!(port.exterior_end_correction, 0.0);
        assert!((port.length - spec.reso.thickness).abs() < 1e-15,
            "cavity modes and radiation each replace their own end correction");
        assert!(attach_baffled_vent_radiation(&mut piece).is_err());
        let mut outside = drum(&spec, &[]).unwrap();
        outside.instrument.cavities[0].port.as_mut().unwrap().pos[0] = spec.radius;
        assert!(attach_cavity_modes(&mut outside, &spec, 2500.0).is_err());
        assert!(outside.instrument.air_modes.is_empty(), "rejected attachment must be atomic");
        spec.port = None;
        assert!(drum(&spec, &[]).is_err(), "a loss coefficient without a vent must refuse");
        spec.port = Some(spec.radius);
        assert!(drum(&spec, &[]).is_err(), "an outside opening must refuse before construction");
    }

    #[test]
    fn jprime_zeros_match_the_tables() {
        // Abramowitz and Stegun table 9.5: j'_{0,1} = 3.8317060, j'_{1,1} = 1.8411838, j'_{1,2} = 5.3314428,
        // j'_{2,1} = 3.0542369, j'_{3,1} = 4.2011889
        let z0 = bessel_jprime_zeros(0, 8.0);
        let z1 = bessel_jprime_zeros(1, 6.0);
        assert!((z0[0] - 3.8317060).abs() < 1e-6 && (z0[1] - 7.0155867).abs() < 1e-6, "{z0:?}");
        assert!((z1[0] - 1.8411838).abs() < 1e-6 && (z1[1] - 5.3314428).abs() < 1e-6, "{z1:?}");
        assert!((bessel_jprime_zeros(2, 4.0)[0] - 3.0542369).abs() < 1e-6);
        assert!((bessel_jprime_zeros(3, 5.0)[0] - 4.2011889).abs() < 1e-6);
    }

    #[test]
    fn mean_squares_match_quadrature() {
        let (a, l) = (0.1703, 0.1524);
        let modes = cylinder_air_modes(a, l, 343.0, 4000.0);
        assert!(modes.len() > 20);
        for md in modes.iter().take(40) {
            // volume mean of psi^2 by a midpoint rule in r, theta, z
            let (nr, nt, nz) = (400, 256, 64);
            let mut s = 0.0;
            for ir in 0..nr {
                let r = a * (ir as f64 + 0.5) / nr as f64;
                let jr = bessel_j(md.m, md.alpha * r / a);
                for it in 0..nt {
                    let th = 2.0 * PI * (it as f64 + 0.5) / nt as f64;
                    let ang = if md.m == 0 { 1.0 } else if md.sine { (md.m as f64 * th).sin() } else { (md.m as f64 * th).cos() };
                    for iz in 0..nz {
                        let z = l * (iz as f64 + 0.5) / nz as f64;
                        let v = jr * ang * (md.p as f64 * PI * z / l).cos();
                        s += v * v * r;
                    }
                }
            }
            let mean = s * (a / nr as f64) * (2.0 * PI / nt as f64) * (l / nz as f64) / (PI * a * a * l);
            assert!((mean / md.lambda - 1.0).abs() < 2e-3, "{md:?}: quadrature {mean}");
        }
    }

    /// A point "head" of mass M on two air modes: the leapfrog of heads and air conserves
    /// E = 0.5 M v^2 + sum 0.5 M_air,m vx_m^2 + sum 0.5 kappa_m (Y+ - X+)(Y - X), M_air = kappa / wt2. The planted
    /// negative steps the same system by hand with the air's coupling sign flipped; its E must drift.
    #[test]
    fn air_modes_conserve_the_discrete_energy_and_a_flipped_coupling_does_not() {
        let (mass, k) = (4.0e-3, 1.0 / 144000.0);
        let kappa = vec![1.0e7, 3.0e7];
        let omega: [f64; 2] = [2.0 * PI * 600.0, 2.0 * PI * 1900.0];
        let wt2: Vec<f64> = omega.iter().map(|w| (2.0 - 2.0 * (w * k).cos()) / (k * k)).collect();
        let g = vec![1.2e-3, -0.7e-3];
        let mut ins = Instrument::new(144000.0);
        let head = ins.add(Body::point("head", mass));
        ins.bodies[head].w[0] = 1e-4;
        ins.bodies[head].wp[0] = 1e-4;
        ins.air_modes.push(AirModes {
            kappa: kappa.clone(),
            wt2: wt2.clone(),
            x: vec![0.0; 2],
            xp: vec![0.0; 2],
            shape: vec![0, 1],
            heads: vec![(head, g.clone(), vec![1.0, 1.0])],
            ports: vec![],
            y: vec![0.0; 2],
            q: vec![0.0; 2],
            sigma: vec![],
            layers: None,
        });
        let energy = |w: f64, wp: f64, x: &[f64], xp: &[f64]| -> f64 {
            let mut e = 0.5 * mass * ((w - wp) / k).powi(2);
            for m in 0..2 {
                e += 0.5 * kappa[m] / wt2[m] * ((x[m] - xp[m]) / k).powi(2) + 0.5 * kappa[m] * (g[m] * w - x[m]) * (g[m] * wp - xp[m]);
            }
            e
        };
        let mut out: [f64; 0] = [];
        ins.step(&mut out);
        let e0 = energy(ins.bodies[head].w[0], ins.bodies[head].wp[0], &ins.air_modes[0].x, &ins.air_modes[0].xp);
        let mut drift: f64 = 0.0;
        for _ in 0..20000 {
            ins.step(&mut out);
            let e = energy(ins.bodies[head].w[0], ins.bodies[head].wp[0], &ins.air_modes[0].x, &ins.air_modes[0].xp);
            drift = drift.max((e / e0 - 1.0).abs());
        }
        eprintln!("air modes: energy drift {drift:.2e} over 20000 steps (e0 {e0:.3e} J)");
        assert!(e0 > 0.0 && drift < 1e-9, "{drift}");
        // planted negative: the same leapfrog by hand, the air driven by -(Y - X)
        let (mut w, mut wp) = (1e-4, 1e-4);
        let (mut x, mut xp) = (vec![0.0; 2], vec![0.0; 2]);
        let mut e_first = None;
        let mut flipped: f64 = 0.0;
        for _ in 0..20000 {
            let mut f = 0.0;
            let mut xn = vec![0.0; 2];
            for m in 0..2 {
                let s = g[m] * w - x[m];
                f += -kappa[m] * s * g[m];
                xn[m] = 2.0 * x[m] - xp[m] - k * k * wt2[m] * s;
            }
            let wn = 2.0 * w - wp + k * k * f / mass;
            (wp, w) = (w, wn);
            (xp, x) = (x, xn);
            let e = energy(w, wp, &x, &xp);
            let e1 = *e_first.get_or_insert(e);
            flipped = flipped.max((e / e1 - 1.0).abs());
        }
        eprintln!("planted negative (air coupling sign flipped): energy drift {flipped:.2e}");
        assert!(flipped > 1e-3, "the energy check cannot see a flipped coupling: {flipped}");
    }

    /// Two point "heads" on three air modes, the first two sharing one shape with opposite signs on the
    /// second head (an odd axial order). Every step, from the instrument's own state, a dense hand step of the
    /// same system (each mode with its own weights) must give the instrument's air coordinates and its head
    /// increments k^2 f / m to rounding (a few ulps of the terms; the increment also to 1e-12 of itself), and a
    /// planted wrong sign on the shared shape must miss by orders. Energy alone cannot see a wrong shape or
    /// sign (those couplings conserve too); a free-running trajectory comparison also carries rounding amplified
    /// by the heads' slow motion over thousands of steps (1.2e-9 of scale here), so the comparison is per step.
    #[test]
    fn the_shape_factored_air_step_matches_a_dense_hand_step() {
        let k = 1.0 / 144000.0;
        let mass = [4.0e-3, 1.5e-3];
        let kappa = [1.0e7, 2.0e7, 3.0e7];
        let wt2: Vec<f64> = [600.0, 1100.0, 1900.0].iter().map(|f: &f64| (2.0 - 2.0 * (2.0 * PI * f * k).cos()) / (k * k)).collect();
        let shape = [0usize, 0, 1];
        let gs = [[1.2e-3, -0.7e-3], [0.9e-3, 0.4e-3]];
        let sign = [[1.0, 1.0, 1.0], [1.0, -1.0, 1.0]];
        let w0 = [1e-4, -0.5e-4];
        let eps = f64::EPSILON;
        // the largest discrepancy of the instrument's step from the dense hand step, in units of its rounding
        // allowance, when the instrument carries `sign_b` on the second head
        let run = |sign_b: [f64; 3]| -> f64 {
            let mut ins = Instrument::new(144000.0);
            let heads = [ins.add(Body::point("a", mass[0])), ins.add(Body::point("b", mass[1]))];
            for j in 0..2 {
                ins.bodies[heads[j]].w[0] = w0[j];
                ins.bodies[heads[j]].wp[0] = w0[j];
            }
            let signs = [sign[0], sign_b];
            ins.air_modes.push(AirModes {
                kappa: kappa.to_vec(),
                wt2: wt2.clone(),
                x: vec![0.0; 3],
                xp: vec![0.0; 3],
                shape: shape.to_vec(),
                heads: (0..2).map(|j| (heads[j], gs[j].to_vec(), signs[j].to_vec())).collect(),
                ports: vec![],
                y: vec![0.0; 3],
                q: vec![0.0; 2],
                sigma: vec![],
                layers: None,
            });
            let g = |j: usize, m: usize| sign[j][m] * gs[j][shape[m]];
            let mut out: [f64; 0] = [];
            let mut worst: f64 = 0.0;
            for _ in 0..5000 {
                let w = [0, 1].map(|j| ins.bodies[heads[j]].w[0]);
                let wp = [0, 1].map(|j| ins.bodies[heads[j]].wp[0]);
                let (x, xp) = (ins.air_modes[0].x.clone(), ins.air_modes[0].xp.clone());
                let mut f = [0.0; 2];
                let mut xn = [0.0; 3];
                for m in 0..3 {
                    let s = g(0, m) * w[0] + g(1, m) * w[1] - x[m];
                    for j in 0..2 {
                        f[j] += -kappa[m] * s * g(j, m);
                    }
                    xn[m] = 2.0 * x[m] - xp[m] + k * k * wt2[m] * s;
                }
                ins.step(&mut out);
                for m in 0..3 {
                    let allow = 8.0 * eps * (2.0 * x[m].abs() + xp[m].abs() + (xn[m] - 2.0 * x[m] + xp[m]).abs()) + f64::MIN_POSITIVE;
                    worst = worst.max((ins.air_modes[0].x[m] - xn[m]).abs() / allow);
                }
                for j in 0..2 {
                    let hand = k * k * f[j] / mass[j];
                    let got = ins.bodies[heads[j]].w[0] - 2.0 * w[j] + wp[j];
                    let allow = 1e-12 * hand.abs() + 8.0 * eps * (2.0 * w[j].abs() + wp[j].abs()) + f64::MIN_POSITIVE;
                    worst = worst.max((got - hand).abs() / allow);
                }
            }
            worst
        };
        let correct = run(sign[1]);
        // planted: the shared shape's odd-order mode carries the even one's sign on the far head
        let planted = run([1.0, 1.0, 1.0]);
        eprintln!("factored vs dense air step, per step in rounding allowances: worst {correct:.3}; planted wrong sign {planted:.3e}");
        assert!(correct <= 1.0, "the factored step leaves the dense step by {correct} rounding allowances");
        assert!(planted >= 1e3, "the per-step check cannot see a wrong sign: {planted}");
    }

    /// The air modes' admission term on the snare (890 modes to 8 kHz) is an upper bound on the largest
    /// eigenvalue of their Gram matrix (built densely, mode by mode, and power-iterated: a lower estimate of
    /// it), and no larger than the trace bound it replaced.
    #[test]
    fn the_air_bound_lies_between_the_gram_eigenvalue_and_the_trace_bound() {
        let spec = snare();
        let mut p = drum(&spec, &[(0.005, 4.5)]).unwrap();
        let rate = p.instrument.rate;
        let before = p.instrument.gas_admission_rate2(rate);
        attach_cavity_modes(&mut p, &spec, 8000.0).unwrap();
        let term = p.instrument.gas_admission_rate2(rate) - before;
        let ins = &p.instrument;
        let air = &ins.air_modes[0];
        let nm = air.kappa.len();
        let mut v: Vec<Vec<f64>> = vec![vec![]; nm];
        for (body, weights, sign) in &air.heads {
            let b = &ins.bodies[*body];
            for kk in 0..nm {
                let s = air.shape[kk];
                let scale = air.kappa[kk].sqrt() * sign[kk];
                v[kk].extend((0..b.n).map(|i| scale * weights[s * b.n + i] / b.mass[i].sqrt()));
            }
        }
        let mut gram = vec![0.0; nm * nm];
        for a in 0..nm {
            for b in a..nm {
                let d: f64 = v[a].iter().zip(&v[b]).map(|(x, y)| x * y).sum();
                gram[a * nm + b] = d;
                gram[b * nm + a] = d;
            }
        }
        let trace_bound = (0..nm).map(|a| gram[a * nm + a]).sum::<f64>() + air.wt2.iter().fold(0.0f64, |x, &y| x.max(y));
        for a in 0..nm {
            gram[a * nm + a] += air.wt2[a];
        }
        let mut u = vec![1.0; nm];
        let mut lam = 0.0;
        for _ in 0..400 {
            let z: Vec<f64> = (0..nm).map(|a| (0..nm).map(|b| gram[a * nm + b] * u[b]).sum()).collect();
            let norm = z.iter().map(|x| x * x).sum::<f64>().sqrt();
            lam = z.iter().zip(&u).map(|(x, y)| x * y).sum::<f64>() / u.iter().map(|x| x * x).sum::<f64>();
            u = z.iter().map(|x| x / norm).collect();
        }
        eprintln!("air bound on the snare: power-iterated lambda {lam:.4e}, admitted term {term:.4e}, trace bound {trace_bound:.4e} ({:.3} of it)", term / trace_bound);
        assert!(lam > 0.0 && term >= lam * (1.0 - 1e-9), "the bound {term} is below the Gram eigenvalue {lam}");
        assert!(term <= trace_bound * (1.0 + 1e-12), "{term} > {trace_bound}");
    }

    /// The snare with air modes to 8 kHz stays admitted (the off path's byte identity is a separate
    /// check: this binary against the pin's with no new flags, `cmp` of the WAVs).
    #[test]
    fn the_snare_with_air_modes_to_8_khz_is_admitted() {
        let spec = snare();
        let mut p = drum(&spec, &[(0.005, 4.5)]).unwrap();
        let (before, _) = p.instrument.stability();
        let receipt = attach_cavity_modes(&mut p, &spec, 8000.0).unwrap();
        let (after, _) = p.instrument.stability();
        assert!(after >= before && after < 0.95, "{before} -> {after}: {receipt}");
    }
}

#[cfg(test)]
mod wire_retardation_tests {
    use super::*;

    #[test]
    fn kat5_a_recomputed_from_the_receipt() {
        // refresh-2 snare receipt: coil 1.9474e-3 kg/m x 3.4 mm pitch, K 1.9094e8 per turn; steel E 2.12e11 (nu 0.3),
        // film E 4.9033e9 (nu 0.38); film card tan delta 0.0372 at its 20 kHz edge. Design (14510): f_ref 23.73 kHz,
        // A 2.44e-7 s.
        let share = ((1.0 - 0.38f64.powi(2)) / 4.9033e9) / ((1.0 - 0.09) / 2.12e11 + (1.0 - 0.38f64.powi(2)) / 4.9033e9);
        let (f, a) = wire_retardation(1.9474e-3 * 3.4e-3, 1.9094e8, *WIRE_LOSS_REFERENCE_SPEED_M_S, share * 0.0372);
        eprintln!("KAT5 share {share:.4}, f_ref {f:.1} Hz, A {a:.4e} s");
        assert!((f / 23730.0 - 1.0).abs() < 2e-3, "{f}");
        assert!((a / 2.44e-7 - 1.0).abs() < 5e-3, "{a}");
    }
}

#[cfg(test)]
mod cavity_wall_loss_tests {
    use super::*;
    use crate::radiation::bessel_j;

    const A: f64 = 0.1703;
    const L: f64 = 0.1524;

    /// Pierce's book route, independent of the surface integrals in `cylinder_mode_wall_sigma`, for the
    /// purely axial modes (0,0,p) of the closed cylinder.
    /// - The shell: a wide duct's wall attenuation, Eq. (10-5.8),
    ///   alpha_walls = 2^(-3/2) eta_mu (1 + (gamma - 1) / Pr^(1/2)) L_P / A_c with L_P / A_c = 2 / a.
    ///   The standing wave's two grazing components decay at c alpha_walls.
    /// - The two heads, at normal incidence: Eq. (10-4.21)'s absorption 2^(3/2) eta_kappa takes
    ///   2^(3/2) eta_kappa (A/2)^2 / (2 rho c) per unit area from each.
    ///   That is sigma = 2^(1/2) eta_kappa c / L, with eta from Eq. (10-4.19).
    #[test]
    fn axial_modes_match_pierces_duct_and_normal_incidence_q() {
        let g = crate::standard_gas();
        let (rho, c, mu, kap, cp, gamma) = (g.density, g.sound_speed, g.dynamic_viscosity, g.thermal_conductivity, g.specific_heat_cp, g.gamma);
        let pr = mu * cp / kap;
        let mut worst: f64 = 0.0;
        let mut count = 0;
        for md in cylinder_air_modes(A, L, c, 8000.0).iter().filter(|md| md.m == 0 && md.n == 0) {
            let w = md.omega;
            let eta_mu = (w * mu / (rho * c * c)).sqrt();
            let eta_kappa = (gamma - 1.0) * (w * kap / (rho * c * c * cp)).sqrt();
            let alpha_walls = 2f64.powf(-1.5) * eta_mu * (1.0 + (gamma - 1.0) / pr.sqrt()) * 2.0 / A;
            let book = c * alpha_walls + 2f64.sqrt() * eta_kappa * c / L;
            let code = cylinder_mode_wall_sigma(md, A, L, &g).unwrap();
            eprintln!("axial (0,0,{}) {:.0} Hz: sigma {code:.4} 1/s, book {book:.4}, Q {:.0}", md.p, w / (2.0 * PI), w / (2.0 * code));
            worst = worst.max((code / book - 1.0).abs());
            count += 1;
        }
        eprintln!("axial modes: {count} checked, worst relative difference {worst:.2e}");
        assert!(count >= 7 && worst < 1e-12, "{count} {worst}");
    }

    /// Every other mode, against the same law integrated numerically.
    /// - Midpoint sums over the volume, the shell and both heads.
    /// - Gradients by central differences of psi itself.
    /// This uses none of the closed forms: not R, not Green's identity, not the angular and axial factors.
    /// Bound 1e-3.
    #[test]
    fn general_modes_match_surface_quadrature() {
        let g = crate::standard_gas();
        let (rho, c, mu, kap, cp, gamma) = (g.density, g.sound_speed, g.dynamic_viscosity, g.thermal_conductivity, g.specific_heat_cp, g.gamma);
        let modes = cylinder_air_modes(A, L, c, 6000.0);
        let general: Vec<&CylinderAirMode> = modes.iter().filter(|md| !(md.m == 0 && md.n == 0)).collect();
        // The pick covers every class by construction: m = 0, m >= 1 cosine, m >= 1 sine, each with p = 0 and p >= 1.
        // It takes the lowest and the highest mode of each class below 6 kHz.
        // Then it adds the highest azimuthal order, the highest radial order, and the mode nearest the 5754 Hz line.
        let classes: [fn(&CylinderAirMode) -> bool; 6] = [
            |md| md.m == 0 && md.p == 0,
            |md| md.m == 0 && md.p >= 1,
            |md| md.m >= 1 && !md.sine && md.p == 0,
            |md| md.m >= 1 && md.sine && md.p == 0,
            |md| md.m >= 1 && !md.sine && md.p >= 1,
            |md| md.m >= 1 && md.sine && md.p >= 1,
        ];
        let mut picked: Vec<&CylinderAirMode> = vec![];
        let mut extra: Vec<&CylinderAirMode> = vec![];
        for class in classes {
            let members: Vec<&CylinderAirMode> = general.iter().copied().filter(|md| class(md)).collect();
            assert!(!members.is_empty(), "no mode of a class below 6 kHz");
            extra.push(members[0]);
            extra.push(members[members.len() - 1]);
        }
        extra.push(general.iter().copied().max_by(|x, y| x.m.cmp(&y.m).then(y.omega.total_cmp(&x.omega))).unwrap());
        extra.push(general.iter().copied().max_by(|x, y| x.n.cmp(&y.n).then(y.omega.total_cmp(&x.omega))).unwrap());
        let target = 2.0 * PI * 5754.0;
        extra.push(general.iter().copied().min_by(|x, y| (x.omega - target).abs().total_cmp(&(y.omega - target).abs())).unwrap());
        for md in extra {
            if !picked.iter().any(|q| std::ptr::eq(*q, md)) {
                picked.push(md);
            }
        }
        eprintln!("{} general modes below 6 kHz; {} picked", general.len(), picked.len());
        assert!(picked.len() >= 12, "{}", picked.len());
        assert!(picked.iter().any(|md| md.sine) && picked.iter().any(|md| md.m == 0) && picked.iter().any(|md| md.p >= 1));
        let mut worst: f64 = 0.0;
        for md in picked {
            let kz = md.p as f64 * PI / L;
            let ang = |th: f64| if md.m == 0 { 1.0 } else if md.sine { (md.m as f64 * th).sin() } else { (md.m as f64 * th).cos() };
            let psi = |r: f64, th: f64, z: f64| bessel_j(md.m, md.alpha * r / A) * ang(th) * (kz * z).cos();
            let (nr, nt, nz) = (400usize, 256usize, 256usize);
            let (dr, dt, dz) = (A / nr as f64, 2.0 * PI / nt as f64, L / nz as f64);
            let (hr, ht, hz) = (1e-6 * A, 1e-6, 1e-6 * L);
            // volume, by its separable factors summed numerically
            let sr: f64 = (0..nr).map(|i| { let r = (i as f64 + 0.5) * dr; bessel_j(md.m, md.alpha * r / A).powi(2) * r * dr }).sum();
            let st: f64 = (0..nt).map(|j| ang((j as f64 + 0.5) * dt).powi(2) * dt).sum();
            let sz: f64 = (0..nz).map(|q| ((kz * (q as f64 + 0.5) * dz).cos()).powi(2) * dz).sum();
            let volume = sr * st * sz;
            // the shell, r = a
            let (mut shell_sq, mut shell_grad) = (0.0, 0.0);
            for j in 0..nt {
                let th = (j as f64 + 0.5) * dt;
                for q in 0..nz {
                    let z = (q as f64 + 0.5) * dz;
                    let v = psi(A, th, z);
                    let d_th = (psi(A, th + ht, z) - psi(A, th - ht, z)) / (2.0 * ht) / A;
                    let d_z = (psi(A, th, z + hz) - psi(A, th, z - hz)) / (2.0 * hz);
                    shell_sq += v * v * A * dt * dz;
                    shell_grad += (d_th * d_th + d_z * d_z) * A * dt * dz;
                }
            }
            // both heads, z = 0 and z = L
            let (mut heads_sq, mut heads_grad) = (0.0, 0.0);
            for z in [0.0, L] {
                for i in 0..nr {
                    let r = (i as f64 + 0.5) * dr;
                    for j in 0..nt {
                        let th = (j as f64 + 0.5) * dt;
                        let v = psi(r, th, z);
                        let d_r = (psi(r + hr, th, z) - psi(r - hr, th, z)) / (2.0 * hr);
                        let d_th = (psi(r, th + ht, z) - psi(r, th - ht, z)) / (2.0 * ht) / r;
                        heads_sq += v * v * r * dr * dt;
                        heads_grad += (d_r * d_r + d_th * d_th) * r * dr * dt;
                    }
                }
            }
            let w = md.omega;
            let quad = ((c / w).powi(2) * (w * rho * mu / 2.0).sqrt() * (shell_grad + heads_grad)
                + (gamma - 1.0) * (w * rho * kap / (2.0 * cp)).sqrt() * (shell_sq + heads_sq)) / (2.0 * rho * volume);
            let code = cylinder_mode_wall_sigma(md, A, L, &g).unwrap();
            let rel = (code / quad - 1.0).abs();
            eprintln!("({},{},{}) {} {:.0} Hz: sigma {code:.4} 1/s, quadrature {quad:.4}, rel {rel:.1e}, Q {:.0}",
                md.m, md.n, md.p, if md.sine { "sin" } else { "cos" }, w / (2.0 * PI), w / (2.0 * code));
            worst = worst.max(rel);
        }
        eprintln!("general modes: worst relative difference to quadrature {worst:.2e}");
        assert!(worst < 1e-3, "{worst}");
    }

    /// The stepped air coordinate, heads held: one mode near 5754 Hz rings down at its sigma.
    /// - The mode carries the half-order layers (`AirLayers`) with its viscous and thermal shares.
    /// - The discrete energy E = (kappa / wt2) ((X - X-) / k)^2 / 2 + kappa X X- / 2 falls as exp(-2 sigma t).
    ///   Checked at 144 kHz over 1 / sigma, while the oscillation's energy falls by e^2; bound 1e-3.
    ///   Over longer windows the layers' slow memory (their low poles) is a larger share of what is left.
    /// - G1: the ringing frequency, read from interpolated zero crossings, includes the boundary layer's
    ///   first-order reactive shift. A loss-only fit missed roughly 30% of this shift.
    /// - The same mode without sigma or layers keeps E to 1e-9.
    #[test]
    fn a_held_head_air_mode_rings_down_at_its_sigma() {
        let g = crate::standard_gas();
        let modes = cylinder_air_modes(A, L, g.sound_speed, 8000.0);
        let target = 2.0 * PI * 5754.0;
        let md = modes.iter().min_by(|x, y| (x.omega - target).abs().total_cmp(&(y.omega - target).abs())).unwrap();
        let sigma = cylinder_mode_wall_sigma(md, A, L, &g).unwrap();
        let (sv, st) = cylinder_mode_wall_sigma_parts(md, A, L, &g).unwrap();
        let rate = 144000.0;
        let k = 1.0 / rate;
        let wt2 = (2.0 - 2.0 * (md.omega * k).cos()) / (k * k);
        let kappa = 1.0e7;
        let steps = (rate / sigma).round() as usize;
        let run = |lossy: bool| -> (f64, f64) {
            let mut ins = Instrument::new(rate);
            ins.add(Body::point("held", 1.0));
            let layers = lossy.then(|| AirLayers::new(k, &[kappa], &[wt2], &[sv], &[st]).unwrap());
            ins.air_modes.push(AirModes {
                kappa: vec![kappa], wt2: vec![wt2], x: vec![1.0], xp: vec![1.0], shape: vec![0], heads: vec![],
                ports: vec![], y: vec![0.0], q: vec![0.0], sigma: if lossy { vec![sigma] } else { vec![] }, layers,
            });
            let energy = |a: &AirModes| 0.5 * kappa / wt2 * ((a.x[0] - a.xp[0]) / k).powi(2) + 0.5 * kappa * a.x[0] * a.xp[0];
            let mut out: [f64; 0] = [];
            ins.step(&mut out);
            let e0 = energy(&ins.air_modes[0]);
            let mut crossings: Vec<f64> = vec![];
            for i in 0..steps {
                let before = ins.air_modes[0].x[0];
                ins.step(&mut out);
                let after = ins.air_modes[0].x[0];
                if before != 0.0 && (before < 0.0) != (after < 0.0) {
                    crossings.push((i as f64 + before / (before - after)) * k);
                }
            }
            let freq = (crossings.len() - 1) as f64 / (2.0 * (crossings[crossings.len() - 1] - crossings[0]));
            (energy(&ins.air_modes[0]) / e0, freq)
        };
        let (ratio, f_lossy) = run(true);
        let measured = -ratio.ln() / (2.0 * steps as f64 * k);
        let (lossless, f_lossless) = run(false);
        eprintln!(
            "({},{},{}) {:.0} Hz: sigma {sigma:.4} 1/s (viscous {sv:.4}, thermal {st:.4}), stepped {measured:.4} 1/s over {steps} steps (T60 {:.2} s, Q {:.0}); rings at {f_lossy:.3} Hz against {f_lossless:.3} Hz lossless ({:+.3} Hz; sigma / 2 pi = {:.3}); lossless energy ratio {lossless:.12}",
            md.m, md.n, md.p, md.omega / (2.0 * PI), 3.0 * std::f64::consts::LN_10 / sigma, md.omega / (2.0 * sigma), f_lossy - f_lossless, sigma / (2.0 * PI)
        );
        assert!((measured / sigma - 1.0).abs() < 1e-3, "{measured} vs {sigma}");
        let relative_shift = (f_lossless - f_lossy) / (sigma / (2.0 * PI));
        assert!((relative_shift - 1.0).abs() < 0.025, "boundary-layer frequency shift is {relative_shift} times the physical first-order shift");
        assert!((lossless - 1.0).abs() < 1e-9, "{lossless}");
    }

    /// (2) The loss is opt-in.
    /// - Without it, the snare-off's air modes carry no sigma and no layers, and the receipt is the lossless one.
    /// - With it, only sigma and the layers differ: kappa, wt2, the shapes, the weights and the signs are the
    ///   same bits. The layers carry one share pair per mode, summing to its sigma.
    /// - The WAV-level check, this binary against build8's with no new flag, is the build's `cmp`.
    #[test]
    fn the_wall_loss_is_opt_in_and_changes_only_sigma() {
        let spec = snare_wires_off();
        let mut off = drum(&spec, &[(0.005, 4.5)]).unwrap();
        let mut on = drum(&spec, &[(0.005, 4.5)]).unwrap();
        let r_off = attach_cavity_modes(&mut off, &spec, 8000.0).unwrap();
        let r_on = attach_cavity_modes_with(&mut on, &spec, 8000.0, true).unwrap();
        let (a, b) = (&off.instrument.air_modes[0], &on.instrument.air_modes[0]);
        assert!(a.sigma.is_empty() && r_off.ends_with("shell rigid, air lossless (no boundary-layer loss: a lower bound)"), "{r_off}");
        assert!(a.layers.is_none());
        assert_eq!(b.sigma.len(), b.kappa.len());
        assert!(b.sigma.iter().all(|s| s.is_finite() && *s > 0.0));
        let layers = b.layers.as_ref().expect("the wall loss carries its layers");
        assert_eq!((layers.sigma_viscous.len(), layers.sigma_thermal.len()), (b.kappa.len(), b.kappa.len()));
        for m in 0..b.kappa.len() {
            let sum = layers.sigma_viscous[m] + layers.sigma_thermal[m];
            assert!((sum / b.sigma[m] - 1.0).abs() < 1e-14, "mode {m}: shares {sum} vs sigma {}", b.sigma[m]);
        }
        let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&a.kappa), bits(&b.kappa));
        assert_eq!(bits(&a.wt2), bits(&b.wt2));
        assert_eq!(a.shape, b.shape);
        for (ha, hb) in a.heads.iter().zip(&b.heads) {
            assert_eq!(ha.0, hb.0);
            assert_eq!(bits(&ha.1), bits(&hb.1));
            assert_eq!(bits(&ha.2), bits(&hb.2));
        }
        eprintln!("{r_on}");
    }

    /// (3) Planted negatives.
    /// - A gas with no viscosity and no conductivity gives sigma = 0 exactly, so Q is infinite, not a default.
    /// - Viscosity alone at zero leaves exactly the thermal share.
    /// - A missing (NaN) or negative property is refused.
    #[test]
    fn an_inviscid_nonconducting_gas_gives_infinite_q_and_a_bad_record_is_refused() {
        let air = crate::standard_gas();
        let modes = cylinder_air_modes(A, L, air.sound_speed, 8000.0);
        let mut ideal = air.clone();
        ideal.dynamic_viscosity = 0.0;
        ideal.thermal_conductivity = 0.0;
        for md in &modes {
            let s = cylinder_mode_wall_sigma(md, A, L, &ideal).unwrap();
            assert!(s == 0.0 && (md.omega / (2.0 * s)).is_infinite(), "{md:?}: {s}");
        }
        let mut inviscid = air.clone();
        inviscid.dynamic_viscosity = 0.0;
        for md in modes.iter().filter(|md| md.m == 0 && md.n == 0) {
            let w = md.omega;
            let therm = (air.gamma - 1.0) * (w * air.thermal_conductivity / (2.0 * air.density * air.specific_heat_cp)).sqrt();
            let s = cylinder_mode_wall_sigma(md, A, L, &inviscid).unwrap();
            assert!((s / (therm / A + 2.0 * therm / L) - 1.0).abs() < 1e-12, "{md:?}: {s}");
            let (sv, st) = cylinder_mode_wall_sigma_parts(md, A, L, &inviscid).unwrap();
            assert!(sv == 0.0 && (st / s - 1.0).abs() < 1e-15, "{md:?}: shares {sv} {st} against {s}");
        }
        for (field, v) in [("mu", f64::NAN), ("mu", -1e-5), ("kappa", f64::NAN), ("kappa", -1e-3)] {
            let mut bad = air.clone();
            if field == "mu" { bad.dynamic_viscosity = v } else { bad.thermal_conductivity = v }
            assert!(cylinder_mode_wall_sigma(&modes[0], A, L, &bad).is_err(), "{field} {v} was not refused");
        }
    }

    /// The discrete energy at the half step just stepped to, of a point head (mass, ground spring `kh`) on air modes
    /// with their layers:
    /// E = m v^2 / 2 + kh w w- / 2 + sum_m [ (kappa / wt2) vx^2 / 2 + kappa_rest s s- / 2
    ///     + sum_j ( (G_j / 2) (s- - r_j) (s - r_j) + (c_j / xi_j) u_j^2 / 2 ) ],
    /// with s = g w - x and s- = g w- - x-, and r, u the layers' half-step states. Without layers kappa_rest is
    /// kappa and the sum over j is empty.
    #[allow(clippy::too_many_arguments)]
    fn layered_energy(mass: f64, kh: f64, g: &[f64], w: f64, wp: f64, kappa: &[f64], wt2: &[f64], x: &[f64], xp: &[f64], layers: Option<&AirLayers>, k: f64) -> f64 {
        let mut e = 0.5 * mass * ((w - wp) / k).powi(2) + 0.5 * kh * w * wp;
        for m in 0..kappa.len() {
            let (s, sp) = (g[m] * w - x[m], g[m] * wp - xp[m]);
            e += 0.5 * kappa[m] / wt2[m] * ((x[m] - xp[m]) / k).powi(2);
            match layers {
                None => e += 0.5 * kappa[m] * s * sp,
                Some(l) => {
                    let nj = l.xi.len();
                    e += 0.5 * l.kappa_rest[m] * s * sp;
                    for j in 0..nj {
                        let den = 1.0 + 0.5 * k * l.xi[j];
                        let at = j * kappa.len() + m;
                        let (gj, cj) = (l.arm[at] * den, l.visc[at] * den);
                        let (r, u) = (l.r[at], l.u[at]);
                        e += 0.5 * gj * (sp - r) * (s - r) + 0.5 * cj / l.xi[j] * u * u;
                    }
                }
            }
        }
        e
    }

    /// One air step of `AirModes` with layers, by hand, as `Instrument::step` takes it, for one point head at
    /// displacement `w` (projections `g`). Returns the force on the head, with or without the thermal arms'
    /// share of it (`reaction`).
    #[allow(clippy::too_many_arguments)]
    fn layered_air_step_by_hand(l: &mut AirLayers, kappa: &[f64], wt2: &[f64], g: &[f64], w: f64, x: &mut [f64], xp: &mut [f64], k: f64, reaction: bool) -> f64 {
        let nj = l.xi.len();
        let mut f = 0.0;
        for m in 0..kappa.len() {
            let s = g[m] * w - x[m];
            let at = |j: usize| j * kappa.len() + m;
            let mut p = l.kappa_rest[m] * s;
            for j in 0..nj {
                let a = s - l.r[at(j)];
                p += l.arm[at(j)] * a;
                l.r[at(j)] += l.gain[j] * a;
            }
            let u_sum: f64 = (0..nj).map(|j| l.visc[at(j)] * l.u[at(j)]).sum();
            let inv_mass = wt2[m] / kappa[m];
            let sk = 0.5 * k * l.visc_sum[m] * inv_mass;
            let next = (2.0 * x[m] - (1.0 - sk) * xp[m] + k * k * inv_mass * (p + u_sum)) / (1.0 + sk);
            let v = (next - xp[m]) / (2.0 * k);
            for j in 0..nj {
                l.u[at(j)] += l.gain[j] * (v - l.u[at(j)]);
            }
            xp[m] = x[m];
            x[m] = next;
            f -= g[m] * if reaction { p } else { l.kappa_rest[m] * s };
        }
        f
    }

    /// (4) The layers on a moving head. A point head on a ground spring (near 150 Hz) carries two lossy air modes,
    /// at 600 and 1900 Hz, each with its half-order layers.
    /// - The discrete energy is `layered_energy`'s: the lossless one plus each thermal arm's spring and each viscous
    ///   element's mass.
    /// - The viscous elements are exactly passive. Each thermal arm changes the energy in a step by
    ///   -G k xi (a^2 + a (s+ - 2s + s-) / 4), where a = s - r_bar. So it can rise by at most
    ///   sum G k xi (s+ - 2s + s-)^2 / 64, the arms' share of the stretch's second difference.
    /// - Checked every step for 40000 steps at 144 kHz, with an allowance of 1e-12 of E0. The energy must fall.
    /// - Planted negative: the same step by hand, but the head takes only the spring at rest, not the arms' force.
    ///   It must break the bound.
    #[test]
    fn the_layers_on_a_moving_head_rise_at_most_their_second_difference_share_and_a_missing_reaction_does_not() {
        let (mass, rate) = (4.0e-3, 144000.0);
        let k = 1.0 / rate;
        let kappa = [1.0e7, 3.0e7];
        let wt2: Vec<f64> = [600.0, 1900.0].iter().map(|f: &f64| (2.0 - 2.0 * (2.0 * PI * f * k).cos()) / (k * k)).collect();
        let g = [1.2e-3, -0.7e-3];
        let (sv, st) = ([1.2, 2.4], [0.8, 1.6]);
        let kh = mass * (2.0 * PI * 150.0).powi(2);
        let layers = AirLayers::new(k, &kappa, &wt2, &sv, &st).unwrap();
        let nj = layers.xi.len();
        let allowed_rise = |d2: &[f64; 2]| -> f64 {
            (0..2)
                .map(|m| (0..nj).map(|j| layers.arm[j * 2 + m] * (1.0 + 0.5 * k * layers.xi[j]) * k * layers.xi[j] * d2[m] * d2[m] / 64.0).sum::<f64>())
                .sum()
        };
        let second = |a: [f64; 2], b: [f64; 2], c: [f64; 2]| [a[0] - 2.0 * b[0] + c[0], a[1] - 2.0 * b[1] + c[1]];
        let mut ins = Instrument::new(rate);
        let head = ins.add(Body::point("head", mass));
        ins.bodies[head].w[0] = 1e-4;
        ins.bodies[head].wp[0] = 1e-4;
        ins.links.push(Link { a: (head, 0), b: None, k: kh, c: 0.0 });
        ins.air_modes.push(AirModes {
            kappa: kappa.to_vec(), wt2: wt2.clone(), x: vec![0.0; 2], xp: vec![0.0; 2], shape: vec![0, 1],
            heads: vec![(head, g.to_vec(), vec![1.0, 1.0])], ports: vec![], y: vec![0.0; 2], q: vec![0.0; 2],
            sigma: vec![sv[0] + st[0], sv[1] + st[1]], layers: Some(layers.clone()),
        });
        let mut out: [f64; 0] = [];
        let state = |ins: &Instrument| {
            let (b, a) = (&ins.bodies[head], &ins.air_modes[0]);
            layered_energy(mass, kh, &g, b.w[0], b.wp[0], &a.kappa, &a.wt2, &a.x, &a.xp, a.layers.as_ref(), k)
        };
        let stretch = |ins: &Instrument| {
            let (w, x) = (ins.bodies[head].w[0], &ins.air_modes[0].x);
            [g[0] * w - x[0], g[1] * w - x[1]]
        };
        let mut s_prev = [g[0] * 1e-4, g[1] * 1e-4];
        ins.step(&mut out);
        let mut s_now = stretch(&ins);
        let e0 = state(&ins);
        let (mut e, mut worst) = (e0, f64::NEG_INFINITY);
        for _ in 0..40000 {
            ins.step(&mut out);
            let s_next = stretch(&ins);
            let en = state(&ins);
            worst = worst.max((en - e - allowed_rise(&second(s_next, s_now, s_prev))) / e0);
            e = en;
            (s_prev, s_now) = (s_now, s_next);
        }
        // planted negative: the same step by hand, the head without the thermal arms' force
        let mut l = layers.clone();
        let (mut w, mut wp) = (1e-4, 1e-4);
        let (mut x, mut xp) = (vec![0.0; 2], vec![0.0; 2]);
        let (mut e_prev, mut e_first) = (None, 0.0);
        let mut s_hist = vec![[g[0] * w, g[1] * w]];
        let mut broken = f64::NEG_INFINITY;
        for _ in 0..40001 {
            let f = -kh * w + layered_air_step_by_hand(&mut l, &kappa, &wt2, &g, w, &mut x, &mut xp, k, false);
            let wn = 2.0 * w - wp + k * k * f / mass;
            (wp, w) = (w, wn);
            s_hist.push([g[0] * w - x[0], g[1] * w - x[1]]);
            let en = layered_energy(mass, kh, &g, w, wp, &kappa, &wt2, &x, &xp, Some(&l), k);
            let n = s_hist.len();
            match e_prev {
                Some(ep) => broken = broken.max((en - ep - allowed_rise(&second(s_hist[n - 1], s_hist[n - 2], s_hist[n - 3]))) / e_first),
                None => e_first = en,
            }
            e_prev = Some(en);
        }
        eprintln!(
            "layers, moving head ({} poles): worst step (dE - allowed rise) / E0 {worst:.3e}, E end / E0 {:.6}; planted (no arms' force on the head): {broken:.3e}",
            nj, e / e0
        );
        assert!(worst <= 1e-12, "the energy rose past the arms' second-difference share by {worst} of E0");
        assert!(e < e0, "the loss took no energy: {e} vs {e0}");
        assert!(broken > 1e-9, "the per-step bound cannot see a missing reaction: {broken}");
    }

    /// The energy log-slope decay [1/s] of a run's samples (time, energy) between `t_a` and `t_b`.
    fn energy_decay(samples: &[(f64, f64)], t_a: f64, t_b: f64) -> f64 {
        let pts: Vec<(f64, f64)> = samples.iter().filter(|(t, _)| *t >= t_a && *t <= t_b).map(|(t, e)| (*t, e.ln())).collect();
        let n = pts.len() as f64;
        let (st, se) = (pts.iter().map(|p| p.0).sum::<f64>() / n, pts.iter().map(|p| p.1).sum::<f64>() / n);
        let (mut num, mut den) = (0.0, 0.0);
        for (t, e) in &pts {
            num += (t - st) * (e - se);
            den += (t - st) * (t - st);
        }
        -0.5 * num / den
    }

    /// (5) Below the air modes (MB 17080). The test cylinder's lowest air mode is carried by a point head on a
    /// ground spring. The head sits at a fifth of that mode's frequency, and the air is a fifth of the moving mass.
    /// - Bound: the head's decay must be at or under the Pierce sqrt(omega) bound. That is the mode's whole sigma,
    ///   scaled to the head's frequency by sqrt(omega_h / omega_m), times the air's share of the moving mass.
    /// - Both runs start in the low mode, the air carried quasi-statically, and are read from the discrete
    ///   energy between 0.1 s and 2 s at 144 kHz.
    /// - The half-order layers are stepped by the instrument.
    /// - Planted negative: 9d3b26242's form (2 sigma dX/dt on the air coordinate, the head with the spring alone),
    ///   stepped by hand. It must exceed the bound.
    #[test]
    fn below_the_air_modes_the_head_decays_at_most_at_the_pierce_sqrt_omega_bound_and_the_9d3b26242_form_does_not() {
        let gas = crate::standard_gas();
        let modes = cylinder_air_modes(A, L, gas.sound_speed, 8000.0);
        let md = modes.iter().min_by(|x, y| x.omega.total_cmp(&y.omega)).unwrap();
        let sigma = cylinder_mode_wall_sigma(md, A, L, &gas).unwrap();
        let (sv, st) = cylinder_mode_wall_sigma_parts(md, A, L, &gas).unwrap();
        let rate = 144000.0;
        let k = 1.0 / rate;
        let wt2 = (2.0 - 2.0 * (md.omega * k).cos()) / (k * k);
        let (mass, g) = (4.0e-3, 1.0e-3);
        let air_mass = 0.25 * mass;
        let kappa = air_mass * wt2 / (g * g);
        let wh = md.omega / 5.0;
        let moving = mass + air_mass;
        let kh = wh * wh * moving;
        let share = air_mass / moving;
        let bound = sigma * (wh / md.omega).sqrt() * share;
        let (w0, t1, t2) = (1e-4, 14400usize, 288000usize);
        let x0 = g * w0 * wt2 / (wt2 - wh * wh);
        let energy = |w: f64, wp: f64, x: f64, xp: f64| {
            0.5 * mass * ((w - wp) / k).powi(2) + 0.5 * kh * w * wp + 0.5 * kappa / wt2 * ((x - xp) / k).powi(2) + 0.5 * kappa * (g * w - x) * (g * wp - xp)
        };
        let decay = |e1: f64, e2: f64| -(e2 / e1).ln() / (2.0 * (t2 - t1) as f64 * k);
        let mut ins = Instrument::new(rate);
        let head = ins.add(Body::point("head", mass));
        ins.bodies[head].w[0] = w0;
        ins.bodies[head].wp[0] = w0;
        ins.links.push(Link { a: (head, 0), b: None, k: kh, c: 0.0 });
        ins.air_modes.push(AirModes {
            kappa: vec![kappa], wt2: vec![wt2], x: vec![x0], xp: vec![x0], shape: vec![0],
            heads: vec![(head, vec![g], vec![1.0])], ports: vec![], y: vec![0.0], q: vec![0.0], sigma: vec![sigma],
            layers: Some(AirLayers::new(k, &[kappa], &[wt2], &[sv], &[st]).unwrap()),
        });
        let mut out: [f64; 0] = [];
        let state = |ins: &Instrument| {
            let (b, a) = (&ins.bodies[head], &ins.air_modes[0]);
            layered_energy(mass, kh, &[g], b.w[0], b.wp[0], &a.kappa, &a.wt2, &a.x, &a.xp, a.layers.as_ref(), k)
        };
        let mut e1 = 0.0;
        for i in 1..=t2 {
            ins.step(&mut out);
            if i == t1 {
                e1 = state(&ins);
            }
        }
        let law = decay(e1, state(&ins));
        // planted negative: 9d3b26242's form, by hand
        let (mut w, mut wp, mut x, mut xp) = (w0, w0, x0, x0);
        let sk = sigma * k;
        let mut f1 = 0.0;
        for i in 1..=t2 {
            let s = g * w - x;
            let xn = (2.0 * x - (1.0 - sk) * xp + k * k * wt2 * s) / (1.0 + sk);
            let wn = 2.0 * w - wp + k * k * (-kh * w - kappa * s * g) / mass;
            (wp, w, xp, x) = (w, wn, x, xn);
            if i == t1 {
                f1 = energy(w, wp, x, xp);
            }
        }
        let old_form = decay(f1, energy(w, wp, x, xp));
        eprintln!(
            "lowest air mode ({},{},{}) {:.0} Hz, sigma {sigma:.4} 1/s (viscous {sv:.4}, thermal {st:.4}); head at {:.0} Hz, air share {share:.3}: the half-order layers decay at {law:.3e} 1/s, Pierce sqrt(omega) bound {bound:.3e}, 9d3b26242's form {old_form:.3e} (whole sigma x share {:.3e})",
            md.m, md.n, md.p, md.omega / (2.0 * PI), wh / (2.0 * PI), sigma * share
        );
        assert!(law.is_finite() && law > 0.0 && law <= bound, "the layers charge the head {law} 1/s, over the bound {bound}");
        assert!(old_form > bound, "the below-mode check cannot see 9d3b26242's form: {old_form} <= {bound}");
    }

    /// (6) Off resonance, on both sides of a mode. The test cylinder's lowest air mode, with its viscous
    /// and thermal shares, is carried by a point head on a ground spring. The air is a fifth of the head's mass.
    /// The head mode sits at a fifth and at a half of the air mode's frequency, and at twice and four times it.
    /// - The half-order law: the head mode decays at
    ///   sqrt(omega / omega_m) M (sigma_v X^2 + sigma_t (omega_m / omega)^2 (Y - X)^2) / (m w^2 + M X^2).
    ///   Here (w, Y = g w, X) is the lossless eigenvector at the head mode's discrete eigenvalue and M = kappa / wt2.
    ///   This is the viscous layer on the air's kinetic energy and the thermal layer on its potential energy, each
    ///   scaled from the mode's own frequency by sqrt(omega / omega_m).
    /// - Read from `layered_energy`'s log-slope from 5 ms to the smaller of 2 s and 1 / (the law's decay), at
    ///   144 kHz. It must match the law within the fit's worst error plus 2e-3.
    /// - Planted negatives, stepped by hand: 9d3b26242's form below the mode and form B above it each decay at
    ///   more than twice the law.
    #[test]
    fn off_resonance_the_head_follows_the_half_order_law_on_both_sides_and_the_two_earlier_forms_do_not() {
        let gas = crate::standard_gas();
        let modes = cylinder_air_modes(A, L, gas.sound_speed, 8000.0);
        let md = modes.iter().min_by(|x, y| x.omega.total_cmp(&y.omega)).unwrap();
        let sigma = cylinder_mode_wall_sigma(md, A, L, &gas).unwrap();
        let (sv, st) = cylinder_mode_wall_sigma_parts(md, A, L, &gas).unwrap();
        let rate = 144000.0;
        let k = 1.0 / rate;
        let wt2 = (2.0 - 2.0 * (md.omega * k).cos()) / (k * k);
        let (mass, g) = (4.0e-3, 1.0e-3);
        let air_mass = 0.2 * mass;
        let kappa = air_mass * wt2 / (g * g);
        let big_m = kappa / wt2;
        let layers = AirLayers::new(k, &[kappa], &[wt2], &[sv], &[st]).unwrap();
        let tolerance = layers.fit_error.0.max(layers.fit_error.1) + 2e-3;
        // one run: (form, head frequency ratio) -> (measured decay, the law's decay)
        let run = |form: &str, ratio: f64| -> (f64, f64) {
            let wh = md.omega * ratio;
            let lam = (2.0 - 2.0 * (wh * k).cos()) / (k * k);
            let carried = kappa / (kappa - big_m * lam); // X / Y in the lossless eigenvector
            let kh = mass * lam - kappa * g * g * (1.0 - carried);
            let (y, x0) = (g, carried * g);
            let law = (wh / md.omega).sqrt() * big_m * (sv * x0 * x0 + st * (md.omega / wh).powi(2) * (y - x0).powi(2)) / (mass + big_m * x0 * x0);
            let (w0, steps) = (1e-4, (rate * (2.0f64).min(1.0 / law)).round() as usize);
            let (mut w, mut wp) = (w0, w0);
            let (mut x, mut xp) = (vec![x0 * w0], vec![x0 * w0]);
            let mut l = layers.clone();
            let mut samples = vec![];
            for i in 1..=steps {
                let s = g * w - x[0];
                let f = match form {
                    "layers" => -kh * w + layered_air_step_by_hand(&mut l, &[kappa], &[wt2], &[g], w, &mut x, &mut xp, k, true),
                    "9d3b26242" => {
                        let sk = sigma * k;
                        let xn = (2.0 * x[0] - (1.0 - sk) * xp[0] + k * k * wt2 * s) / (1.0 + sk);
                        (xp[0], x[0]) = (x[0], xn);
                        -kh * w - kappa * s * g
                    }
                    _ => {
                        // form B (79988cd3e): a dashpot 2 sigma kappa / wt2 on the stretch, the head taking its reaction
                        let (sk, dy) = (sigma * k, g * (w - wp));
                        let xn = (2.0 * x[0] - (1.0 - sk) * xp[0] + 2.0 * sk * dy + k * k * wt2 * s) / (1.0 + sk);
                        let relative = (0.5 * (xn - xp[0]) - dy) / k;
                        (xp[0], x[0]) = (x[0], xn);
                        -kh * w + g * (-kappa * s + 2.0 * sigma * kappa / wt2 * relative)
                    }
                };
                let wn = 2.0 * w - wp + k * k * f / mass;
                (wp, w) = (w, wn);
                if i % 100 == 0 {
                    let lay = if form == "layers" { Some(&l) } else { None };
                    samples.push((i as f64 * k, layered_energy(mass, kh, &[g], w, wp, &[kappa], &[wt2], &x, &xp, lay, k)));
                }
            }
            (energy_decay(&samples, 0.005, steps as f64 * k), law)
        };
        eprintln!(
            "lowest air mode ({},{},{}) {:.0} Hz, sigma {sigma:.4} 1/s (viscous {sv:.4}, thermal {st:.4}); fit error {:.2e} / {:.2e}; tolerance {tolerance:.2e}",
            md.m, md.n, md.p, md.omega / (2.0 * PI), layers.fit_error.0, layers.fit_error.1
        );
        for ratio in [0.2, 0.5, 2.0, 4.0] {
            let (measured, law) = run("layers", ratio);
            eprintln!("  head at {ratio} x the mode ({:.0} Hz): the layers decay at {measured:.5e} 1/s, the law {law:.5e} ({:+.2e})", ratio * md.omega / (2.0 * PI), measured / law - 1.0);
            assert!((measured / law - 1.0).abs() <= tolerance, "head at {ratio} x the mode: {measured} against the law's {law}");
        }
        let (old_below, law_below) = run("9d3b26242", 0.2);
        let (b_above, law_above) = run("B", 2.0);
        eprintln!("  planted: 9d3b26242's form at 0.2 x decays at {old_below:.4e} ({:.2} x the law); form B at 2 x at {b_above:.4e} ({:.2} x the law)", old_below / law_below, b_above / law_above);
        assert!(old_below > 2.0 * law_below, "the law cannot tell 9d3b26242's form below the mode: {old_below} vs {law_below}");
        assert!(b_above > 2.0 * law_above, "the law cannot tell form B above the mode: {b_above} vs {law_above}");
    }

    /// (7) The half-order fit, and its error over the band.
    /// - On the drums' clocks (96 and 144 kHz) and at 192 kHz, the fit's worst relative error in each layer's loss
    ///   is at most `LAYER_FIT_TOLERANCE` (1 %). The band is 20 Hz to the smaller of 20 kHz and a fifth of the
    ///   rate, and the error is read on a grid ten times finer than the fit's.
    /// - At each mode's own frequency, its stepped coefficients give back its viscous and thermal shares to 1e-12,
    ///   by the scheme's first-order decay. So at resonance the loss is the mode's sigma.
    /// - G1/G3: both reactive quadratures give the first-order frequency shift within 3% on the 60-7990 Hz
    ///   modes, with decreasing error on the three clock rungs. The former loss-only fit misses by tens of percent.
    /// - Refused: a mode below the band, a negative share, mismatched lengths.
    #[test]
    fn the_half_order_fit_is_within_one_percent_over_the_band_and_exact_at_each_mode() {
        let mut previous_shift_error = f64::INFINITY;
        for rate in [96000.0, 144000.0, 192000.0] {
            let k = 1.0 / rate;
            let freqs = [60.0, 591.0, 2400.0, 7990.0];
            let wt2: Vec<f64> = freqs.iter().map(|f| (2.0 - 2.0 * (2.0 * PI * f * k).cos()) / (k * k)).collect();
            let kappa = vec![1.0e7; 4];
            let (sv, st) = (vec![0.5, 1.6, 3.0, 6.0], vec![0.3, 1.1, 2.0, 4.0]);
            let l = AirLayers::new(k, &kappa, &wt2, &sv, &st).unwrap();
            eprintln!(
                "{rate} Hz: {} poles over {:.0}-{:.0} Hz; worst relative error in the loss: viscous {:.2e}, thermal {:.2e}; air springs softened at rest by at most {:.3} %",
                l.xi.len(), l.band.0, l.band.1, l.fit_error.0, l.fit_error.1, 100.0 * l.softening
            );
            assert!(l.fit_error.0 <= LAYER_FIT_TOLERANCE && l.fit_error.1 <= LAYER_FIT_TOLERANCE, "{:?}", l.fit_error);
            assert!(l.band.0 == 20.0 && (l.band.1 / (0.2 * rate).min(20000.0) - 1.0).abs() < 1e-12, "band {:?}", l.band);
            assert!(l.visc.iter().chain(&l.arm).all(|x| *x >= 0.0 && x.is_finite()));
            assert!(l.kappa_rest.iter().all(|x| *x > 0.0));
            assert!((l.resonance_band.0 / freqs[0] - 1.0).abs() < 1e-10);
            assert!((l.resonance_band.1 / freqs[3] - 1.0).abs() < 1e-10);
            let nj = l.xi.len();
            let mut worst_shift_error = 0.0f64;
            for m in 0..4 {
                let mass = kappa[m] / wt2[m];
                let om = 2.0 / k * (0.5 * k * wt2[m].sqrt()).asin();
                let w = 2.0 / k * (0.5 * om * k).tan();
                let (mut re, mut im) = (0.0, 0.0);
                let (mut viscous_reactance, mut thermal_softening) = (0.0, 0.0);
                for j in 0..nj {
                    let (den, d) = (1.0 + 0.5 * k * l.xi[j], w * w + l.xi[j] * l.xi[j]);
                    let at = j * 4 + m;
                    re += l.visc[at] * den * w * w / d;
                    im += l.arm[at] * den * w * l.xi[j] / d;
                    viscous_reactance += l.visc[at] * den * w * l.xi[j] / d;
                    thermal_softening += l.arm[at] * den * l.xi[j] * l.xi[j] / d;
                }
                let (back_v, back_t) = (re / (2.0 * mass), im * k / (2.0 * mass * (om * k).sin()));
                assert!(
                    (back_v / sv[m] - 1.0).abs() < 1e-12 && (back_t / st[m] - 1.0).abs() < 1e-12,
                    "{rate} Hz, mode at {} Hz: shares back {back_v} {back_t} against {} {}",
                    freqs[m], sv[m], st[m]
                );
                // The same discrete eigenvalue derivative divides each quadrature:
                // shift_v / sigma_v = Im Z / Re Z and shift_t / sigma_t = -Re dK / Im dK.
                worst_shift_error = worst_shift_error.max((viscous_reactance / re - 1.0).abs())
                    .max((thermal_softening / im - 1.0).abs());
            }
            eprintln!("{rate} Hz: reactive fit {:?} over {:?} Hz; worst normalized shift error {worst_shift_error:.4e}", l.reactance_fit_error, l.resonance_band);
            assert!(worst_shift_error < 0.03, "{rate} Hz: {worst_shift_error}");
            assert!(worst_shift_error < previous_shift_error, "clock refinement did not reduce reactive error: {worst_shift_error} vs {previous_shift_error}");
            previous_shift_error = worst_shift_error;
        }
        let k = 1.0 / 96000.0;
        let wt2 = |f: f64| (2.0 - 2.0 * (2.0 * PI * f * k).cos()) / (k * k);
        assert!(AirLayers::new(k, &[1e7], &[wt2(10.0)], &[1.0], &[1.0]).is_err(), "a mode below the band was not refused");
        assert!(AirLayers::new(k, &[1e7], &[wt2(1000.0)], &[-1.0], &[1.0]).is_err(), "a negative share was not refused");
        assert!(AirLayers::new(k, &[1e7, 1e7], &[wt2(1000.0)], &[1.0], &[1.0]).is_err(), "mismatched lengths were not refused");
    }
}

#[cfg(test)]
mod head_dipole_tests {
    use super::*;
    use crate::radiation::{ModeShape, RadiationTable};

    const RATE: f64 = 48_000.0;
    const RADIUS: f64 = 0.06;
    const DEPTH: f64 = 0.05;
    const GRID: f64 = 0.006;

    fn k() -> f64 {
        1.0 / RATE
    }

    /// Two identical heads of the card's build (Berger stretch, no surface loss) on a small drum, so these run in seconds.
    fn head(name: &str) -> Body {
        let spec = DrumSpec {
            radius: RADIUS,
            grid: GRID,
            muffle: None,
            ..tom(12.0)
        };
        head_body(
            name,
            &spec,
            spec.batter,
            kit_card::shipped().mylar,
            FilmLoss::NoSurfaceLoss,
            &[],
        )
        .unwrap()
    }

    /// Start a head at rest in the (0,1) shape, `outward` metres per unit of the shape, outward positive.
    fn start(b: &mut Body, outward: f64) {
        let shape = ModeShape::new(0, 1);
        for i in 0..b.n {
            let [x, y] = b.xy[i];
            b.w[i] = outward * shape.value(x / RADIUS, y / RADIUS, false);
            b.wp[i] = b.w[i];
        }
        b.sync();
    }

    fn volume(b: &Body, x: &[f64]) -> f64 {
        x.iter().sum::<f64>() * b.h * b.h
    }

    /// A head's outward volume velocity at the half step.
    fn rate(b: &Body) -> f64 {
        (volume(b, &b.w) - volume(b, &b.wp)) / k()
    }

    fn pair(a_outward: f64, b_outward: f64) -> Instrument {
        let mut ins = Instrument::with_gas(RATE, standard_gas()).unwrap();
        for (name, outward) in [("a", a_outward), ("b", b_outward)] {
            let mut b = head(name);
            start(&mut b, outward);
            ins.add(b);
        }
        ins
    }

    /// The test MB 1067 asks for: the rendered heads lose exactly the energy the term says it removes. Everything a card
    /// head carries that stores or takes energy is on: the Berger stretch, piston air mass, cavity, baffled load, monopole.
    #[test]
    fn the_rendered_heads_lose_exactly_the_energy_the_dipole_reports() {
        let gas = standard_gas();
        let table = RadiationTable::shipped().unwrap();
        let hd = tom(12.0).batter;
        let spec = DrumSpec { radius: RADIUS, depth: DEPTH, batter: hd, reso: hd, ..tom(12.0) };
        let mylar = kit_card::shipped().mylar;
        let f_ref = lower_hybrid_hz(&spec, (mylar.2, mylar.2), &gas, None).unwrap();
        let r_d = RadDipole::compact_resistance(0.15, f_ref, &gas);
        let r_m = RadDamp::monopole(vec![], f01(RADIUS, hd, mylar.2), &gas).resistance;
        let coincidence_hz = gas.sound_speed.powi(2) / (2.0 * PI * hd.thickness)
            * (12.0 * mylar.2 * (1.0 - mylar.1 * mylar.1) / mylar.0).sqrt();
        let mut ins = pair(1.0e-4, -1.0e-4);
        for b in ins.bodies.iter_mut() {
            b.air_mass = 8.0 * gas.density * RADIUS.powi(3) / 3.0;
            b.attach_head_radiation_with_viscous(&table, RADIUS, &gas, Some(r_m + RadDipole::OWN_HEAD_SHARE * r_d), coincidence_hz).unwrap();
        }
        let cavity_volume = PI * RADIUS * RADIUS * DEPTH;
        ins.cavities.push(Cavity { heads: vec![0, 1], volume: cavity_volume, port: None });
        ins.rads.push(RadDamp { bodies: vec![0, 1], resistance: r_m });
        ins.rad_dipole = Some(RadDipole { heads: (0, 1), resistance: r_d, radiated_j: 0.0 });
        assert!(ins.stability().0 < 0.5);
        let net = |ins: &Instrument| rate(&ins.bodies[0]) + rate(&ins.bodies[1]);
        let difference = |ins: &Instrument| 0.5 * (rate(&ins.bodies[0]) - rate(&ins.bodies[1]));
        // Stored energy at the half step, less the backward-velocity correction of the two radiation terms.
        let stored = |ins: &Instrument| -> f64 {
            let heads: f64 = ins.bodies.iter().map(|b| b.discrete_energy(k())).sum();
            let (now, before): (f64, f64) = (ins.bodies.iter().map(|b| volume(b, &b.w)).sum(), ins.bodies.iter().map(|b| volume(b, &b.wp)).sum());
            let air = 0.5 * gas.density * gas.sound_speed.powi(2) / cavity_volume * now * before;
            heads + air - 0.25 * k() * (r_m * net(ins).powi(2) + r_d * difference(ins).powi(2))
        };
        let e0 = stored(&ins);
        let (mut net_before, mut difference_before) = (net(&ins), difference(&ins));
        let (mut monopole_lost, mut dipole_lost) = (0.0, 0.0);
        for _ in 0..2000 {
            ins.step(&mut []);
            let (n, d) = (net(&ins), difference(&ins));
            monopole_lost += k() * r_m * (0.5 * (n + net_before)).powi(2);
            dipole_lost += k() * r_d * (0.5 * (d + difference_before)).powi(2);
            (net_before, difference_before) = (n, d);
        }
        let fell = e0 - stored(&ins);
        let load: f64 = ins.bodies.iter().map(Body::head_radiated_j).sum();
        let reported = ins.rad_dipole.as_ref().unwrap().radiated_j;
        assert!((reported / dipole_lost - 1.0).abs() < 1e-12, "the term reports {reported} J, its own definition gives {dipole_lost} J");
        assert!(reported > 1e-4 * e0, "a vacuous run: the dipole took {reported} J of {e0} J");
        let residual = fell - (monopole_lost + load + reported);
        assert!(residual.abs() < 1e-9 * e0, "the heads lost {fell} J; monopole {monopole_lost}, load {load}, dipole {reported}");
        // Planted negative: a term that took a quarter more than it reports would not close.
        assert!((fell - (monopole_lost + load + 0.8 * reported)).abs() > 1e4 * residual.abs());
        eprintln!("energy {e0:.4e} J, fell {fell:.4e} J: monopole {monopole_lost:.3e}, load {load:.3e}, dipole {reported:.3e}, residual {residual:.1e}");
    }

    /// Same-way motion under a dipole of `R_d = 4 R` is, for each head, breathing motion under a monopole of `R`: bit for bit.
    /// Each kind of radiation pays nothing on the other's motion.
    #[test]
    fn the_dipole_pays_on_same_way_motion_and_the_monopole_on_breathing_motion() {
        let r = 3.0e3;
        let run = |a: f64, b: f64, monopole: Option<f64>, dipole: Option<f64>| {
            let mut ins = pair(a, b);
            if let Some(resistance) = monopole {
                ins.rads.push(RadDamp { bodies: vec![0, 1], resistance });
            }
            ins.rad_dipole = dipole.map(|resistance| RadDipole { heads: (0, 1), resistance, radiated_j: 0.0 });
            for _ in 0..1500 {
                ins.step(&mut []);
            }
            ins
        };
        let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        let amp = 1.0e-4;
        let bare_same = run(amp, -amp, None, None);
        let bare_breathing = run(amp, amp, None, None);
        let dipole_same = run(amp, -amp, None, Some(4.0 * r));
        let monopole_breathing = run(amp, amp, Some(r), None);
        assert_ne!(bits(&dipole_same.bodies[0].w), bits(&bare_same.bodies[0].w), "the dipole did nothing to same-way motion");
        assert_eq!(bits(&dipole_same.bodies[0].w), bits(&monopole_breathing.bodies[0].w));
        assert!(dipole_same.rad_dipole.as_ref().unwrap().radiated_j > 0.0);
        let dipole_breathing = run(amp, amp, None, Some(4.0 * r));
        assert_eq!(bits(&dipole_breathing.bodies[0].w), bits(&bare_breathing.bodies[0].w), "breathing motion paid the dipole");
        assert_eq!(dipole_breathing.rad_dipole.as_ref().unwrap().radiated_j, 0.0);
        let monopole_same = run(amp, -amp, Some(r), None);
        assert_eq!(bits(&monopole_same.bodies[0].w), bits(&bare_same.bodies[0].w), "same-way motion paid the monopole");
    }

    /// The grid's own lowest mode: power iteration on `8 I - L`, L the plate's graph Laplacian, from the sampled Bessel shape.
    /// The stepped circle's mode is what decays, and at this grid its `V^2 / M` is 4.4 % above the sampled shape's.
    fn grid_mode(b: &Body) -> Vec<f64> {
        let shape = ModeShape::new(0, 1);
        let node = |x: f64| (x / b.h).round() as i64;
        let index: std::collections::BTreeMap<(i64, i64), usize> = b.xy.iter().enumerate().map(|(n, &[x, y])| ((node(x), node(y)), n)).collect();
        let mut phi: Vec<f64> = b.xy.iter().map(|&[x, y]| shape.value(x / RADIUS, y / RADIUS, false)).collect();
        for _ in 0..4000 {
            let mut next = vec![0.0; b.n];
            for (&(i, j), &a) in &index {
                next[a] = 4.0 * phi[a] + [(1, 0), (-1, 0), (0, 1), (0, -1)].iter().filter_map(|&(di, dj)| index.get(&(i + di, j + dj))).map(|&c| phi[c]).sum::<f64>();
            }
            let norm = next.iter().map(|x| x * x).sum::<f64>().sqrt();
            phi = next.iter().map(|x| x / norm).collect();
        }
        phi
    }

    /// Same-way motion's amplitude falls at `sigma = R_d V^2 / (4 M)`: `Q = V qdot` and each head takes half the force.
    #[test]
    fn same_way_motion_decays_at_the_laws_rate() {
        let sample = head("sample");
        let phi = grid_mode(&sample);
        let shape_volume = volume(&sample, &phi);
        let modal_mass: f64 = phi.iter().zip(&sample.mass).map(|(p, m)| m * p * p).sum();
        let sigma = 25.0;
        let mut ins = pair(0.0, 0.0);
        let amplitude = 1.0e-6 / phi.iter().fold(0.0_f64, |top, p| top.max(p.abs()));
        for (head, sign) in [(0, 1.0), (1, -1.0)] {
            let b = &mut ins.bodies[head];
            for i in 0..b.n {
                b.w[i] = sign * amplitude * phi[i];
                b.wp[i] = b.w[i];
            }
            b.sync();
        }
        ins.rad_dipole = Some(RadDipole { heads: (0, 1), resistance: 4.0 * modal_mass * sigma / (shape_volume * shape_volume), radiated_j: 0.0 });
        let mut peaks = vec![];
        let (mut before, mut now) = (f64::NAN, f64::NAN);
        for step in 0..(0.12 * RATE) as usize {
            ins.step(&mut []);
            let next = volume(&ins.bodies[0], &ins.bodies[0].w).abs();
            if before < now && now >= next {
                peaks.push((step as f64 * k(), now.ln()));
            }
            (before, now) = (now, next);
        }
        let n = peaks.len() as f64;
        let (mt, my) = (peaks.iter().map(|p| p.0).sum::<f64>() / n, peaks.iter().map(|p| p.1).sum::<f64>() / n);
        let slope = peaks.iter().map(|p| (p.0 - mt) * (p.1 - my)).sum::<f64>() / peaks.iter().map(|p| (p.0 - mt).powi(2)).sum::<f64>();
        eprintln!("same-way decay {} 1/s, the law's {sigma}", -slope);
        assert!((-slope / sigma - 1.0).abs() < 0.01, "decay {} vs the law's {sigma}", -slope);
    }

    /// Against an independent script's two-coordinate solve (brentq, numpy eigenvalues), both with and without the air modes' mass.
    #[test]
    fn the_lower_hybrid_matches_its_independent_solve() {
        let gas = standard_gas();
        let card = card_drum(&snare_wires_off()).unwrap();
        let mylar = kit_card::shipped().mylar;
        let film = (mylar.2, mylar.2);
        let read = |s: &DrumSpec, f_max| lower_hybrid_hz(s, film, &gas, f_max).unwrap();
        assert!((read(&card, None) - 166.2546).abs() < 2e-3, "{}", read(&card, None));
        assert!((read(&card, Some(8000.0)) - 152.3994).abs() < 2e-3, "{}", read(&card, Some(8000.0)));
        let tuned = retune(card, 1.5);
        assert!((read(&tuned, Some(8000.0)) - 183.5781).abs() < 2e-3, "{}", read(&tuned, Some(8000.0)));
    }

    #[test]
    fn a_fitted_preset_refuses_the_dipole() {
        let mut spec = tom(12.0);
        spec.grid *= 6.0;
        spec.head_dipole = Some(HeadDipole { length_m: 0.37, air_modes_f_max: None });
        let error = drum(&spec, &[]).err().expect("the preset's fitted T60 already lumps its radiation in");
        assert!(error.contains("fitted T60"), "{error}");
    }
}
