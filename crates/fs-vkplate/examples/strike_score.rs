//! Play one structure of a score of strikes and forces through one continuous solve:
//! `strike_score SCORE.tsv NAME OUT.wav [--scale S]`.
//!
//! The score names each structure once and then lists events in time order:
//! ```text
//! frankensim.strike-score.v1
//! seconds<TAB>12.5
//! piece<TAB>NAME<TAB>rig<TAB>DESCRIPTION.tsv      a struck vessel (fs_vkplate::vessel::Rig)
//! piece<TAB>NAME<TAB>kit<TAB>PRESET               a drum or cymbal on its sourced cards (`fs_vkplate::kit_cards`)
//! strike<TAB>TIME_S<TAB>NAME<TAB>X_M<TAB>Y_M<TAB>SPEED_M_S[<TAB>LABEL]
//! body<TAB>NAME<TAB>LABEL<TAB>KG,K,ALPHA,MU,M[,RHO,R,L]
//!                                                 what lands in every strike of that label, in place of the piece's own striker: mass, F = K d^ALPHA
//!                                                 (1 + MU d'), patch radius, and for soft matter that lands side on its density, radius and length
//! rim<TAB>TIME_S<TAB>NAME<TAB>X_M<TAB>Y_M<TAB>SPEED_M_S<TAB>LATE_M
//!                                                 a stick swung flat across a drum's hoop: its tip lands at that point, its shaft on
//!                                                 the hoop, from which it still stands LATE_M off (negative: the hoop comes first)
//! force<TAB>TIME_S<TAB>NAME<TAB>FORCE_N<TAB>RAMP_S
//! receiver<TAB>NAME<TAB>X,Y,Z;X,Y,Z...              where it is heard, in place of the points and the floor of its own description
//! floor<TAB>NAME<TAB>X,Y,Z<TAB>NX,NY,NZ             a point of the rigid floor and the way it faces; receivers without it are in open air
//! sound<TAB>NAME<TAB>FILE.f32<TAB>X,Y,Z<TAB>DX,DY,DZ  sound from elsewhere passing over a kit piece: its pressure at that point
//!                                                 [Pa, little-endian f32 at 48 kHz from time zero] and the way it travels
//! set<TAB>NAME<TAB>strand-load<TAB>N_PER_M          how hard the strainer presses a drum's strands on its head
//! set<TAB>NAME<TAB>stands<TAB>free|in-wall  whether sound passes round the drum's rims (free without this row)
//! set<TAB>NAME<TAB>strand-tension<TAB>N[,constant]  how hard it pulls each of them; `constant`: a pull that a bowed strand does not raise
//! set<TAB>NAME<TAB>heads<TAB>N_PER_M,N_PER_M       what the player tuned a drum's struck head and its other head to
//! set<TAB>NAME<TAB>lugs<TAB>P,P,...;P,P,...        how the lugs of the struck head and of the other pull against one another, at equal steps
//! set<TAB>NAME<TAB>stretch<TAB>local|mean      whether a drum's heads stretch where they slope or by one mean over the head (mean without this row)
//! set<TAB>NAME<TAB>frame<TAB>KG,M,HZ,SHARE         let a drum's shell and hoops move: their mass, radius of gyration about an axis across the drum,
//!                                                 frequency on the stand and share of the critical damping there
//! set<TAB>NAME<TAB>solid<TAB>E,NU,RHO,LOSS         another solid for a kit piece's heads and wires, or for its plates, at the same thickness [Pa, 1, kg/m^3, 1]
//! set<TAB>NAME<TAB>striker<TAB>KG,K,ALPHA,MU,M      another striker on a kit piece: mass, F = K d^ALPHA (1 + MU d'), patch radius
//! set<TAB>NAME<TAB>air-loss<TAB>off                 a plate without the loss of the sound its own modes send out
//! set<TAB>NAME<TAB>short-waves<TAB>SCALE,HZ       a plate's waves its grid cannot carry, as the modes of its grid at SCALE, up to HZ
//! set<TAB>NAME<TAB>dimple<TAB>M                    another radius of the stick's patch, whose dent the grid may be too coarse to hold; 0 for none
//! set<TAB>NAME<TAB>passes<TAB>whole                 every shape summed over the whole grid, for the bits of the plain sums
//! set<TAB>NAME<TAB>clock<TAB>HZ                    the slowest clock the solver may choose, as a player on a coarse grid does
//! set<TAB>NAME<TAB>gas<TAB>RECORD                  what fills and surrounds a vessel (`fs_vkplate::live::gas_record`), in place of the standard atmosphere
//! set<TAB>NAME<TAB>air-reach<TAB>X                  how far up the standing waves inside are kept: waves across a kit drum, Hz in a vessel
//! ```
//! Receivers and floor are given in the structure's own frame: origin at the centre of the struck surface, z out of it.
//! Every event falls on its own output frame and acts on whatever the structure is still doing.
//! The file holds the pressure in Pa at each receiver of the description, one channel each, without gain. `--scale` coarsens the grid, as the
//! browser does, to compare the two. `--hoop J` sets the loss compliance of the drums' hoops. `--probes DIR` also records what the view draws (see `Probes`);
//! it reads the solved state between frames and changes nothing in it.
//!
//! A solve too long for one sitting is made in parts. `--until SECONDS --keep FILE` stops before that time's events and writes down
//! everything that has happened (`fs_vkplate::suspended`); the same command with `--from FILE` takes it up there, to the end or to
//! another `--until`. The sounds of the parts, and their pictures, one after the other are those of the whole, bit for bit.
use fs_vkplate::carried_frame::StiffFrame;
use fs_vkplate::cylinder::{Cylinder, CylinderAirMode};
use fs_vkplate::kit::OUT_RATE;
use fs_vkplate::live::{Live, Striker};
use fs_vkplate::passing_wave::PlaneWave;
use fs_vkplate::shaft::{Z5A_GRIP_M, Z5A_PROFILE, Z5A_TIP_CONTACT_M};
use fs_vkplate::swung_rod::{FreeRod, Rod, Touch};
use fs_vkplate::{Contact, plane};
use fs_vkplate::revolved_air::{RevolvedMode, RevolvedWall};
use fs_vkplate::suspended::Carry;
use fs_vkplate::vessel::{FarEnd, Rig};
use std::io::Write;
use std::time::Instant;

mod drum_cards;

enum Event {
    /// Place, speed and, if the score describes what lands, its place in [`Settings::bodies`].
    Strike(f64, f64, f64, Option<usize>),
    Rim(f64, f64, f64, f64),
    Force(f64, f64),
}

/// Rings and spokes of the polar mesh every moving surface is sampled on.
const RINGS: usize = 24;
const SPOKES: usize = 72;
/// Frames between two pictures of the surfaces (1 kHz), and the frames after each stroke that are
/// all kept (6 ms: a stick's contact and the first crossing of a head).
const PICTURE: usize = 48;
const CLOSE_UP: usize = 288;
/// Radius of the mounting hole the drawn plates have; the mesh starts there.
const HOLE_M: f64 = 0.0065;

/// Read-only observations of one solve, little endian:
/// `NAME.trace.f32`, every 48 kHz frame: largest stick force inside the frame [N], position of the
///   newest stick on its own axis [m], summed force of the other active contacts [N], uniform gas
///   pressure in the cavity [Pa];
/// `NAME.field.f32`, displacement [m, along each body's outward normal] of each surface on the polar mesh, at the
///   frames listed in `NAME.frames.u32`;
/// `NAME.energy.f32`, at every regular picture: kinetic and total energy of the surfaces, energy
///   radiated, heat made in the material by bending, by the film's relaxation and at its edge, and energy lost to
///   measured modal and shape damping [J];
/// `NAME.air.f32`, at the same frames as the displacement: the pressure amplitude [Pa] of each standing wave of the
///   enclosed gas that the JSON lists under `air`. The excess pressure at (r, a, z), z = 0 at the
///   struck surface and -depth at the far end, is the uniform pressure of the trace plus the sum of
///   amplitude * J_m(alpha r / radius) {cos, sin}(m a) cos(p pi z / depth).
///   Behind a curved wall the JSON gives each wave's own table over the vessel's half section in
///   place of J_m and the cosine along the depth (`meridians`).
struct Probes {
    trace: std::io::BufWriter<std::fs::File>,
    field: std::io::BufWriter<std::fs::File>,
    frames: std::io::BufWriter<std::fs::File>,
    energy: std::io::BufWriter<std::fs::File>,
    air: std::io::BufWriter<std::fs::File>,
    /// Interpolation weights of every mesh point, per surface.
    surfaces: Vec<(usize, Vec<Vec<(usize, f64)>>)>,
    stick: Vec<(usize, usize, f64)>,
    tip: Option<usize>,
    close_until: usize,
    /// Radiated so far by the net volume the surfaces move [J]; the solver keeps no account of this part.
    volume_radiated_j: f64,
}

impl Probes {
    fn open(dir: &str, name: &str, live: &Live, held: bool, inner: f64, air: Option<&Enclosed>) -> std::io::Result<Probes> {
        std::fs::create_dir_all(dir)?;
        let file = |kind: &str| std::fs::File::create(format!("{dir}/{name}.{kind}")).map(std::io::BufWriter::new);
        let ins = live.instrument();
        let surfaces: Vec<(usize, Vec<Vec<(usize, f64)>>)> = (0..ins.bodies.len())
            .filter(|&i| ins.bodies[i].radiates && ins.bodies[i].nodes() > 1 && ins.bodies[i].short_wave_hz().is_empty())
            .map(|i| {
                let b = &ins.bodies[i];
                let mut points = vec![];
                for ring in 0..RINGS {
                    let r = if inner > 0.0 { inner + (live.radius - inner) * ring as f64 / (RINGS - 1) as f64 }
                        else { live.radius * (ring + 1) as f64 / RINGS as f64 };
                    for spoke in 0..SPOKES {
                        let (sin, cos) = (std::f64::consts::TAU * spoke as f64 / SPOKES as f64).sin_cos();
                        points.push(weights(b, r * cos, r * sin, held));
                    }
                }
                if inner == 0.0 { points.push(weights(b, 0.0, 0.0, held)); }
                (i, points)
            })
            .collect();
        let names: Vec<String> = surfaces.iter().map(|(i, _)| format!("{:?}", ins.bodies[*i].name)).collect();
        let facing: Vec<String> = surfaces.iter().map(|(i, _)| ins.bodies[*i].facing.to_string()).collect();
        // The solver keeps its own list of these waves; the one written here must be the same list.
        let kept: usize = ins.air_modes.iter().map(|a| a.kappa.len()).sum();
        let listed = air.map_or(0, Enclosed::waves);
        if kept != listed {
            return Err(std::io::Error::other(format!("{name}: the solve keeps {kept} standing waves, the description lists {listed}")));
        }
        let air = air.map_or("null".to_string(), Enclosed::json);
        std::fs::write(format!("{dir}/{name}.json"), format!(
            "{{\"schema\":\"frankensim.strike-probes.v1\",\"piece\":{name:?},\"surfaces\":[{}],\"facing\":[{}],\"rings\":{RINGS},\"spokes\":{SPOKES},\"radius_m\":{},\"inner_m\":{inner},\"picture_frames\":{PICTURE},\"close_up_frames\":{CLOSE_UP},\"stick_kg\":{},\"air\":{air}}}\n",
            names.join(","), facing.join(","), live.radius,
            ins.bodies.iter().rfind(|b| b.name == "striker" && b.nodes() == 1).map_or(0.0, |b| b.mass[0])))?;
        Ok(Probes { trace: file("trace.f32")?, field: file("field.f32")?, frames: file("frames.u32")?, energy: file("energy.f32")?,
            air: file("air.f32")?, surfaces, stick: vec![], tip: None, close_until: 0, volume_radiated_j: 0.0 })
    }

    /// What the next part's pictures need of this one's, out or in.
    fn pass_on(&mut self, c: &mut Carry) -> Result<(), String> {
        let mut tip = self.tip.map_or(0, |tip| tip + 1);
        for x in [&mut self.close_until, &mut tip] { c.count(x)?; }
        self.tip = tip.checked_sub(1);
        c.real(&mut self.volume_radiated_j)?;
        let mut stick: Vec<f64> = self.stick.iter().flat_map(|&(body, node, a)| [body as f64, node as f64, a]).collect();
        c.list(&mut stick)?;
        self.stick = stick.chunks_exact(3).map(|at| (at[0] as usize, at[1] as usize, at[2])).collect();
        Ok(())
    }

    /// `stick` moves the newest stick's tip; `tip` is its contact when it is not the usual striker's.
    fn struck(&mut self, stick: Vec<(usize, usize, f64)>, tip: Option<usize>, frame: usize) {
        self.stick = stick;
        self.tip = tip.or(self.tip);
        self.close_until = frame + CLOSE_UP;
    }

    fn record(&mut self, live: &Live, frame: usize) -> std::io::Result<()> {
        let ins = live.instrument();
        let gas = ins.gas();
        let inner: f64 = ins.contacts.iter()
            .filter(|c| c.active && !c.b.iter().any(|t| ins.bodies[t.0].name == "striker"))
            .map(|c| c.force).sum();
        let cavity = ins.cavities.first().map_or(0.0, |c| {
            let swept: f64 = c.heads.iter().map(|&h| { let b = &ins.bodies[h]; b.w.iter().sum::<f64>() * b.h * b.h }).sum();
            -gas.density * gas.sound_speed.powi(2) / c.volume * (swept + c.port.as_ref().map_or(0.0, |p| p.x))
        });
        let tip: f64 = self.stick.iter().map(|&(body, node, a)| a * ins.bodies[body].w[node]).sum();
        let force = self.tip.map_or(live.force, |c| live.force.max(ins.contacts[c].force));
        for value in [force, tip, inner, cavity] { self.trace.write_all(&(value as f32).to_le_bytes())?; }
        let k = 1.0 / ins.rate;
        for source in &ins.rads {
            let flow: f64 = source.bodies.iter().map(|&i| {
                let b = &ins.bodies[i];
                b.w.iter().zip(&b.wp).map(|(w, p)| w - p).sum::<f64>() / k * b.h * b.h
            }).sum();
            self.volume_radiated_j += source.resistance * flow * flow / 48_000.0;
        }
        let regular = frame.is_multiple_of(PICTURE);
        if regular || frame < self.close_until {
            self.frames.write_all(&(frame as u32).to_le_bytes())?;
            for (body, points) in &self.surfaces {
                let w = &ins.bodies[*body].w;
                for point in points {
                    let z: f64 = point.iter().map(|&(i, a)| a * w[i]).sum();
                    self.field.write_all(&(z as f32).to_le_bytes())?;
                }
            }
            for waves in &ins.air_modes {
                for amplitude in &waves.y { self.air.write_all(&(*amplitude as f32).to_le_bytes())?; }
            }
        }
        if regular {
            let mut sums = [0.0f64; 5];
            for (body, _) in &self.surfaces {
                let b = &ins.bodies[*body];
                sums[0] += b.w.iter().zip(&b.wp).zip(&b.mass).map(|((w, p), m)| 0.5 * m * ((w - p) / k).powi(2)).sum::<f64>();
                sums[1] += b.discrete_energy(k);
                sums[2] += b.head_radiated_j();
                sums[3] += b.bending_loss_dissipated_j() + b.film_heat_j() + b.edge_heat_j();
                sums[4] += b.modal_loss_dissipated_j() + b.shape_damping_dissipated_j();
            }
            sums[2] += self.volume_radiated_j + ins.mutual_radiated_j() + ins.paired_radiated_j() + ins.rad_dipole.as_ref().map_or(0.0, |d| d.radiated_j);
            for value in sums { self.energy.write_all(&(value as f32).to_le_bytes())?; }
        }
        Ok(())
    }
}

/// Bilinear weights of a point of a surface's grid. Beyond the last node a held edge stands still;
/// a free edge moves with its nearest node.
fn weights(b: &fs_vkplate::Body, x: f64, y: f64, held: bool) -> Vec<(usize, f64)> {
    let (gx, gy) = ((x / b.h).floor(), (y / b.h).floor());
    let (fx, fy) = (x / b.h - gx, y / b.h - gy);
    let mut out: Vec<(usize, f64)> = [(0.0, 0.0, (1.0 - fx) * (1.0 - fy)), (1.0, 0.0, fx * (1.0 - fy)), (0.0, 1.0, (1.0 - fx) * fy), (1.0, 1.0, fx * fy)]
        .into_iter()
        .filter_map(|(i, j, a)| b.node_at((gx + i) * b.h, (gy + j) * b.h).map(|n| (n, a)))
        .collect();
    if !held {
        let total: f64 = out.iter().map(|t| t.1).sum();
        if total > 1e-6 { for t in &mut out { t.1 /= total; } }
        else { out = b.footprint(x, y, 0.0); }
    }
    out
}

fn refuse(message: impl std::fmt::Display) -> ! {
    eprintln!("refused: {message}");
    std::process::exit(1)
}

/// Every cell of a comma-separated list, or a refusal: a cell that is no number is never left out.
fn numbers(list: &str) -> Vec<f64> {
    list.split(',').map(|c| c.trim().parse().ok().filter(|v: &f64| v.is_finite())
        .unwrap_or_else(|| refuse(format!("{c:?} in {list:?} is not a number")))).collect()
}

/// The gas enclosed by a surface pair, and the standing waves the solve keeps in it.
enum Enclosed {
    Straight(Cylinder, Vec<CylinderAirMode>),
    /// A wall that tapers or curves.
    Revolved(RevolvedWall, Vec<RevolvedMode>),
}

/// Points across and down the vessel at which the JSON lists a wave of a wall that is not straight.
const MERIDIAN: usize = 17;

impl Enclosed {
    fn waves(&self) -> usize {
        match self {
            Enclosed::Straight(_, modes) => modes.len(),
            Enclosed::Revolved(_, modes) => modes.len(),
        }
    }

    fn json(&self) -> String {
        let hz = |omega: f64| omega / std::f64::consts::TAU;
        match self {
            Enclosed::Straight(shape, modes) => format!(
                "{{\"radius_m\":{},\"depth_m\":{},\"waves\":[{}]}}", shape.radius, shape.depth,
                modes.iter().map(|w| format!("[{},{},{},{},{:.4}]", w.m, w.p, u8::from(w.sine), w.alpha, hz(w.omega)))
                    .collect::<Vec<_>>().join(",")),
            Enclosed::Revolved(wall, modes) => {
                let radius = |depth: f64| {
                    let s = wall.stations();
                    let i = s.partition_point(|p| p.0 < depth).clamp(1, s.len() - 1);
                    s[i - 1].1 + (s[i].1 - s[i - 1].1) * (depth - s[i - 1].0) / (s[i].0 - s[i - 1].0)
                };
                let step = 1.0 / (MERIDIAN - 1) as f64;
                let meridian = |w: &RevolvedMode| {
                    let mut cells = vec![];
                    for j in 0..MERIDIAN {
                        let depth = wall.depth() * step * j as f64;
                        for i in 0..MERIDIAN { cells.push(format!("{:.5}", w.meridian(radius(depth) * step * i as f64, depth))); }
                    }
                    format!("[{}]", cells.join(","))
                };
                format!("{{\"radius_m\":{},\"depth_m\":{},\"wall\":[{}],\"meridian_points\":{MERIDIAN},\"waves\":[{}],\"meridians\":[{}]}}",
                    wall.near_radius(), wall.depth(),
                    wall.stations().iter().map(|s| format!("[{},{}]", s.0, s.1)).collect::<Vec<_>>().join(","),
                    modes.iter().map(|w| format!("[{},0,{},0,{:.4}]", w.m, u8::from(w.sine), hz(w.omega))).collect::<Vec<_>>().join(","),
                    modes.iter().map(meridian).collect::<Vec<_>>().join(","))
            }
        }
    }
}

/// A stick that can meet a drum's head with its tip and the hoop with its shaft in one blow.
struct Across {
    stick: FreeRod,
    body: usize,
    tip: usize,
    hoop: usize,
    /// From the drum's centre to the edge of the hoop the shaft lands on [m].
    hoop_radius: f64,
}

/// The top edge of a triple-flanged steel hoop: how far it lies outside the shell, and the outer
/// radius of its bend. Ordinary dimensions, not measured on a drum. The hoop stands still for the length of
/// the blow: a ring of this weight held by ten rods answers with about a tenth of the stick's own velocity.
/// What it receives moves the shell and everything on it, if the score gives them a mass (`frame`).
const HOOP_OUTSIDE_SHELL_M: f64 = 0.005;
const HOOP_BEND_M: f64 = 0.003;
/// Where the hoop meets the shaft in a blow near the middle of a 14 inch head [m from the butt].
const SHAFT_STATION_M: f64 = 0.28;
const HOOP_STEEL: (f64, f64) = (2.0e11, 0.29);
/// The energy hickory loses per radian of bending along its grain: an estimate (dry hardwoods lie
/// between 0.006 and 0.02).
const STICK_LOSS: f64 = 0.01;
/// Bending shapes of the stick are kept up to here [Hz].
const STICK_BAND_HZ: f64 = 9000.0;

impl Across {
    fn attach(ins: &mut fs_vkplate::Instrument, radius: f64) -> Result<Across, String> {
        let shaft = drum_cards::shaft_over_edge(SHAFT_STATION_M, HOOP_BEND_M, HOOP_STEEL)?;
        let rod = Rod { profile: &Z5A_PROFILE, young: shaft.young_along, density: shaft.density, loss_factor: STICK_LOSS };
        let stick = rod.free("striker", STICK_BAND_HZ)?;
        let (mass, centre) = stick.mass();
        let lines: Vec<String> = stick.hz[2..].iter().map(|f| format!("{f:.0}")).collect();
        eprintln!("a stick across the hoop: {:.1} g, balanced {centre:.3} m from its butt, bending at {} Hz; on the hoop K {:.3e} N/m^1.5",
            mass * 1e3, lines.join(", "), shaft.contact.k());
        // The tip meets the head as the ordinary striker's does; that contact is the last one.
        let on_head = ins.contacts.last().ok_or("no striker")?.law;
        let body = ins.add(stick.body.clone());
        let contact = |law| {
            let mut c = Contact::new(vec![], vec![(body, 0, 1.0)], 0.0, law);
            c.active = false;
            c
        };
        ins.contacts.push(contact(on_head));
        ins.contacts.push(contact(shaft.law).crushing(shaft.crush)?);
        let hoop = ins.contacts.len() - 1;
        Ok(Across { stick, body, tip: hoop - 1, hoop, hoop_radius: radius + HOOP_OUTSIDE_SHELL_M })
    }

    fn swing(&self, live: &mut Live, x: f64, y: f64, speed: f64, late: f64) -> Result<(), String> {
        let head = live.instrument().bodies[0].footprint(x, y, 0.0).into_iter().map(|(node, w)| (0, node, w)).collect();
        let station = Z5A_TIP_CONTACT_M - (self.hoop_radius - x.hypot(y));
        let lever = (station - Z5A_GRIP_M) / (Z5A_TIP_CONTACT_M - Z5A_GRIP_M);
        if lever <= 0.0 { return Err(format!("the hoop lies behind the grip for a blow at {x}, {y}")); }
        // The contact on the hoop was made for the shaft's full thickness, which it keeps up to its shoulder.
        let thick = |at: f64| fs_vkplate::shaft::profile_radius_m(&Z5A_PROFILE, at).unwrap_or(0.0);
        if (thick(station) / thick(SHAFT_STATION_M) - 1.0).abs() > 0.1 {
            return Err(format!("a blow at {x}, {y} lays the stick's thin end on the hoop, {station:.3} m from its butt: the contact is made for the shaft"));
        }
        if !live.instrument().frames().is_empty() {
            let out = self.hoop_radius / x.hypot(y).max(1e-9);
            live.push_frame(self.hoop, [x * out, y * out], -1.0)?;
        }
        let mut tip = Touch { contact: self.tip, station: Z5A_TIP_CONTACT_M, surface: head, gap: 0.0 };
        let mut hoop = Touch { contact: self.hoop, station, surface: vec![], gap: 0.0 };
        if late >= 0.0 {
            hoop.gap = late;
            live.swing(&self.stick, self.body, Z5A_GRIP_M, speed, &[tip, hoop])
        } else {
            // The tip is then farther from the head than the shaft was from the hoop, by the lever.
            tip.gap = -late / lever;
            live.swing(&self.stick, self.body, Z5A_GRIP_M, speed * lever, &[hoop, tip])
        }
    }

    /// What moves the tip.
    fn tip(&self) -> Result<Vec<(usize, usize, f64)>, String> {
        Ok(self.stick.at(Z5A_TIP_CONTACT_M)?.into_iter().map(|(shape, w)| (self.body, shape, w)).collect())
    }
}

/// What a score decides about a piece beyond its receivers.
#[derive(Default)]
struct Settings {
    setup: drum_cards::Setup,
    /// A stick laid across the hoop is needed.
    rim: bool,
    sounds: Vec<PlaneWave>,
    /// What lands in the strokes of each label.
    bodies: Vec<(String, Striker)>,
    /// Every shape summed over the whole grid.
    whole_passes: bool,
    /// Another radius of the stick's patch than the card's, for the give the grid lacks under it [m]; 0 for none.
    patch_m: Option<f64>,
    /// What fills and surrounds a vessel, in place of the standard atmosphere.
    gas: Option<fs_vkplate::GasState>,
}

/// A kit piece from the crate's own assembly, with the sounds that reach it from outside and, for a drum,
/// the stick that can lie across its hoop.
fn kit_piece(name: &str, scale: f64, set: &Settings) -> Result<(Live, Option<Enclosed>, Option<Across>), String> {
    let drum_cards::Assembly { mut piece, impact, pull, air, patch_m, short } = drum_cards::assemble(name, scale, &set.setup)?;
    for note in &piece.notes {
        eprintln!("{note}");
    }
    let ins = &mut piece.instrument;
    if set.gas.is_some() { return Err(format!("{name}: another gas is for a described vessel")); }
    if !set.sounds.is_empty() {
        // A plate's short waves are modes, not places: `attach_passing_wave` says what leaving them out costs.
        let heads: Vec<usize> = (0..ins.bodies.len()).filter(|&b| ins.bodies[b].radiates && ins.bodies[b].short_wave_hz().is_empty()).collect();
        for sound in &set.sounds {
            // The score's time zero comes after the static loads have settled.
            for line in ins.attach_passing_wave(PlaneWave { starts: piece.settle, ..sound.clone() }, &heads)? { eprintln!("{line}"); }
        }
    }
    let across = if set.rim {
        if air.is_none() || name == "kick" { return Err(format!("{name} has no hoop to lay a stick across")); }
        Some(Across::attach(ins, impact.radius_m)?)
    } else { None };
    let mut live = Live::from_assembly(piece.instrument, impact, pull, piece.settle)?;
    if let Some(patch) = set.patch_m.or(patch_m).filter(|&patch| patch > 0.0) { live = live.giving_under_patch(patch)?; }
    if let Some(short) = short { live = live.with_short_waves(short)?; }
    Ok((live, air.map(|(shape, waves)| Enclosed::Straight(shape, waves)), across))
}

fn main() {
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    let probes = args.iter().position(|a| a == "--probes").map(|i| {
        if i + 1 >= args.len() { refuse("--probes needs a directory"); }
        args.remove(i);
        args.remove(i)
    });
    let scale = match args.iter().position(|a| a == "--scale") {
        Some(i) if i + 1 < args.len() => {
            let value = args.remove(i + 1);
            args.remove(i);
            value.parse().ok().filter(|s: &f64| s.is_finite() && *s >= 1.0).unwrap_or_else(|| refuse("--scale needs a number of at least 1"))
        }
        _ => 1.0,
    };
    let mut set = Settings::default();
    if let Some(i) = args.iter().position(|a| a == "--hoop").filter(|i| i + 1 < args.len()) {
        let value: Option<f64> = args.remove(i + 1).parse().ok().filter(|j: &f64| j.is_finite() && *j >= 0.0);
        args.remove(i);
        set.setup.hoop_loss = Some(value.unwrap_or_else(|| refuse("--hoop needs a loss compliance in m^2/N, 0 for none")));
    }
    let mut named = |option: &str| args.iter().position(|a| a == option).map(|i| {
        if i + 1 >= args.len() { refuse(format!("{option} needs a value")); }
        args.remove(i);
        args.remove(i)
    });
    let (resumed, until, keep) = (named("--from"), named("--until"), named("--keep"));
    if until.is_some() != keep.is_some() { refuse("--until and --keep belong together"); }
    let until = until.map(|t| t.parse().ok().filter(|t: &f64| t.is_finite() && *t > 0.0).unwrap_or_else(|| refuse("--until needs a time in seconds")));
    let [score, name, out] = args.as_slice() else {
        eprintln!("usage: strike_score SCORE.tsv NAME OUT.wav [--scale S] [--probes DIR] [--hoop M2_PER_N] [--from FILE] [--until SECONDS --keep FILE]");
        std::process::exit(2);
    };
    let text = std::fs::read_to_string(score).unwrap_or_else(|e| refuse(format!("{score}: {e}")));
    let mut lines = text.lines().filter(|l| !l.trim().is_empty() && !l.starts_with('#'));
    if lines.next() != Some("frankensim.strike-score.v1") {
        refuse("the first line must be frankensim.strike-score.v1");
    }
    let mut seconds = None;
    let mut source = None;
    let mut events: Vec<(usize, Event)> = vec![];
    let point = |cell: &str| -> [f64; 3] {
        let axes: Option<Vec<f64>> = cell.split(',').map(|c| c.trim().parse().ok().filter(|x: &f64| x.is_finite())).collect();
        axes.and_then(|a| a.try_into().ok()).unwrap_or_else(|| refuse(format!("{cell:?} is not a point")))
    };
    let mut last = 0.0;
    let (mut described, mut spoken_of) = (std::collections::BTreeSet::new(), std::collections::BTreeSet::new());
    let mut settings: Vec<String> = vec![];
    for line in lines {
        let cells: Vec<&str> = line.split('\t').map(str::trim).collect();
        match cells.as_slice() {
            ["piece", piece, ..] => { described.insert(piece.to_string()); }
            ["receiver" | "floor" | "sound" | "body" | "set", piece, ..] | ["strike" | "rim" | "force", _, piece, ..] => { spoken_of.insert(piece.to_string()); }
            _ => {}
        }
        let number = |i: usize| -> f64 {
            cells.get(i).and_then(|c| c.parse().ok()).filter(|v: &f64| v.is_finite())
                .unwrap_or_else(|| refuse(format!("column {} of {line:?} is not a number", i + 1)))
        };
        match cells[0] {
            "seconds" => seconds = Some(number(1)),
            "piece" if cells.len() >= 4 => {
                if cells[1] == name && source.replace((cells[2].to_string(), cells[3].to_string())).is_some() {
                    refuse(format!("{name} is described twice"));
                }
            }
            "receiver" if cells.len() == 3 => {
                if cells[1] == name { set.setup.receivers = cells[2].split(';').map(point).collect(); }
            }
            "floor" if cells.len() == 4 => {
                if cells[1] == name { set.setup.floor = Some(plane(point(cells[2]), point(cells[3])).unwrap_or_else(|e| refuse(e))); }
            }
            "sound" if cells.len() == 5 => {
                if cells[1] == name {
                    let bytes = std::fs::read(cells[2]).unwrap_or_else(|e| refuse(format!("{}: {e}", cells[2])));
                    if bytes.len() % 4 != 0 { refuse(format!("{} is not a row of f32", cells[2])); }
                    let samples = bytes.chunks_exact(4).map(|b| f64::from(f32::from_le_bytes([b[0], b[1], b[2], b[3]]))).collect();
                    set.sounds.push(PlaneWave { samples, rate: OUT_RATE, starts: 0.0, reference: point(cells[3]), travels: point(cells[4]) });
                }
            }
            "body" if cells.len() == 4 => {
                if cells[1] == name {
                    if !events.is_empty() { refuse(format!("{line:?} comes after strokes of {name}; what strikes is described before them")); }
                    let v = numbers(cells[3]);
                    let body = Striker::from_numbers(&v).unwrap_or_else(|e| refuse(format!("{e}: {line:?}")));
                    if set.bodies.iter().any(|(label, _)| label == cells[2]) { refuse(format!("{} is described twice for {name}", cells[2])); }
                    set.bodies.push((cells[2].to_string(), body));
                }
            }
            "set" if cells.len() == 4 => {
                if cells[1] == name {
                    settings.push(cells[2].to_string());
                    match (cells[2], cells[3]) {
                        ("strand-load", _) => set.setup.strand_load_per_m = Some(number(3)),
                        ("strand-tension", list) => {
                            let (pull, slack) = list.split_once(',').map_or((list, false), |(pull, how)| (pull, how.trim() == "constant"));
                            if list.contains(',') && !slack { refuse(format!("a strand's pull may be followed by \"constant\", not {list:?}")); }
                            set.setup.strand_tension_n = Some(numbers(pull)[0]);
                            set.setup.strands_slack = slack;
                        }
                        ("stands", how) => {
                            if !["free", "in-wall"].contains(&how) { refuse(format!("{name} stands free or in-wall, not {how:?}")); }
                            set.setup.drums_in_wall = how == "in-wall";
                        }
                        ("heads", list) => {
                            set.setup.head_tensions = Some(numbers(list).try_into().unwrap_or_else(|_| refuse(format!("heads are two tensions, not {list:?}"))));
                        }
                        ("lugs", list) => {
                            let heads: Vec<Vec<f64>> = list.split(';').map(numbers).collect();
                            set.setup.head_pulls = heads.try_into().unwrap_or_else(|_| refuse(format!("lugs are two lists of pulls, not {list:?}")));
                        }
                        ("stretch", how) => {
                            if !["local", "mean"].contains(&how) { refuse(format!("heads stretch local or mean, not {how:?}")); }
                            set.setup.heads_stretch_locally = how == "local";
                        }
                        ("frame", list) => {
                            let values = numbers(list);
                            let &[mass_kg, gyration_m, support_hz, support_damping] = values.as_slice() else { refuse("a frame is a mass, a radius of gyration, a frequency and a damping") };
                            set.setup.frame = Some(StiffFrame { mass_kg, gyration_m, support_hz, support_damping });
                        }
                        ("solid", list) => {
                            set.setup.solid = Some(fs_vkplate::materials::ThinSolid::from_numbers(&numbers(list)).unwrap_or_else(|e| refuse(e)));
                        }
                        ("striker", list) => {
                            let values = numbers(list);
                            if values.iter().any(|v| *v < 0.0) { refuse(format!("a striker's numbers are not negative: {list:?}")); }
                            set.setup.striker = Some(values.try_into().unwrap_or_else(|_| refuse(format!("a striker is five numbers, not {list:?}"))));
                        }
                        ("air-loss", "off") => set.setup.plates_silent = true,
                        ("passes", "whole") => set.whole_passes = true,
                        ("dimple", _) => set.patch_m = Some(number(3)),
                        ("clock", _) => set.setup.slowest_clock_hz = Some(number(3)),
                        ("air-reach", _) => set.setup.air_modes_across = Some(number(3)),
                        ("gas", record) => set.gas = Some(fs_vkplate::live::gas_record(record).unwrap_or_else(|e| refuse(e))),
                        ("rim-relief", list) => {
                            set.setup.rim_relief_m = numbers(list);
                        }
                        ("pillow", list) => {
                            let values = numbers(list);
                            if values.iter().any(|v| *v < 0.0) { refuse(format!("a pillow's sizes are not negative: {list:?}")); }
                            set.setup.pillow_m = Some(values.try_into().unwrap_or_else(|_| refuse(format!("a pillow is the radius of its patch and its thickness, not {list:?}"))));
                        }
                        ("rim-loss", _) => set.setup.rim_loss_s_m = Some(number(3)),
                        ("rim-friction", _) => set.setup.rim_friction = Some(number(3)),
                        ("short-waves", list) => {
                            let (fine, hz) = list.split_once(',').unwrap_or_else(|| refuse("short-waves needs SCALE,HZ"));
                            let value = |cell: &str| cell.parse::<f64>().ok().filter(|v| v.is_finite() && *v > 0.0).unwrap_or_else(|| refuse(format!("short-waves: {cell:?} is not a positive number")));
                            set.setup.short_waves = Some((value(fine), value(hz)));
                        }
                        ("sweeps", list) => {
                            let (most, tolerance) = list.split_once(',').and_then(|(a, b)| Some((a.parse().ok()?, b.parse().ok()?)))
                                .unwrap_or_else(|| refuse(format!("sweeps are a count and a tolerance, not {list:?}")));
                            set.setup.sweeps = Some(fs_vkplate::ContactSweeps { most, tolerance });
                        }
                        _ => refuse(format!("no such setting: {line:?}")),
                    }
                }
            }
            kind @ ("strike" | "rim" | "force") if cells.len() >= 5 => {
                let time = number(1);
                if time < last {
                    refuse(format!("events are not in time order at {line:?}"));
                }
                last = time;
                if cells[2] == name {
                    let event = match kind {
                        // A label may only say whose stroke it is. Where bodies are described it names one of them.
                        "strike" => Event::Strike(number(3), number(4), number(5), cells.get(6).and_then(|&label| {
                            let body = set.bodies.iter().position(|b| b.0 == label);
                            if body.is_none() && !set.bodies.is_empty() { refuse(format!("{line:?}: no body {label:?} is described for {name}")); }
                            body
                        })),
                        "rim" => Event::Rim(number(3), number(4), number(5), number(6)),
                        _ => Event::Force(number(3), number(4)),
                    };
                    set.rim |= kind == "rim";
                    events.push(((time * OUT_RATE).round() as usize, event));
                }
            }
            _ => refuse(format!("not a row of a strike score: {line:?}")),
        }
    }
    let seconds = seconds.filter(|s| *s > 0.0 && *s <= 600.0).unwrap_or_else(|| refuse("seconds must lie in (0, 600]"));
    let (kind, source) = source.unwrap_or_else(|| refuse(format!("{name} is not a piece of this score")));
    if let Some(stray) = spoken_of.difference(&described).next() {
        refuse(format!("the score speaks of {stray:?} and has no such piece"));
    }
    let start = Instant::now();
    let mut air = None;
    let mut across = None;
    let mut live = match kind.as_str() {
        "rig" => {
            if let Some(other) = settings.iter().find(|s| !["clock", "air-reach", "passes", "gas"].contains(&s.as_str())) {
                refuse(format!("{name}: {other} is a setting of a kit piece; a vessel has it in its description"));
            }
            if set.setup.hoop_loss.is_some() { refuse(format!("{name}: a vessel's hoop loss is the film.edge_loss of its description, not --hoop")); }
            let text = std::fs::read_to_string(&source).unwrap_or_else(|e| refuse(format!("{source}: {e}")));
            let mut rig = Rig::parse(&text).unwrap_or_else(|e| refuse(e));
            rig.vessel.grid *= scale;
            if !set.setup.receivers.is_empty() {
                rig.receivers.clone_from(&set.setup.receivers);
                rig.floor = None;
            }
            if set.setup.floor.is_some() { rig.floor = set.setup.floor; }
            if !set.sounds.is_empty() || set.rim { refuse(format!("{name}: passing sounds and blows on the hoop are for a kit piece")); }
            if let Some(hz) = set.setup.slowest_clock_hz { rig.slowest_clock_hz = hz; }
            if let (Some(own), Some(hz)) = (rig.vessel.cavity_cutoff_hz, set.setup.air_modes_across) { rig.vessel.cavity_cutoff_hz = Some(own.min(hz)); }
            let gas = set.gas.unwrap_or_else(fs_vkplate::standard_gas);
            if let Some(cutoff) = rig.vessel.cavity_cutoff_hz {
                air = Some(match &rig.vessel.wall {
                    None => {
                        let shape = Cylinder { radius: rig.vessel.radius, depth: rig.vessel.depth };
                        let modes = shape.modes(gas.sound_speed, cutoff).unwrap_or_else(|e| refuse(e));
                        Enclosed::Straight(shape, modes)
                    }
                    Some(wall) => {
                        let open = rig.vessel.far_end == FarEnd::Open;
                        Enclosed::Revolved(wall.clone(), wall.modes(gas.sound_speed, cutoff, open).unwrap_or_else(|e| refuse(e)))
                    }
                });
            }
            rig.live(gas)
        }
        "kit" => kit_piece(&source, scale, &set).map(|(live, enclosed, stick)| {
            air = enclosed;
            across = stick;
            live
        }),
        other => Err(format!("{other} is neither rig nor kit")),
    }
    .unwrap_or_else(|e| refuse(e));
    if !set.whole_passes { live = live.folding_mirrors(); }
    for (label, body) in &set.bodies { live.add_striker(*body).unwrap_or_else(|e| refuse(format!("{label}: {e}"))); }
    let built = start.elapsed().as_secs_f64();
    // `Live` holds a pointer's strokes inside its reach without a word; a score's must lie there.
    let mut moved_in = 0;
    for (_, event) in &events {
        if let Event::Strike(x, y, speed, _) = *event {
            let out = x.hypot(y);
            if !(out <= live.radius && speed > 0.0 && speed <= 12.0) {
                refuse(format!("{name}: a stroke at {speed} m/s, {out:.4} m from the middle; it takes up to 12 m/s within {} m", live.radius));
            }
            moved_in += usize::from(out > 0.97 * live.radius);
        }
    }
    if moved_in > 0 { eprintln!("{name}: {moved_in} strokes on the last 3 % of its radius land just inside them"); }
    let nodes: usize = live.instrument().bodies.iter().map(|b| b.nodes()).sum();
    // The causal decimator's delay is a property of the receiver's clock, not of the sound.
    let delay = live.filter_latency_frames();
    let frames = (seconds * OUT_RATE).round() as usize;
    let receivers = live.instrument().mics.len();
    // Where this part begins and ends, in frames of the solve; the sound comes out `delay` frames later.
    let last = frames + delay;
    let end = until.map_or(last, |t| ((t * OUT_RATE).round() as usize).min(last));
    let mut probes = probes.map(|dir| {
        let plate = matches!(source.as_str(), "hihat" | "splash" | "crash" | "ride");
        // A plate on a stand moves at its edge and has a hole; every other surface here is a held film.
        Probes::open(&dir, name, &live, !plate, if plate { HOLE_M } else { 0.0 }, air.as_ref()).unwrap_or_else(|e| refuse(e))
    });
    let mut begin = 0;
    if let Some(file) = &resumed {
        let whole = std::fs::read(file).unwrap_or_else(|e| refuse(format!("{file}: {e}")));
        // The solve's own record comes first, its length before it; then what this program remembers.
        let length = whole.get(..8).and_then(|b| b.try_into().ok()).map(u64::from_le_bytes).and_then(|n| usize::try_from(n).ok());
        let (solve, rest) = length.and_then(|n| whole.get(8..)?.split_at_checked(n)).unwrap_or_else(|| refuse(format!("{file} is no kept solve")));
        live.take_up(solve.to_vec()).unwrap_or_else(|e| refuse(format!("{file}: {e}")));
        let mut c = Carry::back(rest.to_vec()).unwrap_or_else(|e| refuse(format!("{file}: {e}")));
        let mut pictured = probes.is_some();
        c.count(&mut begin).and_then(|()| c.flag(&mut pictured)).unwrap_or_else(|e| refuse(e));
        if pictured != probes.is_some() { refuse("pictures are made of every part or of none"); }
        if let Some(p) = &mut probes { p.pass_on(&mut c).unwrap_or_else(|e| refuse(e)); }
        c.done().unwrap_or_else(|e| refuse(format!("{file}: {e}")));
    }
    if begin >= end { refuse(format!("nothing to solve from frame {begin} to {end}")); }
    let written = end.saturating_sub(begin.max(delay));
    if frames == 0 || u32::try_from(36 + 4 * receivers * frames).is_err() { refuse(format!("{receivers} channels of {frames} samples are no float32 WAV")); }
    // The sound goes to the disk as it is solved, so a long take heard at many points stays small in memory. The file
    // has its own name only once it is whole.
    let part = format!("{out}.part");
    let file = std::fs::File::create(&part).unwrap_or_else(|e| refuse(format!("{part}: {e}")));
    let mut sound = std::io::BufWriter::new(file);
    sound.write_all(&fs_vkplate::wav_f32_header(receivers, written, OUT_RATE as u32)).unwrap_or_else(|e| refuse(e));
    let mut peak = 0.0f64;
    let mut advance = |live: &mut Live, probes: &mut Option<Probes>, from: usize, to: usize| {
        for at in from..to {
            let mut first = [0.0f32];
            live.read_pressure(&mut first).unwrap_or_else(|e| refuse(format!("at {at}: {e}")));
            if at >= delay {
                let mut channels = 0;
                for p in std::iter::once(f64::from(first[0])).chain(live.other_pressures()) {
                    // f64::max ignores NaN, and a finite f64 can overflow in the WAV.
                    if !(p as f32).is_finite() { refuse(format!("invalid float32 output at channel {channels}, frame {}", at - delay)); }
                    peak = peak.max(p.abs());
                    sound.write_all(&(p as f32).to_le_bytes()).unwrap_or_else(|e| refuse(e));
                    channels += 1;
                }
                if channels != receivers { refuse(format!("{channels} of {receivers} points were heard at {at}")); }
            }
            if let Some(p) = probes { p.record(live, at).unwrap_or_else(|e| refuse(e)); }
        }
    };
    let mut at = begin;
    for (frame, event) in &events {
        if *frame < begin { continue; }
        if *frame >= frames.min(end) {
            break;
        }
        advance(&mut live, &mut probes, at, *frame);
        at = *frame;
        match *event {
            Event::Strike(x, y, speed, body) => {
                match body {
                    Some(kind) => live.strike_by(kind, x, y, speed).unwrap_or_else(|e| refuse(format!("at {at}: {e}"))),
                    None => live.strike(x, y, speed),
                }
                let stick = live.instrument().strikes.last().map(|s| vec![(s.striker, 0, 1.0)]);
                if let Some(p) = &mut probes { p.struck(stick.unwrap_or_default(), None, at); }
            }
            Event::Rim(x, y, speed, late) => {
                let stick = across.as_ref().unwrap_or_else(|| refuse("no stick for the hoop"));
                stick.swing(&mut live, x, y, speed, late).unwrap_or_else(|e| refuse(format!("at {at}: {e}")));
                if let Some(p) = &mut probes { p.struck(stick.tip().unwrap_or_else(|e| refuse(e)), Some(stick.tip), at); }
            }
            Event::Force(force, ramp) => live.schedule_force(force, ramp).unwrap_or_else(|e| refuse(e)),
        }
    }
    advance(&mut live, &mut probes, at, end);
    if let Some(file) = &keep {
        let solve = live.suspend().unwrap_or_else(|e| refuse(e));
        let mut c = Carry::out();
        let (mut end, mut pictured) = (end, probes.is_some());
        c.count(&mut end).and_then(|()| c.flag(&mut pictured)).unwrap_or_else(|e| refuse(e));
        if let Some(p) = &mut probes { p.pass_on(&mut c).unwrap_or_else(|e| refuse(e)); }
        let whole = [&(solve.len() as u64).to_le_bytes()[..], &solve, &c.done().unwrap_or_else(|e| refuse(e))].concat();
        std::fs::write(file, whole).unwrap_or_else(|e| refuse(format!("{file}: {e}")));
    }
    sound.flush().and_then(|()| std::fs::rename(&part, out)).unwrap_or_else(|e| refuse(format!("{out}: {e}")));
    let wall = start.elapsed().as_secs_f64() - built;
    eprintln!(
        "{name}: {} strokes, {nodes} nodes at {:.0} kHz, built in {built:.1} s; {:.3} s solved in {wall:.1} s ({:.1}x real time); peak {peak:.3} Pa",
        live.strokes,
        live.instrument().rate / 1e3,
        (end - begin) as f64 / OUT_RATE,
        wall * OUT_RATE / (end - begin) as f64,
    );
}
