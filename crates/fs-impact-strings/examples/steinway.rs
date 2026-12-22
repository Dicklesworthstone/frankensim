//! Record the solver's *inputs* to radiation, its centre microphone and the
//! contact that set each string moving. No PCM operations. All streams use
//! the same zero-based 48 kHz clock and little endian floats, in SI units.
//!
//! steinway BOARD.bin PERFORMANCE.csv SECONDS NEW_DIRECTORY [options]
//!     --felt-pack | --rt-contact | --voiced | --elastic-impact
//!     --tune, --axial, --una-corda, --dry
//!     --seat FILE.csv  optional rows of key, gap for each member [m], no header
//!     --bank HZ, --modes N, --scale FILE.csv, --sound-only, --wire-packs DIR
//!       The wire pack permits retuning and afterlengths on the same
//!       RT-0425 speaking scale. It supplies its own line mass and EI.
//!     --lateral HZ, --band HZ, --axial [--longitudinal HZ] | --string-stretching FILE
//!     --wake RATIO  optional dormancy bound for either extension model
//!     --checkpoint finishes at the next complete, impact-free receiver block
//!       at or after SECONDS and saves motion.bin. --resume motion.bin
//!       starts a new directory there. SECONDS is always the absolute end.
//!     --guided uses the concert guide and accepts sampled support events
//!       (fraction of full stroke) and rail travel after lost motion.
//!     --shank FILE with area, second moment, density, Young and shear
//!       moduli, shear factor and damping ratio, space separated in SI.
//!       Optionally append length, head offset and drive station in metres.
//!
//! See tools/steinway_player.py for event units. Each observation follows step
//! n, including for n = 0. Never seek the solver to the middle of a phrase.
use fs_impact_strings::kernel::continuation::Recording;
use fs_impact_strings::{Config, Description, LivePiano, preparation, refmods::geometry, stretch};
use std::{
    env, fs,
    io::{BufWriter, Read, Write},
    path::Path,
    time::Instant,
};

const HZ: u32 = 48_000;
const INTERVAL: u32 = HZ / 120;
type Failure = Box<dyn std::error::Error>;

fn stream(dir: &Path, name: &str) -> std::io::Result<BufWriter<fs::File>> {
    fs::File::create_new(dir.join(name)).map(|f| BufWriter::with_capacity(1 << 20, f))
}

fn fields(w: &mut impl Write, row: &[f64]) -> std::io::Result<()> {
    for &v in row {
        w.write_all(&(v as f32).to_le_bytes())?;
    }
    Ok(())
}

struct Observation {
    board: BufWriter<fs::File>,
    contacts: BufWriter<fs::File>,
    frames: BufWriter<fs::File>,
    guides: Option<BufWriter<fs::File>>,
    velocity: Vec<f64>,
    snapshot: Vec<f32>,
    flight: Vec<u8>,
}

impl Observation {
    fn open(dir: &Path, desc: &Description, guided: bool) -> Result<Self, Failure> {
        // Quadrature rows of x,y,z,area, followed by the mode shapes. The
        // velocity file is in precisely THIS basis, including Ritz modes.
        let mut surface = stream(dir, "surface.f32")?;
        for cell in &desc.surface {
            fields(&mut surface, &cell.position_m)?;
            fields(&mut surface, &[cell.area_m2])?;
            fields(&mut surface, &cell.mode_shape)?;
        }
        surface.flush()?;
        let mut modes = stream(dir, "modes.f32")?;
        for b in &desc.board {
            fields(&mut modes, &[b.frequency_hz, b.damping_ratio])?;
            fields(&mut modes, &b.bridge)?;
        }
        modes.flush()?;
        Ok(Self {
            board: stream(dir, "velocity.f32")?,
            contacts: stream(dir, "strikes.raw")?,
            frames: stream(dir, "strings.f32")?,
            guides: guided.then(|| stream(dir, "guides.f32")).transpose()?,
            velocity: vec![0.; desc.board.len()],
            snapshot: Vec::new(),
            flight: Vec::new(),
        })
    }

    fn record(&mut self, n: u32, piano: &mut LivePiano) -> Result<(), Failure> {
        piano.board_velocities(&mut self.velocity)?;
        fields(&mut self.board, &self.velocity)?;
        if n.is_multiple_of(INTERVAL) {
            if let Some(out) = &mut self.guides {
                for key in 21..=108 {
                    let h = piano.damper_height_m(key).unwrap_or(0.) as f32;
                    out.write_all(&h.to_le_bytes())?;
                }
            }
            piano.snapshot(&mut self.snapshot);
            for &x in &self.snapshot {
                self.frames.write_all(&x.to_le_bytes())?;
            }
        }
        for i in (0..self.flight.len()).rev() {
            let key = self.flight[i];
            let p = piano.strike_probe(key).ok_or("lost a hammer in flight")?;
            self.contacts.write_all(&n.to_le_bytes())?;
            self.contacts
                .write_all(&[key, p.members as u8, u8::from(p.flying), 0])?;
            fields(
                &mut self.contacts,
                &[
                    p.crown_m,
                    p.speed_m_s,
                    p.jack_m,
                    p.bridge_m,
                    p.bridge_m_s,
                    p.spring_n,
                ],
            )?;
            fields(&mut self.contacts, &p.force_n)?;
            fields(&mut self.contacts, &p.wire_m)?;
            fields(&mut self.contacts, &p.elastic_m)?;
            if !p.flying {
                self.flight.swap_remove(i);
            }
        }
        Ok(())
    }

    fn finish(mut self) -> std::io::Result<()> {
        self.board.flush()?;
        self.contacts.flush()?;
        if let Some(mut guides) = self.guides { guides.flush()?; }
        self.frames.flush()
    }
}

fn main() -> Result<(), Failure> {
    let args: Vec<_> = env::args().skip(1).collect();
    if args.len() < 4 {
        return Err("expected BOARD.bin PERFORMANCE.csv SECONDS NEW_DIRECTORY [options]".into());
    }
    let seconds = args[2].parse::<f64>()?;
    if !seconds.is_finite() || seconds <= 0.0 || seconds > 600.0 {
        return Err("expected 0 < duration <= 600 s".into());
    }
    let count = (seconds * f64::from(HZ)).round() as u32;
    let dir = Path::new(&args[3]);
    let mut cfg = Config::live(HZ);
    cfg.max_courses = 88;
    cfg.max_dynamic_modes = 50_000;
    cfg.course_mode_budget = 400;
    cfg.full_scale_pa = 32.;
    cfg.rt0425_string_damping = true;
    cfg.silent_bank_hz = 600.;
    cfg.active_coefficients = true;
    cfg.partitioned_receiver = true;
    let (mut tune, mut axial, mut shift, mut dry, mut observe) = (false, false, false, false, true);
    let (mut longitudinal, mut wake) = (None, None);
    let mut stretching = None;
    let mut checkpoint = false;
    let mut resume = None;
    let mut scale = None;
    let mut seat = None;
    let mut wire = None;
    let mut flags = args[4..].iter();
    while let Some(flag) = flags.next() {
        match flag.as_str() {
            "--checkpoint" => checkpoint = true,
            "--resume" if resume.is_none() => {
                resume = Some(flags.next().ok_or("missing motion file")?)
            }
            "--seat" if seat.is_none() => seat = Some(flags.next().ok_or("missing seat file")?),
            "--guided" => cfg.damper_guide = Some(fs_impact_strings::concert_guide()),
            "--voiced" | "--elastic-impact" => {
                if cfg.compression_series.is_some() {
                    return Err("select one felt law".into());
                }
                cfg.compression_series = Some(if flag == "--voiced" {
                    fs_impact_strings::voiced_felt()
                } else {
                    include!("../../../data/instruments/descriptions/piano/elastic-impact.rs")
                });
            }
            "--felt-pack" => cfg.felt_pack_hammers = true,
            "--rt-contact" => {
                cfg.rt0425_hammer_stiffness = true;
                cfg.rt0425_hammer_dissipation = true;
            }
            "--tune" => tune = true,
            "--axial" => axial = true,
            "--string-stretching" if stretching.is_none() => {
                stretching = Some(fs::read_to_string(
                    flags.next().ok_or("missing stretching file")?,
                )?);
            }
            "--longitudinal" => {
                longitudinal = Some(flags.next().ok_or("missing longitudinal frequency")?.parse()?)
            }
            "--wake" => wake = Some(flags.next().ok_or("missing wake ratio")?.parse()?),
            "--band" => cfg.partial_band_hz = flags.next().ok_or("missing partial band")?.parse()?,
            "--lateral" => {
                cfg.lateral_bank_hz = flags.next().ok_or("missing lateral band")?.parse()?
            }
            "--una-corda" => shift = true,
            "--dry" => dry = true,
            "--sound-only" => observe = false,
            "--bank" => {
                cfg.silent_bank_hz = flags.next().ok_or("missing bank frequency")?.parse()?
            }
            "--modes" => {
                cfg.course_mode_budget = flags.next().ok_or("missing mode count")?.parse()?
            }
            "--scale" => scale = Some(fs::read_to_string(flags.next().ok_or("missing scale")?)?),
            "--shank" if cfg.hammer_shank.is_none() => {
                let spec = fs::read_to_string(flags.next().ok_or("missing shank")?)?;
                let parts = spec
                    .split_whitespace()
                    .map(str::parse::<f64>)
                    .collect::<Result<Vec<_>, _>>()?;
                let [
                    area_m2,
                    inertia_m4,
                    density_kg_m3,
                    young_pa,
                    shear_pa,
                    shear_factor,
                    damping_ratio,
                    ref dimensions @ ..,
                ] = parts[..]
                else {
                    return Err("expected seven or ten shank fields".into());
                };
                use fs_impact_strings::refmods::shank::Geometry;
                let mut link = Geometry {
                    area_m2,
                    inertia_m4,
                    density_kg_m3,
                    young_pa,
                    shear_pa,
                    shear_factor,
                    damping_ratio,
                    ..fs_impact_strings::refmods::course_cards::link_geometry()
                };
                match dimensions {
                    [] => (),
                    &[length, offset, drive] => {
                        link.length_m = length;
                        link.head_offset_m = offset;
                        link.jack_station_m = drive;
                    }
                    _ => return Err("expected all three shank dimensions".into()),
                }
                cfg.hammer_shank = Some(link);
            }
            "--wire-packs" => {
                let root = Path::new(flags.next().ok_or("missing pack directory")?);
                let steel = fs::read(
                    root.join("steel-music-wire-string-heptonstall-ligo-p1400229.fsmatpk"),
                )?;
                let copper = fs::read(root.join("copper-pure-nbs-c447-string-wrap.fsmatpk"))?;
                let strength =
                    fs::read(root.join("steel-music-wire-min-strength-qq-w-470b.fsmatpk"))?;
                let sections = include_str!("../../../apps/instrument-lab/engine-piano/data/constructions/steel-copper-wound-rt0425.csv");
                let point =
                    preparation::materials::operating_point("T", 293.15, "frequency", 1000.)?;
                let bound = preparation::materials::StringMaterials::from_packs(
                    &[&steel, &copper, &strength],
                    sections,
                    &point,
                    "bending_loss_tangent",
                )?;
                wire = Some(std::sync::Arc::new(bound));
                cfg.rt0425_string_damping = false;
            }
            _ => return Err(format!("unknown option {flag}").into()),
        }
    }
    if cfg.rt0425_hammer_stiffness && cfg.felt_pack_hammers {
        return Err("select one felt law".into());
    }
    let courses = geometry::read_scale(fs_impact_strings::kernel::SCALE_CSV)?;
    let mut desc = Description::from_offline_board(courses, &fs::read(&args[0])?)?;
    if axial && stretching.is_some() {
        return Err("choose a stretching file or the plain-steel estimate".into());
    }
    if !axial && longitudinal.is_some() {
        return Err(
            "--longitudinal requires --axial, a stretching file declares its own band".into(),
        );
    }
    let extension = axial || stretching.is_some();
    if !extension && wake.is_some() {
        return Err("--wake requires --axial or --string-stretching".into());
    }
    if wire.is_some() && extension {
        return Err("this wire construction requires the transverse formulation".into());
    }
    if wire.is_some()
        && let Some(text) = &scale
    {
        let edited = geometry::read_scale(text)?;
        if edited.len() != desc.courses.len()
            || edited.iter().zip(&desc.courses).any(|(a, b)| {
                a.midi != b.midi
                    || a.unison != b.unison
                    || a.length_m != b.length_m
                    || a.linear_density_kg_m != b.linear_density_kg_m
                    || a.flexural_rigidity_nm2 != b.flexural_rigidity_nm2
            })
        {
            return Err("wire pack core diameters require the RT-0425 speaking scale".into());
        }
    }
    let tuning = if tune {
        Some(preparation::Tuning::new(
            440.,
            [0., 1., 0., 0.],
            [1., 0., 0., 0.],
            None,
        )?)
    } else {
        None
    };
    let prep =
        preparation::prepare_with_materials(&mut desc, scale.as_deref(), tuning, wire.as_deref())?;
    println!("{}", prep.json());
    if extension {
        cfg.string_stretching = Some(stretching.unwrap_or_else(|| {
            stretch::plain_steel_waves_spec(
                &desc.courses,
                longitudinal.unwrap_or(10_000.),
                0.01,
                0.05,
            )
        }));
        cfg.stretch_dormancy_ratio = wake.unwrap_or(1e-6);
    }
    let mut piano = if let Some(wire) = wire {
        let mut words =
            fs_impact_strings::refmods::steinway_d::ENVIRONMENT_RECORD.split_ascii_whitespace();
        let gas = fs_material::gas_species::input::read_gas_record(&mut words, None, None)
            .map_err(|e| format!("environment record: {e}"))?;
        LivePiano::new_with_materials(&desc, cfg, *gas.state(), wire)?
    } else {
        LivePiano::new(&desc, cfg)?
    };
    if let Some(path) = seat {
        let mut seen = std::collections::BTreeSet::new();
        for line in fs::read_to_string(path)?.lines() {
            let mut fields = line.split(',');
            let key: u8 = fields.next().ok_or("missing key")?.parse()?;
            if !seen.insert(key) { return Err(format!("duplicate seat {key}").into()); }
            let gaps = fields.map(str::parse).collect::<Result<Vec<f64>, _>>()?;
            piano.seat_contacts(key, &gaps)?;
        }
        if seen.is_empty() { return Err("empty seat file".into()); }
    }
    piano.set_una_corda(shift);
    let description = fs_impact_strings::describe(&piano);
    println!("{description}");
    let text = fs::read_to_string(&args[1])?;
    let mut events = Vec::new();
    for line in text.lines().skip(1) {
        let row = line.split(',').collect::<Vec<_>>();
        let [at, kind, key, value] = row.as_slice() else {
            return Err(format!("invalid event {line}").into());
        };
        events.push((
            at.parse::<u32>()?,
            *kind,
            key.parse::<u8>()?,
            value.parse::<f64>()?,
        ));
    }
    if events.is_empty() || events.windows(2).any(|w| w[0].0 > w[1].0) {
        return Err("empty or unordered performance".into());
    }
    // Local continuation requires the same executable, prepared model
    // and complete score. Only the output path and end time may change.
    let mut recording = None;
    if checkpoint || resume.is_some() {
        let mut hash = fs_blake3::Blake3::new();
        hash.update(fs_blake3::hash_bytes(&fs::read(env::current_exe()?)?).as_bytes());
        hash.update(fs_blake3::hash_bytes(&desc.board_bytes()).as_bytes());
        hash.update(fs_blake3::hash_bytes(text.as_bytes()).as_bytes());
        hash.update(
            format!(
                "{:?}{:?}{description}{dry}{shift}{observe}",
                desc.courses,
                piano.config()
            )
            .as_bytes(),
        );
        let id = *hash.finalize().as_bytes();
        recording = Some(if let Some(file) = resume {
            let mut data = Vec::new();
            const MAX_BYTES: u64 = 32 << 20;
            fs::File::open(file)?
                .take(MAX_BYTES + 1)
                .read_to_end(&mut data)?;
            if data.len() as u64 > MAX_BYTES {
                return Err("motion exceeds recording budget".into());
            }
            let (bytes, check) =
                data.split_at(data.len().checked_sub(32).ok_or("short motion file")?);
            if fs_blake3::hash_bytes(bytes).as_bytes() != check {
                return Err("damaged motion file".into());
            }
            let (continued, rec) = Recording::resume(piano, id, bytes)?;
            piano = continued;
            rec
        } else {
            Recording::new(&piano, id)?
        });
    }
    let first = u32::try_from(piano.counters.samples)?;
    if first >= count {
        return Err("end must follow the restored frame".into());
    }
    fs::create_dir(dir)?;
    writeln!(stream(dir, "model.json")?, "{description}")?;
    let mut mic = stream(dir, "mic.f32")?;
    let guide = piano.config().damper_guide;
    let mut obs = observe
        .then(|| Observation::open(dir, &desc, guide.is_some()))
        .transpose()?;
    let mut events = events.into_iter().skip_while(|e| e.0 < first).peekable();
    let mut maximum = 0;
    let start = Instant::now();
    let mut saved = None;
    let last = if checkpoint {
        (count + 4 * HZ).min(600 * HZ)
    } else {
        count
    };
    for n in first..last {
        while let Some((_, kind, key, value)) = events.next_if(|e| e.0 == n) {
            match kind {
                "note_on" => {
                    piano.note_on(key, value)?;
                    if let Some(o) = &mut obs {
                        if o.flight.contains(&key) {
                            return Err(
                                format!("key {key} repeated in flight at sample {n}").into()
                            );
                        }
                        o.flight.push(key);
                    }
                }
                "lift" => piano.silent_key_down(key)?,
                "support" => {
                    let h = guide.ok_or("support event requires --guided")?.stroke_m() * value;
                    piano.set_key_support(key, Some(h))?;
                }
                "release" => piano.release_key(key, value)?,
                "note_off" => piano.note_off(key),
                "sustain" if dry => (),
                "sustain" => piano.set_sustain(value)?,
                _ => return Err(format!("unknown event {kind}").into()),
            }
        }
        let p = piano.step();
        if let Some(e) = piano.take_error() {
            return Err(format!("sample {n}: {e}").into());
        }
        if !p.is_finite() {
            return Err(format!("non-finite pressure at {n}").into());
        }
        mic.write_all(&(p as f32).to_le_bytes())?;
        if let Some(o) = &mut obs {
            o.record(n, &mut piano)?;
        }
        maximum = maximum.max(piano.dynamic_modes());
        if let Some(rec) = &mut recording
            && rec.observe(&piano)?
            && checkpoint
            && n + 1 >= count
        {
            saved = Some(rec.save(&piano)?);
            break;
        }
        if (n + 1).is_multiple_of(10 * HZ) {
            println!(
                "{} s music, {:.2} s wall, {} strikes, {} modes",
                (n + 1) / HZ,
                start.elapsed().as_secs_f64(),
                piano.counters.note_ons,
                maximum
            );
        }
    }
    mic.flush()?;
    if let Some(o) = obs {
        o.finish()?;
    }
    let ledger = piano.close_ledger();
    let c = &piano.counters;
    println!(
        "{ledger:?}\n{c:?}\nwall {:.3} s",
        start.elapsed().as_secs_f64()
    );
    if c.forced_retirements + c.contact_failures + c.refused_note_ons + c.stretch_out_of_domain != 0
        || !ledger.residual_j.is_finite()
        || c.note_ons == 0
    {
        return Err("failed admission, contact, stretching or energy check".into());
    }
    let mut report = stream(dir, "energy.txt")?;
    writeln!(report, "{ledger:?}\n{c:?}")?;
    report.flush()?;
    if checkpoint {
        let bytes =
            saved.ok_or("no complete receiver block between impacts in the next four seconds")?;
        let mut out = stream(dir, "motion.bin")?;
        out.write_all(&bytes)?;
        out.write_all(fs_blake3::hash_bytes(&bytes).as_bytes())?;
        out.flush()?;
    }
    println!("observed [{first}, {}) at {HZ} Hz", c.samples);
    Ok(())
}
