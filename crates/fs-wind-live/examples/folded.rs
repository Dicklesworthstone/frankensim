//! Offline host for a folded column. Commands on stdin:
//! frames, open ports (bitset), Pa, m, N, lip support, half-hole fraction,
//! optionally suction (Pa), mouth corners (fraction), ten free clearances (m).
//! No pitch, waveform or note index enters a time step.
//! The default inlet mixes in the channel. Use --free-jet to replay
//! the first performance, or --nojet for the Bernoulli control.
#![deny(unsafe_code)]

#[cfg(not(feature = "fine-grid"))]
fn main() {
    eprintln!("The opposed valve needs --features fine-grid");
}

#[cfg(feature = "fine-grid")]
fn main() -> std::io::Result<()> {
    use fs_wind_live::{Voice, profile::folded};
    use std::io::{BufRead, BufWriter, Error, ErrorKind, Write, stdin, stdout};
    fn number<T: std::str::FromStr>(s: Option<&str>) -> std::io::Result<T> {
        s.and_then(|v| v.parse().ok())
            .ok_or_else(|| Error::new(ErrorKind::InvalidData, "missing or invalid gesture field"))
    }
    let options = std::env::args().skip(1).collect::<Vec<_>>();
    let has = |s| options.iter().any(|v| v == s);
    let mut spec = folded::setup(has("--gold"));
    if has("--reservoir") {
        spec.voicing = fs_wind_live::Voicing::Reservoir;
    }
    if has("--open") {
        spec.voicing = fs_wind_live::Voicing::Open;
    }
    if has("--ee") {
        spec.voicing = fs_wind_live::Voicing::Ee;
    }
    if has("--steady") {
        spec.unsteady = false;
    }
    if has("--nojet") {
        spec.separated_jet = false;
    }
    let mut v = if has("--rigid") {
        Voice::new(spec).expect("column")
    } else {
        folded::instrument(spec).expect("pressure vessel")
    };
    if !has("--free-jet") && !has("--nojet") {
        v = folded::diffuser(v).map_err(|e| Error::other(format!("intake: {e:?}")))?;
    }
    if has("--geometry") {
        geometry(&v);
        return Ok(());
    }
    let mut record = if let Some(i) = options.iter().position(|x| x == "--capture") {
        if has("--bench") || options.len() <= i + 1 {
            return Err(Error::other("--capture DIR requires the player"));
        }
        let folder = &options[i + 1];
        v.observe_outlets();
        Some(Capture::new(folder)?)
    } else {
        None
    };
    let mut player = (!has("--bench")).then(|| folded::player(&v).expect("contact map"));
    let mut out = BufWriter::new(stdout().lock());
    let mut frame: usize = 0;
    for line in stdin().lock().lines() {
        let line = line?;
        if line.starts_with('#') || line.trim().is_empty() {
            continue;
        }
        let mut fields = line.split_ascii_whitespace();
        let n: u32 = number(fields.next())?;
        let ports = number(fields.next())?;
        let mut targets = [0.; 5];
        for t in &mut targets {
            *t = number(fields.next())?;
        }
        let [p, h, force, support, shade] = targets;
        if n == 0 || !(0.0..=1.0).contains(&shade) {
            return Err(Error::other("invalid duration or half-hole travel"));
        }
        let at = |err| Error::other(format!("frame {frame}: {err:?}"));
        v.gesture(ports, p, h, force).map_err(at)?;
        v.lip_support(support).map_err(at)?;
        if shade < 1. {
            v.shade(3, shade).map_err(at)?;
        }
        if let Some(a) = &mut player {
            a.command(&v);
            if let Some(draw) = fields.next() {
                a.inhale(number(Some(draw))?, number(fields.next())?)
                    .map_err(at)?;
                let mut clearances = [0_f64; 10];
                for gap in &mut clearances {
                    *gap = number(fields.next())?;
                    if !gap.is_finite() || *gap < 0. {
                        return Err(Error::other("invalid digit clearance"));
                    }
                }
                a.raise(clearances);
            }
        }
        if fields.next().is_some() {
            return Err(Error::other("unexpected gesture fields"));
        }
        for _ in 0..n {
            let mut loupe = record.as_mut().filter(|_| frame < 48_000);
            let s = match player.as_mut() {
                Some(a) => a.sample(&mut v, |v, reed, inlet| {
                    if let Some(c) = &mut loupe {
                        let [h, u, _, gap, ..] = v.section(reed.gap);
                        c.event.extend(
                            [
                                inlet,
                                reed.gap,
                                h,
                                u,
                                gap,
                                reed.velocity,
                                reed.pressure_force,
                                reed.spring,
                                reed.damping,
                                reed.contact,
                                reed.tongue,
                                reed.jet,
                                reed.swept,
                                reed.mass,
                                v.pressure(145),
                                v.pressure(240),
                            ]
                            .map(|a| a as f32),
                        );
                    }
                }),
                None => v.sample(),
            }
            .map_err(|e| Error::other(format!("frame {frame}: {e:?}")))?;
            if let Some(c) = &mut record {
                c.frame(frame, &v, player.as_ref().unwrap(), s)?;
            } else {
                for x in [
                    s.microphone,
                    s.inlet,
                    s.mouth,
                    s.breath,
                    s.reed.gap,
                    s.reed.jet,
                    s.reed.tongue,
                    v.section(s.reed.gap)[3],
                ] {
                    out.write_all(&(x as f32).to_le_bytes())?;
                }
            }
            frame += 1;
        }
    }
    if let Some(c) = record {
        c.finish()?;
    }
    out.flush()
}

#[cfg(feature = "fine-grid")]
fn geometry(v: &fs_wind_live::Voice) {
    use fs_wind_live::profile::folded::Route;
    let p = &v.geometry;
    let route = Route::assemble();
    let sections = [
        route.socket,
        route.fork,
        route.bend[0],
        route.bend[1],
        route.long,
        route.bell,
        route.end,
    ];
    println!("{{\"joints\":{sections:?},\"stations\":[");
    for i in 0..=680 {
        let x = p.length * i as f64 / 680.;
        let [a, b, c] = route.axis(x);
        let f = p.pieces.iter().find(|f| f.x1 >= x).unwrap();
        let bore = f.r0 + (f.r1 - f.r0) * ((x - f.x0) / (f.x1 - f.x0));
        let r = route.radius(x);
        println!(
            "{}[{x:.7},{a:.7},{b:.7},{c:.7},{r:.7},{bore:.7}]",
            if i == 0 { "" } else { "," }
        );
    }
    println!("],\"holes\":[");
    for (i, &h) in p.holes.iter().enumerate() {
        let [a, b, c] = route.mouth(i, h);
        println!(
            "{}[{a:.7},{b:.7},{c:.7},{:.7},{:.7},{:.7},{:.7},{:.7},{:.7}]",
            if i == 0 { "" } else { "," },
            h.x,
            h.azimuth,
            h.radius,
            h.pad_radius,
            h.rise,
            h.chimney
        );
    }
    println!(
        "],\"oral\":{:?}}}",
        v.airway().oral().map(|(area, _)| area).collect::<Vec<_>>()
    );
}

#[cfg(feature = "fine-grid")]
type Sink = std::io::BufWriter<std::fs::File>;

#[cfg(feature = "fine-grid")]
struct Capture {
    outlets: Sink,
    reed: Sink,
    body: Sink,
    event_file: Sink,
    event: Vec<f32>,
    power: [f64; 4],
}

#[cfg(feature = "fine-grid")]
impl Capture {
    fn new(folder: &str) -> std::io::Result<Self> {
        let start = |name: &str| {
            std::fs::File::create_new(std::path::Path::new(folder).join(name))
                .map(|f| Sink::with_capacity(256 * 1024, f))
        };
        Ok(Self {
            outlets: start("outlets.f32")?,
            reed: start("reed.f32")?,
            body: start("body.f32")?,
            event_file: start("event.f32")?,
            event: Vec::with_capacity(48_000 * 6 * 16),
            power: [0.; 4],
        })
    }

    fn frame(
        &mut self,
        frame: usize,
        v: &fs_wind_live::Voice,
        player: &fs_wind_live::Performer<10>,
        s: fs_wind_live::Sample,
    ) -> std::io::Result<()> {
        use std::io::Write;
        let mut flow = [0.; 25];
        v.sources(&mut flow);
        for x in flow {
            self.outlets.write_all(&(x as f32).to_le_bytes())?;
        }
        self.outlets
            .write_all(&(player.corner_source() as f32).to_le_bytes())?;
        let r = s.reed;
        let [height, share, _, gap, support, area] = v.section(r.gap);
        for x in [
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
        ] {
            self.reed.write_all(&(x as f32).to_le_bytes())?;
        }
        for i in 0..3 {
            self.power[i] += s.power[i];
        }
        self.power[3] += s.inlet * s.inlet;
        // 240 Hz view of the whole column, with the last 200 frames'
        // mechanical work rates. The aperture above runs at 48 kHz.
        if frame % 200 == 199 {
            let mut row = [0_f32; 256];
            player.read(v, &mut row[..66]);
            for i in 0..24 {
                row[66 + i] = v.lifts()[i] as f32;
                row[90 + i] = v.chimney_pressure(i) as f32;
                row[114 + i] = v.outlet(i) as f32;
            }
            for i in 0..38 {
                row[138 + i] = v.pressure(8 * i) as f32;
                row[176 + i] = v.axial_flow(8 * i) as f32;
            }
            let air = v.airway();
            let n = air.oral().count();
            for i in 0..14 {
                if let Some((_, p)) = air.oral().nth(i * n / 14) {
                    row[214 + i] = p as f32;
                }
            }
            row[228..230].copy_from_slice(&player.corners().map(|x| x as f32));
            for i in 0..16 {
                row[230 + i] = v.wall_motion(19 * (i + 1) - 1).map_or(0., |w| w[0] as f32);
            }
            row[246..250].copy_from_slice(&self.power.map(|x| (x / 200.) as f32));
            row[249] = row[249].sqrt();
            self.power.fill(0.);
            row[250..].copy_from_slice(
                &[
                    r.jet,
                    r.gap,
                    s.breath,
                    s.mouth,
                    air.glottis_flow_m3_s,
                    s.bell_flow,
                ]
                .map(|x| x as f32),
            );
            for x in row {
                self.body.write_all(&x.to_le_bytes())?;
            }
        }
        Ok(())
    }

    fn finish(mut self) -> std::io::Result<()> {
        use std::io::Write;
        self.outlets.flush()?;
        self.reed.flush()?;
        self.body.flush()?;
        for value in self.event {
            self.event_file.write_all(&value.to_le_bytes())?;
        }
        self.event_file.flush()
    }
}
