//! Render an uninterrupted control score on the native grid. Input rows
//! are sample counts, open-port bits, pascals, metres, newtons and an
//! optional embouchure load and optional shaded key (index and stroke). There
//! is no pitch or note input. Carry every state across gesture boundaries.
//! With --player --intake only, negative Pa request a breath at the
//! corners of the mouth. The drive at the valve never runs backwards.
//! There a row may end in "mouth AREA SHARE VOLUME", for a breath through
//! lips open by AREA (m²). With 0 Pa the chest then lets go, at SHARE
//! (0..1) of its passive pace, down to VOLUME (m³ above residual).
//! Optional --posture sets tongue clearance (mm), cheek effort (0..1 or
//! fixed) and respiratory response (ms, or distal to spend air at the reed).
//! With --raise a finger that has nothing to press is carried clear of its
//! key and is back before the score wants it.
//! Append --wall wood or --wall gold to load the turned body independently
//! of the reed. Leave the socket rigid where the staple lines the bore.
use fs_wind_live::{CELLS, SAMPLE_RATE, Setup, Voice, profile};
use std::fs::File;
use std::io::{self, BufRead, BufWriter, Write};

fn write_row(out: &mut impl Write, row: &[f64]) -> io::Result<()> {
    for &v in row {
        let v = v as f32;
        if !v.is_finite() {
            return Err(io::Error::other("non-finite probe"));
        }
        out.write_all(&v.to_le_bytes())?;
    }
    Ok(())
}

/// A row without its open mouth, and that: area (m²), share, volume (m³).
fn open_mouth(row: &str) -> Option<(&str, Option<[f64; 3]>)> {
    let Some((row, breath)) = row.split_once("mouth") else {
        return Some((row, None));
    };
    let mut at = breath.split_whitespace().map(|v| v.parse::<f64>().ok());
    let mouth = [at.next()??, at.next()??, at.next()??];
    at.next().is_none().then_some((row, Some(mouth)))
}

/// Clearance (m) of each finger in every row, given the frames of the row
/// and the digits it leaves free. A long wait lifts a finger 8 mm, a short
/// one less, by 40 mm for each second beyond the first tenth, and it is
/// back 0.15 s before its next key. All assumed: no measured height of a
/// woodwind player's fingers was found. The little fingers stay with their
/// clusters and the thumb with the octave key.
#[cfg(all(feature = "fine-grid", not(target_arch = "wasm32")))]
fn waiting(rows: &[(usize, [bool; 9])]) -> Vec<[f64; 9]> {
    let rate = SAMPLE_RATE as f64;
    let mut out = vec![[0.; 9]; rows.len()];
    for finger in 0..6 {
        let mut k = 0;
        while k < rows.len() {
            let run = rows[k..].iter().take_while(|r| r.1[finger]).count();
            let total: usize = rows[k..k + run].iter().map(|r| r.0).sum();
            let height = (0.04 * (total as f64 / rate - 0.1)).clamp(0., 0.008);
            let mut left = total as f64 / rate;
            for i in k..k + run {
                if left > 0.15 {
                    out[i][finger] = height;
                }
                left -= rows[i].0 as f64 / rate;
            }
            k += run + 1;
        }
    }
    out
}

fn main() -> io::Result<()> {
    let args: Vec<_> = std::env::args().collect();
    let (args, wall) = match args.as_slice() {
        [args @ .., flag, stock] if flag == "--wall" => (args, Some(stock.as_str())),
        _ => (args.as_slice(), None),
    };
    let (args, posture) = match args {
        [args @ .., flag, gap, effort, response] if flag == "--posture" => {
            let parse = |s: &str| s.parse::<f64>().map_err(io::Error::other);
            let brace = (effort != "fixed").then(|| parse(effort)).transpose()?;
            let time = (response != "distal")
                .then(|| parse(response))
                .transpose()?
                .map(|ms| ms * 0.001);
            (args, Some((parse(gap)? * 0.001, brace, time)))
        }
        _ => (args, None),
    };
    let (args, raise) = match args {
        [args @ .., flag] if flag == "--raise" => (args, true),
        _ => (args, false),
    };
    let corners = args.len() == 5 && args[4] == "--intake";
    let contacts =
        (args.len() == 4 || corners) && args[3] == "--player" && !cfg!(target_arch = "wasm32");
    if (!contacts && (args.len() != 3 || posture.is_some() || raise)) || CELLS != 304 {
        return Err(io::Error::other(
            "cargo run --features fine-grid --example partita -- breath|dry|gold|foil|cast|soaked|split|scraped NEW_FILE [--player [--intake] [--raise] [--posture GAP_MM EFFORT|fixed RESPONSE_MS|distal]] [--wall wood|gold] < gestures",
        ));
    }
    let (variant, description) = match args[1].as_str() {
        "breath" => (0, profile::CONSERVATOIRE_WET),
        "dry" => (1, profile::CONSERVATOIRE_WET),
        "gold" => (2, profile::CONSERVATOIRE_GOLD),
        "foil" => (3, profile::CONSERVATOIRE_FOIL),
        "cast" => (4, profile::CONSERVATOIRE_CAST),
        "soaked" => (5, profile::CONSERVATOIRE_SOAKED),
        "split" => (6, profile::CONSERVATOIRE_SOAKED_SPLIT),
        "scraped" => (7, profile::CONSERVATOIRE_SCRAPED),
        _ => {
            return Err(io::Error::other(
                "expected breath, dry, gold, foil, cast, soaked, split or scraped",
            ));
        }
    };
    let setup = Setup {
        description: if contacts {
            description.yielding_pair()
        } else {
            description
        },
        pads: if contacts {
            fs_wind_live::PadModel::EqualArea
        } else {
            fs_wind_live::PadModel::Unloaded
        },
        voicing: if contacts {
            profile::CONSERVATOIRE_TRACT
        } else {
            fs_wind_live::Voicing::Open
        },
        room_air: variant == 1,
        tapered_reed: false,
        side_loss: true,
        separated_jet: true,
        ..Setup::default()
    };
    let mut voice = match wall {
        None => Voice::new(setup).map_err(|e| io::Error::other(format!("voice refused: {e:?}")))?,
        #[cfg(not(target_arch = "wasm32"))]
        Some(material @ ("wood" | "gold")) => {
            let stock = if material == "gold" {
                profile::RingStock::yellow_gold().map_err(|_| io::Error::other("gold card"))?
            } else {
                profile::RingStock::GRENADILLA
            };
            let outside: Vec<_> =
                include_str!("../../../data/instruments/descriptions/oboe/turned.tsv")
                    .lines()
                    .skip(1)
                    .map(|row| {
                        let (x, r) = row.split_once('\t').expect("two turning dimensions in mm");
                        [x, r].map(|u| u.parse::<f64>().expect("millimetres") / 1000.)
                    })
                    .collect();
            Voice::sleeved(setup, stock, 0.072, &outside)
                .ok_or_else(|| io::Error::other("unsupported sleeve"))?
        }
        _ => return Err(io::Error::other("native --wall needs wood or gold")),
    };
    #[cfg(all(feature = "fine-grid", not(target_arch = "wasm32")))]
    let performer = if contacts {
        let mut body = fs_wind_live::Performer::conservatoire(&voice)
            .ok_or_else(|| io::Error::other("unsupported grasp"))?;
        if let Some((gap, brace, response)) = posture
            && !body.posture(gap, brace, response)
        {
            return Err(io::Error::other(
                "invalid oral posture or respiratory response",
            ));
        }
        Some(body)
    } else {
        None
    };
    #[cfg(not(target_arch = "wasm32"))]
    let mut jacket = if let Some(material) = wall {
        let mut record = BufWriter::new(File::create_new(format!("{}.wall", args[2]))?);
        record.write_all(material.as_bytes())?;
        Some(record)
    } else {
        None
    };
    // A complete performance writes several GiB. Group the 24 individual
    // outlet values per frame into large sequential writes on removable media.
    let mut out = BufWriter::with_capacity(512 * 1024, File::create_new(&args[2])?);
    let mut flux =
        BufWriter::with_capacity(512 * 1024, File::create_new(format!("{}.flux", args[2]))?);
    #[cfg(all(feature = "fine-grid", not(target_arch = "wasm32")))]
    let mut tip = Vec::with_capacity(961 * 6 * 9);
    #[cfg(all(feature = "fine-grid", not(target_arch = "wasm32")))]
    let mut player = if let Some(body) = performer {
        let track =
            BufWriter::with_capacity(512 * 1024, File::create_new(format!("{}.body", args[2]))?);
        Some((body, track))
    } else {
        None
    };
    voice.observe_outlets();
    // The lip-corner source runs at 48 kHz. Match the 60 substeps of
    // group delay in the sampling aperture of the other 24 sources.
    #[cfg(all(feature = "fine-grid", not(target_arch = "wasm32")))]
    let mut corner_delay = [0.; 10];
    let p = &voice.geometry;
    out.write_all(b"DBR2")?;
    let stations = u8::try_from(p.pieces.len() + 1).map_err(io::Error::other)?;
    out.write_all(&[variant, stations, 23, 64])?;
    write_row(&mut out, &[0., p.pieces[0].r0 * 2.])?;
    for f in &p.pieces {
        write_row(&mut out, &[f.x1, 2. * f.r1])?;
    }
    for h in &p.holes[..p.ports] {
        write_row(&mut out, &[h.x, 2. * h.radius, h.chimney])?;
    }
    let mut frame = 0;
    let mut second = Vec::with_capacity(6 * SAMPLE_RATE);
    let mut fields = Vec::new();
    let mut work = Vec::new();
    let mut powers = [0.; 3];
    let score: Vec<String> = io::stdin().lock().lines().collect::<io::Result<_>>()?;
    #[cfg(all(feature = "fine-grid", not(target_arch = "wasm32")))]
    let heights = if raise {
        let (body, _) = player.as_ref().unwrap();
        let rows: Option<Vec<_>> = score
            .iter()
            .map(|line| {
                let mut at = open_mouth(line)?.0.split_whitespace();
                let (count, pads) = (at.next()?.parse().ok()?, at.next()?.parse().ok()?);
                let shade = match at.nth(4) {
                    Some(hole) => Some((hole.parse().ok()?, at.next()?.parse().ok()?)),
                    None => None,
                };
                Some((count, body.free(pads, shade)))
            })
            .collect();
        waiting(&rows.ok_or_else(|| io::Error::other("invalid gesture"))?)
    } else {
        Vec::new()
    };
    for (row, line) in score.iter().enumerate() {
        let invalid = || io::Error::other(format!("invalid gesture at frame {frame}"));
        let (line, mouth) = open_mouth(line).ok_or_else(invalid)?;
        let mut values = line.split_whitespace();
        let count: usize = values
            .next()
            .and_then(|v| v.parse().ok())
            .ok_or_else(invalid)?;
        let pads = values
            .next()
            .and_then(|v| v.parse().ok())
            .ok_or_else(invalid)?;
        let mut read = || {
            values
                .next()
                .and_then(|v| v.parse::<f64>().ok())
                .ok_or_else(invalid)
        };
        let (pressure, gap, tongue) = (read()?, read()?, read()?);
        let support = values
            .next()
            .unwrap_or("0")
            .parse()
            .map_err(|_| invalid())?;
        let partial = values
            .next()
            .map(|index| {
                let index = index.parse::<usize>().map_err(|_| invalid())?;
                let stroke = values
                    .next()
                    .ok_or_else(invalid)?
                    .parse::<f64>()
                    .map_err(|_| invalid())?;
                Ok::<_, io::Error>((index, stroke))
            })
            .transpose()?;
        if count == 0
            || count > SAMPLE_RATE * 10
            || frame + count > SAMPLE_RATE * 900
            || values.next().is_some()
            || (mouth.is_some() && !(corners && pressure <= 0.))
        {
            return Err(invalid());
        }
        #[cfg(all(feature = "fine-grid", not(target_arch = "wasm32")))]
        let pressure = if corners {
            // Part the lips while starting to draw breath. The corners
            // reach their full stroke halfway to the quick breath effort.
            // A row that states the opening parts the lips that far.
            let suction = if pressure < 0. { -pressure } else { 0. };
            let (body, _) = player.as_mut().unwrap();
            let [area, share, volume] =
                mouth.unwrap_or([body.corner_area() * (suction / 750.).min(1.), 0., 0.]);
            body.inhale(suction, area / body.corner_area())
                .and_then(|_| body.release(share, volume))
                .map_err(|_| invalid())?;
            if pressure < 0. { 0. } else { pressure }
        } else {
            pressure
        };
        voice
            .gesture(pads, pressure, gap, tongue)
            .and_then(|_| voice.lip_support(support))
            .and_then(|_| partial.map_or(Ok(()), |(index, stroke)| voice.shade(index, stroke)))
            .map_err(|e| io::Error::other(format!("{e:?} at frame {frame}")))?;
        #[cfg(all(feature = "fine-grid", not(target_arch = "wasm32")))]
        if let Some((body, _)) = &mut player {
            body.command(&voice);
            if let Some(&clearance) = heights.get(row) {
                body.raise(clearance);
            }
        }
        for _ in 0..count {
            #[cfg(all(feature = "fine-grid", not(target_arch = "wasm32")))]
            let result = {
                let capture = (28800..=29760).contains(&frame);
                let observe = |v: &Voice, r: fs_wind_live::Reading, p| {
                    if !capture {
                        return;
                    }
                    let [_, open, spread, ..] = v.section(r.gap);
                    tip.extend([
                        r.gap,
                        open,
                        spread,
                        r.velocity,
                        r.jet,
                        r.contact,
                        r.pressure_force,
                        r.spring,
                        p,
                    ]);
                };
                if let Some((body, _)) = &mut player {
                    body.sample(&mut voice, observe)
                } else if capture {
                    voice.sample_observed(observe)
                } else {
                    voice.sample()
                }
            };
            #[cfg(any(not(feature = "fine-grid"), target_arch = "wasm32"))]
            let result = voice.sample();
            let s = result.map_err(|e| io::Error::other(format!("{e:?} at frame {frame}")))?;
            let mut ports = [0.; 24];
            voice.sources(&mut ports);
            write_row(&mut flux, &ports)?;
            #[cfg(all(feature = "fine-grid", not(target_arch = "wasm32")))]
            if corners {
                let slot = frame % corner_delay.len();
                write_row(&mut flux, &corner_delay[slot..=slot])?;
                corner_delay[slot] = player.as_ref().unwrap().0.corner_source();
            }
            second.extend([
                s.microphone,
                s.broadside,
                s.inlet,
                s.mouth,
                s.reed.gap,
                s.reed.jet,
            ]);
            let pos = frame % SAMPLE_RATE;
            #[cfg(not(target_arch = "wasm32"))]
            if pos.is_multiple_of(800)
                && let Some(record) = &mut jacket
            {
                let surface: [f64; 64] = std::array::from_fn(|j| {
                    voice
                        .wall_motion((j * CELLS + 31) / 63)
                        .map_or(0., |m| m[0])
                });
                write_row(record, &surface)?;
            }
            // Average instantaneous products, never products of decimated
            // traces. 288 integration steps contribute to each millisecond.
            for (p, instant) in powers.iter_mut().zip(s.power) {
                *p += instant;
            }
            if pos % 48 == 47 {
                work.extend(powers.map(|v| v / 48.));
                powers = [0.; 3];
            }
            // A field per display frame and four 20 ms windows at 12 kHz.
            // Keep one copy of overlapping instants on the same sample clock.
            if pos.is_multiple_of(800)
                || ((4800..5760).contains(&(pos % 12000)) && pos.is_multiple_of(4))
            {
                // Keep body and acoustic observations on exactly the same
                // clock, including the 12 kHz contact inspection windows.
                #[cfg(all(feature = "fine-grid", not(target_arch = "wasm32")))]
                if let Some((body, track)) = &mut player {
                    for value in body.observe(&voice) {
                        if !value.is_finite() {
                            return Err(io::Error::other("non-finite player probe"));
                        }
                        track.write_all(&value.to_le_bytes())?;
                    }
                    if corners || posture.is_some() {
                        write_row(track, &body.corners())?;
                    }
                    if posture.is_some() {
                        for value in body.respiration(&voice) {
                            if !value.is_finite() {
                                return Err(io::Error::other("non-finite respiratory probe"));
                            }
                            track.write_all(&value.to_le_bytes())?;
                        }
                    }
                }
                fields.extend([s.mouth, s.inlet, s.reed.gap, s.reed.jet, s.bell_flow]);
                fields.extend_from_slice(&voice.lifts()[..23]);
                fields.extend((0..23).map(|j| voice.outlet(j)));
                fields.extend((0..64).map(|j| voice.pressure((j * CELLS + 31) / 63)));
                let r = s.reed;
                let [height, open, spread, rest, support, face] = voice.section(r.gap);
                fields.extend([
                    height,
                    open,
                    spread,
                    s.breath,
                    r.velocity,
                    r.pressure_force,
                    r.spring,
                    r.damping,
                    r.contact,
                    r.tongue,
                    r.swept,
                    s.fluctuation,
                    r.mass,
                    rest,
                    support,
                    -r.pressure_force / face,
                    face,
                ]);
            }
            frame += 1;
            if frame.is_multiple_of(SAMPLE_RATE) {
                assert_eq!(fields.len(), 4 * 253 * 132);
                assert_eq!(work.len(), 3000);
                write_row(&mut out, &second)?;
                write_row(&mut out, &fields)?;
                write_row(&mut out, &work)?;
                second.clear();
                fields.clear();
                work.clear();
                if frame.is_multiple_of(30 * SAMPLE_RATE) {
                    eprintln!("{} s", frame / SAMPLE_RATE);
                }
            }
        }
    }
    if frame == 0 || !frame.is_multiple_of(SAMPLE_RATE) {
        return Err(io::Error::other(
            "score must include its rest to a whole second",
        ));
    }
    out.flush()?;
    flux.flush()?;
    #[cfg(all(feature = "fine-grid", not(target_arch = "wasm32")))]
    {
        if let Some((_, mut track)) = player {
            track.flush()?;
        }
        // Frame n observes the final step of its group, not the first.
        // Match the existing 12 kHz capture at exactly 0.600 s.
        assert_eq!(tip.len(), 961 * 6 * 9);
        let mut file = BufWriter::new(File::create_new(format!("{}.tip", args[2]))?);
        write_row(&mut file, &tip[5 * 9..(5 + 5760) * 9])?;
        file.flush()?;
    }
    #[cfg(not(target_arch = "wasm32"))]
    if let Some(mut record) = jacket {
        record.flush()?;
    }
    eprintln!("{frame} frames at {SAMPLE_RATE} Hz");
    Ok(())
}
