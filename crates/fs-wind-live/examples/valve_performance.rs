//! Drive a flared column through a single leaf. Continuous controls in,
//! receiver and mechanism probes out. No target pitch or audio input.
//! Rows: frames, open-port mask (decimal), breath Pa, rest gap m, tongue N,
//! lip support (fraction of the short-clamp excursion). Optional suffixes
//! in order: voicing, tongue clearance (m), port and fractional lift (24
//! for none), inspiratory head (Pa) and corner area ratio, nine reach
//! targets (m) in touch-card order. Stream f32 LE. Optional --column
//! writes the 229 duct readings at every 48 kHz output frame.
use fs_wind_live::{CELLS, SAMPLE_RATE, Voice, profile};
use std::fs::File;
use std::io::{self, BufRead, BufWriter, Write};

fn emit(out: &mut impl Write, vals: impl IntoIterator<Item = f64>) -> io::Result<()> {
    for v in vals {
        let value = v as f32;
        if !value.is_finite() {
            return Err(io::Error::other("nonfinite probe"));
        }
        out.write_all(&value.to_le_bytes())?;
    }
    Ok(())
}

// Same cross sections on both meshes. A section centre is a pressure
// node, half a mesh edge from either of the staggered flow samples.
fn column(voice: &Voice) -> impl Iterator<Item = f64> + '_ {
    let step = CELLS / 76;
    let centres = (0..76).map(move |i| i * step + step / 2);
    (0..=76)
        .map(move |i| voice.pressure(i * step))
        .chain(
            centres
                .clone()
                .map(|i| (voice.axial_flow(i - 1) + voice.axial_flow(i)) * 0.5),
        )
        .chain(centres.map(|i| voice.wall_motion(i).unwrap_or_default()[0]))
}

fn main() -> io::Result<()> {
    let mut gold = false;
    let mut rigid = false;
    let mut fixture = false;
    let mut field = None;
    let mut detail = None;
    let mut flux = None;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--field" | "--column" | "--flux" => {
                let path = args
                    .next()
                    .ok_or_else(|| io::Error::other("missing output file"))?;
                let writer = Some(BufWriter::new(File::create_new(path)?));
                if arg == "--field" {
                    field = writer;
                } else if arg == "--column" {
                    detail = writer;
                } else {
                    flux = writer;
                }
            }
            "--gold" => gold = true,
            "--rigid" => rigid = true,
            "--fixture" => fixture = true,
            _ => return Err(io::Error::other(format!("unknown option {arg}"))),
        }
    }
    let setup = profile::curved_setup(gold);
    use fs_wind_live::Voicing;
    let mut voice = if rigid {
        Voice::new(setup).ok()
    } else {
        profile::jacketed(setup)
    }
    .expect("flared geometry");
    #[cfg(feature = "fine-grid")]
    let mut player = (!fixture)
        .then(|| fs_wind_live::Performer::keyed(&voice, setup.description).expect("contacts"));
    #[cfg(not(feature = "fine-grid"))]
    assert!(fixture, "the contact player needs fine-grid");
    let mut out = BufWriter::new(io::stdout().lock());
    if flux.is_some() {
        voice.observe_outlets();
    }
    let mut frame = 0_u64;
    for line in io::stdin().lock().lines() {
        let row = line?;
        let fields: Vec<_> = row.split_whitespace().collect();
        let [count, mask, pressure, opening, tongue, support, extra @ ..] = fields.as_slice()
        else {
            return Err(io::Error::other(format!(
                "invalid gesture at {frame}: {row}"
            )));
        };
        let count = count.parse::<usize>().map_err(io::Error::other)?;
        if !(1..=60 * SAMPLE_RATE).contains(&count) {
            return Err(io::Error::other(format!(
                "gesture duration at {frame}: {count} frames"
            )));
        }
        let read = |s: &str| s.parse::<f64>().map_err(io::Error::other);
        let support = read(support)?;
        voice
            .gesture(
                mask.parse().map_err(io::Error::other)?,
                read(pressure)?,
                read(opening)?,
                read(tongue)?,
            )
            .and_then(|()| voice.lip_support(support))
            .map_err(|e| io::Error::other(format!("frame {frame} {e:?}: {row}")))?;
        if !matches!(extra.len(), 0..=2 | 4 | 6 | 15)
            || (extra.len() > 4 && (fixture || !cfg!(feature = "fine-grid")))
        {
            return Err(io::Error::other(format!("player fields at {frame}: {row}")));
        }
        if let Some(&tract) = extra.first() {
            voice.voice_to(match tract {
                "low" => Voicing::AShortLow,
                "middle" => Voicing::BLongLow,
                "high" => Voicing::BShortHigh,
                "a-short-mid" => Voicing::AShortMid,
                "a-short-high" => Voicing::AShortHigh,
                "b-short-low" => Voicing::BShortLow,
                "b-short-mid" => Voicing::BShortMid,
                "b-long-mid" => Voicing::BLongMid,
                "b-long-high" => Voicing::BLongHigh,
                _ => return Err(io::Error::other(format!("voicing at {frame}: {row}"))),
            });
        }
        let ready = extra.get(1).map_or(Ok(0.0018), |s| read(s))?;
        if !ready.is_finite() || ready < 0. {
            return Err(io::Error::other(format!("tongue clearance at {frame}")));
        }
        if let [_, _, port, fraction, ..] = extra {
            let id = port.parse().map_err(io::Error::other)?;
            let lift = read(fraction)?;
            if id != profile::HOLES {
                voice
                    .shade(id, lift)
                    .map_err(|e| io::Error::other(format!("shade at {frame} {e:?}")))?;
            } else if lift != 1. {
                return Err(io::Error::other("missing shade port"));
            }
        }
        #[cfg(feature = "fine-grid")]
        if let Some(p) = &mut player {
            if !p.posture(ready, None, Some(0.025)) {
                return Err(io::Error::other(format!("tongue clearance at {frame}")));
            }
            p.command(&voice);
            if let [_, _, _, _, head, corners, reach @ ..] = extra {
                p.inhale(read(head)?, read(corners)?)
                    .map_err(|e| io::Error::other(format!("intake at {frame} {e:?}")))?;
                let mut lift = [0.; 9];
                for (x, s) in lift.iter_mut().zip(reach) {
                    *x = read(s)?;
                    if !(0.0..=0.012).contains(x) {
                        return Err(io::Error::other(format!("reach at {frame}")));
                    }
                }
                p.raise(lift);
            }
        }
        for _ in 0..count {
            #[cfg(feature = "fine-grid")]
            let sample = match &mut player {
                Some(p) => p.sample(&mut voice, |_, _, _| {}),
                None => voice.sample(),
            };
            #[cfg(not(feature = "fine-grid"))]
            let sample = voice.sample();
            let s = sample.map_err(|e| io::Error::other(format!("frame {frame} {e:?}: {row}")))?;
            let r = s.reed;
            emit(
                &mut out,
                [
                    s.microphone,
                    s.broadside,
                    s.spot.0,
                    s.bell_pressure[0],
                    s.inlet,
                    s.mouth,
                    s.breath,
                    r.gap,
                    r.velocity,
                    r.jet,
                    r.swept,
                    r.tongue,
                    r.contact,
                    s.power[0],
                    s.power[1],
                    s.power[2],
                ],
            )?;
            if let Some(file) = &mut flux {
                let mut sources = [0.; profile::HOLES + 1];
                voice.sources(&mut sources);
                emit(file, sources)?;
                #[cfg(feature = "fine-grid")]
                emit(file, [player.as_ref().map_or(0., |p| p.corner_source())])?;
            }
            if let Some(file) = &mut field
                && frame.is_multiple_of((SAMPLE_RATE / 500) as u64)
            {
                // 24 aperture fractions and 61 contact probes. Respiratory
                // recoil, 77 pressure nodes, 76 axial flows and the motion
                // of the wall at the same sections (all SI).
                emit(file, *voice.lifts())?;
                #[cfg(feature = "fine-grid")]
                if let Some(p) = &player {
                    emit(file, p.observe(&voice).map(f64::from))?;
                    let [_, flow, recoil, error] = p.respiration(&voice);
                    emit(
                        file,
                        [p.corners()[1], flow.into(), recoil.into(), error.into()],
                    )?;
                }
                emit(file, column(&voice))?;
            }
            if let Some(file) = &mut detail {
                emit(file, column(&voice))?;
            }
            frame += 1;
        }
    }
    if let Some(mut f) = field {
        f.flush()?;
    }
    if let Some(mut f) = flux {
        f.flush()?;
    }
    if let Some(mut f) = detail {
        f.flush()?;
    }
    out.flush()
}
