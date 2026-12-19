//! Render an uninterrupted control score on the native grid. Input rows
//! are sample counts, open-port bits, pascals, metres, newtons and an
//! optional fraction of the second embouchure load. There
//! is no pitch or note input. Carry every state across gesture boundaries.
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

fn main() -> io::Result<()> {
    let args: Vec<_> = std::env::args().collect();
    if args.len() != 3 || CELLS != 304 {
        return Err(io::Error::other(
            "cargo run --features fine-grid --example partita -- breath|dry NEW_FILE < gestures",
        ));
    }
    let room_air = match args[1].as_str() {
        "dry" => true,
        "breath" => false,
        _ => return Err(io::Error::other("expected breath or dry")),
    };
    let mut voice = Voice::new(Setup {
        description: profile::CONSERVATOIRE,
        room_air,
        tapered_reed: false,
        side_loss: true,
        separated_jet: true,
        ..Setup::default()
    })
    .map_err(|e| io::Error::other(format!("voice refused: {e:?}")))?;
    let mut out = BufWriter::new(File::create_new(&args[2])?);
    let mut flux = BufWriter::new(File::create_new(format!("{}.flux", args[2]))?);
    voice.observe_outlets();
    let p = &voice.geometry;
    out.write_all(b"DBR1")?;
    out.write_all(&[u8::from(room_air), 17, 23, 64])?;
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
    for line in io::stdin().lock().lines() {
        let line = line?;
        let mut values = line.split_whitespace();
        let invalid = || io::Error::other(format!("invalid gesture at frame {frame}"));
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
                .and_then(|v| v.parse().ok())
                .ok_or_else(invalid)
        };
        let (pressure, gap, tongue) = (read()?, read()?, read()?);
        let support = values
            .next()
            .unwrap_or("0")
            .parse()
            .map_err(|_| invalid())?;
        if count == 0
            || count > SAMPLE_RATE * 10
            || frame + count > SAMPLE_RATE * 900
            || values.next().is_some()
        {
            return Err(invalid());
        }
        voice
            .gesture(pads, pressure, gap, tongue)
            .and_then(|_| voice.lip_support(support))
            .map_err(|e| io::Error::other(format!("{e:?} at frame {frame}")))?;
        for _ in 0..count {
            let s = voice
                .sample()
                .map_err(|e| io::Error::other(format!("{e:?} at frame {frame}")))?;
            let mut ports = [0.; 24];
            voice.sources(&mut ports);
            write_row(&mut flux, &ports)?;
            second.extend([
                s.microphone,
                s.broadside,
                s.inlet,
                s.mouth,
                s.reed.gap,
                s.reed.jet,
            ]);
            let pos = frame % SAMPLE_RATE;
            // One instantaneous field per display frame, plus a separate
            // 20 ms microscope at 12 kHz in the middle of each second.
            if pos.is_multiple_of(800) || ((24000..24960).contains(&pos) && pos.is_multiple_of(4)) {
                fields.extend([s.mouth, s.inlet, s.reed.gap, s.reed.jet, s.bell_flow]);
                fields.extend_from_slice(&voice.lifts()[..23]);
                fields.extend((0..23).map(|j| voice.outlet(j)));
                fields.extend((0..64).map(|j| voice.pressure((j * CELLS + 31) / 63)));
            }
            frame += 1;
            if frame.is_multiple_of(SAMPLE_RATE) {
                assert_eq!(fields.len(), 298 * 115);
                write_row(&mut out, &second)?;
                write_row(&mut out, &fields)?;
                second.clear();
                fields.clear();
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
    eprintln!("{frame} frames at {SAMPLE_RATE} Hz");
    Ok(())
}
