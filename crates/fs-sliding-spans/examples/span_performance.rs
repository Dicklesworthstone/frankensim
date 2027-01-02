//! Play one continuous programme on the same engine as the live worklet.
//! Usage: span_performance mechanical.card commands.txt new-directory
//! Input times are absolute integer 48 kHz frames. Binary outputs are LE.
//! Each forces row is 8 f32s at 48 kHz. Edges are one u16 at 96 kHz.
//! Posture at 200 Hz is 48+84+24 f32s. Meters at 1 kHz and optional
//! 96 kHz details are 80 f32s in the order given by `probes` below.
//! Work is 20 f32 means of signed instantaneous W per complete millisecond.
#![forbid(unsafe_code)]
#[cfg(not(target_arch = "wasm32"))]
use fs_sliding_spans::{self as rig, record};
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::PathBuf;

#[cfg(not(target_arch = "wasm32"))]
#[path = "../../fs-tribo/src/release_history.rs"]
mod release_history;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
type Output = BufWriter<File>;

fn floats(file: &mut Output, values: &[f32]) -> Result<()> {
    for v in values {
        file.write_all(&v.to_le_bytes())?;
    }
    Ok(())
}

#[cfg(not(target_arch = "wasm32"))]
fn probes(file: &mut Output, s: &record::Sample) -> Result<()> {
    for c in &s.contact {
        for row in [
            c.load_n,
            c.traction_n,
            c.slip_m_s,
            c.finger_n,
            c.velocity_m_s,
            [c.rise_k, c.length_fraction],
            [c.station_m, c.draw_m_s],
            [c.draw_m, c.pressure_n],
        ] {
            floats(file, &row.map(|x| x as f32))?;
        }
    }
    floats(file, &s.force_n.map(|x| x as f32))?;
    floats(file, &s.velocity_m_s.map(|x| x as f32))
}

#[cfg(not(target_arch = "wasm32"))]
fn command(op: &str, args: &[f64]) -> bool {
    use rig::*;
    let id = |n: f64| {
        if n.fract() == 0. && (0. ..4.).contains(&n) {
            n as usize
        } else {
            4
        }
    };
    match (op, args) {
        ("hand", [effort]) => {
            musician(*effort);
            *effort > 0. && recruit()
        }
        ("grip", [end, g @ ..]) => {
            record::coefficients(g).is_ok_and(|b| grasp(b, *end as u32)) && anticipate_grip()
        }
        ("digit", [at, d @ ..]) => record::coefficients(d).is_ok_and(|b| pluck_with(b, *at)),
        ("travel", [limit, near, gap]) => travel(*limit, *near, *gap),
        ("approach", [origin]) => approach(*origin),
        ("retake", [distance, lane]) => retake(*distance, *lane),
        ("station", [distance]) => station(*distance),
        ("follow", []) => follow(),
        ("aim", [origin]) => aim(*origin),
        ("rock", [reach, hz]) => rock(*reach, *hz),
        ("cross", [speed, length]) => crossing_speed(*speed, *length),
        ("twist", [end]) => {
            pad_twist(*end > 0.);
            true
        }
        ("cycles", []) => twist_cycles(),
        ("rest", [frames, force, hold, lift]) => {
            ring_down(12 * 48000)
                && rest_after(*frames as usize, *force)
                && (*lift == 0. || let_go(*hold as u32, *lift as u32))
        }
        ("trail", [share, n]) => trail(*share, *n as u32),
        ("attack", [n]) if (0. ..=7.).contains(n) && n.fract() == 0. => {
            articulation(*n as u32) >= 0
        }
        ("rate", [rate]) => tremolo_rate(*rate),
        ("lean", [i, x]) => bearing(id(*i), *x),
        ("draw", [speed, wrist, load, place]) => draw(*speed, *wrist, *load) && station(*place),
        ("lift", [i]) if id(*i) < 4 => {
            note(id(*i), 0., 0., false);
            true
        }
        ("stop", [i, fret, slide, join]) if id(*i) < 4 && *fret >= 0. => {
            melody(id(*i), *fret, *slide > 0., *join > 0.);
            true
        }
        ("brush", [i, speed, hook]) => brush(id(*i), *speed, *hook),
        _ => false,
    }
}

fn action(line: &str) -> Result<(usize, &str, Vec<f64>)> {
    let mut tokens = line.split_ascii_whitespace();
    let time = tokens.next().ok_or("Missing time")?.parse::<usize>()?;
    let op = tokens.next().ok_or("Missing action")?;
    let args = tokens
        .map(str::parse)
        .collect::<std::result::Result<Vec<f64>, _>>()?;
    if time > 3600 * 48000 || !args.iter().all(|x| x.is_finite()) {
        return Err(format!("Invalid command at {line}").into());
    }
    Ok((time, op, args))
}

// A player heuristic. As in tools/bowed_strings.rs, use only the mechanical
// release history, with no audio input. Trial lengths include hand travel.
// Each trial starts from the same moving, ringing, heated state. Return
// just the hand commands. The performance always runs again from that state.
#[cfg(not(target_arch = "wasm32"))]
fn practise(at: usize, args: &[f64], following: &[&str], played: &mut Output) -> Result<()> {
    let (&duration, goals) = args.split_first().ok_or("Expected a trial duration")?;
    if !(1. ..=2. * 48000.).contains(&duration)
        || duration.fract() != 0.
        || !matches!(goals.len(), 2 | 4)
    {
        return Err("Expected up to two seconds and one or two contacts".into());
    }
    let end = at + duration as usize;
    let saved = record::checkpoint().map_err(|_| "Uninitialized trial")?;
    let mut targets = Vec::new();
    for pair in goals.chunks_exact(2) {
        let i = pair[0] as usize;
        let [length, load, mass, bearing] = saved.line(i).ok_or("Bad trial index")?;
        if pair[0] != i as f64 || !(0. ..=48.).contains(&pair[1]) {
            return Err("Invalid target position".into());
        }
        let fraction = (-pair[1] / 12.).exp2();
        let line = release_history::Line {
            hz: (load / mass).sqrt() / (2. * length * fraction),
            station: 0.,
            impedance: (load * mass).sqrt(),
        };
        targets.push((i, fraction, length, line, bearing));
    }
    let mut moves = Vec::new();
    for text in following {
        let (t, op, values) = action(text)?;
        if t >= end {
            break;
        }
        if t < at
            || !matches!(
                op,
                "draw" | "rate" | "brush" | "scope" | "approach" | "rock"
            )
        {
            return Err(format!("Trial crosses another stroke at {text}").into());
        }
        moves.push((t, op, values));
    }
    let assign = |factor: f64| -> Result<()> {
        for &(i, _, _, _, plan) in &targets {
            if !rig::bearing(i, (plan * factor).clamp(0.5, 1.5)) {
                return Err("Unreachable grip".into());
            }
        }
        Ok(())
    };
    let mut best = (f64::INFINITY, 1.);
    let mut count = 0;
    for factor in [1., 1.08, 0.92, 1.16, 0.84, 1.25, 0.75] {
        count += 1;
        saved.restore();
        assign(factor)?;
        let mut next = moves.iter().peekable();
        let mut trials = targets
            .iter()
            .map(|_| (Vec::new(), Vec::new(), 0.))
            .collect::<Vec<_>>();
        let mut valid = true;
        for frame in at..end {
            while let Some((_, op, values)) = next.next_if(|(time, ..)| *time == frame) {
                if *op != "scope" && !command(op, values) {
                    return Err("Refused trial motion".into());
                }
            }
            let Ok((pair, _)) = record::frame() else {
                valid = false;
                break;
            };
            for sample in pair {
                for (&(i, fraction, length, ..), (force, speed, station)) in
                    targets.iter().zip(&mut trials)
                {
                    let c = &sample.contact[i];
                    if force.is_empty()
                        && (c.pressure_n <= 0. || (c.length_fraction / fraction - 1.).abs() > 0.035)
                    {
                        continue;
                    }
                    *station += c.station_m / (fraction * length);
                    force.push(sample.force_n[i]);
                    speed.push(c.draw_m_s);
                }
            }
        }
        if !valid {
            continue;
        }
        let mut worst = 0_f64;
        for ((_, _, _, mut line, _), (force, speed, station)) in targets.iter().copied().zip(trials)
        {
            if force.is_empty() {
                continue;
            }
            line.station = station / force.len() as f64;
            let score = release_history::chatter(&force, &speed, line, rig::RATE);
            worst = worst.max(score.cost());
        }
        if worst < best.0 {
            best = (worst, factor);
        }
        if worst < 0.032 {
            break;
        }
    }
    saved.restore();
    if !best.0.is_finite() {
        return Err(format!("All trials failed at {at}").into());
    }
    assign(best.1)?;
    writeln!(
        played,
        "# {at} trials {count} factor {} chatter {:.6}",
        best.1, best.0
    )?;
    for &(i, _, _, _, plan) in &targets {
        writeln!(played, "{at} lean {i} {}", (plan * best.1).clamp(0.5, 1.5))?;
    }
    Ok(())
}

#[cfg(not(target_arch = "wasm32"))]
fn main() -> Result<()> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    let [card, actions, folder] = args.as_slice() else {
        return Err("Expected a card, a programme and a new output directory".into());
    };
    let raw = fs::read(card)?;
    if !raw.len().is_multiple_of(8) || raw.len() > rig::capacity() {
        return Err("Invalid coefficient length".into());
    }
    let values = raw
        .as_chunks::<8>()
        .0
        .iter()
        .map(|a| f64::from_le_bytes(*a))
        .collect::<Vec<_>>();
    let bytes = record::coefficients(&values).map_err(|_| "Bad card")?;
    let score = fs::read_to_string(actions)?;
    let folder = PathBuf::from(folder);
    fs::create_dir(&folder)?;
    let open = |name: &str| -> std::io::Result<_> {
        Ok(BufWriter::with_capacity(
            262144,
            File::create_new(folder.join(name))?,
        ))
    };
    let mut force = open("forces.f32")?;
    let mut state = open("edges.u16")?;
    let mut pose = open("posture.f32")?;
    let mut meters = open("meters.f32")?;
    let mut work = open("work.f32")?;
    let mut power = [0.; 20];
    let mut detail = open("detail.f32")?;
    let mut played = open("played.txt")?;
    let mut at: usize = 0;
    let mut mounted = false;
    let mut scope = false;
    let mut done = false;
    let actions: Vec<_> = score
        .lines()
        .map(str::trim)
        .filter(|s| !s.is_empty() && !s.starts_with('#'))
        .collect();
    for (index, line) in actions.iter().enumerate() {
        let (until, op, args) = action(line)?;
        if done || until < at {
            return Err(format!("Invalid command or time at {line}").into());
        }
        while at < until {
            let (pair, f) = record::frame()
                .map_err(|e| format!("Frame {at} ({:.6} s) {e:?}", at as f64 / 48000.))?;
            floats(&mut force, &f)?;
            for sample in &pair {
                state.write_all(&record::states(&sample.contact).to_le_bytes())?;
                for (sum, p) in power.iter_mut().zip(sample.power()) {
                    *sum += p;
                }
                if scope {
                    probes(&mut detail, sample)?;
                }
            }
            if (at + 1).is_multiple_of(48) {
                floats(&mut work, &power.map(|s| (s / 96.) as f32))?;
                power.fill(0.);
            }
            if at.is_multiple_of(48) {
                probes(&mut meters, &pair[0])?;
            }
            if at.is_multiple_of(240) {
                let (a, b, c) = record::posture();
                for row in [a.as_slice(), &b, &c] {
                    floats(&mut pose, row)?;
                }
            }
            at += 1;
            if at.is_multiple_of(48000 * 20) {
                eprintln!("{} seconds", at / 48000);
            }
        }
        if op == "trial" && mounted {
            practise(at, &args, &actions[index + 1..], &mut played)?;
            continue;
        }
        writeln!(played, "{line}")?;
        match (op, args.as_slice()) {
            ("mount", [eff]) if !mounted && at == 0 => {
                mounted = if *eff == 0. {
                    rig::init(bytes)
                } else {
                    rig::init_coated(bytes, *eff)
                };
                if !mounted {
                    return Err("Assembly refused".into());
                }
            }
            ("scope", [enable]) => scope = *enable > 0.,
            ("end", []) if mounted && at > 0 => done = true,
            _ if mounted && command(op, &args) => (),
            _ => return Err(format!("Refused command at {line}").into()),
        }
    }
    for mut file in [force, state, pose, meters, work, detail, played] {
        file.flush()?;
    }
    if !done {
        return Err("Missing final frame".into());
    }
    Ok(())
}

#[cfg(target_arch = "wasm32")]
fn main() {}
