---
[package]
edition = "2024"
[dependencies]
fs-biomech = { path = "../crates/fs-biomech" }
---
#![forbid(unsafe_code)]
//! Offline joint and touch solver. Run from cello_player.py. Input consists
//! only of link cards, prepared postures, contact geometry and recruitment
//! targets. No note name, string frequency or audio ever enters this solve.

use fs_biomech::press::{Finger, Motion, Surface, pad_return_loss};
use std::fs::File;
use std::io::{self, BufReader, BufWriter, Read, Write};

fn row<const N: usize>(input: &mut impl Read) -> io::Result<[f64; N]> {
    let mut r = [0.; N];
    for x in &mut r {
        let mut bytes = [0; 8];
        input.read_exact(&mut bytes)?;
        *x = f64::from_le_bytes(bytes);
        if !x.is_finite() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "non-finite player input",
            ));
        }
    }
    Ok(r)
}

// FGR2 can mix pads on the middle link and fingertips on the same
// handle. Like the live grip, only the exact pair (0, 0) means tip.
fn bearing(input: &mut impl Read, extended: bool) -> io::Result<Option<[f64; 2]>> {
    Ok(extended
        .then(|| row(input))
        .transpose()?
        .filter(|site| *site != [0., 0.]))
}

fn main() -> io::Result<()> {
    let mut names = std::env::args_os().skip(1).peekable();
    // A movement can produce several hundred MB in eight-byte fields.
    let mut input = BufReader::with_capacity(1 << 20, File::open(names.next().expect("input"))?);
    let path = names.next().expect("output");
    let opposition = names.next_if(|key| key == "--opposition").is_some();
    let loaded = names.next_if(|key| key == "--return-loss").is_some();
    assert!(names.next().is_none());
    let mut format = [0; 4];
    input.read_exact(&mut format)?;
    let extended = match &format {
        b"FGR1" => false,
        b"FGR2" => true,
        _ => {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "expected FGR1 or FGR2",
            ));
        }
    };
    let [frames, channels] = row(&mut input)?;
    // Optional four line impedances, N s/m. Keep the original motion
    // columns and append one reflection loss per line to each press.
    let lines = loaded.then(|| row::<4>(&mut input)).transpose()?;
    if let Some(z) = lines
        && (opposition || z.iter().any(|x| *x <= 0.))
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "expected positive line impedances on pressing digits",
        ));
    }
    // The span solver admits twenty minutes sampled every millisecond.
    // Include the position at the end of the last interval.
    assert!(frames.fract() == 0. && (1.0..=1_200_001.).contains(&frames));
    assert!(channels.fract() == 0. && (1.0..=10.).contains(&channels));
    let mut digits = Vec::new();
    for _ in 0..channels as usize {
        let card = row(&mut input)?;
        let middle = bearing(&mut input, extended)?;
        let digit = Finger::from_card(card, middle, opposition)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "invalid finger card"))?;
        digits.push((digit, Motion::default()));
    }
    let mut output = BufWriter::with_capacity(1 << 20, File::create_new(path)?);
    for frame in 0..frames as usize {
        for (i, (digit, state)) in digits.iter_mut().enumerate() {
            let [across, down, gap, action, tension, left, right, goal] = row(&mut input)?;
            assert!(
                gap >= 0. && action >= 0. && tension >= 0. && left > 0. && right > 0. && goal >= 0.
            );
            let surface = Surface {
                gap,
                action,
                tension,
                left,
                right,
            };
            let rest = down - gap;
            let Some(system) = digit.mechanics(across, down + 0.5 * action) else {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!(
                        "unreachable digit {i} at {frame} ms, span {across}, height {down}, action {action}"
                    ),
                ));
            };
            let touch = if opposition {
                assert!(gap == 0. && action == 0.);
                state.support(system, goal, 0.001)
            } else {
                state.millisecond(system, surface, goal)
            };
            let Some([base, pip, dip]) = digit.pose(across, rest + state.y) else {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!(
                        "joint limit at digit {i}, {frame} ms, span {across}, height {rest}, displacement {}",
                        state.y
                    ),
                ));
            };
            let [deep, superficial, extensor, lumbrical] = state.tension;
            for value in [
                state.y,
                state.speed,
                touch.depth,
                touch.displacement,
                touch.force,
                deep,
                superficial,
                extensor,
                lumbrical,
                base,
                pip,
                dip,
            ] {
                assert!(value.is_finite());
                output.write_all(&value.to_le_bytes())?;
            }
            if let Some(z) = lines {
                for line in z {
                    let loss = pad_return_loss(touch.force, line);
                    output.write_all(&loss.to_le_bytes())?;
                }
            }
        }
    }
    assert_eq!(input.read(&mut [0])?, 0);
    output.flush()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn g0_one_handle_can_carry_a_middle_link_and_a_fingertip() {
        let bytes = [0.014_f64, 0.0075, 0., 0., 0., 0.002].map(f64::to_le_bytes);
        let mut input = bytes.as_flattened();
        assert_eq!(bearing(&mut input, false).unwrap(), None);
        assert_eq!(bearing(&mut input, true).unwrap(), Some([0.014, 0.0075]));
        assert_eq!(bearing(&mut input, true).unwrap(), None);
        assert_eq!(bearing(&mut input, true).unwrap(), Some([0., 0.002]));
        assert!(bearing(&mut input, true).is_err());
    }

    // Franko et al., Table 1. Tests use an index finger and a generic
    // fixed wire, independent of any note or desired timing.
    const INDEX: Finger = Finger {
        thumb: false,
        middle: None,
        length: [0.0463, 0.027, 0.0183],
        radius: 0.0085,
        deep: [0.01548, 0.01071, 0.00771],
        superficial: [0.01678, 0.00907],
    };
    const LINE: Surface = Surface {
        gap: 0.003,
        action: 0.002,
        tension: 120.,
        left: 0.1,
        right: 0.6,
    };

    #[test]
    fn g1_opposed_thumb_balances_load_and_g3_pad_creeps_at_fixed_load() {
        let thumb = Finger {
            thumb: true,
            middle: None,
            length: [0.044, 0.031, 0.023],
            radius: 0.010,
            deep: [0.0143, 0.0136, 0.0047],
            superficial: [0.0114, 0.0018],
        };
        let m = thumb.mechanics(0.074, 0.035).unwrap();
        let mut digit = Motion::default();
        let start = digit.support(m, 6., 0.001);
        for _ in 0..300 {
            digit.support(m, 6., 0.001);
        }
        assert!(digit.y > start.depth && digit.y < 0.006);
        let rigid = Surface {
            gap: 0.,
            action: 0.,
            ..LINE
        };
        let restored = m.command(rigid, 6.);
        let mut driven = Motion::default();
        for _ in 0..2000 {
            driven.step(m, rigid, restored, 0.00025);
        }
        assert!((driven.y - digit.y).abs() < 1e-7);
        for (x, y) in digit.tension.into_iter().zip(driven.tension) {
            assert!(x >= 0. && (x - y).abs() < 1e-4);
        }
        assert!(digit.support(m, 0., 0.001).depth == 0.);
    }

    #[test]
    fn g1_middle_link_bears_on_the_rod_while_the_distal_link_curls_past_it() {
        let (s, h) = (0.014, 0.0075);
        let grip = Finger {
            middle: Some([s, h]),
            ..INDEX
        };
        let surface = Surface {
            gap: 0.,
            action: 0.,
            ..LINE
        };
        let (span, height) = (0.053, 0.002);
        let system = grip.mechanics(span, height).unwrap();
        let command = system.command(surface, 7.);
        let mut digit = Motion::default();
        for _ in 0..1600 {
            let pad = digit.step(system, surface, command, 0.00025);
            let [a, b, c] = grip.pose(span, height + digit.y).unwrap();
            let x = grip.length[0] * a.cos() + s * (a + b).cos() - h * (a + b).sin();
            let y = grip.length[0] * a.sin() + s * (a + b).sin() + h * (a + b).cos();
            assert!((span - x).hypot(height + pad.depth - y) < 1e-10);
            let tip = grip.length[0] * a.sin()
                + grip.length[1] * (a + b).sin()
                + grip.length[2] * (a + b + c).sin();
            assert!(tip > y + 0.01);
        }
        let pad = digit.step(system, surface, command, 0.00025);
        assert!((pad.force - 7.).abs() < 1e-4);
        assert!(grip.pose(0.069, 0.).is_none());
    }

    #[test]
    fn g0_reach_closes_the_three_bone_loop_or_refuses() {
        assert!(INDEX.pose(0.09, 0.06).is_none());
        assert!(INDEX.pose(0.001, 0.001).is_none());
        for z in [0.039, 0.05, 0.059] {
            let q = INDEX.pose(0.052, z).unwrap();
            let (mut x, mut y, mut a) = (0., 0., 0.);
            for (&length, angle) in INDEX.length.iter().zip(q) {
                a += angle;
                x += length * a.cos();
                y += length * a.sin();
            }
            assert!((x - 0.052).hypot(y - z) < 2e-9);
        }
    }

    #[test]
    fn g1_static_equilibrium_and_g3_tension_changes_seating() {
        let m = INDEX.mechanics(0.046, 0.051).unwrap();
        for tension in [120., 240.] {
            let s = Surface { tension, ..LINE };
            let mut digit = Motion::default();
            let command = m.command(s, 4.);
            let mut sample = fs_biomech::press::Touch::default();
            for _ in 0..1600 {
                sample = digit.step(m, s, command, 0.00025);
                assert!(digit.tension.into_iter().all(|f| f >= 0.));
                assert!(sample.force >= 0. && sample.displacement <= s.action);
            }
            if tension < 200. {
                assert_eq!(sample.displacement, s.action);
                assert!((sample.force - 4.).abs() < 1e-4);
            } else {
                assert!(sample.displacement < s.action);
                assert!((sample.force - s.reaction(sample.displacement)).abs() < 1e-6);
            }
            for _ in 0..2000 {
                sample = digit.step(m, s, [0.; 4], 0.00025);
            }
            assert_eq!(sample.force, 0.);
            assert!(digit.y.abs() < 1e-7);
        }
    }

    #[test]
    fn g1_slack_line_moves_freely_until_the_backing_takes_load() {
        // Push a loose cord into a groove, then let the finger lift.
        let line = Surface {
            tension: 0.,
            action: 0.005,
            ..LINE
        };
        let system = INDEX.mechanics(0.046, 0.051).unwrap();
        let mut digit = Motion::default();
        let mut free = false;
        let mut loaded = false;
        for force in [2., 0.] {
            let drive = system.command(line, force);
            for _ in 0..1600 {
                let touch = digit.step(system, line, drive, 0.00025);
                let travel = (digit.y - line.gap).max(0.);
                assert_eq!(touch.displacement, travel.min(line.action));
                assert_eq!(touch.depth, (travel - line.action).max(0.));
                if travel <= line.action {
                    assert_eq!(touch.force, 0.);
                    free |= travel > 0.;
                } else {
                    loaded |= touch.force > 0.;
                }
            }
        }
        assert!(free && loaded && digit.y < line.gap);
    }

    #[test]
    fn g1_light_touch_balances_both_spans_before_reaching_the_board() {
        // At the midpoint F = 2 T sin(theta). Invert that triangle
        // independently of the general, asymmetric contact solver.
        let m = INDEX.mechanics(0.046, 0.051).unwrap();
        let s = Surface {
            right: LINE.left,
            ..LINE
        };
        for goal in [0.4_f64, 2., 4., 6.] {
            let sine = goal / (2. * s.tension);
            let travel = s.left * sine / (1. - sine * sine).sqrt();
            let command = m.command(s, goal);
            let mut digit = Motion::default();
            let mut touch = fs_biomech::press::Touch::default();
            for _ in 0..2400 {
                touch = digit.step(m, s, command, 0.00025);
            }
            assert!(
                (touch.force - goal).abs() < 1e-4,
                "{goal} N, got {} N",
                touch.force
            );
            assert!((touch.displacement - travel.min(s.action)).abs() < 1e-7);
        }
    }

    #[test]
    fn g3_landing_needs_time_and_converges_on_step_refinement() {
        let m = INDEX.mechanics(0.046, 0.051).unwrap();
        let mut land = Vec::new();
        for hz in [4000, 8000, 16000] {
            let mut digit = Motion::default();
            let command = m.command(LINE, 5.);
            let first = (1..hz)
                .find(|_| digit.step(m, LINE, command, 1. / hz as f64).displacement == LINE.action)
                .unwrap();
            land.push(first as f64 / hz as f64);
        }
        assert!(land[0] > 0.002 && land[0] < 0.06, "{land:?}");
        assert!((land[0] - land[2]).abs() < 0.001, "{land:?}");
    }
}
