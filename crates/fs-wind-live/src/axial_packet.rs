//! Selectable microphone and final-state projection for a paired blade.
//! Whole blocks and sample-timed spans use the same control ramps.
#![allow(unsafe_code)]
use super::*;
use std::cell::RefCell;

/// Frames per channel, decay time, then two planar impulse responses.
#[unsafe(export_name = "oboe_stereo")]
pub extern "C" fn stereo() -> *const f32 {
    audition::wind_stereo()
}

const DIGITS: usize = 9;
const AIRWAY: usize = 119 + 5 * DIGITS;
// Preserve the full contact layout, including the two fields for the
// projected inhale at rest. Append the four measured respiratory fields.
const BREATH: usize = AIRWAY + respiratory::SENSORS + 2;
// Metres beyond the bell, metres towards the keywork.
const MICS: [[f64; 2]; 4] = [[0.5, 0.], [-0.22, 0.55], [0., 0.45], [-0.35, 0.20]];

struct Player {
    voice: Voice,
    positions: receiver::Positions<{ MICS.len() }>,
    // Acoustic row, then nine advances, strokes, reactions, tendon loads
    // and passive torques. The first 119 entries retain their layout.
    packet: [f32; BLOCK + BREATH + 4],
    keys: Option<keybank::KeyBank<DIGITS>>,
    pump: Option<respiratory::Boundary>,
    recovery: respiratory::Recovery,
    strength: f64,
    ramp: Option<(Drive, u32)>,
}

impl Player {
    fn at_rest(&self) -> bool {
        // A midpoint pressure can retain a diminishing f64 remainder.
        // Check the completed command as well as the host's precision.
        self.voice.pressure as f32 == 0.
            && self
                .ramp
                .is_some_and(|(d, i)| i >= d.period && d.pressure[1] == 0.)
    }
}
thread_local! {
    static PLAYER: RefCell<Option<Player>> = const { RefCell::new(None) };
}

/// [frames/s, quantum, cells, bore stations, holes], then pairs
/// (axial position, diameter) and triples (position, diameter, height).
/// Then microphone count, sound speed, axial/radial pairs and XYZ rim centres.
#[unsafe(export_name = "oboe_init")]
pub extern "C" fn init() -> *const f32 {
    let Ok(voice) = Voice::build::<false>(Setup {
        description: profile::CONSERVATOIRE_SOAKED.yielding_pair(),
        pads: crate::PadModel::EqualArea,
        voicing: profile::CONSERVATOIRE_TRACT,
        tapered_reed: false,
        side_loss: true,
        separated_jet: true,
        ..Setup::default()
    }) else {
        return std::ptr::null();
    };
    let positions = receiver::Positions::new(&voice.geometry, &voice.receiver, MICS);
    let mut packet = [0.; BLOCK + BREATH + 4];
    let p = &voice.geometry;
    packet[..7].copy_from_slice(&[
        SAMPLE_RATE as f32,
        BLOCK as f32,
        CELLS as f32,
        (p.pieces.len() + 1) as f32,
        p.ports as f32,
        0.,
        (2. * p.pieces[0].r0) as f32,
    ]);
    let mut i = 7;
    for f in &p.pieces {
        packet[i..i + 2].copy_from_slice(&[f.x1 as f32, (2. * f.r1) as f32]);
        i += 2;
    }
    for h in &p.holes[..p.ports] {
        packet[i..i + 3].copy_from_slice(&[h.x as f32, (2. * h.radius) as f32, h.chimney as f32]);
        i += 3;
    }
    packet[i] = MICS.len() as f32;
    packet[i + 1] = profile::Gas::room().c() as f32;
    i += 2;
    for point in MICS {
        packet[i..i + 2].copy_from_slice(&point.map(|x| x as f32));
        i += 2;
    }
    for h in &p.holes[..p.ports] {
        packet[i..i + 3].copy_from_slice(&h.centre().map(|x| x as f32));
        i += 3;
    }
    PLAYER.with_borrow_mut(|slot| {
        slot.insert(Player {
            voice,
            positions,
            packet,
            keys: None,
            pump: None,
            recovery: [[0.; 7]; 200],
            strength: 0.5,
            ramp: None,
        })
        .packet
        .as_ptr()
    })
}

/// Change microphone without touching the reed, grip or control ramp.
#[unsafe(export_name = "oboe_listen")]
pub extern "C" fn listen(index: usize) -> bool {
    PLAYER.with_borrow_mut(|slot| {
        let Some(player) = slot else { return false };
        player.positions.select(index)
    })
}

/// One 48 kHz block from the selected receiver and a final probe row.
/// Interpolate player controls across the block at the solver rate.
#[unsafe(export_name = "oboe_block")]
pub extern "C" fn block(
    pads: u32,
    pascals: f64,
    opening: f64,
    support: f64,
    tongue: f64,
    hole: usize,
    lift: f64,
) -> *const f32 {
    if !begin(pads, pascals, opening, support, tongue, hole, lift, BLOCK) {
        return std::ptr::null();
    }
    span(0, BLOCK)
}

/// Enable a pre-fingered grip before the first drive. Thereafter this
/// control only changes recruitment on the next command. A legacy host
/// that never requests the grip keeps its original sound and probe row.
#[unsafe(export_name = "oboe_touch")]
pub extern "C" fn touch(strength: f64) -> bool {
    if !(0.0..=1.).contains(&strength) {
        return false;
    }
    PLAYER.with_borrow_mut(|slot| {
        let Some(player) = slot else { return false };
        if player.keys.is_none() {
            if player.ramp.is_some() {
                return false;
            }
            let card = include!("../../../data/instruments/descriptions/oboe/touch.rs");
            player.keys = Some(keybank::KeyBank::new(&player.voice, card));
        }
        player.strength = strength;
        true
    })
}

/// Seat the oral contacts before playing. Between phrases the host may
/// report the silent time skipped while the audio callback was asleep.
#[unsafe(export_name = "oboe_breath")]
pub extern "C" fn breath(quiet_frames: u32) -> bool {
    PLAYER.with_borrow_mut(|slot| {
        let Some(p) = slot else { return false };
        if p.pump.is_some() && !p.at_rest() {
            return false;
        }
        if let Some(pump) = &mut p.pump {
            pump.inhale(quiet_frames);
            return true;
        }
        if p.ramp.is_some() || quiet_frames != 0 || p.keys.is_none() {
            return false;
        }
        let card = include!("../../../data/instruments/descriptions/oboe/embouchure.rs");
        p.pump = respiratory::Boundary::new(&p.voice, card);
        p.pump.is_some()
    })
}

/// Poise the tongue and recruit the cheeks before the first frame.
/// Clearance in metres, cheek effort as a fraction of full tension,
/// and respiratory load compensation time in seconds.
#[unsafe(export_name = "oboe_posture")]
pub extern "C" fn posture(clearance_m: f64, brace: f64, response_s: f64) -> bool {
    PLAYER.with_borrow_mut(|slot| {
        let Some(p) = slot else { return false };
        p.ramp.is_none()
            && p.pump
                .as_mut()
                .is_some_and(|b| b.ready(clearance_m, Some(brace), Some(response_s)))
    })
}

/// Project four seconds of quiet recovery for the observer. Only
/// oboe_breath charges the skipped interval to the live player.
#[unsafe(export_name = "oboe_recovery")]
pub extern "C" fn recovery() -> *const f32 {
    PLAYER.with_borrow_mut(|slot| {
        let Some(p) = slot else {
            return std::ptr::null();
        };
        let Some(pump) = &p.pump else {
            return std::ptr::null();
        };
        if !p.at_rest() {
            return std::ptr::null();
        }
        pump.recovery(&mut p.recovery);
        p.recovery.as_flattened().as_ptr()
    })
}

/// Start a fresh interval at the *current* motor command. A command
/// can interrupt an unfinished ramp but cannot change any earlier sample.
#[unsafe(export_name = "oboe_begin")]
pub extern "C" fn begin(
    pads: u32,
    pascals: f64,
    opening: f64,
    support: f64,
    tongue: f64,
    hole: usize,
    lift: f64,
    frames: usize,
) -> bool {
    if !(1..=BLOCK).contains(&frames)
        || hole > 23
        || (hole < 23 && (pads & (1 << hole) == 0 || !(0.0..=1.).contains(&lift)))
        || !(0.0..=2.5).contains(&support)
    {
        return false;
    }
    PLAYER
        .with_borrow_mut(|slot| {
            let Player {
                voice: v,
                ramp,
                keys,
                pump,
                strength,
                ..
            } = slot.as_mut()?;
            v.gesture(pads, pascals, opening, tongue).ok()?;
            v.lip_support(support).ok()?;
            if hole < 23 {
                v.shade(hole, lift).ok()?
            }
            if let Some(bank) = keys {
                bank.command(pads, v.shade, *strength);
            }
            if let Some(boundary) = pump {
                boundary.command(tongue);
            }
            // Commands describe the unloaded grip. Interpolating from
            // the displaced lips would feed their motion back into the
            // muscles on every packet. On interruption, use the boundary
            // between samples, not the last acoustic midpoint.
            let motor = ramp.filter(|_| pump.is_some());
            // A key or tongue event can repeat the same breath and
            // aperture deadline. Keep the original substep clock in
            // that case. Recomputing a shorter line rounds differently
            // and also changes where the respiratory limit is applied.
            if let Some((d, elapsed)) = motor
                && elapsed + frames as u32 == d.period
                && d.pressure[1] == pascals
                && d.opening[1] == opening
            {
                return Some(());
            }
            let (head, gap) = motor.map_or((v.pressure, v.opening), |(d, elapsed)| {
                let command = |[a, b]: [f64; 2]| {
                    if elapsed == d.period {
                        b
                    } else {
                        a + (b - a) * elapsed as f64 / d.period as f64
                    }
                };
                (command(d.pressure), command(d.opening))
            });
            let drive = Drive {
                period: frames as u32,
                pressure: [head, pascals],
                opening: [gap, opening],
            };
            *ramp = Some((drive, 0));
            Some(())
        })
        .is_some()
}

/// Write [start, end) in the packet, advancing exactly that many frames.
/// Packet offsets never change the phase of the current control interval.
#[unsafe(export_name = "oboe_span")]
pub extern "C" fn span(start: usize, end: usize) -> *const f32 {
    if start >= end || end > BLOCK {
        return std::ptr::null();
    }
    PLAYER
        .with_borrow_mut(|slot| {
            let Player {
                voice: v,
                positions,
                packet,
                ramp,
                keys,
                pump,
                ..
            } = slot.as_mut()?;
            let (drive, phase) = ramp.as_mut()?;
            if v.failed || *phase + (end - start) as u32 > drive.period {
                return None;
            }
            for i in start..end {
                positions.prepare(&mut v.receiver);
                let line = Some((*drive, *phase));
                let s = if let Some(bank) = keys {
                    bank.advance(v);
                    if let Some(boundary) = pump {
                        boundary.sample(v, *drive, *phase)
                    } else {
                        v.propagate::<false>(line, |_, _, _| {})
                    }
                } else {
                    v.integrate::<false>(line, |_, _, _| {})
                }
                .ok()?;
                *phase += 1;
                packet[i] = (s.microphone / 20.) as f32;
                if i + 1 == end {
                    let row = &mut packet[BLOCK..];
                    row[..5].copy_from_slice(
                        &[s.mouth, s.inlet, s.reed.gap, s.reed.jet, s.bell_flow].map(|x| x as f32),
                    );
                    for j in 0..23 {
                        row[5 + j] = v.lifts()[j] as f32;
                        row[28 + j] = v.outlet(j) as f32;
                    }
                    for j in 0..64 {
                        row[51 + j] = v.pressure((j * CELLS + 31) / 63) as f32
                    }
                    let [h, w, a, ..] = v.section(s.reed.gap);
                    row[115..119].copy_from_slice(&[h, w, a, s.breath].map(|x| x as f32));
                    if let Some(bank) = keys {
                        bank.observe(&mut row[119..AIRWAY]);
                    }
                    if let Some(boundary) = pump {
                        boundary.observe(v, &mut row[AIRWAY..AIRWAY + respiratory::SENSORS]);
                        row[BREATH..].copy_from_slice(&boundary.respiration(v));
                    }
                }
            }
            Some(packet.as_ptr())
        })
        .unwrap_or(std::ptr::null())
}
