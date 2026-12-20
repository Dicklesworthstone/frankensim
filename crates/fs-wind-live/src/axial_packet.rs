//! Axial microphone and final-state projection for a paired blade.
//! The browser keeps its three original names at the export boundary.
#![allow(unsafe_code)]
use super::*;
use std::cell::RefCell;

/// Frames per channel, decay time, then two planar impulse responses.
#[unsafe(export_name = "oboe_stereo")]
pub extern "C" fn stereo() -> *const f32 {
    audition::wind_stereo()
}

struct Player {
    voice: Voice,
    packet: [f32; BLOCK + 119],
}
thread_local! {
    static PLAYER: RefCell<Option<Player>> = const { RefCell::new(None) };
}

/// [frames/s, quantum, cells, bore stations, holes], then pairs
/// (axial position, diameter) and triples (position, diameter, height).
#[unsafe(export_name = "oboe_init")]
pub extern "C" fn init() -> *const f32 {
    // Fixed voicing and integrate::<false> need only the active tract
    // and the axial microphone. Skip the two off-axis bell patterns.
    let Ok(voice) = Voice::build::<false>(Setup {
        description: profile::CONSERVATOIRE_SOAKED,
        tapered_reed: false,
        side_loss: true,
        separated_jet: true,
        ..Setup::default()
    }) else {
        return std::ptr::null();
    };
    let mut packet = [0.; BLOCK + 119];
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
    PLAYER.with_borrow_mut(|slot| slot.insert(Player { voice, packet }).packet.as_ptr())
}

/// One 48 kHz block from the on-axis receiver and a final probe row.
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
    if hole > 23
        || (hole < 23 && (pads & (1 << hole) == 0 || !(0.0..=1.).contains(&lift)))
        || !(0.0..=2.5).contains(&support)
    {
        return std::ptr::null();
    }
    PLAYER
        .with_borrow_mut(|slot| {
            let Player { voice: v, packet } = slot.as_mut()?;
            v.gesture(pads, pascals, opening, tongue).ok()?;
            v.lip_support(support).ok()?;
            if hole < 23 {
                v.shade(hole, lift).ok()?
            }
            let drive = Drive {
                period: BLOCK as u32,
                pressure: [v.pressure, pascals],
                opening: [v.opening, opening],
            };
            for i in 0..BLOCK {
                let s = v
                    .integrate::<false>(Some((drive, i as u32)), |_, _, _| {})
                    .ok()?;
                packet[i] = (s.microphone / 20.) as f32;
                if i + 1 == BLOCK {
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
                    row[115..].copy_from_slice(&[h, w, a, s.breath].map(|x| x as f32));
                }
            }
            Some(packet.as_ptr())
        })
        .unwrap_or(std::ptr::null())
}
