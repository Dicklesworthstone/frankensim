//! Paired leaves, ten contacts and a folded column. The control thread
//! divides a quantum wherever a new physical request takes effect.
#![cfg_attr(target_arch = "wasm32", allow(unsafe_code))]
use super::*;
use crate::{BLOCK, CELLS, Receiver, SAMPLE_RATE, STEPS};
use std::cell::RefCell;

const PROBES: usize = 259;
const TIP: usize = 16;
const EXTRA: usize = BLOCK + PROBES;
const WINDOW: usize = SAMPLE_RATE / 240;

struct Player {
    voice: Voice,
    hands: KeyBank<10>,
    lungs: Boundary,
    packet: Vec<f32>,
    work: [[f64; 4]; WINDOW],
    cursor: usize,
}

impl Player {
    fn new(metal: bool) -> Option<Self> {
        // No tract selector here. Prepare just the one MRI airway in use.
        let mut voice = diffuser(Voice::build::<false>(setup(metal)).ok()?).ok()?;
        let (hands, lungs) = contacts(&voice)?;
        let route = Route::assemble();
        // Direct field at the centre of the stalls pair, using the same
        // physical coordinates as the room's 25 instrumental sources.
        voice.receiver.active = Receiver::direct(&voice.geometry, [6.80, 5.54, 1.38], |i| {
            route.source(&voice.geometry, i)
        })?;
        let mut packet = vec![0.; EXTRA + BLOCK * TIP];
        packet[..6]
            .copy_from_slice(&[SAMPLE_RATE, BLOCK, CELLS, STEPS, PROBES, TIP].map(|x| x as f32));
        Some(Self {
            voice,
            hands,
            lungs,
            packet,
            work: [[0.; 4]; WINDOW],
            cursor: 0,
        })
    }

    fn advance(&mut self, frames: usize) -> Option<()> {
        if !(1..=BLOCK).contains(&frames) {
            return None;
        }
        let v = &mut self.voice;
        for i in 0..frames {
            self.hands.advance(v);
            let s = self.lungs.couple::<false>(v, None, |_, _, _| {}).ok()?;
            let pa = s.microphone as f32;
            let tip = aperture(v, s);
            if !pa.is_finite() || tip.iter().any(|x| !x.is_finite()) {
                v.failed = true;
                return None;
            }
            self.packet[i] = pa;
            let at = EXTRA + i * TIP;
            self.packet[at..at + TIP].copy_from_slice(&tip);
            let [a, b, c] = s.power;
            self.work[self.cursor] = [a, b, c, s.inlet * s.inlet];
            self.cursor = (self.cursor + 1) % WINDOW;
            if i + 1 == frames {
                // Match the recital window even at a one-frame split.
                let mut total = [0.; 4];
                for sample in &self.work {
                    for j in 0..4 {
                        total[j] += sample[j];
                    }
                }
                let mut row = [0.; 256];
                self.hands.observe(&mut row[..50]);
                self.lungs.observe(v, &mut row[50..66]);
                row[228..230].copy_from_slice(&self.lungs.corner_probes().map(|x| x as f32));
                project(v, s, total.map(|x| x / WINDOW as f64), &mut row);
                self.packet[BLOCK..BLOCK + 256].copy_from_slice(&row);
                self.packet[BLOCK + 256..EXTRA].copy_from_slice(&tip[4..7]);
            }
        }
        Some(())
    }
}

thread_local! {
    static PLAYER: RefCell<Option<Player>> = const { RefCell::new(None) };
}

/// Read the six-word header immediately. Pointers expire on the next call.
#[cfg_attr(target_arch = "wasm32", unsafe(export_name = "folded_init"))]
pub extern "C" fn init(metal: bool) -> *const f32 {
    PLAYER.with_borrow_mut(|slot| {
        *slot = Player::new(metal);
        slot.as_ref()
            .map_or(std::ptr::null(), |p| p.packet.as_ptr())
    })
}

/// Apply all requests at one sample. Reject a bad limit before a valid
/// pressure or fingering can move the player.
#[cfg_attr(target_arch = "wasm32", unsafe(export_name = "folded_pose"))]
pub extern "C" fn pose(pads: u32, pa: f64, gap: f64, support: f64, tongue: f64, lift: f64) -> bool {
    if !(0.0..=2.5).contains(&support)
        || !(0.0..=1.).contains(&lift)
        || (lift < 1. && pads & (1 << 3) == 0)
    {
        return false;
    }
    PLAYER
        .with_borrow_mut(|slot| {
            let p = slot.as_mut()?;
            let v = &mut p.voice;
            v.gesture(pads, pa, gap, tongue).ok()?;
            v.lip_support(support).ok()?;
            if lift < 1. {
                v.shade(3, lift).ok()?;
            }
            p.hands.command(pads, v.shade, 0.5);
            p.lungs.command(tongue);
            Some(())
        })
        .is_some()
}

/// Return the direct microphone in Pa, final state and audio-rate probes.
#[cfg_attr(target_arch = "wasm32", unsafe(export_name = "folded_span"))]
pub extern "C" fn span(frames: usize) -> *const f32 {
    PLAYER
        .with_borrow_mut(|slot| {
            let p = slot.as_mut()?;
            p.advance(frames)?;
            Some(p.packet.as_ptr())
        })
        .unwrap_or(std::ptr::null())
}

/// Charge the time spent asleep once, after depressurisation.
#[cfg_attr(target_arch = "wasm32", unsafe(export_name = "folded_rest"))]
pub extern "C" fn rest(frames: u32) -> bool {
    PLAYER.with_borrow_mut(|slot| {
        let Some(p) = slot.as_mut() else { return false };
        if p.voice.failed || p.voice.target != 0. || p.voice.pressure as f32 != 0. {
            return false;
        }
        p.lungs.inhale(frames);
        true
    })
}

#[test]
fn closed_short_branches_decay_after_an_impulse() {
    let spec = setup(false);
    let mut profile = spec.description.lower(false);
    profile.set_rise(spec.pads);
    for (cells, rate) in [(152, 144_000), (304, 240_000), (304, 288_000)] {
        let mut column = crate::Column::new(&profile, cells, 1. / rate as f64, spec);
        let mut start = [0_f64; 2];
        let mut end = [0_f64; 2];
        for k in 0..rate / 2 {
            column
                .step(&[0.; HOLES], |_, _| Some(if k == 0 { 1e-5 } else { 0. }))
                .unwrap();
            for (j, port) in [19, 21].into_iter().enumerate() {
                let p = column.chimney_pressure(port);
                assert!(p.is_finite());
                if k < rate / 10 {
                    start[j] += p * p;
                } else if k >= rate * 4 / 10 {
                    end[j] += p * p;
                }
            }
        }
        for (a, b) in start.into_iter().zip(end) {
            assert!(
                a > 0. && b < a * 0.1,
                "{cells} cells, {rate} Hz: {a} -> {b}"
            );
        }
    }
}

#[test]
fn physical_requests_are_independent_of_packet_boundaries() {
    let render = |metal: bool, n: usize| {
        assert!(!init(metal).is_null());
        assert!(span(0).is_null() && span(BLOCK + 1).is_null());
        let mut result = Vec::new();
        for (pads, pa, gap, support, lift, frames) in [
            (14674435, 4439., 0.000441, 0.434, 1., 9343),
            (14589960, 3698., 0.000508, 0.356, 0.50, 5083),
        ] {
            assert!(pose(pads, pa, gap, support, 0., lift));
            assert!(!rest(500));
            if n != BLOCK {
                assert!(!pose(0, 1500., gap, support, 0., 0.25));
                assert!(!pose(pads, 1500., gap, f64::NAN, 0., 1.));
            }
            let mut left = frames;
            while left > 0 {
                let len = left.min(n);
                assert!(!span(len).is_null());
                PLAYER.with_borrow(|slot| {
                    let p = &slot.as_ref().unwrap().packet;
                    result.extend_from_slice(&p[..len]);
                    if left == len {
                        assert_eq!(p[BLOCK + 251], p[EXTRA + (len - 1) * TIP + 3]);
                        result.extend_from_slice(&p[BLOCK..EXTRA]);
                    }
                });
                left -= len;
            }
        }
        result
    };
    let plain = render(false, BLOCK);
    assert!(plain[4800..9300].iter().any(|x| x.abs() > 0.001));
    assert_eq!(plain, render(false, 83));
    assert_ne!(plain[..9300], render(true, 64)[..9300]);
}
