//! Sample-timed single-leaf player on the shared flaring duct.
//! Commands can interrupt any span. The slew belongs to the muscles,
//! independent of the size and subdivision of a host audio quantum.
#![cfg_attr(target_arch = "wasm32", allow(unsafe_code))]
use super::*;
use std::cell::RefCell;
#[path = "receiver/field.rs"]
mod field;

const DIGITS: usize = 9;
const PROBES: usize = 330;
const TIP: usize = 9;
const OUTLETS: usize = HOLES + 1;
const STRIDE: usize = TIP + OUTLETS;
const EXTRA: usize = BLOCK + PROBES;
const EARS: usize = EXTRA + BLOCK * STRIDE;

struct Player {
    voice: Voice,
    fingers: keybank::KeyBank<DIGITS>,
    lungs: respiratory::Boundary,
    packet: Vec<f32>,
    room: Option<field::Field<OUTLETS>>,
    impulses: Vec<f32>,
    started: bool,
}

impl Player {
    fn new(foil: bool) -> Option<Self> {
        let setup = profile::curved_setup(foil);
        let mut voice = Voice::new(setup).ok()?;
        let (fingers, mut lungs) = profile::lever_player(&voice, setup.description)?;
        if !lungs.ready(0.00094, None, Some(0.025)) {
            return None;
        }
        // Front row, centre of the recital pair in inlet coordinates.
        voice.receiver.active = Receiver::array(&voice.geometry, [1.38, -0.11, 0.])?;
        let mut packet = vec![0.; EARS + 2 * BLOCK];
        packet[..8].copy_from_slice(&[
            SAMPLE_RATE as f32,
            BLOCK as f32,
            CELLS as f32,
            STEPS as f32,
            HOLES as f32,
            PROBES as f32,
            TIP as f32,
            OUTLETS as f32,
        ]);
        Some(Self {
            voice,
            fingers,
            lungs,
            packet,
            room: None,
            impulses: Vec::new(),
            started: false,
        })
    }

    fn advance(&mut self, frames: usize, field: bool) -> Option<()> {
        if !(1..=BLOCK).contains(&frames) {
            return None;
        }
        self.started = true;
        let v = &mut self.voice;
        for i in 0..frames {
            self.fingers.advance(v);
            let at = EXTRA + STRIDE * i;
            let outlet = &mut self.packet[at + TIP..at + STRIDE];
            if field {
                outlet.fill(0.);
            }
            let s = self
                .lungs
                .couple::<false>(v, None, |column, _, _| {
                    // Rectangular aperture over this sample, for the picture
                    // only. Audio uses the directional receiver's filter.
                    if field {
                        for (j, q) in outlet[..HOLES].iter_mut().enumerate() {
                            *q += (column.outlet(j) / STEPS as f64) as f32;
                        }
                        outlet[HOLES] += (column.column.bell_flow / STEPS as f64) as f32;
                    }
                })
                .ok()?;
            let pa = s.microphone as f32;
            let r = s.reed;
            let tip = [
                s.inlet, s.mouth, s.breath, r.gap, r.velocity, r.jet, r.swept, r.tongue, r.contact,
            ]
            .map(|x| x as f32);
            if !pa.is_finite() || tip.iter().any(|x| !x.is_finite()) {
                v.failed = true;
                return None;
            }
            self.packet[i] = pa;
            if let Some(room) = &mut self.room {
                // Independent of the display switch. Use the sampling
                // filter on each source before adding the image paths.
                let mut q = [0.; OUTLETS];
                v.sources(&mut q);
                let [l, r] = room.receive(&q);
                if !l.is_finite() || !r.is_finite() {
                    v.failed = true;
                    return None;
                }
                self.packet[EARS + i] = l;
                self.packet[EARS + BLOCK + i] = r;
            }
            self.packet[at..at + TIP].copy_from_slice(&tip);
            if i + 1 == frames {
                // Share the recital's 330-channel layout. The interactive
                // column is rigid, so the wall travel stays at zero.
                let row = &mut self.packet[BLOCK..EXTRA];
                row[..HOLES].copy_from_slice(&v.lifts().map(|q| q as f32));
                self.fingers.observe(&mut row[24..69]);
                self.lungs.observe(v, &mut row[69..85]);
                row[85..89].copy_from_slice(&self.lungs.respiration(v));
                // The MRI tract already includes the cheeks. In this
                // packet the displacement is the actual corner opening.
                row[85] = self.lungs.corner_probes()[1] as f32;
                let step = CELLS / 76;
                for j in 0..=76 {
                    row[89 + j] = v.pressure(j * step) as f32;
                    if j < 76 {
                        let mid = j * step + step / 2;
                        row[166 + j] = (0.5 * (v.axial_flow(mid - 1) + v.axial_flow(mid))) as f32;
                    }
                }
                row[318..327].copy_from_slice(&tip);
                row[327..330].copy_from_slice(&s.power.map(|x| x as f32));
            }
        }
        Some(())
    }
}

thread_local! {
    static PLAYER: RefCell<Option<Player>> = const { RefCell::new(None) };
}

/// Return the header once. All pointers expire at the next export.
#[cfg_attr(target_arch = "wasm32", unsafe(export_name = "valve_init"))]
pub extern "C" fn init(foil: bool) -> *const f32 {
    PLAYER.with_borrow_mut(|slot| {
        *slot = Player::new(foil);
        slot.as_ref()
            .map_or(std::ptr::null(), |p| p.packet.as_ptr())
    })
}

/// Reserve one impulse per outlet per ear. The host writes all left
/// paths, then all right paths, before calling valve_listen.
#[cfg_attr(target_arch = "wasm32", unsafe(export_name = "valve_paths"))]
pub extern "C" fn paths(frames: usize) -> *mut f32 {
    PLAYER
        .with_borrow_mut(|slot| {
            let p = slot.as_mut()?;
            if !(257..=65536).contains(&frames) || p.started || p.room.is_some() {
                return None;
            }
            p.impulses = vec![0.; 2 * OUTLETS * frames];
            Some(p.impulses.as_mut_ptr())
        })
        .unwrap_or(std::ptr::null_mut())
}

/// Install a one-way observer before the first frame. The direct
/// microphone remains available in the first block of the packet.
#[cfg_attr(target_arch = "wasm32", unsafe(export_name = "valve_listen"))]
pub extern "C" fn listen() -> bool {
    PLAYER.with_borrow_mut(|slot| {
        let Some(p) = slot.as_mut() else { return false };
        if p.started || p.room.is_some() {
            return false;
        }
        let Some(room) = field::Field::new(&p.impulses) else {
            return false;
        };
        p.voice.observe_outlets();
        p.impulses = Vec::new();
        p.room = Some(room);
        true
    })
}

/// Absolute requests in SI units. A shade index of 24 selects full travel.
/// Refuse invalid gestures before changing any motor or acoustic state.
#[cfg_attr(target_arch = "wasm32", unsafe(export_name = "valve_gesture"))]
pub extern "C" fn command(
    pads: u32,
    pa: f64,
    gap: f64,
    support: f64,
    tongue: f64,
    tract: u32,
    strength: f64,
    shade: usize,
    lift: f64,
) -> bool {
    let air = match tract {
        0 => Voicing::AShortLow,
        1 => Voicing::BLongLow,
        2 => Voicing::BShortHigh,
        _ => return false,
    };
    if !(0.0..=1.).contains(&strength)
        || shade > HOLES
        || !(0.0..=1.).contains(&lift)
        || (shade < HOLES && pads & (1 << shade) == 0)
    {
        return false;
    }
    PLAYER
        .with_borrow_mut(|slot| {
            let p = slot.as_mut()?;
            let v = &mut p.voice;
            if !(0.0..=v.support_limit).contains(&support) {
                return None;
            }
            v.gesture(pads, pa, gap, tongue).ok()?;
            v.lip_support(support).ok()?;
            if shade < HOLES {
                v.shade(shade, lift).ok()?;
            }
            p.fingers.command(pads, v.shade, strength);
            p.lungs.command(tongue);
            v.voice_to(air);
            Some(())
        })
        .is_some()
}

/// Produce from 1 to 128 samples, final state and audio-rate tip probes.
#[cfg_attr(target_arch = "wasm32", unsafe(export_name = "valve_span"))]
pub extern "C" fn span(frames: usize, field: bool) -> *const f32 {
    PLAYER
        .with_borrow_mut(|slot| {
            let p = slot.as_mut()?;
            p.advance(frames, field)?;
            Some(p.packet.as_ptr())
        })
        .unwrap_or(std::ptr::null())
}

/// Once the sound has decayed, charge silent sleep to the lungs once.
#[cfg_attr(target_arch = "wasm32", unsafe(export_name = "valve_rest"))]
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
fn stereo_observer_follows_the_bell_without_changing_the_microphone() {
    let play = |stereo| {
        assert!(!init(false).is_null());
        if stereo {
            assert!(!listen());
            assert!(paths(256).is_null());
            assert!(!paths(301).is_null());
            PLAYER.with_borrow_mut(|slot| {
                let h = &mut slot.as_mut().unwrap().impulses;
                h[HOLES * 301 + 256] = 0.5;
                h[(OUTLETS + HOLES) * 301 + 300] = 0.25;
            });
            assert!(listen());
        }
        assert!(command(0, 1570., 0.00061, 0.04, 0., 0, 0.5, HOLES, 1.));
        let mut mic = Vec::new();
        let mut flux = vec![0.; 301];
        for i in 0..4096 {
            assert!(!span(1, i % 2 == 0).is_null());
            PLAYER.with_borrow(|slot| {
                let p = slot.as_ref().unwrap();
                mic.push(p.packet[0]);
                if stereo {
                    let mut sources = [0.; OUTLETS];
                    p.voice.sources(&mut sources);
                    flux.push(f64::from(sources[HOLES] as f32));
                    for (j, lag, gain) in [(EARS, 256, 0.5), (EARS + BLOCK, 300, 0.25)] {
                        let k = i + 301 - lag;
                        let pa = gain * (flux[k] - flux[k - 1]) * 48_000. * 1.204
                            / (4. * std::f64::consts::PI);
                        assert!((f64::from(p.packet[j]) - pa).abs() < 1e-6);
                    }
                }
            });
        }
        assert!(paths(301).is_null());
        assert!(!listen());
        if stereo {
            assert!(flux.iter().any(|q| q.abs() > 1e-5));
        }
        mic
    };
    assert_eq!(play(true), play(false));
}

#[test]
fn spans_and_sensors_do_not_change_the_sound() {
    let render = |fragment, field| {
        assert!(!init(false).is_null());
        assert!(span(0, field).is_null());
        assert!(span(BLOCK + 1, field).is_null());
        let mut audio = Vec::new();
        for (key, duration, pa, gap, load, tongue, tract) in [
            (0xd00008, 2304, 1890., 0.000579, 0.04, 0.26, 1),
            (0xd00008, 5901, 1890., 0.000579, 0.04, 0., 1),
            (0xd7a001, 4402, 2250., 0.000560, 0.4, 0., 2),
        ] {
            assert!(command(key, pa, gap, load, tongue, tract, 0.5, HOLES, 1.));
            assert!(!rest(800));
            if field {
                let over = 2.8_f64.next_up();
                assert!(!command(key, 1000., gap, over, tongue, 0, 0.5, HOLES, 1.));
                assert!(!command(key, 1000., gap, 0., tongue, 0, 0.5, 1, 0.7));
            }
            let mut left = duration;
            while left > 0 {
                let n = left.min(fragment);
                assert!(!span(n, field).is_null());
                PLAYER.with_borrow(|slot| {
                    let p = slot.as_ref().unwrap();
                    let row = &p.packet[BLOCK..EXTRA];
                    assert_eq!(row[321], p.packet[EXTRA + (n - 1) * STRIDE + 3]);
                    assert_eq!(row[85], p.lungs.corner_probes()[1] as f32);
                    let mid = CELLS / 152;
                    let q = |i| p.voice.axial_flow(i);
                    assert_eq!(row[166], ((q(mid - 1) + q(mid)) / 2.) as f32);
                    audio.extend_from_slice(&p.packet[..n]);
                });
                left -= n;
            }
        }
        audio
    };
    let whole = render(BLOCK, false);
    assert_eq!(whole, render(1, false));
    assert_eq!(whole, render(45, true));
    assert_eq!(whole, render(83, true));
    assert!(whole.iter().all(|x| x.is_finite() && x.abs() < 5.));
    assert!(whole.iter().any(|x| x.abs() > 0.01));
}
