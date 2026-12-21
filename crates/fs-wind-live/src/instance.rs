//! The engine behind the wasm exports in `wasm.rs`: one voice per instance,
//! held in thread-local storage. Every function is safe Rust; it returns
//! pointers into buffers this module owns and never reads a host pointer.
use super::*;
use std::cell::RefCell;

mod grip;
mod pad;
#[path = "respiration.rs"]
mod respiration;

const FRAMES: usize = BLOCK;
const STRIDE: usize = 8;
const LIFT: usize = 14 + CELLS;
const OUTFLOW: usize = LIFT + HOLES;
const MOUTH: usize = OUTFLOW + HOLES;
const CHIMNEY: usize = MOUTH + 2;
const AIRWAY: usize = CHIMNEY + HOLES;
const REED_MASS: usize = AIRWAY + 3 + 44 * 2;
const BLADE: usize = REED_MASS + 1;
const AXIAL: usize = BLADE + 1 + 2 * bending::N;
const RAIL: usize = AXIAL + CELLS / 8;
const LIP: usize = RAIL + 2;
const THROAT: usize = LIP + 2;
const LOWER: usize = THROAT + 5;
const STAND: usize = LOWER + 64;
const PROBES: usize = STAND + 2;

struct Engine {
    voice: Voice,
    player: Option<Box<grip::Player>>,
    intake: Option<Box<intake::Intake>>,
    setup: Setup,
    test: Option<Pulse>,
    map: Option<field::Field>,
    geometry: Vec<f32>,
    block: Vec<f32>,
}

struct Pulse {
    bore: Column,
    mask: u32,
    pads: [f64; HOLES],
    output: [f32; 1024],
}

thread_local! {
    static INSTANCE: RefCell<Option<Engine>> = const { RefCell::new(None) };
}

pub(crate) use super::audition::wind_stereo;

fn load(code: u32) -> Option<Voicing> {
    Some(match code {
        0 => Voicing::Open,
        16 => Voicing::Mid,
        32 => Voicing::High,
        48 => Voicing::Reservoir,
        1024 => Voicing::Aw,
        2048 => Voicing::Ee,
        1056 => Voicing::AShortLow,
        1072 => Voicing::AShortMid,
        2064 => Voicing::AShortHigh,
        2080 => Voicing::BShortLow,
        2096 => Voicing::BShortMid,
        3072 => Voicing::BShortHigh,
        3088 => Voicing::BLongLow,
        3104 => Voicing::BLongMid,
        3120 => Voicing::BLongHigh,
        _ => return None,
    })
}

pub(crate) fn wind_voice(code: u32) -> bool {
    let Some(next) = load(code) else {
        return false;
    };
    INSTANCE.with(|slot| {
        let mut binding = slot.borrow_mut();
        let Some(engine) = binding.as_mut() else {
            return false;
        };
        engine.voice.voice_to(next);
        true
    })
}

pub(crate) fn wind_minimum_rest() -> f64 {
    INSTANCE.with(|slot| {
        slot.borrow()
            .as_ref()
            .map_or(f64::NAN, |engine| engine.voice.reed.minimum_rest())
    })
}

pub(crate) fn wind_release_frames() -> u32 {
    INSTANCE.with(|slot| {
        slot.borrow().as_ref().map_or(0, |engine| {
            let p = &engine.voice.geometry;
            (p.tongue_force * SAMPLE_RATE as f64 / p.tongue_slew).round() as u32
        })
    })
}

pub(crate) fn wind_init(flags: u32, distance: f64) -> *const f32 {
    // Upper bits: reference, uncut 14K, thin solid 14K, cellular 14K.
    let description = match ((flags >> 23) & 3, flags & (1 << 28) != 0) {
        (0, false) => profile::ORIGINAL,
        (1, false) => profile::HYBRID,
        (2, false) => profile::CLT051,
        (3, false) => profile::CLT077_078,
        (2, true) => profile::HYBRID_051,
        (3, true) => profile::HYBRID_077_078,
        _ => return std::ptr::null(),
    };
    let description = if flags & (1 << 25) != 0 {
        description.yamaha_4c()
    } else {
        description
    };
    let pads = match (flags >> 16) & 3 {
        0 => PadModel::Unloaded,
        1 => PadModel::EqualArea,
        2 => PadModel::High,
        _ => return std::ptr::null(),
    };
    let reed_model = match ((flags >> 26) & 1, (flags >> 13) & 3) {
        (0, 0) => ReedModel::Reference,
        (0, 1) => ReedModel::Bending,
        (0, 2) => ReedModel::Firm,
        (0, 3) => ReedModel::Plasticover,
        (1, 1) => ReedModel::Forestone,
        _ => return std::ptr::null(),
    };
    let Some(voicing) = load(flags & (3072 | 48)) else {
        return std::ptr::null();
    };
    let setup = Setup {
        description,
        barrel_pull: flags & 1 != 0,
        tapered_chamber: flags & 262144 != 0,
        moving_reed: flags & 2 == 0,
        corrected_holes: flags & 4 == 0,
        interaction: flags & 2097152 != 0,
        broadband_bell: flags & 524288 == 0,
        directional: flags & 1048576 == 0,
        pads,
        room_air: flags & 8 != 0,
        microphone_m: distance,
        voicing,
        mri_airway: flags & (1 << 29) != 0,
        unsteady: flags & 64 == 0,
        separated_jet: flags & 32768 != 0,
        side_rails: flags & 4194304 != 0,
        turbulence: flags & 128 == 0,
        side_loss: flags & 256 != 0,
        tapered_reed: flags & 512 == 0,
        reed_model,
        lip_center_m: (flags & (1 << 27) != 0).then_some(0.010),
        tongue_load: flags & 4096 == 0,
    };
    let result = match flags >> 30 {
        0 => Voice::new(setup),
        kind => Voice::yellow_gold(setup, kind >= 2, kind == 3),
    };
    let Ok(voice) = result else {
        return std::ptr::null();
    };
    let p = &voice.geometry;
    let mut geometry = vec![
        19.0,
        SAMPLE_RATE as f32,
        FRAMES as f32,
        STRIDE as f32,
        PROBES as f32,
        CELLS as f32,
        HOLES as f32,
        p.pieces.len() as f32,
        p.length as f32,
        p.barrel as f32,
    ];
    for s in &p.pieces {
        geometry.extend([s.x0, s.x1, s.r0, s.r1].map(|v| v as f32));
    }
    for h in &p.holes {
        geometry.extend([h.x, h.radius, h.chimney, h.bore].map(|v| v as f32));
    }
    geometry.extend([voice.reed.face as f32, voice.reed.tongue_projection as f32]);
    // One half-section every 0.5 mm. The opposite rail is its reflection.
    for i in 0..=135 {
        let x = i as f64 * 0.0005;
        let r = p.blade.half_width(x);
        geometry.extend([x, r, p.blade.facing(x), p.blade.displacement(x)].map(|v| v as f32));
        for k in 0..=8 {
            geometry.push(p.blade.thickness(x, k as f64 * r / 8.) as f32);
        }
    }
    for h in &p.holes {
        geometry.extend([h.pad_radius, h.rise].map(|v| v as f32));
    }
    geometry.push(profile::RIM_WIDTH as f32);
    geometry.extend(p.holes.iter().map(|h| h.azimuth as f32));
    geometry.extend([p.mouthpiece_length, p.barrel_span, profile::BARREL_SOCKET].map(|s| s as f32));

    for h in &p.holes {
        geometry.extend([h.inlet as f32, h.cut as f32]);
    }
    geometry.extend(voice.lip_patch().unwrap_or_default().map(|x| x as f32));
    if let Some(observer) = voice.gold_observer() {
        geometry.extend(observer);
    }
    let ptr = geometry.as_ptr();
    // On-axis PCM, decimated probes, broadside PCM, then both bell signals.
    // Both microphones receive the same waves as the listener switches views.
    // The two spot microphone channels follow the outgoing flow history.
    // Three full-rate pressure taps are read-only observers of that solve.
    // The two stand channels follow the pressure taps.
    let block = vec![0.0; (11 + field::CHANNELS) * FRAMES + FRAMES / STRIDE * PROBES];
    INSTANCE.with(|slot| {
        *slot.borrow_mut() = Some(Engine {
            voice,
            player: None,
            intake: None,
            setup,
            test: None,
            map: None,
            geometry,
            block,
        })
    });
    ptr
}

pub(crate) fn wind_player(effort: f64) -> *const f32 {
    INSTANCE.with(|slot| {
        let mut binding = slot.borrow_mut();
        let Some(engine) = binding.as_mut() else {
            return std::ptr::null();
        };
        if !(0.0..=1.0).contains(&effort) {
            return std::ptr::null();
        }
        if engine.player.is_none() {
            engine.player = grip::Player::new(&engine.voice).map(Box::new);
        }
        let Some(player) = engine.player.as_mut() else {
            return std::ptr::null();
        };
        engine
            .intake
            .get_or_insert_with(|| Box::new(intake::Intake::new()));
        player.effort = effort;
        player.observations().as_ptr()
    })
}

pub(crate) fn wind_reach(left: u32, right: u32) -> bool {
    INSTANCE.with(|slot| {
        slot.borrow_mut()
            .as_mut()
            .and_then(|e| e.player.as_mut())
            .is_some_and(|player| player.prepare(left as usize, right as usize))
    })
}

pub(crate) fn wind_inhale(frames: u32) -> bool {
    INSTANCE.with(|slot| {
        let mut binding = slot.borrow_mut();
        let Some(e) = binding.as_mut() else {
            return false;
        };
        let length = e.voice.geometry.length;
        let Some(player) = e.player.as_ref() else {
            return false;
        };
        e.intake.as_mut().is_some_and(|breath| {
            breath.start(
                frames as usize,
                player.pump.missing(),
                [
                    length + e.setup.microphone_m,
                    e.voice.spot.mouth_distance(length),
                ],
            )
        })
    })
}

pub(crate) fn wind_inflow() -> f64 {
    INSTANCE.with(|slot| {
        slot.borrow()
            .as_ref()
            .and_then(|e| e.intake.as_ref())
            .map_or(0., |b| b.flow)
    })
}

pub(crate) fn wind_sources() -> *mut f32 {
    INSTANCE.with(|slot| {
        let mut binding = slot.borrow_mut();
        let Some(engine) = binding.as_mut() else {
            return std::ptr::null_mut();
        };
        engine
            .map
            .get_or_insert_with(|| {
                field::Field::new(&engine.voice.geometry, engine.setup.directional)
            })
            .flows
            .as_mut_ptr()
    })
}

pub(crate) fn wind_field() -> *const f32 {
    INSTANCE.with(|slot| {
        let mut binding = slot.borrow_mut();
        let Some(map) = binding.as_mut().and_then(|e| e.map.as_mut()) else {
            return std::ptr::null();
        };
        if !map.flows.iter().all(|u| u.is_finite()) {
            return std::ptr::null();
        }
        map.project();
        map.image.as_ptr()
    })
}

pub(crate) fn wind_pulse(mask: u32, start: bool) -> *const f32 {
    if mask >= 1 << HOLES {
        return std::ptr::null();
    }
    INSTANCE.with(|slot| {
        let mut slot = slot.borrow_mut();
        let Some(engine) = slot.as_mut() else {
            return std::ptr::null();
        };
        if start {
            engine.test = Some(Pulse {
                bore: Column::new(&engine.voice.geometry, CELLS, DT, engine.setup),
                mask,
                pads: std::array::from_fn(|i| ((mask >> i) & 1) as f64),
                output: [0.; 1024],
            });
        }
        let Some(pulse) = engine.test.as_mut().filter(|p| p.mask == mask) else {
            return std::ptr::null();
        };
        const DRIVE: f64 = 1e-9;
        for (i, y) in pulse.output.iter_mut().enumerate() {
            let q = if start && i == 0 { DRIVE } else { 0. };
            let Some(p) = pulse.bore.step(&pulse.pads, |_, _| Some(q)) else {
                return std::ptr::null();
            };
            *y = (p / DRIVE) as f32;
        }
        pulse.output.as_ptr()
    })
}

pub(crate) fn wind_geometry() -> *const f32 {
    INSTANCE.with(|slot| {
        slot.borrow()
            .as_ref()
            .map_or(std::ptr::null(), |engine| engine.geometry.as_ptr())
    })
}

pub(crate) fn wind_fingering(index: u32) -> u32 {
    profile::fingering(index as usize).unwrap_or(u32::MAX)
}

pub(crate) fn wind_spot(x: f64, z: f64) -> bool {
    INSTANCE.with(|slot| {
        slot.borrow_mut()
            .as_mut()
            .is_some_and(|engine| engine.voice.place_microphone(x, z))
    })
}

// Mirrors the host export argument for argument (clippy exempts the extern fn).
#[allow(clippy::too_many_arguments)]
pub(crate) fn wind_stand(
    x0: f64,
    z0: f64,
    x1: f64,
    z1: f64,
    x2: f64,
    z2: f64,
    x3: f64,
    z3: f64,
    offset: usize,
) -> bool {
    if offset >= SAMPLE_RATE / 40 {
        return false;
    }
    INSTANCE.with(|slot| {
        slot.borrow_mut().as_mut().is_some_and(|engine| {
            let voice = &mut engine.voice;
            let points = [[x0, z0], [x1, z1], [x2, z2], [x3, z3]];
            if !voice.stand_segment(points) {
                return false;
            }
            // A geometry change can restart the engine mid-segment.
            voice.stand.as_mut().unwrap().elapsed = offset * STEPS;
            true
        })
    })
}

pub(crate) fn wind_block(pads: u32, pressure: f64, opening: f64, tongue: f64) -> *const f32 {
    render(0..FRAMES, pads, pressure, opening, tongue, None)
}

// Mirrors the host export argument for argument (clippy exempts the extern fn).
#[allow(clippy::too_many_arguments)]
pub(crate) fn wind_span(
    start: usize,
    end: usize,
    pads: u32,
    tongue: f64,
    offset: u32,
    period: u32,
    p0: f64,
    p1: f64,
    y0: f64,
    y1: f64,
) -> *const f32 {
    if start >= end
        || end > FRAMES
        || offset > period
        || end - start > (period - offset) as usize
        || !(0.0..=5000.).contains(&p1)
        || !y0.is_finite()
        || !y1.is_finite()
        || !(y1 - y0).is_finite()
    {
        return std::ptr::null();
    }
    let drive = Drive {
        period,
        pressure: [p0, p1],
        opening: [y0, y1],
    };
    render(start..end, pads, p0, y0, tongue, Some((drive, offset)))
}

fn render(
    range: std::ops::Range<usize>,
    pads: u32,
    pressure: f64,
    opening: f64,
    tongue: f64,
    line: Option<(Drive, u32)>,
) -> *const f32 {
    INSTANCE.with(|slot| {
        let mut binding = slot.borrow_mut();
        let Some(Engine {
            voice,
            player,
            intake,
            block,
            setup,
            ..
        }) = binding.as_mut()
        else {
            return std::ptr::null();
        };
        let opening = if line.is_some() {
            opening.clamp(voice.reed.minimum_rest(), 0.00065)
        } else {
            opening
        };
        if voice.gesture(pads, pressure, opening, tongue).is_err() {
            return std::ptr::null();
        }
        let (audio, trace) = block.split_at_mut(FRAMES);
        let (trace, side) = trace.split_at_mut(FRAMES / STRIDE * PROBES);
        let (side, flows) = side.split_at_mut(3 * FRAMES);
        let (flows, rest) = flows.split_at_mut(field::CHANNELS * FRAMES);
        let (spot, sensors) = rest.split_at_mut(2 * FRAMES);
        let (sensors, stand) = sensors.split_at_mut(3 * FRAMES);
        // Almeida et al. (2023), §2.1. The mouthpiece tap is 30 mm from
        // the reed tip. In the equivalent-cylinder comparison preserve its
        // fraction of the chamber before the common exit cone. Interpret
        // 20.5 mm from the junction as measured from the external shoulder
        // (Li et al. 2016, Fig. 1). Pull moves the barrel and tap together.
        let p = &voice.geometry;
        let chamber = if setup.tapered_chamber {
            0.030
        } else {
            let cone = p.pieces[1];
            0.030 * p.pieces[0].x1 / (p.mouthpiece_length - (cone.x1 - cone.x0))
        };
        let taps = [chamber, p.barrel - profile::BARREL_SOCKET + 0.0205].map(|x| {
            let u = x * CELLS as f64 / p.length;
            (u as usize, u.fract())
        });
        // A pressure-limited player can run out of air mid-note. Wait
        // for an actual rest command before allowing quiet recovery.
        let rest = pressure == 0. && line.is_none_or(|(d, _)| d.pressure[1] == 0.);
        let first = range.start;
        if first == 0
            && let Some(p) = player
        {
            p.begin_block();
        }
        for (i, sample) in audio.iter_mut().enumerate().take(range.end).skip(first) {
            let control = line.map(|(drive, offset)| (drive, offset + (i - first) as u32));
            let result = match player {
                Some(p) => p.step(voice, control, opening),
                None => voice.advance(control).map(|s| (s, 0.)),
            };
            let Ok((s, flow)) = result else {
                return std::ptr::null();
            };
            let [axis, close] = intake.as_mut().map_or([0.; 2], |b| b.step());
            if let (Some(player), Some(draw)) = (player.as_mut(), intake.as_ref()) {
                player.breathe(flow, draw.flow, s.breath, rest);
            }
            *sample = (s.microphone + axis) as f32;
            side[i] = s.broadside as f32;
            side[FRAMES + i] = s.bell_pressure[0] as f32;
            side[2 * FRAMES + i] = s.bell_pressure[1] as f32;
            spot[i] = (s.spot.0 + close) as f32;
            spot[FRAMES + i] = s.spot.1 as f32;
            stand[i] = s.stand.0 as f32;
            stand[FRAMES + i] = s.stand.1 as f32;
            for (k, (j, a)) in taps.into_iter().enumerate() {
                sensors[k * FRAMES + i] =
                    ((1. - a) * voice.pressure(j) + a * voice.pressure(j + 1)) as f32;
            }
            sensors[2 * FRAMES + i] = s.mouth as f32;
            let row = &mut flows[i * field::CHANNELS..];
            for (j, u) in row[..HOLES].iter_mut().enumerate() {
                *u = voice.outlet(j) as f32;
            }
            row[HOLES] = s.bell_flow as f32;
            row[HOLES + 1] = (voice.column.bell_incident - s.bell_flow) as f32;
            if !sample.is_finite()
                || !(0..3).all(|j| side[j * FRAMES + i].is_finite())
                || !(0..3).all(|j| sensors[j * FRAMES + i].is_finite())
                || !spot[i].is_finite()
                || !spot[FRAMES + i].is_finite()
                || !stand[i].is_finite()
                || !stand[FRAMES + i].is_finite()
            {
                return std::ptr::null();
            }
            if i % STRIDE == 0 {
                let r = s.reed;
                let t = &mut trace[(i / STRIDE * PROBES)..];
                t[..13].copy_from_slice(
                    &[
                        s.breath,
                        s.inlet,
                        r.gap,
                        r.velocity,
                        r.jet,
                        r.swept,
                        r.pressure_force,
                        r.spring,
                        r.damping,
                        r.contact,
                        r.tongue,
                        s.bell_flow,
                        s.microphone,
                    ]
                    .map(|v| v as f32),
                );
                for (index, p) in t[13..=13 + CELLS].iter_mut().enumerate() {
                    *p = voice.pressure(index) as f32;
                }
                for (j, q) in t[AXIAL..RAIL].iter_mut().enumerate() {
                    *q = voice.axial_flow(8 * j + 4) as f32;
                }
                for (j, lift) in voice.lifts().iter().enumerate() {
                    t[LIFT + j] = *lift as f32;
                    t[OUTFLOW + j] = voice.outlet(j) as f32;
                    t[CHIMNEY + j] = voice.chimney_pressure(j) as f32;
                }
                t[MOUTH] = s.mouth as f32;
                t[MOUTH + 1] = s.fluctuation as f32;
                let tract = voice.airway();
                t[AIRWAY] = tract.shape as u8 as f32;
                t[AIRWAY + 1] = tract.weight as f32;
                t[AIRWAY + 2..REED_MASS].fill(0.);
                t[REED_MASS] = r.mass as f32;
                t[RAIL] = r.rail_flow as f32;
                t[LIP] = r.lip_force as f32;
                t[LIP + 1] = voice.opening as f32;
                t[RAIL + 1] = if setup.side_rails {
                    r.rail_gap as f32
                } else {
                    -1.
                };
                if let Some(beam) = &voice.reed.beam {
                    // From the tip towards the clamp, in drawing order.
                    t[BLADE] = bending::N as f32;
                    for j in 0..bending::N {
                        t[BLADE + 1 + j] = beam.gap[bending::N - 1 - j] as f32;
                        t[BLADE + 1 + bending::N + j] = beam.reaction[bending::N - 1 - j] as f32;
                    }
                }
                for (j, (area, p)) in tract.oral().enumerate() {
                    t[AIRWAY + 2] = (j + 1) as f32;
                    t[AIRWAY + 3 + j] = area as f32;
                    t[AIRWAY + 3 + 44 + j] = p as f32;
                }
                t[THROAT] = tract.length_m as f32;
                t[THROAT + 1] = tract.glottis_area_m2 as f32;
                t[THROAT + 2] = tract.glottis_flow_m3_s as f32;
                t[THROAT + 3] = tract.lower_length_m as f32;
                t[THROAT + 4..STAND].fill(0.);
                let point = voice.stand.as_ref().map_or([0., 0.45], |s| s.point);
                t[STAND..PROBES].copy_from_slice(&point.map(|x| x as f32));
                for (j, p) in tract.lower().enumerate() {
                    t[THROAT + 4] = (j + 1) as f32;
                    t[LOWER + j] = p as f32;
                }
            }
        }
        block.as_ptr()
    })
}
