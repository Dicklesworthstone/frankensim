//! C-ABI WebAssembly interface for the live Clare D Tin Whistle studio.
//! One voice per wasm instance; all returned pointers are read-only offsets
//! into instance-local linear memory valid until the next call.
#![allow(unsafe_code)]

use super::*;
use crate::flue::JET_NODES;
use std::cell::RefCell;

const FRAMES: usize = 128;
const STRIDE: usize = 8;

/// Telemetry layout per probe frame (`16` snapshots per 128-frame audio block = `6 kHz`):
/// - `[0..16]`: scalars & live physical forces:
///   0: breath_pressure [Pa]
///   1: mouth_bore_pressure [Pa]
///   2: jet_speed U_j [m/s]
///   3: core_speed U_core [m/s]
///   4: reynolds Re_h [-]
///   5: jet_flow Q_jet [m^3/s]
///   6: window_flow Q_m [m^3/s]
///   7: tip_displacement eta(W) [m]
///   8: force_breath [N]
///   9: force_bore [N]
///  10: force_jet_dipole [N]
///  11: force_vortex [N]
///  12: force_turbulence [N]
///  13: force_radiation [N]
///  14: force_net [N]
///  15: foot_flow [m^3/s]
/// - `[16 .. 16 + CELLS + 1]`: bore axial pressure `p(x)` [Pa] (`111` nodes)
/// - `[127 .. 127 + JET_NODES + 1]`: spatial jet centerline `eta(x_jet)` [m] (`25` nodes)
/// - `[152 .. 152 + HOLES]`: finger hole lifts (`0..1`) (`6` values)
/// - `[158 .. 158 + HOLES]`: finger hole radiated flows `Q_hole` [m^3/s] (`6` values)
/// - `[164]`: microphone pressure [Pa]
/// - `[165]`: labium half-width `b(W)` [m]
const SCALARS: usize = 16;
const BORE_NODES: usize = CELLS + 1;
const JET_POINTS: usize = JET_NODES + 1;
const PROBES: usize = SCALARS + BORE_NODES + JET_POINTS + 2 * HOLES + 2;

struct Engine {
    voice: WhistleVoice,
    csg: csg::WhistleCsg,
    geometry: Vec<f32>,
    block: Vec<f32>,
    slice: Vec<u8>,
}

thread_local! {
    static INSTANCE: RefCell<Option<Engine>> = const { RefCell::new(None) };
}

/// Initialize the Clare D Tin Whistle solver and return a pointer to the exact
/// geometry header + Davies 2006 dimensions + 3D cutaway contour slices so the
/// Three.js stage and 2D probes render the EXACT same object the solver integrates.
#[unsafe(no_mangle)]
pub extern "C" fn whistle_init(
    flags: u32,
    distance_m: f64,
    labium_offset_m: f64,
    breath_gain: f64,
) -> *const f32 {
    if flags > 255 {
        return std::ptr::null();
    }
    let setup = Setup::from_flags(flags, distance_m, labium_offset_m, breath_gain);
    let Ok(voice) = WhistleVoice::clare_d(setup) else {
        return std::ptr::null();
    };
    let g = &voice.geometry;
    // Header (28 floats) + 6 holes * 4 floats = 52 floats.
    let mut geometry = vec![
        1.0,                         // 0: ABI version
        SAMPLE_RATE as f32,          // 1: 48000
        FRAMES as f32,               // 2: 128
        STRIDE as f32,               // 3: 8
        PROBES as f32,               // 4: 166
        CELLS as f32,                // 5: 110
        JET_NODES as f32,            // 6: 24
        HOLES as f32,                // 7: 6
        g.length as f32,             // 8: 0.2673
        g.bore_radius as f32,        // 9: 0.00610
        g.brass_outer_radius as f32, // 10: 0.00640
        g.wall_thickness as f32,     // 11: 0.00030
        g.brass_length as f32,       // 12: 0.2590
        g.brass_inserted as f32,     // 13: 0.0245
        g.mouthpiece_length as f32,  // 14: 0.0590
        g.flue_width as f32,         // 15: 0.0080
        g.flue_depth_entry as f32,   // 16: 0.00200
        g.flue_depth_exit as f32,    // 17: 0.00148
        g.flue_length as f32,        // 18: 0.02455
        g.window_length as f32,      // 19: 0.00530
        g.window_width as f32,       // 20: 0.0080
        g.window_wall as f32,        // 21: 0.00240
        g.wedge_upper_length as f32, // 22: 0.0110
        g.wedge_angle_rad as f32,    // 23: 0.4363323
        g.pocket_length as f32,      // 24: 0.0080
        g.y_labium() as f32,         // 25: ~0.003851
        g.labium_offset as f32,      // 26: labium offset y0
        g.x_brass_start() as f32,    // 27: 0.0083
    ];
    for h in &g.holes {
        geometry.extend([h.x, h.radius, h.chimney, h.bore].map(|v| v as f32));
    }
    let ptr = geometry.as_ptr();
    let block = vec![0.0; FRAMES + (FRAMES / STRIDE) * PROBES];
    let csg = csg::WhistleCsg::build(&voice.geometry);
    INSTANCE.with(|slot| {
        *slot.borrow_mut() = Some(Engine {
            voice,
            csg,
            geometry,
            block,
            slice: Vec::new(),
        });
    });
    ptr
}

#[unsafe(no_mangle)]
pub extern "C" fn whistle_geometry() -> *const f32 {
    INSTANCE.with(|slot| {
        slot.borrow()
            .as_ref()
            .map_or(std::ptr::null(), |engine| engine.geometry.as_ptr())
    })
}

/// Evaluate the live Rust 3D CSG F-rep solid/fluid field over a sagittal `(x, y, z=0)`
/// grid (`nx * ny` bytes: `0` = exterior air, `1` = plastic fipple, `2` = brass wall, `3` = internal air).
#[unsafe(no_mangle)]
pub extern "C" fn whistle_csg_slice(
    x0: f64,
    x1: f64,
    y0: f64,
    y1: f64,
    nx: u32,
    ny: u32,
) -> *const u8 {
    let (nx, ny) = (nx as usize, ny as usize);
    if nx == 0 || ny == 0 || nx * ny > 131_072 {
        return std::ptr::null();
    }
    INSTANCE.with(|slot| {
        let mut binding = slot.borrow_mut();
        let Some(engine) = binding.as_mut() else {
            return std::ptr::null();
        };
        engine.slice.resize(nx * ny, 0);
        for iy in 0..ny {
            let y = y0 + (iy as f64 + 0.5) / ny as f64 * (y1 - y0);
            for ix in 0..nx {
                let x = x0 + (ix as f64 + 0.5) / nx as f64 * (x1 - x0);
                let code = match engine.csg.classify(csg::Point3::new(x, y, 0.0)) {
                    1 => 1u8,
                    2 => 2u8,
                    0 => 3u8,
                    _ => 0u8,
                };
                engine.slice[iy * nx + ix] = code;
            }
        }
        engine.slice.as_ptr()
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn whistle_fingering_mask(index: u32) -> u32 {
    geometry::fingering(index as usize).map_or(u32::MAX, |f| f.open_mask)
}

#[unsafe(no_mangle)]
pub extern "C" fn whistle_fingering_pressure(index: u32) -> f64 {
    geometry::fingering(index as usize).map_or(0.0, |f| f.nominal_pressure_pa)
}

#[unsafe(no_mangle)]
pub extern "C" fn whistle_block(
    open_mask: u32,
    pressure_pa: f64,
    labium_offset_m: f64,
    tongue: f64,
    vibrato_depth: f64,
    breath_gain: f64,
) -> *const f32 {
    INSTANCE.with(|slot| {
        let mut binding = slot.borrow_mut();
        let Some(Engine { voice, block, .. }) = binding.as_mut() else {
            return std::ptr::null();
        };
        if voice
            .gesture(open_mask, pressure_pa, labium_offset_m, tongue, vibrato_depth)
            .is_err()
        {
            return std::ptr::null();
        }
        if voice.set_breath_noise_gain(breath_gain).is_err() {
            return std::ptr::null();
        }
        let (audio, trace) = block.split_at_mut(FRAMES);
        for (i, sample_out) in audio.iter_mut().enumerate() {
            let s = voice.sample();
            *sample_out = s.microphone as f32;
            if !sample_out.is_finite() {
                return std::ptr::null();
            }
            if i % STRIDE == 0 {
                let f = s.flue;
                let base = (i / STRIDE) * PROBES;
                let t = &mut trace[base..base + PROBES];
                t[0..16].copy_from_slice(
                    &[
                        s.breath_pressure,
                        s.mouth_bore_pressure,
                        f.jet_speed,
                        f.core_speed,
                        f.reynolds,
                        f.jet_flow,
                        f.window_flow,
                        f.tip_displacement,
                        f.force_breath,
                        f.force_bore,
                        f.force_jet_dipole,
                        f.force_vortex,
                        f.force_turbulence,
                        f.force_radiation,
                        f.force_net,
                        s.foot_flow,
                    ]
                    .map(|v| v as f32),
                );
                let mut cursor = SCALARS;
                for idx in 0..BORE_NODES {
                    t[cursor + idx] = voice.bore_pressure(idx) as f32;
                }
                cursor += BORE_NODES;
                let jet = voice.jet_profile();
                for idx in 0..JET_POINTS {
                    t[cursor + idx] = jet[idx] as f32;
                }
                cursor += JET_POINTS;
                for j in 0..HOLES {
                    t[cursor + j] = voice.lifts()[j] as f32;
                    t[cursor + HOLES + j] = voice.hole_flow(j) as f32;
                }
                cursor += 2 * HOLES;
                t[cursor] = s.microphone as f32;
                t[cursor + 1] = f.labium_half_width as f32;
            }
        }
        block.as_ptr()
    })
}
