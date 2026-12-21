//! A single voice per wasm instance. The only unsafe attributes preserve the
//! wind_* names in this standalone cdylib. All pointers are read-only
//! offsets into instance-local memory, valid until the next call. No pointer
//! is accepted from the host. There are no unsafe blocks or host callbacks.
//! Each export forwards to the safe function of the same name in `instance`.
#![allow(unsafe_code)]
use super::instance;

/// Opt into the articulated Boehm player after init. Subsequent calls set
/// effort without resetting the hand. Returns 12 rows of 12 motion
/// probes, 12 rows of 10 tissue and rim observations, then lip, respiratory
/// and tongue probes. At float 275 follow 12 × 8 perimeter columns, each
/// reporting fat depth, skin thickness and remaining gap in metres.
/// Offsets 563..574 give tongue clearance (m), jaw angle (rad), upper
/// and lower lip forces (N), compressions (m), incisor forces (N),
/// left and right reserves (m³), then available pressure (Pa).
/// 574 and 575 are the peak tip reaction (N) and the number of loaded
/// samples since the start of the current 128-frame audio block.
#[unsafe(no_mangle)]
pub extern "C" fn wind_player(effort: f64) -> *const f32 {
    instance::wind_player(effort)
}

/// Prepare the two little fingers above distinct paddles, without
/// pressing them. Both zero returns to spontaneous hand alternation.
#[unsafe(no_mangle)]
pub extern "C" fn wind_reach(left: u32, right: u32) -> bool {
    instance::wind_reach(left, right)
}

/// Inward breath beside the beak for this many 48 kHz samples.
/// Zero clears the intake on score restart or manual takeover.
#[unsafe(no_mangle)]
pub extern "C" fn wind_inhale(frames: u32) -> bool {
    instance::wind_inhale(frames)
}

/// Mean inward flow at the latest sample, m³/s.
#[unsafe(no_mangle)]
pub extern "C" fn wind_inflow() -> f64 {
    instance::wind_inflow()
}

/// Spaced omnidirectional pair in the existing 9 × 6.5 × 3.2 m small club.
/// Requested only on a separate preview instance. Never allocate an image
/// lattice or evaluate a room response on the audio thread.
#[unsafe(no_mangle)]
pub extern "C" fn wind_stereo() -> *const f32 {
    instance::wind_stereo()
}

#[unsafe(no_mangle)]
pub extern "C" fn wind_voice(code: u32) -> bool {
    instance::wind_voice(code)
}

/// Minimum valid lip setting in metres for the active reed. This is an
/// f64 just like the gesture argument, so the boundary round trips.
#[unsafe(no_mangle)]
pub extern "C" fn wind_minimum_rest() -> f64 {
    instance::wind_minimum_rest()
}

/// Travel from a full tongue load to zero, in audio frames.
#[unsafe(no_mangle)]
pub extern "C" fn wind_release_frames() -> u32 {
    instance::wind_release_frames()
}

/// The layout includes the actual acoustic profile, so a browser never has
/// to recreate a second approximation from key numbers or a nominal pitch.
#[unsafe(no_mangle)]
pub extern "C" fn wind_init(flags: u32, distance: f64) -> *const f32 {
    instance::wind_init(flags, distance)
}

/// Only the display instance uses this exchange. The host fills 384
/// consecutive rows of outgoing SI flows in this owned, fixed-size array.
#[unsafe(no_mangle)]
pub extern "C" fn wind_sources() -> *mut f32 {
    instance::wind_sources()
}

/// Two 201 × 86 planes in Pa. Holes first, then the bell.
#[unsafe(no_mangle)]
pub extern "C" fn wind_field() -> *const f32 {
    instance::wind_field()
}

/// Reedless driving-point response in a separate, initially quiet column.
/// Hold the keys fixed. Apply a one-step 1 µL/s pulse and divide by its
/// amplitude. The DFT of the returned blocks gives Z in Pa s/m³. Work is
/// interruptible every 1024 internal steps, outside the audio callback.
#[unsafe(no_mangle)]
pub extern "C" fn wind_pulse(mask: u32, start: bool) -> *const f32 {
    instance::wind_pulse(mask, start)
}

#[unsafe(no_mangle)]
pub extern "C" fn wind_geometry() -> *const f32 {
    instance::wind_geometry()
}

#[unsafe(no_mangle)]
pub extern "C" fn wind_fingering(index: u32) -> u32 {
    instance::wind_fingering(index)
}

#[unsafe(no_mangle)]
pub extern "C" fn wind_spot(x: f64, z: f64) -> bool {
    instance::wind_spot(x, z)
}

#[unsafe(no_mangle)]
pub extern "C" fn wind_stand(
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
    instance::wind_stand(x0, z0, x1, z1, x2, z2, x3, z3, offset)
}

#[unsafe(no_mangle)]
pub extern "C" fn wind_block(pads: u32, pressure: f64, opening: f64, tongue: f64) -> *const f32 {
    instance::wind_block(pads, pressure, opening, tongue)
}

/// Fill [start, end) of one audio quantum from an original control
/// interval. The caller fills contiguous spans and consumes the packet
/// only after the final span. No host pointers or per-span allocations.
#[unsafe(no_mangle)]
pub extern "C" fn wind_span(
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
    instance::wind_span(start, end, pads, tongue, offset, period, p0, p1, y0, y1)
}
