//! Spaced microphones for the browser instruments. Call once before playing.
use super::{SAMPLE_RATE, room};
use std::cell::RefCell;

thread_local! {
    static AUDITION: RefCell<Vec<f32>> = const { RefCell::new(Vec::new()) };
}

pub(crate) fn wind_stereo() -> *const f32 {
    use room::{MicPlacement, MicPolar, RoomSpec, SourcePlacement, compute_room_impulse};
    AUDITION.with(|storage| {
        let mut data = storage.borrow_mut();
        if !data.is_empty() {
            return data.as_ptr();
        }
        let mut room = RoomSpec::small_club();
        room.scatter_sigma = 0.; // the two microphones hear the same specular paths
        let source = SourcePlacement {
            position_m: [2.4, 2.75, 1.05],
            directivity: None,
        };
        let mut output = vec![0., room.eyring_rt60_s() as f32];
        // Approximate the on-axis outlet sum by one compact source.
        // Remove its existing 50 cm spreading loss and (whole-frame) delay.
        let origin = (0.5 * SAMPLE_RATE as f64 / room.sound_speed_m_s).round() as usize;
        for y in [2.65, 2.85] {
            let mic = MicPlacement {
                position_m: [4.4, y, 1.22],
                polar: MicPolar::omni(),
            };
            let Ok(ir) = compute_room_impulse(&room, source, mic, SAMPLE_RATE as u32, 7) else {
                return std::ptr::null();
            };
            output[0] = (ir.reflected_ir.len() - origin) as f32;
            for (i, &gain) in ir.reflected_ir.iter().enumerate().skip(origin) {
                output
                    .push((0.5 * (gain + ir.direct_ir.get(i).copied().unwrap_or_default())) as f32);
            }
        }
        *data = output;
        data.as_ptr()
    })
}
