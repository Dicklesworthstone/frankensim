//! Raw ABI 2 for the .fsim editor. No host callbacks or generated glue.
//! cargo build --manifest-path tools/aeroacoustic/Cargo.toml --target wasm32-unknown-unknown
//! Set AEROACOUSTIC_WASM to the resulting aeroacoustic.wasm at build time.
#![cfg_attr(target_arch = "wasm32", no_main)]
#![deny(unsafe_code)]

// Only link the owners needed by this device. The module aliases also
// keep the native packet interface and browser implementation in lockstep.
extern crate self as fs_aeroac;
extern crate self as fs_couple;
extern crate self as fs_duct;
#[path = "../../../crates/fs-couple/src/aeroacoustic_device.rs"]
pub mod aeroacoustic_device;
#[path = "../../../crates/fs-aeroac/src/jet_edge.rs"]
pub mod jet_edge;
#[path = "../../../crates/fs-duct/src/live_duct.rs"]
pub mod live_duct;
#[path = "../../../crates/fs-wasm/src/aeroacoustic_device.rs"]
pub mod packet;

#[cfg(any(target_arch = "wasm32", test))]
#[allow(unsafe_code)] // Only the ABI export names. All pointers refer to Rust-owned buffers.
mod abi {
    use super::packet::{self, BLOCK_FRAMES, TELEMETRY_STRIDE};
    use std::cell::RefCell;
    use std::ptr::null;

    #[derive(Default)]
    struct Buffers {
        text: Vec<u8>,
        header: Vec<f32>,
        slice: Vec<u8>,
        block: Vec<f32>,
        error: String,
    }

    thread_local! {
        static BUFFERS: RefCell<Buffers> = RefCell::default();
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn device_alloc(bytes: usize) -> *mut u8 {
        BUFFERS.with_borrow_mut(|b| {
            b.error.clear();
            b.header.clear();
            b.text.clear();
            if !(1..=1_048_576).contains(&bytes) {
                b.error
                    .push_str("Expected 1 to 1048576 bytes of .fsim text");
                return std::ptr::null_mut();
            }
            b.text.resize(bytes, 0);
            b.text.as_mut_ptr()
        })
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn device_load_fsim(bytes: usize, flags: u32) -> *const f32 {
        BUFFERS.with_borrow_mut(|b| {
            b.header.clear();
            if bytes == 0 || bytes != b.text.len() {
                b.error = "Mismatched .fsim buffer length".into();
                return null();
            }
            let loaded = std::str::from_utf8(&b.text)
                .map_err(|e| e.to_string())
                .and_then(|src| packet::load_fsim(src, flags));
            match loaded {
                Ok(header) => {
                    b.error.clear();
                    // Materialise the block before any worklet caches a view of memory.
                    b.block.resize(
                        BLOCK_FRAMES + BLOCK_FRAMES / TELEMETRY_STRIDE * header[4] as usize,
                        0.,
                    );
                    b.header = header;
                    b.header.as_ptr()
                }
                Err(message) => {
                    b.error = message;
                    null()
                }
            }
        })
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn device_header_ptr() -> *const f32 {
        BUFFERS.with_borrow(|b| {
            if b.header.is_empty() {
                null()
            } else {
                b.header.as_ptr()
            }
        })
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn device_last_error_ptr() -> *const u8 {
        BUFFERS.with_borrow(|b| b.error.as_ptr())
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn device_last_error_len() -> usize {
        BUFFERS.with_borrow(|b| b.error.len())
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn device_preset_count() -> u32 {
        if device_header_ptr().is_null() {
            0
        } else {
            packet::preset_count()
        }
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn device_preset_mask(index: u32) -> u32 {
        if index >= device_preset_count() {
            u32::MAX
        } else {
            packet::preset_mask(index)
        }
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn device_preset_drive(index: u32) -> f64 {
        if index >= device_preset_count() {
            0.
        } else {
            packet::preset_drive(index)
        }
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn device_csg_slice(
        x0: f64,
        x1: f64,
        y0: f64,
        y1: f64,
        nx: usize,
        ny: usize,
    ) -> *const u8 {
        if device_header_ptr().is_null() {
            return null();
        }
        BUFFERS.with_borrow_mut(|b| {
            b.slice = packet::csg_slice(x0, x1, y0, y1, nx, ny);
            if b.slice.is_empty() {
                null()
            } else {
                b.slice.as_ptr()
            }
        })
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn device_step_block(
        mask: u32,
        drive_pa: f64,
        offset_m: f64,
        closure: f64,
        vibrato: f64,
        turbulence: f64,
    ) -> *const f32 {
        BUFFERS.with_borrow_mut(|b| {
            if b.header.is_empty() {
                return null();
            }
            match packet::step_block_into(
                mask,
                drive_pa,
                offset_m,
                closure,
                vibrato,
                turbulence,
                &mut b.block,
            ) {
                Ok(()) => {
                    b.error.clear();
                    b.block.as_ptr()
                }
                Err(message) => {
                    b.error = message;
                    null()
                }
            }
        })
    }

    #[cfg(test)]
    #[test]
    fn g5_reconfigure_after_refusal_and_replay_the_pressure_row() {
        const CARD: &str = include_str!(
            "../../../data/instruments/descriptions/tin-whistle/clare-d-davies2006.fsim"
        );
        fn load(src: &str) -> *const f32 {
            assert!(!device_alloc(src.len()).is_null());
            BUFFERS.with_borrow_mut(|b| b.text.copy_from_slice(src.as_bytes()));
            device_load_fsim(src.len(), 0)
        }
        let render = || {
            let header = load(CARD);
            assert!(!header.is_null());
            assert_eq!(header, device_header_ptr());
            assert!(device_csg_slice(0., 1., 0., 1., usize::MAX, 2).is_null());
            assert!(!device_csg_slice(-0.02, 0.02, -0.01, 0.01, 32, 16).is_null());
            let mask = device_preset_mask(0);
            let pressure = device_preset_drive(0);
            let ptr = device_step_block(mask, pressure, 0.000055, 0., 0., 1.);
            assert!(!ptr.is_null());
            assert_eq!(ptr, device_step_block(mask, pressure, 0.000055, 0., 0., 1.));
            BUFFERS.with_borrow(|b| {
                assert_eq!(&b.header[..5], &[2., 48000., 128., 8., 166.]);
                assert_eq!(b.block.len(), BLOCK_FRAMES + 16 * 166);
                assert!(b.block[..BLOCK_FRAMES].iter().any(|p| *p != 0.));
                for (i, row) in b.block[BLOCK_FRAMES..].chunks_exact(166).enumerate() {
                    assert_eq!(row[164], b.block[i * TELEMETRY_STRIDE]);
                }
                b.block.clone()
            })
        };
        let baseline = render();
        assert!(load(&CARD.replace(":cells 110", ":cells 4294967295")).is_null());
        assert!(device_last_error_len() > 0);
        assert_eq!(device_preset_count(), 0);
        assert!(device_step_block(0, 280., 0., 0., 0., 1.).is_null());
        assert_eq!(render(), baseline);
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn main() -> Result<(), String> {
    let path = std::env::args().nth(1).ok_or("Expected a .fsim file")?;
    let header = packet::load_fsim(
        &std::fs::read_to_string(path).map_err(|e| e.to_string())?,
        0,
    )?;
    println!(
        "{} axial cells, {} side ports, {} probe columns",
        header[5], header[7], header[4]
    );
    Ok(())
}
