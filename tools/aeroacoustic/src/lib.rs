//! Raw ABI 2 for the .fsim editor and its audio worklet.
//! See build-wasm.sh for bare and external-supply links.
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

// A scalar-only WebAssembly connection to a separate pressure source.
// It owns its own linear memory and exports three typed functions. The
// host declares the number of independent opening controls at load time.
#[cfg(all(target_arch = "wasm32", feature = "pressure-source"))]
#[allow(unsafe_code)] // Foreign declarations only, no pointer crosses the supply port.
mod supply {
    use super::{aeroacoustic_device::DEVICE_SUBSTEPS, packet::PressureSource};

    #[link(wasm_import_module = "player")]
    unsafe extern "C" {
        safe fn body_advance() -> f64;
        safe fn body_port(index: usize) -> f64;
        safe fn body_exchange(flow: f64, frame: usize) -> f64;
    }

    pub struct Supply;

    impl PressureSource for Supply {
        fn inlet(&mut self, openings: &mut [f64]) -> [f64; DEVICE_SUBSTEPS] {
            let pressure = body_advance();
            for (i, fraction) in openings.iter_mut().enumerate() {
                *fraction = body_port(i);
            }
            [pressure; DEVICE_SUBSTEPS]
        }

        fn exchange(&mut self, channel_m3_s: f64, frame: usize) -> f64 {
            body_exchange(channel_m3_s, frame)
        }
    }
}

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
        #[cfg(feature = "full-rate")]
        rows: Vec<f32>,
        #[cfg(feature = "full-rate")]
        requested: bool,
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
            #[cfg(feature = "full-rate")]
            {
                b.requested = false;
            }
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

    /// A connected supply must drive exactly one opening per side port.
    /// Compare before any imported function can index the companion.
    /// Import-free editions retain the original two-argument ABI.
    #[unsafe(no_mangle)]
    pub extern "C" fn device_load_fsim(
        bytes: usize,
        flags: u32,
        #[cfg(feature = "pressure-source")] source_ports: usize,
    ) -> *const f32 {
        BUFFERS.with_borrow_mut(|b| {
            b.header.clear();
            #[cfg(feature = "full-rate")]
            {
                b.requested = false;
            }
            if bytes == 0 || bytes != b.text.len() {
                b.error = "Mismatched .fsim buffer length".into();
                return null();
            }
            let loaded = std::str::from_utf8(&b.text)
                .map_err(|e| e.to_string())
                .and_then(|src| packet::load_fsim(src, flags));
            match loaded {
                Ok(header) => {
                    #[cfg(feature = "pressure-source")]
                    if header[7] as usize != source_ports {
                        b.error = "Incompatible side-port count for this supply".into();
                        return null();
                    }
                    b.error.clear();
                    // Materialise the block before any worklet caches a view of memory.
                    b.block.resize(
                        BLOCK_FRAMES + BLOCK_FRAMES / TELEMETRY_STRIDE * header[4] as usize,
                        0.,
                    );
                    #[cfg(feature = "full-rate")]
                    b.rows.resize(BLOCK_FRAMES * header[4] as usize, 0.);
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

    /// Request every row of the next block at the returned
    /// offset. Read after stepping and before the next call. A refused
    /// step consumes the request and leaves the rows invalid. Playback
    /// and observation share one module, including checkpoint layout.
    #[cfg(feature = "full-rate")]
    #[unsafe(no_mangle)]
    pub extern "C" fn device_observe_block() -> *const f32 {
        BUFFERS.with_borrow_mut(|b| {
            if b.header.is_empty() {
                return null();
            }
            b.requested = true;
            b.rows.as_ptr()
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
            let controls = packet::Controls {
                open_mask: mask,
                drive_pa,
                edge_offset_m: offset_m,
                articulation: closure,
                vibrato_depth: vibrato,
                turbulence_gain: turbulence,
            };
            #[cfg(all(target_arch = "wasm32", feature = "pressure-source"))]
            let supply: Option<&mut dyn packet::PressureSource> = Some(&mut super::supply::Supply);
            #[cfg(not(all(target_arch = "wasm32", feature = "pressure-source")))]
            let supply = None;
            #[cfg(feature = "full-rate")]
            let mut record = |frame: usize, row: &[f32]| {
                let start = frame * row.len();
                b.rows[start..start + row.len()].copy_from_slice(row);
            };
            #[cfg(feature = "full-rate")]
            let observer = std::mem::take(&mut b.requested)
                .then_some(&mut record as &mut packet::RowObserver<'_>);
            #[cfg(not(feature = "full-rate"))]
            let observer = None;
            match packet::step_packet(controls, &mut b.block, supply, observer) {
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
    fn g3_g5_pressure_source_and_full_rate_observer_preserve_every_packet() {
        use super::aeroacoustic_device::{AeroacousticDevice, DEVICE_SUBSTEPS};
        use packet::{Controls, PressureSource};
        // A pressure pulse through a pipe with six partially open taps.
        // The reference uses the duct directly, without the packet adapter.
        let card = include_str!(
            "../../../data/instruments/descriptions/tin-whistle/clare-d-davies2006.fsim"
        );
        let controls = Controls {
            open_mask: 0,
            drive_pa: 0.,
            edge_offset_m: 0.,
            articulation: 0.,
            vibrato_depth: 0.,
            turbulence_gain: 1.,
        };
        struct Supply(Vec<f64>);
        impl PressureSource for Supply {
            fn inlet(&mut self, openings: &mut [f64]) -> [f64; DEVICE_SUBSTEPS] {
                openings.fill(0.3);
                [90., 95., 100., 110.]
            }
            fn exchange(&mut self, flow: f64, frame: usize) -> f64 {
                assert_eq!(frame, self.0.len() % BLOCK_FRAMES);
                self.0.push(flow);
                0.
            }
        }
        let mut direct = AeroacousticDevice::from_fsim(card, 0).unwrap();
        direct.set_control(0, 0., 0., 0., 0., 1.).unwrap();
        let expected: Vec<_> = (0..4 * BLOCK_FRAMES)
            .map(|_| direct.advance([90., 95., 100., 110.], &[0.3; 6]).unwrap())
            .collect();
        let run = |full: bool| {
            let width = packet::load_fsim(card, 0).unwrap()[4] as usize;
            let mut source = Supply(Vec::new());
            let mut result = Vec::new();
            for reference in expected.chunks_exact(BLOCK_FRAMES) {
                let mut rows = Vec::new();
                let mut record = |i: usize, row: &[f32]| {
                    assert_eq!(i * width, rows.len());
                    assert_eq!(row[0], 110.);
                    assert_eq!(row[5], reference[i].jet.jet_flow as f32);
                    assert_eq!(row[width - 2], reference[i].microphone_pa as f32);
                    rows.extend_from_slice(row);
                };
                let mut block = Vec::new();
                packet::step_packet(
                    controls,
                    &mut block,
                    Some(&mut source),
                    if full { Some(&mut record) } else { None },
                )
                .unwrap();
                for (i, sample) in reference.iter().enumerate() {
                    assert_eq!(block[i], sample.microphone_pa as f32);
                }
                if full {
                    assert_eq!(rows.len(), BLOCK_FRAMES * width);
                    for (i, row) in block[BLOCK_FRAMES..].chunks_exact(width).enumerate() {
                        let at = i * TELEMETRY_STRIDE * width;
                        assert_eq!(row, &rows[at..at + width]);
                    }
                }
                result.extend_from_slice(&block);
            }
            assert!(
                source
                    .0
                    .iter()
                    .copied()
                    .eq(expected.iter().map(|s| s.jet.jet_flow))
            );
            result
        };
        assert_eq!(run(true), run(false));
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
            device_load_fsim(
                src.len(),
                0,
                #[cfg(feature = "pressure-source")]
                6,
            )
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
            #[cfg(feature = "full-rate")]
            let rows = device_observe_block();
            assert_eq!(ptr, device_step_block(mask, pressure, 0.000055, 0., 0., 1.));
            BUFFERS.with_borrow(|b| {
                assert_eq!(&b.header[..5], &[2., 48000., 128., 8., 166.]);
                assert_eq!(b.block.len(), BLOCK_FRAMES + 16 * 166);
                assert!(b.block[..BLOCK_FRAMES].iter().any(|p| *p != 0.));
                #[cfg(feature = "full-rate")]
                {
                    assert!(!b.requested);
                    assert_eq!(b.rows.as_ptr(), rows);
                    assert_eq!(b.rows.len(), BLOCK_FRAMES * 166);
                    for (i, row) in b.rows.chunks_exact(166).enumerate() {
                        assert_eq!(row[164], b.block[i]);
                    }
                }
                for (i, row) in b.block[BLOCK_FRAMES..].chunks_exact(166).enumerate() {
                    assert_eq!(row[164], b.block[i * TELEMETRY_STRIDE]);
                }
                b.block.clone()
            })
        };
        let baseline = render();
        #[cfg(feature = "full-rate")]
        {
            assert!(!device_observe_block().is_null());
            assert!(device_step_block(0, f64::NAN, 0., 0., 0., 1.).is_null());
            BUFFERS.with_borrow(|b| assert!(!b.requested));
        }
        #[cfg(feature = "pressure-source")]
        {
            // A regulator with no side valves can drive a plain pipe.
            let pipe = include_str!(
                "../../../data/instruments/descriptions/tin-whistle/organ-pipe-c5.fsim"
            );
            assert!(load(pipe).is_null());
            assert!(device_header_ptr().is_null());
            assert!(!device_load_fsim(pipe.len(), 0, 0).is_null());
            BUFFERS.with_borrow(|b| assert_eq!(b.header[7], 0.));
        }
        assert!(load(&CARD.replace(":cells 110", ":cells 4294967295")).is_null());
        assert!(device_last_error_len() > 0);
        assert_eq!(device_preset_count(), 0);
        #[cfg(feature = "full-rate")]
        assert!(device_observe_block().is_null());
        assert!(device_step_block(0, 280., 0., 0., 0., 1.).is_null());
        assert_eq!(render(), baseline);
    }
}
