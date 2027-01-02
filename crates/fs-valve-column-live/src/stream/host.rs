//! Flat exports for a host without a Rust runtime: numbers and offsets into
//! this module's own memory. See SAFETY.md beside this file.
#![allow(unsafe_code)]

use super::{ORDER_ROW, PROBES, ROW, Stream, probes};
use crate::{Column, Description, Drive, Frame};
use std::cell::RefCell;

#[derive(Default)]
struct Host {
    text: Vec<u8>,
    rows: Vec<f64>,
    out: Vec<f32>,
    #[cfg(feature = "intake")]
    opening: Vec<f32>,
    field: Vec<f32>,
    body: Vec<f32>,
    drive: [f32; Drive::LEN],
    watched: Vec<u32>,
    every: usize,
    seen: Vec<f32>,
    places: Vec<f64>,
    stream: Option<Stream>,
}

thread_local! {
    static HOST: RefCell<Host> = RefCell::new(Host::default());
}

/// Room for `len` bytes of description, or of the last error.
#[cfg_attr(target_arch = "wasm32", unsafe(no_mangle))]
pub extern "C" fn text(len: usize) -> usize {
    HOST.with_borrow_mut(|h| {
        h.text.resize(len, 0);
        h.text.as_ptr() as usize
    })
}

/// Read the description in the text buffer. Returns 0, or the length of
/// the error now in that buffer.
#[cfg_attr(target_arch = "wasm32", unsafe(no_mangle))]
pub extern "C" fn build(linear: u32) -> usize {
    HOST.with_borrow_mut(|h| {
        let read = std::str::from_utf8(&h.text)
            .map_err(|e| e.to_string())
            .and_then(Description::parse);
        match read {
            Ok(device) => {
                h.stream = Some(Stream::new(device, linear != 0));
                0
            }
            Err(why) => {
                h.text = why.into_bytes();
                h.text.len()
            }
        }
    })
}

/// Room for `count` values of rows.
#[cfg_attr(target_arch = "wasm32", unsafe(no_mangle))]
pub extern "C" fn rows(count: usize) -> usize {
    HOST.with_borrow_mut(|h| {
        h.rows.resize(count, 0.0);
        h.rows.as_ptr() as usize
    })
}

/// Run every row in the buffer, rows of orders when `orders` is not 0.
/// Returns the number of frames written, or 0 when the solve or a row
/// was refused.
#[cfg_attr(target_arch = "wasm32", unsafe(no_mangle))]
pub extern "C" fn run(orders: u32) -> usize {
    HOST.with_borrow_mut(|h| {
        let Host {
            rows,
            out,
            #[cfg(feature = "intake")]
            opening,
            watched,
            every,
            seen,
            stream: Some(stream),
            ..
        } = h
        else {
            return 0;
        };
        out.clear();
        #[cfg(feature = "intake")]
        opening.clear();
        seen.clear();
        let walls = stream.device.walls.len();
        let mut keep = |f: &Frame, c: &Column| {
            out.extend_from_slice(&probes(f));
            if *every == 0 || (out.len() / PROBES) % *every != 0 {
                return;
            }
            let net = c.network();
            let at = |&n: &u32| net.pressures().get(n as usize).map_or(0.0, |&p| p as f32);
            seen.extend(watched.iter().map(at));
            seen.extend((0..walls).map(|m| (net.wall_displacement(m) * 1e6) as f32));
        };
        for row in rows.chunks(if orders == 0 { ROW } else { ORDER_ROW }) {
            let done = if orders == 0 {
                stream.row(row, &mut keep)
            } else {
                stream.order(row, |f, c, _body| {
                    keep(f, c);
                    #[cfg(feature = "intake")]
                    opening.push(_body.intake_outlet_m3_s() as f32);
                })
            };
            if done.is_err() {
                return 0;
            }
        }
        out.len() / PROBES
    })
}

/// Where the frames of the last [`run`] begin.
#[cfg_attr(target_arch = "wasm32", unsafe(no_mangle))]
pub extern "C" fn frames() -> usize {
    HOST.with_borrow(|h| h.out.as_ptr() as usize)
}

/// One outward volume flow in m³/s per frame of the last order run.
#[cfg(feature = "intake")]
#[cfg_attr(target_arch = "wasm32", unsafe(no_mangle))]
pub extern "C" fn intake() -> usize {
    HOST.with_borrow(|h| {
        if h.opening.is_empty() {
            0
        } else {
            h.opening.as_ptr() as usize
        }
    })
}

/// Bring a fresh device with the next row.
#[cfg_attr(target_arch = "wasm32", unsafe(no_mangle))]
pub extern "C" fn reset() {
    HOST.with_borrow_mut(|h| {
        if let Some(s) = &mut h.stream {
            s.reset();
        }
    });
}

/// Copy the present pressure at every node. Returns where it begins.
#[cfg_attr(target_arch = "wasm32", unsafe(no_mangle))]
pub extern "C" fn field() -> usize {
    HOST.with_borrow_mut(|h| {
        let Host {
            field,
            stream: Some(stream),
            ..
        } = h
        else {
            return 0;
        };
        field.clear();
        if let Some(c) = stream.column() {
            field.extend(c.network().pressures().iter().map(|&p| p as f32));
        }
        field.as_ptr() as usize
    })
}

/// Copy the present state of the body, as [`crate::Body::observe`] lays
/// it out. Returns where it begins, or 0 before the first order.
#[cfg_attr(target_arch = "wasm32", unsafe(no_mangle))]
pub extern "C" fn body() -> usize {
    HOST.with_borrow_mut(|h| {
        let Host {
            body,
            stream: Some(stream),
            ..
        } = h
        else {
            return 0;
        };
        let Some(now) = stream.body() else {
            return 0;
        };
        body.clear();
        now.observe(body);
        body.as_ptr() as usize
    })
}

/// Copy the controls the device had at the end of the last frame, in the
/// order of [`crate::Drive::values`]. Returns where they begin, or 0
/// before the first row.
#[cfg_attr(target_arch = "wasm32", unsafe(no_mangle))]
pub extern "C" fn drive() -> usize {
    HOST.with_borrow_mut(|h| {
        let Some(column) = h.stream.as_ref().and_then(Stream::column) else {
            return 0;
        };
        h.drive = column.drive().values().map(|x| x as f32);
        h.drive.as_ptr() as usize
    })
}

/// Room for the numbers of `count` nodes. From now on [`run`] notes their
/// pressure (Pa) at every `every`th frame, and behind them the
/// displacement of each wall mode (µm). See [`seen`].
#[cfg_attr(target_arch = "wasm32", unsafe(no_mangle))]
pub extern "C" fn watch(count: usize, every: usize) -> usize {
    HOST.with_borrow_mut(|h| {
        h.every = every;
        h.watched.resize(count, 0);
        h.watched.as_ptr() as usize
    })
}

/// Where the notes of the last [`run`] begin, in the order [`watch`] set.
#[cfg_attr(target_arch = "wasm32", unsafe(no_mangle))]
pub extern "C" fn seen() -> usize {
    HOST.with_borrow(|h| h.seen.as_ptr() as usize)
}

/// First and last node of every duct and chamber, in the order they
/// were built, with a leading count.
#[cfg_attr(target_arch = "wasm32", unsafe(no_mangle))]
pub extern "C" fn places() -> usize {
    HOST.with_borrow_mut(|h| {
        let Host {
            places,
            stream: Some(stream),
            ..
        } = h
        else {
            return 0;
        };
        places.clear();
        if let Some(c) = stream.column() {
            let ranges = c.network().ranges();
            places.push(ranges.len() as f64);
            places.extend(ranges.iter().flat_map(|r| [r.start as f64, r.end as f64]));
        }
        places.as_ptr() as usize
    })
}
