---
[package]
edition = "2024"
[dependencies]
fs-biomech = { path = "../crates/fs-biomech" }
fs-control = { path = "../crates/fs-control" }
---
#![forbid(unsafe_code)]
#[path = "player/touch.rs"]
mod touch;

use std::io::{self, Read, Write};

// FreeBreath card, then one (oral pressure, blade activation, slot
// height, width) per millisecond. SI, f64 LE. No score data.
fn blow(bytes: &[u8]) -> io::Result<()> {
    if bytes.len() <= 128 || !(bytes.len() - 128).is_multiple_of(32) {
        return Err(io::Error::other("expected body card and drive quadruples"));
    }
    let mut values = bytes
        .chunks_exact(8)
        .map(|v| f64::from_le_bytes(v.try_into().unwrap()));
    let card = std::array::from_fn(|_| values.next().unwrap());
    let mut body = fs_biomech::respiration::FreeBreath::new(card)
        .ok_or_else(|| io::Error::other("invalid respiratory mechanics"))?;
    let mut out = io::BufWriter::new(io::stdout().lock());
    while let Some(head) = values.next() {
        let [activation, gap, width] = std::array::from_fn(|_| values.next().unwrap());
        let motion = body
            .advance_ms(head, activation, gap, width)
            .map_err(io::Error::other)?;
        for v in touch::airways(motion) {
            out.write_all(&v.to_le_bytes())?;
        }
    }
    out.flush()
}

fn main() -> io::Result<()> {
    let mut input = Vec::new();
    io::stdin()
        .take(128 * 1024 * 1024 + 1)
        .read_to_end(&mut input)?;
    if input.len() > 128 * 1024 * 1024 {
        return Err(io::Error::other("player input exceeds 128 MiB"));
    }
    if std::env::args().nth(1).as_deref() == Some("--blow") {
        return blow(&input);
    }
    if input.is_empty() || !input.len().is_multiple_of(84) {
        return Err(io::Error::other("expected 21 f32 values per millisecond"));
    }
    let mut player = None;
    let score = std::env::args().nth(1).as_deref() == Some("score");
    // Optional appendix to the unchanged 21-channel control stream.
    let contacts = std::env::args().nth(2).as_deref() == Some("contacts");
    let mut trace = Vec::new();
    let mut previous = None;
    let mut delay = [0; 10];
    for frame in input.chunks_exact_mut(84) {
        let mut u = std::array::from_fn(|i| {
            let k = 4 * i;
            f32::from_le_bytes(frame[k..k + 4].try_into().unwrap()) as f64
        });
        if !u.iter().all(|v| v.is_finite()) {
            return Err(io::Error::other("nonfinite player input"));
        }
        let request = touch::commands(&u);
        let down = previous.get_or_insert(request);
        // In the recital prepare slow fingers first. When exchanging
        // fingers, land the new one before lifting its neighbour.
        for i in 0..10 {
            if request[i] == down[i] {
                delay[i] = 0;
                continue;
            }
            let lag = if request[i] {
                [2, 4, 0, 0, 2, 2, 1, 0, 3, 4]
            } else {
                [6, 9, 5, 4, 7, 6, 6, 6, 7, 9]
            };
            if !score || delay[i] >= lag[i] {
                down[i] = request[i];
                delay[i] = 0;
            } else {
                delay[i] += 1;
            }
        }
        let hand = player.get_or_insert_with(|| touch::Player::new(&u));
        hand.step(&mut u, *down);
        if contacts {
            trace.extend(hand.posture().map(f32::to_le_bytes));
        }
        for (dst, x) in frame.chunks_exact_mut(4).zip(u) {
            dst.copy_from_slice(&(x as f32).to_le_bytes());
        }
    }
    let mut out = io::stdout().lock();
    out.write_all(&input)?;
    out.write_all(trace.as_flattened())
}
