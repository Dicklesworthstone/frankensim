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

fn main() -> io::Result<()> {
    let mut input = Vec::new();
    io::stdin()
        .take(128 * 1024 * 1024 + 1)
        .read_to_end(&mut input)?;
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
