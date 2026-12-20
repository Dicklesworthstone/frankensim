---
[package]
edition = "2024"
[dependencies]
fs-control = { path = "../crates/fs-control" }
---
#![forbid(unsafe_code)]
#[path = "player/touch.rs"]
mod touch;

use std::io::{self,Read,Write};

fn main() -> io::Result<()> {
    let mut input = Vec::new();
    io::stdin().take(128*1024*1024+1).read_to_end(&mut input)?;
    if input.is_empty() || input.len()%84 != 0 {
        return Err(io::Error::other("expected 21 f32 values per millisecond"));
    }
    let mut player = None;
    for frame in input.chunks_exact_mut(84) {
        let mut u = std::array::from_fn(|i| {
            let k=4*i;
            f32::from_le_bytes(frame[k..k+4].try_into().unwrap()) as f64
        });
        if !u.iter().all(|v| v.is_finite()) {
            return Err(io::Error::other("nonfinite player input"));
        }
        player.get_or_insert_with(||touch::Player::new(&u)).step(&mut u);
        for (dst,x) in frame.chunks_exact_mut(4).zip(u){
            dst.copy_from_slice(&(x as f32).to_le_bytes());
        }
    }
    io::stdout().write_all(&input)
}
