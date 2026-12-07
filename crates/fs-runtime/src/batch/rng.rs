//! Pure-Rust counter-based Philox 4x32-10 RNG streams for batched rollouts.
//!
//! Each world stream is keyed deterministically by `(run_id, world_id, episode_id)`
//! using a bijective 10-round Philox permutation to separate the 128-bit
//! `(world_id, episode_id)` pair under `run_id`, making every draw strictly
//! independent of worker count and thread scheduling (`D2` determinism).

use fs_exec::{RunId, StreamKey};

/// Random123 Philox 4x32 multiplier `M0`.
const M0: u32 = 0xD251_1F53;
/// Random123 Philox 4x32 multiplier `M1`.
const M1: u32 = 0xCD9E_8D57;
/// Random123 Philox Weyl key-schedule increment `W0` (golden ratio).
const W0: u32 = 0x9E37_79B9;
/// Random123 Philox Weyl key-schedule increment `W1` (`sqrt(3) - 1`).
const W1: u32 = 0xBB67_AE85;

/// Stable 64-bit domain identifier stamped into [`StreamKey::kernel_id`].
pub const BATCH_RNG_KERNEL_ID: u64 = 0x4653_4241_5443_4831; // "FSBATCH1"

/// Exact `2^-53` scale converting a 53-bit unsigned integer to IEEE-754 `f64` in `[0, 1)`.
const INV_TWO_POW_53: f64 = 1.0 / 9_007_199_254_740_992.0;

#[inline]
const fn mulhilo32(a: u32, b: u32) -> (u32, u32) {
    let wide = (a as u64) * (b as u64);
    ((wide >> 32) as u32, wide as u32)
}

#[inline]
const fn philox_round(ctr: [u32; 4], key: [u32; 2]) -> [u32; 4] {
    let (hi0, lo0) = mulhilo32(M0, ctr[0]);
    let (hi1, lo1) = mulhilo32(M1, ctr[2]);
    [hi1 ^ ctr[1] ^ key[0], lo1, hi0 ^ ctr[3] ^ key[1], lo0]
}

/// Evaluate the standard 10-round Random123 Philox 4x32 block cipher.
///
/// Pure integer arithmetic: bit-identical across every CPU architecture and
/// matches the canonical Random123 `kat_vectors` reference outputs exactly.
#[must_use]
pub const fn philox4x32_10(mut ctr: [u32; 4], mut key: [u32; 2]) -> [u32; 4] {
    let mut round_idx = 0u32;
    while round_idx < 10 {
        if round_idx > 0 {
            key[0] = key[0].wrapping_add(W0);
            key[1] = key[1].wrapping_add(W1);
        }
        ctr = philox_round(ctr, key);
        round_idx += 1;
    }
    ctr
}

/// Counter-based deterministic per-world RNG stream keyed by
/// `(run_id, world_id, episode_id)`.
///
/// The pair `(world_id, episode_id)` is passed through a full 10-round Philox
/// 4x32-10 permutation keyed by `run_id`, guaranteeing lossless 128-bit
/// bijection (no two distinct `(world_id, episode_id)` pairs under the same
/// `run_id` can ever share `(subkey, salt)`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct WorldRngStream {
    run_id: u64,
    world_id: u64,
    episode_id: u64,
    subkey: [u32; 2],
    salt: [u32; 2],
    counter: u64,
}

impl WorldRngStream {
    /// Construct a fresh stream starting at `counter = 0` for
    /// `(run_id, world_id, episode_id)`.
    #[must_use]
    pub const fn new(run_id: RunId, world_id: u64, episode_id: u64) -> Self {
        let root_key = [run_id.0 as u32, (run_id.0 >> 32) as u32];
        let id_block = [
            world_id as u32,
            (world_id >> 32) as u32,
            episode_id as u32,
            (episode_id >> 32) as u32,
        ];
        let mixed = philox4x32_10(id_block, root_key);
        Self {
            run_id: run_id.0,
            world_id,
            episode_id,
            subkey: [mixed[0], mixed[1]],
            salt: [mixed[2], mixed[3]],
            counter: 0,
        }
    }

    /// Logical run identifier.
    #[must_use]
    pub const fn run_id(&self) -> RunId {
        RunId(self.run_id)
    }

    /// Logical world index.
    #[must_use]
    pub const fn world_id(&self) -> u64 {
        self.world_id
    }

    /// Logical episode ordinal.
    #[must_use]
    pub const fn episode_id(&self) -> u64 {
        self.episode_id
    }

    /// Current 64-bit block draw counter.
    #[must_use]
    pub const fn counter(&self) -> u64 {
        self.counter
    }

    /// Reposition the sequential draw counter for deterministic replay.
    pub const fn seek(&mut self, counter: u64) {
        self.counter = counter;
    }

    /// Corresponding [`fs_exec::StreamKey`] for executor provenance stamping.
    #[must_use]
    pub const fn stream_key(&self) -> StreamKey {
        StreamKey {
            seed: self.run_id,
            kernel_id: BATCH_RNG_KERNEL_ID,
            tile: self.world_id,
            iteration: self.episode_id,
        }
    }

    /// Random-access 128-bit Philox block at `draw_index` without mutating `counter`.
    #[must_use]
    pub const fn block_at(&self, draw_index: u64) -> [u32; 4] {
        let ctr = [
            draw_index as u32,
            (draw_index >> 32) as u32,
            self.salt[0],
            self.salt[1],
        ];
        philox4x32_10(ctr, self.subkey)
    }

    /// Random-access 64-bit unsigned word at `draw_index`.
    #[must_use]
    pub const fn u64_at(&self, draw_index: u64) -> u64 {
        let blk = self.block_at(draw_index);
        (blk[0] as u64) | ((blk[1] as u64) << 32)
    }

    /// Random-access uniform sample in `[0.0, 1.0)` with 53 bits of significand precision.
    #[must_use]
    pub fn uniform01_at(&self, draw_index: u64) -> f64 {
        let word = self.u64_at(draw_index);
        ((word >> 11) as f64) * INV_TWO_POW_53
    }

    /// Draw the next 64-bit unsigned word and increment the counter.
    pub fn next_u64(&mut self) -> u64 {
        let idx = self.counter;
        self.counter = self.counter.wrapping_add(1);
        self.u64_at(idx)
    }

    /// Draw the next uniform sample in `[0.0, 1.0)`.
    pub fn next_uniform01(&mut self) -> f64 {
        let idx = self.counter;
        self.counter = self.counter.wrapping_add(1);
        self.uniform01_at(idx)
    }

    /// Draw the next uniform sample in `[low, high)` (zero FMA).
    pub fn next_range(&mut self, low: f64, high: f64) -> f64 {
        let u = self.next_uniform01();
        low + u * (high - low)
    }

    /// Draw a standard normal sample `N(0, 1)` via Box-Muller using one 128-bit block
    /// (two independent 53-bit uniforms derived from consecutive draws).
    pub fn next_standard_normal(&mut self) -> f64 {
        let u_raw = self.next_uniform01();
        let v = self.next_uniform01();
        let u = 1.0 - u_raw; // strictly in (0, 1]
        let radius = (-2.0 * u.ln()).sqrt();
        let angle = 2.0 * core::f64::consts::PI * v;
        radius * angle.cos()
    }
}
