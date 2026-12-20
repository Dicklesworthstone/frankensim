//! Gauntlet G0–G5 verification for `fs_time::rational_clock`
//! (bead `frankensim-physika-uplift-root-0vyf4.14`).
//!
//! Runs in its own integration test binary so a thread-local forwarding
//! `GlobalAlloc` counter can prove 0 heap allocations on `RationalClock::at()`,
//! `to_f64_subdivided()`, `to_f32_subdivided()`, and `fs_qty::Time` interop.
#![allow(unsafe_code)]

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::cmp::Ordering;
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};

use fs_time::{
    ClockSpan, ClockTick, MultirateAlignment, RationalClock, RationalClockError, RationalTime,
};

// ---------------------------------------------------------------------------
// Thread-local counting GlobalAlloc for G5 zero-allocation proofs.
// ---------------------------------------------------------------------------

thread_local! {
    static TRACK: Cell<(bool, usize)> = const { Cell::new((false, 0)) };
}

struct CountingAllocator;

fn record_alloc() {
    let _ = TRACK.try_with(|cell| {
        let (enabled, count) = cell.get();
        if enabled {
            cell.set((true, count + 1));
        }
    });
}

// SAFETY: Every allocation operation delegates directly to `std::alloc::System`
// with unmodified layouts/pointers; the thread-local counter observes calls
// without altering allocation behavior.
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        record_alloc();
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        record_alloc();
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        record_alloc();
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL: CountingAllocator = CountingAllocator;

fn count_allocations<R>(f: impl FnOnce() -> R) -> (R, usize) {
    TRACK.with(|c| c.set((true, 0)));
    let result = f();
    let allocs = TRACK.with(|c| {
        let (_, n) = c.get();
        c.set((false, 0));
        n
    });
    (result, allocs)
}

// ---------------------------------------------------------------------------
// Independent arbitrary-precision Voronoi-cell IEEE-754 rounding oracle.
//
// Does NOT implement float rounding: instead checks directly from the IEEE-754
// definition that `|num / (den * subdivisions)|` lies inside the exact
// round-to-nearest-ties-to-even Voronoi interval `[mid_lo, mid_hi]` (closed if
// mantissa LSB is even, open if odd) of the returned float.
// ---------------------------------------------------------------------------

#[derive(Clone, PartialEq, Eq)]
struct BigNat(Vec<u64>);

impl BigNat {
    fn from_u128(v: u128) -> Self {
        let lo = v as u64;
        let hi = (v >> 64) as u64;
        let mut out = if hi != 0 {
            vec![lo, hi]
        } else if lo != 0 {
            vec![lo]
        } else {
            Vec::new()
        };
        out.shrink_to_fit();
        Self(out)
    }

    fn trim(&mut self) {
        while self.0.last() == Some(&0) {
            self.0.pop();
        }
    }

    fn add(&self, other: &Self) -> Self {
        let n = self.0.len().max(other.0.len());
        let mut out = Vec::with_capacity(n + 1);
        let mut carry = 0u128;
        for i in 0..n {
            let a = u128::from(*self.0.get(i).unwrap_or(&0));
            let b = u128::from(*other.0.get(i).unwrap_or(&0));
            let s = a + b + carry;
            out.push(s as u64);
            carry = s >> 64;
        }
        if carry != 0 {
            out.push(carry as u64);
        }
        let mut res = Self(out);
        res.trim();
        res
    }

    fn mul(&self, other: &Self) -> Self {
        if self.0.is_empty() || other.0.is_empty() {
            return Self(Vec::new());
        }
        let mut out = vec![0u64; self.0.len() + other.0.len()];
        for (i, &a) in self.0.iter().enumerate() {
            let mut carry = 0u128;
            for (j, &b) in other.0.iter().enumerate() {
                let acc = u128::from(out[i + j]) + u128::from(a) * u128::from(b) + carry;
                out[i + j] = acc as u64;
                carry = acc >> 64;
            }
            out[i + other.0.len()] = carry as u64;
        }
        let mut res = Self(out);
        res.trim();
        res
    }

    fn shl(&self, bits: u32) -> Self {
        if self.0.is_empty() || bits == 0 {
            return self.clone();
        }
        let word_shift = (bits / 64) as usize;
        let bit_shift = bits % 64;
        let mut out = vec![0u64; self.0.len() + word_shift + usize::from(bit_shift != 0)];
        if bit_shift == 0 {
            for (i, &w) in self.0.iter().enumerate() {
                out[i + word_shift] = w;
            }
        } else {
            let inv = 64 - bit_shift;
            for (i, &w) in self.0.iter().enumerate() {
                out[i + word_shift] |= w << bit_shift;
                out[i + word_shift + 1] |= w >> inv;
            }
        }
        let mut res = Self(out);
        res.trim();
        res
    }

    fn cmp_nat(&self, other: &Self) -> Ordering {
        match self.0.len().cmp(&other.0.len()) {
            Ordering::Equal => {
                for i in (0..self.0.len()).rev() {
                    match self.0[i].cmp(&other.0[i]) {
                        Ordering::Equal => {}
                        ord => return ord,
                    }
                }
                Ordering::Equal
            }
            ord => ord,
        }
    }
}

/// Exact dyadic value `mant * 2^exp` of a finite non-negative `f64`.
fn f64_to_dyadic(y: f64) -> (u64, i32) {
    assert!(y.is_finite() && !y.is_sign_negative());
    let bits = y.to_bits();
    let be = ((bits >> 52) & 0x7FF) as i32;
    let frac = bits & ((1u64 << 52) - 1);
    if be == 0 {
        (frac, -1074)
    } else {
        ((1u64 << 52) | frac, be - 1023 - 52)
    }
}

/// Exact dyadic value `mant * 2^exp` of a finite non-negative `f32`.
fn f32_to_dyadic(y: f32) -> (u64, i32) {
    assert!(y.is_finite() && !y.is_sign_negative());
    let bits = y.to_bits();
    let be = ((bits >> 23) & 0xFF) as i32;
    let frac = bits & ((1u32 << 23) - 1);
    if be == 0 {
        (u64::from(frac), -149)
    } else {
        (u64::from((1u32 << 23) | frac), be - 127 - 23)
    }
}

/// Exact midpoint `(y1 + y2) / 2` as `(BigNat_mant, exp)` representing `mant * 2^exp`.
fn dyadic_midpoint(d1: (u64, i32), d2: (u64, i32)) -> (BigNat, i32) {
    let e_min = d1.1.min(d2.1);
    let m1 = BigNat::from_u128(u128::from(d1.0)).shl((d1.1 - e_min) as u32);
    let m2 = BigNat::from_u128(u128::from(d2.0)).shl((d2.1 - e_min) as u32);
    (m1.add(&m2), e_min - 1)
}

/// Compare rational `n / d` against dyadic `m * 2^e`.
fn cmp_rational_vs_dyadic(n: &BigNat, d: &BigNat, m: &BigNat, e: i32) -> Ordering {
    if e >= 0 {
        let rhs = d.mul(m).shl(e as u32);
        n.cmp_nat(&rhs)
    } else {
        let lhs = n.shl((-e) as u32);
        let rhs = d.mul(m);
        lhs.cmp_nat(&rhs)
    }
}

/// Prove `got` is the unique 0-ULP IEEE-754 round-to-nearest-even `f64` for `r / subdivisions`.
fn assert_f64_zero_ulp(r: RationalTime, subdivisions: u32, got: f64) {
    assert!(got.is_finite(), "RationalTime must never overflow f64");
    if r.is_zero() {
        assert_eq!(got.to_bits(), 0u64, "zero must convert to +0.0");
        return;
    }
    assert_eq!(
        got.is_sign_negative(),
        r.is_negative(),
        "sign mismatch for {r} / {subdivisions}: got {got:e} (bits {:#018x})",
        got.to_bits()
    );
    let n = BigNat::from_u128(r.num().unsigned_abs());
    let d = BigNat::from_u128(r.den()).mul(&BigNat::from_u128(u128::from(subdivisions)));
    let mag = got.abs();
    let is_even = (mag.to_bits() & 1) == 0;

    let d_mag = f64_to_dyadic(mag);
    let d_hi = f64_to_dyadic(mag.next_up());
    let (mid_hi_m, mid_hi_e) = dyadic_midpoint(d_mag, d_hi);
    let cmp_hi = cmp_rational_vs_dyadic(&n, &d, &mid_hi_m, mid_hi_e);
    if is_even {
        assert_ne!(
            cmp_hi,
            Ordering::Greater,
            "f64 upper Voronoi failure (even) for {r} / {subdivisions}: got {got:e} ({:#018x})",
            got.to_bits()
        );
    } else {
        assert_eq!(
            cmp_hi,
            Ordering::Less,
            "f64 upper Voronoi failure (odd) for {r} / {subdivisions}: got {got:e} ({:#018x})",
            got.to_bits()
        );
    }

    if mag > 0.0 {
        let d_lo = f64_to_dyadic(mag.next_down());
        let (mid_lo_m, mid_lo_e) = dyadic_midpoint(d_lo, d_mag);
        let cmp_lo = cmp_rational_vs_dyadic(&n, &d, &mid_lo_m, mid_lo_e);
        if is_even {
            assert_ne!(
                cmp_lo,
                Ordering::Less,
                "f64 lower Voronoi failure (even) for {r} / {subdivisions}: got {got:e} ({:#018x})",
                got.to_bits()
            );
        } else {
            assert_eq!(
                cmp_lo,
                Ordering::Greater,
                "f64 lower Voronoi failure (odd) for {r} / {subdivisions}: got {got:e} ({:#018x})",
                got.to_bits()
            );
        }
    }
}

/// Prove `got` is the unique 0-ULP IEEE-754 round-to-nearest-even `f32` for `r / subdivisions`.
fn assert_f32_zero_ulp(r: RationalTime, subdivisions: u32, got: f32) {
    assert!(got.is_finite(), "RationalTime must never overflow f32");
    if r.is_zero() {
        assert_eq!(got.to_bits(), 0u32, "zero must convert to +0.0_f32");
        return;
    }
    assert_eq!(
        got.is_sign_negative(),
        r.is_negative(),
        "f32 sign mismatch for {r} / {subdivisions}: got {got:e} (bits {:#010x})",
        got.to_bits()
    );
    let n = BigNat::from_u128(r.num().unsigned_abs());
    let d = BigNat::from_u128(r.den()).mul(&BigNat::from_u128(u128::from(subdivisions)));
    let mag = got.abs();
    let is_even = (mag.to_bits() & 1) == 0;

    let d_mag = f32_to_dyadic(mag);
    let d_hi = f32_to_dyadic(mag.next_up());
    let (mid_hi_m, mid_hi_e) = dyadic_midpoint(d_mag, d_hi);
    let cmp_hi = cmp_rational_vs_dyadic(&n, &d, &mid_hi_m, mid_hi_e);
    if is_even {
        assert_ne!(
            cmp_hi,
            Ordering::Greater,
            "f32 upper Voronoi failure (even) for {r} / {subdivisions}: got {got:e} ({:#010x})",
            got.to_bits()
        );
    } else {
        assert_eq!(
            cmp_hi,
            Ordering::Less,
            "f32 upper Voronoi failure (odd) for {r} / {subdivisions}: got {got:e} ({:#010x})",
            got.to_bits()
        );
    }

    if mag > 0.0 {
        let d_lo = f32_to_dyadic(mag.next_down());
        let (mid_lo_m, mid_lo_e) = dyadic_midpoint(d_lo, d_mag);
        let cmp_lo = cmp_rational_vs_dyadic(&n, &d, &mid_lo_m, mid_lo_e);
        if is_even {
            assert_ne!(
                cmp_lo,
                Ordering::Less,
                "f32 lower Voronoi failure (even) for {r} / {subdivisions}: got {got:e} ({:#010x})",
                got.to_bits()
            );
        } else {
            assert_eq!(
                cmp_lo,
                Ordering::Greater,
                "f32 lower Voronoi failure (odd) for {r} / {subdivisions}: got {got:e} ({:#010x})",
                got.to_bits()
            );
        }
    }
}

struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_u128(&mut self) -> u128 {
        u128::from(self.next_u64()) | (u128::from(self.next_u64()) << 64)
    }
}

fn hash_of<T: Hash>(value: &T) -> u64 {
    let mut h = DefaultHasher::new();
    value.hash(&mut h);
    h.finish()
}

// ---------------------------------------------------------------------------
// G0: Algebraic laws, canonicalization, Display/FromStr, span coalescing, fs-qty.
// ---------------------------------------------------------------------------

#[test]
fn g0_canonicalization_string_roundtrip_and_algebraic_laws() {
    // Canonical reduction invariants.
    assert_eq!(RationalTime::new(0, 1).unwrap(), RationalTime::ZERO);
    assert_eq!(RationalTime::new(0, 999_999).unwrap(), RationalTime::ZERO);
    assert_eq!(RationalTime::new(0, u128::MAX).unwrap(), RationalTime::ZERO);
    assert_eq!(RationalTime::ZERO.num(), 0);
    assert_eq!(RationalTime::ZERO.den(), 1);

    let r = RationalTime::new(-18, 24).unwrap();
    assert_eq!(r.num(), -3);
    assert_eq!(r.den(), 4);
    assert_eq!(r.to_string(), "-3/4");
    assert_eq!("-3/4".parse::<RationalTime>().unwrap(), r);

    // Extreme boundary values: i128::MIN, i128::MAX, MAX_DEN, reducible 2^127 denominator.
    let min_int = RationalTime::from_int(i128::MIN);
    assert_eq!(min_int.num(), i128::MIN);
    assert_eq!(min_int.den(), 1);
    assert_eq!(
        min_int.to_string().parse::<RationalTime>().unwrap(),
        min_int
    );
    assert_eq!(
        RationalTime::new(i128::MIN, 2).unwrap(),
        RationalTime::from_int(-(1i128 << 126))
    );
    let min_over_3 = RationalTime::new(i128::MIN, 3).unwrap();
    assert_eq!(min_over_3.num(), i128::MIN);
    assert_eq!(min_over_3.den(), 3);
    assert_eq!(
        min_over_3.to_string().parse::<RationalTime>().unwrap(),
        min_over_3
    );
    let min_over_max_den = RationalTime::new(i128::MIN, RationalTime::MAX_DEN).unwrap();
    assert_eq!(min_over_max_den.num(), i128::MIN);
    assert_eq!(min_over_max_den.den(), RationalTime::MAX_DEN);
    assert_eq!(
        min_over_max_den
            .to_string()
            .parse::<RationalTime>()
            .unwrap(),
        min_over_max_den
    );

    // Reducible denominator 2^127 reduces to 2^126 (valid).
    let reduced_pow = RationalTime::new(2, 1u128 << 127).unwrap();
    assert_eq!(reduced_pow.num(), 1);
    assert_eq!(reduced_pow.den(), 1u128 << 126);

    // Subtraction of i128::MIN from itself cancels cleanly to 0 without spurious negation overflow.
    assert_eq!(min_int.checked_sub(min_int).unwrap(), RationalTime::ZERO);
    assert_eq!(
        min_int.checked_add(RationalTime::ONE).unwrap(),
        RationalTime::from_int(i128::MIN + 1)
    );

    // Canonical string round-trips.
    let samples = [
        "0",
        "1",
        "-1",
        "1/48000",
        "-5/24",
        "170141183460469231731687303715884105727",
        "-170141183460469231731687303715884105728",
        "1/170141183460469231731687303715884105727",
        "-170141183460469231731687303715884105728/170141183460469231731687303715884105727",
    ];
    for s in samples {
        let parsed = RationalTime::parse_canonical(s).unwrap();
        assert_eq!(parsed.to_string(), s);
        assert_eq!(s.parse::<RationalTime>().unwrap(), parsed);
    }

    // Algebraic laws (commutativity, associativity, distributivity, inverses, Ord/Hash).
    let vals = [
        RationalTime::ZERO,
        RationalTime::ONE,
        RationalTime::new(-5, 24).unwrap(),
        RationalTime::new(1, 48_000).unwrap(),
        RationalTime::new(7, 44_100).unwrap(),
        RationalTime::new(-13, 17).unwrap(),
        RationalTime::new(355, 113).unwrap(),
    ];
    for &a in &vals {
        for &b in &vals {
            assert_eq!(a.checked_add(b), b.checked_add(a));
            assert_eq!(a.checked_mul(b), b.checked_mul(a));
            assert_eq!(a.checked_sub(b).unwrap().checked_add(b).unwrap(), a);
            if !b.is_zero() {
                assert_eq!(a.checked_div(b).unwrap().checked_mul(b).unwrap(), a);
            }
            if a == b {
                assert_eq!(hash_of(&a), hash_of(&b));
                assert_eq!(a.cmp(&b), Ordering::Equal);
            } else {
                assert_eq!(a.cmp(&b), b.cmp(&a).reverse());
            }
            for &c in &vals {
                assert_eq!(
                    a.checked_add(b).unwrap().checked_add(c).unwrap(),
                    a.checked_add(b.checked_add(c).unwrap()).unwrap()
                );
                assert_eq!(
                    a.checked_mul(b).unwrap().checked_mul(c).unwrap(),
                    a.checked_mul(b.checked_mul(c).unwrap()).unwrap()
                );
                assert_eq!(
                    a.checked_mul(b.checked_add(c).unwrap()).unwrap(),
                    a.checked_mul(b)
                        .unwrap()
                        .checked_add(a.checked_mul(c).unwrap())
                        .unwrap()
                );
            }
        }
    }

    // Exact fs_qty::Time interop.
    let dt = RationalTime::from_hz(48_000).unwrap();
    let q_dt: fs_qty::Time = dt.to_qty_time();
    assert_eq!(q_dt.value().to_bits(), dt.to_f64().to_bits());
    assert_eq!(fs_qty::Time::from(dt).value().to_bits(), q_dt.value().to_bits());
    let q_sub = dt.to_qty_time_subdivided(8).unwrap();
    assert_eq!(
        q_sub.value().to_bits(),
        dt.to_f64_subdivided(8).unwrap().to_bits()
    );
}

#[test]
fn g0_span_coalescing_and_negative_zero_crossing() {
    let dt_a = RationalTime::new(1, 24).unwrap();
    let dt_b = RationalTime::new(1, 60).unwrap();
    let t0 = RationalTime::new(-5, 24).unwrap();

    let mut clock = RationalClock::new(
        t0,
        &[
            ClockSpan::new(3, dt_a).unwrap(),
            ClockSpan::new(4, dt_a).unwrap(),
            ClockSpan::new(5, dt_a).unwrap(),
            ClockSpan::new(10, dt_b).unwrap(),
            ClockSpan::new(20, dt_b).unwrap(),
            ClockSpan::new(2, RationalTime::ZERO).unwrap(),
            ClockSpan::new(3, RationalTime::ZERO).unwrap(),
        ],
    )
    .unwrap();

    assert_eq!(clock.span_count(), 3);
    assert_eq!(clock.span(0), Some(ClockSpan { ticks: 12, dt: dt_a }));
    assert_eq!(clock.span(1), Some(ClockSpan { ticks: 30, dt: dt_b }));
    assert_eq!(
        clock.span(2),
        Some(ClockSpan {
            ticks: 5,
            dt: RationalTime::ZERO
        })
    );
    assert_eq!(clock.total_ticks(), 47);

    // Crossing zero at tick 5: -5/24 + 5*(1/24) == 0 (+0.0 exactly).
    let tick5 = clock.at(5).unwrap();
    assert_eq!(tick5.time, RationalTime::ZERO);
    assert_eq!(tick5.time_f64().to_bits(), 0u64);
    assert_eq!(tick5.time_f32().to_bits(), 0u32);
    assert_eq!(tick5.dt, dt_a);

    // Tick 12 transitions cleanly into span 1 (dt_b).
    let tick12 = clock.at(12).unwrap();
    assert_eq!(tick12.time, RationalTime::new(7, 24).unwrap());
    assert_eq!(tick12.dt, dt_b);

    // Terminal tick 47 has dt == 0 and time == end_time.
    let end = clock.at(47).unwrap();
    assert_eq!(end.time, clock.end_time());
    assert_eq!(end.dt, RationalTime::ZERO);
    assert_eq!(end.time, RationalTime::new(19, 24).unwrap());

    // push_span coalesces with last span (dt == 0) too.
    clock.push_span(ClockSpan::new(4, RationalTime::ZERO).unwrap()).unwrap();
    assert_eq!(clock.span_count(), 3);
    assert_eq!(clock.total_ticks(), 51);
    assert_eq!(clock.end_time(), RationalTime::new(19, 24).unwrap());
}

// ---------------------------------------------------------------------------
// G1: Exact 0-ULP IEEE-754 rounding oracle across boundaries & adversarial inputs.
// ---------------------------------------------------------------------------

#[test]
fn g1_ieee754_ties_carryout_subnormals_i128_min_and_double_rounding() {
    // 1. Exact zero always produces +0.0 (never -0.0).
    for sub in [1u32, 2, 7, 48_000, u32::MAX] {
        assert_eq!(
            RationalTime::ZERO.to_f64_subdivided(sub).unwrap().to_bits(),
            0u64
        );
        assert_eq!(
            RationalTime::ZERO.to_f32_subdivided(sub).unwrap().to_bits(),
            0u32
        );
    }

    // 2. Exact halfway ties to even in f64 (at scale 1.0, ULP = 2^-52, half-ULP = 2^-53).
    // Even mantissa (1.0): 1 + 2^-53 -> rounds DOWN to 1.0.
    let tie_even_f64 = RationalTime::new((1i128 << 53) + 1, 1u128 << 53).unwrap();
    assert_eq!(tie_even_f64.to_f64().to_bits(), 1.0_f64.to_bits());
    assert_f64_zero_ulp(tie_even_f64, 1, tie_even_f64.to_f64());
    // Negative symmetry.
    let neg_tie_even_f64 = tie_even_f64.checked_neg().unwrap();
    assert_eq!(neg_tie_even_f64.to_f64().to_bits(), (-1.0_f64).to_bits());
    assert_f64_zero_ulp(neg_tie_even_f64, 1, neg_tie_even_f64.to_f64());

    // Odd mantissa (1.0 + 2^-52): 1 + 3*2^-53 -> rounds UP to 1 + 2*2^-52.
    let tie_odd_f64 = RationalTime::new((1i128 << 53) + 3, 1u128 << 53).unwrap();
    let expected_up_f64 = f64::from_bits(1.0_f64.to_bits() + 2);
    assert_eq!(tie_odd_f64.to_f64().to_bits(), expected_up_f64.to_bits());
    assert_f64_zero_ulp(tie_odd_f64, 1, tie_odd_f64.to_f64());

    // Just below odd tie: (2^53 + 3) * 2 - 1 over 2^54 -> rounds DOWN to 1 + 2^-52.
    let just_below_f64 = RationalTime::new((1i128 << 54) + 5, 1u128 << 54).unwrap();
    assert_eq!(
        just_below_f64.to_f64().to_bits(),
        1.0_f64.to_bits() + 1
    );
    assert_f64_zero_ulp(just_below_f64, 1, just_below_f64.to_f64());

    // Just above even tie: (2^53 + 1) * 2 + 1 over 2^54 -> rounds UP to 1 + 2^-52.
    let just_above_f64 = RationalTime::new((1i128 << 54) + 3, 1u128 << 54).unwrap();
    assert_eq!(
        just_above_f64.to_f64().to_bits(),
        1.0_f64.to_bits() + 1
    );
    assert_f64_zero_ulp(just_above_f64, 1, just_above_f64.to_f64());

    // 3. Mantissa carry-out across power-of-two boundary (f64 and f32).
    // 0x1.fffffffffffffp0 + 2^-53 == (2^54 - 1) / 2^53 -> exact halfway, odd LSB -> carries to 2.0!
    let carry_f64 = RationalTime::new((1i128 << 54) - 1, 1u128 << 53).unwrap();
    assert_eq!(carry_f64.to_f64().to_bits(), 2.0_f64.to_bits());
    assert_f64_zero_ulp(carry_f64, 1, carry_f64.to_f64());
    // Just below carry-out stays 0x1.fffffffffffffp0 = 2.0.next_down().
    let pre_carry_f64 = RationalTime::new((1i128 << 55) - 3, 1u128 << 54).unwrap();
    assert_eq!(
        pre_carry_f64.to_f64().to_bits(),
        2.0_f64.next_down().to_bits()
    );
    assert_f64_zero_ulp(pre_carry_f64, 1, pre_carry_f64.to_f64());

    // f32 carry-out: (2^25 - 1) / 2^24 -> 2.0_f32.
    let carry_f32 = RationalTime::new((1i128 << 25) - 1, 1u128 << 24).unwrap();
    assert_eq!(carry_f32.to_f32().to_bits(), 2.0_f32.to_bits());
    assert_f32_zero_ulp(carry_f32, 1, carry_f32.to_f32());
    let pre_carry_f32 = RationalTime::new((1i128 << 26) - 3, 1u128 << 25).unwrap();
    assert_eq!(
        pre_carry_f32.to_f32().to_bits(),
        2.0_f32.next_down().to_bits()
    );
    assert_f32_zero_ulp(pre_carry_f32, 1, pre_carry_f32.to_f32());

    // 4. f32 subnormal boundaries (2^-126, subnormal-to-normal promotion, 2^-149, 2^-150, negative underflow).
    let two_m126 = RationalTime::new(1, 1u128 << 126).unwrap();
    assert_eq!(two_m126.to_f32().to_bits(), f32::MIN_POSITIVE.to_bits());
    assert_f32_zero_ulp(two_m126, 1, two_m126.to_f32());

    // Exact 2^-149 = 1 / (2^126 * 2^23) -> f32::from_bits(1).
    let f32_min_sub = two_m126.to_f32_subdivided(1u32 << 23).unwrap();
    assert_eq!(f32_min_sub.to_bits(), 1u32);
    assert_f32_zero_ulp(two_m126, 1u32 << 23, f32_min_sub);

    // Exact halfway 2^-150 = 1 / (2^126 * 2^24) -> rounds to even +0.0_f32; negative -> -0.0_f32.
    let f32_half_sub = two_m126.to_f32_subdivided(1u32 << 24).unwrap();
    assert_eq!(f32_half_sub.to_bits(), 0u32);
    assert_f32_zero_ulp(two_m126, 1u32 << 24, f32_half_sub);

    let neg_two_m126 = two_m126.checked_neg().unwrap();
    let neg_f32_half_sub = neg_two_m126.to_f32_subdivided(1u32 << 24).unwrap();
    assert_eq!(neg_f32_half_sub.to_bits(), (-0.0_f32).to_bits());
    assert!(neg_f32_half_sub.is_sign_negative());
    assert_f32_zero_ulp(neg_two_m126, 1u32 << 24, neg_f32_half_sub);

    // Strictly above 2^-150: 3 / (2^126 * 2^25) -> f32::from_bits(1); negative -> 0x8000_0001.
    let three_over_2_126 = RationalTime::new(3, 1u128 << 126).unwrap();
    let f32_above_half = three_over_2_126.to_f32_subdivided(1u32 << 25).unwrap();
    assert_eq!(f32_above_half.to_bits(), 1u32);
    assert_f32_zero_ulp(three_over_2_126, 1u32 << 25, f32_above_half);

    let neg_above_half = three_over_2_126
        .checked_neg()
        .unwrap()
        .to_f32_subdivided(1u32 << 25)
        .unwrap();
    assert_eq!(neg_above_half.to_bits(), 0x8000_0001u32);
    assert_f32_zero_ulp(
        three_over_2_126.checked_neg().unwrap(),
        1u32 << 25,
        neg_above_half,
    );

    // Subnormal ties: 1.5 * 2^-149 -> 2 * 2^-149; 2.5 * 2^-149 -> 2 * 2^-149.
    assert_eq!(
        three_over_2_126
            .to_f32_subdivided(1u32 << 24)
            .unwrap()
            .to_bits(),
        2u32
    );
    let five_over_2_126 = RationalTime::new(5, 1u128 << 126).unwrap();
    assert_eq!(
        five_over_2_126
            .to_f32_subdivided(1u32 << 24)
            .unwrap()
            .to_bits(),
        2u32
    );

    // Subnormal-to-normal promotion: (2^24 - 1) / (2^126 * 2^24) == (2^23 - 0.5) * 2^-149 -> f32::MIN_POSITIVE.
    let promo_r = RationalTime::new((1i128 << 24) - 1, 1u128 << 126).unwrap();
    let promo = promo_r.to_f32_subdivided(1u32 << 24).unwrap();
    assert_eq!(promo.to_bits(), f32::MIN_POSITIVE.to_bits());
    assert_f32_zero_ulp(promo_r, 1u32 << 24, promo);

    // Just below promotion stays largest subnormal 0x007F_FFFF.
    let pre_promo_r = RationalTime::new((1i128 << 25) - 3, 1u128 << 126).unwrap();
    let pre_promo = pre_promo_r.to_f32_subdivided(1u32 << 25).unwrap();
    assert_eq!(pre_promo.to_bits(), 0x007F_FFFFu32);
    assert_f32_zero_ulp(pre_promo_r, 1u32 << 25, pre_promo);

    // Deep negative underflow: -1 / (2^126 * 2^31) = -2^-157 -> -0.0_f32 (0x8000_0000).
    let deep_neg = neg_two_m126.to_f32_subdivided(1u32 << 31).unwrap();
    assert_eq!(deep_neg.to_bits(), 0x8000_0000u32);
    assert!(deep_neg.is_sign_negative());
    assert_f32_zero_ulp(neg_two_m126, 1u32 << 31, deep_neg);

    let deep_pos = two_m126.to_f32_subdivided(1u32 << 31).unwrap();
    assert_eq!(deep_pos.to_bits(), 0x0000_0000u32);
    assert!(deep_pos.is_sign_positive());
    assert_f32_zero_ulp(two_m126, 1u32 << 31, deep_pos);

    // 5. i128::MIN (-2^127) and i128::MAX (2^127 - 1) are finite in both f64 and f32!
    let r_min = RationalTime::from_int(i128::MIN);
    let r_max = RationalTime::from_int(i128::MAX);
    // -2^127 in f64: sign=1, biased exp = 127 + 1023 = 1150 (0x47E), frac=0 => 0xC7E0_0000_0000_0000.
    assert_eq!(r_min.to_f64().to_bits(), 0xC7E0_0000_0000_0000u64);
    assert_f64_zero_ulp(r_min, 1, r_min.to_f64());
    // -2^127 in f32: sign=1, biased exp = 127 + 127 = 254 (0xFE), frac=0 => 0xFF00_0000.
    assert_eq!(r_min.to_f32().to_bits(), 0xFF00_0000u32);
    assert_f32_zero_ulp(r_min, 1, r_min.to_f32());
    // 2^127 - 1 rounds to +2^127 in both f64 and f32.
    assert_eq!(r_max.to_f64().to_bits(), 0x47E0_0000_0000_0000u64);
    assert_f64_zero_ulp(r_max, 1, r_max.to_f64());
    assert_eq!(r_max.to_f32().to_bits(), 0x7F00_0000u32);
    assert_f32_zero_ulp(r_max, 1, r_max.to_f32());

    // 6. >53-bit and >24-bit double-rounding counterexamples!
    // Exact value: (7 * 2^53 + 6) / 7 = 2^53 + 6/7 < 2^53 + 1 => true f64 is 2^53.
    // Naive `(num as f64) / 7.0` double-rounds UP to 2^53 + 2 (WRONG by 1 ULP!).
    let dr_num_64 = 7i128 * (1i128 << 53) + 6;
    let naive_f64 = (dr_num_64 as f64) / 7.0_f64;
    let exact_f64_expected = (1u64 << 53) as f64;
    assert_ne!(
        naive_f64.to_bits(),
        exact_f64_expected.to_bits(),
        "counterexample must genuinely defeat naive float division"
    );
    let dr_rat_64 = RationalTime::new(dr_num_64, 7).unwrap();
    assert_eq!(dr_rat_64.to_f64().to_bits(), exact_f64_expected.to_bits());
    assert_f64_zero_ulp(dr_rat_64, 1, dr_rat_64.to_f64());
    // Also via to_f64_subdivided(7) on integer RationalTime!
    let dr_sub_64 = RationalTime::from_int(dr_num_64)
        .to_f64_subdivided(7)
        .unwrap();
    assert_eq!(dr_sub_64.to_bits(), exact_f64_expected.to_bits());
    assert_f64_zero_ulp(RationalTime::from_int(dr_num_64), 7, dr_sub_64);

    // f32 double-rounding counterexample: (7 * 2^24 + 6) / 7 = 2^24 + 6/7 < 2^24 + 1 => 2^24.
    let dr_num_32 = 7i128 * (1i128 << 24) + 6;
    let naive_f32 = (dr_num_32 as f32) / 7.0_f32;
    let exact_f32_expected = (1u32 << 24) as f32;
    assert_ne!(naive_f32.to_bits(), exact_f32_expected.to_bits());
    let dr_rat_32 = RationalTime::new(dr_num_32, 7).unwrap();
    assert_eq!(dr_rat_32.to_f32().to_bits(), exact_f32_expected.to_bits());
    assert_f32_zero_ulp(dr_rat_32, 1, dr_rat_32.to_f32());
}

#[test]
fn g1_randomized_voronoi_oracle_sweep_f64_and_f32() {
    let mut rng = SplitMix64(0x2026_1217_0000_0014);
    for case in 0..2_000 {
        let num_bits = (rng.next_u64() % 127) as u32 + 1;
        let den_bits = (rng.next_u64() % 127) as u32 + 1;
        let num_mask = if num_bits == 127 {
            (1u128 << 127) - 1
        } else {
            (1u128 << num_bits) - 1
        };
        let den_mask = if den_bits == 127 {
            RationalTime::MAX_DEN
        } else {
            (1u128 << den_bits) - 1
        };

        let raw_n = (rng.next_u128() & num_mask) as i128;
        let signed_n = if (rng.next_u64() & 1) == 0 {
            raw_n
        } else if case % 97 == 0 {
            i128::MIN
        } else {
            -raw_n
        };
        let den = (rng.next_u128() & den_mask).max(1);
        let r = RationalTime::new(signed_n, den).unwrap();

        let subdiv = match case % 5 {
            0 => 1u32,
            1 => (rng.next_u64() as u32 % 16) + 1,
            2 => 1u32 << (rng.next_u64() % 31),
            3 => u32::MAX,
            _ => (rng.next_u64() as u32).max(1),
        };

        let got64 = r.to_f64_subdivided(subdiv).unwrap();
        let got32 = r.to_f32_subdivided(subdiv).unwrap();
        assert_f64_zero_ulp(r, subdiv, got64);
        assert_f32_zero_ulp(r, subdiv, got32);
    }
}

// ---------------------------------------------------------------------------
// G2: 1e9-tick 48 kHz zero-drift & 48 kHz + 60 Hz + 1000 Hz multi-rate LCM.
// ---------------------------------------------------------------------------

#[test]
fn g2_billion_tick_48khz_zero_drift_and_trillion_tick_horizon() {
    let dt_48k = RationalTime::from_hz(48_000).unwrap();
    let clock = RationalClock::uniform(RationalTime::ZERO, dt_48k, 1_000_000_000).unwrap();

    // Acceptance criterion: clock.at(48_000_000).time == RationalTime::from_int(1000) identically.
    let at_1000s = clock.at(48_000_000).unwrap();
    assert_eq!(at_1000s.tick, 48_000_000);
    assert_eq!(at_1000s.time, RationalTime::from_int(1000));
    assert_eq!(at_1000s.dt, dt_48k);
    assert_eq!(at_1000s.time_f64().to_bits(), 1000.0_f64.to_bits());
    assert_eq!(at_1000s.time_qty().value().to_bits(), 1000.0_f64.to_bits());

    // End of 1e9 ticks: 1_000_000_000 / 48_000 = 62500 / 3 s.
    let at_1e9 = clock.at(1_000_000_000).unwrap();
    assert_eq!(at_1e9.time, RationalTime::new(62_500, 3).unwrap());
    assert_eq!(at_1e9.dt, RationalTime::ZERO);

    // Demonstrate naive f64 accumulation drifts over just 48_000 additions (= 1 s),
    // while RationalClock has zero drift even at 1.2 * 10^12 ticks!
    let mut f64_sum = 0.0_f64;
    let f64_step = 1.0_f64 / 48_000.0_f64;
    for _ in 0..48_000 {
        f64_sum += f64_step;
    }
    assert_ne!(
        f64_sum.to_bits(),
        1.0_f64.to_bits(),
        "naive repeated f64 addition of 1/48000 must exhibit secular drift"
    );
    assert_eq!(clock.at(48_000).unwrap().time, RationalTime::ONE);

    let trillion_ticks: u64 = 48_000u64 * 25_000_000u64; // 1.2e12 ticks
    let long_clock = RationalClock::uniform(RationalTime::ZERO, dt_48k, trillion_ticks).unwrap();
    assert_eq!(
        long_clock.at(trillion_ticks).unwrap().time,
        RationalTime::from_int(25_000_000)
    );
}

#[test]
fn g2_multirate_48khz_60hz_1000hz_lcm_rendezvous() {
    let dt_audio = RationalTime::from_hz(48_000).unwrap();
    let dt_video = RationalTime::from_hz(60).unwrap();
    let dt_ctrl = RationalTime::from_hz(1_000).unwrap();

    let align = MultirateAlignment::from_steps(&[dt_audio, dt_video, dt_ctrl]).unwrap();
    assert_eq!(align.rendezvous_period, RationalTime::new(1, 20).unwrap());
    assert_eq!(align.base_step, Some(dt_audio));
    assert_eq!(align.ticks_per_rendezvous, vec![2_400, 3, 50]);

    // Verify pairwise lcm_step and gcd_step identities.
    assert_eq!(
        dt_audio.lcm_step(dt_video).unwrap(),
        RationalTime::new(1, 60).unwrap()
    );
    assert_eq!(
        dt_video.lcm_step(dt_ctrl).unwrap(),
        RationalTime::new(1, 20).unwrap()
    );
    assert_eq!(dt_audio.gcd_step(dt_ctrl).unwrap(), dt_audio);

    // 44.1 kHz vs 48 kHz and 24 fps: non-trivial coprime factors (147 vs 160).
    let dt_44k1 = RationalTime::from_hz(44_100).unwrap();
    let dt_24fps = RationalTime::from_hz(24).unwrap();
    let align_media = MultirateAlignment::from_steps(&[dt_44k1, dt_audio, dt_24fps]).unwrap();
    assert_eq!(
        align_media.rendezvous_period,
        RationalTime::new(1, 12).unwrap()
    );
    assert_eq!(align_media.ticks_per_rendezvous, vec![3_675, 4_000, 2]);
    assert_eq!(
        align_media.base_step,
        Some(RationalTime::new(1, 7_056_000).unwrap())
    );

    // Drive three independent clocks over 10_000 rendezvous windows (500 s)
    // and prove exact rational + bitwise f64 + fs_qty::Time coincidence!
    let windows: u64 = 10_000;
    let audio_clock = RationalClock::uniform(
        RationalTime::ZERO,
        dt_audio,
        windows * align.ticks_per_rendezvous[0],
    )
    .unwrap();
    let video_clock = RationalClock::uniform(
        RationalTime::ZERO,
        dt_video,
        windows * align.ticks_per_rendezvous[1],
    )
    .unwrap();
    let ctrl_clock = RationalClock::uniform(
        RationalTime::ZERO,
        dt_ctrl,
        windows * align.ticks_per_rendezvous[2],
    )
    .unwrap();

    for w in [0u64, 1, 2, 7, 19, 100, 1_337, 9_999, 10_000] {
        let ta = audio_clock.at(w * 2_400).unwrap();
        let tv = video_clock.at(w * 3).unwrap();
        let tc = ctrl_clock.at(w * 50).unwrap();
        let expected = RationalTime::ZERO
            .advance_ticks(align.rendezvous_period, w)
            .unwrap();
        assert_eq!(ta.time, expected);
        assert_eq!(tv.time, expected);
        assert_eq!(tc.time, expected);
        assert_eq!(ta.time_f64().to_bits(), tv.time_f64().to_bits());
        assert_eq!(tv.time_f64().to_bits(), tc.time_f64().to_bits());
        assert_eq!(
            ta.time_qty().value().to_bits(),
            tc.time_qty().value().to_bits()
        );
    }

    // Exact substepping on a tick (e.g. RK4 / 4-substep audio rate).
    let tick = video_clock.at(1).unwrap();
    let sub_dt = tick.dt.divided_by(4).unwrap();
    assert_eq!(sub_dt, RationalTime::new(1, 240).unwrap());
    assert_eq!(
        tick.subtick_time(3, 4).unwrap(),
        RationalTime::new(7, 240).unwrap()
    );
    assert_eq!(
        tick.dt_f64_subdivided(4).unwrap().to_bits(),
        sub_dt.to_f64().to_bits()
    );
    assert_eq!(
        tick.dt_qty_subdivided(4).unwrap().value().to_bits(),
        sub_dt.to_f64().to_bits()
    );
}

// ---------------------------------------------------------------------------
// G3: Metamorphic invariance under arbitrary span splitting & checkpoint/resume.
// ---------------------------------------------------------------------------

#[test]
fn g3_span_split_and_checkpoint_resume_metamorphic_invariance() {
    let dt = RationalTime::new(1, 48_000).unwrap();
    let t0 = RationalTime::new(-7, 120).unwrap();
    let n: u64 = 300;

    let whole = RationalClock::uniform(t0, dt, n).unwrap();
    let split = RationalClock::new(
        t0,
        &[
            ClockSpan::new(1, dt).unwrap(),
            ClockSpan::new(17, dt).unwrap(),
            ClockSpan::new(82, dt).unwrap(),
            ClockSpan::new(100, dt).unwrap(),
            ClockSpan::new(99, dt).unwrap(),
            ClockSpan::new(1, dt).unwrap(),
        ],
    )
    .unwrap();
    assert_eq!(split.span_count(), 1);
    assert_eq!(whole, split);

    for k in 0..=n {
        let a: ClockTick = whole.at(k).unwrap();
        let b: ClockTick = split.at(k).unwrap();
        assert_eq!(a, b);
        assert_eq!(a.time_f64().to_bits(), b.time_f64().to_bits());
        assert_eq!(a.time_f32().to_bits(), b.time_f32().to_bits());
        if k < n {
            assert_eq!(
                a.time.checked_add(a.dt).unwrap(),
                whole.at(k + 1).unwrap().time
            );
        }
    }

    // Multi-regime clock with intra-regime splits + checkpoint/resume equivalence.
    let dt1 = RationalTime::new(1, 60).unwrap();
    let dt2 = RationalTime::new(1, 480).unwrap();
    let dt3 = RationalTime::new(1, 24).unwrap();
    let unsplit_multi = RationalClock::new(
        t0,
        &[
            ClockSpan::new(40, dt1).unwrap(),
            ClockSpan::new(120, dt2).unwrap(),
            ClockSpan::new(30, dt3).unwrap(),
        ],
    )
    .unwrap();
    let split_multi = RationalClock::new(
        t0,
        &[
            ClockSpan::new(13, dt1).unwrap(),
            ClockSpan::new(27, dt1).unwrap(),
            ClockSpan::new(50, dt2).unwrap(),
            ClockSpan::new(70, dt2).unwrap(),
            ClockSpan::new(11, dt3).unwrap(),
            ClockSpan::new(19, dt3).unwrap(),
        ],
    )
    .unwrap();
    assert_eq!(unsplit_multi.span_count(), 3);
    assert_eq!(split_multi.span_count(), 3);
    for k in 0..=unsplit_multi.total_ticks() {
        assert_eq!(unsplit_multi.at(k).unwrap(), split_multi.at(k).unwrap());
    }

    // Checkpoint/resume from tick 65 (inside span 1): resumed clock matches bit-for-bit.
    let ckpt = unsplit_multi.at(65).unwrap();
    let resumed = RationalClock::new(
        ckpt.time,
        &[
            ClockSpan::new(95, dt2).unwrap(),
            ClockSpan::new(30, dt3).unwrap(),
        ],
    )
    .unwrap();
    for offset in 0..=resumed.total_ticks() {
        let orig = unsplit_multi.at(65 + offset).unwrap();
        let res = resumed.at(offset).unwrap();
        assert_eq!(orig.time, res.time);
        assert_eq!(orig.dt, res.dt);
        assert_eq!(orig.time_f64().to_bits(), res.time_f64().to_bits());
    }
}

// ---------------------------------------------------------------------------
// G4: Overflow, canonical-parse refusal, and check_interior admission refusal.
// ---------------------------------------------------------------------------

#[test]
fn g4_admission_parse_and_overflow_refusals() {
    // 1. Span & parameter refusals.
    assert_eq!(
        ClockSpan::new(0, RationalTime::ONE),
        Err(RationalClockError::ZeroTicks)
    );
    assert_eq!(
        ClockSpan::new(5, RationalTime::new(-1, 60).unwrap()),
        Err(RationalClockError::NegativeStep)
    );
    assert_eq!(
        RationalClock::new(
            RationalTime::ZERO,
            &[ClockSpan {
                ticks: 0,
                dt: RationalTime::ONE
            }]
        ),
        Err(RationalClockError::ZeroTicks)
    );
    assert_eq!(
        RationalClock::new(
            RationalTime::ZERO,
            &[ClockSpan {
                ticks: 10,
                dt: RationalTime::from_int(-1)
            }]
        ),
        Err(RationalClockError::NegativeStep)
    );
    assert_eq!(
        RationalTime::new(1, 0),
        Err(RationalClockError::ZeroDenominator)
    );
    assert_eq!(
        RationalTime::new(0, 0),
        Err(RationalClockError::ZeroDenominator)
    );
    assert_eq!(
        RationalTime::new(1, 1u128 << 127),
        Err(RationalClockError::Overflow)
    );
    assert_eq!(
        RationalTime::from_int(i128::MIN).checked_neg(),
        Err(RationalClockError::Overflow)
    );
    assert_eq!(
        RationalTime::from_int(i128::MIN).checked_abs(),
        Err(RationalClockError::Overflow)
    );
    assert_eq!(
        RationalTime::ONE.checked_div(RationalTime::ZERO),
        Err(RationalClockError::DivisionByZero)
    );
    assert_eq!(
        RationalTime::ONE.divided_by(0),
        Err(RationalClockError::ZeroSubdivisions)
    );
    assert_eq!(
        RationalTime::ONE.to_f64_subdivided(0),
        Err(RationalClockError::ZeroSubdivisions)
    );
    assert_eq!(
        RationalTime::ONE.to_f32_subdivided(0),
        Err(RationalClockError::ZeroSubdivisions)
    );
    assert_eq!(
        RationalTime::ONE.to_qty_time_subdivided(0),
        Err(RationalClockError::ZeroSubdivisions)
    );
    assert_eq!(
        RationalTime::from_hz(0),
        Err(RationalClockError::NonPositiveStep)
    );
    assert_eq!(
        RationalTime::lcm_steps(&[]),
        Err(RationalClockError::EmptyRates)
    );
    assert_eq!(
        RationalTime::gcd_steps(&[]),
        Err(RationalClockError::EmptyRates)
    );
    assert_eq!(
        RationalTime::ZERO.lcm_step(RationalTime::ONE),
        Err(RationalClockError::NonPositiveStep)
    );
    assert_eq!(
        RationalTime::ONE.exact_ticks_of(RationalTime::new(2, 3).unwrap()),
        Err(RationalClockError::NotExactIntegerMultiple)
    );

    // 2. Canonical string refusals.
    for non_canonical in [
        "02/4", "2/4", "-6/9", "3/1", "-1/1", "0/1", "0/2", "00", "01", "-0", "-05", "1/02",
        "1/00",
    ] {
        assert_eq!(
            RationalTime::parse_canonical(non_canonical),
            Err(RationalClockError::NonCanonical),
            "expected NonCanonical for {non_canonical:?}"
        );
    }
    for zero_den in ["1/0", "0/0", "-5/0"] {
        assert_eq!(
            RationalTime::parse_canonical(zero_den),
            Err(RationalClockError::ZeroDenominator),
            "expected ZeroDenominator for {zero_den:?}"
        );
    }
    for invalid in [
        "", " ", "abc", "+1", "+1/2", " 1/2", "1/2 ", "1/-4", "1/2/3", "-", "/2", "1/",
    ] {
        assert_eq!(
            RationalTime::parse_canonical(invalid),
            Err(RationalClockError::InvalidFormat),
            "expected InvalidFormat for {invalid:?}"
        );
    }
    for overflow in [
        "170141183460469231731687303715884105728", // i128::MAX + 1
        "-170141183460469231731687303715884105729", // i128::MIN - 1
        "1/170141183460469231731687303715884105728", // den == 2^127
        "999999999999999999999999999999999999999999",
    ] {
        assert_eq!(
            RationalTime::parse_canonical(overflow),
            Err(RationalClockError::Overflow),
            "expected Overflow for {overflow:?}"
        );
    }

    // 3. TickCountOverflow and TickOutOfRange.
    assert_eq!(
        RationalClock::new(
            RationalTime::ZERO,
            &[
                ClockSpan::new(u64::MAX, RationalTime::ZERO).unwrap(),
                ClockSpan::new(1, RationalTime::ZERO).unwrap(),
            ]
        ),
        Err(RationalClockError::TickCountOverflow)
    );
    let small_clock = RationalClock::uniform(RationalTime::ZERO, RationalTime::ONE, 5).unwrap();
    assert_eq!(
        small_clock.at(6),
        Err(RationalClockError::TickOutOfRange {
            tick: 6,
            total_ticks: 5
        })
    );

    // 4. check_interior: contrived overflowing interior spans with VALID endpoints!
    // Case A: Denominator LCM overflow (lcm(2^100, 1_000_000_007) > 2^127).
    // Endpoints t(0) = 1/2^100 and t(1_000_000_007) = 1 + 1/2^100 are BOTH valid!
    let t0_a = RationalTime::new(1, 1u128 << 100).unwrap();
    let dt_a = RationalTime::new(1, 1_000_000_007).unwrap();
    assert!(t0_a.advance_ticks(dt_a, 1_000_000_007).is_ok());
    assert_eq!(
        RationalClock::uniform(t0_a, dt_a, 1_000_000_007),
        Err(RationalClockError::InteriorOverflow)
    );

    // Case B: Positive interior numerator overflow at k = ticks - 1 = 2.
    // Endpoints t(0) = 0 and t(3) = 2^126 + 1 are BOTH valid, but t(2) = (2^127 + 2)/3 overflows i128::MAX!
    let dt_b = RationalTime::new((1i128 << 126) + 1, 3).unwrap();
    assert_eq!(
        RationalTime::ZERO.advance_ticks(dt_b, 3).unwrap(),
        RationalTime::from_int((1i128 << 126) + 1)
    );
    assert_eq!(
        RationalClock::uniform(RationalTime::ZERO, dt_b, 3),
        Err(RationalClockError::InteriorOverflow)
    );

    // Case C: Negative interior numerator overflow at k = 1.
    // Endpoints t(0) = -(2^126 + 1) and t(3) = 0 are BOTH valid, but t(1) = -(2^127 + 2)/3 overflows i128::MIN!
    let t0_c = RationalTime::from_int(-((1i128 << 126) + 1));
    assert_eq!(t0_c.advance_ticks(dt_b, 3).unwrap(), RationalTime::ZERO);
    assert_eq!(
        RationalClock::uniform(t0_c, dt_b, 3),
        Err(RationalClockError::InteriorOverflow)
    );

    // Case D: Hidden mid-span overflow at k = 7, 8 where even REDUCED t(0), t(1), t(9), t(10) all fit!
    // Unreduced N(9) on L = 30 overflows i128::MAX and is caught immediately by check_interior.
    let p_d = (1i128 << 125) + 11; // gcd(p_d, 30) == 1
    let dt_d = RationalTime::new(p_d, 30).unwrap();
    assert!(RationalTime::ZERO.advance_ticks(dt_d, 1).is_ok());
    assert!(RationalTime::ZERO.advance_ticks(dt_d, 9).is_ok());
    assert!(RationalTime::ZERO.advance_ticks(dt_d, 10).is_ok());
    assert_eq!(
        RationalTime::ZERO.advance_ticks(dt_d, 7),
        Err(RationalClockError::Overflow)
    );
    assert_eq!(
        RationalClock::uniform(RationalTime::ZERO, dt_d, 10),
        Err(RationalClockError::InteriorOverflow)
    );

    // 5. Atomic push_span refusal leaves existing clock completely unchanged
    //    for both endpoint Overflow and InteriorOverflow rejections.
    let mut atomic_clock =
        RationalClock::uniform(RationalTime::ZERO, RationalTime::from_hz(60).unwrap(), 60).unwrap();
    let snapshot = atomic_clock.clone();
    assert_eq!(
        atomic_clock.push_span(ClockSpan {
            ticks: 3,
            dt: dt_b
        }),
        Err(RationalClockError::InteriorOverflow)
    );
    assert_eq!(atomic_clock, snapshot);

    let mut atomic_clock_frac =
        RationalClock::uniform(RationalTime::ZERO, RationalTime::from_hz(60).unwrap(), 10).unwrap();
    let frac_snapshot = atomic_clock_frac.clone();
    assert_eq!(
        atomic_clock_frac.push_span(ClockSpan {
            ticks: 3,
            dt: dt_b
        }),
        Err(RationalClockError::Overflow)
    );
    assert_eq!(atomic_clock_frac, frac_snapshot);
}

// ---------------------------------------------------------------------------
// G5: Determinism & Counting-Allocator 0-Alloc Proof.
// ---------------------------------------------------------------------------

#[test]
fn g5_determinism_and_zero_alloc_hot_paths() {
    // Sanity check: the thread-local counting allocator MUST observe a real heap allocation.
    let (_, probe_allocs) = count_allocations(|| {
        let v: Vec<u64> = Vec::with_capacity(16);
        std::hint::black_box(v)
    });
    assert!(
        probe_allocs >= 1,
        "counting allocator must detect genuine heap allocations"
    );

    // Build a multi-span clock before entering the zero-alloc measurement zone.
    let spans: Vec<ClockSpan> = (1u64..=32)
        .map(|i| ClockSpan::new(1_000_000, RationalTime::from_hz(1_000 * i).unwrap()).unwrap())
        .collect();
    let clock = RationalClock::new(RationalTime::new(-13, 48_000).unwrap(), &spans).unwrap();

    // Measure zero heap allocations across at(), to_f64_subdivided(),
    // to_f32_subdivided(), to_qty_time_subdivided(), and scalar arithmetic.
    let (digest_run1, allocs_run1) = count_allocations(|| {
        let mut acc_bits = 0u64;
        for step in 0..256u64 {
            let k = (step * 125_000).min(clock.total_ticks());
            let tick = clock.at(k).unwrap();
            let f64_v = tick.time.to_f64_subdivided(7).unwrap();
            let f32_v = tick.time.to_f32_subdivided(13).unwrap();
            let qty_v = tick.dt_qty_subdivided(4).unwrap();
            let _ = tick.time.checked_add(tick.dt).unwrap();
            acc_bits = acc_bits
                .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                .wrapping_add(f64_v.to_bits())
                ^ u64::from(f32_v.to_bits())
                ^ qty_v.value().to_bits();
        }
        // Also exercise extreme values inside the 0-alloc region.
        let r_min = RationalTime::from_int(i128::MIN);
        let r_sub = RationalTime::new(-1, 1u128 << 126).unwrap();
        let a = r_min.to_f64_subdivided(3).unwrap().to_bits();
        let b = u64::from(r_sub.to_f32_subdivided(1u32 << 25).unwrap().to_bits());
        let lcm = RationalTime::from_hz(48_000)
            .unwrap()
            .lcm_step(RationalTime::from_hz(60).unwrap())
            .unwrap();
        let gcd = RationalTime::from_hz(48_000)
            .unwrap()
            .gcd_step(RationalTime::from_hz(1_000).unwrap())
            .unwrap();
        acc_bits ^ a ^ b ^ (lcm.den() as u64) ^ (gcd.den() as u64)
    });

    assert_eq!(
        allocs_run1, 0,
        "at(), to_f64_subdivided(), to_f32_subdivided(), and RationalTime ops must allocate 0 bytes"
    );

    // Bitwise determinism across repeated executions.
    let (digest_run2, allocs_run2) = count_allocations(|| {
        let mut acc_bits = 0u64;
        for step in 0..256u64 {
            let k = (step * 125_000).min(clock.total_ticks());
            let tick = clock.at(k).unwrap();
            let f64_v = tick.time.to_f64_subdivided(7).unwrap();
            let f32_v = tick.time.to_f32_subdivided(13).unwrap();
            let qty_v = tick.dt_qty_subdivided(4).unwrap();
            let _ = tick.time.checked_add(tick.dt).unwrap();
            acc_bits = acc_bits
                .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                .wrapping_add(f64_v.to_bits())
                ^ u64::from(f32_v.to_bits())
                ^ qty_v.value().to_bits();
        }
        let r_min = RationalTime::from_int(i128::MIN);
        let r_sub = RationalTime::new(-1, 1u128 << 126).unwrap();
        let a = r_min.to_f64_subdivided(3).unwrap().to_bits();
        let b = u64::from(r_sub.to_f32_subdivided(1u32 << 25).unwrap().to_bits());
        let lcm = RationalTime::from_hz(48_000)
            .unwrap()
            .lcm_step(RationalTime::from_hz(60).unwrap())
            .unwrap();
        let gcd = RationalTime::from_hz(48_000)
            .unwrap()
            .gcd_step(RationalTime::from_hz(1_000).unwrap())
            .unwrap();
        acc_bits ^ a ^ b ^ (lcm.den() as u64) ^ (gcd.den() as u64)
    });

    assert_eq!(allocs_run2, 0);
    assert_eq!(digest_run1, digest_run2);
}
