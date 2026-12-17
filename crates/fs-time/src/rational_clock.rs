//! Exact 128-bit reduced rational simulation clock with 0-ULP IEEE-754
//! round-to-nearest-even conversion for arbitrary integer substep subdivisions
//! (bead `frankensim-physika-uplift-root-0vyf4.14`).
//!
//! # Why an exact rational clock?
//!
//! Repeated floating-point additions `t += dt` for non-dyadic rates such as
//! `1/48000` s (48 kHz audio), `1/44100` s, `1/24` s, or `1/60` s accumulate
//! secular rounding drift over long horizons and can disagree across split
//! checkpoint/resume boundaries or multi-rate sync windows.
//!
//! [`RationalTime`] stores an exact canonical reduced fraction `num / den`
//! (`num: i128`, `1 <= den < 2^127`, `gcd(|num|, den) == 1`, `num == 0 => den == 1`).
//! Intermediate arithmetic runs in a private, zero-allocation, pure-Rust
//! fixed-width 320-bit unsigned integer (`U320([u64; 5])`) with zero external
//! dependencies: a prefix sum `t0 + k * dt` requires at most
//! `128 + 127 + 64 = 319` bits before GCD reduction, so intermediate products
//! and sums never overflow `U320`, and narrowing back to `(i128, u128)` is
//! checked exactly.
//!
//! [`RationalClock`] stores piecewise-constant spans of `(ticks, dt)`, coalesces
//! adjacent spans with identical `dt`, runs an exact interior-overflow admission
//! pre-check (`check_interior`) at construction so mid-simulation tick queries
//! cannot fail due to unreduced common-denominator overflow, and serves
//! [`RationalClock::at`] in `O(log(spans))` time with zero heap allocations.
//!
//! [`RationalTime::to_f64_subdivided`] and [`RationalTime::to_f32_subdivided`]
//! compute the unique IEEE-754 round-to-nearest-ties-to-even floating-point bit
//! pattern directly from exact integer shifts and `U320::div_rem`, avoiding the
//! double-rounding defect of `(num as f64) / (den as f64)` when `|num|` or
//! `den` exceeds 53 (or 24) bits.

#![deny(unsafe_code)]

use core::cmp::Ordering;
use core::fmt;
use core::str::FromStr;

/// Typed errors returned by [`RationalTime`], [`ClockSpan`], [`RationalClock`],
/// and [`MultirateAlignment`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RationalClockError {
    /// Denominator was zero.
    ZeroDenominator,
    /// Subdivision count was zero.
    ZeroSubdivisions,
    /// A clock span had zero ticks (`ticks >= 1` is required).
    ZeroTicks,
    /// A clock span had a negative step size (`dt >= 0` is required).
    NegativeStep,
    /// A strictly positive step size or frequency was required.
    NonPositiveStep,
    /// A multi-rate alignment or reduction received an empty rate list.
    EmptyRates,
    /// Division by zero rational value.
    DivisionByZero,
    /// Quotient was not an exact non-negative `u64` integer multiple.
    NotExactIntegerMultiple,
    /// Reduced rational result exceeded 128-bit bounds (`num in i128`, `1 <= den < 2^127`).
    Overflow,
    /// Span admission pre-check detected an interior tick overflow on the span's
    /// least common denominator (`lcm(t0.den, dt.den) >= 2^127` or unreduced
    /// numerator at `tick = 1` or `tick = ticks - 1` overflows `i128`).
    InteriorOverflow,
    /// Total clock tick count exceeded `u64::MAX`.
    TickCountOverflow,
    /// Queried tick index exceeded the clock's total tick count.
    TickOutOfRange {
        /// Requested tick index.
        tick: u64,
        /// Maximum valid tick index on this clock.
        total_ticks: u64,
    },
    /// Input string did not match canonical rational syntax (`"n"` or `"n/d"`).
    InvalidFormat,
    /// Input string was syntactically a number/fraction but violated canonical
    /// form (e.g., `"2/4"`, `"3/1"`, `"0/2"`, `"02/4"`, `"-0"`).
    NonCanonical,
}

impl fmt::Display for RationalClockError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ZeroDenominator => f.write_str("rational denominator must be nonzero"),
            Self::ZeroSubdivisions => f.write_str("subdivision count must be at least 1"),
            Self::ZeroTicks => f.write_str("clock span must contain at least 1 tick"),
            Self::NegativeStep => f.write_str("clock span step dt must be non-negative"),
            Self::NonPositiveStep => f.write_str("step size or frequency must be strictly positive"),
            Self::EmptyRates => f.write_str("rate list must not be empty"),
            Self::DivisionByZero => f.write_str("division by zero rational time"),
            Self::NotExactIntegerMultiple => {
                f.write_str("duration is not an exact non-negative integer multiple of step")
            }
            Self::Overflow => f.write_str(
                "rational time overflowed canonical 128-bit bounds (num in i128, den < 2^127)",
            ),
            Self::InteriorOverflow => f.write_str(
                "clock span failed interior tick admission pre-check on lcm(t0.den, dt.den)",
            ),
            Self::TickCountOverflow => f.write_str("total clock tick count overflowed u64::MAX"),
            Self::TickOutOfRange { tick, total_ticks } => {
                write!(f, "tick {tick} out of range (total_ticks = {total_ticks})")
            }
            Self::InvalidFormat => f.write_str("invalid canonical rational syntax"),
            Self::NonCanonical => f.write_str("rational string is not in canonical reduced form"),
        }
    }
}

impl std::error::Error for RationalClockError {}

// ---------------------------------------------------------------------------
// Private fixed-width 320-bit unsigned arithmetic (zero heap allocations).
// ---------------------------------------------------------------------------

/// Little-endian 320-bit unsigned integer (`limbs[0]` is least significant).
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct U320([u64; 5]);

impl U320 {
    const ZERO: Self = Self([0, 0, 0, 0, 0]);
    const ONE: Self = Self([1, 0, 0, 0, 0]);
    #[cfg(test)]
    const MAX: Self = Self([u64::MAX; 5]);

    #[inline]
    const fn from_u64(v: u64) -> Self {
        Self([v, 0, 0, 0, 0])
    }

    #[inline]
    const fn from_u128(v: u128) -> Self {
        Self([v as u64, (v >> 64) as u64, 0, 0, 0])
    }

    #[inline]
    const fn to_u128(self) -> Option<u128> {
        if self.0[2] == 0 && self.0[3] == 0 && self.0[4] == 0 {
            Some((self.0[0] as u128) | ((self.0[1] as u128) << 64))
        } else {
            None
        }
    }

    #[inline]
    const fn is_zero(self) -> bool {
        (self.0[0] | self.0[1] | self.0[2] | self.0[3] | self.0[4]) == 0
    }

    #[inline]
    const fn is_one(self) -> bool {
        self.0[0] == 1 && (self.0[1] | self.0[2] | self.0[3] | self.0[4]) == 0
    }

    #[inline]
    const fn leading_zeros(self) -> u32 {
        let mut i = 5usize;
        while i > 0 {
            i -= 1;
            let limb = self.0[i];
            if limb != 0 {
                return ((4 - i) as u32) * 64 + limb.leading_zeros();
            }
        }
        320
    }

    #[inline]
    const fn trailing_zeros(self) -> u32 {
        let mut i = 0usize;
        while i < 5 {
            let limb = self.0[i];
            if limb != 0 {
                return (i as u32) * 64 + limb.trailing_zeros();
            }
            i += 1;
        }
        320
    }

    #[inline]
    const fn bit_len(self) -> u32 {
        320 - self.leading_zeros()
    }

    #[inline]
    fn set_bit(&mut self, bit: u32) {
        debug_assert!(bit < 320);
        let word = (bit / 64) as usize;
        let offset = bit % 64;
        self.0[word] |= 1u64 << offset;
    }

    #[inline]
    const fn checked_add(self, rhs: Self) -> Option<Self> {
        let mut out = [0u64; 5];
        let mut carry = 0u128;
        let mut i = 0usize;
        while i < 5 {
            let sum = (self.0[i] as u128) + (rhs.0[i] as u128) + carry;
            out[i] = sum as u64;
            carry = sum >> 64;
            i += 1;
        }
        if carry != 0 { None } else { Some(Self(out)) }
    }

    #[inline]
    const fn checked_sub(self, rhs: Self) -> Option<Self> {
        let mut out = [0u64; 5];
        let mut borrow = 0u128;
        let mut i = 0usize;
        while i < 5 {
            let lhs_i = self.0[i] as u128;
            let rhs_i = (rhs.0[i] as u128) + borrow;
            if lhs_i >= rhs_i {
                out[i] = (lhs_i - rhs_i) as u64;
                borrow = 0;
            } else {
                out[i] = ((1u128 << 64) + lhs_i - rhs_i) as u64;
                borrow = 1;
            }
            i += 1;
        }
        if borrow != 0 { None } else { Some(Self(out)) }
    }

    fn checked_mul(self, rhs: Self) -> Option<Self> {
        let mut prod = [0u64; 10];
        for i in 0..5 {
            let a = u128::from(self.0[i]);
            if a == 0 {
                continue;
            }
            let mut carry = 0u128;
            for j in 0..5 {
                let b = u128::from(rhs.0[j]);
                let acc = u128::from(prod[i + j]) + a * b + carry;
                prod[i + j] = acc as u64;
                carry = acc >> 64;
            }
            prod[i + 5] = carry as u64;
        }
        if (prod[5] | prod[6] | prod[7] | prod[8] | prod[9]) != 0 {
            None
        } else {
            Some(Self([prod[0], prod[1], prod[2], prod[3], prod[4]]))
        }
    }

    fn checked_shl(self, shift: u32) -> Option<Self> {
        if self.is_zero() {
            return Some(Self::ZERO);
        }
        if shift > self.leading_zeros() {
            return None;
        }
        if shift == 0 {
            return Some(self);
        }
        let word_shift = (shift / 64) as usize;
        let bit_shift = shift % 64;
        let mut out = [0u64; 5];
        if bit_shift == 0 {
            for i in 0..(5 - word_shift) {
                out[i + word_shift] = self.0[i];
            }
        } else {
            let inv = 64 - bit_shift;
            for i in 0..(5 - word_shift) {
                let v = self.0[i];
                out[i + word_shift] |= v << bit_shift;
                if i + word_shift + 1 < 5 {
                    out[i + word_shift + 1] |= v >> inv;
                }
            }
        }
        Some(Self(out))
    }

    fn shr(self, shift: u32) -> Self {
        if shift == 0 {
            return self;
        }
        if shift >= 320 {
            return Self::ZERO;
        }
        let word_shift = (shift / 64) as usize;
        let bit_shift = shift % 64;
        let mut out = [0u64; 5];
        if bit_shift == 0 {
            for i in 0..(5 - word_shift) {
                out[i] = self.0[i + word_shift];
            }
        } else {
            let inv = 64 - bit_shift;
            for i in 0..(5 - word_shift) {
                let lo = self.0[i + word_shift] >> bit_shift;
                let hi = if i + word_shift + 1 < 5 {
                    self.0[i + word_shift + 1] << inv
                } else {
                    0
                };
                out[i] = lo | hi;
            }
        }
        Self(out)
    }

    #[inline]
    const fn shr1(self) -> Self {
        Self([
            (self.0[0] >> 1) | (self.0[1] << 63),
            (self.0[1] >> 1) | (self.0[2] << 63),
            (self.0[2] >> 1) | (self.0[3] << 63),
            (self.0[3] >> 1) | (self.0[4] << 63),
            self.0[4] >> 1,
        ])
    }

    fn div_rem_u64(self, divisor: u64) -> Option<(Self, u64)> {
        if divisor == 0 {
            return None;
        }
        let d = u128::from(divisor);
        let mut q = [0u64; 5];
        let mut rem = 0u128;
        for i in (0..5).rev() {
            let cur = (rem << 64) | u128::from(self.0[i]);
            q[i] = (cur / d) as u64;
            rem = cur % d;
        }
        Some((Self(q), rem as u64))
    }

    fn div_rem(self, divisor: Self) -> Option<(Self, Self)> {
        if divisor.is_zero() {
            return None;
        }
        if self < divisor {
            return Some((Self::ZERO, self));
        }
        // Single-limb fast path.
        if (divisor.0[1] | divisor.0[2] | divisor.0[3] | divisor.0[4]) == 0 {
            let (q, r) = self.div_rem_u64(divisor.0[0])?;
            return Some((q, Self::from_u64(r)));
        }
        // Native 128-bit fast path.
        if let (Some(a), Some(b)) = (self.to_u128(), divisor.to_u128()) {
            return Some((Self::from_u128(a / b), Self::from_u128(a % b)));
        }
        // Exact binary shift-subtract long division: at most `bit_len(self) - bit_len(divisor) + 1` steps.
        let shift = self.bit_len() - divisor.bit_len();
        let mut rem = self;
        let mut quot = Self::ZERO;
        let mut shifted = divisor
            .checked_shl(shift)
            .expect("shift <= divisor.leading_zeros()");
        for bit in (0..=shift).rev() {
            if rem >= shifted {
                rem = rem.checked_sub(shifted).expect("rem >= shifted");
                quot.set_bit(bit);
            }
            shifted = shifted.shr1();
        }
        Some((quot, rem))
    }

    fn gcd(mut a: Self, mut b: Self) -> Self {
        if a.is_zero() {
            return b;
        }
        if b.is_zero() {
            return a;
        }
        if let (Some(au), Some(bu)) = (a.to_u128(), b.to_u128()) {
            return Self::from_u128(gcd_u128(au, bu));
        }
        let shift = a.trailing_zeros().min(b.trailing_zeros());
        a = a.shr(a.trailing_zeros());
        loop {
            b = b.shr(b.trailing_zeros());
            if let (Some(au), Some(bu)) = (a.to_u128(), b.to_u128()) {
                return Self::from_u128(gcd_u128(au, bu))
                    .checked_shl(shift)
                    .expect("gcd(a, b) <= min(a, b) < 2^320");
            }
            if a > b {
                core::mem::swap(&mut a, &mut b);
            }
            b = b.checked_sub(a).expect("b >= a");
            if b.is_zero() {
                return a
                    .checked_shl(shift)
                    .expect("gcd(a, b) <= min(a, b) < 2^320");
            }
        }
    }
}

impl Ord for U320 {
    #[inline]
    fn cmp(&self, other: &Self) -> Ordering {
        for i in (0..5).rev() {
            match self.0[i].cmp(&other.0[i]) {
                Ordering::Equal => {}
                ord => return ord,
            }
        }
        Ordering::Equal
    }
}

impl PartialOrd for U320 {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl fmt::Display for U320 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.is_zero() {
            return f.write_str("0");
        }
        // 2^320 - 1 has 97 decimal digits; 100 bytes on the stack requires zero heap allocations.
        let mut buf = [0u8; 100];
        let mut pos = buf.len();
        let mut cur = *self;
        while !cur.is_zero() {
            let (q, r) = cur.div_rem_u64(10).expect("10 != 0");
            pos -= 1;
            buf[pos] = b'0' + (r as u8);
            cur = q;
        }
        let digits = core::str::from_utf8(&buf[pos..]).expect("ASCII decimal digits");
        f.write_str(digits)
    }
}

impl fmt::Debug for U320 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "U320({self})")
    }
}

#[inline]
const fn gcd_u128(mut a: u128, mut b: u128) -> u128 {
    if a == 0 {
        return b;
    }
    if b == 0 {
        return a;
    }
    let a_tz = a.trailing_zeros();
    let b_tz = b.trailing_zeros();
    let common = if a_tz < b_tz { a_tz } else { b_tz };
    a >>= a_tz;
    loop {
        b >>= b.trailing_zeros();
        if a > b {
            let tmp = a;
            a = b;
            b = tmp;
        }
        b -= a;
        if b == 0 {
            return a << common;
        }
    }
}

#[inline]
fn signed_u320_to_i128(neg: bool, mag: U320) -> Option<i128> {
    let u = mag.to_u128()?;
    if u == 0 {
        return Some(0);
    }
    if neg {
        if u == (1u128 << 127) {
            Some(i128::MIN)
        } else if u < (1u128 << 127) {
            Some(-(u as i128))
        } else {
            None
        }
    } else if u <= i128::MAX as u128 {
        Some(u as i128)
    } else {
        None
    }
}

// ---------------------------------------------------------------------------
// Exact 0-ULP IEEE-754 round-to-nearest-ties-to-even conversion kernels.
// ---------------------------------------------------------------------------

/// Round `(-1)^neg * (n / d) * 2^scale_exp` to IEEE-754 binary64 (`f64`) with
/// 0-ULP round-to-nearest-ties-to-even accuracy.
///
/// Requires `n > 0`, `d > 0`, `bit_len(n) <= 128`, `bit_len(d) <= 159`.
/// Callers handle `n == 0` separately (returning `+0.0`).
fn round_ratio_to_f64_scaled(neg: bool, n: U320, d: U320, scale_exp: i32) -> f64 {
    const P_EXPLICIT: i32 = 52;
    const E_MIN: i32 = -1022;
    const E_MAX: i32 = 1023;
    const BIAS_MINUS_ONE: i32 = 1022;

    debug_assert!(!n.is_zero());
    debug_assert!(!d.is_zero());

    let sign_bit = if neg { 1u64 << 63 } else { 0u64 };

    // Exact floor binary exponent e_raw = floor(log2(n / d)).
    let bn = n.bit_len() as i32;
    let bd = d.bit_len() as i32;
    let e0 = bn - bd;
    let e_raw = if e0 >= 0 {
        let d_shifted = d
            .checked_shl(e0 as u32)
            .expect("bit_len(d) + e0 == bit_len(n) <= 320");
        if n < d_shifted { e0 - 1 } else { e0 }
    } else {
        let n_shifted = n
            .checked_shl((-e0) as u32)
            .expect("bit_len(n) - e0 == bit_len(d) <= 320");
        if n_shifted < d { e0 - 1 } else { e0 }
    };

    let e = e_raw.saturating_add(scale_exp);
    if e > E_MAX {
        return f64::from_bits(sign_bit | (0x7FFu64 << 52));
    }
    if e < E_MIN - P_EXPLICIT - 1 {
        return f64::from_bits(sign_bit);
    }

    let e_eff = e.max(E_MIN);
    let shift = P_EXPLICIT - (e_eff - scale_exp);
    let (num_s, den_s) = if shift >= 0 {
        (
            n.checked_shl(shift as u32)
                .expect("bit_len(n) + shift <= bit_len(d) + 53 <= 212 <= 320"),
            d,
        )
    } else {
        (
            n,
            d.checked_shl((-shift) as u32)
                .expect("bit_len(d) - shift <= bit_len(n) + 1 <= 129 <= 320"),
        )
    };

    let (q, rem) = num_s.div_rem(den_s).expect("den_s > 0");
    debug_assert!(q.0[1] == 0 && q.0[2] == 0 && q.0[3] == 0 && q.0[4] == 0);
    let mut mant = q.0[0];

    let twice_rem = rem
        .checked_shl(1)
        .expect("bit_len(2 * rem) <= bit_len(den_s) + 1 <= 160 <= 320");
    let round_up = match twice_rem.cmp(&den_s) {
        Ordering::Greater => true,
        Ordering::Equal => (mant & 1) == 1,
        Ordering::Less => false,
    };
    if round_up {
        mant += 1;
    }

    // Implicit-bit carry addition seamlessly handles normal encoding,
    // subnormal encoding (e_eff == -1022 => exp_base == 0), subnormal-to-normal
    // promotion (mant == 2^52), and power-of-two carry-out (mant == 2^53).
    let exp_base = ((e_eff + BIAS_MINUS_ONE) as u64) << 52;
    f64::from_bits(sign_bit | (exp_base + mant))
}

/// Round `(-1)^neg * (n / d) * 2^scale_exp` to IEEE-754 binary32 (`f32`) with
/// 0-ULP round-to-nearest-ties-to-even accuracy.
///
/// Requires `n > 0`, `d > 0`, `bit_len(n) <= 128`, `bit_len(d) <= 159`.
/// Callers handle `n == 0` separately (returning `+0.0`).
fn round_ratio_to_f32_scaled(neg: bool, n: U320, d: U320, scale_exp: i32) -> f32 {
    const P_EXPLICIT: i32 = 23;
    const E_MIN: i32 = -126;
    const E_MAX: i32 = 127;
    const BIAS_MINUS_ONE: i32 = 126;

    debug_assert!(!n.is_zero());
    debug_assert!(!d.is_zero());

    let sign_bit = if neg { 1u32 << 31 } else { 0u32 };

    let bn = n.bit_len() as i32;
    let bd = d.bit_len() as i32;
    let e0 = bn - bd;
    let e_raw = if e0 >= 0 {
        let d_shifted = d
            .checked_shl(e0 as u32)
            .expect("bit_len(d) + e0 == bit_len(n) <= 320");
        if n < d_shifted { e0 - 1 } else { e0 }
    } else {
        let n_shifted = n
            .checked_shl((-e0) as u32)
            .expect("bit_len(n) - e0 == bit_len(d) <= 320");
        if n_shifted < d { e0 - 1 } else { e0 }
    };

    let e = e_raw.saturating_add(scale_exp);
    if e > E_MAX {
        return f32::from_bits(sign_bit | (0xFFu32 << 23));
    }
    if e < E_MIN - P_EXPLICIT - 1 {
        return f32::from_bits(sign_bit);
    }

    let e_eff = e.max(E_MIN);
    let shift = P_EXPLICIT - (e_eff - scale_exp);
    let (num_s, den_s) = if shift >= 0 {
        (
            n.checked_shl(shift as u32)
                .expect("bit_len(n) + shift <= bit_len(d) + 24 <= 183 <= 320"),
            d,
        )
    } else {
        (
            n,
            d.checked_shl((-shift) as u32)
                .expect("bit_len(d) - shift <= bit_len(n) + 1 <= 129 <= 320"),
        )
    };

    let (q, rem) = num_s.div_rem(den_s).expect("den_s > 0");
    debug_assert!(q.0[1] == 0 && q.0[2] == 0 && q.0[3] == 0 && q.0[4] == 0);
    let mut mant = q.0[0] as u32;

    let twice_rem = rem
        .checked_shl(1)
        .expect("bit_len(2 * rem) <= bit_len(den_s) + 1 <= 160 <= 320");
    let round_up = match twice_rem.cmp(&den_s) {
        Ordering::Greater => true,
        Ordering::Equal => (mant & 1) == 1,
        Ordering::Less => false,
    };
    if round_up {
        mant += 1;
    }

    let exp_base = ((e_eff + BIAS_MINUS_ONE) as u32) << 23;
    f32::from_bits(sign_bit | (exp_base + mant))
}

// ---------------------------------------------------------------------------
// RationalTime: canonical reduced 128-bit rational timestamp/duration (seconds).
// ---------------------------------------------------------------------------

/// Exact canonical reduced 128-bit rational time value (in SI seconds).
///
/// # Invariants
/// - `1 <= den <= MAX_DEN` (`den < 2^127`).
/// - `gcd(|num|, den) == 1`.
/// - `num == 0 => den == 1`.
///
/// Structural equality (`PartialEq`, `Eq`), hashing (`Hash`), and canonical
/// formatting (`Display`: `"n"` when `den == 1`, `"n/d"` when `den > 1`) are
/// therefore exact mathematical identity.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct RationalTime {
    num: i128,
    den: u128,
}

impl RationalTime {
    /// Zero seconds (`0/1`).
    pub const ZERO: Self = Self { num: 0, den: 1 };

    /// One second (`1/1`).
    pub const ONE: Self = Self { num: 1, den: 1 };

    /// Maximum admissible canonical denominator (`2^127 - 1`).
    pub const MAX_DEN: u128 = (1u128 << 127) - 1;

    /// Construct an exact integer number of seconds (`num / 1`).
    #[must_use]
    pub const fn from_int(num: i128) -> Self {
        Self { num, den: 1 }
    }

    /// Construct a canonical reduced rational `num / den`.
    ///
    /// Reduces by `gcd(|num|, den)` before checking `den <= MAX_DEN`.
    /// Refuses `den == 0` ([`RationalClockError::ZeroDenominator`]) and
    /// unrepresentable reduced denominators `>= 2^127`
    /// ([`RationalClockError::Overflow`]).
    pub fn new(num: i128, den: u128) -> Result<Self, RationalClockError> {
        if den == 0 {
            return Err(RationalClockError::ZeroDenominator);
        }
        if num == 0 {
            return Ok(Self::ZERO);
        }
        let abs_num = num.unsigned_abs();
        let g = gcd_u128(abs_num, den);
        let red_den = den / g;
        if red_den > Self::MAX_DEN {
            return Err(RationalClockError::Overflow);
        }
        let red_abs = abs_num / g;
        let red_num = if num < 0 {
            if red_abs == (1u128 << 127) {
                i128::MIN
            } else {
                -(red_abs as i128)
            }
        } else {
            red_abs as i128
        };
        Ok(Self {
            num: red_num,
            den: red_den,
        })
    }

    /// Construct the exact step duration `1 / hz` seconds for a positive
    /// integer sampling frequency `hz` (e.g. `48_000` -> `1/48000` s).
    pub fn from_hz(hz: u64) -> Result<Self, RationalClockError> {
        if hz == 0 {
            return Err(RationalClockError::NonPositiveStep);
        }
        Ok(Self {
            num: 1,
            den: u128::from(hz),
        })
    }

    /// Parse a strictly canonical rational string (`"0"`, `"1/48000"`, `"-5/24"`).
    ///
    /// Refuses whitespace, leading `'+'`, leading zeros (`"02/4"`, `"-0"`, `"00"`),
    /// non-reduced fractions (`"2/4"`, `"0/2"`), explicit `"/1"` denominators
    /// (`"3/1"`), zero or negative denominators (`"1/0"`, `"1/-4"`), and
    /// 128-bit range overflow.
    pub fn parse_canonical(s: &str) -> Result<Self, RationalClockError> {
        if s.is_empty() {
            return Err(RationalClockError::InvalidFormat);
        }
        if let Some((num_str, den_str)) = s.split_once('/') {
            if den_str.contains('/') {
                return Err(RationalClockError::InvalidFormat);
            }
            let num = parse_canonical_i128(num_str)?;
            let den = parse_canonical_den(den_str)?;
            if den == 1 || num == 0 || gcd_u128(num.unsigned_abs(), den) != 1 {
                return Err(RationalClockError::NonCanonical);
            }
            Ok(Self { num, den })
        } else {
            let num = parse_canonical_i128(s)?;
            Ok(Self { num, den: 1 })
        }
    }

    /// Canonical numerator.
    #[must_use]
    pub const fn num(self) -> i128 {
        self.num
    }

    /// Canonical denominator (`1 <= den < 2^127`).
    #[must_use]
    pub const fn den(self) -> u128 {
        self.den
    }

    /// True when `self == 0`.
    #[must_use]
    pub const fn is_zero(self) -> bool {
        self.num == 0
    }

    /// True when `self < 0`.
    #[must_use]
    pub const fn is_negative(self) -> bool {
        self.num < 0
    }

    /// True when `self > 0`.
    #[must_use]
    pub const fn is_positive(self) -> bool {
        self.num > 0
    }

    /// True when `self >= 0`.
    #[must_use]
    pub const fn is_non_negative(self) -> bool {
        self.num >= 0
    }

    fn from_u320_signed(neg: bool, num: U320, den: U320) -> Result<Self, RationalClockError> {
        if den.is_zero() {
            return Err(RationalClockError::ZeroDenominator);
        }
        if num.is_zero() {
            return Ok(Self::ZERO);
        }
        let g = U320::gcd(num, den);
        let (red_num, red_den) = if g.is_one() {
            (num, den)
        } else {
            (
                num.div_rem(g).expect("gcd > 0").0,
                den.div_rem(g).expect("gcd > 0").0,
            )
        };
        let Some(den_u128) = red_den.to_u128() else {
            return Err(RationalClockError::Overflow);
        };
        if den_u128 > Self::MAX_DEN {
            return Err(RationalClockError::Overflow);
        }
        let Some(num_i128) = signed_u320_to_i128(neg, red_num) else {
            return Err(RationalClockError::Overflow);
        };
        Ok(Self {
            num: num_i128,
            den: den_u128,
        })
    }

    /// Exact negation (`-self`), refusing `-i128::MIN`.
    pub const fn checked_neg(self) -> Result<Self, RationalClockError> {
        match self.num.checked_neg() {
            Some(neg) => Ok(Self {
                num: neg,
                den: self.den,
            }),
            None => Err(RationalClockError::Overflow),
        }
    }

    /// Exact absolute value (`|self|`), refusing `|i128::MIN|`.
    pub const fn checked_abs(self) -> Result<Self, RationalClockError> {
        if self.num < 0 {
            self.checked_neg()
        } else {
            Ok(self)
        }
    }

    /// Exact addition `self + rhs` reduced in 320-bit arithmetic before
    /// checking canonical 128-bit bounds.
    pub fn checked_add(self, rhs: Self) -> Result<Self, RationalClockError> {
        self.add_with_rhs_sign(rhs, rhs.is_negative())
    }

    /// Exact subtraction `self - rhs` reduced in 320-bit arithmetic before
    /// checking canonical 128-bit bounds (handles `i128::MIN - i128::MIN == 0`
    /// without spurious intermediate overflow).
    pub fn checked_sub(self, rhs: Self) -> Result<Self, RationalClockError> {
        self.add_with_rhs_sign(rhs, !rhs.is_negative())
    }

    fn add_with_rhs_sign(self, rhs: Self, rhs_neg: bool) -> Result<Self, RationalClockError> {
        if rhs.is_zero() {
            return Ok(self);
        }
        if self.is_zero() {
            return Self::from_u320_signed(
                rhs_neg,
                U320::from_u128(rhs.num.unsigned_abs()),
                U320::from_u128(rhs.den),
            );
        }
        let g = gcd_u128(self.den, rhs.den);
        let da_red = self.den / g;
        let db_red = rhs.den / g;
        let lcm_d = U320::from_u128(da_red)
            .checked_mul(U320::from_u128(rhs.den))
            .expect("lcm(den_a, den_b) < 2^254 < 2^320");
        let term_a = U320::from_u128(self.num.unsigned_abs())
            .checked_mul(U320::from_u128(db_red))
            .expect("|num_a| * db_red < 2^254 < 2^320");
        let term_b = U320::from_u128(rhs.num.unsigned_abs())
            .checked_mul(U320::from_u128(da_red))
            .expect("|num_b| * da_red < 2^254 < 2^320");

        let lhs_neg = self.is_negative();
        let (neg, mag) = if lhs_neg == rhs_neg {
            (
                lhs_neg,
                term_a.checked_add(term_b).expect("sum < 2^255 < 2^320"),
            )
        } else if term_a >= term_b {
            (lhs_neg, term_a.checked_sub(term_b).expect("term_a >= term_b"))
        } else {
            (rhs_neg, term_b.checked_sub(term_a).expect("term_b > term_a"))
        };
        Self::from_u320_signed(neg, mag, lcm_d)
    }

    /// Exact multiplication `self * rhs`.
    pub fn checked_mul(self, rhs: Self) -> Result<Self, RationalClockError> {
        if self.is_zero() || rhs.is_zero() {
            return Ok(Self::ZERO);
        }
        let neg = self.is_negative() ^ rhs.is_negative();
        let num = U320::from_u128(self.num.unsigned_abs())
            .checked_mul(U320::from_u128(rhs.num.unsigned_abs()))
            .expect("|num_a| * |num_b| <= 2^254 < 2^320");
        let den = U320::from_u128(self.den)
            .checked_mul(U320::from_u128(rhs.den))
            .expect("den_a * den_b < 2^254 < 2^320");
        Self::from_u320_signed(neg, num, den)
    }

    /// Exact division `self / rhs`, refusing `rhs == 0`.
    pub fn checked_div(self, rhs: Self) -> Result<Self, RationalClockError> {
        if rhs.is_zero() {
            return Err(RationalClockError::DivisionByZero);
        }
        if self.is_zero() {
            return Ok(Self::ZERO);
        }
        let neg = self.is_negative() ^ rhs.is_negative();
        let num = U320::from_u128(self.num.unsigned_abs())
            .checked_mul(U320::from_u128(rhs.den))
            .expect("|num_a| * den_b < 2^254 < 2^320");
        let den = U320::from_u128(self.den)
            .checked_mul(U320::from_u128(rhs.num.unsigned_abs()))
            .expect("den_a * |num_b| < 2^254 < 2^320");
        Self::from_u320_signed(neg, num, den)
    }

    /// Exact integer multiplication `self * k`.
    pub fn checked_mul_u64(self, k: u64) -> Result<Self, RationalClockError> {
        if self.is_zero() || k == 0 {
            return Ok(Self::ZERO);
        }
        let num = U320::from_u128(self.num.unsigned_abs())
            .checked_mul(U320::from_u64(k))
            .expect("|num| * k < 2^191 < 2^320");
        Self::from_u320_signed(self.is_negative(), num, U320::from_u128(self.den))
    }

    /// Exact integer subdivision `self / subdivisions` (`subdivisions >= 1`).
    pub fn divided_by(self, subdivisions: u32) -> Result<Self, RationalClockError> {
        if subdivisions == 0 {
            return Err(RationalClockError::ZeroSubdivisions);
        }
        if self.is_zero() {
            return Ok(Self::ZERO);
        }
        let den = U320::from_u128(self.den)
            .checked_mul(U320::from_u64(u64::from(subdivisions)))
            .expect("den * subdivisions < 2^159 < 2^320");
        Self::from_u320_signed(
            self.is_negative(),
            U320::from_u128(self.num.unsigned_abs()),
            den,
        )
    }

    /// Compute exact `self + ticks * dt` in a single 320-bit rational operation.
    ///
    /// Intermediate numerator magnitude is strictly bounded by
    /// `2^254 + (2^64 - 1) * 2^127 * (2^127 - 1) < 2^319 < 2^320`, so no
    /// intermediate `U320` overflow is possible before GCD reduction.
    pub fn advance_ticks(self, dt: Self, ticks: u64) -> Result<Self, RationalClockError> {
        if ticks == 0 || dt.is_zero() {
            return Ok(self);
        }
        if self.is_zero() {
            return dt.checked_mul_u64(ticks);
        }
        let g = gcd_u128(self.den, dt.den);
        let da_red = self.den / g;
        let db_red = dt.den / g;
        let lcm_d = U320::from_u128(da_red)
            .checked_mul(U320::from_u128(dt.den))
            .expect("lcm(den_a, den_b) < 2^254 < 2^320");
        let term_a = U320::from_u128(self.num.unsigned_abs())
            .checked_mul(U320::from_u128(db_red))
            .expect("|num_a| * db_red < 2^254 < 2^320");
        let term_b = U320::from_u128(dt.num.unsigned_abs())
            .checked_mul(U320::from_u128(da_red))
            .expect("|num_b| * da_red < 2^254 < 2^320")
            .checked_mul(U320::from_u64(ticks))
            .expect("|num_b| * da_red * ticks < 2^318 < 2^320");

        let lhs_neg = self.is_negative();
        let rhs_neg = dt.is_negative();
        let (neg, mag) = if lhs_neg == rhs_neg {
            (
                lhs_neg,
                term_a
                    .checked_add(term_b)
                    .expect("term_a + term_b < 2^319 < 2^320"),
            )
        } else if term_a >= term_b {
            (lhs_neg, term_a.checked_sub(term_b).expect("term_a >= term_b"))
        } else {
            (rhs_neg, term_b.checked_sub(term_a).expect("term_b > term_a"))
        };
        Self::from_u320_signed(neg, mag, lcm_d)
    }

    /// Exact least common multiple of two positive rational step sizes:
    /// `lcm(p1/q1, p2/q2) = lcm(p1, p2) / gcd(q1, q2)`.
    ///
    /// Returns the smallest positive duration that is an exact integer multiple
    /// of both `self` and `other` (the multi-rate rendezvous period).
    pub fn lcm_step(self, other: Self) -> Result<Self, RationalClockError> {
        if !self.is_positive() || !other.is_positive() {
            return Err(RationalClockError::NonPositiveStep);
        }
        let p1 = self.num as u128;
        let p2 = other.num as u128;
        let gp = gcd_u128(p1, p2);
        let lcm_p = U320::from_u128(p1 / gp)
            .checked_mul(U320::from_u128(p2))
            .expect("lcm(p1, p2) < 2^254 < 2^320");
        let gq = gcd_u128(self.den, other.den);
        Self::from_u320_signed(false, lcm_p, U320::from_u128(gq))
    }

    /// Exact greatest common divisor of two positive rational step sizes:
    /// `gcd(p1/q1, p2/q2) = gcd(p1, p2) / lcm(q1, q2)`.
    ///
    /// Returns the largest positive rational step that evenly divides both
    /// `self` and `other` (the finest common multi-rate grid step).
    pub fn gcd_step(self, other: Self) -> Result<Self, RationalClockError> {
        if !self.is_positive() || !other.is_positive() {
            return Err(RationalClockError::NonPositiveStep);
        }
        let gp = gcd_u128(self.num as u128, other.num as u128);
        let gq = gcd_u128(self.den, other.den);
        let lcm_q = U320::from_u128(self.den / gq)
            .checked_mul(U320::from_u128(other.den))
            .expect("lcm(q1, q2) < 2^254 < 2^320");
        Self::from_u320_signed(false, U320::from_u128(gp), lcm_q)
    }

    /// Exact least common multiple across a non-empty slice of positive steps.
    pub fn lcm_steps(steps: &[Self]) -> Result<Self, RationalClockError> {
        let Some((&first, rest)) = steps.split_first() else {
            return Err(RationalClockError::EmptyRates);
        };
        if !first.is_positive() {
            return Err(RationalClockError::NonPositiveStep);
        }
        let mut acc = first;
        for &step in rest {
            acc = acc.lcm_step(step)?;
        }
        Ok(acc)
    }

    /// Exact greatest common divisor across a non-empty slice of positive steps.
    pub fn gcd_steps(steps: &[Self]) -> Result<Self, RationalClockError> {
        let Some((&first, rest)) = steps.split_first() else {
            return Err(RationalClockError::EmptyRates);
        };
        if !first.is_positive() {
            return Err(RationalClockError::NonPositiveStep);
        }
        let mut acc = first;
        for &step in rest {
            acc = acc.gcd_step(step)?;
        }
        Ok(acc)
    }

    /// Return the exact integer tick count `k` such that `k * step == self`.
    ///
    /// Refuses non-positive `step`, negative `self`, non-integer ratios, or
    /// quotients exceeding `u64::MAX`.
    pub fn exact_ticks_of(self, step: Self) -> Result<u64, RationalClockError> {
        if !step.is_positive() {
            return Err(RationalClockError::NonPositiveStep);
        }
        if self.is_negative() {
            return Err(RationalClockError::NotExactIntegerMultiple);
        }
        if self.is_zero() {
            return Ok(0);
        }
        let num = U320::from_u128(self.num as u128)
            .checked_mul(U320::from_u128(step.den))
            .expect("num_a * den_b < 2^254 < 2^320");
        let den = U320::from_u128(self.den)
            .checked_mul(U320::from_u128(step.num as u128))
            .expect("den_a * num_b < 2^254 < 2^320");
        let (q, rem) = num.div_rem(den).expect("den > 0");
        if !rem.is_zero() {
            return Err(RationalClockError::NotExactIntegerMultiple);
        }
        if (q.0[1] | q.0[2] | q.0[3] | q.0[4]) != 0 {
            return Err(RationalClockError::Overflow);
        }
        Ok(q.0[0])
    }

    /// Convert `self / subdivisions` to `f64` with **0-ULP** IEEE-754
    /// round-to-nearest-ties-to-even accuracy and zero heap allocations.
    ///
    /// - Refuses `subdivisions == 0` ([`RationalClockError::ZeroSubdivisions`]).
    /// - Returns exact `+0.0` (`0x0000_0000_0000_0000`) when `self.num == 0`.
    /// - Never overflows to infinity (since `|self / subdivisions| <= 2^127 << f64::MAX`).
    /// - Never double-rounds on `>53`-bit numerators or denominators.
    pub fn to_f64_subdivided(self, subdivisions: u32) -> Result<f64, RationalClockError> {
        if subdivisions == 0 {
            return Err(RationalClockError::ZeroSubdivisions);
        }
        if self.num == 0 {
            return Ok(0.0);
        }
        let n = U320::from_u128(self.num.unsigned_abs());
        let d = U320::from_u128(self.den)
            .checked_mul(U320::from_u64(u64::from(subdivisions)))
            .expect("den * subdivisions < 2^159 < 2^320");
        Ok(round_ratio_to_f64_scaled(self.num < 0, n, d, 0))
    }

    /// Convert `self / subdivisions` to `f32` with **0-ULP** IEEE-754
    /// round-to-nearest-ties-to-even accuracy and zero heap allocations.
    ///
    /// - Refuses `subdivisions == 0` ([`RationalClockError::ZeroSubdivisions`]).
    /// - Returns exact `+0.0_f32` (`0x0000_0000`) when `self.num == 0`.
    /// - Never overflows to infinity (even `i128::MIN = -2^127` is exact
    ///   `-2^127_f32` with biased exponent `254`).
    /// - Preserves IEEE-754 signed zero on nonzero subnormal underflow
    ///   (e.g., `-1 / (2^126 * 2^30)` rounds to `-0.0_f32`, `0x8000_0000`).
    pub fn to_f32_subdivided(self, subdivisions: u32) -> Result<f32, RationalClockError> {
        if subdivisions == 0 {
            return Err(RationalClockError::ZeroSubdivisions);
        }
        if self.num == 0 {
            return Ok(0.0);
        }
        let n = U320::from_u128(self.num.unsigned_abs());
        let d = U320::from_u128(self.den)
            .checked_mul(U320::from_u64(u64::from(subdivisions)))
            .expect("den * subdivisions < 2^159 < 2^320");
        Ok(round_ratio_to_f32_scaled(self.num < 0, n, d, 0))
    }

    /// Convert `self` to `f64` with 0-ULP IEEE-754 round-to-nearest-even accuracy.
    #[must_use]
    pub fn to_f64(self) -> f64 {
        self.to_f64_subdivided(1).expect("subdivisions == 1")
    }

    /// Convert `self` to `f32` with 0-ULP IEEE-754 round-to-nearest-even accuracy.
    #[must_use]
    pub fn to_f32(self) -> f32 {
        self.to_f32_subdivided(1).expect("subdivisions == 1")
    }

    /// Convert `self` to a dimensioned SI [`fs_qty::Time`] (`Qty<0, 0, 1, 0, 0, 0>`)
    /// using 0-ULP IEEE-754 round-to-nearest-even `f64` conversion.
    #[must_use]
    pub fn to_qty_time(self) -> fs_qty::Time {
        fs_qty::Time::new(self.to_f64())
    }

    /// Convert `self / subdivisions` to a dimensioned SI [`fs_qty::Time`] using
    /// 0-ULP IEEE-754 round-to-nearest-even `f64` conversion.
    pub fn to_qty_time_subdivided(
        self,
        subdivisions: u32,
    ) -> Result<fs_qty::Time, RationalClockError> {
        Ok(fs_qty::Time::new(self.to_f64_subdivided(subdivisions)?))
    }
}

impl Default for RationalTime {
    fn default() -> Self {
        Self::ZERO
    }
}

impl From<i128> for RationalTime {
    fn from(num: i128) -> Self {
        Self::from_int(num)
    }
}

impl From<RationalTime> for fs_qty::Time {
    fn from(value: RationalTime) -> Self {
        value.to_qty_time()
    }
}

impl Ord for RationalTime {
    fn cmp(&self, other: &Self) -> Ordering {
        let lhs_sign = self.num.cmp(&0);
        let rhs_sign = other.num.cmp(&0);
        match lhs_sign.cmp(&rhs_sign) {
            Ordering::Equal => {}
            ord => return ord,
        }
        if self.num == 0 {
            return Ordering::Equal;
        }
        let lhs = U320::from_u128(self.num.unsigned_abs())
            .checked_mul(U320::from_u128(other.den))
            .expect("|num_a| * den_b < 2^254 < 2^320");
        let rhs = U320::from_u128(other.num.unsigned_abs())
            .checked_mul(U320::from_u128(self.den))
            .expect("|num_b| * den_a < 2^254 < 2^320");
        if self.num > 0 {
            lhs.cmp(&rhs)
        } else {
            rhs.cmp(&lhs)
        }
    }
}

impl PartialOrd for RationalTime {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl fmt::Display for RationalTime {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.den == 1 {
            write!(f, "{}", self.num)
        } else {
            write!(f, "{}/{}", self.num, self.den)
        }
    }
}

impl fmt::Debug for RationalTime {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "RationalTime({self})")
    }
}

impl FromStr for RationalTime {
    type Err = RationalClockError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::parse_canonical(s)
    }
}

fn parse_canonical_i128(s: &str) -> Result<i128, RationalClockError> {
    if s.is_empty() {
        return Err(RationalClockError::InvalidFormat);
    }
    let (neg, digits) = if let Some(rest) = s.strip_prefix('-') {
        (true, rest)
    } else {
        (false, s)
    };
    if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return Err(RationalClockError::InvalidFormat);
    }
    if digits.as_bytes()[0] == b'0' {
        if neg || digits.len() > 1 {
            return Err(RationalClockError::NonCanonical);
        }
        return Ok(0);
    }
    let mut acc = 0u128;
    for b in digits.bytes() {
        let digit = u128::from(b - b'0');
        acc = acc
            .checked_mul(10)
            .and_then(|v| v.checked_add(digit))
            .ok_or(RationalClockError::Overflow)?;
    }
    if neg {
        if acc == (1u128 << 127) {
            Ok(i128::MIN)
        } else if acc < (1u128 << 127) {
            Ok(-(acc as i128))
        } else {
            Err(RationalClockError::Overflow)
        }
    } else if acc <= i128::MAX as u128 {
        Ok(acc as i128)
    } else {
        Err(RationalClockError::Overflow)
    }
}

fn parse_canonical_den(s: &str) -> Result<u128, RationalClockError> {
    if s.is_empty() || !s.bytes().all(|b| b.is_ascii_digit()) {
        return Err(RationalClockError::InvalidFormat);
    }
    if s == "0" {
        return Err(RationalClockError::ZeroDenominator);
    }
    if s.as_bytes()[0] == b'0' {
        return Err(RationalClockError::NonCanonical);
    }
    let mut acc = 0u128;
    for b in s.bytes() {
        let digit = u128::from(b - b'0');
        acc = acc
            .checked_mul(10)
            .and_then(|v| v.checked_add(digit))
            .ok_or(RationalClockError::Overflow)?;
    }
    if acc > RationalTime::MAX_DEN {
        return Err(RationalClockError::Overflow);
    }
    Ok(acc)
}

// ---------------------------------------------------------------------------
// Piecewise-constant rational clock (ClockSpan, ClockTick, RationalClock).
// ---------------------------------------------------------------------------

/// A constant-rate segment of a [`RationalClock`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ClockSpan {
    /// Number of ticks in this span (must be `>= 1`).
    pub ticks: u64,
    /// Constant rational step size per tick in seconds (must be `>= 0`).
    pub dt: RationalTime,
}

impl ClockSpan {
    /// Construct a validated clock span (`ticks >= 1`, `dt >= 0`).
    pub fn new(ticks: u64, dt: RationalTime) -> Result<Self, RationalClockError> {
        if ticks == 0 {
            return Err(RationalClockError::ZeroTicks);
        }
        if dt.is_negative() {
            return Err(RationalClockError::NegativeStep);
        }
        Ok(Self { ticks, dt })
    }
}

/// Exact clock state returned by [`RationalClock::at`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ClockTick {
    /// Global tick index `k` (`0..=total_ticks`).
    pub tick: u64,
    /// Exact rational time at tick `k`.
    pub time: RationalTime,
    /// Outgoing rational step size `dt` from tick `k` to `k + 1`
    /// (`RationalTime::ZERO` at the terminal tick `k == total_ticks`).
    pub dt: RationalTime,
}

impl ClockTick {
    /// Exact 0-ULP `f64` conversion of [`Self::time`].
    #[must_use]
    pub fn time_f64(self) -> f64 {
        self.time.to_f64()
    }

    /// Exact 0-ULP `f32` conversion of [`Self::time`].
    #[must_use]
    pub fn time_f32(self) -> f32 {
        self.time.to_f32()
    }

    /// Exact 0-ULP `f64` conversion of [`Self::dt`].
    #[must_use]
    pub fn dt_f64(self) -> f64 {
        self.dt.to_f64()
    }

    /// Exact 0-ULP `f64` conversion of `self.dt / subdivisions`.
    pub fn dt_f64_subdivided(self, subdivisions: u32) -> Result<f64, RationalClockError> {
        self.dt.to_f64_subdivided(subdivisions)
    }

    /// Exact 0-ULP `f32` conversion of `self.dt / subdivisions`.
    pub fn dt_f32_subdivided(self, subdivisions: u32) -> Result<f32, RationalClockError> {
        self.dt.to_f32_subdivided(subdivisions)
    }

    /// Dimensioned SI [`fs_qty::Time`] for [`Self::time`].
    #[must_use]
    pub fn time_qty(self) -> fs_qty::Time {
        self.time.to_qty_time()
    }

    /// Dimensioned SI [`fs_qty::Time`] for [`Self::dt`].
    #[must_use]
    pub fn dt_qty(self) -> fs_qty::Time {
        self.dt.to_qty_time()
    }

    /// Dimensioned SI [`fs_qty::Time`] for `self.dt / subdivisions`.
    pub fn dt_qty_subdivided(self, subdivisions: u32) -> Result<fs_qty::Time, RationalClockError> {
        self.dt.to_qty_time_subdivided(subdivisions)
    }

    /// Exact rational time at substep `sub_index / subdivisions` within this tick:
    /// `self.time + (sub_index / subdivisions) * self.dt`.
    pub fn subtick_time(
        self,
        sub_index: u32,
        subdivisions: u32,
    ) -> Result<RationalTime, RationalClockError> {
        if subdivisions == 0 {
            return Err(RationalClockError::ZeroSubdivisions);
        }
        if sub_index == 0 || self.dt.is_zero() {
            return Ok(self.time);
        }
        let step_ratio = RationalTime::new(i128::from(sub_index), u128::from(subdivisions))?;
        let offset = self.dt.checked_mul(step_ratio)?;
        self.time.checked_add(offset)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct InternalSpan {
    start_tick: u64,
    end_tick: u64,
    start_time: RationalTime,
    dt: RationalTime,
}

/// Exact interior-overflow admission pre-check for a span `[start, start + ticks * dt]`
/// with `ticks >= 2` and `dt >= 0`.
///
/// On the common denominator `L = lcm(start.den, dt.den)`, every tick `k` has
/// unreduced numerator `N(k) = A + k * B` which is linear and monotonically
/// non-decreasing in `k`. Verifying `L <= MAX_DEN` and that both `N(1)` and
/// `N(ticks - 1)` lie within `i128` proves every interior tick `1 <= k < ticks`
/// is representable without overflow after reduction.
fn check_interior(
    start: RationalTime,
    dt: RationalTime,
    ticks: u64,
) -> Result<(), RationalClockError> {
    if ticks < 2 || dt.is_zero() {
        return Ok(());
    }
    let g = gcd_u128(start.den, dt.den);
    let start_den_red = start.den / g;
    let dt_den_red = dt.den / g;

    let lcm_den = U320::from_u128(start_den_red)
        .checked_mul(U320::from_u128(dt.den))
        .expect("lcm(start.den, dt.den) < 2^254 < 2^320");
    let Some(lcm_u128) = lcm_den.to_u128() else {
        return Err(RationalClockError::InteriorOverflow);
    };
    if lcm_u128 > RationalTime::MAX_DEN {
        return Err(RationalClockError::InteriorOverflow);
    }

    let a_neg = start.is_negative();
    let a_mag = U320::from_u128(start.num.unsigned_abs())
        .checked_mul(U320::from_u128(dt_den_red))
        .expect("|start.num| * dt_den_red < 2^254 < 2^320");
    let b_unit = U320::from_u128(dt.num.unsigned_abs())
        .checked_mul(U320::from_u128(start_den_red))
        .expect("dt.num * start_den_red < 2^254 < 2^320");

    let check_k = |k: u64| -> bool {
        let b_mag = b_unit
            .checked_mul(U320::from_u64(k))
            .expect("b_unit * k < 2^318 < 2^320");
        let (res_neg, res_mag) = if a_neg {
            if b_mag >= a_mag {
                (false, b_mag.checked_sub(a_mag).expect("b_mag >= a_mag"))
            } else {
                (true, a_mag.checked_sub(b_mag).expect("a_mag > b_mag"))
            }
        } else {
            (false, a_mag.checked_add(b_mag).expect("sum < 2^319 < 2^320"))
        };
        signed_u320_to_i128(res_neg, res_mag).is_some()
    };

    if !check_k(1) {
        return Err(RationalClockError::InteriorOverflow);
    }
    let last_interior = ticks - 1;
    if last_interior > 1 && !check_k(last_interior) {
        return Err(RationalClockError::InteriorOverflow);
    }
    Ok(())
}

/// Piecewise-constant exact rational tick clock.
///
/// Adjacent spans with identical `dt` coalesce automatically. Every span passes
/// exact endpoint and interior overflow pre-checks at admission time so
/// [`Self::at`] is guaranteed to succeed for all `k in 0..=total_ticks` in
/// `O(log(spans))` time with zero heap allocations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RationalClock {
    start_time: RationalTime,
    end_time: RationalTime,
    total_ticks: u64,
    spans: Vec<InternalSpan>,
}

impl RationalClock {
    /// Construct a zero-tick clock anchored at `t0`.
    #[must_use]
    pub const fn at_instant(t0: RationalTime) -> Self {
        Self {
            start_time: t0,
            end_time: t0,
            total_ticks: 0,
            spans: Vec::new(),
        }
    }

    /// Construct a piecewise-constant rational clock starting at `t0` from a
    /// slice of [`ClockSpan`] segments.
    ///
    /// Consecutive spans with equal `dt` are coalesced before interior overflow
    /// pre-checking so splitting a constant-rate span never changes admission
    /// or tick values.
    pub fn new(t0: RationalTime, spans: &[ClockSpan]) -> Result<Self, RationalClockError> {
        let mut coalesced: Vec<ClockSpan> = Vec::with_capacity(spans.len());
        let mut total_ticks = 0u64;
        for &span in spans {
            let valid = ClockSpan::new(span.ticks, span.dt)?;
            total_ticks = total_ticks
                .checked_add(valid.ticks)
                .ok_or(RationalClockError::TickCountOverflow)?;
            if let Some(last) = coalesced.last_mut()
                && last.dt == valid.dt
            {
                last.ticks = last
                    .ticks
                    .checked_add(valid.ticks)
                    .ok_or(RationalClockError::TickCountOverflow)?;
            } else {
                coalesced.push(valid);
            }
        }

        let mut clock = Self::at_instant(t0);
        clock.spans.reserve(coalesced.len());
        for span in coalesced {
            clock.push_span(span)?;
        }
        debug_assert_eq!(clock.total_ticks, total_ticks);
        Ok(clock)
    }

    /// Construct a single-span uniform clock with `ticks` steps of size `dt`
    /// starting at `t0`.
    pub fn uniform(
        t0: RationalTime,
        dt: RationalTime,
        ticks: u64,
    ) -> Result<Self, RationalClockError> {
        Self::new(t0, &[ClockSpan { ticks, dt }])
    }

    /// Append a span atomically (coalescing with the last span if `dt` matches).
    ///
    /// On error the clock is left completely unchanged.
    pub fn push_span(&mut self, span: ClockSpan) -> Result<(), RationalClockError> {
        let valid = ClockSpan::new(span.ticks, span.dt)?;
        let new_total = self
            .total_ticks
            .checked_add(valid.ticks)
            .ok_or(RationalClockError::TickCountOverflow)?;

        if let Some(last) = self.spans.last()
            && last.dt == valid.dt
        {
            let prev_ticks = last.end_tick - last.start_tick;
            let merged_ticks = prev_ticks
                .checked_add(valid.ticks)
                .ok_or(RationalClockError::TickCountOverflow)?;
            let new_end = last.start_time.advance_ticks(last.dt, merged_ticks)?;
            check_interior(last.start_time, last.dt, merged_ticks)?;
            if let Some(last_mut) = self.spans.last_mut() {
                last_mut.end_tick = new_total;
            }
            self.total_ticks = new_total;
            self.end_time = new_end;
            return Ok(());
        }

        let new_end = self.end_time.advance_ticks(valid.dt, valid.ticks)?;
        check_interior(self.end_time, valid.dt, valid.ticks)?;
        self.spans.push(InternalSpan {
            start_tick: self.total_ticks,
            end_tick: new_total,
            start_time: self.end_time,
            dt: valid.dt,
        });
        self.total_ticks = new_total;
        self.end_time = new_end;
        Ok(())
    }

    /// Initial timestamp `t0` at tick `0`.
    #[must_use]
    pub const fn start_time(&self) -> RationalTime {
        self.start_time
    }

    /// Terminal timestamp at tick [`Self::total_ticks`].
    #[must_use]
    pub const fn end_time(&self) -> RationalTime {
        self.end_time
    }

    /// Total number of ticks across all spans.
    #[must_use]
    pub const fn total_ticks(&self) -> u64 {
        self.total_ticks
    }

    /// Number of coalesced spans stored internally.
    #[must_use]
    pub fn span_count(&self) -> usize {
        self.spans.len()
    }

    /// Inspect coalesced span `index`.
    #[must_use]
    pub fn span(&self, index: usize) -> Option<ClockSpan> {
        self.spans.get(index).map(|s| ClockSpan {
            ticks: s.end_tick - s.start_tick,
            dt: s.dt,
        })
    }

    /// Iterate over the coalesced [`ClockSpan`] entries in chronological order.
    pub fn spans(&self) -> impl Iterator<Item = ClockSpan> + '_ {
        self.spans.iter().map(|s| ClockSpan {
            ticks: s.end_tick - s.start_tick,
            dt: s.dt,
        })
    }

    /// Query the exact [`ClockTick`] at global tick index `k in 0..=total_ticks`.
    ///
    /// Runs in `O(log(span_count))` time with **zero heap allocations**.
    /// For `0 <= k < total_ticks`, `tick.dt` is the active outgoing step size
    /// satisfying `at(k).time + at(k).dt == at(k + 1).time`. For `k == total_ticks`,
    /// `tick.time == end_time()` and `tick.dt == RationalTime::ZERO`.
    pub fn at(&self, k: u64) -> Result<ClockTick, RationalClockError> {
        if k > self.total_ticks {
            return Err(RationalClockError::TickOutOfRange {
                tick: k,
                total_ticks: self.total_ticks,
            });
        }
        if k == self.total_ticks {
            return Ok(ClockTick {
                tick: k,
                time: self.end_time,
                dt: RationalTime::ZERO,
            });
        }
        let idx = self.spans.partition_point(|s| s.end_tick <= k);
        let span = &self.spans[idx];
        let offset = k - span.start_tick;
        let time = span.start_time.advance_ticks(span.dt, offset)?;
        Ok(ClockTick {
            tick: k,
            time,
            dt: span.dt,
        })
    }

    /// Query exact rational time at tick `k`.
    pub fn time_at(&self, k: u64) -> Result<RationalTime, RationalClockError> {
        Ok(self.at(k)?.time)
    }

    /// Query 0-ULP `f64` timestamp at tick `k`.
    pub fn time_f64_at(&self, k: u64) -> Result<f64, RationalClockError> {
        Ok(self.at(k)?.time.to_f64())
    }

    /// Query dimensioned SI [`fs_qty::Time`] timestamp at tick `k`.
    pub fn time_qty_at(&self, k: u64) -> Result<fs_qty::Time, RationalClockError> {
        Ok(self.at(k)?.time.to_qty_time())
    }
}

// ---------------------------------------------------------------------------
// Multi-rate rational alignment helper.
// ---------------------------------------------------------------------------

/// Exact multi-rate rational alignment across a set of positive step sizes.
///
/// For example, given 48 kHz audio (`1/48000` s), 60 Hz video (`1/60` s), and
/// 1000 Hz control (`1/1000` s):
/// - `rendezvous_period == 1/20` s (50 ms)
/// - `base_step == Some(1/48000)` s
/// - `ticks_per_rendezvous == [2400, 3, 50]`
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MultirateAlignment {
    /// Smallest positive duration that is an exact integer multiple of every
    /// rate group's step (`lcm_steps`).
    pub rendezvous_period: RationalTime,
    /// Largest positive step size that evenly divides every rate group's step
    /// (`gcd_steps`), when representable within `den < 2^127`.
    pub base_step: Option<RationalTime>,
    /// Exact integer tick count per rendezvous period for each input rate.
    pub ticks_per_rendezvous: Vec<u64>,
}

impl MultirateAlignment {
    /// Compute the exact rational rendezvous alignment for a non-empty slice of
    /// strictly positive step sizes.
    pub fn from_steps(steps: &[RationalTime]) -> Result<Self, RationalClockError> {
        let rendezvous_period = RationalTime::lcm_steps(steps)?;
        let base_step = RationalTime::gcd_steps(steps).ok();
        let mut ticks_per_rendezvous = Vec::with_capacity(steps.len());
        for &step in steps {
            ticks_per_rendezvous.push(rendezvous_period.exact_ticks_of(step)?);
        }
        Ok(Self {
            rendezvous_period,
            base_step,
            ticks_per_rendezvous,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic xorshift64* PRNG for internal property tests.
    struct Rng(u64);

    impl Rng {
        fn next_u64(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x >> 12;
            x ^= x << 25;
            x ^= x >> 27;
            self.0 = x;
            x.wrapping_mul(0x2545_F491_4F6C_DD1D)
        }

        fn next_u128(&mut self) -> u128 {
            u128::from(self.next_u64()) | (u128::from(self.next_u64()) << 64)
        }

        fn next_u320(&mut self, max_limbs: usize) -> U320 {
            let mut limbs = [0u64; 5];
            for limb in limbs.iter_mut().take(max_limbs.min(5)) {
                *limb = self.next_u64();
            }
            U320(limbs)
        }
    }

    #[test]
    fn u320_matches_u128_and_algebraic_identities() {
        let mut rng = Rng(0x9E37_79B9_7F4A_7C15);

        // Edge constants.
        assert_eq!(U320::ZERO.leading_zeros(), 320);
        assert_eq!(U320::ZERO.trailing_zeros(), 320);
        assert_eq!(U320::ZERO.bit_len(), 0);
        assert_eq!(U320::ONE.leading_zeros(), 319);
        assert_eq!(U320::ONE.trailing_zeros(), 0);
        assert_eq!(U320::ONE.bit_len(), 1);
        assert_eq!(U320::MAX.leading_zeros(), 0);
        assert_eq!(U320::MAX.trailing_zeros(), 0);
        assert_eq!(U320::MAX.bit_len(), 320);
        assert_eq!(U320::MAX.checked_add(U320::ONE), None);
        assert_eq!(U320::ZERO.checked_sub(U320::ONE), None);
        assert_eq!(U320::MAX.checked_sub(U320::MAX), Some(U320::ZERO));
        assert_eq!(U320::ONE.div_rem(U320::ZERO), None);
        assert_eq!(
            U320::MAX.div_rem(U320::MAX),
            Some((U320::ONE, U320::ZERO))
        );
        assert_eq!(
            U320::MAX.div_rem(U320::ONE),
            Some((U320::MAX, U320::ZERO))
        );

        // Exact decimal formatting of 0, u64::MAX, u128::MAX, and 2^320 - 1.
        assert_eq!(U320::ZERO.to_string(), "0");
        assert_eq!(U320::from_u64(u64::MAX).to_string(), u64::MAX.to_string());
        assert_eq!(
            U320::from_u128(u128::MAX).to_string(),
            u128::MAX.to_string()
        );
        assert_eq!(
            U320::MAX.to_string(),
            "2135987035920910082395021706169552114602704522356652769947041607822219725780640550022962086936575"
        );

        // Cross-check against native u128 arithmetic.
        for _ in 0..500 {
            let a = rng.next_u128();
            let b = rng.next_u128();
            let ua = U320::from_u128(a);
            let ub = U320::from_u128(b);

            assert_eq!(ua.to_u128(), Some(a));
            assert_eq!(ua.cmp(&ub), a.cmp(&b));
            assert_eq!(ua.leading_zeros(), a.leading_zeros() + 192);
            if a != 0 {
                assert_eq!(ua.trailing_zeros(), a.trailing_zeros());
            }

            if let Some(sum) = a.checked_add(b) {
                assert_eq!(ua.checked_add(ub).and_then(U320::to_u128), Some(sum));
            }
            assert_eq!(
                ua.checked_sub(ub).and_then(U320::to_u128),
                a.checked_sub(b)
            );
            if let Some(prod) = a.checked_mul(b) {
                assert_eq!(ua.checked_mul(ub).and_then(U320::to_u128), Some(prod));
            }
            if b != 0 {
                let (q, r) = ua.div_rem(ub).expect("b != 0");
                assert_eq!(q.to_u128(), Some(a / b));
                assert_eq!(r.to_u128(), Some(a % b));
            }
            let g = U320::gcd(ua, ub);
            assert_eq!(g.to_u128(), Some(gcd_u128(a, b)));
        }

        // Full-width U320 division & GCD algebraic identities across 1..=5 limbs.
        for limbs_a in 1..=5 {
            for limbs_b in 1..=5 {
                for _ in 0..40 {
                    let a = rng.next_u320(limbs_a);
                    let b = rng.next_u320(limbs_b);
                    if !b.is_zero() {
                        let (q, r) = a.div_rem(b).expect("b != 0");
                        assert!(r < b, "remainder must be strictly smaller than divisor");
                        let qb = q.checked_mul(b).expect("q * b <= a < 2^320");
                        assert_eq!(qb.checked_add(r), Some(a), "a == q * b + r");
                    }
                    let g = U320::gcd(a, b);
                    if a.is_zero() && b.is_zero() {
                        assert!(g.is_zero());
                    } else {
                        assert!(!g.is_zero());
                        let (qa, ra) = a.div_rem(g).expect("g > 0");
                        let (qb, rb) = b.div_rem(g).expect("g > 0");
                        assert!(ra.is_zero() && rb.is_zero(), "g must divide both a and b");
                        assert_eq!(
                            U320::gcd(qa, qb),
                            U320::ONE,
                            "a/g and b/g must be coprime"
                        );
                    }
                }
            }
        }

        // Shift round-trip and overflow detection across all bit positions 0..=319.
        for s in 0..=319u32 {
            let p = U320::ONE.checked_shl(s).expect("1 << s fits in U320");
            assert_eq!(p.leading_zeros(), 319 - s);
            assert_eq!(p.trailing_zeros(), s);
            assert_eq!(p.bit_len(), s + 1);
            assert_eq!(p.shr(s), U320::ONE);
            assert_eq!(p.checked_shl(320 - s), None);
        }
        assert_eq!(U320::ONE.checked_shl(320), None);
        assert_eq!(U320::ZERO.checked_shl(320), Some(U320::ZERO));
        assert_eq!(U320::MAX.shr(320), U320::ZERO);

        // Multiplication overflow at 2^160 * 2^160 == 2^320.
        let p160 = U320::ONE.checked_shl(160).expect("2^160");
        assert_eq!(p160.checked_mul(p160), None);
        let p160_m1 = p160.checked_sub(U320::ONE).expect("2^160 - 1");
        assert!(p160.checked_mul(p160_m1).is_some());
    }

    #[test]
    fn f64_subnormal_and_overflow_scaled_boundaries_are_exact() {
        // Exercises the exact subnormal, tie-to-even, promotion, and underflow
        // paths inside `round_ratio_to_f64_scaled` (which `to_f64_subdivided`
        // invokes with `scale_exp = 0`).
        let min_sub = f64::from_bits(1); // 2^-1074
        let max_sub = f64::from_bits((1u64 << 52) - 1); // (2^52 - 1) * 2^-1074

        // Exact 2^-1074 -> smallest positive/negative subnormal.
        assert_eq!(
            round_ratio_to_f64_scaled(false, U320::ONE, U320::ONE, -1074).to_bits(),
            min_sub.to_bits()
        );
        assert_eq!(
            round_ratio_to_f64_scaled(true, U320::ONE, U320::ONE, -1074).to_bits(),
            (-min_sub).to_bits()
        );

        // Exact halfway 2^-1075 between 0 (even) and 2^-1074 (odd) -> rounds to signed zero.
        assert_eq!(
            round_ratio_to_f64_scaled(false, U320::ONE, U320::ONE, -1075).to_bits(),
            0.0_f64.to_bits()
        );
        assert_eq!(
            round_ratio_to_f64_scaled(true, U320::ONE, U320::ONE, -1075).to_bits(),
            (-0.0_f64).to_bits()
        );

        // Strictly above halfway (3/2 * 2^-1075) -> rounds up to 2^-1074.
        assert_eq!(
            round_ratio_to_f64_scaled(false, U320::from_u64(3), U320::from_u64(2), -1075).to_bits(),
            min_sub.to_bits()
        );
        assert_eq!(
            round_ratio_to_f64_scaled(true, U320::from_u64(3), U320::from_u64(2), -1075).to_bits(),
            (-min_sub).to_bits()
        );

        // Subnormal halfway ties: 1.5 * 2^-1074 -> 2 * 2^-1074 (odd rounds up);
        // 2.5 * 2^-1074 -> 2 * 2^-1074 (even rounds down).
        assert_eq!(
            round_ratio_to_f64_scaled(false, U320::from_u64(3), U320::from_u64(2), -1074).to_bits(),
            2u64
        );
        assert_eq!(
            round_ratio_to_f64_scaled(false, U320::from_u64(5), U320::from_u64(2), -1074).to_bits(),
            2u64
        );

        // Subnormal-to-normal promotion: (2^52 - 0.5) * 2^-1074 = (2^53 - 1)/2 * 2^-1074
        // is halfway between max_sub (odd LSB 1) and f64::MIN_POSITIVE (even LSB 0).
        let half_below_min_norm = U320::from_u64((1u64 << 53) - 1);
        assert_eq!(
            round_ratio_to_f64_scaled(false, half_below_min_norm, U320::from_u64(2), -1074)
                .to_bits(),
            f64::MIN_POSITIVE.to_bits()
        );
        // One bit strictly below that tie stays max_sub.
        let below_tie = U320::from_u64((1u64 << 54) - 3);
        assert_eq!(
            round_ratio_to_f64_scaled(false, below_tie, U320::from_u64(4), -1074).to_bits(),
            max_sub.to_bits()
        );

        // Exact 2^-1022 -> f64::MIN_POSITIVE.
        assert_eq!(
            round_ratio_to_f64_scaled(false, U320::ONE, U320::ONE, -1022).to_bits(),
            f64::MIN_POSITIVE.to_bits()
        );

        // Deep underflow (< 2^-1075) -> preserves sign bit on zero.
        assert_eq!(
            round_ratio_to_f64_scaled(false, U320::ONE, U320::ONE, -1080).to_bits(),
            0.0_f64.to_bits()
        );
        assert_eq!(
            round_ratio_to_f64_scaled(true, U320::ONE, U320::ONE, -1080).to_bits(),
            (-0.0_f64).to_bits()
        );
    }
}
