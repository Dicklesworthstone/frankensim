//! Three-phase banks of the coupled unit (FE B-W1-ACNET-03, §6.3.1): one
//! builder from the two sides' connections, the clock number and the core
//! type to three [`CoupledUnit`] cores. A bank is a configuration of the
//! coupled unit, not an element kind of its own (L-10).
//!
//! # Connections from the clock number
//!
//! Angles are in steps of 30 degrees, modulo 12, against the high side's
//! phase-A line-to-neutral voltage; positive sequence puts phases A, B and C
//! at `0`, `-4` and `-8`. Core `k` carries high-side winding `k`: wye
//! `(H_k, N)` at `-4k`, delta `(H_k, H_{k-1})` at `-4k - 1`. Clock number
//! `c` puts the low side's phase-`p` line-to-neutral voltage at `-4p - c`
//! (the low side lags by `30 c` degrees). The core's low winding, whose
//! voltage is in phase with its high winding's, is the one low-side option
//! at that angle:
//!
//! - wye `(X_p, n)` at `-4p - c`, or reversed `(n, X_p)` at `-4p - c + 6`;
//! - delta `(X_p, X_{p+1})` at `-4p - c + 1`, or `(X_p, X_{p-1})` at
//!   `-4p - c - 1`.
//!
//! A wye winding sits at an even angle and a delta winding at an odd one,
//! so a wye-wye or delta-delta bank exists at even clock numbers and a
//! wye-delta or delta-wye bank at odd ones; any other pairing is refused.
//! Reversing both windings of one core leaves its stamp unchanged, so the
//! other high-side delta orientation gives the same network.
//!
//! # Ratings
//!
//! Each core carries a third of the bank's rating. A wye winding's rated
//! voltage is its side's line-to-line voltage over `sqrt 3`, a delta
//! winding's the line-to-line voltage. The bank's `%Z` on its three-phase
//! test base is each core's `%Z` on a third of that base.
//!
//! # Core type
//!
//! The three cores are stamped independently, which is the model of a bank
//! of single-phase units. A three-limb core-type unit has a low
//! zero-sequence magnetizing impedance that a wye-wye connection exposes;
//! without it declared, a three-limb wye-wye bank is refused
//! ([`AcNetError::MissingInput`], `zero_sequence_magnetizing`); it is never
//! taken as the positive-sequence value. A three-limb unit with a delta
//! winding, and a five-limb or shell unit, are stamped as single-phase cores
//! with a domain note saying so.
//!
//! With [`BankMagnetizing::zero_sequence`] stated, the three cores carry no
//! magnetizing branch of their own. One more element, `{id}.m`, is a coupled
//! branch across the three windings of the stated side, with self impedance
//! `(Z_m0 + 2 Z_m1) / 3` and mutual impedance `(Z_m0 - Z_m1) / 3`: equal
//! winding voltages see `Z_m0`, and a balanced set sees `Z_m1`.

use crate::coupled::{bad, non_finite, positive};
use crate::{
    AcNetError, CoupledUnit, Element, ElementKind, LeakagePair, Magnetizing, TestBase, Winding,
};
use fs_math::c64::C64;

/// How one side's three windings connect.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Connection {
    /// Each winding from its line terminal to the neutral node.
    Wye {
        /// The neutral node. Its grounding is the network's (an ideal
        /// connection or an impedance to the reference, or nothing).
        neutral: String,
    },
    /// The windings between line terminals.
    Delta,
}

/// The construction of a three-phase core.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CoreType {
    /// A bank of three single-phase units.
    SinglePhase,
    /// A three-limb core-type unit.
    ThreeLimb,
    /// A five-limb core-type unit.
    FiveLimb,
    /// A shell-type unit.
    Shell,
}

/// One side of a bank.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Side {
    /// The high-voltage side (`H` windings).
    High,
    /// The low-voltage side (`X` windings).
    Low,
}

/// One side's terminals, connection and rating.
#[derive(Debug, Clone, PartialEq)]
pub struct BankSide {
    /// The line terminals of phases A, B and C.
    pub lines: [String; 3],
    /// How its windings connect.
    pub connection: Connection,
    /// Rated line-to-line voltage, in volts.
    pub v_line_v: f64,
    /// Operating tap of each of its windings (1 is rated).
    pub tap: f64,
}

/// A magnetizing branch on each core, across one side's winding.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BankMagnetizing {
    /// The side whose winding it is across.
    pub side: Side,
    /// Core-loss conductance, in percent on the bank's base.
    pub g_pct: f64,
    /// Magnetizing susceptance magnitude (inductive), in percent on the
    /// bank's base.
    pub b_pct: f64,
    /// The unit's zero-sequence magnetizing impedance, for a core whose
    /// phases share flux paths; `g_pct` and `b_pct` are then its
    /// positive-sequence branch.
    pub zero_sequence: Option<ZeroSequenceMagnetizing>,
}

/// The zero-sequence magnetizing impedance per phase of a three-phase core,
/// across the same side's windings as [`BankMagnetizing`]: the three
/// windings at one voltage, the other side's open.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ZeroSequenceMagnetizing {
    /// Resistance, in percent on the bank's base.
    pub r_pct: f64,
    /// Reactance (inductive), in percent on the bank's base.
    pub x_pct: f64,
}

/// A three-phase two-winding bank.
#[derive(Debug, Clone, PartialEq)]
pub struct ThreePhaseBank {
    /// Rated three-phase apparent power, in volt-amperes.
    pub s_rated_va: f64,
    /// The high-voltage side.
    pub high: BankSide,
    /// The low-voltage side.
    pub low: BankSide,
    /// Clock number, 0 to 11: the low side lags the high side by
    /// `30 * clock` degrees.
    pub clock: u8,
    /// Core construction.
    pub core: CoreType,
    /// Resistance, in percent on the three-phase test base.
    pub r_pct: f64,
    /// Reactance, in percent on the three-phase test base.
    pub x_pct: f64,
    /// The three-phase test base: its apparent power, the high and low taps
    /// (in that order) and the resistance's reference temperature.
    pub base: TestBase,
    /// Optional magnetizing branch, the same on every core.
    pub magnetizing: Option<BankMagnetizing>,
}

/// A bank as network elements.
#[derive(Debug, Clone, PartialEq)]
pub struct BankElements {
    /// Cores `a`, `b` and `c` as the coupled units `{id}.a`, `{id}.b` and
    /// `{id}.c`, each with windings `H` and `X`. Core `k` carries the high
    /// side's phase-`k` winding. With a stated zero-sequence magnetizing
    /// impedance, the [`ElementKind::Series`] `{id}.m` follows them.
    pub elements: Vec<Element>,
    /// What the stamp leaves out for this core type; empty for a bank of
    /// single-phase units.
    pub notes: Vec<&'static str>,
}

/// Note for a three-limb unit with a delta winding.
pub const THREE_LIMB_NOTE: &str = "three_limb core with a delta winding: stamped as three single-phase cores; its zero-sequence magnetizing impedance is not modelled";
/// Note for a five-limb unit.
pub const FIVE_LIMB_NOTE: &str = "five_limb core: stamped as three single-phase cores; magnetic coupling between its limbs is not modelled";
/// Note for a shell-type unit.
pub const SHELL_NOTE: &str = "shell core: stamped as three single-phase cores; magnetic coupling between its phases is not modelled";
/// Note for a unit with a stated zero-sequence magnetizing impedance.
pub const ZERO_SEQUENCE_NOTE: &str = "magnetizing paths stamped from the stated positive- and zero-sequence impedances: linear, and the same for every phase; a middle limb's shorter path and saturation are not modelled";

/// The phase whose line-to-neutral angle is `-4p` for `angle`, a multiple
/// of 4 modulo 12.
fn phase(angle: i32) -> usize {
    match (-angle).rem_euclid(12) / 4 {
        0 => 0,
        1 => 1,
        _ => 2,
    }
}

impl BankSide {
    fn check(&self, element: &str, field: &'static str) -> Result<(), AcNetError> {
        positive(self.v_line_v, element, field)?;
        positive(self.tap, element, "tap")?;
        let [a, b, c] = &self.lines;
        let neutral = match &self.connection {
            Connection::Wye { neutral } => Some(neutral),
            Connection::Delta => None,
        };
        if a == b || b == c || a == c || neutral.is_some_and(|n| self.lines.contains(n)) {
            return Err(bad(element, "a bank side names one node twice", &[]));
        }
        Ok(())
    }

    /// The rated voltage of each of this side's windings.
    fn winding_v(&self) -> f64 {
        match self.connection {
            Connection::Wye { .. } => self.v_line_v / 3.0_f64.sqrt(),
            Connection::Delta => self.v_line_v,
        }
    }
}

impl ThreePhaseBank {
    /// The three cores of the bank, as coupled-unit elements named after
    /// `id`.
    ///
    /// # Errors
    /// - [`AcNetError::EmptyName`] for an empty `id`;
    /// - [`AcNetError::NonFinite`] or [`AcNetError::BadCoupledUnit`] for a
    ///   rating, voltage or tap that is not finite and positive, a clock
    ///   number above 11, a clock number whose parity the two connections
    ///   cannot give, a side that names one node twice, or zero-sequence
    ///   magnetizing data that is out of range or given for a bank of
    ///   single-phase units;
    /// - [`AcNetError::MissingInput`] (`zero_sequence_magnetizing`) for a
    ///   three-limb wye-wye bank without that data.
    ///
    /// Each core's own description is checked where it is stamped.
    pub fn elements(&self, id: &str) -> Result<BankElements, AcNetError> {
        let (high_delta, low_delta) = self.checked_connections(id)?;
        let shared = self
            .magnetizing
            .and_then(|m| m.zero_sequence.map(|zero| (m, zero)));
        let notes = self.core_notes(id, high_delta || low_delta, shared.is_some())?;

        let c = i32::from(self.clock);
        let (h, x) = (&self.high.lines, &self.low.lines);
        let mut elements = Vec::with_capacity(4);
        let (mut from, mut to) = (Vec::with_capacity(3), Vec::with_capacity(3));
        for (k, ki, name) in [(0_usize, 0_i32, "a"), (1, 1, "b"), (2, 2, "c")] {
            let angle = -4 * ki - i32::from(high_delta);
            let (h_pos, h_neg) = match &self.high.connection {
                Connection::Wye { neutral } => (&h[k], neutral),
                Connection::Delta => (&h[k], &h[(k + 2) % 3]),
            };
            let s = angle + c;
            let (x_pos, x_neg) = match &self.low.connection {
                Connection::Wye { neutral } => {
                    if s.rem_euclid(4) == 0 {
                        (&x[phase(s)], neutral)
                    } else {
                        (neutral, &x[phase(s - 6)])
                    }
                }
                Connection::Delta => {
                    if (s - 1).rem_euclid(4) == 0 {
                        let p = phase(s - 1);
                        (&x[p], &x[(p + 1) % 3])
                    } else {
                        let p = phase(s + 1);
                        (&x[p], &x[(p + 2) % 3])
                    }
                }
            };
            if let Some((m, _)) = shared {
                let (pos, neg) = match m.side {
                    Side::High => (h_pos, h_neg),
                    Side::Low => (x_pos, x_neg),
                };
                from.push(pos.clone());
                to.push(neg.clone());
            }
            let winding = |w: &str, pos: &String, neg: &String, side: &BankSide| Winding {
                id: w.to_string(),
                pos: pos.clone(),
                neg: neg.clone(),
                v_rated_v: side.winding_v(),
                tap: side.tap,
            };
            let unit = CoupledUnit {
                s_rated_va: self.s_rated_va / 3.0,
                windings: vec![
                    winding("H", h_pos, h_neg, &self.high),
                    winding("X", x_pos, x_neg, &self.low),
                ],
                leakage: vec![LeakagePair {
                    windings: ["H".to_string(), "X".to_string()],
                    r_pct: self.r_pct,
                    x_pct: self.x_pct,
                    base: TestBase {
                        s_va: self.base.s_va / 3.0,
                        ..self.base.clone()
                    },
                }],
                magnetizing: self
                    .magnetizing
                    .filter(|_| shared.is_none())
                    .map(|m| Magnetizing {
                        winding: match m.side {
                            Side::High => "H",
                            Side::Low => "X",
                        }
                        .to_string(),
                        g_pct: m.g_pct,
                        b_pct: m.b_pct,
                    }),
            };
            elements.push(Element {
                id: format!("{id}.{name}"),
                kind: ElementKind::CoupledUnit(unit),
            });
        }
        if let Some((m, zero)) = shared {
            elements.push(Element {
                id: format!("{id}.m"),
                kind: ElementKind::Series {
                    from,
                    to,
                    z: self.shared_magnetizing(id, m, zero)?,
                    shunt_half: None,
                },
            });
        }
        Ok(BankElements { elements, notes })
    }

    /// Whether the high and the low side are delta, once the ratings and the
    /// clock number are in range.
    fn checked_connections(&self, id: &str) -> Result<(bool, bool), AcNetError> {
        if id.is_empty() {
            return Err(AcNetError::EmptyName {
                what: "bank",
                index: 0,
            });
        }
        positive(self.s_rated_va, id, "s_rated_va")?;
        self.high.check(id, "high.v_line_v")?;
        self.low.check(id, "low.v_line_v")?;
        if self.clock > 11 {
            return Err(bad(id, "the clock number is above 11", &[]));
        }
        let high_delta = matches!(self.high.connection, Connection::Delta);
        let low_delta = matches!(self.low.connection, Connection::Delta);
        if (i32::from(self.clock) + i32::from(high_delta) + i32::from(low_delta)) % 2 != 0 {
            return Err(bad(
                id,
                "wye-wye and delta-delta banks take an even clock number, wye-delta and delta-wye banks an odd one",
                &[],
            ));
        }
        Ok((high_delta, low_delta))
    }

    /// What the result says about this core's zero-sequence path.
    fn core_notes(
        &self,
        id: &str,
        delta: bool,
        zero_sequence: bool,
    ) -> Result<Vec<&'static str>, AcNetError> {
        Ok(match (self.core, delta) {
            (CoreType::SinglePhase, _) if zero_sequence => {
                return Err(bad(
                    id,
                    "single-phase units share no flux path, so they take no zero-sequence magnetizing data",
                    &[],
                ));
            }
            (CoreType::SinglePhase, _) => Vec::new(),
            _ if zero_sequence => vec![ZERO_SEQUENCE_NOTE],
            (CoreType::ThreeLimb, false) => {
                return Err(AcNetError::MissingInput {
                    element: id.to_string(),
                    input: "zero_sequence_magnetizing",
                });
            }
            (CoreType::ThreeLimb, true) => vec![THREE_LIMB_NOTE],
            (CoreType::FiveLimb, _) => vec![FIVE_LIMB_NOTE],
            (CoreType::Shell, _) => vec![SHELL_NOTE],
        })
    }

    /// The `3 x 3` impedance in ohms, row-major, across the windings of
    /// `m.side` at their operating tap.
    fn shared_magnetizing(
        &self,
        id: &str,
        m: BankMagnetizing,
        zero: ZeroSequenceMagnetizing,
    ) -> Result<Vec<C64>, AcNetError> {
        let stated = [m.g_pct, m.b_pct, zero.r_pct, zero.x_pct];
        if !stated.iter().all(|v| v.is_finite()) {
            return Err(non_finite(id, "magnetizing"));
        }
        let empty = |a: f64, b: f64| a <= 0.0 && b <= 0.0;
        if stated.iter().any(|v| *v < 0.0)
            || empty(m.g_pct, m.b_pct)
            || empty(zero.r_pct, zero.x_pct)
        {
            return Err(bad(
                id,
                "magnetizing g_pct and b_pct, and zero_sequence r_pct and x_pct, must be non-negative and not both zero",
                &[],
            ));
        }
        let side = match m.side {
            Side::High => &self.high,
            Side::Low => &self.low,
        };
        let volts = side.winding_v() * side.tap;
        let base = 3.0 * volts * volts / self.s_rated_va;
        let z1 = C64::new(100.0 * base, 0.0) / C64::new(m.g_pct, -m.b_pct);
        let z0 = C64::new(zero.r_pct, zero.x_pct).scale(base / 100.0);
        let own = (z0 + z1.scale(2.0)).scale(1.0 / 3.0);
        let mutual = (z0 - z1).scale(1.0 / 3.0);
        Ok((0..9)
            .map(|i| if i % 4 == 0 { own } else { mutual })
            .collect())
    }
}
