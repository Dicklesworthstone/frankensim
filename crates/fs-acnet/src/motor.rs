//! A three-phase induction motor in steady state, sequence-correct (FE
//! B-W1-ACNET-04C, plan §6.3.1).
//!
//! The motor is its exact per-phase circuit at a stated slip `s`:
//!
//! ```text
//! Z(s) = Z_stator + Z_m || (R_2 / s + j X_2)
//! ```
//!
//! The negative-sequence field turns against the rotor, so its slip is
//! `2 - s`: `Z_1 = Z(s)` and `Z_2 = Z(2 - s)`. `Z_2` is near the
//! locked-rotor impedance `Z(1)`, a few times below `Z_1`, which is why a
//! small voltage unbalance draws a large unbalanced current and heats the
//! rotor. A balanced equivalent hides that.
//!
//! With no neutral lead there is no zero-sequence current, and between the
//! three lines
//!
//! ```text
//! Y = A diag(0, 1/Z_1, 1/Z_2) A^-1
//! ```
//!
//! is circulant and, unless `s = 1`, not symmetric: a turning rotor is not
//! reciprocal. At `s = 1` both sequences meet the locked-rotor impedance.
//!
//! No-claim boundary: one cage with constant parameters. No deep-bar or
//! double-cage effect, saturation, skew, friction or windage. The slip is
//! the caller's, or [`crate::carry_shaft_loads`] finds it.
//!
//! A running motor feeds a fault, which this steady-state circuit does not
//! show. [`crate::prepare_fault`] replaces it, for the first cycle, by
//! internal EMFs behind an impedance; any other fault study refuses it.

use fs_math::c64::C64;

use crate::sequence::{Rotation, SequenceComponents, sequence_components};
use crate::{AcNetError, Element, ElementCurrents, ElementKind, NetworkReport, NetworkSpec};

/// Why a fault study of an unprepared network refuses an induction motor.
pub(crate) const FAULT_REFUSAL: &str = "a fault study of an induction_motor, whose steady-state circuit does not show that a running motor feeds a fault (prepare the network for the fault, which replaces the motor by its internal EMFs)";
/// The refusal of a fault study of `spec` when it holds an induction motor.
pub(crate) fn refuse_in_fault(spec: &NetworkSpec) -> Result<(), AcNetError> {
    let motors = spec
        .elements
        .iter()
        .filter(|e| matches!(e.kind, ElementKind::InductionMotor(_)));
    motors
        .map(|e| &e.id)
        .min()
        .map_or(Ok(()), |id| Err(fault_refusal(id)))
}

pub(crate) fn fault_refusal(id: &str) -> AcNetError {
    AcNetError::Unsupported {
        element: Some(id.to_string()),
        what: FAULT_REFUSAL,
    }
}

/// `sqrt(3) / 2`, the nearest binary64.
const HALF_SQRT_3: f64 = 0.866_025_403_784_438_6;
/// `[1, a, a^2]` with `a = 1∠120°`.
const TURNS: [C64; 3] = [
    C64::ONE,
    C64::new(-0.5, HALF_SQRT_3),
    C64::new(-0.5, -HALF_SQRT_3),
];

/// A three-phase induction motor at a stated slip, as its per-phase wye
/// circuit referred to the stator, in ohms at the solve frequency.
#[derive(Debug, Clone, PartialEq)]
pub struct InductionMotor {
    /// Line terminals in the order of the motor's own rotation: for a
    /// supply turning that way the set is all positive sequence.
    pub lines: [String; 3],
    /// Stator resistance and leakage reactance, `R_1 + j X_1`.
    pub stator_ohm: C64,
    /// Magnetizing branch; its resistance is core loss.
    pub magnetizing_ohm: C64,
    /// Rotor resistance and leakage reactance, `R_2 + j X_2`.
    pub rotor_ohm: C64,
    /// Slip of the rotor against the positive-sequence field, from -1 to 1 but
    /// not 0; 1 is a locked rotor, and below 0 the rotor turns faster than the
    /// field and generates.
    pub slip: f64,
}

/// A solved motor's sequence quantities and where its power goes.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MotorOperation {
    /// Positive-sequence impedance `Z(s)`, in ohms per phase.
    pub z_positive_ohm: C64,
    /// Negative-sequence impedance `Z(2 - s)`, in ohms per phase.
    pub z_negative_ohm: C64,
    /// The line currents' symmetrical components, in amperes.
    pub currents: SequenceComponents,
    /// Rotor loss of the positive sequence, in watts, three phases.
    pub rotor_loss_positive_w: f64,
    /// Rotor loss of the negative sequence, in watts, three phases.
    pub rotor_loss_negative_w: f64,
    /// Power converted to mechanical form, before friction and windage, in
    /// watts: `(1 - s)` of the positive less the negative sequence's
    /// air-gap power. Zero with a locked rotor.
    pub converted_w: f64,
}

/// A motor's internal EMFs when a fault starts, and what stands for it.
pub(crate) struct InternalEmfs {
    /// Prefault voltage of each line to the mean of the three.
    pub(crate) v_pre: [C64; 3],
    pub(crate) emf: [C64; 3],
    /// The motor's star node, joined to nothing else.
    pub(crate) star: String,
    pub(crate) sources: [Element; 3],
}

impl InductionMotor {
    pub(crate) fn check(&self, id: &str) -> Result<(), AcNetError> {
        let bad = |reason| {
            Err(AcNetError::BadInductionMotor {
                element: id.to_string(),
                reason,
            })
        };
        let finite = |z: C64| z.re.is_finite() && z.im.is_finite();
        let [a, b, c] = &self.lines;
        if a == b || b == c || a == c {
            return bad("needs three different line nodes");
        }
        if !(finite(self.stator_ohm) && self.stator_ohm.re >= 0.0 && self.stator_ohm.im >= 0.0) {
            return bad("stator_ohm must be finite, with no negative part");
        }
        if !(finite(self.magnetizing_ohm)
            && self.magnetizing_ohm.re >= 0.0
            && self.magnetizing_ohm.im > 0.0)
        {
            return bad("magnetizing_ohm must be finite, with a positive reactance");
        }
        if !(finite(self.rotor_ohm) && self.rotor_ohm.re > 0.0 && self.rotor_ohm.im >= 0.0) {
            return bad("rotor_ohm must be finite, with a positive resistance");
        }
        if !(self.slip.abs() > 0.0 && self.slip.abs() <= 1.0) {
            return bad("slip must be from -1 to 1 and not 0");
        }
        Ok(())
    }

    /// The rotor branch at `slip`.
    fn rotor_at(&self, slip: f64) -> C64 {
        C64::new(self.rotor_ohm.re / slip, self.rotor_ohm.im)
    }

    /// `Z(slip)`, in ohms per phase.
    pub(crate) fn impedance_at(&self, slip: f64) -> C64 {
        let (m, r) = (self.magnetizing_ohm, self.rotor_at(slip));
        self.stator_ohm + m * r / (m + r)
    }

    /// What the motor presents when a fault starts, in ohms per phase: its
    /// circuit while the rotor flux has not changed yet, `Z_stator + Z_m ||
    /// j X_2`, which is `Z(s)` with the rotor resistance shorted.
    #[must_use]
    pub fn fault_impedance_ohm(&self) -> C64 {
        self.impedance_at(f64::INFINITY)
    }

    /// The motor when a fault starts: in each phase `E'' = V + z I`, with `V`
    /// from its line to the mean of the three and `I` the current it
    /// delivers, behind `z` from its line to a star node of its own.
    pub(crate) fn internal_emfs(
        &self,
        id: &str,
        z: C64,
        lines_v: [C64; 3],
        delivered_a: [C64; 3],
    ) -> InternalEmfs {
        let mean = (lines_v[0] + lines_v[1] + lines_v[2]).scale(1.0 / 3.0);
        let v_pre = lines_v.map(|v| v - mean);
        let emf = [0, 1, 2].map(|k| v_pre[k] + z * delivered_a[k]);
        let star = format!("{id}.star");
        let sources = [0, 1, 2].map(|k| Element {
            id: format!("{id}.{}", ["a", "b", "c"][k]),
            kind: ElementKind::TheveninSource {
                pos: self.lines[k].clone(),
                neg: star.clone(),
                emf: emf[k],
                z,
            },
        });
        InternalEmfs {
            v_pre,
            emf,
            star,
            sources,
        }
    }

    /// `[Z_1, Z_2]`, in ohms per phase.
    #[must_use]
    pub fn sequence_impedances(&self) -> [C64; 2] {
        [
            self.impedance_at(self.slip),
            self.impedance_at(2.0 - self.slip),
        ]
    }

    /// The `3 x 3` row-major admittance between the lines.
    pub(crate) fn terminal_admittance(&self, id: &str) -> Result<Vec<C64>, AcNetError> {
        self.check(id)?;
        let [y1, y2] = self
            .sequence_impedances()
            .map(|z| (C64::ONE / z).scale(1.0 / 3.0));
        // A_{p1} = a^{-p} and A^-1_{1q} = a^q / 3 for the positive sequence;
        // the negative has the opposite turns.
        Ok((0..9)
            .map(|k| {
                let (p, q) = (k / 3, k % 3);
                y1 * TURNS[(q + 3 - p) % 3] + y2 * TURNS[(p + 3 - q) % 3]
            })
            .collect())
    }

    /// The operation of this motor, element `id` of the solved `report`.
    ///
    /// # Errors
    /// [`AcNetError::BadInductionMotor`] when the motor's values are out of
    /// range or the report holds no computed currents of its three lines.
    pub fn operation(
        &self,
        id: &str,
        report: &NetworkReport,
    ) -> Result<MotorOperation, AcNetError> {
        self.check(id)?;
        let lines: Option<[C64; 3]> =
            report
                .elements
                .iter()
                .find(|e| e.id == id)
                .and_then(|e| match &e.currents {
                    ElementCurrents::Computed(i) => i.as_slice().try_into().ok(),
                    ElementCurrents::Indeterminate(_) => None,
                });
        let Some(lines) = lines else {
            return Err(AcNetError::BadInductionMotor {
                element: id.to_string(),
                reason: "the report has no currents of its three lines",
            });
        };
        let currents =
            sequence_components(lines, Rotation::Abc).map_err(|_| AcNetError::NonFiniteSolution)?;
        // 3 |I_2|^2, with I_2 the rotor's share of the sequence current.
        let rotor = |i: C64, slip: f64| {
            let (m, r) = (self.magnetizing_ohm, self.rotor_at(slip));
            3.0 * (i * m / (m + r)).norm_sq()
        };
        let r2 = self.rotor_ohm.re;
        let (positive, negative) = (
            rotor(currents.positive, self.slip),
            rotor(currents.negative, 2.0 - self.slip),
        );
        let [z_positive_ohm, z_negative_ohm] = self.sequence_impedances();
        Ok(MotorOperation {
            z_positive_ohm,
            z_negative_ohm,
            currents,
            rotor_loss_positive_w: positive * r2,
            rotor_loss_negative_w: negative * r2,
            converted_w: (1.0 - self.slip)
                * r2
                * (positive / self.slip - negative / (2.0 - self.slip)),
        })
    }
}
