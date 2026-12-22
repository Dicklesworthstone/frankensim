//! Transfer a tensioned strip between adjacent bearings. A belt on
//! crowned rollers, a lifting strap on suspended guides and a wiping
//! blade crossing taut filaments can all unload one side before the
//! other. The imposed tilt moves the support frame. The travelling
//! span still determines contact, lift-off and the unilateral forces.

use crate::RATE;
use crate::moving_span::{Contact, MovingSpan};
use std::f64::consts::PI;

/// One edge's contact history. Four stations in order, with a drive
/// on at most one adjacent pair. Drive, velocity and mobility have
/// the sign conventions of [MovingSpan]. Use one state per edge.
#[derive(Clone, Default)]
pub struct Traverse {
    pub(crate) roll: [f64; 3],
    pub(crate) pivot_steps: Option<u32>,
    compliance: Option<[f64; 4]>,
    previous_drive: [f64; 4],
    pub(crate) cut_at_zero: bool,
    pub(crate) bearing: [bool; 4],
    pub(crate) roll_steps: u32,
    follow_steps: u32,
}

impl Traverse {
    /// Roll arms are half the station spacing times the tangent change
    /// in radians. Without a pivot time, roll with the drive share. A
    /// given number of steps holds a secant during transfer, then turns
    /// to the new tangent about the remaining support.
    pub fn new(roll: [f64; 3], pivot_steps: Option<u32>, cut_at_zero: bool) -> Option<Self> {
        if pivot_steps == Some(0) || roll.iter().any(|x| !x.is_finite() || *x < 0.) {
            return None;
        }
        Some(Self {
            roll,
            pivot_steps,
            cut_at_zero,
            ..Self::default()
        })
    }

    /// Incline the secant as two flexible supports settle. Rows give
    /// unloaded length (m), tension (N), and distance from one end (m).
    /// For a small transverse deflection, the two slopes give the
    /// compliance d (1 - d/L) / T. This is a guide command, never an
    /// extra spring or a replacement for either port's actual velocity.
    pub fn incline(&mut self, cables: [[f64; 3]; 4]) -> bool {
        if self.pivot_steps.is_none()
            || cables
                .iter()
                .any(|&[l, t, d]| !(d > 0. && d < l && t > 0. && l.is_finite() && t.is_finite()))
        {
            return false;
        }
        let c = cables.map(|[l, t, d]| d * (1. - d / l) / t);
        if !c.iter().all(|x| x.is_normal()) {
            return false;
        }
        self.compliance = Some(c);
        true
    }

    /// Advance one step at [RATE] Hz. The imposed drive in N is for the
    /// entire width. Each port carries only this edge's share. Return
    /// normal reactions in N. Clear the span after a refused contact.
    pub fn advance(
        &mut self,
        span: &mut MovingSpan,
        mut ports: [Contact; 4],
        drive: [f64; 4],
    ) -> Option<[f64; 4]> {
        if drive.iter().any(|f| !f.is_finite() || *f < 0.) {
            return None;
        }
        // Keep the unloaded neighbour only through the first loss of
        // compression. A retake, a full lift or a new pair clears it.
        let mut driven = (0..4).filter(|&i| drive[i] > 0.);
        let pair = (driven.next(), driven.next());
        let departing = match pair {
            (Some(i), None) if !self.cut_at_zero && self.previous_drive[i] > 0. => {
                (0..4).find(|&j| i.abs_diff(j) == 1 && self.bearing[j])
            }
            _ => None,
        };
        // Express the support motions relative to the rotating guide.
        // Two edges see the same rotation even under unequal edge loads.
        for i in 0..3 {
            let j = i + 1;
            let before = self.previous_drive[i] + self.previous_drive[j];
            let paired = drive[i] > 0. && drive[j] > 0.;
            let finishing =
                (departing == Some(i) && drive[j] > 0.) || (departing == Some(j) && drive[i] > 0.);
            // A seated pair has already reached the secant. The guide
            // may still turn as the two supports settle. Tip about the
            // midpoint, using the full requested load on BOTH edges.
            // Neither edge is guaranteed to stay in contact. On leaving
            // the pair only the larger geometric pivot below remains.
            if let Some(c) = self.compliance
                && paired
            {
                let a = c[i] * (drive[i] - self.previous_drive[i]);
                let b = c[j] * (drive[j] - self.previous_drive[j]);
                let speed = 0.5 * RATE * (b - a);
                ports[i].free += speed;
                ports[j].free -= speed;
            } else if self.pivot_steps.is_none() && before > 0. && (paired || finishing) {
                let share = drive[j] / (drive[i] + drive[j]);
                let speed = self.roll[i] * RATE * (share - self.previous_drive[j] / before);
                ports[i].free += speed;
                ports[j].free -= speed;
            }
        }
        // If the outgoing support is still compressed at the end of the
        // gesture, pivot about the incoming support until separation.
        // A pressure-driven roll repeats the observed transfer duration.
        // For a seated pair use the prescribed crossing time instead, since
        // both supports may carry weight for an arbitrarily long time.
        if let (Some(i), Some(j)) = pair {
            if self.previous_drive[i] == 0. || self.previous_drive[j] == 0. {
                self.roll_steps = 0;
            }
            self.roll_steps = self.roll_steps.saturating_add(1);
            self.follow_steps = 0;
        } else if let (Some(i), Some(j)) = (pair.0, departing) {
            let steps = self
                .pivot_steps
                .unwrap_or(self.roll_steps.saturating_add(1));
            if self.previous_drive[j] == 0. && self.follow_steps < steps {
                let step = PI / f64::from(steps);
                let angle = step * f64::from(self.follow_steps);
                // From the common secant to the remaining tangent is
                // half the tangent-to-tangent angle, at full spacing.
                let arm = self.roll[i.min(j)] * if self.pivot_steps.is_some() { 0.5 } else { 1. };
                ports[j].free += arm * RATE * (angle.cos() - (angle + step).cos());
                self.follow_steps += 1;
            }
        }
        let reactions = span.try_press(ports, departing)?;
        self.previous_drive = drive;
        self.bearing = reactions.map(|n| n > 0.);
        Some(reactions)
    }
}
