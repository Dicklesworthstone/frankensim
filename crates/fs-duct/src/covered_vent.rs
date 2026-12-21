//! Low-frequency excess acoustic length [m] for a circular outlet under
//! a disk. Dalmont & Nederveen (2001), Eq. 48, as reproduced by Lefebvre
//! (2010), Eq. 1.3.35. All lengths in metres. The caller treats a shut
//! valve as a sealed boundary. The limit at zero is singular.

#[inline]
pub(super) fn added_length(b: f64, h: f64, disk: f64, rim: f64) -> f64 {
    let ratio = h / b;
    b / (3.5 * ratio.powf(0.8) * (ratio + 3. * rim / b).powf(-0.4) + 30. * (h / disk).powf(2.6))
}

/// Entrained air starts at rest. Departing air takes its share of the
/// momentum with it. Neither transition supplies kinetic energy.
#[inline]
pub(super) fn entrain(flow: &mut f64, fixed: f64, old: f64, next: f64) {
    if next > old {
        *flow *= (fixed + old) / (fixed + next);
    }
}
