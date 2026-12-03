//! Phase quadrature for islands with declared state threshold events.

use fs_math::quadrature::gauss_legendre;

use super::{AftSum, C64, FallibleOrbitError, FallibleOrbitProblem, OrbitError, Packing, TAU, det};

/// A state-coordinate threshold at which the island law changes branch.
#[derive(Debug, Clone, Copy)]
pub struct IslandPhaseEvent {
    /// Zero-based state coordinate in the island's physical units.
    pub coordinate: usize,
    /// Value of that coordinate at the event.
    pub value: f64,
}

const MAX_EVENTS: usize = 8;
const MAX_HARMONICS: usize = 64;
const MAX_INTERVALS: usize = 4096;
const MAX_DEPTH: usize = 44;
const MERGE_PHASE: f64 = 3.0e-13;

fn unresolved() -> OrbitError {
    OrbitError::PhaseEventsUnresolved
}

pub(super) struct PhaseQuadrature {
    events: Vec<IslandPhaseEvent>,
    order: usize,
    rule: (Vec<f64>, Vec<f64>),
    pub(super) coefficients: Vec<C64>,
    pub(super) evaluations: usize,
}

impl PhaseQuadrature {
    pub(super) fn new(
        pack: &Packing,
        events: &[IslandPhaseEvent],
        order: usize,
    ) -> Result<Self, OrbitError> {
        if events.len() > MAX_EVENTS
            || pack.n_harm > MAX_HARMONICS
            || events
                .iter()
                .any(|e| e.coordinate >= pack.d || !e.value.is_finite())
        {
            return Err(OrbitError::BadParameter {
                what: "invalid or oversized island phase event schedule",
            });
        }
        Ok(Self {
            events: events.to_vec(),
            order,
            rule: gauss_legendre(order),
            coefficients: vec![C64::ZERO; (pack.n_harm + 1) * pack.d],
            evaluations: 0,
        })
    }

    pub(super) fn finer(&self, pack: &Packing) -> Result<Self, OrbitError> {
        Self::new(pack, &self.events, self.order * 2)
    }

    pub(super) fn project<P: FallibleOrbitProblem>(
        &mut self,
        problem: &mut P,
        pack: &Packing,
        u: &[f64],
        omega: f64,
    ) -> Result<(), FallibleOrbitError<P::Error>> {
        if !omega.is_finite() || omega <= 0.0 || !(TAU / omega).is_finite() {
            return Err(OrbitError::BadParameter {
                what: "phase quadrature needs a positive finite period",
            }
            .into());
        }
        let mut cuts = vec![0.0, TAU];
        for event in &self.events {
            let constant = u[pack.re_index(0, event.coordinate)] - event.value;
            let mut modes = Vec::with_capacity(pack.n_harm);
            for n in 1..=pack.n_harm {
                modes.push(C64::new(
                    u[pack.re_index(n, event.coordinate)],
                    u[pack.im_index(n, event.coordinate)],
                ));
            }
            append_crossings(constant, &modes, &mut cuts)?;
        }
        cuts.sort_by(f64::total_cmp);
        cuts.dedup_by(|a, b| (*a - *b).abs() <= MERGE_PHASE);
        if let Some(last) = cuts.last_mut() {
            *last = TAU;
        }
        let mut sum = vec![[AftSum::new(0.0), AftSum::new(0.0)]; self.coefficients.len()];
        let mut state = vec![0.0; pack.d];
        let mut response = vec![0.0; pack.d];
        let mut reference = vec![0.0; pack.d];
        let mut basis = vec![(0.0, 1.0); pack.n_harm + 1];
        self.evaluations = 0;
        for pair in cuts.windows(2) {
            let half = 0.5 * (pair[1] - pair[0]);
            for (&node, &weight) in self.rule.0.iter().zip(&self.rule.1) {
                let local = 0.5 * (node + 1.0);
                let shift = half * local * local;
                let scale = weight * half * local / TAU;
                // The quadratic map at both ends regularizes the reed's
                // square-root crossing. Breakpoints themselves are unsampled.
                for phase in [pair[0] + shift, pair[1] - shift] {
                    for (n, term) in basis.iter_mut().enumerate().skip(1) {
                        *term = det::sin_cos(n as f64 * phase);
                    }
                    for k in 0..pack.d {
                        let mut value = AftSum::new(u[pack.re_index(0, k)]);
                        for (n, &(sine, cosine)) in basis.iter().enumerate().skip(1) {
                            value.add(
                                2.0 * (u[pack.re_index(n, k)] * cosine
                                    - u[pack.im_index(n, k)] * sine),
                            );
                        }
                        state[k] = value.total();
                    }
                    response.fill(0.0);
                    problem
                        .try_island(phase / omega, &state, &mut response)
                        .map_err(FallibleOrbitError::Problem)?;
                    if response.iter().any(|v| !v.is_finite()) {
                        return Err(OrbitError::BadParameter {
                            what: "nonfinite island output at phase quadrature",
                        }
                        .into());
                    }
                    // Restore the constant part exactly. The irregular rule
                    // integrates only the deviations for every harmonic.
                    if self.evaluations == 0 {
                        reference.copy_from_slice(&response);
                        for (pair, &value) in sum.iter_mut().zip(&reference) {
                            pair[0] = AftSum::new(value);
                        }
                    }
                    self.evaluations += 1;
                    for (k, (&value, &base)) in response.iter().zip(&reference).enumerate() {
                        let difference = value - base;
                        let weighted = if difference.is_finite() {
                            scale * difference
                        } else {
                            scale * value - scale * base
                        };
                        for (n, &(sine, cosine)) in basis.iter().enumerate() {
                            let pair = &mut sum[n * pack.d + k];
                            pair[0].add(weighted * cosine);
                            pair[1].add(-weighted * sine);
                        }
                    }
                }
            }
        }
        for (out, [re, im]) in self.coefficients.iter_mut().zip(sum) {
            *out = C64::new(re.total(), im.total());
        }
        Ok(())
    }
}

fn append_crossings(constant: f64, modes: &[C64], cuts: &mut Vec<f64>) -> Result<(), OrbitError> {
    // Precompute the derivative series and absolute global derivative bounds.
    let derivatives: Vec<[C64; 4]> = modes
        .iter()
        .enumerate()
        .map(|(i, &c)| {
            let n = (i + 1) as f64;
            [
                c,
                C64::new(-n * c.im, n * c.re),
                c.scale(-n * n),
                C64::new(n * n * n * c.im, -n * n * n * c.re),
            ]
        })
        .collect();
    let bounds: [f64; 4] = core::array::from_fn(|order| {
        2.0 * derivatives
            .iter()
            .map(|c| c[order].re.abs() + c[order].im.abs())
            .sum::<f64>()
    });
    if !constant.is_finite() || bounds.iter().any(|v| !v.is_finite()) {
        return Err(unresolved());
    }
    if bounds[0] == 0.0 {
        return Ok(());
    }
    let pads = [
        16.0 * f64::EPSILON * (constant.abs() + bounds[0]),
        16.0 * f64::EPSILON * bounds[1],
        16.0 * f64::EPSILON * bounds[2],
    ];
    let at = |phase: f64, order: usize| {
        let phase = if phase == TAU { 0.0 } else { phase };
        let mut value = AftSum::new(if order == 0 { constant } else { 0.0 });
        for (i, coefficient) in derivatives.iter().enumerate() {
            let (sine, cosine) = det::sin_cos((i + 1) as f64 * phase);
            let c = coefficient[order];
            value.add(2.0 * (c.re * cosine - c.im * sine));
        }
        value.total()
    };
    let mut stack = vec![(0.0, TAU, 0)];
    let mut visited = 0;
    while let Some((a, b, depth)) = stack.pop() {
        visited += 1;
        if visited > MAX_INTERVALS || depth > MAX_DEPTH {
            return Err(unresolved());
        }
        let mid = f64::midpoint(a, b);
        let radius = (b - a) * 0.5;
        let value = at(mid, 0);
        let slope = at(mid, 1);
        if value.abs()
            > (slope.abs() + pads[1]) * radius + 0.5 * bounds[2] * radius * radius + pads[0]
        {
            continue;
        }
        if slope.abs() > bounds[2] * radius + pads[1] {
            monotone_cut(a, b, &at, pads[0], cuts);
            continue;
        }
        if at(mid, 2).abs() > bounds[3] * radius + pads[2] {
            let da = at(a, 1);
            let db = at(b, 1);
            let a_resolved = da.abs() > pads[1];
            let b_resolved = db.abs() > pads[1];
            if a_resolved && b_resolved {
                if da.is_sign_negative() == db.is_sign_negative() {
                    monotone_cut(a, b, &at, pads[0], cuts);
                } else {
                    let extreme = bisect(a, b, da, |phase| at(phase, 1));
                    monotone_cut(a, extreme, &at, pads[0], cuts);
                    monotone_cut(extreme, b, &at, pads[0], cuts);
                }
                continue;
            }
            if (da == 0.0 && b_resolved) || (db == 0.0 && a_resolved) {
                monotone_cut(a, b, &at, pads[0], cuts);
                continue;
            }
        }
        stack.push((mid, b, depth + 1));
        stack.push((a, mid, depth + 1));
    }
    Ok(())
}

fn monotone_cut(a: f64, b: f64, at: &impl Fn(f64, usize) -> f64, pad: f64, cuts: &mut Vec<f64>) {
    let va = at(a, 0);
    let vb = at(b, 0);
    if va.abs() <= pad {
        cuts.push(a);
    }
    if vb.abs() <= pad {
        cuts.push(b);
    }
    if va.abs() > pad && vb.abs() > pad && va.is_sign_negative() != vb.is_sign_negative() {
        cuts.push(bisect(a, b, va, |phase| at(phase, 0)));
    }
}

fn bisect(mut a: f64, mut b: f64, va: f64, at: impl Fn(f64) -> f64) -> f64 {
    for _ in 0..52 {
        let mid = f64::midpoint(a, b);
        let value = at(mid);
        if value == 0.0 || mid == a || mid == b {
            return mid;
        }
        if value.is_sign_negative() == va.is_sign_negative() {
            a = mid;
        } else {
            b = mid;
        }
    }
    f64::midpoint(a, b)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn phases(constant: f64, modes: &[C64]) -> Result<Vec<f64>, OrbitError> {
        let mut cuts = Vec::new();
        append_crossings(constant, modes, &mut cuts)?;
        for cut in &mut cuts {
            if *cut == TAU {
                *cut = 0.0;
            }
        }
        cuts.sort_by(f64::total_cmp);
        cuts.dedup_by(|a, b| (*a - *b).abs() <= MERGE_PHASE);
        Ok(cuts)
    }

    #[test]
    fn resolves_stationary_and_crossing_events_at_the_phase_seam() {
        let cosine = [C64::new(-0.5, 0.0)];
        assert_eq!(phases(1.0, &cosine).unwrap(), [0.0]);
        assert!(phases(1.000_001, &cosine).unwrap().is_empty());
        let level: f64 = 1.0 - 1.0e-10;
        let separation = level.acos();
        let crossings = phases(level, &cosine).unwrap();
        assert_eq!(crossings.len(), 2);
        assert!((crossings[0] - separation).abs() < 1.0e-10);
        assert!((crossings[1] - (TAU - separation)).abs() < 1.0e-10);
        let crossings = phases(0.0, &[C64::new(0.0, -0.5)]).unwrap();
        assert_eq!(crossings.len(), 2);
        assert_eq!(crossings[0], 0.0);
        assert!((crossings[1] - TAU * 0.5).abs() < 1.0e-13);
    }

    #[test]
    fn unresolved_quartic_grazing_refuses() {
        let modes = [C64::new(-1.0, 0.0), C64::new(0.25, 0.0)];
        assert_eq!(phases(1.5, &modes), Err(OrbitError::PhaseEventsUnresolved));
    }

    #[test]
    fn split_projection_preserves_constant_island_exactly() {
        struct Constant;
        impl FallibleOrbitProblem for Constant {
            type Error = core::convert::Infallible;

            fn dim(&self) -> usize {
                1
            }

            fn try_island(
                &mut self,
                _: f64,
                _: &[f64],
                out: &mut [f64],
            ) -> Result<(), Self::Error> {
                out[0] = f64::MAX;
                Ok(())
            }

            fn autonomous(&self) -> bool {
                true
            }
        }
        let pack = Packing {
            d: 1,
            n_harm: 1,
            omega_slot: None,
        };
        let event = IslandPhaseEvent {
            coordinate: 0,
            value: 0.25,
        };
        let mut quadrature = PhaseQuadrature::new(&pack, &[event], 16).unwrap();
        quadrature
            .project(&mut Constant, &pack, &[0.0, 0.5, 0.0], 1.0)
            .unwrap();
        assert_eq!(quadrature.coefficients, [C64::from_re(f64::MAX), C64::ZERO]);
    }
}
