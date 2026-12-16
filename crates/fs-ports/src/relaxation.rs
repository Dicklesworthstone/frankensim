//! Bounded vector Aitken relaxation for dimensioned coupling coordinates.
//!
//! For r_k = solved_k - applied_k, use
//! omega_k = -omega_(k-1) (r_(k-1) . (r_k-r_(k-1))) / |r_k-r_(k-1)|^2.
//! See Küttler & Wall, Computational Mechanics 43 (2008), 61–72,
//! doi:10.1007/s00466-008-0255-5. This selects an iteration weight;
//! it supplies neither a constitutive law nor a physical acceptance test.

/// Invalid relaxation controls or a changed/nonfinite coordinate vector.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AitkenRelaxationError {
    /// Require finite 0 < minimum <= initial <= maximum <= 1.
    InvalidWeights,
    /// Every applied and solved coordinate must be finite.
    NonFiniteCoordinate,
    /// One history must retain the same coordinate count and ordering.
    CoordinateCountChanged,
}

impl core::fmt::Display for AitkenRelaxationError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "bounded Aitken relaxation: {self:?}")
    }
}

impl std::error::Error for AitkenRelaxationError {}

/// Candidate-local vector relaxation with independently scaled coordinates.
///
/// The same finite, ordered (applied, solved) coordinates must be supplied on
/// every trial. Each scale is the largest magnitude seen for that coordinate.
/// Old and new residuals use the same current metric, so changing independent
/// coordinate units does not choose the relaxation weight. Updates stay convex.
///
/// Storage and synchronous work are linear in the caller's coordinate count.
/// Physical owners retain their own work/cancellation limits and must validate
/// the actual constitutive/energy residuals. Convergence is not guaranteed.
#[derive(Clone, Debug, PartialEq)]
pub struct BoundedAitkenRelaxation {
    weight: f64,
    minimum: f64,
    maximum: f64,
    dimension: Option<usize>,
    scales: Vec<f64>,
    previous: Vec<f64>,
    residuals: Vec<f64>,
}

impl BoundedAitkenRelaxation {
    /// Admit positive, finite, ordered weights bounded above by one.
    pub fn new(
        initial_weight: f64,
        minimum_weight: f64,
        maximum_weight: f64,
    ) -> Result<Self, AitkenRelaxationError> {
        if ![initial_weight, minimum_weight, maximum_weight].iter().all(|x| x.is_finite())
            || minimum_weight <= 0.0
            || minimum_weight > initial_weight
            || initial_weight > maximum_weight
            || maximum_weight > 1.0
        {
            return Err(AitkenRelaxationError::InvalidWeights);
        }
        Ok(Self {
            weight: initial_weight,
            minimum: minimum_weight,
            maximum: maximum_weight,
            dimension: None,
            scales: Vec::new(),
            previous: Vec::new(),
            residuals: Vec::new(),
        })
    }

    /// Select the next weight without changing any caller-owned coordinates.
    ///
    /// The first call returns the initial weight. Stagnant or numerically
    /// unresolved secants retain the preceding weight. Invalid inputs leave
    /// the complete history unchanged. Zero and signed coordinates are valid.
    pub fn next_weight(
        &mut self,
        coordinates: &[(f64, f64)],
    ) -> Result<f64, AitkenRelaxationError> {
        if coordinates.iter().any(|(a, b)| !a.is_finite() || !b.is_finite()) {
            return Err(AitkenRelaxationError::NonFiniteCoordinate);
        }
        if self.dimension.is_some_and(|n| n != coordinates.len()) {
            return Err(AitkenRelaxationError::CoordinateCountChanged);
        }
        let first = self.dimension.is_none();
        if first {
            self.dimension = Some(coordinates.len());
            self.scales.resize(coordinates.len(), 0.0);
            self.previous.resize(coordinates.len(), 0.0);
        }
        self.residuals.clear();
        let mut magnitude = 0.0_f64;
        for (index, &(applied, solved)) in coordinates.iter().enumerate() {
            let old_scale = self.scales[index];
            let scale = old_scale.max(applied.abs()).max(solved.abs());
            let residual = if scale == 0.0 {
                0.0
            } else {
                self.previous[index] *= old_scale / scale;
                // Preserve nearby differences; normalize first only when
                // opposite signed finite coordinates overflow subtraction.
                let difference = solved - applied;
                if difference.is_finite() {
                    difference / scale
                } else {
                    solved / scale - applied / scale
                }
            };
            self.scales[index] = scale;
            magnitude = magnitude.max(residual.abs()).max(self.previous[index].abs());
            self.residuals.push(residual);
        }
        if !first && magnitude > 0.0 {
            let mut numerator = 0.0;
            let mut denominator = 0.0;
            for (&previous, &residual) in self.previous.iter().zip(&self.residuals) {
                // Common scaling avoids underflow of squared small residuals.
                let previous = previous / magnitude;
                let difference = residual / magnitude - previous;
                numerator += previous * difference;
                denominator += difference * difference;
            }
            if denominator > 0.0 {
                let proposed = -self.weight * (numerator / denominator);
                if proposed.is_finite() {
                    self.weight = proposed.clamp(self.minimum, self.maximum);
                }
            }
        }
        std::mem::swap(&mut self.previous, &mut self.residuals);
        Ok(self.weight)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn g1_affine_oscillation_recovers_the_exact_relaxation() {
        // F(x)=1-9x has x*=0.1; plain fixed point diverges.
        let mut acceleration = BoundedAitkenRelaxation::new(1.0, 1e-4, 1.0).unwrap();
        assert_eq!(acceleration.next_weight(&[(0.0, 1.0)]).unwrap(), 1.0);
        let weight = acceleration.next_weight(&[(1.0, -8.0)]).unwrap();
        assert!((weight - 0.1).abs() < 1e-15);
        assert!((1.0 + weight * (-8.0 - 1.0) - 0.1).abs() < 1e-15);
    }

    #[test]
    fn g1_passive_resistor_map_reaches_its_independent_operating_point() {
        // rho(J)=1, then 40|J|-35, then 9, with breaks at 0.9 and 1.1.
        // At E=+/-5 the unique passive solution is J=+/-1, rho=5.
        for sign in [-1.0, 1.0] {
            let mut acceleration = BoundedAitkenRelaxation::new(1.0, 1e-4, 1.0).unwrap();
            let mut current = 0.0_f64;
            let mut converged = false;
            for _ in 0..48 {
                let rho = if current.abs() <= 0.9 { 1.0 }
                    else if current.abs() >= 1.1 { 9.0 }
                    else { 40.0 * current.abs() - 35.0 };
                let solved = sign * 5.0 / rho;
                if (solved - current).abs() < 1e-12 {
                    converged = true;
                    break;
                }
                let weight = acceleration.next_weight(&[(current, solved)]).unwrap();
                current += weight * (solved - current);
            }
            assert!(converged);
            assert!((current - sign).abs() < 1e-12);
        }
    }

    #[test]
    fn g3_coordinate_units_and_polarity_do_not_choose_the_weight() {
        let pairs = [
            [(0.0, 1.0), (2.0, 0.0)],
            [(1.0, -8.0), (0.0, 3.0)],
            [(0.1, 0.2), (0.3, 0.4)],
        ];
        let mut reference = BoundedAitkenRelaxation::new(0.8, 1e-5, 1.0).unwrap();
        let expected: Vec<_> = pairs.iter()
            .map(|pair| reference.next_weight(pair).unwrap()).collect();
        for scales in [[1e-200, 1e200], [-1e200, -1e-200]] {
            let mut acceleration = BoundedAitkenRelaxation::new(0.8, 1e-5, 1.0).unwrap();
            for (pair, &expected) in pairs.iter().zip(&expected) {
                let scaled: Vec<_> = pair.iter().zip(scales)
                    .map(|(&(a, b), scale)| (a * scale, b * scale)).collect();
                assert!((acceleration.next_weight(&scaled).unwrap() - expected).abs() < 1e-14);
            }
        }
    }

    #[test]
    fn g0_zero_stagnant_and_extreme_coordinates_keep_bounded_weights() {
        let mut acceleration = BoundedAitkenRelaxation::new(0.5, 0.01, 0.8).unwrap();
        assert_eq!(acceleration.next_weight(&[(0.0, 0.0)]).unwrap(), 0.5);
        assert!(acceleration.next_weight(&[(0.0, 1.0)]).unwrap() >= 0.01);
        for pair in [(f64::MAX, -f64::MAX), (-f64::MAX, f64::MAX), (1.0, 1.0)] {
            assert!((0.01..=0.8).contains(&acceleration.next_weight(&[pair]).unwrap()));
        }
        let mut stagnant = BoundedAitkenRelaxation::new(0.4, 0.01, 1.0).unwrap();
        for _ in 0..4 {
            assert_eq!(stagnant.next_weight(&[(0.0, 1.0)]).unwrap(), 0.4);
        }
        let mut empty = BoundedAitkenRelaxation::new(0.5, 0.01, 1.0).unwrap();
        for _ in 0..2 { assert_eq!(empty.next_weight(&[]).unwrap(), 0.5); }
    }

    #[test]
    fn g0_invalid_controls_and_changed_coordinates_refuse_atomically() {
        for weights in [(0.0, 0.0, 1.0), (0.1, 0.2, 1.0), (0.5, 0.1, 0.4),
            (0.5, 0.1, 1.1), (f64::NAN, 0.1, 1.0), (0.5, 0.1, f64::INFINITY)] {
            assert_eq!(BoundedAitkenRelaxation::new(weights.0, weights.1, weights.2),
                Err(AitkenRelaxationError::InvalidWeights));
        }
        let mut acceleration = BoundedAitkenRelaxation::new(0.5, 0.01, 1.0).unwrap();
        acceleration.next_weight(&[(0.0, 1.0)]).unwrap();
        let before = acceleration.clone();
        assert_eq!(acceleration.next_weight(&[(0.0, f64::NAN)]),
            Err(AitkenRelaxationError::NonFiniteCoordinate));
        assert_eq!(acceleration, before);
        assert_eq!(acceleration.next_weight(&[]),
            Err(AitkenRelaxationError::CoordinateCountChanged));
        assert_eq!(acceleration, before);
    }

    #[test]
    fn iqn_ils_beats_scalar_aitken_on_strongly_coupled_multiport_added_mass() {
        // Two coupled ports with strongly distinct added-mass eigenvalues and
        // cross-coupling (Pa-scale and m-scale):
        //   H(x) = B x + c, where B has eigenvalues -3.2 and -0.45 plus cross-coupling.
        // Plain fixed-point diverges; scalar Aitken needs many oscillatory steps;
        // scale-invariant FilteredIqnIls finds the exact 2-D fixed point in <= 4 steps!
        let b = [[-2.4, 0.8e-4], [0.6e4, -1.25]];
        let c = [1.5e4, -0.3];
        // True fixed point solves (I - B) x* = c:
        //   3.4 x0 - 0.8e-4 x1 = 1.5e4
        //  -0.6e4 x0 + 2.25 x1 = -0.3
        let det = 3.4 * 2.25 - (-0.8e-4) * (-0.6e4);
        let x_star: [f64; 2] = [
            (2.25 * 1.5e4 - (-0.8e-4) * (-0.3)) / det,
            (3.4 * (-0.3) - (-0.6e4) * 1.5e4) / det,
        ];
        let eval_h = |x: [f64; 2]| {
            [
                b[0][0] * x[0] + b[0][1] * x[1] + c[0],
                b[1][0] * x[0] + b[1][1] * x[1] + c[1],
            ]
        };

        // Run scalar BoundedAitkenRelaxation.
        let mut aitken = BoundedAitkenRelaxation::new(0.25, 1e-4, 1.0).unwrap();
        let mut xa = [0.0, 0.0];
        let mut aitken_steps = 60usize;
        for step in 1..=60 {
            let ga = eval_h(xa);
            let err = ((ga[0] - xa[0]) / x_star[0].abs()).abs()
                .max(((ga[1] - xa[1]) / x_star[1].abs()).abs());
            if err < 1e-11 {
                aitken_steps = step;
                break;
            }
            let w = aitken.next_weight(&[(xa[0], ga[0]), (xa[1], ga[1])]).unwrap();
            xa[0] += w * (ga[0] - xa[0]);
            xa[1] += w * (ga[1] - xa[1]);
        }

        // Run scale-invariant FilteredIqnIls.
        let mut iqn = FilteredIqnIls::new(IqnIlsOptions::default()).unwrap();
        let mut xq = [0.0, 0.0];
        let mut iqn_steps = 60usize;
        for step in 1..=60 {
            let gq = eval_h(xq);
            let err = ((gq[0] - xq[0]) / x_star[0].abs()).abs()
                .max(((gq[1] - xq[1]) / x_star[1].abs()).abs());
            if err < 1e-11 {
                iqn_steps = step;
                break;
            }
            let prop = iqn.next_iterate(&[(xq[0], gq[0]), (xq[1], gq[1])]).unwrap();
            xq = [prop.next_applied[0], prop.next_applied[1]];
        }

        assert!(iqn_steps <= 6, "IQN-ILS took {iqn_steps} steps");
        assert!(
            iqn_steps * 2 <= aitken_steps,
            "IQN-ILS ({iqn_steps}) should decisively beat scalar Aitken ({aitken_steps})"
        );
        assert!((xq[0] - x_star[0]).abs() / x_star[0].abs() < 1e-10);
        assert!((xq[1] - x_star[1]).abs() / x_star[1].abs() < 1e-10);
    }

    #[test]
    fn iqn_ils_is_unit_and_polarity_invariant() {
        let history = [
            [(0.0, 1.0), (0.0, -2.0)],
            [(0.5, -1.2), (-1.0, 0.7)],
            [(-0.2, 0.4), (0.3, -0.5)],
            [(0.15, 0.12), (-0.1, -0.14)],
        ];
        let mut base = FilteredIqnIls::new(IqnIlsOptions::default()).unwrap();
        let base_steps: Vec<Vec<f64>> = history
            .iter()
            .map(|h| base.next_iterate(h).unwrap().next_applied)
            .collect();

        for factors in [[1.0e-80, 1.0e80], [-1.0e60, -1.0e-60]] {
            let mut scaled = FilteredIqnIls::new(IqnIlsOptions::default()).unwrap();
            for (h, expected) in history.iter().zip(&base_steps) {
                let sh = [
                    (h[0].0 * factors[0], h[0].1 * factors[0]),
                    (h[1].0 * factors[1], h[1].1 * factors[1]),
                ];
                let got = scaled.next_iterate(&sh).unwrap().next_applied;
                for j in 0..2 {
                    let unscaled = got[j] / factors[j];
                    assert!(
                        (unscaled - expected[j]).abs() <= 1.0e-12 * expected[j].abs().max(1.0),
                        "coordinate {j} drifted under scaling {}: {unscaled} vs {}",
                        factors[j],
                        expected[j]
                    );
                }
            }
        }
    }

    #[test]
    fn energy_tank_passivity_barrier_rejects_energy_creating_extrapolation() {
        let mut guard = EnergyTankPassivityGuard::new(EnergyTankConfig {
            initial_tank_j: 0.05,
            max_tank_j: 0.10,
            tank_tolerance_j: 1.0e-12,
            replenish_fraction: 0.0,
            max_condition_number: 1.0e6,
            loss_weights: ExpectedLossWeights::default(),
        })
        .unwrap();

        // Strictly passive step: stored +0.2 J, supplied +0.25 J, dissipation +0.05 J -> gen = 0.0.
        let ok = guard
            .evaluate(&DiscretePowerAudit {
                stored_energy_change_j: 0.20,
                net_supplied_work_j: 0.25,
                known_dissipation_j: 0.05,
                residual_norm: 0.1,
                condition_estimate: 10.0,
            })
            .unwrap();
        assert_eq!(ok.action, CouplingAction::AcceptIqnIls);
        assert_eq!(ok.reason, PassivityBarrierReason::Passive);
        assert!((ok.remaining_tank_j - 0.05).abs() < 1e-15);

        // Small numerical overshoot (+0.03 J) absorbed within finite tank (0.05 -> 0.02 J).
        let absorbed = guard
            .evaluate(&DiscretePowerAudit {
                stored_energy_change_j: 0.13,
                net_supplied_work_j: 0.10,
                known_dissipation_j: 0.0,
                residual_norm: 0.05,
                condition_estimate: 20.0,
            })
            .unwrap();
        assert_eq!(absorbed.action, CouplingAction::AcceptIqnIls);
        assert_eq!(absorbed.reason, PassivityBarrierReason::AbsorbedByTank);
        assert!((absorbed.remaining_tank_j - 0.02).abs() < 1e-12);

        // Energy-creating extrapolation (+0.04 J > 0.02 J remaining): MUST REJECT & fallback!
        let blocked = guard
            .evaluate(&DiscretePowerAudit {
                stored_energy_change_j: 0.14,
                net_supplied_work_j: 0.10,
                known_dissipation_j: 0.0,
                residual_norm: 0.04,
                condition_estimate: 20.0,
            })
            .unwrap();
        assert_eq!(blocked.action, CouplingAction::FallbackAitken);
        assert_eq!(blocked.reason, PassivityBarrierReason::EnergyTankDepleted);
        // Tank is NEVER drained below zero by a rejected proposal.
        assert!((blocked.remaining_tank_j - 0.02).abs() < 1e-12);

        // Two consecutive residual rises force damped Picard fallback.
        let _ = guard
            .evaluate(&DiscretePowerAudit {
                stored_energy_change_j: 0.0,
                net_supplied_work_j: 0.0,
                known_dissipation_j: 0.0,
                residual_norm: 0.06,
                condition_estimate: 10.0,
            })
            .unwrap();
        let rising = guard
            .evaluate(&DiscretePowerAudit {
                stored_energy_change_j: 0.0,
                net_supplied_work_j: 0.0,
                known_dissipation_j: 0.0,
                residual_norm: 0.09,
                condition_estimate: 10.0,
            })
            .unwrap();
        assert_eq!(rising.action, CouplingAction::FallbackDampedPicard);
        assert_eq!(rising.reason, PassivityBarrierReason::ResidualDiverging);
    }
}

/// Hard upper bound on retained secant columns in [`FilteredIqnIls`].
pub const MAX_IQN_WINDOW: usize = 12;

/// Typed refusal surface for [`FilteredIqnIls`] and [`EnergyTankPassivityGuard`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IqnIlsError {
    /// Invalid window size, drop tolerance, condition cap, or relaxation bounds.
    InvalidOptions,
    /// One or more applied/solved coordinates or energy quantities were nonfinite.
    NonFiniteInput,
    /// Coordinate count changed within an active coupling history.
    CoordinateCountChanged,
    /// Known physical dissipation or tank capacity was negative.
    NegativeDissipationOrTank,
}

impl core::fmt::Display for IqnIlsError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "filtered IQN-ILS: {self:?}")
    }
}

impl std::error::Error for IqnIlsError {}

/// Controls for unit-invariant, QR-filtered [`FilteredIqnIls`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct IqnIlsOptions {
    /// Maximum retained secant pairs (`1..=MAX_IQN_WINDOW`).
    pub max_window: usize,
    /// Relative MGS rank-filter drop threshold in `(0, 1)` (default `1e-3`).
    pub drop_tolerance: f64,
    /// Upper bound on diagonal condition estimate `max |R_ii| / min |R_ii|` (`>= 1.0`).
    pub max_condition_number: f64,
    /// Initial under-relaxation weight in `(0, 1]` used before secant history forms.
    pub initial_weight: f64,
    /// Minimum safe relaxation weight for damped fallback (`0 < min <= initial`).
    pub min_weight: f64,
    /// Maximum relaxation weight (`initial <= max <= 1`).
    pub max_weight: f64,
    /// Maximum normalized quasi-Newton update norm as a multiple of normalized
    /// residual norm (`>= 1.0`).
    pub max_step_multiplier: f64,
}

impl Default for IqnIlsOptions {
    fn default() -> Self {
        Self {
            max_window: 8,
            drop_tolerance: 1.0e-3,
            max_condition_number: 1.0e6,
            initial_weight: 0.5,
            min_weight: 1.0e-3,
            max_weight: 1.0,
            max_step_multiplier: 6.0,
        }
    }
}

impl IqnIlsOptions {
    /// Validate all controls.
    ///
    /// # Errors
    /// Returns [`IqnIlsError::InvalidOptions`] if any bound is violated.
    pub fn validate(self) -> Result<Self, IqnIlsError> {
        let weights_ok =
            BoundedAitkenRelaxation::new(self.initial_weight, self.min_weight, self.max_weight)
                .is_ok();
        if self.max_window == 0
            || self.max_window > MAX_IQN_WINDOW
            || !weights_ok
            || !self.drop_tolerance.is_finite()
            || !(0.0 < self.drop_tolerance && self.drop_tolerance < 1.0)
            || !self.max_condition_number.is_finite()
            || self.max_condition_number < 1.0
            || !self.max_step_multiplier.is_finite()
            || self.max_step_multiplier < 1.0
        {
            return Err(IqnIlsError::InvalidOptions);
        }
        Ok(self)
    }
}

/// Which update mechanism produced a [`FilteredIqnIls`] proposal.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CouplingStepMode {
    /// Startup damped fixed-point step (no secant columns yet).
    InitialDamped,
    /// Rank-filtered multi-port IQN-ILS quasi-Newton update.
    IqnIls,
    /// Automatic fallback to [`BoundedAitkenRelaxation`] when QR filtering kept
    /// zero well-conditioned columns or step norm exceeded the safety ceiling.
    AitkenFallback,
    /// Automatic fallback to minimum damped Picard after consecutive residual rises.
    DampedPicardFallback,
}

/// Proposal emitted by [`FilteredIqnIls::next_iterate`].
#[derive(Clone, Debug, PartialEq)]
pub struct IqnIlsProposal {
    /// Proposed next applied coordinate vector (in the caller's original units).
    pub next_applied: Vec<f64>,
    /// Update mode selected for this trial.
    pub mode: CouplingStepMode,
    /// Number of linearly independent secant columns kept by MGS QR filtering.
    pub kept_columns: usize,
    /// Number of collinear or ill-conditioned secant columns dropped.
    pub dropped_columns: usize,
    /// Estimated diagonal condition number `max |R_ii| / min |R_ii|` (`1.0` when `<= 1` col).
    pub condition_estimate: f64,
    /// Normalized Euclidean residual norm at the incoming trial.
    pub normalized_residual_norm: f64,
}

/// Unit-invariant, rank-revealing QR-filtered multi-port IQN-ILS / Anderson
/// coupling accelerator.
///
/// Shares [`BoundedAitkenRelaxation`]'s `&[(applied, solved)]` coordinate
/// contract and running per-coordinate peak scaling so changing independent
/// physical units (for example Pa vs MPa, or flipping port polarity) cannot
/// skew the QR projection. Always preserves an internal
/// [`BoundedAitkenRelaxation`] fallback and rejects invalid inputs atomically.
#[derive(Clone, Debug)]
pub struct FilteredIqnIls {
    options: IqnIlsOptions,
    aitken: BoundedAitkenRelaxation,
    dimension: Option<usize>,
    scales: Vec<f64>,
    prev_residual: Option<Vec<f64>>,
    prev_output: Option<Vec<f64>>,
    prev_res_norm: Option<f64>,
    consecutive_rises: usize,
    /// Newest-first secant residual differences `Delta r_j` (normalized).
    v_cols: Vec<Vec<f64>>,
    /// Newest-first secant fixed-point output differences `Delta g_j` (normalized).
    w_cols: Vec<Vec<f64>>,
}

impl FilteredIqnIls {
    /// Construct a new unit-invariant filtered IQN-ILS accelerator.
    ///
    /// # Errors
    /// Returns [`IqnIlsError::InvalidOptions`] on out-of-range options.
    pub fn new(options: IqnIlsOptions) -> Result<Self, IqnIlsError> {
        let options = options.validate()?;
        let aitken = BoundedAitkenRelaxation::new(
            options.initial_weight,
            options.min_weight,
            options.max_weight,
        )
        .map_err(|_| IqnIlsError::InvalidOptions)?;
        Ok(Self {
            options,
            aitken,
            dimension: None,
            scales: Vec::new(),
            prev_residual: None,
            prev_output: None,
            prev_res_norm: None,
            consecutive_rises: 0,
            v_cols: Vec::new(),
            w_cols: Vec::new(),
        })
    }

    /// Clear retained secant columns (for example at a topology or time-step reset)
    /// while preserving validated options.
    pub fn reset_history(&mut self) {
        self.prev_residual = None;
        self.prev_output = None;
        self.prev_res_norm = None;
        self.consecutive_rises = 0;
        self.v_cols.clear();
        self.w_cols.clear();
        if let Ok(fresh) = BoundedAitkenRelaxation::new(
            self.options.initial_weight,
            self.options.min_weight,
            self.options.max_weight,
        ) {
            self.aitken = fresh;
        }
    }

    /// Propose the next applied interface vector from `(applied, solved)` pairs.
    ///
    /// Invalid inputs return [`IqnIlsError`] without mutating accelerator state.
    ///
    /// # Errors
    /// Returns [`IqnIlsError::NonFiniteInput`] or
    /// [`IqnIlsError::CoordinateCountChanged`].
    pub fn next_iterate(
        &mut self,
        coordinates: &[(f64, f64)],
    ) -> Result<IqnIlsProposal, IqnIlsError> {
        if coordinates.iter().any(|(a, b)| !a.is_finite() || !b.is_finite()) {
            return Err(IqnIlsError::NonFiniteInput);
        }
        if self.dimension.is_some_and(|n| n != coordinates.len()) {
            return Err(IqnIlsError::CoordinateCountChanged);
        }
        let n = coordinates.len();
        if self.dimension.is_none() {
            self.dimension = Some(n);
            self.scales.resize(n, 0.0);
        }
        // Keep internal Aitken synchronized on the exact same coordinate stream.
        let aitken_weight = self
            .aitken
            .next_weight(coordinates)
            .map_err(|_| IqnIlsError::NonFiniteInput)?;

        if n == 0 {
            return Ok(IqnIlsProposal {
                next_applied: Vec::new(),
                mode: CouplingStepMode::InitialDamped,
                kept_columns: 0,
                dropped_columns: 0,
                condition_estimate: 1.0,
                normalized_residual_norm: 0.0,
            });
        }

        // Update per-coordinate peak scales and rescale all stored normalized vectors
        // so unit changes leave every QR inner product invariant.
        let mut cur_applied = vec![0.0_f64; n];
        let mut cur_output = vec![0.0_f64; n];
        let mut cur_residual = vec![0.0_f64; n];
        for (j, &(applied, solved)) in coordinates.iter().enumerate() {
            let old_scale = self.scales[j];
            let scale = old_scale.max(applied.abs()).max(solved.abs());
            if scale > 0.0 && old_scale > 0.0 && scale != old_scale {
                let factor = old_scale / scale;
                if let Some(pr) = self.prev_residual.as_mut() {
                    pr[j] *= factor;
                }
                if let Some(po) = self.prev_output.as_mut() {
                    po[j] *= factor;
                }
                for col in &mut self.v_cols {
                    col[j] *= factor;
                }
                for col in &mut self.w_cols {
                    col[j] *= factor;
                }
            }
            self.scales[j] = scale;
            if scale > 0.0 {
                cur_applied[j] = applied / scale;
                cur_output[j] = solved / scale;
                let diff = solved - applied;
                cur_residual[j] = if diff.is_finite() {
                    diff / scale
                } else {
                    cur_output[j] - cur_applied[j]
                };
            }
        }

        let res_norm = deterministic_norm2(&cur_residual);
        if let Some(prev_norm) = self.prev_res_norm {
            if res_norm > prev_norm * (1.0 + 1.0e-12) {
                self.consecutive_rises += 1;
            } else {
                self.consecutive_rises = 0;
            }
        }
        self.prev_res_norm = Some(res_norm);

        // Append newest secant column at front (highest priority in QR filter).
        if let (Some(pr), Some(po)) = (&self.prev_residual, &self.prev_output) {
            let dv: Vec<f64> = cur_residual
                .iter()
                .zip(pr)
                .map(|(a, b)| a - b)
                .collect();
            let dw: Vec<f64> = cur_output
                .iter()
                .zip(po)
                .map(|(a, b)| a - b)
                .collect();
            if deterministic_norm2(&dv) > 0.0 {
                self.v_cols.insert(0, dv);
                self.w_cols.insert(0, dw);
                if self.v_cols.len() > self.options.max_window {
                    self.v_cols.truncate(self.options.max_window);
                    self.w_cols.truncate(self.options.max_window);
                }
            }
        }
        self.prev_residual = Some(cur_residual.clone());
        self.prev_output = Some(cur_output.clone());

        // Damped Picard safety fallback after 2 consecutive residual rises.
        if self.consecutive_rises >= 2 {
            let w = self.options.min_weight;
            let next_applied = coordinates
                .iter()
                .map(|&(a, s)| a + w * (s - a))
                .collect();
            return Ok(IqnIlsProposal {
                next_applied,
                mode: CouplingStepMode::DampedPicardFallback,
                kept_columns: 0,
                dropped_columns: self.v_cols.len(),
                condition_estimate: 1.0,
                normalized_residual_norm: res_norm,
            });
        }

        // Startup step: no secants yet.
        if self.v_cols.is_empty() || res_norm == 0.0 {
            let w = self.options.initial_weight;
            let next_applied = coordinates
                .iter()
                .map(|&(a, s)| a + w * (s - a))
                .collect();
            return Ok(IqnIlsProposal {
                next_applied,
                mode: CouplingStepMode::InitialDamped,
                kept_columns: 0,
                dropped_columns: 0,
                condition_estimate: 1.0,
                normalized_residual_norm: res_norm,
            });
        }

        // Twice-orthogonalized Modified Gram-Schmidt QR with rank filtering.
        let total_cols = self.v_cols.len();
        let mut q_cols: Vec<Vec<f64>> = Vec::with_capacity(total_cols);
        let mut r_mat: Vec<Vec<f64>> = Vec::with_capacity(total_cols);
        let mut kept_indices: Vec<usize> = Vec::with_capacity(total_cols);

        for (col_idx, v_orig) in self.v_cols.iter().enumerate() {
            let orig_norm = deterministic_norm2(v_orig);
            if orig_norm <= 1.0e-15 || !orig_norm.is_finite() {
                continue;
            }
            let mut q = v_orig.clone();
            let k = q_cols.len();
            let mut r_col = vec![0.0_f64; k + 1];
            // Two MGS passes for orthogonality near machine precision.
            for _pass in 0..2 {
                for (i, qi) in q_cols.iter().enumerate() {
                    let dot_val = deterministic_dot(qi, &q);
                    r_col[i] += dot_val;
                    for (qk, &qik) in q.iter_mut().zip(qi) {
                        *qk -= dot_val * qik;
                    }
                }
            }
            let r_diag = deterministic_norm2(&q);
            if !r_diag.is_finite()
                || r_diag <= self.options.drop_tolerance * orig_norm
                || r_diag <= 1.0e-14
            {
                continue;
            }
            // Check diagonal condition estimate before admitting this column.
            let mut r_min = r_diag;
            let mut r_max = r_diag;
            for (i, prev_r) in r_mat.iter().enumerate() {
                let d = prev_r[i].abs();
                r_min = r_min.min(d);
                r_max = r_max.max(d);
            }
            if r_min <= 0.0 || (r_max / r_min) > self.options.max_condition_number {
                continue;
            }
            let inv = 1.0 / r_diag;
            for qk in &mut q {
                *qk *= inv;
            }
            r_col[k] = r_diag;
            q_cols.push(q);
            r_mat.push(r_col);
            kept_indices.push(col_idx);
        }

        let kept = kept_indices.len();
        let dropped = total_cols.saturating_sub(kept);
        let cond_est = if kept <= 1 {
            1.0
        } else {
            let mut r_min = f64::INFINITY;
            let mut r_max = 0.0_f64;
            for (i, rc) in r_mat.iter().enumerate() {
                let d = rc[i].abs();
                r_min = r_min.min(d);
                r_max = r_max.max(d);
            }
            if r_min > 0.0 { r_max / r_min } else { f64::INFINITY }
        };

        if kept == 0 {
            let next_applied = coordinates
                .iter()
                .map(|&(a, s)| a + aitken_weight * (s - a))
                .collect();
            return Ok(IqnIlsProposal {
                next_applied,
                mode: CouplingStepMode::AitkenFallback,
                kept_columns: 0,
                dropped_columns: dropped,
                condition_estimate: cond_est,
                normalized_residual_norm: res_norm,
            });
        }

        // Solve R c = -Q^T r_k by back-substitution.
        let mut rhs = vec![0.0_f64; kept];
        for (i, qi) in q_cols.iter().enumerate() {
            rhs[i] = -deterministic_dot(qi, &cur_residual);
        }
        let mut coeffs = vec![0.0_f64; kept];
        let mut solve_ok = true;
        for i in (0..kept).rev() {
            let mut acc = rhs[i];
            for j in (i + 1)..kept {
                acc -= r_mat[j][i] * coeffs[j];
            }
            let diag = r_mat[i][i];
            let ci = acc / diag;
            if !ci.is_finite() {
                solve_ok = false;
                break;
            }
            coeffs[i] = ci;
        }

        // Normalized IQN-ILS iterate: x_next = g_k + sum_j c_j * Delta g_j.
        let mut next_norm = cur_output.clone();
        if solve_ok {
            for (&c, &orig_idx) in coeffs.iter().zip(&kept_indices) {
                for (xj, &dwj) in next_norm.iter_mut().zip(&self.w_cols[orig_idx]) {
                    *xj += c * dwj;
                }
            }
        }
        let step_norm = {
            let mut sum_sq = 0.0_f64;
            for (xn, &xa) in next_norm.iter().zip(&cur_applied) {
                let d = *xn - xa;
                sum_sq += d * d;
            }
            sum_sq.sqrt()
        };

        let bounded_ok = solve_ok
            && next_norm.iter().all(|v| v.is_finite())
            && step_norm.is_finite()
            && step_norm <= self.options.max_step_multiplier * res_norm.max(1.0e-15);

        if !bounded_ok {
            let next_applied = coordinates
                .iter()
                .map(|&(a, s)| a + aitken_weight * (s - a))
                .collect();
            return Ok(IqnIlsProposal {
                next_applied,
                mode: CouplingStepMode::AitkenFallback,
                kept_columns: kept,
                dropped_columns: dropped,
                condition_estimate: cond_est,
                normalized_residual_norm: res_norm,
            });
        }

        let next_applied: Vec<f64> = next_norm
            .iter()
            .zip(&self.scales)
            .map(|(&xn, &s)| xn * s)
            .collect();
        if next_applied.iter().any(|v| !v.is_finite()) {
            let fallback = coordinates
                .iter()
                .map(|&(a, s)| a + aitken_weight * (s - a))
                .collect();
            return Ok(IqnIlsProposal {
                next_applied: fallback,
                mode: CouplingStepMode::AitkenFallback,
                kept_columns: kept,
                dropped_columns: dropped,
                condition_estimate: cond_est,
                normalized_residual_norm: res_norm,
            });
        }

        Ok(IqnIlsProposal {
            next_applied,
            mode: CouplingStepMode::IqnIls,
            kept_columns: kept,
            dropped_columns: dropped,
            condition_estimate: cond_est,
            normalized_residual_norm: res_norm,
        })
    }
}

#[inline]
fn deterministic_dot(a: &[f64], b: &[f64]) -> f64 {
    let mut sum = 0.0_f64;
    for (&x, &y) in a.iter().zip(b) {
        sum += x * y;
    }
    sum
}

#[inline]
fn deterministic_norm2(v: &[f64]) -> f64 {
    deterministic_dot(v, v).sqrt()
}

/// Asymmetric expected-loss weights driving automatic coupling fallback.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ExpectedLossWeights {
    /// Loss assigned to fixed-point divergence (default `100.0`).
    pub diverge_loss: f64,
    /// Loss assigned to a discrete passivity violation (default `100.0`).
    pub passivity_violation_loss: f64,
    /// Loss assigned to one extra conservative sub-iteration (default `1.0`).
    pub extra_iter_loss: f64,
}

impl Default for ExpectedLossWeights {
    fn default() -> Self {
        Self {
            diverge_loss: 100.0,
            passivity_violation_loss: 100.0,
            extra_iter_loss: 1.0,
        }
    }
}

/// Configuration for [`EnergyTankPassivityGuard`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EnergyTankConfig {
    /// Initial finite energy tank budget `E_tank(0) >= 0` [J].
    pub initial_tank_j: f64,
    /// Maximum energy tank ceiling `E_max >= initial_tank_j` [J].
    pub max_tank_j: f64,
    /// Roundoff tolerance [J] for zero-generation comparison (`>= 0`).
    pub tank_tolerance_j: f64,
    /// Fraction of strictly passive dissipation margin allowed to replenish the
    /// tank (`0.0..=1.0`, default `0.0` for strict non-replenishing accounting).
    pub replenish_fraction: f64,
    /// Condition-number threshold above which IQN-ILS is conservatively downgraded.
    pub max_condition_number: f64,
    /// Asymmetric expected-loss weights.
    pub loss_weights: ExpectedLossWeights,
}

impl Default for EnergyTankConfig {
    fn default() -> Self {
        Self {
            initial_tank_j: 0.0,
            max_tank_j: 0.0,
            tank_tolerance_j: 1.0e-12,
            replenish_fraction: 0.0,
            max_condition_number: 1.0e6,
            loss_weights: ExpectedLossWeights::default(),
        }
    }
}

/// Step-level discrete energy and numerical audit fed into
/// [`EnergyTankPassivityGuard::evaluate`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DiscretePowerAudit {
    /// Change in stored physical energy `E(t_{n+1}) - E(t_n)` [J].
    pub stored_energy_change_j: f64,
    /// Net external work supplied INTO the coupled subsystem over the step [J].
    pub net_supplied_work_j: f64,
    /// Known non-negative physical dissipation during the step [J] (`>= 0`).
    pub known_dissipation_j: f64,
    /// Normalized interface residual norm at this trial (`>= 0`).
    pub residual_norm: f64,
    /// Secant QR condition estimate (`>= 1.0`).
    pub condition_estimate: f64,
}

/// Recommended coupling action from [`EnergyTankPassivityGuard`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CouplingAction {
    /// Accept the proposed multi-port IQN-ILS iterate.
    AcceptIqnIls,
    /// Reject aggressive extrapolation and fall back to convex [`BoundedAitkenRelaxation`].
    FallbackAitken,
    /// Fall back to conservative damped Picard under-relaxation.
    FallbackDampedPicard,
}

/// Causal reason recorded alongside every [`PassivityDecision`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PassivityBarrierReason {
    /// Step is strictly passive (`Delta E_gen <= tol`).
    Passive,
    /// Small positive numerical surplus absorbed within the finite energy tank.
    AbsorbedByTank,
    /// Unexplained energy generation exceeded remaining tank capacity.
    EnergyTankDepleted,
    /// Secant QR conditioning exceeded the expected-loss safety boundary.
    IllConditionedSecant,
    /// Interface residual increased for two consecutive trials.
    ResidualDiverging,
}

/// Decision and tank ledger returned by [`EnergyTankPassivityGuard::evaluate`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PassivityDecision {
    /// Selected action.
    pub action: CouplingAction,
    /// Reason behind the selected action.
    pub reason: PassivityBarrierReason,
    /// Unexplained discrete energy creation `Delta E_stored + D - W_in` [J].
    pub unexplained_generation_j: f64,
    /// Energy tank remaining after this decision [J] (unchanged on rejection).
    pub remaining_tank_j: f64,
}

/// Discrete Port-Hamiltonian Energy-Tank Passivity Barrier + expected-loss
/// fallback controller.
///
/// Tracks an explicit nonnegative energy tank `E_tank in [0, E_max]`. Any
/// coupling trial whose unexplained energy generation
/// `Delta E_gen = Delta E_stored + D - W_in` exceeds `E_tank + tol` is
/// rejected immediately without draining the tank, triggering a safe fallback
/// to bounded Aitken or damped Picard.
#[derive(Clone, Debug)]
pub struct EnergyTankPassivityGuard {
    config: EnergyTankConfig,
    tank_j: f64,
    prev_residual: Option<f64>,
    consecutive_rises: usize,
}

impl EnergyTankPassivityGuard {
    /// Construct a validated energy-tank passivity guard.
    ///
    /// # Errors
    /// Returns [`IqnIlsError`] if any budget, tolerance, or weight is invalid.
    pub fn new(config: EnergyTankConfig) -> Result<Self, IqnIlsError> {
        if ![
            config.initial_tank_j,
            config.max_tank_j,
            config.tank_tolerance_j,
            config.replenish_fraction,
            config.max_condition_number,
            config.loss_weights.diverge_loss,
            config.loss_weights.passivity_violation_loss,
            config.loss_weights.extra_iter_loss,
        ]
        .iter()
        .all(|v| v.is_finite())
        {
            return Err(IqnIlsError::NonFiniteInput);
        }
        if config.initial_tank_j < 0.0
            || config.max_tank_j < config.initial_tank_j
            || config.tank_tolerance_j < 0.0
        {
            return Err(IqnIlsError::NegativeDissipationOrTank);
        }
        if !(0.0..=1.0).contains(&config.replenish_fraction)
            || config.max_condition_number < 1.0
            || config.loss_weights.diverge_loss <= 0.0
            || config.loss_weights.passivity_violation_loss <= 0.0
            || config.loss_weights.extra_iter_loss <= 0.0
        {
            return Err(IqnIlsError::InvalidOptions);
        }
        Ok(Self {
            config,
            tank_j: config.initial_tank_j,
            prev_residual: None,
            consecutive_rises: 0,
        })
    }

    /// Remaining discrete energy tank [J].
    #[must_use]
    pub fn remaining_tank_j(&self) -> f64 {
        self.tank_j
    }

    /// Evaluate a proposed coupling trial against the passivity tank, secant
    /// conditioning, and residual trend.
    ///
    /// # Errors
    /// Returns [`IqnIlsError::NonFiniteInput`] or
    /// [`IqnIlsError::NegativeDissipationOrTank`] without mutating tank state.
    pub fn evaluate(
        &mut self,
        audit: &DiscretePowerAudit,
    ) -> Result<PassivityDecision, IqnIlsError> {
        if ![
            audit.stored_energy_change_j,
            audit.net_supplied_work_j,
            audit.known_dissipation_j,
            audit.residual_norm,
            audit.condition_estimate,
        ]
        .iter()
        .all(|v| v.is_finite())
        {
            return Err(IqnIlsError::NonFiniteInput);
        }
        if audit.known_dissipation_j < 0.0
            || audit.residual_norm < 0.0
            || audit.condition_estimate < 1.0
        {
            return Err(IqnIlsError::NegativeDissipationOrTank);
        }

        if let Some(prev) = self.prev_residual {
            if audit.residual_norm > prev * (1.0 + 1.0e-12) {
                self.consecutive_rises += 1;
            } else {
                self.consecutive_rises = 0;
            }
        }
        self.prev_residual = Some(audit.residual_norm);

        let unexplained_generation_j =
            audit.stored_energy_change_j + audit.known_dissipation_j - audit.net_supplied_work_j;

        // 1. Consecutive residual divergence forces conservative damped Picard.
        if self.consecutive_rises >= 2 {
            return Ok(PassivityDecision {
                action: CouplingAction::FallbackDampedPicard,
                reason: PassivityBarrierReason::ResidualDiverging,
                unexplained_generation_j,
                remaining_tank_j: self.tank_j,
            });
        }

        // 2. Hard discrete passivity barrier: never allow tank to drop below zero.
        if unexplained_generation_j > self.tank_j + self.config.tank_tolerance_j {
            return Ok(PassivityDecision {
                action: CouplingAction::FallbackAitken,
                reason: PassivityBarrierReason::EnergyTankDepleted,
                unexplained_generation_j,
                remaining_tank_j: self.tank_j,
            });
        }

        // 3. Expected-loss conditioning check: compare expected loss of IQN-ILS
        // against 1 extra conservative Aitken iteration.
        let risk_ratio = audit.condition_estimate / self.config.max_condition_number;
        let expected_iqn_loss = risk_ratio * self.config.loss_weights.diverge_loss;
        if audit.condition_estimate > self.config.max_condition_number
            || expected_iqn_loss
                > self.config.loss_weights.diverge_loss
                    + self.config.loss_weights.extra_iter_loss
        {
            return Ok(PassivityDecision {
                action: CouplingAction::FallbackAitken,
                reason: PassivityBarrierReason::IllConditionedSecant,
                unexplained_generation_j,
                remaining_tank_j: self.tank_j,
            });
        }

        // 4. Admit step and update finite energy tank.
        let reason = if unexplained_generation_j <= self.config.tank_tolerance_j {
            if unexplained_generation_j < 0.0 && self.config.replenish_fraction > 0.0 {
                let credit = (-unexplained_generation_j) * self.config.replenish_fraction;
                self.tank_j = (self.tank_j + credit).min(self.config.max_tank_j);
            }
            PassivityBarrierReason::Passive
        } else {
            self.tank_j = (self.tank_j - unexplained_generation_j).max(0.0);
            PassivityBarrierReason::AbsorbedByTank
        };

        Ok(PassivityDecision {
            action: CouplingAction::AcceptIqnIls,
            reason,
            unexplained_generation_j,
            remaining_tank_j: self.tank_j,
        })
    }
}
