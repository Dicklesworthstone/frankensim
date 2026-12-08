//! Simultaneous directional impulses by exact work-conjugate coordinates.
//!
//! Each physical tangent ellipse is mapped to the original scalar Coulomb
//! disk. With p=B*q and v'=B^T*v, the COMPLETE mobility becomes B^T*W*B.
//! Normal/tangent and intercontact blocks stay coupled in the same original
//! non-associated solver; no normal dilation or sequential impulse clipping
//! is introduced. Original-coordinate law, kinematics and work are admitted
//! independently before returning a candidate.
//!
//! A single zero coefficient gives exact free slip along that principal axis.
//! Its zero impulse-map column uses a decoupled auxiliary coordinate in the
//! disk solve; the Coulomb law forces that auxiliary impulse to zero. No small
//! physical traction or compliance is introduced. Original physical mobility is
//! admitted separately before a singular map can hide any invalid direction.
//! Native determinacy evidence remains explicitly in transformed coordinates;
//! its weights and PSD witness vectors are not physical-basis quantities.
//! No timestep, contact pressure or impact-heat allocation is inferred.

use super::*;
use fs_math::{dd::Dd, det};

/// Caller-declared instantaneous ellipse in the original contact tangent frame.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EllipticFriction {
    pub coefficients_mu: [f64; 2],
    /// First principal direction; finite nonzero input is normalized.
    pub principal_axis: [f64; 2],
}

/// Original geometry and normal law, with one explicit directional impulse law.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EllipticFrictionalContact {
    pub id: u64,
    pub gap: f64,
    pub activation_tolerance: f64,
    pub relative_velocity: [f64; 3],
    pub normal_law: NormalVelocityLaw,
    pub friction: EllipticFriction,
}
impl From<FrictionalContact> for EllipticFrictionalContact {
    fn from(c: FrictionalContact) -> Self {
        Self {
            id: c.id,
            gap: c.gap,
            activation_tolerance: c.activation_tolerance,
            relative_velocity: c.relative_velocity,
            normal_law: c.normal_law,
            friction: EllipticFriction {
                coefficients_mu: [c.friction_coefficient; 2],
                principal_axis: [1.0, 0.0],
            },
        }
    }
}

/// Explicit basis/scaling for the unchanged native solver result.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EllipticContactCoordinates {
    /// A in physical p_t=A*q_t and native v'_t=A^T*v_t.
    /// Normal coordinates are unchanged. Equal coefficients use exact identity.
    pub tangent_impulse_map: [[f64; 2]; 2],
    /// Original scalar disk radius is this coefficient times normal impulse.
    pub scalar_friction_coefficient: f64,
    /// Decoupled auxiliary mobility [kg^-1] in each principal tangent coordinate.
    /// Nonzero only at a zero impulse-map column for one-axis free slip. Its
    /// exact impulse is zero; it contributes no physical inertia or traction.
    pub auxiliary_tangent_mobility: [f64; 2],
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct EllipticContactResiduals {
    pub normal_impulse_violation: f64,
    pub normal_velocity_violation: f64,
    pub normal_complementarity: f64,
    /// max(mu) times excess of the ORIGINAL principal impulse gauge over p_n.
    pub ellipse_impulse_violation: f64,
    pub sliding_impulse_residual: f64,
    pub tangential_duality_gap: f64,
    pub maximum_velocity_residual_m_s: f64,
    pub coordinate_work_residual_j: f64,
}

/// Physical quantities are in original caller contact order and coordinates.
#[derive(Clone, Debug, PartialEq)]
pub struct EllipticFrictionalContactResult {
    pub impulses: Vec<[f64; 3]>,
    pub relative_velocities_after: Vec<[f64; 3]>,
    pub normal_targets: Vec<f64>,
    pub active_indices: Vec<usize>,
    pub relative_work: f64,
    pub dissipated_energy: f64,
    pub passivity_residual: f64,
    pub residuals: EllipticContactResiduals,
    /// Unchanged native result, INCLUDING its proof vectors, in q/v' coordinates.
    pub transformed: FrictionalContactResult,
    pub coordinates: Vec<EllipticContactCoordinates>,
    /// Records the conservative velocity tolerance used in native coordinates.
    pub transformed_config: FrictionalContactConfig,
}

#[derive(Debug)]
pub enum EllipticFrictionalContactError {
    Configuration(FrictionalContactError),
    Invalid(&'static str),
    /// Supplied contact count exceeds the caller's `maximum_contacts` budget.
    ContactBudgetExceeded {
        /// Supplied contact count.
        demand: usize,
        /// Caller-declared `maximum_contacts` ceiling.
        budget: usize,
    },
    /// The ORIGINAL physical mobility failed admission before a singular map.
    OriginalMobility(FrictionalContactError),
    /// Candidate impulses or determinacy diagnostics inside error use q/v';
    /// the supplied coordinates identify their physical interpretation.
    Transformed {
        error: FrictionalContactError,
        coordinates: Vec<EllipticContactCoordinates>,
    },
    NonFinite,
    ResidualNotSatisfied(EllipticContactResiduals),
    EnergyIncrease {
        work: f64,
        allowed: f64,
    },
    Cancelled,
}
impl core::fmt::Display for EllipticFrictionalContactError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "simultaneous elliptic contact: {self:?}")
    }
}
impl std::error::Error for EllipticFrictionalContactError {}

#[derive(Clone, Copy)]
struct Prepared {
    coordinates: EllipticContactCoordinates,
    axis: [f64; 2],
    ratios: [f64; 2],
    inverse_velocity: [[f64; 2]; 2],
    minimum_scale: f64,
    free_axis: Option<usize>,
}
impl Prepared {
    fn new(friction: EllipticFriction) -> Result<Self, EllipticFrictionalContactError> {
        use EllipticFrictionalContactError as E;
        let mu = friction.coefficients_mu;
        let axis = friction.principal_axis;
        if mu.into_iter().any(|v| !v.is_finite() || v < 0.0)
            || axis.into_iter().any(|v| !v.is_finite())
        {
            return Err(E::Invalid(
                "finite nonnegative coefficients and texture required",
            ));
        }
        let scale = axis[0].abs().max(axis[1].abs());
        if scale == 0.0 {
            return Err(E::Invalid("nonzero texture direction required"));
        }
        let normalized = axis.map(|v| v / scale);
        let length = det::hypot(normalized[0], normalized[1]);
        let axis = normalized.map(|v| v / length);
        let reference = mu[0].max(mu[1]);
        let identity = [[1.0, 0.0], [0.0, 1.0]];
        if mu[0] == mu[1] {
            return Ok(Self {
                coordinates: EllipticContactCoordinates {
                    tangent_impulse_map: identity,
                    scalar_friction_coefficient: reference,
                    auxiliary_tangent_mobility: [0.0; 2],
                },
                axis,
                ratios: [1.0; 2],
                inverse_velocity: identity,
                minimum_scale: 1.0,
                free_axis: None,
            });
        }
        let ratios = mu.map(|v| v / reference);
        if ratios
            .into_iter()
            .enumerate()
            .any(|(i, v)| !v.is_finite() || (mu[i] > 0.0 && v <= 0.0))
        {
            return Err(E::Invalid(
                "representable positive directional ratios required",
            ));
        }
        let free_axis = mu.iter().position(|&v| v == 0.0);
        let [c, s] = axis;
        let map = [
            [c * ratios[0], -s * ratios[1]],
            [s * ratios[0], c * ratios[1]],
        ];
        let length2 = c * c + s * s;
        let inverse = if free_axis.is_some() {
            identity
        } else {
            [
                [c / (ratios[0] * length2), -s / (ratios[1] * length2)],
                [s / (ratios[0] * length2), c / (ratios[1] * length2)],
            ]
        };
        if inverse.iter().flatten().any(|v| !v.is_finite()) {
            return Err(E::Invalid(
                "representable inverse directional coordinates required",
            ));
        }
        Ok(Self {
            coordinates: EllipticContactCoordinates {
                tangent_impulse_map: map,
                scalar_friction_coefficient: reference,
                auxiliary_tangent_mobility: [0.0; 2],
            },
            axis,
            ratios,
            inverse_velocity: inverse,
            minimum_scale: ratios.into_iter().filter(|&v| v > 0.0).fold(1.0, f64::min),
            free_axis,
        })
    }
    fn block(self) -> [[f64; 3]; 3] {
        let a = self.coordinates.tangent_impulse_map;
        [
            [1.0, 0.0, 0.0],
            [0.0, a[0][0], a[0][1]],
            [0.0, a[1][0], a[1][1]],
        ]
    }
    fn impulse(self, q: [f64; 3]) -> [f64; 3] {
        let a = self.coordinates.tangent_impulse_map;
        [
            q[0],
            a[0][0] * q[1] + a[0][1] * q[2],
            a[1][0] * q[1] + a[1][1] * q[2],
        ]
    }
    fn velocity(self, v: [f64; 3]) -> [f64; 3] {
        let a = self.coordinates.tangent_impulse_map;
        [
            v[0],
            a[0][0] * v[1] + a[1][0] * v[2],
            a[0][1] * v[1] + a[1][1] * v[2],
        ]
    }
}

/// Reuse the original coupled contact solve on one complete work-preserving map.
///
/// Nonnegative principal coefficients include exact one-axis free slip and the
/// both-zero frictionless limit. No epsilon traction is introduced. Equal
/// coefficients use the original scalar coordinates exactly. A collapsed
/// ellipse uses one decoupled auxiliary disk coordinate whose law forces its
/// impulse to zero; original mobility admission and physical audits still apply.
/// The complete row-major 3N-by-3N mobility is transformed without dropping
/// normal/shear or cross-contact blocks. Original work/evaluation/contact
/// budgets remain bounded; coordinate transforms poll at each contact row.
///
/// Native velocity tolerance is tightened by the smallest tangent scale, so a
/// transformed near-zero slip cannot conceal resolved original physical slip.
/// Impulse maps have operator norm at most one; work is invariant. Independent
/// original-coordinate residuals still decide final physical acceptance.
pub fn solve_elliptic_frictional_contacts(
    contacts: &[EllipticFrictionalContact],
    delassus: &[f64],
    config: FrictionalContactConfig,
    mut cancelled: impl FnMut() -> bool,
) -> Result<EllipticFrictionalContactResult, EllipticFrictionalContactError> {
    use EllipticFrictionalContactError as E;
    poll(&mut cancelled)?;
    super::validate_config(config).map_err(E::Configuration)?;
    let effective = config.effective_tolerances().map_err(E::Configuration)?;
    let n = contacts.len();
    if n > config.maximum_contacts {
        return Err(E::ContactBudgetExceeded {
            demand: n,
            budget: config.maximum_contacts,
        });
    }
    let d = 3 * n;
    if delassus.len() != d * d || delassus.iter().any(|v| !v.is_finite()) {
        return Err(E::Invalid(
            "bounded contact count and finite complete mobility required",
        ));
    }
    let mut order: Vec<_> = (0..n).collect();
    order.sort_unstable_by_key(|&i| contacts[i].id);
    if order
        .windows(2)
        .any(|pair| contacts[pair[0]].id == contacts[pair[1]].id)
    {
        return Err(E::Invalid("duplicate contact ID"));
    }
    let mut prepared = Vec::with_capacity(n);
    let mut native_contacts = Vec::with_capacity(n);
    let mut minimum_scale = 1.0_f64;
    for c in contacts {
        poll(&mut cancelled)?;
        let p = Prepared::new(c.friction)?;
        minimum_scale = minimum_scale.min(p.minimum_scale);
        native_contacts.push(FrictionalContact {
            id: c.id,
            gap: c.gap,
            activation_tolerance: c.activation_tolerance,
            relative_velocity: p.velocity(c.relative_velocity),
            normal_law: c.normal_law,
            friction_coefficient: p.coordinates.scalar_friction_coefficient,
        });
        prepared.push(p);
    }
    let mut coordinates: Vec<_> = prepared.iter().map(|p| p.coordinates).collect();
    let mut transformed_config = config;
    transformed_config.velocity_tolerance *= minimum_scale;
    if !transformed_config.velocity_tolerance.is_finite()
        || transformed_config.velocity_tolerance <= 0.0
    {
        return Err(E::Invalid(
            "representable transformed velocity tolerance required",
        ));
    }
    let identity = [[1.0, 0.0], [0.0, 1.0]];
    let mut matrix = if coordinates
        .iter()
        .all(|c| c.tangent_impulse_map == identity)
    {
        delassus.to_vec()
    } else {
        congruence(delassus, &prepared, &order, &mut cancelled)?
    };
    if prepared.iter().any(|p| p.free_axis.is_some()) {
        admit_original_mobility(contacts, delassus, &order, config, &mut cancelled)?;
        for (i, p) in prepared.iter().enumerate() {
            poll(&mut cancelled)?;
            if let Some(axis) = p.free_axis {
                if contacts[i].gap > contacts[i].activation_tolerance {
                    continue;
                }
                let auxiliary = 3 * i + 1 + axis;
                let physical = 3 * i + 2 - axis;
                let scale = matrix[physical * d + physical];
                if !scale.is_finite() || scale <= 0.0 {
                    return Err(E::Invalid("resolved resisting-axis mobility required"));
                }
                // The zero column of B makes this entire row/column zero.
                // Set only its auxiliary diagonal. v_aux=scale*q_aux with
                // zero incoming speed forces q_aux=0: in stick v_aux=0; in
                // slide q_aux=-mu*pn*v_aux/|v_t| has the opposite sign.
                matrix[auxiliary * d + auxiliary] = scale;
                coordinates[i].auxiliary_tangent_mobility[axis] = scale;
            }
        }
    }
    let transformed = match solve_frictional_contacts(
        &native_contacts,
        &matrix,
        transformed_config,
        &mut cancelled,
    ) {
        Ok(result) => result,
        Err(FrictionalContactError::Cancelled) => return Err(E::Cancelled),
        Err(error) => return Err(E::Transformed { error, coordinates }),
    };
    poll(&mut cancelled)?;
    let impulses: Vec<_> = prepared
        .iter()
        .zip(&transformed.impulses)
        .map(|(p, &q)| p.impulse(q))
        .collect();
    let mut velocities: Vec<_> = contacts.iter().map(|c| c.relative_velocity).collect();
    let mut work = Dd::ZERO;
    let mut work_scale = Dd::ZERO;
    for &i in &order {
        poll(&mut cancelled)?;
        for a in 0..3 {
            let before = Dd::from_f64(contacts[i].relative_velocity[a]);
            let mut velocity = before;
            for &j in &transformed.active_indices {
                for b in 0..3 {
                    velocity = crate::multicontact::add_product(
                        velocity,
                        delassus[(3 * i + a) * d + 3 * j + b],
                        impulses[j][b],
                    );
                }
            }
            checked(velocity.lo)?;
            velocities[i][a] = checked(velocity.to_f64())?;
            let midpoint = before * Dd::from_f64(0.5) + velocity * Dd::from_f64(0.5);
            let term = Dd::from_f64(impulses[i][a]) * midpoint;
            work = work + term;
            work_scale = work_scale + term.abs();
        }
    }
    if impulses
        .iter()
        .chain(&velocities)
        .flatten()
        .any(|v| !v.is_finite())
    {
        return Err(E::NonFinite);
    }
    let mut residuals = EllipticContactResiduals::default();
    for &i in &order {
        poll(&mut cancelled)?;
        let qv = transformed.relative_velocities_after[i];
        let diff = if prepared[i].free_axis.is_some() {
            // Free-slip speed is obtained from the ORIGINAL complete W*p,
            // including normal/traction coupling. Only the physical image
            // has a transformed counterpart; the auxiliary speed must vanish.
            let physical = prepared[i].velocity(velocities[i]);
            [0, 1, 2].map(|a| physical[a] - qv[a])
        } else {
            let inv = prepared[i].inverse_velocity;
            let predicted = [
                qv[0],
                inv[0][0] * qv[1] + inv[0][1] * qv[2],
                inv[1][0] * qv[1] + inv[1][1] * qv[2],
            ];
            [0, 1, 2].map(|a| velocities[i][a] - predicted[a])
        };
        residuals.maximum_velocity_residual_m_s =
            residuals.maximum_velocity_residual_m_s.max(norm3(diff)?);
    }
    for &i in &transformed.active_indices {
        poll(&mut cancelled)?;
        physical_law(
            contacts[i],
            prepared[i],
            impulses[i],
            velocities[i],
            transformed.normal_targets[i],
            config,
            &mut residuals,
        )?;
    }
    checked(work.lo)?;
    checked(work_scale.lo)?;
    residuals.coordinate_work_residual_j =
        checked((work - Dd::from_f64(transformed.relative_work)).to_f64())?;
    let work = checked(work.to_f64())?;
    let work_scale = checked(work_scale.to_f64())?;
    let work_allowance =
        checked(effective.energy_tolerance + 128.0 * f64::EPSILON * work_scale)?;
    if residuals.normal_impulse_violation > effective.impulse_tolerance
        || residuals.normal_velocity_violation > config.velocity_tolerance
        || residuals.normal_complementarity > effective.complementarity_tolerance
        || residuals.ellipse_impulse_violation > effective.impulse_tolerance
        || residuals.sliding_impulse_residual > effective.impulse_tolerance
        || residuals.tangential_duality_gap > effective.complementarity_tolerance
        || residuals.maximum_velocity_residual_m_s > config.velocity_tolerance
        || residuals.coordinate_work_residual_j.abs() > work_allowance
    {
        return Err(E::ResidualNotSatisfied(residuals));
    }
    let allowed = checked(effective.energy_tolerance + 64.0 * f64::EPSILON * work_scale)?;
    if work > allowed {
        return Err(E::EnergyIncrease { work, allowed });
    }
    poll(&mut cancelled)?;
    Ok(EllipticFrictionalContactResult {
        impulses,
        relative_velocities_after: velocities,
        normal_targets: transformed.normal_targets.clone(),
        active_indices: transformed.active_indices.clone(),
        relative_work: work,
        dissipated_energy: (-work).max(0.0),
        passivity_residual: work.max(0.0),
        residuals,
        transformed,
        coordinates,
        transformed_config,
    })
}

// A singular B must not hide an indefinite or asymmetric physical mobility.
// Reuse exactly the original owner's active-row SPD/PSD admission. In the PSD
// case, delta_q^T B^T W B delta_q=0 then implies W B delta_q=0, so a native
// unique-velocity witness still determines the original mechanical response.
fn admit_original_mobility(
    contacts: &[EllipticFrictionalContact],
    original: &[f64],
    order: &[usize],
    config: FrictionalContactConfig,
    cancelled: &mut impl FnMut() -> bool,
) -> Result<(), EllipticFrictionalContactError> {
    use EllipticFrictionalContactError as E;
    let active: Vec<_> = order
        .iter()
        .copied()
        .filter(|&i| contacts[i].gap <= contacts[i].activation_tolerance)
        .collect();
    let d = 3 * active.len();
    let full = 3 * contacts.len();
    let mut matrix = Vec::with_capacity(d * d);
    for &i in &active {
        poll(cancelled)?;
        for a in 0..3 {
            for &j in &active {
                for b in 0..3 {
                    matrix.push(original[(3 * i + a) * full + 3 * j + b]);
                }
            }
        }
    }
    match admit_spd_mobility(&matrix, d, config.matrix, &mut *cancelled) {
        Ok(_) => Ok(()),
        Err(SpdOrthantError::Cancelled) => Err(E::Cancelled),
        Err(
            error @ (SpdOrthantError::NotPositiveDefinite { .. }
            | SpdOrthantError::Degenerate { .. }),
        ) if d <= config.maximum_range_variables => {
            match super::range::admit(
                &matrix,
                d,
                config.matrix,
                config.maximum_range_variables,
                cancelled,
            ) {
                Ok(Some(_)) => Ok(()),
                Ok(None) => Err(E::OriginalMobility(
                    FrictionalContactError::MobilityNotAdmitted(error),
                )),
                Err(FrictionalContactError::Cancelled) => Err(E::Cancelled),
                Err(error) => Err(E::OriginalMobility(error)),
            }
        }
        Err(error) => Err(E::OriginalMobility(
            FrictionalContactError::MobilityNotAdmitted(error),
        )),
    }
}

fn congruence(
    original: &[f64],
    prepared: &[Prepared],
    order: &[usize],
    cancel: &mut impl FnMut() -> bool,
) -> Result<Vec<f64>, EllipticFrictionalContactError> {
    let d = 3 * prepared.len();
    let symmetric = (0..d).all(|i| (0..i).all(|j| original[i * d + j] == original[j * d + i]));
    let mut result = vec![0.0; d * d];
    // Canonical contact order makes the symmetric rounding choice invariant
    // under caller permutations. Nonsymmetric input is never symmetrized.
    for (rank_i, &i) in order.iter().enumerate() {
        poll(cancel)?;
        let left = prepared[i].block();
        for a in 0..3 {
            for (rank_j, &j) in order.iter().enumerate() {
                let right = prepared[j].block();
                for b in 0..3 {
                    let row = 3 * i + a;
                    let col = 3 * j + b;
                    if symmetric && 3 * rank_j + b < 3 * rank_i + a {
                        result[row * d + col] = result[col * d + row];
                        continue;
                    }
                    let mut sum = 0.0;
                    for x in 0..3 {
                        for y in 0..3 {
                            if left[x][a] != 0.0 && right[y][b] != 0.0 {
                                sum += left[x][a]
                                    * original[(3 * i + x) * d + 3 * j + y]
                                    * right[y][b];
                            }
                        }
                    }
                    result[row * d + col] = checked(sum)?;
                }
            }
        }
    }
    Ok(result)
}

fn physical_law(
    contact: EllipticFrictionalContact,
    prepared: Prepared,
    impulse: [f64; 3],
    velocity: [f64; 3],
    target: f64,
    config: FrictionalContactConfig,
    r: &mut EllipticContactResiduals,
) -> Result<(), EllipticFrictionalContactError> {
    let pn = impulse[0];
    let g = checked(velocity[0] - target)?;
    let [c, s] = prepared.axis;
    let p = [
        c * impulse[1] + s * impulse[2],
        -s * impulse[1] + c * impulse[2],
    ];
    let v = [
        c * velocity[1] + s * velocity[2],
        -s * velocity[1] + c * velocity[2],
    ];
    let mu = contact.friction.coefficients_mu;
    let reference = prepared.coordinates.scalar_friction_coefficient;
    let weighted = [prepared.ratios[0] * v[0], prepared.ratios[1] * v[1]];
    let weighted_speed = norm2(weighted)?;
    let speed = norm2([velocity[1], velocity[2]])?;
    let (violation, support_work, expected) = if reference == 0.0 {
        (norm2(p)?, 0.0, [0.0; 2])
    } else {
        let (gauge, forbidden) = if let Some(axis) = prepared.free_axis {
            ((p[1 - axis] / mu[1 - axis]).abs(), p[axis].abs())
        } else {
            (norm2([p[0] / mu[0], p[1] / mu[1]])?, 0.0)
        };
        let violation = checked(reference * (gauge - pn).max(0.0))?.max(forbidden);
        let support_work = checked((reference * pn) * weighted_speed)?;
        let expected_material = if weighted_speed == 0.0 {
            [0.0; 2]
        } else {
            [
                -mu[0] * pn * (weighted[0] / weighted_speed),
                -mu[1] * pn * (weighted[1] / weighted_speed),
            ]
        };
        let expected = [
            c * expected_material[0] - s * expected_material[1],
            s * expected_material[0] + c * expected_material[1],
        ];
        (violation, support_work, expected)
    };
    r.normal_impulse_violation = r.normal_impulse_violation.max((-pn).max(0.0));
    r.normal_velocity_violation = r.normal_velocity_violation.max((-g).max(0.0));
    r.normal_complementarity = r.normal_complementarity.max(checked((pn * g).abs())?);
    r.ellipse_impulse_violation = r.ellipse_impulse_violation.max(violation);
    let duality =
        checked((support_work + impulse[1] * velocity[1] + impulse[2] * velocity[2]).abs())?;
    r.tangential_duality_gap = r.tangential_duality_gap.max(duality);
    // Sliding along a zero-friction axis does not preclude sticking traction
    // on the resisting axis. Only that axis selects its saturated branch.
    let resisted_speed = if prepared.free_axis.is_some() {
        weighted_speed
    } else {
        speed
    };
    if resisted_speed > config.velocity_tolerance {
        r.sliding_impulse_residual = r
            .sliding_impulse_residual
            .max(norm2([impulse[1] - expected[0], impulse[2] - expected[1]])?);
    }
    Ok(())
}
fn checked(value: f64) -> Result<f64, EllipticFrictionalContactError> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err(EllipticFrictionalContactError::NonFinite)
    }
}
fn norm2(v: [f64; 2]) -> Result<f64, EllipticFrictionalContactError> {
    checked(det::hypot(v[0], v[1]))
}
fn norm3(v: [f64; 3]) -> Result<f64, EllipticFrictionalContactError> {
    checked(det::hypot(v[0], det::hypot(v[1], v[2])))
}
fn poll(cancel: &mut impl FnMut() -> bool) -> Result<(), EllipticFrictionalContactError> {
    if cancel() {
        Err(EllipticFrictionalContactError::Cancelled)
    } else {
        Ok(())
    }
}

// ============================================================================
// Deterministic FMA-off 4-wide SIMD batch elliptic friction cone evaluation
// for condim = 3, 4, 6 (bead frankensim-mujoco-robotics-k6d9k.33).
// ============================================================================

/// Contact friction cone dimension (`condim` in `{3, 4, 6}`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum EllipticConeDim {
    /// Normal + 2 sliding tangents (`[n, t1, t2]`).
    Dim3 = 3,
    /// Normal + 2 sliding tangents + torsional spin (`[n, t1, t2, spin]`).
    Dim4 = 4,
    /// Normal + 2 sliding + torsional spin + 2 rolling (`[n, t1, t2, spin, r1, r2]`).
    Dim6 = 6,
}

impl EllipticConeDim {
    /// Number of tangential friction components (`dim - 1`).
    #[inline]
    #[must_use]
    pub const fn tangent_count(self) -> usize {
        (self as usize) - 1
    }
}

/// Primal-dual second-order friction cone zone for one contact.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum EllipticConeZone {
    /// Strictly inside or on the primal cone (`r <= f_n`, `f_n >= 0`).
    BottomPrimal,
    /// On the lateral quadratic cone boundary (`-r < f_n < r`).
    Quadratic,
    /// Inside or on the polar (detached) cone (`f_n <= -r`).
    TopDual,
}

/// Refusal returned by [`evaluate_elliptic_cones_batch`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EllipticConeBatchError {
    /// `forces.len() != mu.len()`.
    LengthMismatch {
        /// Supplied force count.
        forces: usize,
        /// Supplied friction coefficient row count.
        mu: usize,
    },
    /// A force or friction coefficient was `NaN` or infinite.
    NonFinite {
        /// First offending contact index.
        index: usize,
    },
    /// A friction coefficient was strictly negative.
    NegativeFriction {
        /// First offending contact index.
        index: usize,
        /// Tangential axis index (`0..dim - 1`).
        axis: usize,
    },
}

impl core::fmt::Display for EllipticConeBatchError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::LengthMismatch { forces, mu } => {
                write!(
                    f,
                    "elliptic cone batch length mismatch: forces={forces}, mu={mu}"
                )
            }
            Self::NonFinite { index } => {
                write!(
                    f,
                    "non-finite value in elliptic cone batch at contact {index}"
                )
            }
            Self::NegativeFriction { index, axis } => write!(
                f,
                "negative friction coefficient in elliptic cone batch at contact {index} axis {axis}"
            ),
        }
    }
}

impl std::error::Error for EllipticConeBatchError {}

/// Reusable output buffers for [`evaluate_elliptic_cones_batch`].
#[derive(Debug, Clone, Default, PartialEq)]
pub struct EllipticConeBatchResult {
    /// Classified cone zone per contact.
    pub zones: Vec<EllipticConeZone>,
    /// Scaled tangential norm `r = sqrt(sum_k (f_{k+1} / mu_k)^2)` (`0` on `mu_k == 0`).
    pub scaled_tangent_norm: Vec<f64>,
    /// Nonnegative primal gauge excess `max(0, r - max(0, f_n))`.
    pub excess: Vec<f64>,
    /// Exact orthogonal projection onto the `mu`-scaled elliptic second-order cone
    /// (unused trailing components beyond `dim` are set to `0.0`).
    pub projected: Vec<[f64; 6]>,
    /// Quadratic distance penalty `0.5 * ||u - u_proj||^2` in normalized cone coordinates.
    pub cost: Vec<f64>,
}

impl EllipticConeBatchResult {
    /// Allocate empty reusable batch output buffers.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Clear contents while preserving allocated heap capacity.
    pub fn clear(&mut self) {
        self.zones.clear();
        self.scaled_tangent_norm.clear();
        self.excess.clear();
        self.projected.clear();
        self.cost.clear();
    }

    fn resize_for(&mut self, n: usize) {
        self.zones.clear();
        self.zones.resize(n, EllipticConeZone::TopDual);
        self.scaled_tangent_norm.clear();
        self.scaled_tangent_norm.resize(n, 0.0);
        self.excess.clear();
        self.excess.resize(n, 0.0);
        self.projected.clear();
        self.projected.resize(n, [0.0; 6]);
        self.cost.clear();
        self.cost.resize(n, 0.0);
    }
}

/// Evaluate and project a batch of elliptic friction cones (`dim = 3, 4, 6`)
/// using the active process-wide FMA-off 4-wide SIMD table.
///
/// # Errors
/// Returns [`EllipticConeBatchError`] on mismatched slice lengths, non-finite
/// entries, or negative friction coefficients.
pub fn evaluate_elliptic_cones_batch(
    dim: EllipticConeDim,
    forces: &[[f64; 6]],
    mu: &[[f64; 5]],
    out: &mut EllipticConeBatchResult,
) -> Result<(), EllipticConeBatchError> {
    evaluate_elliptic_cones_batch_with_ops(dim, forces, mu, fs_simd::wide4::wide4_ops(), out)
}

/// Evaluate and project a batch of elliptic friction cones (`dim = 3, 4, 6`)
/// using an explicit [`fs_simd::wide4::Wide4Ops`] dispatch table (FMA off).
///
/// Passing [`fs_simd::wide4::scalar_wide4_ops`] produces bit-for-bit identical
/// outputs to [`fs_simd::wide4::wide4_ops`] on every architecture.
///
/// # Errors
/// Returns [`EllipticConeBatchError`] on mismatched slice lengths, non-finite
/// entries, or negative friction coefficients.
#[allow(clippy::too_many_lines)]
pub fn evaluate_elliptic_cones_batch_with_ops(
    dim: EllipticConeDim,
    forces: &[[f64; 6]],
    mu: &[[f64; 5]],
    ops: &fs_simd::wide4::Wide4Ops,
    out: &mut EllipticConeBatchResult,
) -> Result<(), EllipticConeBatchError> {
    let n = forces.len();
    if mu.len() != n {
        return Err(EllipticConeBatchError::LengthMismatch {
            forces: n,
            mu: mu.len(),
        });
    }
    let tdim = dim.tangent_count();
    for i in 0..n {
        if !forces[i][0].is_finite() {
            return Err(EllipticConeBatchError::NonFinite { index: i });
        }
        for k in 0..tdim {
            let fk = forces[i][k + 1];
            let mk = mu[i][k];
            if !fk.is_finite() || !mk.is_finite() {
                return Err(EllipticConeBatchError::NonFinite { index: i });
            }
            if mk < 0.0 {
                return Err(EllipticConeBatchError::NegativeFriction { index: i, axis: k });
            }
        }
    }

    out.resize_for(n);
    let add4 = ops.add_f64;
    let sub4 = ops.sub_f64;
    let mul4 = ops.mul_f64;
    let div4 = ops.div_f64;
    let sqrt4 = ops.sqrt_f64;
    let max4 = ops.max_f64;
    let neg4 = ops.neg_f64;
    let le4 = ops.bitmask_le_f64;
    let zeros = [0.0_f64; 4];
    let half = [0.5_f64; 4];

    let full = (n / 4) * 4;
    let mut base = 0usize;
    while base < full {
        let fn4 = [
            forces[base][0],
            forces[base + 1][0],
            forces[base + 2][0],
            forces[base + 3][0],
        ];
        let mut u = [[0.0_f64; 4]; 5];
        let mut r2 = zeros;
        for k in 0..tdim {
            let mut fk = [0.0_f64; 4];
            let mut safe_mk = [1.0_f64; 4];
            let mut active = [false; 4];
            for lane in 0..4 {
                let mk = mu[base + lane][k];
                if mk > 0.0 {
                    fk[lane] = forces[base + lane][k + 1];
                    safe_mk[lane] = mk;
                    active[lane] = true;
                }
            }
            let uk = div4(fk, safe_mk);
            for lane in 0..4 {
                u[k][lane] = if active[lane] { uk[lane] } else { 0.0 };
            }
            r2 = add4(r2, mul4(u[k], u[k]));
        }
        let r = sqrt4(r2);
        let pos_fn = max4(fn4, zeros);
        let exc = max4(sub4(r, pos_fn), zeros);
        let primal_mask = le4(r, fn4);
        let dual_mask = le4(r, neg4(fn4));
        let alpha = mul4(half, add4(fn4, r));
        let safe_r = [
            if r[0] > 0.0 { r[0] } else { 1.0 },
            if r[1] > 0.0 { r[1] } else { 1.0 },
            if r[2] > 0.0 { r[2] } else { 1.0 },
            if r[3] > 0.0 { r[3] } else { 1.0 },
        ];
        let scale = div4(alpha, safe_r);
        let diff_q = sub4(r, fn4);
        let quad_cost = mul4([0.25; 4], mul4(diff_q, diff_q));
        let dual_cost = mul4(half, add4(mul4(fn4, fn4), r2));

        for lane in 0..4 {
            let idx = base + lane;
            let bit = 1u8 << lane;
            out.scaled_tangent_norm[idx] = r[lane];
            out.excess[idx] = exc[lane];
            let mut proj = [0.0_f64; 6];
            if (primal_mask & bit) != 0 {
                out.zones[idx] = EllipticConeZone::BottomPrimal;
                proj[0] = fn4[lane];
                for k in 0..tdim {
                    proj[k + 1] = if mu[idx][k] > 0.0 {
                        forces[idx][k + 1]
                    } else {
                        0.0
                    };
                }
                out.cost[idx] = 0.0;
            } else if (dual_mask & bit) != 0 {
                out.zones[idx] = EllipticConeZone::TopDual;
                out.cost[idx] = dual_cost[lane];
            } else {
                out.zones[idx] = EllipticConeZone::Quadratic;
                proj[0] = alpha[lane];
                let s = scale[lane];
                for k in 0..tdim {
                    let mk = mu[idx][k];
                    proj[k + 1] = if mk > 0.0 { mk * (s * u[k][lane]) } else { 0.0 };
                }
                out.cost[idx] = quad_cost[lane];
            }
            out.projected[idx] = proj;
        }
        base += 4;
    }

    // Remainder (< 4 contacts) uses identical FMA-off IEEE-754 operation order.
    for idx in full..n {
        let fn_i = forces[idx][0];
        let mut u = [0.0_f64; 5];
        let mut r2 = 0.0_f64;
        for k in 0..tdim {
            let mk = mu[idx][k];
            if mk > 0.0 {
                let uk = forces[idx][k + 1] / mk;
                u[k] = uk;
                r2 += uk * uk;
            }
        }
        let r = r2.sqrt();
        let pos_fn = if fn_i > 0.0 { fn_i } else { 0.0 };
        let exc = r - pos_fn;
        out.scaled_tangent_norm[idx] = r;
        out.excess[idx] = if exc > 0.0 { exc } else { 0.0 };
        let mut proj = [0.0_f64; 6];
        if r <= fn_i {
            out.zones[idx] = EllipticConeZone::BottomPrimal;
            proj[0] = fn_i;
            for k in 0..tdim {
                proj[k + 1] = if mu[idx][k] > 0.0 {
                    forces[idx][k + 1]
                } else {
                    0.0
                };
            }
            out.cost[idx] = 0.0;
        } else if r <= -fn_i {
            out.zones[idx] = EllipticConeZone::TopDual;
            out.cost[idx] = 0.5 * (fn_i * fn_i + r2);
        } else {
            out.zones[idx] = EllipticConeZone::Quadratic;
            let alpha = 0.5 * (fn_i + r);
            let s = alpha / r;
            proj[0] = alpha;
            for k in 0..tdim {
                let mk = mu[idx][k];
                proj[k + 1] = if mk > 0.0 { mk * (s * u[k]) } else { 0.0 };
            }
            let d = r - fn_i;
            out.cost[idx] = 0.25 * (d * d);
        }
        out.projected[idx] = proj;
    }
    Ok(())
}
