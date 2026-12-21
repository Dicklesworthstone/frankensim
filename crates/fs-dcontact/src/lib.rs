//! # fs-dcontact — distributed unilateral contact
//!
//! Distributed collisions along lines and profiles — string-fretboard
//! rattle, sitar/tanpura bridge (jawari), snare wires, reed lays — as
//! ONE-SIDED power-law penalty potentials over collocation points:
//!
//! `Phi_contact = sum_i w_i * K/(alpha+1) * [p_i]_+^(alpha+1)`,
//! `p_i = (Phi q)_i - c_i`  (penetration of the displacement field
//! past the obstacle profile),
//!
//! added to any fs-phs `Storage` ([`ContactStorage`]). With an exactly
//! symmetric quadratic inner storage or an inner-owned discrete gradient,
//! each contact's scalar potential secant is pulled back through its original
//! collocation row. Internal equal/opposite rows then conserve total momentum
//! as well as energy, without changing kinetic or unrelated internal efforts.
//! Other nonlinear inner storages retain the Gonzalez rule. Both paths use
//! the original pHS discrete-gradient stepping machinery, with no LCP. The
//! implicit contact Newton, its iteration budget, and the achieved
//! residual are fs-phs's disclosed caps (`StepRecord::newton_iters`,
//! `solver_residual`) — one frozen solver law, not a second one.
//!
//! Honest scope (stated): NORMAL contact only — tangential friction
//! (bowing) is its own bead (`fs-tribo`). Contact-internal viscous
//! loss is the Hunt–Crossley increment `χ K [p]_+^α ṗ`, a
//! **dissipative port force** ([`ContactStorage::dissipative_modal_forces`]),
//! not a gradient of `H`. `χ = 0` recovers the elastic potential
//! (restitution 1). Contact-law parameters `(K, alpha, χ)` are
//! caller-supplied with a PROVENANCE string — a matdb lookup is
//! deferred until packs carrying contact-law parameters exist.

pub mod hertz_sphere;
pub mod impact;
mod loss;
mod parameters;
mod remainder;
mod tangent;
use fs_math::det;
use fs_phs::Storage;
pub use parameters::hunt_crossley_loss_from_restitution;
pub use remainder::power_remainder as power_potential_midpoint_remainder;

/// A distributed obstacle: collocation points with per-point gap,
/// physical quadrature measure, and the shared power-law contact law. A point
/// has measure 1; line and area sites carry metres and square metres. K is
/// always per unit of that measure; weights are never normalized. Fields
/// are PRIVATE so admission is mandatory (review finding: pub fields
/// made every check advisory); mutation batteries use the documented
/// [`Obstacle::from_raw_parts`] trust escape.
#[derive(Debug, Clone)]
pub struct Obstacle {
    collocation: Vec<f64>,
    n_points: usize,
    gaps: Vec<f64>,
    weights: Vec<f64>,
    stiffness: f64,
    alpha: f64,
    /// Hunt–Crossley internal-loss coefficient `χ` [s/m]. Zero is elastic.
    internal_loss: f64,
    provenance: String,
}

/// Typed refusal.
#[derive(Debug, Clone, PartialEq)]
pub enum DContactError {
    /// Shape/length mismatch.
    Shape {
        /// What disagreed.
        what: &'static str,
    },
    /// Non-physical contact-law parameter.
    Parameter {
        /// Which one.
        what: &'static str,
    },
    /// A constitutive owner refused an explicitly supplied parameter.
    Constitutive {
        /// Crate/law owning the refused evaluation.
        owner: &'static str,
        /// Original input field named by the owner.
        field: &'static str,
    },
    /// A step's contact reaction was not settled inside the caller's
    /// budgets: no evaluated reaction met its tolerance before the
    /// iterations ran out or the bisection ran out of representable
    /// midpoints, or the reaction or penetration passed its ceiling.
    Reaction {
        /// What ran out or was passed.
        what: &'static str,
        /// The last residual [N], or the value past its ceiling.
        value: f64,
        /// The tolerance [N] or the ceiling it was held to.
        limit: f64,
    },
}

impl core::fmt::Display for DContactError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            DContactError::Shape { what } => write!(f, "shape mismatch: {what}"),
            DContactError::Parameter { what } => write!(f, "bad parameter: {what}"),
            DContactError::Constitutive { owner, field } => write!(f, "{owner} refused {field}"),
            DContactError::Reaction { what, value, limit } => {
                write!(
                    f,
                    "contact reaction refused: {what} ({value} against {limit})"
                )
            }
        }
    }
}

impl std::error::Error for DContactError {}

/// Normal displacement at one material point, in a shared coordinate basis.
/// The transpose of the row distributes a physical force by virtual work.
#[derive(Clone, Copy, Debug)]
pub struct Trace<'a> {
    /// First generalized coordinate touched by the trace.
    pub offset: usize,
    /// Displacement in metres per unit of the corresponding coordinate.
    pub coefficients: &'a [f64],
}

impl Trace<'_> {
    /// Assemble the positive side minus the negative side. Shared coordinates
    /// contribute to both traces. A fixed support has an empty trace.
    ///
    /// # Errors
    /// Refuses an empty or over-budget basis, out-of-range traces, nonfinite
    /// coefficients and coincident traces that cannot change separation.
    pub fn relative_row(
        self,
        negative: Trace<'_>,
        n_modes: usize,
        max_modes: usize,
    ) -> Result<Vec<f64>, DContactError> {
        if !(1..=max_modes).contains(&n_modes) {
            return Err(DContactError::Shape {
                what: "relative contact row outside coordinate budget",
            });
        }
        let mut row = Vec::new();
        row.try_reserve_exact(n_modes)
            .map_err(|_| DContactError::Shape {
                what: "relative contact row allocation",
            })?;
        row.resize(n_modes, 0.0_f64);
        for (side, sign) in [(self, 1.0), (negative, -1.0)] {
            let fields = row
                .get_mut(side.offset..)
                .and_then(|tail| tail.get_mut(..side.coefficients.len()))
                .ok_or(DContactError::Shape {
                    what: "contact trace exceeds the coordinate range",
                })?;
            for (value, shape) in fields.iter_mut().zip(side.coefficients) {
                *value += sign * shape;
            }
        }
        if !row.iter().all(|x| x.is_finite()) || row.iter().all(|x| *x == 0.0) {
            return Err(DContactError::Parameter {
                what: "contact needs finite relative motion",
            });
        }
        Ok(row)
    }
}

impl Obstacle {
    /// One isotropic Hertz point of unit quadrature measure. The relative
    /// row converts motion to approach in metres. A positive gap delays
    /// loading and a negative gap represents initial interference.
    ///
    /// # Errors
    /// Refuses invalid rows, gaps or reduced properties, including a force
    /// coefficient that underflows to zero or overflows.
    pub fn spherical_point(
        row: Vec<f64>,
        gap_m: f64,
        reduced_modulus_pa: f64,
        effective_radius_m: f64,
        provenance: String,
    ) -> Result<Self, DContactError> {
        let k = hertz_sphere::checked_coefficient(reduced_modulus_pa, effective_radius_m).ok_or(
            DContactError::Parameter {
                what: "need positive representable Hertz stiffness",
            },
        )?;
        if row.iter().all(|x| *x == 0.0) {
            return Err(DContactError::Parameter {
                what: "contact has no relative motion",
            });
        }
        let n = row.len();
        Self::new(
            row,
            1,
            n,
            vec![gap_m],
            vec![1.0],
            k,
            hertz_sphere::EXPONENT,
            provenance,
        )
    }

    /// Admit an obstacle: consistent lengths, finite entries,
    /// `K >= 0`, `alpha >= 1`. The load-bearing property is that the
    /// contact POTENTIAL stays C^1 for alpha >= 1 (what the Gonzalez
    /// scheme needs); the force itself is C^1 only for alpha > 1, and
    /// its Hessian is unbounded for 1 < alpha < 2 (stiff-graze
    /// guidance: alpha >= 2).
    ///
    /// # Errors
    /// Typed [`DContactError`].
    #[allow(clippy::too_many_arguments)] // one admission door for one flat data record
    pub fn new(
        collocation: Vec<f64>,
        n_points: usize,
        n_modes: usize,
        gaps: Vec<f64>,
        weights: Vec<f64>,
        stiffness: f64,
        alpha: f64,
        provenance: String,
    ) -> Result<Self, DContactError> {
        if n_points.checked_mul(n_modes) != Some(collocation.len())
            || gaps.len() != n_points
            || weights.len() != n_points
        {
            return Err(DContactError::Shape {
                what: "collocation/gaps/weights vs (n_points, n_modes)",
            });
        }
        if collocation
            .iter()
            .chain(&gaps)
            .chain(&weights)
            .any(|v| !v.is_finite())
        {
            return Err(DContactError::Parameter {
                what: "non-finite obstacle entry",
            });
        }
        if weights.iter().any(|&w| w < 0.0) {
            return Err(DContactError::Parameter {
                what: "negative quadrature weight",
            });
        }
        if !stiffness.is_finite() || stiffness < 0.0 {
            return Err(DContactError::Parameter {
                what: "contact stiffness must be non-negative and finite",
            });
        }
        if !alpha.is_finite() || alpha < 1.0 {
            return Err(DContactError::Parameter {
                what: "contact exponent must be at least 1",
            });
        }
        Ok(Obstacle {
            collocation,
            n_points,
            gaps,
            weights,
            stiffness,
            alpha,
            internal_loss: 0.0,
            provenance,
        })
    }

    /// Hunt–Crossley internal loss `χ ≥ 0` [s/m]. Zero is the elastic
    /// potential (restitution 1). Nonzero adds `χ K [p]_+^α ṗ` as a
    /// dissipative force, not a term in `H`.
    /// To calibrate this coefficient from a normal rebound measurement, use
    /// [`Self::with_restitution_loss`].
    ///
    /// # Errors
    /// [`DContactError::Parameter`] if `chi` is negative or non-finite.
    pub fn with_internal_loss(mut self, chi: f64) -> Result<Self, DContactError> {
        if !chi.is_finite() || chi < 0.0 {
            return Err(DContactError::Parameter {
                what: "Hunt-Crossley chi must be finite and non-negative",
            });
        }
        self.internal_loss = chi;
        Ok(self)
    }

    /// Bypass admission — for mutation batteries and trusted callers
    /// ONLY (the fs-phs `from_raw_parts` pattern); nothing downstream
    /// re-checks.
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn from_raw_parts(
        collocation: Vec<f64>,
        n_points: usize,
        gaps: Vec<f64>,
        weights: Vec<f64>,
        stiffness: f64,
        alpha: f64,
        provenance: String,
    ) -> Self {
        Obstacle {
            collocation,
            n_points,
            gaps,
            weights,
            stiffness,
            alpha,
            internal_loss: 0.0,
            provenance,
        }
    }

    /// Row-major collocation matrix `Phi[i][k]` (n_points x n_modes).
    #[must_use]
    pub fn collocation(&self) -> &[f64] {
        &self.collocation
    }

    /// Collocation point count.
    #[must_use]
    pub fn n_points(&self) -> usize {
        self.n_points
    }

    /// Per-point gaps.
    #[must_use]
    pub fn gaps(&self) -> &[f64] {
        &self.gaps
    }

    /// Physical site measures (1 for a point, m for a line, m² for an area).
    #[must_use]
    pub fn weights(&self) -> &[f64] {
        &self.weights
    }

    /// Contact stiffness `K` per unit quadrature measure.
    #[must_use]
    pub fn stiffness(&self) -> f64 {
        self.stiffness
    }

    /// Contact exponent `alpha`.
    #[must_use]
    pub fn alpha(&self) -> f64 {
        self.alpha
    }

    /// Hunt–Crossley internal-loss coefficient `χ` [s/m].
    #[must_use]
    pub fn internal_loss(&self) -> f64 {
        self.internal_loss
    }

    /// Build an obstacle from a matdb CONTACT RECEIPT (music bead
    /// 3ez8g.13.1): the typed wiring this crate's CONTRACT reserved
    /// for the provenance field. `(K, alpha, chi)` come from the
    /// receipt VERBATIM and the provenance string is formatted from
    /// the pack identity — so migrating a fixture from authored
    /// parameters to a receipted card is provenance-only (the
    /// equivalence test in `tests/` proves bitwise-unchanged
    /// physics). Absent packs refuse upstream in fs-matdb by name;
    /// there is no default K anywhere on this path.
    ///
    /// # Errors
    /// Typed [`DContactError`] (same admission door as [`Obstacle::new`]).
    pub fn from_receipt(
        collocation: Vec<f64>,
        n_points: usize,
        n_modes: usize,
        gaps: Vec<f64>,
        weights: Vec<f64>,
        receipt: &fs_matdb::ContactReceipt,
    ) -> Result<Self, DContactError> {
        let obstacle = Obstacle::new(
            collocation,
            n_points,
            n_modes,
            gaps,
            weights,
            receipt.k_n_per_m_alpha,
            receipt.alpha,
            format!(
                "matdb:{} {} — {}",
                receipt.pack_id, receipt.pair_label, receipt.identification
            ),
        )?;
        if receipt.chi_s_per_m > 0.0 {
            obstacle.with_internal_loss(receipt.chi_s_per_m)
        } else {
            Ok(obstacle)
        }
    }

    /// Contact-law provenance (logged, never invented).
    #[must_use]
    pub fn provenance(&self) -> &str {
        &self.provenance
    }

    /// Appends to `words` the bits of everything this obstacle is, for a
    /// caller that must tell one obstacle from another (a snapshot's
    /// identity): the point count; the count and the bits of the
    /// collocation rows, of the gaps and of the quadrature weights; the
    /// stiffness, the exponent and the internal loss; and the provenance as
    /// its length in bytes and then its bytes, eight to a word with the
    /// last word filled with zeros, so that it cannot run into what a
    /// caller writes next. The fields are written out by a pattern with no
    /// rest: a new one does not compile until it is bound.
    pub fn identity_words(&self, words: &mut Vec<u64>) {
        let Self {
            collocation,
            n_points,
            gaps,
            weights,
            stiffness,
            alpha,
            internal_loss,
            provenance,
        } = self;
        words.push(*n_points as u64);
        for values in [collocation, gaps, weights] {
            words.push(values.len() as u64);
            words.extend(values.iter().map(|value| value.to_bits()));
        }
        words.extend([stiffness, alpha, internal_loss].map(|value| value.to_bits()));
        words.push(provenance.len() as u64);
        for bytes in provenance.as_bytes().chunks(8) {
            let mut word = [0_u8; 8];
            word[..bytes.len()].copy_from_slice(bytes);
            words.push(u64::from_le_bytes(word));
        }
    }

    /// Penetration `p_i = (Phi q)_i - c_i`, clamped one-sided, for the
    /// interleaved `[q, p]` state.
    fn penetrations(&self, n_modes: usize, x: &[f64]) -> Vec<f64> {
        (0..self.n_points)
            .map(|i| self.penetration_at(n_modes, x, i))
            .collect()
    }

    // Unclamped signed penetration `disp - gap`: negative when separated,
    // zero on the contact boundary, positive when penetrating.
    fn signed_penetration_at(&self, n_modes: usize, x: &[f64], i: usize) -> f64 {
        let mut disp = 0.0;
        for k in 0..n_modes {
            disp += self.collocation[i * n_modes + k] * x[2 * k];
        }
        disp - self.gaps[i]
    }

    // Shared scalar kernel: storage evaluation must not allocate a point vector
    // on every Hamiltonian/gradient call in the implicit Newton solve.
    fn penetration_at(&self, n_modes: usize, x: &[f64], i: usize) -> f64 {
        let penetration = self.signed_penetration_at(n_modes, x, i);
        if penetration.is_nan() {
            penetration
        } else {
            penetration.max(0.0)
        }
    }

    /// Hunt–Crossley modal forces `f_k = −Σ_i w_i χ K [p_i]_+^α ṗ_i Φ_ik`.
    ///
    /// During sufficiently fast unloading, the local loss increment
    /// saturates at the magnitude of the stored penalty reaction. This
    /// port therefore leaves the combined reaction at zero,
    /// rather than allowing a unilateral contact to become attractive.
    ///
    /// `velocities[k]` is the physical modal velocity (the inner
    /// storage's `∂H/∂p_k`). `χ = 0` returns zeros. This is **not** a
    /// gradient of `H`.
    pub fn dissipative_modal_forces(
        &self,
        n_modes: usize,
        x: &[f64],
        velocities: &[f64],
    ) -> Result<Vec<f64>, DContactError> {
        if self.n_points.checked_mul(n_modes) != Some(self.collocation.len())
            || self.gaps.len() != self.n_points
            || self.weights.len() != self.n_points
            || n_modes.checked_mul(2).is_none_or(|prefix| x.len() < prefix)
            || velocities.len() != n_modes
        {
            return Err(DContactError::Shape {
                what: "contact state/collocation/velocity length",
            });
        }
        if x.iter().chain(velocities).any(|v| !v.is_finite()) {
            return Err(DContactError::Parameter {
                what: "non-finite contact state or velocity",
            });
        }
        let mut forces = vec![0.0; n_modes];
        if self.internal_loss == 0.0 {
            return Ok(forces);
        }
        let pens = self.penetrations(n_modes, x);
        for (i, &p) in pens.iter().enumerate() {
            if p <= 0.0 {
                continue;
            }
            let mut pdot = 0.0;
            for (k, v) in velocities.iter().enumerate().take(n_modes) {
                pdot += self.collocation[i * n_modes + k] * v;
            }
            let f = self.loss_force_at(i, p, pdot);
            if !p.is_finite() || !pdot.is_finite() || !f.is_finite() {
                return Err(DContactError::Parameter {
                    what: "contact loss evaluation overflowed",
                });
            }
            for (k, slot) in forces.iter_mut().enumerate().take(n_modes) {
                *slot -= f * self.collocation[i * n_modes + k];
            }
        }
        if forces.iter().any(|f| !f.is_finite()) {
            return Err(DContactError::Parameter {
                what: "contact loss projection overflowed",
            });
        }
        Ok(forces)
    }
}

/// Contact diagnostics over one inspection call.
#[derive(Debug, Clone)]
pub struct ContactProbe {
    /// Points currently in contact.
    pub active_points: usize,
    /// Maximum penetration depth over the obstacle.
    pub max_penetration: f64,
    /// Stored contact energy.
    pub contact_energy: f64,
}

/// An fs-phs `Storage` wrapping an inner storage with distributed
/// contact potentials. State layout is the inner storage's
/// (`[q_0, p_0, ...]` interleaved, `n_modes` pairs).
pub struct ContactStorage {
    inner: Box<dyn Storage>,
    n_modes: usize,
    obstacles: Vec<Obstacle>,
}

impl ContactStorage {
    /// Wrap an inner storage; obstacles must match `n_modes`.
    ///
    /// # Errors
    /// [`DContactError::Shape`] on collocation-width mismatch.
    pub fn new(
        inner: Box<dyn Storage>,
        n_modes: usize,
        obstacles: Vec<Obstacle>,
    ) -> Result<Self, DContactError> {
        for ob in &obstacles {
            if ob.n_points.checked_mul(n_modes) != Some(ob.collocation.len()) {
                return Err(DContactError::Shape {
                    what: "obstacle collocation width vs n_modes",
                });
            }
        }
        Ok(ContactStorage {
            inner,
            n_modes,
            obstacles,
        })
    }

    /// The wrapped inner storage.
    #[must_use]
    pub fn inner_storage(&self) -> &dyn Storage {
        self.inner.as_ref()
    }

    /// The obstacles.
    #[must_use]
    pub fn obstacles(&self) -> &[Obstacle] {
        &self.obstacles
    }

    /// Modal count.
    #[must_use]
    pub fn n_modes(&self) -> usize {
        self.n_modes
    }

    /// Contact diagnostics at a state (max penetration feeds the
    /// authored penetration ceiling — a FLAG for stiffness
    /// inadequacy, deliberately not a refusal).
    #[must_use]
    pub fn probe(&self, x: &[f64]) -> ContactProbe {
        let mut active = 0usize;
        let mut max_p = 0.0f64;
        let mut energy = 0.0f64;
        for ob in &self.obstacles {
            for i in 0..ob.n_points {
                let p = ob.penetration_at(self.n_modes, x, i);
                if p <= 0.0 {
                    continue;
                }
                active += 1;
                max_p = if p.is_nan() { p } else { max_p.max(p) };
                energy +=
                    ob.weights[i] * ob.stiffness / (ob.alpha + 1.0) * det::pow(p, ob.alpha + 1.0);
            }
        }
        ContactProbe {
            active_points: active,
            max_penetration: max_p,
            contact_energy: energy,
        }
    }

    /// Hunt–Crossley modal forces at state `x`.
    ///
    /// Velocities come from the inner storage gradient (`∂H/∂p_k`),
    /// so a free mass (`p = m v`) and a mass-normalized modal bank
    /// (`p = v`) are both correct. `χ = 0` on every obstacle returns
    /// zeros. Add the result to the mechanical port input; do not
    /// fold it into `H`.
    pub fn dissipative_modal_forces(&self, x: &[f64]) -> Result<Vec<f64>, DContactError> {
        if self
            .n_modes
            .checked_mul(2)
            .is_none_or(|prefix| x.len() < prefix)
            || x.iter().any(|v| !v.is_finite())
        {
            return Err(DContactError::Shape {
                what: "contact storage mechanical state prefix",
            });
        }
        let mut g = vec![0.0; 2 * self.n_modes];
        self.inner.gradient(x, &mut g);
        let velocities: Vec<f64> = (0..self.n_modes).map(|k| g[2 * k + 1]).collect();
        let mut forces = vec![0.0; self.n_modes];
        for ob in &self.obstacles {
            let extra = ob.dissipative_modal_forces(self.n_modes, x, &velocities)?;
            for (f, e) in forces.iter_mut().zip(extra) {
                *f += e;
            }
        }
        Ok(forces)
    }
}

impl Storage for ContactStorage {
    fn continuous_tangent(&self) -> Option<&dyn fs_phs::ContinuousStorageTangent> {
        self.inner
            .continuous_tangent()
            .map(|_| self as &dyn fs_phs::ContinuousStorageTangent)
    }

    fn discrete_gradient_rule(&self) -> Option<&dyn fs_phs::ConstitutiveDiscreteGradient> {
        self.has_contact_discrete_gradient().then_some(self)
    }

    fn coordinate_scale(&self, coordinate: usize) -> Option<f64> {
        self.inner.coordinate_scale(coordinate)
    }

    fn midpoint_energy_remainder(&self, a: &[f64], b: &[f64], midpoint: &[f64]) -> Option<f64> {
        self.stable_midpoint_remainder(a, b, midpoint)
    }

    fn quadratic_part(&self) -> Option<fs_phs::linear_exact::QuadraticPart> {
        let mut part = self.inner.quadratic_part()?;
        // Contact remains in the original nonlinear Hamiltonian; an inactive
        // trial point never proves that a unilateral potential is absent.
        part.exact &= self
            .obstacles
            .iter()
            .all(|ob| ob.stiffness == 0.0 || ob.weights.iter().all(|w| *w == 0.0));
        Some(part)
    }

    fn hamiltonian(&self, x: &[f64]) -> f64 {
        let mut h = self.inner.hamiltonian(x);
        for ob in &self.obstacles {
            for i in 0..ob.n_points {
                let p = ob.penetration_at(self.n_modes, x, i);
                if p <= 0.0 {
                    continue;
                }
                h += ob.weights[i] * ob.stiffness / (ob.alpha + 1.0) * det::pow(p, ob.alpha + 1.0);
            }
        }
        h
    }

    fn gradient(&self, x: &[f64], out: &mut [f64]) {
        self.inner.gradient(x, out);
        for ob in &self.obstacles {
            for i in 0..ob.n_points {
                let p = ob.penetration_at(self.n_modes, x, i);
                if p <= 0.0 {
                    continue;
                }
                let f = impact::compressed_force(ob.weights[i] * ob.stiffness, ob.alpha, p);
                for k in 0..self.n_modes {
                    out[2 * k] += f * ob.collocation[i * self.n_modes + k];
                }
            }
        }
    }
}

/// Gap profile of a polyline obstacle sampled under given abscissas:
/// linear interpolation of `(x, height)` vertices, refusing samples
/// outside the polyline span. The GAP convention is the caller's
/// (heights are returned as sampled; subtract from the rest position
/// to make gaps).
///
/// # Errors
/// [`DContactError`] on unsorted/short polylines or out-of-span
/// samples.
pub fn polyline_heights(
    vertices: &[(f64, f64)],
    samples: &[f64],
) -> Result<Vec<f64>, DContactError> {
    if vertices.len() < 2 {
        return Err(DContactError::Shape {
            what: "polyline needs at least 2 vertices",
        });
    }
    // NaN slips through ordering comparisons (review finding:
    // executed Ok(NaN)); refuse non-finite coordinates up front.
    if vertices
        .iter()
        .any(|&(x, y)| !x.is_finite() || !y.is_finite())
    {
        return Err(DContactError::Parameter {
            what: "non-finite polyline vertex",
        });
    }
    for pair in vertices.windows(2) {
        if pair[1].0 <= pair[0].0 {
            return Err(DContactError::Parameter {
                what: "polyline x must strictly ascend",
            });
        }
    }
    let (x0, xn) = (vertices[0].0, vertices[vertices.len() - 1].0);
    let mut out = Vec::with_capacity(samples.len());
    for &s in samples {
        if s.is_nan() || s < x0 || s > xn {
            return Err(DContactError::Parameter {
                what: "sample outside polyline span",
            });
        }
        // Find the segment (linear scan: obstacle profiles are small).
        let mut h = vertices[vertices.len() - 1].1;
        for pair in vertices.windows(2) {
            if s <= pair[1].0 {
                let t = (s - pair[0].0) / (pair[1].0 - pair[0].0);
                h = pair[0].1 + t * (pair[1].1 - pair[0].1);
                break;
            }
        }
        out.push(h);
    }
    Ok(out)
}

/// Mass-normalized sine-mode collocation matrix for a fixed-fixed
/// string: `Phi[i][k] = sqrt(2/(mu L)) sin((k+1) pi x_i / L)` — the
/// standard bridge from modal string states to physical displacement
/// at the obstacle points.
/// # Errors
/// [`DContactError::Parameter`] on non-positive length/density (the
/// silent-NaN alternative violates the refusal doctrine — review
/// finding).
pub fn string_collocation(
    length: f64,
    lin_density: f64,
    points: &[f64],
    n_modes: usize,
) -> Result<Vec<f64>, DContactError> {
    if length.is_nan() || length <= 0.0 || lin_density.is_nan() || lin_density <= 0.0 {
        return Err(DContactError::Parameter {
            what: "string length and density must be positive",
        });
    }
    let norm = det::sqrt(2.0 / (lin_density * length));
    let pi = core::f64::consts::PI;
    let mut m = vec![0.0; points.len() * n_modes];
    for (i, &x) in points.iter().enumerate() {
        for k in 0..n_modes {
            m[i * n_modes + k] = norm * det::sin((k + 1) as f64 * pi * x / length);
        }
    }
    Ok(m)
}

mod opening;
/// Stable scalar discrete gradient of the admitted contact potential.
pub use opening::{AffineContactResponse, AffineContactStep, OpeningContactStep};

/// A normal contact between two bodies on the composition contract of
/// fs-ports (feature `component`).
#[cfg(feature = "component")]
pub mod component;

#[cfg(test)]
mod point_tests {
    use super::*;

    #[test]
    fn g1_g3_press_and_platen_share_the_carriage_but_exchange_load() {
        // Coordinate 0 translates the whole carriage. Two guides support
        // the press, and the platen moves on the fourth coordinate.
        let ram = Trace {
            offset: 0,
            coefficients: &[1., 0.5, 0.5],
        };
        let bed = Trace {
            offset: 0,
            coefficients: &[1., 0., 0., 1.],
        };
        let gap = 1.0 / 8192.;
        let row = ram.relative_row(bed, 4, 4).unwrap();
        assert_eq!(row, [0., 0.5, 0.5, -1.]);
        let point = Obstacle::spherical_point(row, gap, 3e9, 0.01, "press".into())
            .unwrap()
            .with_internal_loss(0.1)
            .unwrap();
        let mut x = [0.; 8];
        let velocity = [19., 3., 3., 1.];
        assert_eq!(
            point.dissipative_modal_forces(4, &x, &velocity).unwrap(),
            [0.; 4]
        );
        x[2] = 2. * gap;
        x[4] = 4. * gap;
        let loss = 0.1 * 4e8 * (2. * gap).powf(1.5) * 2.;
        for shift in [0., 7.] {
            x[0] = shift;
            let f = point.dissipative_modal_forces(4, &x, &velocity).unwrap();
            assert_eq!(f[0], 0.);
            assert_eq!(f[1] + f[2] + f[3], 0.);
            let power: f64 = f.iter().zip(velocity).map(|(q, v)| q * v).sum();
            assert!((power / (2. * loss) + 1.).abs() < 1e-14);
        }
    }

    #[test]
    fn g0_contact_refuses_missing_motion_excess_work_and_invalid_curvature() {
        let a = Trace {
            offset: 1,
            coefficients: &[1.],
        };
        let fixed = Trace {
            offset: 0,
            coefficients: &[],
        };
        assert_eq!(a.relative_row(fixed, 2, 2).unwrap(), [0., 1.]);
        assert!(a.relative_row(a, 2, 2).is_err());
        assert!(a.relative_row(fixed, 1, 2).is_err());
        assert!(a.relative_row(fixed, 3, 2).is_err());
        let bad = Trace {
            offset: usize::MAX,
            ..a
        };
        assert!(a.relative_row(bad, 2, 2).is_err());
        let huge = Trace {
            coefficients: &[f64::MAX],
            ..a
        };
        let opposite = Trace {
            coefficients: &[-f64::MAX],
            ..a
        };
        assert!(huge.relative_row(opposite, 2, 2).is_err());
        for (e, r) in [
            (1., 0.),
            (0., 1.),
            (1., f64::NAN),
            (f64::MAX, 1.),
            (1e-300, 1e-100),
        ] {
            assert!(Obstacle::spherical_point(vec![1.], 0., e, r, "press".into()).is_err());
        }
    }
}
