//! Symmetric P1/P0 Galerkin radiation for reciprocal mechanical feedback.
//!
//! Unlike centroid collocation this is a variational, work-conjugate boundary
//! image. With outward normals, e^{-i wt}, pressure p in continuous P1 and an
//! auxiliary single-layer density lambda in P0, solve
//!     [ N       (K-M/2)^T ] [ p      ] = [ M^T i*w*rho*v ]
//!     [ K-M/2    V        ] [ lambda ]   [ 0             ].
//! Eliminating lambda gives the symmetric exterior DtN operator
//! N-(K-M/2)^T V^{-1}(K-M/2). The exterior field is D*p+S*lambda;
//! lambda is NOT the prescribed Neumann datum and is never labelled as velocity.
//!
//! Real hypersingular terms use the surface-curl weak form. Static singularities
//! have analytic triangle moments. The imaginary part of the ENTIRE Calderon
//! block is integrated as the positive plane-wave identity for Im G. Its Gram
//! structure gives the discrete outgoing-flux identity before any mechanical
//! projection. No eigenvalue clipping, response symmetrization, added resistance,
//! or replacement of a refused collocation result occurs.
//!
//! Reference: Chen, Hofstetter & Mang, "A Galerkin-type BE-FE formulation for
//! elasto-acoustic coupling", CMAME 152 (1998), 147-155,
//! doi:10.1016/S0045-7825(97)00187-4.
//!
//! This bounded dense image admits only a band below the closed body's slab
//! Dirichlet lower bound. It is NOT a resonance-safe Burton-Miller replacement.
//! P1/P0 spaces, 4x4 triangle quadrature and angular refinement must converge;
//! a passive discrete load is not an acoustic-accuracy or real-time certificate.
use crate::helmholtz::{HelmholtzError,Medium,MIN_PANELS_PER_WAVELENGTH,MAX_RADIATION_FIELDS_PER_BATCH};
use crate::panel3d::SpherePanels;
use fs_la::eigen_complex::{LuComplex, LuComplexError, lu_complex_with_cancel};
use fs_math::{c64::C64,det};
use core::f64::consts::{PI,TAU};
mod geometry;
use geometry::*;
/// Open P1 pressure-jump screens using the same singular triangle moments.
pub mod open_screen;
/// Reflection at the open end of a thin unflanged pipe, on the open screen.
pub mod pipe_end;
mod field;
pub use field::Solution;
mod ports;
pub use ports::{CoherentPortFieldLimits, CoherentRadiationPower, CoherentVelocityPortField,
    VelocityPortSolution};
mod frequencies;
pub(crate) use frequencies::{on_frequency_workers, reciprocal_frequency_workers};
mod gram;
mod receivers;
mod refinement;
mod static_pairs;
pub use receivers::{ReceiverGeometry,PreparedReceivers};

/// Largest admitted P1 vertex plus P0 panel count. It also bounds each
/// frequency's dense system, 16 n^2 bytes beside the retained cache:
/// 1.07 GB at this ceiling.
pub const MAX_RECIPROCAL_UNKNOWNS:usize=8192;
/// The panel count whose closed genus-0 surface has MAX_RECIPROCAL_UNKNOWNS
/// unknowns (3F/2 + 2).
pub const MAX_RECIPROCAL_PANELS:usize=5460;
/// Largest angular refinement of the plane-wave identity for Im G. Each level
/// doubles the admitted k*diameter and quadruples the direction count.
pub const MAX_ANGULAR_REFINEMENT:u32=3;

/// Explicit cold storage/work ceilings; no mechanical modes are truncated.
#[derive(Debug,Clone,Copy)]
pub struct Budget {
    /// P1 vertices plus P0 panels, at most [`MAX_RECIPROCAL_UNKNOWNS`].
    pub maximum_unknowns:usize,
    /// Retained geometry and static moments, excluding bounded worker rows and LU.
    pub maximum_cache_bytes:usize,
    /// Conservative scalar-work units for ONE frequency including its batch.
    /// Not measured flops, wall time, or a cumulative sweep budget.
    pub maximum_work:u64,
    /// 0..=[`MAX_ANGULAR_REFINEMENT`]: subdivides the 8-point polar rule and periodic azimuthal rule.
    /// Antipodal partners share weights exactly. Refine independently of mesh.
    pub angular_refinement:u32,
}

/// Borrowed immutable boundary: solutions cannot be evaluated on another mesh.
pub struct Prepared<'s> {
    surface:&'s SpherePanels, facets:Vec<Facet>, vertices:usize, length:f64,
    highest_k:f64, ppw_at_highest:f64, budget:Budget,
    pairs:Vec<Pair>, k0:Vec<f64>, bytes:usize,
}

/// Admitted reciprocal geometry and workspace, before static pair integration.
/// The inner boundary becomes available to solvers only through `build`.
pub(crate) struct ReciprocalPreparation<'s>(Prepared<'s>);

/// One assembled operator and factor, shared by all original and corrected
/// right-hand sides at the same frequency.
struct FactoredFrequency<'p, 's> {
    owner: &'p Prepared<'s>,
    k: f64,
    medium: Medium,
    omega_rho: f64,
    matrix: Vec<C64>,
    waves: Vec<Wave>,
    lu: LuComplex,
}

fn bad(what:&'static str)->HelmholtzError {HelmholtzError::BadParameter{what}}
fn finite(v:C64)->bool {v.re.is_finite() && v.im.is_finite()}
fn poll(cancelled:&mut impl FnMut()->bool)->Result<(),HelmholtzError> {
    if cancelled(){Err(HelmholtzError::Cancelled)}else{Ok(())}
}
fn lu_error(error:LuComplexError)->HelmholtzError {
    match error {
        LuComplexError::Cancelled=>HelmholtzError::Cancelled,
        LuComplexError::Singular{..}=>HelmholtzError::Singular,
    }
}
fn zeroed<T:Clone>(n:usize,value:T)->Result<Vec<T>,HelmholtzError> {
    let mut v=Vec::new();v.try_reserve_exact(n).map_err(|_|HelmholtzError::AllocationFailed{what:"reciprocal acoustic workspace"})?;
    v.resize(n,value);Ok(v)
}
fn add_upper_real(h: &mut [C64], n: usize, i: usize, j: usize, value: f64) {
    h[i.min(j) * n + i.max(j)].re += value;
}

type RegularPair = (Pair, [f64; 3], [f64; 3]);

fn quadrature_distance(displacement: Point) -> f64 {
    let squared = dot(displacement, displacement);
    if squared.is_normal() {
        squared.sqrt()
    } else {
        norm(displacement)
    }
}

fn integrate_regular_pair(a: &Facet, b: &Facet, k: f64, same: bool, mut pair: Pair) -> RegularPair {
    let mut kij = [0.0; 3];
    let mut kji = [0.0; 3];
    for x in &a.samples {
        for y in &b.samples {
            let d = sub(x.point, y.point);
            let r = quadrature_distance(d);
            let weight = x.weight * y.weight;
            let (g, derivative) = regular_real(k, r);
            pair.single += weight * g;
            for u in 0..3 {
                for v in 0..3 {
                    pair.shape[u][v] += weight * x.shape[u] * y.shape[v] * g;
                }
            }
            if !same {
                let forward = weight * derivative * dot(b.normal, d);
                let reverse = weight * derivative * dot(a.normal, d);
                for u in 0..3 {
                    kij[u] += forward * y.shape[u];
                    kji[u] -= reverse * x.shape[u];
                }
            }
        }
    }
    (pair, kij, kji)
}

impl<'s> ReciprocalPreparation<'s> {
    pub(crate) fn admit(
        surface: &'s SpherePanels,
        highest_k: f64,
        budget: Budget,
        mut cancelled: impl FnMut() -> bool,
    ) -> Result<Self, HelmholtzError> {
        poll(&mut cancelled)?;
        let nf=surface.areas().len();
        if !(4..=MAX_RECIPROCAL_PANELS).contains(&nf) || !(1..=MAX_RECIPROCAL_UNKNOWNS).contains(&budget.maximum_unknowns)
            || budget.angular_refinement>MAX_ANGULAR_REFINEMENT || budget.maximum_work==0
            || !highest_k.is_finite() || highest_k<=0.0 {
            return Err(bad("invalid reciprocal geometry/frequency/work envelope"));
        }
        // Same longest-edge wavelength floor as the collocation owner.
        let ppw = crate::helmholtz::admit_resolution_with_cap(surface, highest_k, MAX_RECIPROCAL_PANELS)?;
        if !ppw.is_finite() {
            return Err(HelmholtzError::TooCoarse{panels_per_wavelength:ppw});
        }
        let (facets,vertices,widths,length)=facets(surface)?;
        let n=vertices+nf;
        if n>budget.maximum_unknowns {return Err(HelmholtzError::WorkCap{panels:n});}
        // Reuse the geometry owner's component/orientation admission. This
        // point is beyond the bounding box; no observer is retained or solved.
        let mut outside=facets[0].triangle[0];outside[0]+=2.0*length;
        crate::near_field::admit_exterior_points(
            surface,
            &[outside],
            64.0 * f64::EPSILON * length,
            MAX_RECIPROCAL_PANELS,
        )?;
        let slab=widths.into_iter().fold(f64::INFINITY,f64::min);
        if slab<=0.0 || (highest_k*slab).next_up()>=PI.next_down()
            || highest_k*length>4.0*f64::from(1_u32<<budget.angular_refinement) {
            return Err(bad("reciprocal band exceeds its resonance-exclusion or angular-resolution chart"));
        }
        let pair_count=nf*(nf+1)/2;
        let bytes=pair_count*core::mem::size_of::<Pair>()+nf*vertices*8
            +nf*core::mem::size_of::<Facet>();
        if bytes>budget.maximum_cache_bytes {
            return Err(HelmholtzError::CacheBudget{required_bytes:bytes,maximum_bytes:budget.maximum_cache_bytes});
        }
        let out=Prepared {surface,facets,vertices,length,highest_k,ppw_at_highest:ppw,
            budget,pairs:Vec::new(),k0:Vec::new(),bytes};
        out.admit_work(1)?;
        Ok(Self(out))
    }

    pub(crate) fn unknowns(&self) -> usize {
        self.0.unknowns()
    }

    pub(crate) fn cache_bytes(&self) -> usize {
        self.0.cache_bytes()
    }

    pub(crate) fn frequency_work(&self, fields: usize) -> Result<u64, HelmholtzError> {
        self.0.frequency_work(fields)
    }

    pub(crate) fn velocity_port_work(&self, ports: usize) -> Result<u64, HelmholtzError> {
        self.0.velocity_port_work(ports)
    }

    pub(crate) fn build(self, mut cancelled: impl FnMut() -> bool) -> Result<Prepared<'s>, HelmholtzError> {
        let mut out = self.0;
        (out.pairs, out.k0) = static_pairs::assemble(&out.facets, out.vertices, &mut cancelled)?;
        poll(&mut cancelled)?;
        Ok(out)
    }
}

impl<'s> Prepared<'s> {
    /// Prepare the same supplied closed triangles, without changing geometry.
    /// Cancellation is checked before allocation and between triangle pairs.
    /// # Errors
    /// Open/nonconforming surfaces, unresolved/high bands, exceeded budgets,
    /// nonfinite moments, allocation failure or cooperative cancellation.
    pub fn new(surface:&'s SpherePanels,highest_k:f64,budget:Budget,
        mut cancelled:impl FnMut()->bool)->Result<Self,HelmholtzError> {
        ReciprocalPreparation::admit(surface, highest_k, budget, &mut cancelled)?.build(cancelled)
    }

    pub(crate) fn new_for_velocity_ports(
        surface: &'s SpherePanels,
        highest_k: f64,
        budget: Budget,
        port_count: usize,
        mut cancelled: impl FnMut() -> bool,
    ) -> Result<Self, HelmholtzError> {
        let preparation = ReciprocalPreparation::admit(surface, highest_k, budget, &mut cancelled)?;
        preparation.0.admit_velocity_port_work(port_count)?;
        preparation.build(cancelled)
    }

    /// P1 plus P0 unknown count, not the number of mechanical sources.
    pub fn unknowns(&self)->usize {self.vertices+self.facets.len()}
    /// Logical retained bytes; LU/solutions allocate additional bounded storage.
    pub fn cache_bytes(&self)->usize {self.bytes}
    /// Conservative assembly/factorization units for one frequency.
    pub fn frequency_work(&self,fields:usize)->Result<u64,HelmholtzError> {
        if !(1..=MAX_RADIATION_FIELDS_PER_BATCH).contains(&fields) {return Err(bad("reciprocal source-count budget"));}
        let n=self.unknowns() as u128;let f=self.facets.len() as u128;
        let directions=64_u128*(1_u128<<(2*self.budget.angular_refinement));
        // Includes singular-moment preparation conservatively on every call,
        // tensor regular-kernel work, angular Gram work, LU and all RHS solves.
        let work=n*n*n+2*n*n*fields as u128+f*f*16*16*96+directions*(n*n+f*16*24);
        u64::try_from(work).map_err(|_|bad("reciprocal work overflow"))
    }
    fn admit_work(&self,fields:usize)->Result<(),HelmholtzError> {
        if self.frequency_work(fields)?>self.budget.maximum_work {Err(bad("reciprocal frequency exceeds declared work budget"))}else{Ok(())}
    }

    fn assemble(&self,k:f64,cancelled:&mut impl FnMut()->bool)->Result<(Vec<C64>,Vec<Wave>),HelmholtzError> {
        let nf=self.facets.len();let nv=self.vertices;let n=self.unknowns();
        let mut h=zeroed(n*n,C64::ZERO)?;
        // Accumulate the original upper entries in pair order. The Gram
        // assembly fills the lower triangle once after adding outgoing waves.
        for i in 0..nf {
            poll(cancelled)?;
            for a in 0..nv {
                h[a * n + nv + i] = C64::from_re(self.k0[i * nv + a]);
            }
        }
        self.assemble_regular(k, &mut h, cancelled)?;
        let waves=self.waves(k,cancelled)?;
        add_gram(&mut h,n,k,&waves,cancelled)?;
        for row in h.chunks_exact(n) {
            poll(cancelled)?;
            if row.iter().any(|v|!finite(*v)) {return Err(bad("nonfinite reciprocal frequency operator"));}
        }
        Ok((h,waves))
    }

    fn assemble_regular(
        &self,
        k: f64,
        matrix: &mut [C64],
        cancelled: &mut impl FnMut() -> bool,
    ) -> Result<(), HelmholtzError> {
        let panels = self.facets.len();
        // At most 32 rows in flight. The retained static cache is unchanged.
        let workers = if cfg!(target_arch = "wasm32") {
            1
        } else {
            crate::helmholtz::dense_workers().min(panels).min(32)
        };
        if workers == 1 {
            let mut index = 0;
            for i in 0..panels {
                for j in i..panels {
                    poll(cancelled)?;
                    let update = integrate_regular_pair(
                        &self.facets[i], &self.facets[j], k, i == j, self.pairs[index],
                    );
                    self.add_regular_pair(matrix, k, i, j, update);
                    index += 1;
                }
            }
            return Ok(());
        }

        // Pair integration is independent. Add each row in the original i,j
        // order because pairs can share vertex entries in the dense matrix.
        for first in (0..panels).step_by(workers) {
            let count = (panels - first).min(workers);
            let integrate = |row, cancelled: &mut dyn FnMut() -> bool| {
                let i = first + row;
                let offset = i * (2 * panels - i + 1) / 2;
                let mut updates = Vec::new();
                updates.try_reserve_exact(panels - i).map_err(|_| {
                    HelmholtzError::AllocationFailed { what: "reciprocal regular pair row" }
                })?;
                for j in i..panels {
                    if cancelled() {
                        return Err(HelmholtzError::Cancelled);
                    }
                    updates.push(integrate_regular_pair(
                        &self.facets[i], &self.facets[j], k, i == j, self.pairs[offset + j - i],
                    ));
                }
                Ok(updates)
            };
            let rows = frequencies::on_ordered_workers(count, count, cancelled, &integrate)?;
            for (row, updates) in rows.into_iter().enumerate() {
                poll(cancelled)?;
                let i = first + row;
                for (j, update) in (i..panels).zip(updates?) {
                    self.add_regular_pair(matrix, k, i, j, update);
                }
            }
        }
        Ok(())
    }

    fn add_regular_pair(&self, matrix: &mut [C64], k: f64, i: usize, j: usize, update: RegularPair) {
        let (pair, kij, kji) = update;
        let unknowns = self.unknowns();
        let vertices = self.vertices;
        let a = &self.facets[i];
        let b = &self.facets[j];

        matrix[(vertices + i) * unknowns + vertices + j] = C64::from_re(pair.single);
        for u in 0..3 {
            matrix[b.ids[u] * unknowns + vertices + i].re += kij[u];
            if i != j {
                matrix[a.ids[u] * unknowns + vertices + j].re += kji[u];
            }
            for v in 0..3 {
                if i == j && v < u {
                    continue;
                }
                let moment = if i == j {
                    0.5 * pair.shape[u][v] + 0.5 * pair.shape[v][u]
                } else {
                    pair.shape[u][v]
                };
                let value = k * k * dot(a.normal, b.normal) * moment
                    - dot(a.curl[u], b.curl[v]) * pair.single;
                let multiplicity = if i != j && a.ids[u] == b.ids[v] { 2.0 } else { 1.0 };
                add_upper_real(matrix, unknowns, a.ids[u], b.ids[v], multiplicity * value);
            }
        }
    }

    /// Solve a whole source batch with one complex symmetric operator/factor.
    /// All sources are validated before work; no partial batch is published.
    /// Cancellation reaches assembly, each dense LU elimination/substitution
    /// row, scaling/residual rows and outgoing-wave sums, not just frequencies.
    /// The immutable geometry remains reusable after any cancelled batch.
    /// # Errors
    /// Input/band/budget errors, cancellation, singular LU, nonfinite output,
    /// or failed backward-residual/physical outgoing-flux balance checks.
    pub fn solve_batch<'p>(&'p self,k:f64,medium:Medium,fields:&[&[C64]],
        mut cancelled:impl FnMut()->bool)->Result<Vec<Solution<'p,'s>>,HelmholtzError> {
        let frequency = self.factor_frequency(k, medium, fields, &mut cancelled)?;
        frequency.solve_fields(fields, &mut cancelled)
    }

    fn admit_frequency(
        &self, k: f64, medium: Medium, fields: &[&[C64]],
    ) -> Result<f64, HelmholtzError> {
        self.admit_work(fields.len())?;
        if !k.is_finite() || k<=0.0 || k>self.highest_k
            || !medium.density.is_finite() || medium.density<=0.0
            || !medium.sound_speed.is_finite() || medium.sound_speed<=0.0
            || fields.iter().any(|v|v.len()!=self.facets.len() || v.iter().any(|x|!finite(*x))) {
            return Err(bad("invalid reciprocal medium, source field or prepared band"));
        }
        let w=k*medium.sound_speed;let omega_rho=w*medium.density;
        if !omega_rho.is_finite() || omega_rho<=0.0 {return Err(bad("reciprocal Neumann scaling is unrepresentable"));}
        Ok(omega_rho)
    }

    /// Restore a local batch of (backward residual, P1/P0 coefficients).
    /// The caller verifies the cache integrity and source identity. The saved
    /// LU residual is range-checked, not recomputed. Surface work and outgoing
    /// power are evaluated again with the current geometry and source fields.
    /// # Errors
    /// Refuses invalid inputs or coefficients, excess work, cancellation, or
    /// a failed residual or flux check. No partial batch is returned.
    pub fn restore_batch<'p>(
        &'p self, k: f64, medium: Medium, fields: &[&[C64]],
        cached: Vec<(f64, Vec<C64>)>, mut cancelled: impl FnMut() -> bool,
    ) -> Result<Vec<Solution<'p, 's>>, HelmholtzError> {
        poll(&mut cancelled)?;
        self.admit_frequency(k, medium, fields)?;
        if cached.len() != fields.len() || cached.iter().any(|(residual, x)| {
            !(0.0..=1e-10).contains(residual) || x.len() != self.unknowns()
                || x.iter().any(|v| !finite(*v))
        }) {
            return Err(bad("invalid cached reciprocal coefficient batch or LU residual"));
        }
        let waves = self.waves(k, &mut cancelled)?;
        let mut output = Vec::with_capacity(fields.len());
        for ((residual, x), &velocity) in cached.into_iter().zip(fields) {
            output.push(self.finish_field(k, medium, velocity, x, residual, &waves, &mut cancelled)?);
        }
        poll(&mut cancelled)?;
        Ok(output)
    }

    fn factor_frequency(
        &self, k: f64, medium: Medium, fields: &[&[C64]],
        mut cancelled: impl FnMut() -> bool,
    ) -> Result<FactoredFrequency<'_, 's>, HelmholtzError> {
        poll(&mut cancelled)?;
        let omega_rho=self.admit_frequency(k,medium,fields)?;
        let (mut h,waves)=self.assemble(k,&mut cancelled)?;let n=self.unknowns();let nv=self.vertices;
        // Congruence scaling puts auxiliary and pressure equations in comparable
        // units, without changing source work, the physical neck mass or geometry.
        for i in 0..n {
            poll(&mut cancelled)?;
            for j in 0..n {
                let scale=(if i>=nv {1.0/self.length}else{1.0})
                    *(if j>=nv {1.0/self.length}else{1.0});
                h[i*n+j]=h[i*n+j].scale(scale);
            }
        }
        let lu=lu_complex_with_cancel(&h,n,&mut cancelled).map_err(lu_error)?;
        poll(&mut cancelled)?;
        Ok(FactoredFrequency { owner: self, k, medium, omega_rho, matrix: h, waves, lu })
    }
}

impl<'p, 's> FactoredFrequency<'p, 's> {
    fn solve_fields(
        &self,
        fields: &[&[C64]],
        cancelled: &mut impl FnMut() -> bool,
    ) -> Result<Vec<Solution<'p, 's>>, HelmholtzError> {
        let mut output = Vec::with_capacity(fields.len());
        for &velocity in fields {
            output.push(self.solve_field(velocity, false, &mut *cancelled)?);
        }
        poll(cancelled)?;
        Ok(output)
    }

    fn solve_field(
        &self,
        velocity: &[C64],
        refine: bool,
        mut cancelled: impl FnMut() -> bool,
    ) -> Result<Solution<'p, 's>, HelmholtzError> {
        poll(&mut cancelled)?;
        let owner = self.owner;
        let n = owner.unknowns();
        let medium = self.medium;
        let mut rhs = zeroed(n, C64::ZERO)?;
        for (f, &v) in owner.facets.iter().zip(velocity) {
            for a in f.ids {
                rhs[a] = rhs[a] + v * C64::new(0.0, self.omega_rho * f.area / 3.0);
            }
        }
        let mut x = rhs.clone();
        self.lu.solve_with_cancel(&mut x, &mut cancelled).map_err(lu_error)?;
        if x.iter().any(|&value| !finite(value)) {
            return Err(bad("nonfinite reciprocal LU solution"));
        }
        if refine {
            let mut correction = zeroed(n, C64::ZERO)?;
            for ((out, &b), row) in correction.iter_mut().zip(&rhs).zip(self.matrix.chunks_exact(n)) {
                poll(&mut cancelled)?;
                *out = refinement::residual_row(b, row, &x);
                if !finite(*out) {
                    return Err(bad("nonfinite reciprocal refinement residual"));
                }
            }
            self.lu.solve_with_cancel(&mut correction, &mut cancelled).map_err(lu_error)?;
            for (value, step) in x.iter_mut().zip(correction) {
                *value = *value + step;
                if !finite(*value) {
                    return Err(bad("nonfinite reciprocal refined solution"));
                }
            }
        }
        // The solved coefficients are fixed throughout the row audit.
        let mut solution_magnitudes = zeroed(n, 0.0)?;
        for (magnitude, &coefficient) in solution_magnitudes.iter_mut().zip(&x) {
            *magnitude = coefficient.abs();
        }
        let mut residual = 0.0_f64;
        let mut denominator = 0.0_f64;
        for (&b, row) in rhs.iter().zip(self.matrix.chunks_exact(n)) {
            poll(&mut cancelled)?;
            let mut value = C64::ZERO;
            let mut scale = b.abs();
            for ((&a, &x), &magnitude) in row.iter().zip(&x).zip(&solution_magnitudes) {
                value = value + a * x;
                scale += a.abs() * magnitude;
            }
            residual = residual.max((value - b).abs());
            denominator = denominator.max(scale);
        }
        let backward_residual = residual / denominator.max(f64::MIN_POSITIVE);
        if !backward_residual.is_finite() || backward_residual > 1e-10 {
            return Err(bad("reciprocal LU backward residual"));
        }
        for value in &mut x[owner.vertices..] {
            *value = value.scale(1.0 / owner.length);
        }
        owner.finish_field(self.k, medium, velocity, x, backward_residual, &self.waves, cancelled)
    }
}

impl<'s> Prepared<'s> {
    #[allow(clippy::too_many_arguments)]
    fn finish_field<'p>(
        &'p self, k: f64, medium: Medium, velocity: &[C64], x: Vec<C64>,
        backward_residual: f64, waves: &[Wave], mut cancelled: impl FnMut() -> bool,
    ) -> Result<Solution<'p, 's>, HelmholtzError> {
        let owner = self;
        let pressure: Vec<_> = owner.facets.iter().map(|f| {
            (x[f.ids[0]] + x[f.ids[1]] + x[f.ids[2]]).scale(1.0 / 3.0)
        }).collect();
        let mut surface_power = C64::ZERO;
        let mut apparent = 0.0;
        for ((p, v), f) in pressure.iter().zip(velocity).zip(&owner.facets) {
            surface_power = surface_power + *p * v.conj().scale(0.5 * f.area);
            apparent += 0.5 * f.area * p.abs() * v.abs();
        }
        let mut outgoing = 0.0;
        for wave in waves {
            poll(&mut cancelled)?;
            let mut forward = C64::ZERO;
            let mut opposite = C64::ZERO;
            for (a, c) in wave.coefficients.iter().zip(&x) {
                forward = forward + *a * *c;
                opposite = opposite + a.conj() * *c;
            }
            outgoing += wave.weight * (forward.abs().powi(2) + opposite.abs().powi(2))
                / (32.0 * PI * PI * medium.density * medium.sound_speed);
        }
        let flux_balance = (surface_power.re - outgoing).abs()
            / apparent.max(outgoing).max(f64::MIN_POSITIVE);
        if !finite(surface_power) || !outgoing.is_finite() || !flux_balance.is_finite() || flux_balance > 1e-8 {
            return Err(bad("reciprocal surface work and outgoing flux disagree"));
        }
        Ok(Solution {
            owner,
            k,
            medium,
            pressure,
            velocity: velocity.to_vec(),
            coefficients: x,
            surface_power,
            outgoing_power_w: outgoing,
            flux_balance,
            backward_residual,
            panels_per_wavelength: owner.ppw_at_highest * owner.highest_k / k,
        })
    }
}

// Real Helmholtz remainders after analytic Laplace subtraction. Coincident
// quadrature nodes use the zero single-layer limit and coplanar double layer.
fn regular_real(k: f64, r: f64) -> (f64, f64) {
    if r == 0.0 {
        return (0.0, 0.0);
    }
    let z = k * r;
    let (sine, cosine) = det::sin_cos(0.5 * z);
    let numerator = if z.abs() < 1e-3 {
        let z2 = z * z;
        z2 * (0.5 + z2 * (-0.125 + z2 / 144.0))
    } else {
        // cos(z) + z*sin(z) - 1 without subtracting nearly equal cosines.
        2.0 * sine * (z * cosine - sine)
    };
    (
        -2.0 * sine * sine / (4.0 * PI * r),
        numerator / (4.0 * PI * r * r * r),
    )
}
struct Wave {weight:f64,coefficients:Vec<C64>}
impl Prepared<'_> {
    fn waves(&self,k:f64,cancelled:&mut impl FnMut()->bool)->Result<Vec<Wave>,HelmholtzError> {
        let mut waves=Vec::new();
        for (direction,weight) in directions(self.budget.angular_refinement) {
            poll(cancelled)?;
            let coefficients=self.wave_coefficients(k,direction)?;
            waves.push(Wave {weight,coefficients});
        }
        Ok(waves)
    }
    fn wave_coefficients(&self,k:f64,direction:Point)->Result<Vec<C64>,HelmholtzError> {
        let mut out=zeroed(self.unknowns(),C64::ZERO)?;
        for (i,f) in self.facets.iter().enumerate() {
            let derivative=C64::new(0.0,-k*dot(f.normal,direction));
            for sample in &f.samples {
                let phase=-k*dot(direction,sample.point);
                let (sine, cosine) = det::sin_cos(phase);
                let value = C64::new(cosine, sine).scale(sample.weight);
                out[self.vertices+i]=out[self.vertices+i]+value;
                for a in 0..3 {out[f.ids[a]]=out[f.ids[a]]+(value*derivative).scale(sample.shape[a]);}
            }
        }
        if out.iter().any(|v|!finite(*v)) {return Err(bad("reciprocal plane-wave integration overflow"));}
        Ok(out)
    }
}

/// Upper-triangle rows and columns per Gram tile. One tile's entries stay in
/// cache while every direction updates them, instead of the whole n^2 operator
/// streaming through memory once per direction.
const GRAM_TILE:usize=64;

/// Add the plane-wave identity for Im G to the symmetric operator. Every upper
/// entry takes the directions in their declared order, with the same scalar
/// operations as a direction-by-direction sweep, so the tiling changes no bit.
/// The lower triangle is mirrored once at the end. Polls once per tile.
fn add_gram(h:&mut [C64],n:usize,k:f64,waves:&[Wave],cancelled:&mut impl FnMut()->bool)->Result<(),HelmholtzError> {
    let scales:Vec<f64>=waves.iter().map(|wave|k*wave.weight/(8.0*PI*PI)).collect(); // antipodal pairs
    let accumulate_band = |rows: &mut [C64], first_row, cancelled: &mut dyn FnMut() -> bool| {
        for j0 in (first_row..n).step_by(GRAM_TILE) {
            if cancelled() {
                return Err(HelmholtzError::Cancelled);
            }
            let j1 = (j0 + GRAM_TILE).min(n);
            gram::accumulate_tile(rows, n, first_row, j0..j1, waves, &scales);
        }
        Ok(())
    };
    let bands = n.div_ceil(GRAM_TILE);
    let workers = if cfg!(target_arch = "wasm32") {
        1
    } else {
        crate::helmholtz::dense_workers().min(bands).min(32)
    };
    if workers <= 1 {
        for i0 in (0..n).step_by(GRAM_TILE) {
            let i1 = (i0 + GRAM_TILE).min(n);
            accumulate_band(&mut h[i0 * n..i1 * n], i0, cancelled)?;
        }
    } else {
        // A worker gets a disjoint band directly in the matrix. The early
        // bands have more upper entries, so let workers take the next band
        // as they finish. Each band takes its lock only once.
        let rows: Vec<_> = h.chunks_mut(n * GRAM_TILE).map(std::sync::Mutex::new).collect();
        let accumulate = |band: usize, cancelled: &mut dyn FnMut() -> bool| {
            let mut entries = rows[band]
                .lock()
                .map_err(|_| bad("poisoned reciprocal Gram row band"))?;
            accumulate_band(&mut entries, band * GRAM_TILE, cancelled)
        };
        for result in frequencies::on_ordered_workers(bands, workers, cancelled, &accumulate)? {
            result?;
        }
    }
    for i in 0..n {
        poll(cancelled)?;
        for j in i+1..n {h[j*n+i]=h[i*n+j];}
    }
    Ok(())
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod cancellation_tests;
