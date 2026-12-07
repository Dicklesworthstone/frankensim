//! Sparse, full-space frequency-domain pressure solves for spatial ports.
//!
//! The projected coordinates and exp(+i omega t) convention are the same as
//! InteriorMultiport. The pressure space and wall matrices remain sparse.
//! A lossy complex symmetric operator A+iB is factored as the real symmetric
//! operator [A,-B;-B,-A], with the imaginary RHS sign reversed. This embedding
//! retains the original operator and physical loss terms.

use super::super::boundary_layer::{
    BoundaryLayerGeometry, BoundaryLayerPower, BoundaryLayerTransport, wall_forms,
};
use super::{BoundaryMode, InteriorPortResponse, finite, invalid};
use crate::acoustics::helmholtz::{AcousticFeError, HelmholtzFe};
use fs_math::c64::C64;
use fs_sparse::direct::{
    DirectLimits, DirectOrdering, FactorStats, LdltError, LdltFactor, LdltOptions, SymbolicLdlt,
};
use fs_sparse::{Coo, Csr};

mod scattering;
pub use scattering::PreparedSparseScattering;

/// Maximum spatial port count in a full sparse pressure solve.
pub const MAX_SPARSE_PORT_MODES: usize = 256;

/// Sparse factor limits and the original pressure-coordinate ceiling.
/// The limits bound native matrix work and payload. Mesh storage and process
/// overhead are additional.
#[derive(Debug, Clone, Copy)]
pub struct SparseInteriorLimits {
    /// Maximum original pressure DOFs, inclusive.
    pub max_pressure_dofs: usize,
    /// Maximum native numeric factor and scratch bytes.
    pub max_factor_bytes: usize,
    /// Native symbolic, work, and frontal limits.
    pub direct: DirectLimits,
    /// Ordering admitted by the bounded sparse factor (AMD or natural).
    pub ordering: DirectOrdering,
    /// Maximum componentwise backward error of the assembled pressure system.
    pub residual_tolerance: f64,
}

/// Selected stationary isothermal walls and their thin-layer admission data.
#[derive(Debug, Clone, Copy)]
pub struct SparseInteriorWall<'a> {
    /// Exterior boundary triangles of the interior mesh, disjoint from ports.
    pub faces: &'a [[u32; 3]],
    /// Transport coefficients of the gas at the walls.
    pub transport: BoundaryLayerTransport,
    /// Smallest wall length scales and the admitted layer-depth ratio.
    pub geometry: BoundaryLayerGeometry,
}

/// Physical operator, factorization, or residual refusal.
#[derive(Debug, Clone, PartialEq)]
pub enum SparseInteriorError {
    /// Invalid physical input, cancellation or a native factor refusal.
    Acoustic(AcousticFeError),
    /// The solved pressure fails the declared backward-error bound.
    Residual {
        /// Largest componentwise defect observed in the assembled equation.
        observed: f64,
        /// Caller-supplied limit on the componentwise backward error.
        maximum: f64,
    },
}

impl core::fmt::Display for SparseInteriorError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Acoustic(error) => error.fmt(f),
            Self::Residual { observed, maximum } => {
                write!(
                    f,
                    "FS-FEEC-ACOUSTICS: sparse pressure backward error {observed:e} exceeds {maximum:e}"
                )
            }
        }
    }
}

impl std::error::Error for SparseInteriorError {}

impl From<AcousticFeError> for SparseInteriorError {
    fn from(error: AcousticFeError) -> Self {
        Self::Acoustic(error)
    }
}

impl From<LdltError> for SparseInteriorError {
    fn from(error: LdltError) -> Self {
        match error {
            LdltError::Cancelled => AcousticFeError::Cancelled.into(),
            error => AcousticFeError::Factor(error).into(),
        }
    }
}

struct Wall {
    stiffness: Csr,
    mass: Csr,
    transport: BoundaryLayerTransport,
    geometry: BoundaryLayerGeometry,
}

/// Retained sparse FE forms and ordered work-conjugate pressure/flow ports.
pub struct SparseInteriorMultiport<'f, 'c> {
    fe: &'f HelmholtzFe<'c>,
    loads: Vec<Vec<(usize, f64)>>,
    areas_m2: Vec<f64>,
    wall: Option<Wall>,
    limits: SparseInteriorLimits,
}

/// One frequency's unmodified pressure operator and reusable sparse factor.
pub struct PreparedSparseInterior<'m, 'f, 'c> {
    model: &'m SparseInteriorMultiport<'f, 'c>,
    matrix: Csr,
    factor: LdltFactor,
    embedded: bool,
    omega_rho: f64,
    viscous: f64,
    thermal: f64,
}

/// Original pressure amplitudes, modal flows and the physical wall-loss split.
#[derive(Debug, Clone)]
pub struct SparseInteriorResponse {
    /// Complete original pressure coordinates and their ordered port trace.
    pub field: InteriorPortResponse,
    /// Separate viscous and thermal wall dissipation in watts.
    pub wall_power: BoundaryLayerPower,
    /// Maximum componentwise residual relative to the assembled equations.
    pub backward_error: f64,
}

fn poll(cancelled: &dyn Fn() -> bool) -> Result<(), SparseInteriorError> {
    if cancelled() {
        Err(AcousticFeError::Cancelled.into())
    } else {
        Ok(())
    }
}

impl<'f, 'c> SparseInteriorMultiport<'f, 'c> {
    /// Bind real spatial traces on the original FE boundary. The pressure
    /// and inward flow follow the same area normalization as the dense owner.
    pub fn new(
        fe: &'f HelmholtzFe<'c>,
        ports: &[BoundaryMode],
        wall: Option<SparseInteriorWall<'_>>,
        limits: SparseInteriorLimits,
        cancelled: &dyn Fn() -> bool,
    ) -> Result<Self, SparseInteriorError> {
        poll(cancelled)?;
        if fe.ndof() == 0 || fe.ndof() > limits.max_pressure_dofs {
            return Err(invalid("sparse full pressure exceeds its declared DOF cap").into());
        }
        if ports.is_empty() || ports.len() > MAX_SPARSE_PORT_MODES {
            return Err(
                invalid("interior port mode count outside 1..=MAX_SPARSE_PORT_MODES").into(),
            );
        }
        if limits.max_factor_bytes == 0
            || !limits.residual_tolerance.is_finite()
            || limits.residual_tolerance <= 0.0
            || matches!(limits.ordering, DirectOrdering::NestedDissection(_))
        {
            return Err(invalid("invalid bounded sparse pressure controls").into());
        }
        let mut loads = Vec::with_capacity(ports.len());
        let mut areas_m2 = Vec::with_capacity(ports.len());
        let mut faces = Vec::with_capacity(ports.len());
        for port in ports {
            poll(cancelled)?;
            let (values, selected, area) = port.normalized_load(fe)?;
            loads.push(
                values
                    .into_iter()
                    .enumerate()
                    .filter(|(_, value)| *value != 0.0)
                    .collect(),
            );
            areas_m2.push(area);
            faces.push(selected);
        }
        let wall = wall
            .map(|wall| {
                let port_faces: Vec<_> = faces.iter().map(Vec::as_slice).collect();
                let (stiffness, mass) = wall_forms(
                    fe,
                    wall.faces,
                    &port_faces,
                    wall.transport,
                    wall.geometry,
                    cancelled,
                )?;
                Ok::<_, AcousticFeError>(Wall {
                    stiffness,
                    mass,
                    transport: wall.transport,
                    geometry: wall.geometry,
                })
            })
            .transpose()?;
        poll(cancelled)?;
        Ok(Self {
            fe,
            loads,
            areas_m2,
            wall,
            limits,
        })
    }

    /// Physical support areas in port order.
    pub fn port_areas_m2(&self) -> &[f64] {
        &self.areas_m2
    }

    /// Factor the original prescribed-flow equations. A numerically singular
    /// lossless cavity frequency refuses through the sparse factor's pivots.
    pub fn prepare(
        &self,
        frequency_hz: f64,
        cancelled: &dyn Fn() -> bool,
    ) -> Result<PreparedSparseInterior<'_, 'f, 'c>, SparseInteriorError> {
        self.prepare_system(frequency_hz, None, cancelled)
    }

    fn prepare_system(
        &self,
        frequency_hz: f64,
        robin_roots: Option<&[f64]>,
        cancelled: &dyn Fn() -> bool,
    ) -> Result<PreparedSparseInterior<'_, 'f, 'c>, SparseInteriorError> {
        poll(cancelled)?;
        let medium = self.fe.medium();
        let omega = core::f64::consts::TAU * frequency_hz;
        let omega_rho = omega * medium.density_kg_m3;
        let k_squared = (omega / medium.sound_speed_m_s).powi(2);
        if !omega_rho.is_finite() || omega_rho <= 0.0 || !k_squared.is_finite() {
            return Err(invalid("invalid sparse interior frequency").into());
        }
        let (viscous, thermal) = match &self.wall {
            Some(wall) => {
                wall.transport
                    .isothermal_coefficients(medium, wall.geometry, frequency_hz)?
            }
            None => (0.0, 0.0),
        };
        let embedded = viscous != 0.0 || thermal != 0.0 || robin_roots.is_some();
        let stiffness = self.fe.stiffness();
        let mass = self.fe.mass();
        let border_size = robin_roots.map_or(0, <[f64]>::len);
        let dimension = self
            .fe
            .ndof()
            .checked_add(border_size)
            .and_then(|n| n.checked_mul(if embedded { 2 } else { 1 }))
            .ok_or_else(|| invalid("sparse pressure system dimension overflow"))?;
        let mut entries = stiffness.nnz().saturating_add(mass.nnz());
        if embedded {
            entries = entries.saturating_mul(2);
            if let Some(wall) = &self.wall {
                entries = entries.saturating_add(
                    wall.stiffness
                        .nnz()
                        .saturating_add(wall.mass.nnz())
                        .saturating_mul(4),
                );
            }
        }
        if robin_roots.is_some() {
            for load in &self.loads {
                entries = entries.saturating_add(load.len().saturating_mul(4).saturating_add(2));
            }
        }
        let cap = self.limits.direct.max_symbolic_entries;
        if entries.saturating_add(dimension) > cap {
            return Err(LdltError::SymbolicBudget {
                entries: entries.saturating_add(dimension),
                cap,
            }
            .into());
        }
        let mut builder = Coo::with_capacity(dimension, dimension, entries);
        add_form(&mut builder, stiffness, 1.0, 0.0, embedded, cancelled)?;
        add_form(&mut builder, mass, -k_squared, 0.0, embedded, cancelled)?;
        if let Some(wall) = &self.wall {
            if viscous != 0.0 {
                add_form(
                    &mut builder,
                    &wall.stiffness,
                    -viscous,
                    viscous,
                    embedded,
                    cancelled,
                )?;
            }
            if thermal != 0.0 {
                add_form(
                    &mut builder,
                    &wall.mass,
                    -thermal,
                    thermal,
                    embedded,
                    cancelled,
                )?;
            }
        }
        if let Some(roots) = robin_roots {
            self.add_robin_border(&mut builder, omega_rho, roots, cancelled)?;
        }
        let matrix = builder.assemble();
        drop(builder);
        let cancelled = || cancelled();
        let pattern = SymbolicLdlt::analyze_bounded(
            &matrix,
            self.limits.ordering,
            &self.limits.direct,
            &cancelled,
        )?;
        let options = LdltOptions {
            max_factor_bytes: Some(self.limits.max_factor_bytes),
            ..LdltOptions::default()
        };
        let factor = pattern.factor_bounded(&matrix, &options, &self.limits.direct, &cancelled)?;
        poll(&cancelled)?;
        Ok(PreparedSparseInterior {
            model: self,
            matrix,
            factor,
            embedded,
            omega_rho,
            viscous,
            thermal,
        })
    }
}

fn add_form(
    builder: &mut Coo,
    form: &Csr,
    real: f64,
    imaginary: f64,
    embedded: bool,
    cancelled: &dyn Fn() -> bool,
) -> Result<(), SparseInteriorError> {
    for row in 0..form.nrows() {
        poll(cancelled)?;
        let (columns, values) = form.row(row);
        for (&column, &value) in columns.iter().zip(values) {
            let a = real * value;
            if embedded {
                builder.push(2 * row, 2 * column, a);
                builder.push(2 * row + 1, 2 * column + 1, -a);
                if imaginary != 0.0 {
                    let b = -imaginary * value;
                    builder.push(2 * row, 2 * column + 1, b);
                    builder.push(2 * row + 1, 2 * column, b);
                }
            } else {
                builder.push(row, column, a);
            }
        }
    }
    Ok(())
}

impl PreparedSparseInterior<'_, '_, '_> {
    /// Underlying native factor size, work and memory evidence.
    pub fn factor_stats(&self) -> &FactorStats {
        self.factor.stats()
    }

    /// Resolve any simultaneous complex inward port flows using the same factor.
    pub fn response(
        &self,
        inward_flow_m3_s: &[C64],
        cancelled: &dyn Fn() -> bool,
    ) -> Result<SparseInteriorResponse, SparseInteriorError> {
        let rhs = self.source_rhs(inward_flow_m3_s, cancelled)?;
        let mut solved = rhs.clone();
        let mut backward_error: f64 = 0.0;
        for (load, response) in rhs
            .chunks_exact(self.matrix.nrows())
            .zip(solved.chunks_exact_mut(self.matrix.nrows()))
        {
            poll(cancelled)?;
            self.factor.solve_in_place(response);
            backward_error = backward_error.max(self.backward_error(load, response, cancelled)?);
        }
        self.form_response(inward_flow_m3_s, &solved, backward_error, cancelled)
    }

    fn solution_indices(&self, dof: usize) -> (usize, usize) {
        if self.embedded {
            (2 * dof, 2 * dof + 1)
        } else {
            (dof, self.model.fe.ndof() + dof)
        }
    }

    fn source_rhs(
        &self,
        inward_flow_m3_s: &[C64],
        cancelled: &dyn Fn() -> bool,
    ) -> Result<Vec<f64>, SparseInteriorError> {
        poll(cancelled)?;
        if inward_flow_m3_s.len() != self.model.loads.len()
            || inward_flow_m3_s.iter().any(|&value| !finite(value))
        {
            return Err(invalid("interior modal flow shape or nonfinite value").into());
        }
        let n = self.model.fe.ndof();
        let mut rhs = vec![0.0; 2 * n];
        for (load, &flow) in self.model.loads.iter().zip(inward_flow_m3_s) {
            poll(cancelled)?;
            let re = -self.omega_rho * flow.im;
            let im = self.omega_rho * flow.re;
            for &(dof, weight) in load {
                let (i, j) = self.solution_indices(dof);
                rhs[i] += re * weight;
                rhs[j] += im * weight;
            }
        }
        if self.embedded {
            for imaginary in rhs.iter_mut().skip(1).step_by(2) {
                *imaginary = -*imaginary;
            }
        }
        if rhs.iter().any(|value| !value.is_finite()) {
            return Err(invalid("sparse interior source overflow").into());
        }
        Ok(rhs)
    }

    fn form_response(
        &self,
        inward_flow_m3_s: &[C64],
        solved: &[f64],
        backward_error: f64,
        cancelled: &dyn Fn() -> bool,
    ) -> Result<SparseInteriorResponse, SparseInteriorError> {
        let amplitudes: Vec<_> = (0..self.model.fe.ndof())
            .map(|dof| {
                let (i, j) = self.solution_indices(dof);
                [solved[i], solved[j]]
            })
            .collect();
        let pressure_pa: Vec<_> = self
            .model
            .loads
            .iter()
            .map(|load| {
                load.iter().fold(C64::ZERO, |sum, &(dof, weight)| {
                    let [re, im] = amplitudes[dof];
                    sum + C64::new(re, im).scale(weight)
                })
            })
            .collect();
        if pressure_pa.iter().any(|&value| !finite(value)) {
            return Err(invalid("sparse interior pressure projection overflow").into());
        }
        let wall_power = self.wall_power(&amplitudes, cancelled)?;
        poll(cancelled)?;
        Ok(SparseInteriorResponse {
            field: InteriorPortResponse {
                pressure_pa,
                inward_flow_m3_s: inward_flow_m3_s.to_vec(),
                amplitudes,
                boundary_source_power_w: 0.0,
                volume_source_power_w: 0.0,
            },
            wall_power,
            backward_error,
        })
    }

    /// Extract every ordered impedance column without symmetrizing the result.
    pub fn impedance(&self, cancelled: &dyn Fn() -> bool) -> Result<Vec<C64>, SparseInteriorError> {
        let count = self.model.loads.len();
        let mut matrix = vec![C64::ZERO; count * count];
        let mut flows = vec![C64::ZERO; count];
        let mut store = |column, response: SparseInteriorResponse| {
            for (row, value) in response.field.pressure_pa.into_iter().enumerate() {
                matrix[row * count + column] = value;
            }
        };
        let grouped = count / 4 * 4;
        if grouped != 0 {
            self.impedance_groups(grouped, &mut flows, &mut store, cancelled)?;
        }
        for column in grouped..count {
            flows[column] = C64::ONE;
            let response = self.response(&flows, cancelled)?;
            flows[column] = C64::ZERO;
            store(column, response);
        }
        Ok(matrix)
    }

    fn impedance_groups(
        &self,
        end: usize,
        flows: &mut [C64],
        store: &mut impl FnMut(usize, SparseInteriorResponse),
        cancelled: &dyn Fn() -> bool,
    ) -> Result<(), SparseInteriorError> {
        poll(cancelled)?;
        let size = 2 * self.model.fe.ndof();
        let mut solutions = vec![[0.0; 4]; size];
        let mut solution = vec![0.0; size];
        for start in (0..end).step_by(4) {
            let mut loads: [Vec<f64>; 4] = Default::default();
            for (lane, load) in loads.iter_mut().enumerate() {
                flows[start + lane] = C64::ONE;
                *load = self.source_rhs(flows, cancelled)?;
                flows[start + lane] = C64::ZERO;
                for (row, &value) in solutions.iter_mut().zip(load.iter()) {
                    row[lane] = value;
                }
            }
            for rows in solutions.chunks_exact_mut(self.matrix.nrows()) {
                poll(cancelled)?;
                self.factor.solve_four_in_place(rows);
            }
            for (lane, load) in loads.iter().enumerate() {
                for (row, value) in solutions.iter().zip(&mut solution) {
                    *value = row[lane];
                }
                let mut backward_error: f64 = 0.0;
                for (load, response) in load
                    .chunks_exact(self.matrix.nrows())
                    .zip(solution.chunks_exact(self.matrix.nrows()))
                {
                    backward_error =
                        backward_error.max(self.backward_error(load, response, cancelled)?);
                }
                let column = start + lane;
                flows[column] = C64::ONE;
                let response = self.form_response(flows, &solution, backward_error, cancelled)?;
                flows[column] = C64::ZERO;
                store(column, response);
            }
        }
        Ok(())
    }

    fn backward_error(
        &self,
        rhs: &[f64],
        solution: &[f64],
        cancelled: &dyn Fn() -> bool,
    ) -> Result<f64, SparseInteriorError> {
        let mut worst: f64 = 0.0;
        for (row, &load) in rhs.iter().enumerate() {
            poll(cancelled)?;
            let (residual, absolute) = self.row_residual(row, load, solution)?;
            worst = worst.max(residual.abs() / absolute.max(f64::MIN_POSITIVE));
        }
        self.check_backward_error(worst)
    }

    fn row_residual(
        &self,
        row: usize,
        load: f64,
        solution: &[f64],
    ) -> Result<(f64, f64), SparseInteriorError> {
        let (columns, values) = self.matrix.row(row);
        let mut absolute = load.abs();
        let mut applied = 0.0;
        for (&column, &value) in columns.iter().zip(values) {
            let pressure = solution[column];
            applied = value.mul_add(pressure, applied);
            absolute += (value * pressure).abs();
        }
        if !applied.is_finite() || !absolute.is_finite() {
            return Err(invalid("sparse pressure solution or residual overflow").into());
        }
        Ok((load - applied, absolute))
    }

    fn check_backward_error(&self, worst: f64) -> Result<f64, SparseInteriorError> {
        let maximum = self.model.limits.residual_tolerance;
        if !worst.is_finite() || worst > maximum {
            return Err(SparseInteriorError::Residual {
                observed: worst,
                maximum,
            });
        }
        Ok(worst)
    }

    fn wall_power(
        &self,
        pressure: &[[f64; 2]],
        cancelled: &dyn Fn() -> bool,
    ) -> Result<BoundaryLayerPower, SparseInteriorError> {
        let Some(wall) = &self.model.wall else {
            return Ok(BoundaryLayerPower::default());
        };
        let power = |matrix: &Csr, coefficient| {
            let mut sum = 0.0;
            let mut absolute = 0.0;
            if coefficient != 0.0 {
                for (row, &[u, v]) in pressure.iter().enumerate() {
                    poll(cancelled)?;
                    let (columns, values) = matrix.row(row);
                    for (&column, &value) in columns.iter().zip(values) {
                        let [a, b] = pressure[column];
                        let term = value * (u * a + v * b);
                        sum += term;
                        absolute += term.abs();
                    }
                }
            }
            let work: f64 = (0.5 / self.omega_rho) * coefficient * sum;
            if !work.is_finite() || !absolute.is_finite() || sum < -128.0 * f64::EPSILON * absolute
            {
                return Err(invalid("boundary-layer power overflow or nonpassive form").into());
            }
            Ok::<_, SparseInteriorError>(work)
        };
        Ok(BoundaryLayerPower {
            viscous_w: power(&wall.stiffness, self.viscous)?,
            thermal_w: power(&wall.mass, self.thermal)?,
        })
    }
}

#[cfg(test)]
mod tests;
