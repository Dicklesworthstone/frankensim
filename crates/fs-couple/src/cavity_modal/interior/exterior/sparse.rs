//! Full sparse pressure with work-conjugate openings on shared exterior facets.

use super::{
    Aperture, ApertureImpedance, ApertureRoute, BoundOpenings, BoundaryLayerGeometry, BoundaryMode,
    CancelGate, DEFAULT_PORT_RELATIVE_TOLERANCE, GasState, HelmholtzFe, OpeningGeometry,
    RadiationBudget, RadiationClosure, RadiationError, RadiationResponse, SpherePanels,
    bind_opening_geometry, boundary_layer_transport, poll,
};
use fs_feec::acoustics::helmholtz::multiport::sparse::{
    PreparedSparseScattering, SparseInteriorLimits, SparseInteriorMultiport, SparseInteriorWall,
};
use fs_math::c64::C64;

/// Original sparse pressure coordinates coupled to native exterior radiation.
/// Each radiating trace uses identical, outward-oriented FE and BEM facets.
/// The shared surface may be curved.
pub struct SparseRadiatingInterior<'f, 'c, 'surface> {
    interior: SparseInteriorMultiport<'f, 'c>,
    openings: BoundOpenings<'surface>,
}

/// Retained sparse Robin factor, full exterior impedance and modal closure at
/// one frequency. Drive changes reuse both the pressure and exterior solves.
pub struct PreparedSparseRadiatingInterior<'m, 'f, 'c, 'surface> {
    model: &'m SparseRadiatingInterior<'f, 'c, 'surface>,
    interior: PreparedSparseScattering<'m, 'f, 'c>,
    coupling: RadiationClosure,
}

impl<'f, 'c, 'surface> SparseRadiatingInterior<'f, 'c, 'surface> {
    /// Bind exact physical opening facets and a coherent gas state. Interior
    /// feeds are the remaining ordered modes. When supplied, walls carry the
    /// original isothermal thin-layer operator on disjoint interior facets.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        fe: &'f HelmholtzFe<'c>,
        ports: &[BoundaryMode],
        radiating_modes: &[usize],
        surface: &'surface SpherePanels,
        gas: &GasState,
        walls: Option<(&[[u32; 3]], BoundaryLayerGeometry)>,
        budget: RadiationBudget,
        sparse_limits: SparseInteriorLimits,
        gate: &CancelGate,
    ) -> Result<Self, RadiationError> {
        let (driven_modes, apertures) = bind_opening_geometry(
            fe,
            ports,
            radiating_modes,
            surface,
            gas,
            budget,
            OpeningGeometry::MatchingFacets,
            gate,
        )?;
        let transport = boundary_layer_transport(gas)?;
        let wall = walls.map(|(faces, geometry)| SparseInteriorWall {
            faces,
            transport,
            geometry,
        });
        let interior =
            SparseInteriorMultiport::new(fe, ports, wall, sparse_limits, &|| gate.is_requested())?;
        poll(gate)?;
        Ok(Self {
            interior,
            openings: BoundOpenings {
                surface,
                gas: *gas,
                radiating_modes: radiating_modes.to_vec(),
                driven_modes,
                apertures,
            },
        })
    }

    /// Original FE pressure owner and its ordered physical port areas.
    pub fn interior(&self) -> &SparseInteriorMultiport<'f, 'c> {
        &self.interior
    }

    /// Exterior radiation modes in original declared order.
    pub fn radiating_modes(&self) -> &[usize] {
        &self.openings.radiating_modes
    }

    /// Prescribed interior feeds in original mode order.
    pub fn driven_modes(&self) -> &[usize] {
        &self.openings.driven_modes
    }

    /// P0 area means of the original signed FE trace on each matched facet.
    pub fn apertures(&self) -> &[Aperture] {
        &self.openings.apertures
    }

    /// Prepare the full native BEM load and a reusable sparse Robin closure.
    pub fn prepare(
        &self,
        frequency_hz: f64,
        reference_resistance: &[f64],
        route: &ApertureRoute,
        gate: &CancelGate,
    ) -> Result<PreparedSparseRadiatingInterior<'_, 'f, 'c, 'surface>, RadiationError> {
        poll(gate)?;
        let cancelled = || gate.is_requested();
        let interior =
            self.interior
                .prepare_scattering(frequency_hz, reference_resistance, &cancelled)?;
        let coupling = self.openings.prepare(
            frequency_hz,
            reference_resistance,
            self.interior.port_areas_m2(),
            route,
            || interior.scattering(&cancelled).map_err(Into::into),
            gate,
        )?;
        Ok(PreparedSparseRadiatingInterior {
            model: self,
            interior,
            coupling,
        })
    }
}

impl<'m, 'f, 'c, 'surface> PreparedSparseRadiatingInterior<'m, 'f, 'c, 'surface> {
    /// Native BEM impedance and solver diagnostics before unit conversion.
    pub fn source(&self) -> &ApertureImpedance {
        &self.coupling.source
    }

    /// Exterior reaction impedance in the FE convention and modal volume-flow units.
    pub fn reaction_impedance(&self) -> &[C64] {
        &self.coupling.reaction_impedance
    }

    /// Retained sparse pressure factor and its resource statistics.
    pub fn interior(&self) -> &PreparedSparseScattering<'m, 'f, 'c> {
        &self.interior
    }

    /// Close driven inward flows against the full exterior and audit the
    /// original pressure, normal flow, radiation work and wall work.
    pub fn response(
        &self,
        driven_inward_flow_m3_s: &[C64],
        gate: &CancelGate,
    ) -> Result<RadiationResponse, RadiationError> {
        self.response_with_tolerance(
            driven_inward_flow_m3_s,
            DEFAULT_PORT_RELATIVE_TOLERANCE,
            gate,
        )
    }

    /// Close the same load with an explicit physical port residual tolerance.
    pub fn response_with_tolerance(
        &self,
        driven_inward_flow_m3_s: &[C64],
        maximum_port_relative_residual: f64,
        gate: &CancelGate,
    ) -> Result<RadiationResponse, RadiationError> {
        let mut incident = self.coupling.driven_incident(
            &self.model.openings,
            driven_inward_flow_m3_s,
            maximum_port_relative_residual,
            gate,
        )?;
        self.coupling.solve_incident(&mut incident, gate)?;
        let result = self.interior.response(&incident, &|| gate.is_requested())?;
        self.coupling.finish_response(
            &self.model.openings,
            driven_inward_flow_m3_s,
            result.field,
            |_| Ok(result.wall_power),
            maximum_port_relative_residual,
            gate,
        )
    }
}
