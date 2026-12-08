//! Full sparse pressure with work-conjugate openings on shared exterior facets.

use super::{
    Aperture, ApertureImpedance, ApertureRoute, ApertureRow, BoundOpenings, BoundaryLayerGeometry,
    BoundaryMode, CancelGate, DEFAULT_PORT_RELATIVE_TOLERANCE, ExteriorSample, GasState,
    HelmholtzError, HelmholtzFe, Medium, OpeningGeometry, OpeningProjection, RadiationBudget,
    RadiationClosure, RadiationError, RadiationResponse, SpherePanels, bad, bind_opening_geometry,
    boundary_layer_transport, checked_exterior_source, face_key, poll, projection,
};
use fs_bem::helmholtz::aperture::{
    multipole::{QualifiedApertureMultipoles, validate_galerkin_reference_binding},
    reciprocity_and_passivity,
};
use fs_bem::reciprocal_radiation::Budget as GalerkinBudget;
use fs_feec::acoustics::helmholtz::multiport::sparse::{
    MAX_SPARSE_PORT_MODES, PreparedSparseScattering, SparseInteriorLimits, SparseInteriorMultiport,
    SparseInteriorWall,
};
use fs_math::c64::C64;
use std::collections::BTreeSet;
use std::sync::Arc;

/// Original sparse pressure coordinates coupled to native exterior radiation.
/// Radiating traces may share exact outward facets or use explicitly charted
/// overlapping support on independently triangulated curved surfaces.
pub struct SparseRadiatingInterior<'f, 'c, 'surface> {
    interior: SparseInteriorMultiport<'f, 'c>,
    openings: BoundOpenings<'surface>,
}

/// A harmonic exterior load bound to one surface, gas and ordered
/// aperture bank. It retains no FE pressure coordinates or factors.
pub struct PreparedExteriorRadiation<'surface> {
    surface: &'surface SpherePanels,
    apertures: Arc<[Aperture]>,
    medium: Medium,
    frequency_hz: f64,
    sample: ExteriorSample,
}

impl PreparedExteriorRadiation<'_> {
    /// The original native impedance artifact, including every row in the
    /// sweep and its band declaration.
    pub fn source(&self) -> &ApertureImpedance {
        &self.sample.source
    }

    /// The native impedance and diagnostics at this handle's frequency.
    pub fn source_row(&self) -> &ApertureRow {
        self.sample.row()
    }

    fn matches(&self, openings: &BoundOpenings<'_>) -> bool {
        core::ptr::eq(self.surface, openings.surface)
            && self.medium.density.to_bits() == openings.gas.density.to_bits()
            && self.medium.sound_speed.to_bits() == openings.gas.sound_speed.to_bits()
            && (Arc::ptr_eq(&self.apertures, &openings.apertures)
                || (self.apertures.len() == openings.apertures.len()
                    && self
                        .apertures
                        .iter()
                        .zip(openings.apertures.iter())
                        .all(|(a, b)| {
                            a.reference_point.map(f64::to_bits)
                                == b.reference_point.map(f64::to_bits)
                                && a.normal.map(f64::to_bits) == b.normal.map(f64::to_bits)
                                && a.shape.len() == b.shape.len()
                                && a.shape
                                    .iter()
                                    .zip(&b.shape)
                                    .all(|(x, y)| x.to_bits() == y.to_bits())
                        })))
    }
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
        Self::bind(
            fe,
            ports,
            radiating_modes,
            surface,
            gas,
            walls,
            budget,
            sparse_limits,
            OpeningGeometry::MatchingFacets,
            gate,
        )
    }

    /// Bind independently triangulated physical openings via explicit outward
    /// charts. In `radiating_modes` order, the charts declare the original
    /// exterior panels that can receive each signed FE normal-velocity trace.
    ///
    /// # Errors
    /// Refuses ambiguous, insufficiently covered or separated charts, excessive
    /// pair work, cancellation, and the usual full-pressure admission errors.
    #[allow(clippy::too_many_arguments)]
    pub fn new_projected(
        fe: &'f HelmholtzFe<'c>,
        ports: &[BoundaryMode],
        radiating_modes: &[usize],
        surface: &'surface SpherePanels,
        gas: &GasState,
        walls: Option<(&[[u32; 3]], BoundaryLayerGeometry)>,
        budget: RadiationBudget,
        sparse_limits: SparseInteriorLimits,
        projection: OpeningProjection<'_>,
        gate: &CancelGate,
    ) -> Result<Self, RadiationError> {
        Self::bind(
            fe,
            ports,
            radiating_modes,
            surface,
            gas,
            walls,
            budget,
            sparse_limits,
            OpeningGeometry::Projected(projection),
            gate,
        )
    }

    /// Couple each declared mean opening with two transverse affine modes.
    ///
    /// Each radiating input is a positive per-facet constant on a distinct
    /// FE opening. Its chart supplies the transverse directions. The two
    /// added modes have zero net flow and unit RMS in the mean-flux measure.
    /// Original port and aperture indices are preserved and the pairs are
    /// appended in radiating order. Pass one positive wave reference per
    /// port, including the new modes, when preparing the solve.
    ///
    /// # Errors
    /// Refuses overlapping mean openings and unresolved transverse
    /// geometry. The original projection and pressure allowances must
    /// admit the entire expanded bank.
    #[allow(clippy::too_many_arguments)]
    pub fn new_projected_transverse(
        fe: &'f HelmholtzFe<'c>,
        ports: &[BoundaryMode],
        radiating_modes: &[usize],
        surface: &'surface SpherePanels,
        gas: &GasState,
        walls: Option<(&[[u32; 3]], BoundaryLayerGeometry)>,
        budget: RadiationBudget,
        sparse_limits: SparseInteriorLimits,
        projection: OpeningProjection<'_>,
        gate: &CancelGate,
    ) -> Result<Self, RadiationError> {
        poll(gate)?;
        let count = radiating_modes.len();
        if count == 0
            || count != projection.charts.len()
            || ports.len().saturating_add(count.saturating_mul(2)) > MAX_SPARSE_PORT_MODES
        {
            return Err(bad(
                "transverse opening bank exceeds its chart or port count",
            ));
        }
        let mut extended = ports.to_vec();
        let mut radiating = radiating_modes.to_vec();
        let mut charts = projection.charts.to_vec();
        let mut selected = BTreeSet::new();
        for (&index, chart) in radiating_modes.iter().zip(projection.charts) {
            let mean = ports
                .get(index)
                .ok_or_else(|| bad("transverse aperture needs an original mean mode"))?;
            for &(face, _) in &mean.traces {
                poll(gate)?;
                if !selected.insert(face_key(face)) {
                    return Err(bad("transverse mean openings must have disjoint faces"));
                }
            }
            let pair = projection::transverse_modes(fe, mean, chart, gate)?;
            radiating.extend(extended.len()..extended.len() + pair.len());
            extended.extend(pair);
            charts.extend([*chart; 2]);
        }
        Self::new_projected(
            fe,
            &extended,
            &radiating,
            surface,
            gas,
            walls,
            budget,
            sparse_limits,
            OpeningProjection {
                charts: &charts,
                ..projection
            },
            gate,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn bind(
        fe: &'f HelmholtzFe<'c>,
        ports: &[BoundaryMode],
        radiating_modes: &[usize],
        surface: &'surface SpherePanels,
        gas: &GasState,
        walls: Option<(&[[u32; 3]], BoundaryLayerGeometry)>,
        budget: RadiationBudget,
        sparse_limits: SparseInteriorLimits,
        geometry: OpeningGeometry<'_>,
        gate: &CancelGate,
    ) -> Result<Self, RadiationError> {
        let (driven_modes, apertures) = bind_opening_geometry(
            fe,
            ports,
            radiating_modes,
            surface,
            gas,
            budget,
            MAX_SPARSE_PORT_MODES,
            geometry,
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
                apertures: apertures.into(),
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

    /// P0 area means of the original signed FE trace on the exterior mesh.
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
        self.prepare_at(
            frequency_hz,
            reference_resistance,
            || self.openings.native_sample(frequency_hz, route, gate),
            gate,
        )
    }

    /// Evaluate the native exterior once for this immutable surface and its
    /// ordered aperture traces. The resulting load can outlive this FE model.
    pub fn prepare_exterior(
        &self,
        frequency_hz: f64,
        route: &ApertureRoute,
        gate: &CancelGate,
    ) -> Result<PreparedExteriorRadiation<'surface>, RadiationError> {
        let sample = self.openings.native_sample(frequency_hz, route, gate)?;
        self.retain_exterior(frequency_hz, sample, gate)
    }

    /// Evaluate a strictly increasing, positive frequency list in Hz. The
    /// Galerkin route shares one prepared exterior geometry. Returned handles
    /// are in input order and each selects one row in the shared native artifact.
    ///
    /// # Errors
    /// Refuses an invalid frequency list, exterior solver failure, a passivity
    /// deficit at any frequency, or cancellation.
    pub fn prepare_exterior_sweep(
        &self,
        frequencies_hz: &[f64],
        route: &ApertureRoute,
        gate: &CancelGate,
    ) -> Result<Vec<PreparedExteriorRadiation<'surface>>, RadiationError> {
        poll(gate)?;
        let omegas: Vec<_> = frequencies_hz
            .iter()
            .map(|hz| core::f64::consts::TAU * hz)
            .collect();
        let source = self.openings.native_source(&omegas, route, gate)?;
        frequencies_hz
            .iter()
            .enumerate()
            .map(|(index, &frequency_hz)| {
                let sample = ExteriorSample {
                    source: Arc::clone(&source),
                    index,
                };
                self.retain_exterior(frequency_hz, sample, gate)
            })
            .collect()
    }

    /// Bind exact frequencies from an already solved Galerkin artifact.
    ///
    /// The bank must match the exterior geometry, ordered traces, gas and
    /// angular refinement. Each selected row is checked against its stored
    /// reciprocity and passivity diagnostics. The returned handles share the
    /// original artifact and enter the usual sparse pressure and work audit.
    ///
    /// # Errors
    /// Refuses missing or unordered frequencies, incompatible binding,
    /// inconsistent diagnostics, nonpassive or nonreciprocal rows, and
    /// cancellation.
    pub fn bind_galerkin_exterior(
        &self,
        frequencies_hz: &[f64],
        source: Arc<ApertureImpedance>,
        angular_refinement: u32,
        gate: &CancelGate,
    ) -> Result<Vec<PreparedExteriorRadiation<'surface>>, RadiationError> {
        poll(gate)?;
        if frequencies_hz.is_empty() {
            return Err(bad("Galerkin exterior replay needs at least one frequency"));
        }
        validate_galerkin_reference_binding(
            self.openings.surface,
            &self.openings.apertures,
            Medium::from(&self.openings.gas),
            angular_refinement,
            &source,
            gate,
        )
        .map_err(|error| match error {
            HelmholtzError::Cancelled => RadiationError::Cancelled,
            error => RadiationError::Exterior(error.into()),
        })?;

        let mut previous_omega = 0.0;
        let mut handles = Vec::with_capacity(frequencies_hz.len());
        for &frequency_hz in frequencies_hz {
            poll(gate)?;
            let omega = core::f64::consts::TAU * frequency_hz;
            if !omega.is_finite() || omega <= previous_omega {
                return Err(bad(
                    "Galerkin exterior replay needs an increasing finite band",
                ));
            }
            let index = source
                .rows
                .binary_search_by(|row| row.omega.total_cmp(&omega))
                .map_err(|_| bad("Galerkin exterior reference has no exact frequency row"))?;
            let row = &source.rows[index];
            let norm_sq = row.impedance.iter().map(|z| z.norm_sq()).sum::<f64>();
            if !(norm_sq > 0.0 && norm_sq.is_finite()) {
                return Err(bad("Galerkin exterior row has an unrepresentable norm"));
            }
            let (reciprocity, passivity) =
                reciprocity_and_passivity(&row.impedance, source.apertures);
            if reciprocity >= 1.0e-12
                || passivity < -1.0e-12
                || (reciprocity.to_bits(), passivity.to_bits())
                    != (
                        row.reciprocity_defect.to_bits(),
                        row.passivity_margin.to_bits(),
                    )
            {
                return Err(bad("Galerkin exterior row failed replay diagnostics"));
            }
            handles.push(self.retain_exterior(
                frequency_hz,
                ExteriorSample {
                    source: Arc::clone(&source),
                    index,
                },
                gate,
            )?);
            previous_omega = omega;
        }
        Ok(handles)
    }

    /// Prepare one exterior frequency using the qualified compact provider.
    /// The provider uses Galerkin for requests outside its exact held-out set
    /// or for a different surface, gas or ordered aperture basis.
    ///
    /// # Errors
    /// Returns exterior solver, passivity, or cancellation refusals from the
    /// same admission path as [`Self::prepare_exterior`].
    pub fn prepare_exterior_with_multipoles(
        &self,
        frequency_hz: f64,
        multipoles: &QualifiedApertureMultipoles,
        galerkin_budget: GalerkinBudget,
        gate: &CancelGate,
    ) -> Result<PreparedExteriorRadiation<'surface>, RadiationError> {
        poll(gate)?;
        let omegas = [core::f64::consts::TAU * frequency_hz];
        let source = multipoles
            .bake_or_galerkin(
                self.openings.surface,
                &self.openings.apertures,
                &omegas,
                Medium::from(&self.openings.gas),
                galerkin_budget,
                gate,
            )
            .map_err(RadiationError::Exterior)?;
        let source = checked_exterior_source(source, &omegas)?;
        self.retain_exterior(frequency_hz, ExteriorSample { source, index: 0 }, gate)
    }

    fn retain_exterior(
        &self,
        frequency_hz: f64,
        sample: ExteriorSample,
        gate: &CancelGate,
    ) -> Result<PreparedExteriorRadiation<'surface>, RadiationError> {
        poll(gate)?;
        Ok(PreparedExteriorRadiation {
            surface: self.openings.surface,
            apertures: Arc::clone(&self.openings.apertures),
            medium: Medium::from(&self.openings.gas),
            frequency_hz,
            sample,
        })
    }

    /// Factor this pressure model at the retained exterior frequency.
    /// Reuse requires the same surface instance, exterior density, sound
    /// speed and ordered aperture projections. The interior basis, walls
    /// and wave references may vary.
    pub fn prepare_with_exterior(
        &self,
        exterior: &PreparedExteriorRadiation<'_>,
        reference_resistance: &[f64],
        gate: &CancelGate,
    ) -> Result<PreparedSparseRadiatingInterior<'_, 'f, 'c, 'surface>, RadiationError> {
        poll(gate)?;
        if !exterior.matches(&self.openings) {
            return Err(bad(
                "prepared exterior requires matching surface, medium and aperture traces",
            ));
        }
        self.prepare_at(
            exterior.frequency_hz,
            reference_resistance,
            || Ok(exterior.sample.clone()),
            gate,
        )
    }

    fn prepare_at(
        &self,
        frequency_hz: f64,
        reference_resistance: &[f64],
        sample: impl FnOnce() -> Result<ExteriorSample, RadiationError>,
        gate: &CancelGate,
    ) -> Result<PreparedSparseRadiatingInterior<'_, 'f, 'c, 'surface>, RadiationError> {
        poll(gate)?;
        let cancelled = || gate.is_requested();
        let interior =
            self.interior
                .prepare_scattering(frequency_hz, reference_resistance, &cancelled)?;
        let coupling = self.openings.prepare_with_sample(
            sample()?,
            reference_resistance,
            self.interior.port_areas_m2(),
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
    /// The original native artifact for this load's full frequency band.
    pub fn source(&self) -> &ApertureImpedance {
        &self.coupling.sample.source
    }

    /// The native impedance and diagnostics at the solved frequency.
    pub fn source_row(&self) -> &ApertureRow {
        self.coupling.sample.row()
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
