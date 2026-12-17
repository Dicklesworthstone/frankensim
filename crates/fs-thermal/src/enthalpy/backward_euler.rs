//! Single-step backward-Euler residual over the existing thermal network.
//!
//! Unknowns are changes in CELL energy [J], in stable CellId order. For each
//! cell the public residual is m*(h_new-h_old) - dt*Q(h_new). Storage uses the
//! original mass and enthalpy law, including latent plateaus. Q is evaluated by
//! the SAME heat-rate routine used for explicit stepping. The caller supplies
//! a nonlinear solver; this module neither guesses derivatives nor accepts a
//! small iteration update in place of an actual local energy residual.
//!
//! Fixed cell geometry/inventory, immutable caloric laws, endpoint-evaluated
//! sources and conductances. The contact-patch ingress can change only exchange
//! topology and surface coverage. Optional entropy uses the original caloric laws.
//! Stateful physical owners may supply their original endpoint calorics through
//! the internal ingress; no kinetics or entropy chart is inferred here. No
//! moving mass or unconditional nonlinear-convergence claim. Refine time steps
//! independently of tolerances.

use super::*;

#[path = "backward_euler/boundaries.rs"]
mod boundaries;
pub use boundaries::{BoundaryConductances, BoundaryStepCoefficients};

#[path = "backward_euler/transport.rs"]
mod transport;
pub use transport::TransportStepCoefficients;

#[path = "backward_euler/exchanges.rs"]
mod exchanges;
pub use exchanges::{BoundaryExchangeStepCoefficients, BoundaryExchanges, PrescribedBathHeat};

#[path = "backward_euler/contacts.rs"]
mod contacts;
pub use contacts::ContactPatchEndpoint;

// Native Runge--Kutta stages retain the original storage/rate owner. Earlier
// stage heat is distinct from authored sources and from physical old enthalpy.
#[path = "backward_euler/stages.rs"]
mod stages;
pub(super) use stages::{StageHeat, StageQuadrature};

impl DepositionSimulation<'_> {
    /// Evaluate the ORIGINAL thermal rate owner's external power at this state.
    /// Trial sources add to authored sources; link replacements keep their
    /// original coverage. Internal link transfers are excluded from the result.
    /// No time, enthalpy, event cursor or accepted coefficient is changed.
    ///
    /// Coupled consumers can pass only their independent external sources here,
    /// omitting internal Joule/gas transfers, to measure supply without deriving
    /// it by subtraction from an already combined energy account. This is one
    /// bounded rate evaluation, not a thermal step or an energy certificate.
    pub fn external_step_power_w(
        &self,
        sources_w: &BTreeMap<CellId, f64>,
        conductances_w_k: &BTreeMap<u64, f64>,
        checkpoint: impl FnMut() -> Result<(), DepositionError>,
    ) -> Result<f64, DepositionError> {
        self.external_step_power_with_boundary_conductances(
            sources_w,
            conductances_w_k,
            &BoundaryConductances::default(),
            checkpoint,
        )
    }

    /// The same physical external-power query with endpoint total boundary
    /// conductances. Original temperatures, coverage and authored cell watts
    /// remain unchanged. Internal links still cancel from this account.
    pub fn external_step_power_with_boundary_conductances(
        &self,
        sources_w: &BTreeMap<CellId, f64>,
        conductances_w_k: &BTreeMap<u64, f64>,
        boundaries: &BoundaryConductances,
        mut checkpoint: impl FnMut() -> Result<(), DepositionError>,
    ) -> Result<f64, DepositionError> {
        checkpoint()?;
        let mut trial = self.clone();
        trial.set_step_conductances(conductances_w_k, &mut checkpoint)?;
        let mut rates = trial
            .heat_rates_with_boundaries(f64::MAX, boundaries, &mut checkpoint)?;
        trial.add_rate_sources(&mut rates, sources_w, &mut checkpoint)?;
        checkpoint()?;
        rates.external_w.value()
    }

    /// Check a coupled material binding against the timeline's actual borrowed
    /// caloric object, not merely one matching temperature sample or numeric ID.
    /// This compares in-process data addresses (not unstable trait vtable
    /// addresses); it is not portable content identity or material validation.
    /// Cloned timeline candidates keep the same original borrowed laws.
    pub fn uses_material_law(&self, id: MaterialId, law: &dyn ThermalLaw) -> bool {
        self.materials.get(&id).is_some_and(|actual| {
            std::ptr::addr_eq(
                &**actual as *const dyn ThermalLaw,
                law as *const dyn ThermalLaw,
            )
        })
    }
}

/// Endpoint-only additions and replacements, not persistent authored inputs.
#[derive(Debug)]
pub struct StepCoefficients<T> {
    /// Additional signed cell powers [W]. Omitted cells receive zero.
    pub sources_w: BTreeMap<CellId, f64>,
    /// Replacement total link conductances [W/K]. Omitted links retain theirs.
    pub conductances_w_k: BTreeMap<u64, f64>,
    /// The exact constitutive/current evaluation that supplied these fields.
    pub payload: T,
}

/// The exactly representable form of a candidate cell energy increment [J].
///
/// A nonzero increment that cannot change the cell's stored specific enthalpy
/// (`specific_h + increment / mass` rounds back to `specific_h`) is returned as
/// exactly `0.0`; any other value, including a nonfinite one, is returned
/// unchanged. This is the one owner of the predicate for Newton and line-search
/// iterates whose far-field components fall below the enthalpy coordinate's
/// resolution (`CONTRACT.md`, implicit conduction). It projects an ITERATE only:
/// the residual still charges every joule of source and flux, and the refusal in
/// [`BackwardEulerStep::evaluate`] of a nonzero increment that cannot move the
/// coordinate is unchanged for any vector passed to it directly.
#[must_use]
pub fn resolvable_increment_j(specific_h_j_kg: f64, increment_j: f64, mass_kg: f64) -> f64 {
    if specific_h_j_kg + increment_j / mass_kg == specific_h_j_kg {
        0.0
    } else {
        increment_j
    }
}

/// One frozen initial state and time interval for an externally solved residual.
pub struct BackwardEulerStep<'s, 'm> {
    initial: &'s DepositionSimulation<'m>,
    target_s: f64,
    duration_s: f64,
    ids: Vec<CellId>,
}

impl<'s, 'm> BackwardEulerStep<'s, 'm> {
    /// Prepare an interval without consuming events or changing initial state.
    /// Process start-time events first with `advance_to(current_time, ...)`.
    /// An event strictly inside the interval refuses. Events exactly at target
    /// remain pending in an accepted left-limit state; process them explicitly
    /// AFTER all coupled owners have accepted this interval. The next interval
    /// refuses until those events have been processed.
    pub fn new(
        initial: &'s DepositionSimulation<'m>,
        target_s: f64,
        checkpoint: impl FnMut() -> Result<(), DepositionError>,
    ) -> Result<Self, DepositionError> {
        Self::new_with_duration(initial, target_s, target_s - initial.time_s, checkpoint)
    }

    /// Prepare an interval whose physical duration is owned by another native
    /// clock, such as an integer number of fluid lattice steps. All heat rates
    /// use this duration directly; subtracting rounded endpoint timestamps must
    /// not silently change the amount of supplied or exchanged energy.
    ///
    /// The endpoint must agree with `initial.time_s() + duration_s` to clock
    /// roundoff. It still advances strictly, and original event admission uses
    /// that endpoint. The caller owns the physical duration; this constructor
    /// does not recover missing sub-timestamp events or certify time accuracy.
    pub fn new_with_duration(
        initial: &'s DepositionSimulation<'m>,
        target_s: f64,
        duration_s: f64,
        mut checkpoint: impl FnMut() -> Result<(), DepositionError>,
    ) -> Result<Self, DepositionError> {
        checkpoint()?;
        let rounded_target = initial.time_s + duration_s;
        let clock_allowance = 2.0 * f64::EPSILON * target_s.abs().max(initial.time_s.abs());
        if !target_s.is_finite()
            || !positive(duration_s)
            || target_s <= initial.time_s
            || !rounded_target.is_finite()
            || (target_s - rounded_target).abs() > clock_allowance
            || initial.cells.is_empty()
        {
            return Err(DepositionError::InvalidInput(
                "implicit step needs active cells, positive duration and a matching later target",
            ));
        }
        if initial.budget.max_substeps == 0 {
            return Err(DepositionError::Budget("thermal substeps"));
        }
        if initial
            .schedule
            .get(initial.cursor)
            .is_some_and(|e| e.time_s < target_s)
        {
            return Err(DepositionError::InvalidInput(
                "process pending events or split implicit step at the next event",
            ));
        }
        let mut ids = Vec::with_capacity(initial.cells.len());
        for (i, &id) in initial.cells.keys().enumerate() {
            if i % 256 == 0 {
                checkpoint()?;
            }
            ids.push(id);
        }
        checkpoint()?;
        Ok(Self {
            initial,
            target_s,
            duration_s,
            ids,
        })
    }

    /// Stable ordering of energy-increment unknowns and residual components.
    pub fn cell_ids(&self) -> &[CellId] {
        &self.ids
    }
    /// A Newton or line-search iterate with every component that cannot change
    /// its cell's stored enthalpy replaced by exactly `0.0`
    /// ([`resolvable_increment_j`]), in `cell_ids()` order. A generic solver
    /// that differentiates or line-searches over cell energies calls this on the
    /// iterate before [`Self::evaluate`]. A vector of the wrong length is
    /// returned unchanged so `evaluate` still refuses it.
    #[must_use]
    pub fn resolvable_increments_j(&self, energy_increments_j: &[f64]) -> Vec<f64> {
        if energy_increments_j.len() != self.ids.len() {
            return energy_increments_j.to_vec();
        }
        self.ids
            .iter()
            .zip(energy_increments_j)
            .map(|(id, &joules)| {
                let cell = &self.initial.cells[id];
                resolvable_increment_j(cell.specific_h_j_kg, joules, cell.mass_kg)
            })
            .collect()
    }
    /// Actual physical duration, not an explicit CFL-limited approximation.
    pub const fn duration_s(&self) -> f64 {
        self.duration_s
    }
    /// Physical endpoint at which coefficients and temperatures are evaluated.
    pub const fn target_s(&self) -> f64 {
        self.target_s
    }

    /// Evaluate a complete trial without publishing ANY physical history.
    /// The callback sees one endpoint state and must not mutate external physical
    /// history. It may retain immutable source payloads; no Clone bound is needed.
    /// Numerical solver work must have its own evaluation/iteration budget.
    /// Unknowns are joules added to each initial cell, NOT Kelvin or J/kg.
    /// Every material query and all signed source/link admission remain active.
    pub fn evaluate<T, E: From<DepositionError>>(
        &self,
        energy_increments_j: &[f64],
        resolve: impl FnOnce(&DepositionSimulation<'m>) -> Result<StepCoefficients<T>, E>,
        checkpoint: impl FnMut() -> Result<(), DepositionError>,
    ) -> Result<BackwardEulerTrial<'m, T>, E> {
        self.evaluate_entropy_option(
            energy_increments_j,
            |state| resolve(state).map(BoundaryStepCoefficients::from),
            false,
            checkpoint,
        )
    }

    /// Evaluate with a second, independently resolved map of signed cell powers
    /// in watts. Keep generated heat separate from the applied sources until
    /// the compensated cell and whole-step balances, even on the same cell.
    pub fn evaluate_with_generated_sources<T, E: From<DepositionError>>(
        &self,
        energy_increments_j: &[f64],
        resolve: impl FnOnce(
            &DepositionSimulation<'m>,
        ) -> Result<(StepCoefficients<T>, BTreeMap<CellId, f64>), E>,
        checkpoint: impl FnMut() -> Result<(), DepositionError>,
    ) -> Result<BackwardEulerTrial<'m, T>, E> {
        let checkpoint = std::cell::RefCell::new(checkpoint);
        let check = || (*checkpoint.borrow_mut())();
        self.evaluate_exchange_source_option(
            energy_increments_j,
            |state| {
                let (heat, generated_w) = resolve(state)?;
                let mut sources = SourcePowers::default();
                for (i, (id, watts)) in generated_w.into_iter().enumerate() {
                    if i % 256 == 0 {
                        check()?;
                    }
                    sources.add(state, id, watts)?;
                }
                let transport = TransportStepCoefficients::from(BoundaryStepCoefficients::from(heat));
                Ok((BoundaryExchangeStepCoefficients::from(transport), sources))
            },
            false,
            None,
            check,
        )
    }

    /// Evaluate the SAME endpoint residual with exact caloric entropy storage
    /// and endpoint-quadrature conductive/boundary entropy. Every active law
    /// must provide its entropy integral. Numerical entropy remains a separate
    /// defect; applied sources remain unclassified until their owner supplies
    /// the missing heat/work and boundary-entropy semantics.
    /// Use this for a final candidate when iterative entropy queries are unwanted.
    pub fn evaluate_with_entropy<T, E: From<DepositionError>>(
        &self,
        energy_increments_j: &[f64],
        resolve: impl FnOnce(&DepositionSimulation<'m>) -> Result<StepCoefficients<T>, E>,
        checkpoint: impl FnMut() -> Result<(), DepositionError>,
    ) -> Result<BackwardEulerTrial<'m, T>, E> {
        self.evaluate_entropy_option(
            energy_increments_j,
            |state| resolve(state).map(BoundaryStepCoefficients::from),
            true,
            checkpoint,
        )
    }

    /// Resolve endpoint link/source coefficients and surface-reservoir
    /// conductances together. Reservoir keys name active cells with an existing
    /// authored bath; its actual temperature and covered area are retained.
    /// The returned map replaces total W/K only for this endpoint evaluation,
    /// allowing a nonlinear half-cell or film resistance to use the SAME
    /// original residual as internal conduction. Accepted states retain authored
    /// boundaries. Missing reservoirs and nonfinite/negative coefficients refuse
    /// transactionally; omitted cells retain their authored conductances.
    pub fn evaluate_with_reservoirs<T, E: From<DepositionError>>(
        &self,
        energy_increments_j: &[f64],
        resolve: impl FnOnce(
            &DepositionSimulation<'m>,
        ) -> Result<(StepCoefficients<T>, BTreeMap<CellId, f64>), E>,
        checkpoint: impl FnMut() -> Result<(), DepositionError>,
    ) -> Result<BackwardEulerTrial<'m, T>, E> {
        self.evaluate_with_boundary_conductances(
            energy_increments_j,
            |state| {
                resolve(state).map(|(bulk, reservoir_w_k)| BoundaryStepCoefficients {
                    bulk,
                    boundaries: BoundaryConductances {
                        reservoir_w_k,
                        ..BoundaryConductances::default()
                    },
                })
            },
            checkpoint,
        )
    }

    /// The same endpoint evaluation with exact caloric entropy storage and
    /// reservoir entropy from the ACTUAL applied conductance and bath
    /// temperature. Numerical temporal entropy remains separately reported.
    pub fn evaluate_with_entropy_and_reservoirs<T, E: From<DepositionError>>(
        &self,
        energy_increments_j: &[f64],
        resolve: impl FnOnce(
            &DepositionSimulation<'m>,
        ) -> Result<(StepCoefficients<T>, BTreeMap<CellId, f64>), E>,
        checkpoint: impl FnMut() -> Result<(), DepositionError>,
    ) -> Result<BackwardEulerTrial<'m, T>, E> {
        self.evaluate_with_boundary_conductances_and_entropy(
            energy_increments_j,
            |state| {
                resolve(state).map(|(bulk, reservoir_w_k)| BoundaryStepCoefficients {
                    bulk,
                    boundaries: BoundaryConductances {
                        reservoir_w_k,
                        ..BoundaryConductances::default()
                    },
                })
            },
            checkpoint,
        )
    }

    /// Same energy residual with endpoint-evaluated Robin/reservoir total G.
    /// The original rate owner applies each exchange once; supplied watts are
    /// never rescaled, and reference geometry, coverage and boundary values are
    /// retained unchanged in both old and accepted states. Refine time/geometry
    /// independently; this ingress does not qualify a moving-surface model.
    pub fn evaluate_with_boundary_conductances<T, E: From<DepositionError>>(
        &self,
        energy_increments_j: &[f64],
        resolve: impl FnOnce(&DepositionSimulation<'m>) -> Result<BoundaryStepCoefficients<T>, E>,
        checkpoint: impl FnMut() -> Result<(), DepositionError>,
    ) -> Result<BackwardEulerTrial<'m, T>, E> {
        self.evaluate_entropy_option(energy_increments_j, resolve, false, checkpoint)
    }

    /// The same boundary-aware residual with the exact caloric entropy account.
    /// Boundary entropy uses Q/T of each original prescribed reservoir; it is
    /// not reclassified as an unqualified generated-heat source.
    pub fn evaluate_with_boundary_conductances_and_entropy<T, E: From<DepositionError>>(
        &self,
        energy_increments_j: &[f64],
        resolve: impl FnOnce(&DepositionSimulation<'m>) -> Result<BoundaryStepCoefficients<T>, E>,
        checkpoint: impl FnMut() -> Result<(), DepositionError>,
    ) -> Result<BackwardEulerTrial<'m, T>, E> {
        self.evaluate_entropy_option(energy_increments_j, resolve, true, checkpoint)
    }

    fn evaluate_entropy_option<T, E: From<DepositionError>>(
        &self,
        energy_increments_j: &[f64],
        resolve: impl FnOnce(&DepositionSimulation<'m>) -> Result<BoundaryStepCoefficients<T>, E>,
        with_entropy: bool,
        checkpoint: impl FnMut() -> Result<(), DepositionError>,
    ) -> Result<BackwardEulerTrial<'m, T>, E> {
        self.evaluate_transport_option(
            energy_increments_j,
            |state| resolve(state).map(TransportStepCoefficients::from),
            with_entropy,
            checkpoint,
        )
    }

    fn evaluate_transport_option<T, E: From<DepositionError>>(
        &self,
        energy_increments_j: &[f64],
        resolve: impl FnOnce(&DepositionSimulation<'m>) -> Result<TransportStepCoefficients<T>, E>,
        with_entropy: bool,
        checkpoint: impl FnMut() -> Result<(), DepositionError>,
    ) -> Result<BackwardEulerTrial<'m, T>, E> {
        self.evaluate_endpoint_option(
            energy_increments_j,
            |state| resolve(state).map(|transport| {
                (transport, None, BoundaryExchanges::default(), SourcePowers::default())
            }),
            false,
            with_entropy,
            None,
            checkpoint,
        )
    }

    /// Internal ingress for an original stateful caloric owner. Its callback
    /// receives the unchanged mass/topology and exact trial energy coordinates,
    /// then resolves every actual endpoint temperature from frozen physical
    /// history. No substitute ThermalLaw or temperature-only storage is created.
    ///
    /// The map must cover exactly the active cells; values are (T, fixed-state
    /// inverse-Cp bound). All fluxes, boundary coverage, storage residuals and
    /// acceptance stay in this owner. The original single-coordinate entropy
    /// integral is intentionally unavailable for a history-dependent mixture.
    pub(super) fn evaluate_with_state_calorics<T, E: From<DepositionError>>(
        &self,
        energy_increments_j: &[f64],
        resolve: impl FnOnce(
            &DepositionSimulation<'m>,
        )
            -> Result<(BTreeMap<CellId, (f64, f64)>, BoundaryStepCoefficients<T>), E>,
        checkpoint: impl FnMut() -> Result<(), DepositionError>,
    ) -> Result<BackwardEulerTrial<'m, T>, E> {
        self.evaluate_endpoint_option(
            energy_increments_j,
            |state| {
                resolve(state).map(|(calorics, heat)| {
                    (TransportStepCoefficients::from(heat), Some(calorics),
                        BoundaryExchanges::default(), SourcePowers::default())
                })
            },
            true,
            false,
            None,
            checkpoint,
        )
    }

    fn evaluate_endpoint_option<T, E: From<DepositionError>>(
        &self,
        energy_increments_j: &[f64],
        resolve: impl FnOnce(
            &mut DepositionSimulation<'m>,
        ) -> Result<
            (
                TransportStepCoefficients<T>,
                Option<BTreeMap<CellId, (f64, f64)>>,
                BoundaryExchanges,
                SourcePowers,
            ),
            E,
        >,
        stateful_calorics: bool,
        with_entropy: bool,
        quadrature: Option<StageQuadrature<'_>>,
        mut checkpoint: impl FnMut() -> Result<(), DepositionError>,
    ) -> Result<BackwardEulerTrial<'m, T>, E> {
        checkpoint()?;
        if energy_increments_j.len() != self.ids.len() {
            return Err(DepositionError::InvalidInput(
                "implicit energy vector length differs from active cells",
            )
            .into());
        }
        let rate_duration_s = if let Some(stage) = quadrature {
            stage.validate(&self.ids)?;
            stage.implicit_dt_s
        } else {
            self.duration_s
        };
        let mut next = self.initial.clone();
        next.time_s = self.target_s;
        let mut storage = Vec::with_capacity(self.ids.len());
        let mut stored_change = observe::EnergySum::default();
        let mut initial_h = with_entropy.then(BTreeMap::new);
        for (i, (&id, &joules)) in self.ids.iter().zip(energy_increments_j).enumerate() {
            if i % 256 == 0 {
                checkpoint()?;
            }
            finite(joules)?;
            let old = &self.initial.cells[&id];
            if let Some(initial_h) = &mut initial_h {
                initial_h.insert(id, old.specific_h_j_kg);
            }
            let h = finite(old.specific_h_j_kg + finite(joules / old.mass_kg)?)?;
            // Refuse a source too small to change its actual stored coordinate.
            if joules != 0.0 && h == old.specific_h_j_kg {
                return Err(DepositionError::Arithmetic.into());
            }
            next.cells
                .get_mut(&id)
                .expect("frozen cell map")
                .specific_h_j_kg = h;
            if !stateful_calorics {
                next.temperature_k(id)?;
            }
            let actual = finite(old.mass_kg * finite(h - old.specific_h_j_kg)?)?;
            stored_change.add(actual)?;
            storage.push(actual);
        }
        checkpoint()?;
        let (
            TransportStepCoefficients {
                heat:
                    BoundaryStepCoefficients {
                        bulk:
                            StepCoefficients {
                                sources_w,
                                conductances_w_k,
                                payload,
                            },
                        boundaries,
                    },
                transfers,
            },
            calorics,
            exchanges,
            mut source_contributions,
        ) = resolve(&mut next)?;
        checkpoint()?;
        let links = next.set_step_conductances(&conductances_w_k, &mut checkpoint)?;
        let mut rates = if let Some(calorics) = calorics {
            if !stateful_calorics
                || with_entropy
                || calorics.len() != self.ids.len()
                || self.ids.iter().any(|id| !calorics.contains_key(id))
            {
                return Err(DepositionError::InvalidInput(
                    "stateful implicit calorics must cover exactly the active cells without inferred entropy",
                ).into());
            }
            next.heat_rates_with_calorics_and_boundary_exchanges(
                f64::MAX,
                |id, _| Ok(calorics[&id]),
                &boundaries,
                &exchanges,
                &mut checkpoint,
            )?
        } else {
            if stateful_calorics {
                return Err(DepositionError::InvalidInput(
                    "stateful implicit endpoint omitted its original calorics",
                )
                .into());
            }
            next.heat_rates_with_boundary_exchanges(f64::MAX, &boundaries, &exchanges, &mut checkpoint)?
        };
        next.add_rate_sources(&mut rates, &sources_w, &mut checkpoint)?;
        next.add_rate_source_powers(&mut rates, &source_contributions, &mut checkpoint)?;
        if !transfers.is_empty() {
            next.add_step_transfers(&mut rates, &transfers, &mut checkpoint)?;
        }
        let mut entropy = if let Some(initial_h) = initial_h {
            // The same signed at-cell convention as the explicit entropy
            // observer. These are NOT heat sources for the energy residual:
            // the native transfer kernel above already applied them once.
            for (i, (&id, &watts)) in sources_w.iter().enumerate() {
                if i % 256 == 0 { checkpoint()?; }
                source_contributions.add(&next, id, watts)?;
            }
            let (source_powers, has_sources) = next.entropy_source_contributions(
                &source_contributions, &SourcePowers::default(), &transfers, &mut checkpoint,
            )?;
            let mut audit = if transfers.is_empty()
                && sources_w.is_empty()
                && source_contributions.powers.is_empty()
                && boundaries.ambient_w_k.is_empty()
                && boundaries.reservoir_w_k.is_empty()
                && exchanges.is_empty()
            {
                next.entropy_step_audit(
                    &initial_h,
                    &rates.temperatures,
                    rate_duration_s,
                    &mut checkpoint,
                )?
            } else {
                next.entropy_step_audit_with_boundary_exchanges(
                    &initial_h,
                    &rates.temperatures,
                    rate_duration_s,
                    &source_powers,
                    &BTreeMap::new(),
                    &boundaries.ambient_w_k,
                    &boundaries.reservoir_w_k,
                    &exchanges,
                    &mut checkpoint,
                )?
            };
            audit.has_unclassified_sources |= has_sources;
            Some(audit)
        } else {
            None
        };
        if let (Some(stage), Some(audit)) = (quadrature, entropy.as_mut()) {
            stage.add_earlier_entropy(audit)?;
        }
        // The endpoint carries authored topology/boundaries, never trial inputs.
        for (id, value) in links {
            next.links
                .get_mut(&id)
                .expect("validated link")
                .conductance_w_k = value;
        }
        let mut residual = Vec::with_capacity(self.ids.len());
        // Only the final, entropy-audited first stage retains rates. Ordinary
        // backward Euler and intermediate Newton trials allocate no extra row.
        let mut retained_heat = (with_entropy && quadrature.is_some_and(|s| s.retain_heat))
            .then(|| Vec::with_capacity(self.ids.len()));
        let earlier = quadrature.and_then(|stage| stage.earlier);
        for (i, (&id, &joules)) in self.ids.iter().zip(&storage).enumerate() {
            if i % 256 == 0 {
                checkpoint()?;
            }
            let endpoint_heat = finite(rate_duration_s * rates.watts[&id].value()?)?;
            let mut balance = observe::EnergySum::default();
            balance.add(joules)?;
            balance.add_scaled(&rates.watts[&id], -rate_duration_s)?;
            if let Some(earlier) = earlier {
                balance.add(-earlier.heat_j[i])?;
            }
            residual.push(balance.value()?);
            if let Some(heat) = &mut retained_heat {
                heat.push(endpoint_heat);
            }
        }
        let endpoint_external_heat_j = finite(rate_duration_s * rates.external_w.value()?)?;
        let external_heat_j = if let Some(earlier) = earlier {
            finite(endpoint_external_heat_j + earlier.external_heat_j)?
        } else {
            endpoint_external_heat_j
        };
        let stored_energy_change_j = stored_change.value()?;
        // Compare the compensated actual storage against the original signed
        // supply before rounding aggregate report fields. This also detects a
        // source remainder too small to enter a cell's final f64 power.
        stored_change.add_scaled(&rates.external_w, -rate_duration_s)?;
        if let Some(earlier) = earlier {
            stored_change.add(-earlier.external_heat_j)?;
        }
        let audit = EnergyAudit {
            incoming_mass_kg: 0.0,
            incoming_energy_j: 0.0,
            external_heat_j,
            stored_energy_change_j,
            residual_j: stored_change.value()?,
            substeps: 1,
            events: 0,
        };
        let stage_heat = retained_heat.map(|heat| {
            StageHeat::capture(
                self.ids.clone(),
                heat,
                endpoint_external_heat_j,
                entropy.expect("retained stage heat requires the native entropy audit"),
            )
        });
        checkpoint()?;
        Ok(BackwardEulerTrial {
            next,
            payload,
            residual,
            audit,
            entropy,
            stage_heat,
        })
    }
}

/// A tentative physical endpoint together with the residual of THAT endpoint.
/// Private fields prevent unrelated state, source and audit substitution.
pub struct BackwardEulerTrial<'m, T> {
    next: DepositionSimulation<'m>,
    payload: T,
    residual: Vec<f64>,
    audit: EnergyAudit,
    entropy: Option<super::entropy::EntropyAudit>,
    stage_heat: Option<StageHeat>,
}
impl<'m, T> BackwardEulerTrial<'m, T> {
    /// Per-cell energy-balance residual [J] in the step's CellId order.
    pub fn residual_j(&self) -> &[f64] {
        &self.residual
    }
    /// Largest absolute local energy defect; total cancellation cannot hide it.
    pub fn maximum_cell_residual_j(&self) -> f64 {
        self.residual
            .iter()
            .copied()
            .map(f64::abs)
            .fold(0.0, f64::max)
    }
    /// Original endpoint evaluation, still tentative until acceptance succeeds.
    pub const fn payload(&self) -> &T {
        &self.payload
    }
    /// Total energy account from the actual material-backed storage differences.
    pub const fn audit(&self) -> &EnergyAudit {
        &self.audit
    }

    /// Optional entropy account of this exact tentative endpoint and its
    /// applied coefficients. It becomes an accepted account only if `accept`
    /// succeeds. Ordinary `evaluate` performs no entropy integration.
    pub const fn entropy_audit(&self) -> Option<&super::entropy::EntropyAudit> {
        self.entropy.as_ref()
    }

    /// Publish a candidate only after independent LOCAL and TOTAL joule gates.
    /// This is an algebraic acceptance gate, not a timestep-accuracy certificate.
    /// Accepted endpoint events are still pending, as described by `new`.
    pub fn accept(
        self,
        cell_tolerance_j: f64,
        total_tolerance_j: f64,
        mut checkpoint: impl FnMut() -> Result<(), DepositionError>,
    ) -> Result<(DepositionSimulation<'m>, T, EnergyAudit), DepositionError> {
        self.check_acceptance(cell_tolerance_j, total_tolerance_j, &mut checkpoint)?;
        Ok((self.next, self.payload, self.audit))
    }

    fn check_acceptance(
        &self,
        cell_tolerance_j: f64,
        total_tolerance_j: f64,
        mut checkpoint: impl FnMut() -> Result<(), DepositionError>,
    ) -> Result<(), DepositionError> {
        checkpoint()?;
        if !nonnegative(cell_tolerance_j) || !nonnegative(total_tolerance_j) {
            return Err(DepositionError::InvalidInput(
                "implicit tolerances must be finite nonnegative joules",
            ));
        }
        for (i, &residual) in self.residual.iter().enumerate() {
            if i % 256 == 0 {
                checkpoint()?;
            }
            if residual.abs() > cell_tolerance_j {
                return Err(DepositionError::EnergyBalance(residual));
            }
        }
        if self.audit.residual_j.abs() > total_tolerance_j {
            return Err(DepositionError::EnergyBalance(self.audit.residual_j));
        }
        checkpoint()?;
        Ok(())
    }
}

#[cfg(test)]
#[path = "backward_euler/tests.rs"]
mod tests;
