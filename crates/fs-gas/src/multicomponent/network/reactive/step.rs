//! One complete transaction for chemistry, waves and any requested sources.
use super::*;

impl ReactingNetwork1d {
    pub(super) fn step_impl<L: TransportLaw>(
        &mut self,
        maximum_duration: Time,
        controls: ReactiveStepControl,
        operator: Option<&mut NetworkDissipationOperator<L>>,
        dissipation_controls: DissipationControl,
        sources: NetworkSources<'_, '_>,
        volume_rates: Option<&[f64]>,
        reservoirs: Option<&[[Option<Cell<'_>>; 2]]>,
        cancelled: impl FnMut() -> bool,
    ) -> Result<ReactiveNetworkReport, ReactiveNetworkError> {
        self.step_method(
            maximum_duration,
            controls,
            operator,
            MolecularMethod::Explicit(dissipation_controls),
            sources,
            volume_rates,
            reservoirs,
            None,
            cancelled,
        )
        .map(|(report, _)| report)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn step_method<L: TransportLaw>(
        &mut self,
        maximum_duration: Time,
        controls: ReactiveStepControl,
        operator: Option<&mut NetworkDissipationOperator<L>>,
        molecular_method: MolecularMethod<'_>,
        sources: NetworkSources<'_, '_>,
        volume_rates: Option<&[f64]>,
        reservoirs: Option<&[[Option<Cell<'_>>; 2]]>,
        entropy: Option<&mut entropy::CoupledEntropy>,
        cancelled: impl FnMut() -> bool,
    ) -> Result<(ReactiveNetworkReport, MolecularDiagnostics), ReactiveNetworkError> {
        self.step_forcing_method(
            maximum_duration,
            controls,
            operator,
            molecular_method,
            sources,
            volume_rates,
            reservoirs,
            None,
            entropy,
            cancelled,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn step_forcing_method<L: TransportLaw>(
        &mut self,
        maximum_duration: Time,
        controls: ReactiveStepControl,
        operator: Option<&mut NetworkDissipationOperator<L>>,
        molecular_method: MolecularMethod<'_>,
        sources: NetworkSources<'_, '_>,
        volume_rates: Option<&[f64]>,
        reservoirs: Option<&[[Option<Cell<'_>>; 2]]>,
        forces: Option<NetworkBodyForces<'_>>,
        entropy: Option<&mut entropy::CoupledEntropy>,
        cancelled: impl FnMut() -> bool,
    ) -> Result<(ReactiveNetworkReport, MolecularDiagnostics), ReactiveNetworkError> {
        let result = self.step_trial(
            maximum_duration,
            controls,
            operator,
            molecular_method,
            sources,
            volume_rates,
            reservoirs,
            forces,
            entropy,
            cancelled,
        );
        if result.is_err() {
            // The accepted owner is unchanged. Restore private trial geometry
            // even on a final-poll cancellation; the next attempt's existing
            // bounded reset restores all trial fields from that accepted owner.
            for (trial, accepted) in self.trial.plenums.iter_mut().zip(&self.accepted.plenums) {
                trial.volume_m3 = accepted.volume_m3;
            }
        }
        result
    }
    fn step_trial<L: TransportLaw>(
        &mut self,
        maximum_duration: Time,
        controls: ReactiveStepControl,
        mut operator: Option<&mut NetworkDissipationOperator<L>>,
        mut molecular_method: MolecularMethod<'_>,
        mut sources: NetworkSources<'_, '_>,
        volume_rates: Option<&[f64]>,
        reservoirs: Option<&[[Option<Cell<'_>>; 2]]>,
        forces: Option<NetworkBodyForces<'_>>,
        mut entropy: Option<&mut entropy::CoupledEntropy>,
        mut cancelled: impl FnMut() -> bool,
    ) -> Result<(ReactiveNetworkReport, MolecularDiagnostics), ReactiveNetworkError> {
        poll(&mut cancelled)?;
        if !positive(maximum_duration.value())
            || controls.maximum_coupling_retries > 32
            || !positive(controls.transport.cfl)
            || controls.transport.cfl > 0.45
            || controls.transport.maximum_halvings > 32
        {
            return Err(ReactiveNetworkError::Invalid(
                "reacting network duration, CFL or retry controls",
            ));
        }
        let forces = match forces {
            Some(forces) if self.trial.admit_body_forces(forces, &mut cancelled)? => Some(forces),
            _ => None,
        };
        if entropy.is_some() && (volume_rates.is_some() || !sources.is_empty() || forces.is_some())
        {
            return Err(ReactiveNetworkError::Invalid(
                "reacting entropy excludes prescribed motion and additional body/wall/valve sources",
            ));
        }
        let volume_rates = match volume_rates {
            Some(rates) => {
                if rates.len() != self.accepted.plenums.len() {
                    return Err(ReactiveNetworkError::Invalid(
                        "one volume rate is required for every reacting plenum",
                    ));
                }
                let mut moving = false;
                for &rate in rates {
                    poll(&mut cancelled)?;
                    if !rate.is_finite() {
                        return Err(ReactiveNetworkError::Invalid(
                            "reacting plenum volume rates must be finite",
                        ));
                    }
                    moving |= rate != 0.0;
                }
                moving.then_some(rates)
            }
            None => None,
        };
        sources.validate()?;
        if volume_rates.is_some() {
            sources.admit_volume_motion(&self.accepted, &mut cancelled)?;
            if let Some(operator) = operator.as_ref() {
                operator.admit_plenum_volumes(&self.accepted, &mut cancelled)?;
            }
        }
        let before = checked_totals(&self.accepted, &mut cancelled)?;
        let mut duration = initial_duration(
            &self.accepted,
            &mut self.trial,
            maximum_duration.value(),
            controls.transport.cfl,
            &mut cancelled,
        )?;
        if let Some(rates) = volume_rates {
            for (plenum, &rate) in self.accepted.plenums.iter().zip(rates) {
                poll(&mut cancelled)?;
                let fractional_rate = rate.abs() / plenum.volume_m3;
                if !fractional_rate.is_finite() {
                    return Err(ReactiveNetworkError::Invalid(
                        "unrepresentable reacting plenum volume rate",
                    ));
                }
                if fractional_rate > 0.0 {
                    duration = duration.min(0.8 * controls.transport.cfl / fractional_rate);
                }
            }
        }
        let mut last = ReactiveNetworkError::Invalid("no representable reacting network increment");
        for retry in 0..=controls.maximum_coupling_retries {
            poll(&mut cancelled)?;
            let time = self.time().value();
            if !positive(duration)
                || !positive(0.5 * duration)
                || !positive(time + duration - time)
                || !(time + duration).is_finite()
            {
                return Err(ReactiveNetworkError::Invalid(
                    "reacting network increment cannot advance the clock",
                ));
            }
            reset(&mut self.trial, &self.accepted, &mut cancelled)?;
            if let Some(account) = entropy.as_deref_mut() {
                account.begin_attempt();
            }
            let mut chemistry = ChemistryReport::default();
            let attempt = (|| {
                let half = Time::new(0.5 * duration);
                let first_sources = if volume_rates.is_some() {
                    sources.first_moving_half(&mut self.trial, half, &mut cancelled)?
                } else {
                    sources.first_half(&mut self.trial, half, &mut cancelled)?
                };
                let first = match operator.as_deref_mut() {
                    Some(operator) => {
                        let report = molecular_method.advance(
                            operator,
                            &mut self.trial,
                            half,
                            reservoirs,
                            volume_rates.is_some(),
                            &mut cancelled,
                        )?;
                        for (destination, source) in self
                            .trial_molecular_ports
                            .iter_mut()
                            .zip(operator.trial_port_exchanges())
                        {
                            poll(&mut cancelled)?;
                            *destination = *source;
                        }
                        Some(report)
                    }
                    None => None,
                };
                react_network(
                    &mut self.trial,
                    &mut self.reactor,
                    &mut self.amounts,
                    half.value(),
                    &mut chemistry,
                    entropy.as_deref_mut(),
                    &mut cancelled,
                )?;
                let transport = if let Some(account) = entropy.as_deref_mut() {
                    account.advance_transport(
                        &mut self.trial,
                        Time::new(duration),
                        controls.transport,
                        reservoirs,
                        &mut cancelled,
                    )?
                } else if let Some(forces) = forces {
                    self.trial.step_with_body_forces_and_boundaries(
                        Time::new(duration),
                        controls.transport,
                        forces,
                        reservoirs,
                        volume_rates,
                        &mut cancelled,
                    )?
                } else {
                    match (volume_rates, reservoirs) {
                        (Some(rates), Some(reservoirs)) => {
                            self.trial.step_with_reservoirs_and_volume_rates(
                                Time::new(duration),
                                controls.transport,
                                reservoirs,
                                rates,
                                &mut cancelled,
                            )?
                        }
                        (Some(rates), None) => self.trial.step_with_volume_rates(
                            Time::new(duration),
                            controls.transport,
                            rates,
                            &mut cancelled,
                        )?,
                        (None, Some(reservoirs)) => self.trial.step_with_reservoirs(
                            Time::new(duration),
                            controls.transport,
                            reservoirs,
                            &mut cancelled,
                        )?,
                        (None, None) => self.trial.step(
                            Time::new(duration),
                            controls.transport,
                            &mut cancelled,
                        )?,
                    }
                };
                if transport.elapsed.value() != duration {
                    return Ok((
                        transport,
                        false,
                        None,
                        MolecularDiagnostics::default(),
                        None,
                        None,
                    ));
                }
                react_network(
                    &mut self.trial,
                    &mut self.reactor,
                    &mut self.amounts,
                    half.value(),
                    &mut chemistry,
                    entropy.as_deref_mut(),
                    &mut cancelled,
                )?;
                let second = match operator.as_deref_mut() {
                    Some(operator) => {
                        let report = molecular_method.advance(
                            operator,
                            &mut self.trial,
                            half,
                            reservoirs,
                            volume_rates.is_some(),
                            &mut cancelled,
                        )?;
                        for (destination, source) in self
                            .trial_molecular_ports
                            .iter_mut()
                            .zip(operator.trial_port_exchanges())
                        {
                            poll(&mut cancelled)?;
                            for k in 0..destination.species_count {
                                destination.species_masses_to_plenum[k] +=
                                    source.species_masses_to_plenum[k];
                            }
                            destination.momentum_to_plenum += source.momentum_to_plenum;
                            destination.energy_to_plenum += source.energy_to_plenum;
                            if !destination.species_masses_to_plenum[..destination.species_count]
                                .iter()
                                .all(|x| x.is_finite())
                                || !destination.momentum_to_plenum.is_finite()
                                || !destination.energy_to_plenum.is_finite()
                            {
                                return Err(ReactiveNetworkError::Invalid(
                                    "unrepresentable combined molecular port exchange",
                                ));
                            }
                        }
                        Some(report)
                    }
                    None => None,
                };
                let second_sources = if volume_rates.is_some() {
                    sources.second_moving_half(&mut self.trial, half, &mut cancelled)?
                } else {
                    sources.second_half(&mut self.trial, half, &mut cancelled)?
                };
                // A final valve can cool the donor or heat/change the receiver
                // after chemistry has finished. Admission must include that final
                // source, not only the states at the chemical endpoints.
                if entropy.is_none() && (operator.is_some() || !sources.is_empty()) {
                    let chemistry_controls = self.reactor.controls();
                    for (branch, flow) in self.trial.branches.iter().enumerate() {
                        for cell in 0..flow.cell_count() {
                            admit_temperature(
                                self.trial.gas(),
                                flow.cell(cell).expect("admitted cell index"),
                                chemistry_controls,
                                ChemistryLocation::Branch { branch, cell },
                                &mut cancelled,
                            )?;
                        }
                    }
                    for (plenum, volume) in self.trial.plenums.iter().enumerate() {
                        admit_temperature(
                            self.trial.gas(),
                            volume.state(),
                            chemistry_controls,
                            ChemistryLocation::Plenum { plenum },
                            &mut cancelled,
                        )?;
                    }
                }
                let (dissipation, diagnostics) = match first.zip(second) {
                    Some((first, second)) => {
                        let (physical, diagnostics) = split_halves(first, second);
                        (Some(physical), diagnostics)
                    }
                    None => (None, MolecularDiagnostics::default()),
                };
                let (wall, valves) = first_sources.pair(second_sources);
                if let Some(account) = entropy.as_deref_mut() {
                    account.finish(
                        &self.accepted,
                        &self.trial,
                        self.reactor.controls(),
                        diagnostics.entropy,
                        &mut cancelled,
                    )?;
                }
                Ok::<_, ReactiveNetworkError>((
                    transport,
                    true,
                    dissipation,
                    diagnostics,
                    wall,
                    valves,
                ))
            })();
            match attempt {
                Ok((transport, false, _, _, _, _)) => {
                    duration = transport.elapsed.value();
                    last = ReactiveNetworkError::Invalid(
                        "network transport shortened the coupled duration",
                    );
                }
                Ok((transport, true, dissipation, diagnostics, wall_report, valve_report)) => {
                    let after = checked_totals(&self.trial, &mut cancelled)?;
                    let n = self.gas().species_count();
                    let mut boundary_change = transport.boundary_change;
                    if let Some(d) = dissipation {
                        boundary_change.energy +=
                            d.first.boundary_change.energy + d.second.boundary_change.energy;
                        for k in 0..n {
                            boundary_change.species_masses[k] +=
                                d.first.boundary_change.species_masses[k]
                                    + d.second.boundary_change.species_masses[k];
                        }
                    }
                    if let Some(w) = wall_report {
                        boundary_change.energy = sum([
                            boundary_change.energy,
                            w.first.heat_to_gas_j,
                            w.second.heat_to_gas_j,
                            w.first.mechanical_work_to_gas_j,
                            w.second.mechanical_work_to_gas_j,
                        ]);
                    }
                    // Valve transfers cancel internally. Adding their energy
                    // here would count internal donor enthalpy as external heat.
                    let mut residual = NetworkTotals {
                        species_masses: [0.0; MAX_SPECIES],
                        species_count: n,
                        energy: after.energy
                            - before.energy
                            - boundary_change.energy
                            - transport.boundary_work_on_gas_j
                            - transport.body_force_work_j
                            - chemistry.referenced_energy_change_j,
                    };
                    for k in 0..n {
                        residual.species_masses[k] = after.species_masses[k]
                            - before.species_masses[k]
                            - boundary_change.species_masses[k]
                            - chemistry.species_change_kg[k];
                    }
                    let mass_residual_kg = sum((0..n).map(|k| {
                        after.species_masses[k]
                            - before.species_masses[k]
                            - boundary_change.species_masses[k]
                    }));
                    let absolute_energy_residual_j = sum(core::iter::once(
                        after.energy
                            - before.energy
                            - boundary_change.energy
                            - transport.boundary_work_on_gas_j
                            - transport.body_force_work_j,
                    )
                    .chain((0..n).map(|k| {
                        (after.species_masses[k]
                            - before.species_masses[k]
                            - boundary_change.species_masses[k])
                            * self.gas().energy_references()[k]
                    })));
                    if !residual.energy.is_finite()
                        || !residual.species_masses[..n].iter().all(|x| x.is_finite())
                        || !mass_residual_kg.is_finite()
                        || !absolute_energy_residual_j.is_finite()
                        || !chemistry.entropy_change_j_k.is_finite()
                    {
                        return Err(ReactiveNetworkError::Invalid(
                            "non-finite reacting network balance",
                        ));
                    }
                    let report = ReactiveNetworkReport {
                        elapsed: Time::new(duration),
                        coupling_retries: retry,
                        transport,
                        chemistry,
                        dissipation,
                        wall: wall_report,
                        valves: valve_report,
                        before,
                        after,
                        boundary_change,
                        boundary_work_on_gas_j: transport.boundary_work_on_gas_j,
                        conservation_residual: residual,
                        mass_residual_kg,
                        absolute_energy_residual_j,
                    };
                    poll(&mut cancelled)?;
                    sources.publish();
                    if let Some(operator) = operator.as_deref_mut() {
                        operator.publish_trial_report();
                        core::mem::swap(&mut self.molecular_ports, &mut self.trial_molecular_ports);
                    }
                    core::mem::swap(&mut self.accepted, &mut self.trial);
                    self.last_report = Some(report);
                    return Ok((report, diagnostics));
                }
                Err(ReactiveNetworkError::Cancelled) => {
                    return Err(ReactiveNetworkError::Cancelled);
                }
                Err(
                    error @ ReactiveNetworkError::Dissipation(DissipationError::OperatorWorkLimit {
                        ..
                    }),
                ) => return Err(error),
                Err(error) => {
                    last = error;
                    duration *= 0.5;
                }
            }
        }
        Err(ReactiveNetworkError::RetryLimit {
            attempts: controls.maximum_coupling_retries + 1,
            last: Box::new(last),
        })
    }
}
