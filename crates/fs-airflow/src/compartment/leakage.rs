//! Passive point leakage in the original implicit compartment pressure solve.
//!
//! Every trial calls the shared regularized power law, selects the actual
//! donor density on reversal, and uses the original species/partial-enthalpy
//! transfer owner. There is no prescribed ACH substitution or second pressure
//! solve. Temperatures, composition and layer geometry retain the parent
//! network's frozen-per-attempt approximation.
//!
//! Connections have one common physical elevation. Hydrostatic columns supply
//! stack pressure there. This slice does not add facade wind coefficients,
//! multiple ambient reservoirs or vertical large-opening counterflow.

use super::{Endpoint, Layer, NetworkError, ZoneNetwork, poll, positive, vent_layer};
use crate::graph::PowerLawLossElement;
use fs_qty::{Density, Length, MassFlowRate, Pressure, VolumetricFlowRate};
use std::collections::BTreeSet;

/// A sourced crack between rooms or a room and the existing ambient reservoir.
#[derive(Clone, Debug, PartialEq)]
pub struct LeakageVent {
    /// Origin for positive declared flow.
    pub from: Endpoint,
    /// Destination for positive declared flow.
    pub to: Endpoint,
    /// Common world elevation of both point ports [m].
    pub height: Length,
    /// Original coefficient, exponent, regularization and source authority.
    pub loss: PowerLawLossElement,
    /// An explicitly sealed path has exactly zero flow.
    pub closed: bool,
}

/// Accepted interval's signed leakage and actual donor-density conversion.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LeakageTransfer {
    /// Geometric layer at the declared origin; lower is conventional for ambient.
    pub from_layer: Layer,
    /// Geometric layer at the declared destination.
    pub to_layer: Layer,
    /// From-minus-to hydrostatic pressure at the point elevation [Pa].
    pub pressure_drop: Pressure,
    /// Signed volume flow at the actual donor [m³/s].
    pub volume_flow: VolumetricFlowRate,
    /// Signed mass transfer, using the actual donor's density [kg/s].
    pub mass_rate: MassFlowRate,
    /// Density used in mass conversion; absent when no gas is transferred.
    pub upstream_density: Option<Density>,
}

impl ZoneNetwork {
    /// Atomically replace source-bound leakage paths between accepted steps.
    ///
    /// Admission checks endpoints, elevations, source identities and the common
    /// connection budget before modifying the network. Previous leakage
    /// diagnostics are cleared. An explicitly closed path remains inspectable.
    pub fn set_leakage_vents(
        &mut self,
        leakage: Vec<LeakageVent>,
        mut cancelled: impl FnMut() -> bool,
    ) -> Result<(), NetworkError> {
        poll(&mut cancelled)?;
        if self.walls.len().saturating_add(self.ceilings.len())
            .saturating_add(self.mechanical.len()).saturating_add(self.fans.len())
            .saturating_add(leakage.len()) > super::MAX_CONNECTIONS
        {
            return Err(NetworkError::Invalid("leakage connection budget"));
        }
        let mut names = BTreeSet::new();
        for vent in &leakage {
            poll(&mut cancelled)?;
            super::admit_endpoints(self.rooms.len(), vent.from, vent.to)?;
            vent.loss.validate().map_err(NetworkError::Invalid)?;
            if !names.insert(vent.loss.name.clone()) {
                return Err(NetworkError::Invalid("leakage names must be unique"));
            }
            if !vent.height.value().is_finite() {
                return Err(NetworkError::Invalid("finite leakage elevation required"));
            }
            for endpoint in [vent.from, vent.to] {
                if let Endpoint::Room(i) = endpoint {
                    let room = &self.rooms[i];
                    if vent.height.value() < room.floor_elevation.value()
                        || vent.height.value() > room.floor_elevation.value()+room.gas.height().value()
                    {
                        return Err(NetworkError::Invalid("leakage port outside original room"));
                    }
                }
            }
        }
        let transfers = vec![None;leakage.len()];
        let trials = transfers.clone();
        poll(&mut cancelled)?;
        self.leakage = leakage;
        self.leakage_flows = transfers;
        self.leakage_trials = trials;
        Ok(())
    }

    /// Original leakage declarations in input order.
    pub fn leakage_vents(&self) -> &[LeakageVent] { &self.leakage }

    /// Last accepted interval's actual transfers. Entries are absent before the
    /// first accepted step and after replacement; rejected trials never publish.
    pub fn last_leakage_transfers(&self) -> &[Option<LeakageTransfer>] { &self.leakage_flows }

    pub(super) fn evaluate_leakage(
        &mut self,
        cancelled: &mut impl FnMut() -> bool,
    ) -> Result<(), NetworkError> {
        for (index, vent) in self.leakage.iter().enumerate() {
            poll(cancelled)?;
            let from_layer = super::point_layer(&self.rooms,vent.from,vent.height);
            let to_layer = super::point_layer(&self.rooms,vent.to,vent.height);
            let from = super::column(&self.rooms,&self.ambient,self.ambient_density,
                &self.perturbation,vent.from)?;
            let to = super::column(&self.rooms,&self.ambient,self.ambient_density,
                &self.perturbation,vent.to)?;
            let pressure_drop = from.pressure_difference_at(to,vent.height,self.gravity)?;
            let q = if vent.closed { 0.0 } else {
                vent.loss.law.evaluate(pressure_drop.value())
                    .map_err(NetworkError::Leakage)?.q_m3_s
            };
            let (mass, upstream_density) = if q == 0.0 { (0.0,None) } else {
                let (donor, donor_layer, receiver, receiver_layer, rho) = if q > 0.0 {
                    (vent.from,from_layer,vent.to,to_layer,from.density(vent_layer(from_layer)))
                } else {
                    (vent.to,to_layer,vent.from,from_layer,to.density(vent_layer(to_layer)))
                };
                let mass = rho.value()*q;
                if !positive(mass.abs()) {
                    return Err(NetworkError::Invalid("leakage mass conversion is unrepresentable"));
                }
                let carried = super::carried(&self.rooms,&self.ambient,donor,donor_layer,
                    MassFlowRate::new(mass.abs()))?;
                super::transfer(&mut self.rates,&mut self.external,donor,donor_layer,
                    receiver,receiver_layer,carried)?;
                (mass,Some(rho))
            };
            self.leakage_trials[index] = Some(LeakageTransfer {
                from_layer,
                to_layer,
                pressure_drop,
                volume_flow: VolumetricFlowRate::new(q),
                mass_rate: MassFlowRate::new(mass),
                upstream_density,
            });
        }
        Ok(())
    }
}

