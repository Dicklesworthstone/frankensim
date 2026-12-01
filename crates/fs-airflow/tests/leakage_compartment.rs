//! G1/G3 transport checks through the original implicit ZoneNetwork step.

#![cfg(feature = "compartment-fire")]

use fs_airflow::compartment::leakage::LeakageVent;
use fs_airflow::compartment::{Endpoint, NetworkError, ZoneNetwork};
use fs_airflow::graph::PowerLawLossElement;
use fs_gas::multicomponent::compartment::Layer;
use fs_qty::{Length, Pressure};
use fs_airflow::compartment::{Ambient, NetworkControl, Room};
use fs_airflow::{SourceProvenance, ToleranceBasis};
use fs_gas::multicomponent::compartment::{LayerRates, TwoZone};
use fs_qty::{Acceleration, Area, Temperature, Time};

#[path = "../examples/ventilated_compartment_fire/nasa9.rs"]
#[allow(dead_code)]
mod nasa9;

fn network(pressures: &[f64], temperatures: &[f64], ambient_temperature: f64, gravity: f64) -> ZoneNetwork {
    let (gas,_,air) = nasa9::source().unwrap();
    let rooms = pressures.iter().zip(temperatures).map(|(&p,&t)| Room {
        gas: TwoZone::new(gas.clone(),Area::new(10.0),Length::new(3.0),Length::new(3.0),
            Pressure::new(p),[Temperature::new(t);2],[air.clone(),air.clone()],||false).unwrap(),
        floor_elevation: Length::new(0.0),
    }).collect();
    ZoneNetwork::new(rooms,Ambient {
        pressure: Pressure::new(101325.0),reference_height: Length::new(0.0),
        temperature: Temperature::new(ambient_temperature),mass_fractions: air,
    },vec![],vec![],Acceleration::new(gravity),||false).unwrap()
}
fn vent(name: &str, from: Endpoint, to: Endpoint, height: f64) -> LeakageVent {
    LeakageVent {
        from,to,height:Length::new(height),closed:false,
        loss: PowerLawLossElement::new(name,0.002,0.65,0.1,0.0,
            SourceProvenance::new("authored analytic envelope fixture","crack-transport-v1"),
            ToleranceBasis::Analytic).unwrap(),
    }
}
fn energy(rooms: &[Room]) -> f64 {
    rooms.iter().map(|r| r.gas.physical_internal_energy().value()).sum()
}
fn mass(room: &Room) -> f64 {
    room.gas.layer(Layer::Lower).mass_kg()+room.gas.layer(Layer::Upper).mass_kg()
}
fn close(actual: f64, expected: f64, tolerance: f64) {
    assert!((actual-expected).abs()<=tolerance,
        "{actual:e} != {expected:e}, tolerance {tolerance:e}");
}

#[test]
fn g1_implicit_leakage_advects_actual_donor_species_and_conserves_energy() {
    for direction in [-1.0,1.0] {
        let mut network = network(&[101325.0+direction*25.0,101325.0],&[300.0,360.0],300.0,0.0);
        network.set_leakage_vents(vec![vent("partition",Endpoint::Room(0),Endpoint::Room(1),1.0)],||false).unwrap();
        let before = network.rooms().to_vec();
        let report = network.step(Time::new(0.02),&[[LayerRates::default();2];2],
            NetworkControl::default(),||false).unwrap();
        let transfer = network.last_leakage_transfers()[0].unwrap();
        assert_eq!(transfer.from_layer,Layer::Lower);
        assert_eq!(transfer.to_layer,Layer::Lower);
        assert_eq!(transfer.mass_rate.value().signum(),direction);
        let donor = if direction>0.0 {0} else {1};
        let receiver = 1-donor;
        let rho = before[donor].gas.layer(Layer::Lower).density_kg_m3().unwrap()
            *network.rooms()[donor].gas.pressure().value()/before[donor].gas.pressure().value();
        close(transfer.upstream_density.unwrap().value(),rho,2e-9);
        close(transfer.mass_rate.value(),rho*transfer.volume_flow.value(),2e-11);
        let dt = report.elapsed.value();
        let moved = dt*transfer.mass_rate.value().abs();
        close(mass(&network.rooms()[donor])-mass(&before[donor]),-moved,2e-11);
        close(mass(&network.rooms()[receiver])-mass(&before[receiver]),moved,2e-11);
        let donor_mass = mass(&before[donor]);
        for species in 0..before[donor].gas.gas().species_count() {
            let old = before[donor].gas.layer(Layer::Lower).species_masses()[species];
            let fraction = old/donor_mass;
            let after = network.rooms()[donor].gas.layer(Layer::Lower).species_masses()[species];
            close(after-old,-moved*fraction,2e-11);
        }
        close(energy(network.rooms()),energy(&before),3e-5);
        assert!(report.mass_residual_kg.abs()<1e-10);
        assert!(report.species_residual_kg.iter().all(|r| r.abs()<1e-10));
        assert!(report.physical_energy_residual_j.abs()<3e-5);
        assert_eq!(report.external_physical_energy_j,0.0);
        assert!(report.external_species_change_kg.iter().all(|r| *r==0.0));
        assert!(report.maximum_pressure_residual_pa<=NetworkControl::default().pressure_tolerance_pa);
    }
}

#[test]
fn g3_stack_reversal_switches_origin_density_in_the_accepted_step() {
    let mut signs = Vec::new();
    for (room_t,ambient_t) in [(300.0,260.0),(290.0,320.0)] {
        let mut network = network(&[101325.0],&[room_t],ambient_t,9.81);
        network.set_leakage_vents(vec![vent("facade",Endpoint::Room(0),Endpoint::Ambient,2.5)],||false).unwrap();
        let before = network.rooms().to_vec();
        let report = network.step(Time::new(0.001),&[[LayerRates::default();2];1],
            NetworkControl::default(),||false).unwrap();
        let transfer = network.last_leakage_transfers()[0].unwrap();
        let sign = transfer.volume_flow.value().signum();
        signs.push(sign);
        let donor_density = if sign>0.0 {
            before[0].gas.layer(Layer::Lower).density_kg_m3().unwrap()
                *network.rooms()[0].gas.pressure().value()/before[0].gas.pressure().value()
        } else {
            // Same initial pressure and composition: the independent ideal-gas
            // density ratio is inverse absolute temperature.
            before[0].gas.layer(Layer::Lower).density_kg_m3().unwrap()*room_t/ambient_t
        };
        close(transfer.upstream_density.unwrap().value(),donor_density,2e-9);
        close(transfer.mass_rate.value(),donor_density*transfer.volume_flow.value(),2e-11);
        let expected_change = -report.elapsed.value()*transfer.mass_rate.value();
        close(mass(&network.rooms()[0])-mass(&before[0]),expected_change,2e-11);
        close(report.external_species_change_kg.iter().sum(),expected_change,2e-11);
        assert!(report.mass_residual_kg.abs()<1e-10);
        assert!(report.physical_energy_residual_j.abs()<3e-5);
    }
    assert_eq!(signs,vec![1.0,-1.0]);
}

#[test]
fn g0_equal_pressure_and_explicit_sealing_preserve_exact_zero_transfer() {
    for closed in [false,true] {
        let mut network = network(&[if closed {101350.0} else {101325.0}],&[300.0],300.0,0.0);
        let mut declaration = vent("facade",Endpoint::Room(0),Endpoint::Ambient,1.0);
        declaration.closed=closed;
        network.set_leakage_vents(vec![declaration],||false).unwrap();
        assert_eq!(network.last_leakage_transfers(),&[None]);
        let before = mass(&network.rooms()[0]);
        let report = network.step(Time::new(0.1),&[[LayerRates::default();2];1],
            NetworkControl::default(),||false).unwrap();
        let transfer = network.last_leakage_transfers()[0].unwrap();
        assert_eq!(transfer.volume_flow.value(),0.0);
        assert_eq!(transfer.mass_rate.value(),0.0);
        assert_eq!(transfer.upstream_density,None);
        assert_eq!(mass(&network.rooms()[0]),before);
        assert!(report.external_species_change_kg.iter().all(|r| *r==0.0));
    }
}

#[test]
fn g4_invalid_replacement_and_cancelled_steps_do_not_publish_partial_leaks() {
    let mut network = network(&[101350.0],&[300.0],300.0,0.0);
    let good = vent("facade",Endpoint::Room(0),Endpoint::Ambient,1.0);
    network.set_leakage_vents(vec![good.clone()],||false).unwrap();
    let before = network.rooms().to_vec();
    let mut outside = good.clone();
    outside.height=Length::new(4.0);
    let mut self_loop = good.clone();
    self_loop.to=Endpoint::Room(0);
    let mut unknown_room = good.clone();
    unknown_room.from=Endpoint::Room(1);
    for bad in [outside,self_loop,unknown_room] {
        assert!(network.set_leakage_vents(vec![bad],||false).is_err());
        assert_eq!(network.leakage_vents(),&[good.clone()]);
    }
    let mut bad_source=good.clone();
    bad_source.loss.source.identifier.clear();
    assert!(network.set_leakage_vents(vec![bad_source],||false).is_err());
    assert!(network.set_leakage_vents(vec![good.clone(),good.clone()],||false).is_err());
    assert!(network.set_leakage_vents(vec![],||true).is_err());
    assert!(network.step(Time::new(0.01),&[[LayerRates::default();2];1],
        NetworkControl::default(),||true).is_err());
    let cancel = std::cell::Cell::new(false);
    let result = network.step_with_stages(Time::new(0.01),NetworkControl::default(),
        |_,_,_,_| Ok(()),
        |_,_,_,_,_| { cancel.set(true); Ok(()) },
        ||cancel.get());
    assert!(matches!(result,Err(NetworkError::Cancelled)));
    assert_eq!(network.rooms(),before.as_slice());
    assert_eq!(network.last_leakage_transfers(),&[None]);
    assert_eq!(network.leakage_vents(),&[good]);
}

#[test]
fn g4_duration_retry_recomputes_and_publishes_only_the_accepted_transfer() {
    let mut network = network(&[101350.0],&[300.0],300.0,0.0);
    network.set_leakage_vents(vec![vent("facade",Endpoint::Room(0),Endpoint::Ambient,1.0)],||false).unwrap();
    let before = network.rooms().to_vec();
    let attempts = std::cell::Cell::new(0);
    let (report,()) = network.step_with_stages(Time::new(0.02),NetworkControl::default(),
        |_,_,_,_| { attempts.set(attempts.get()+1); Ok(()) },
        |_,dt,_,_,_| {
            if dt.value()>0.01 { Err(NetworkError::Invalid("force complete first-trial rejection")) }
            else { Ok(()) }
        },||false).unwrap();
    assert_eq!(attempts.get(),2);
    assert_eq!(report.halvings,1);
    assert_eq!(report.elapsed,Time::new(0.01));
    let accepted = network.last_leakage_transfers()[0].unwrap();
    close(mass(&network.rooms()[0])-mass(&before[0]),
        -0.01*accepted.mass_rate.value(),2e-11);
    assert!(report.mass_residual_kg.abs()<1e-10);
}
