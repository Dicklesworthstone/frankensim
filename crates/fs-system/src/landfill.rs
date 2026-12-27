//! Controls lowered from the machine job and a thermochemical equilibrium curve.
//! The controls exchange signals. Pressure and torque enter the mechanical
//! owner's force stages, so the controller ledger contains no physical work.

pub mod compactor;

use fs_alloc::{ArenaConfig, ArenaPool};
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use std::cell::{Cell, RefCell};
use std::rc::Rc;

use crate::elements::LookupSignal;
use crate::{PortRef, System, SystemBuilder};

/// Inverse burner calibration and forward checks from equilibrium samples.
/// The curve is built by the chemistry owner for the supplied gas mixture.
pub struct FlareControl {
    setpoint: Rc<Cell<f64>>,
    system: RefCell<System>,
    probes: [PortRef; 4],
    pool: ArenaPool,
}

impl FlareControl {
    /// Rows contain excess air ratio, equilibrium temperature [K], product
    /// moles per mole of fuel gas and dry oxygen fraction, in increasing
    /// ratio order on the lean branch. Non-invertible samples refuse.
    pub fn lower(rows: &[[f64; 4]]) -> Result<Self, String> {
        let ratio = LookupSignal::new(rows.iter().rev().map(|r| (r[1], r[0])).collect())
            .map_err(|e| e.to_string())?;
        let mut builder = SystemBuilder::new();
        let air = builder.add("air", ratio, ()).map_err(|e| e.to_string())?;
        let target = builder.port(air, "input").map_err(|e| e.to_string())?;
        let setpoint = Rc::new(Cell::new(0.0));
        let read = Rc::clone(&setpoint);
        builder
            .boundary(target, Box::new(move |_, _, out| out[0] = read.get()))
            .map_err(|e| e.to_string())?;
        let command = builder.port(air, "output").map_err(|e| e.to_string())?;
        let mut readout = |name: &str, k: usize| -> Result<PortRef, String> {
            let law = LookupSignal::new(rows.iter().map(|r| (r[0], r[k])).collect())
                .map_err(|e| e.to_string())?;
            let node = builder.add(name, law, ()).map_err(|e| e.to_string())?;
            let input = builder.port(node, "input").map_err(|e| e.to_string())?;
            builder.signal(command, input).map_err(|e| e.to_string())?;
            builder.port(node, "output").map_err(|e| e.to_string())
        };
        let probes = [
            command,
            readout("temperature", 1)?,
            readout("moles", 2)?,
            readout("oxygen", 3)?,
        ];
        Ok(Self {
            setpoint,
            system: RefCell::new(builder.seal().map_err(|e| e.to_string())?),
            probes,
            pool: ArenaPool::new(ArenaConfig::default()),
        })
    }

    /// Command air from a setpoint, then read the resulting temperature,
    /// amount and oxygen back at that air ratio. No extrapolation.
    pub fn hold(&self, set_k: f64) -> Result<[f64; 4], String> {
        let gate = CancelGate::new_clock_free();
        let key = StreamKey {
            seed: 0,
            kernel_id: 0x464c4152,
            tile: 0,
            iteration: 0,
        };
        self.pool.scope(|arena| {
            let cx = Cx::new(&gate, arena, key, Budget::INFINITE, ExecMode::Deterministic);
            self.setpoint.set(set_k);
            let mut system = self.system.borrow_mut();
            // Every component is algebraic and stateless. One traversal of
            // the graph evaluates a steady operating point at the new target.
            system
                .step(1.0, &cx)
                .map_err(|e| format!("this gas cannot hold {set_k:.0} K: {e}"))?;
            Ok(self.probes.map(|port| system.last_output(port)[0]))
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_lean_branch_refuses_extrapolation_and_reuses_the_same_air_command() {
        let curve = [[1.0, 2000.0, 10.0, 0.0], [3.0, 1000.0, 30.0, 0.125]];
        let control = FlareControl::lower(&curve).unwrap();
        assert_eq!(control.hold(1500.0).unwrap(), [2.0, 1500.0, 20.0, 0.0625]);
        assert!(control.hold(900.0).is_err());
        assert_eq!(control.hold(2000.0).unwrap(), curve[0]);
        assert!(FlareControl::lower(&[curve[0], curve[0]]).is_err());
    }
}
