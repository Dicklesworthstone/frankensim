//! Driving-point and transfer impedances at named nodes: the Thevenin
//! equivalent of a factored network (FE §6.3.1 item 3, B-W1-ACNET-02
//! slice 2).
//!
//! Column `j` of the impedance matrix is the response of every node
//! voltage to one ampere injected into terminal `j` and returned through
//! the reference, solved with the network's own stored factor. The network
//! is the "dead" one: the factored matrix already has every ideal source's
//! group held (shorted to its EMF, so a unit injection there moves
//! nothing), and every EMF and current-source current lives only in the
//! right-hand side, which a unit injection replaces.

use std::collections::BTreeMap;

use fs_exec::Cx;
use fs_math::c64::C64;

use crate::solve::FactoredNetwork;
use crate::{AcNetError, MAX_CONDUCTORS};

/// The Thevenin equivalent of a network at `k` terminal nodes, each
/// against the reference.
#[derive(Debug, Clone, PartialEq)]
pub struct TheveninAtBus {
    /// The terminals, in the order asked.
    pub terminals: Vec<String>,
    /// Each terminal's open-circuit voltage, in volts: the network's own
    /// steady state, bitwise the voltage [`crate::solve`] reports there.
    pub v_open: Vec<C64>,
    /// The `k x k` impedance matrix in ohms, row-major: `z_ohm[i * k + j]` is
    /// the voltage at terminal `i` per ampere injected into terminal `j`,
    /// with every ideal source shorted and every source EMF and current set
    /// to zero. The diagonal holds the driving-point impedances, the rest
    /// the transfer impedances. A terminal whose group is held (the
    /// reference's, or one an ideal source holds) has a zero row and
    /// column: injecting there moves no voltage, and its voltage does not
    /// move.
    pub z_ohm: Vec<C64>,
}

impl FactoredNetwork {
    /// The Thevenin equivalent at `terminals` (at most
    /// [`MAX_CONDUCTORS`], any order, the reference allowed). One solve with
    /// the stored factor per distinct unknown group among the terminals,
    /// plus one for the open-circuit voltages.
    ///
    /// # Errors
    /// [`AcNetError::UnknownTerminal`] for an undeclared node,
    /// [`AcNetError::TooLarge`] past [`MAX_CONDUCTORS`] terminals,
    /// [`AcNetError::IslandCommonMode`] for a terminal in a gauge island
    /// (its quantities against the reference are not determined),
    /// [`AcNetError::NonFiniteSolution`], or [`AcNetError::Cancelled`]
    /// (polled in every solve and after it).
    pub fn thevenin(&self, terminals: &[String], cx: &Cx<'_>) -> Result<TheveninAtBus, AcNetError> {
        for t in terminals {
            self.assembled().common_mode_refusal(&[t.as_str()])?;
        }
        self.thevenin_in_gauge(terminals, cx)
    }

    /// [`FactoredNetwork::thevenin`] without the gauge-island refusal: an
    /// entry at a gauge-island terminal is relative to the island's gauge
    /// node, so only a combination that leaves no net current in the
    /// island (a difference across two of its nodes) is physical.
    pub(crate) fn thevenin_in_gauge(
        &self,
        terminals: &[String],
        cx: &Cx<'_>,
    ) -> Result<TheveninAtBus, AcNetError> {
        let k = terminals.len();
        if k > MAX_CONDUCTORS {
            return Err(AcNetError::TooLarge {
                what: "thevenin terminals",
                count: k,
                limit: MAX_CONDUCTORS,
            });
        }
        let asm = self.assembled();
        let groups = terminals
            .iter()
            .map(|t| {
                asm.group_of(t)
                    .ok_or_else(|| AcNetError::UnknownTerminal { node: t.clone() })
            })
            .collect::<Result<Vec<usize>, AcNetError>>()?;

        let mut x = asm.rhs().to_vec();
        self.solve_in_place(&mut x, cx)?;
        let vg = self.group_voltages(&x);
        let v_open = groups.iter().map(|&g| vg[g]).collect();

        let unknown: Vec<Option<usize>> = groups.iter().map(|&g| asm.unknown_of(g)).collect();
        let mut columns: BTreeMap<usize, Vec<C64>> = BTreeMap::new();
        for &u in unknown.iter().flatten() {
            if let std::collections::btree_map::Entry::Vacant(slot) = columns.entry(u) {
                let mut column = vec![C64::ZERO; asm.unknowns()];
                column[u] = C64::ONE;
                self.solve_in_place(&mut column, cx)?;
                slot.insert(column);
            }
        }
        let mut z_ohm = vec![C64::ZERO; k * k];
        for (i, ui) in unknown.iter().enumerate() {
            for (j, uj) in unknown.iter().enumerate() {
                if let (Some(ui), Some(uj)) = (ui, uj) {
                    z_ohm[i * k + j] = columns[uj][*ui];
                }
            }
        }
        Ok(TheveninAtBus {
            terminals: terminals.to_vec(),
            v_open,
            z_ohm,
        })
    }
}
