//! Semantic multi-basis carried-quantity ledger schema, checkpoint member
//! transfer with strict elemental closure, and multirate `.5.9` rate-group
//! lowering helpers for `fs-system`.
//!
//! All types in this module are pure, deterministic, `#![deny(unsafe_code)]`,
//! and free of `unwrap`/`expect`/`panic!`.

use fs_ports::component::{
    ElementalMatrix, MolarMass, PortLayout, PortSpec, SpeciesId, StreamQuantity,
};

/// Multirate execution tier assigned to a component (bead `.5.9` hook).
///
/// Ordered from fastest (`Fast`) to slowest (`Idle`). Every component in the
/// same coupled Tarjan SCC block must step together at the fastest member's
/// rate group (`min` under this ordering).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub enum RateGroup {
    /// Fastest dynamics (for example combustion flame, induction coil, phase flash).
    Fast = 0,
    /// Default single-rate stepping tier.
    #[default]
    Medium = 1,
    /// Slowly varying thermal mass or structural dynamics.
    Slow = 2,
    /// Quiescent or ambient-tracking equipment.
    Idle = 3,
}

/// Lower optional per-node rate groups onto Tarjan SCC blocks by taking the
/// fastest (minimum) tagged [`RateGroup`] among each block's member nodes, or
/// `None` if no node in the block was tagged.
#[must_use]
pub fn plan_block_rate_groups(
    blocks: &[&[usize]],
    node_groups: &[Option<RateGroup>],
) -> Vec<Option<RateGroup>> {
    blocks
        .iter()
        .map(|nodes| {
            nodes
                .iter()
                .filter_map(|&node| node_groups.get(node).copied().flatten())
                .min()
        })
        .collect()
}

/// Semantic mapping between per-node, per-connection, and per-boundary local
/// carried slots and the system-wide canonical `Vec<StreamQuantity>` union.
///
/// When a system uses only legacy unidentified streams (`!has_identified`),
/// positional indices `0..max_len` are preserved for exact backward
/// compatibility with pre-KM6.1a tests and ledgers.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct CarriedLedgerSchema {
    /// System-wide canonical union of identified [`StreamQuantity`] entries, in
    /// deterministic first-seen discovery order across nodes/connections/boundaries.
    pub quantities: Vec<StreamQuantity>,
    /// Whether any stream port in the system carried an identified `StreamSpec`.
    pub has_identified: bool,
    /// For each node, maps local component carried slot `c` -> system-wide slot.
    pub node_slots: Vec<Vec<usize>>,
    /// For each connection, maps local connection carried slot `c` -> system-wide slot.
    pub connection_slots: Vec<Vec<usize>>,
    /// For each boundary, maps local port carried slot `c` -> system-wide slot.
    pub boundary_slots: Vec<Vec<usize>>,
}

impl CarriedLedgerSchema {
    /// Look up the system-wide schema slot for an identified [`StreamQuantity`].
    #[must_use]
    pub fn slot_of(&self, quantity: &StreamQuantity) -> Option<usize> {
        self.quantities.iter().position(|known| known == quantity)
    }

    /// Number of system-wide carried quantities (identified union length when
    /// `has_identified`, or maximum positional count otherwise).
    #[must_use]
    pub fn len(&self) -> usize {
        if self.has_identified {
            self.quantities.len()
        } else {
            let n = self.node_slots.iter().map(Vec::len).max().unwrap_or(0);
            let c = self
                .connection_slots
                .iter()
                .map(Vec::len)
                .max()
                .unwrap_or(0);
            let b = self.boundary_slots.iter().map(Vec::len).max().unwrap_or(0);
            n.max(c).max(b)
        }
    }

    /// Whether the system carries zero stream quantities.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Insert `quantity` into `quantities` if absent and return its stable slot.
fn intern_quantity(quantities: &mut Vec<StreamQuantity>, quantity: &StreamQuantity) -> usize {
    if let Some(pos) = quantities.iter().position(|known| known == quantity) {
        pos
    } else {
        let pos = quantities.len();
        quantities.push(quantity.clone());
        pos
    }
}

/// Build the semantic [`CarriedLedgerSchema`] at `SystemBuilder::seal`.
///
/// - `layouts`: one [`PortLayout`] per node in node-declaration order.
/// - `connection_ports`: for each connection, the slice of participating
///   [`PortSpec`]s (for example the energy/stream members of that connection).
/// - `boundary_ports`: for each boundary, the boundary's [`PortSpec`].
///
/// Also returns the canonical per-connection carried quantity lists (empty for
/// unidentified connections) so `System::step` can route interface conservation
/// checks semantically across mixed-basis stream junctions.
#[must_use]
pub fn build_carried_ledger_schema(
    layouts: &[PortLayout],
    connection_ports: &[Vec<&PortSpec>],
    boundary_ports: &[&PortSpec],
) -> (CarriedLedgerSchema, Vec<Vec<StreamQuantity>>) {
    let has_identified = layouts.iter().any(PortLayout::has_identified_streams)
        || boundary_ports.iter().any(|p| p.stream_basis().is_some())
        || connection_ports
            .iter()
            .any(|members| members.iter().any(|p| p.stream_basis().is_some()));

    if !has_identified {
        let node_slots = layouts
            .iter()
            .map(|layout| (0..layout.carried_len()).collect())
            .collect();
        let connection_slots = connection_ports
            .iter()
            .map(|members| {
                let count = members
                    .iter()
                    .map(|p| p.carried_quantities())
                    .max()
                    .unwrap_or(0);
                (0..count).collect()
            })
            .collect();
        let boundary_slots = boundary_ports
            .iter()
            .map(|spec| (0..spec.carried_quantities()).collect())
            .collect();
        let connection_quantities = vec![Vec::new(); connection_ports.len()];
        return (
            CarriedLedgerSchema {
                quantities: Vec::new(),
                has_identified: false,
                node_slots,
                connection_slots,
                boundary_slots,
            },
            connection_quantities,
        );
    }

    let mut quantities = Vec::new();
    let mut node_slots = Vec::with_capacity(layouts.len());
    for layout in layouts {
        let mut slots = Vec::with_capacity(layout.carried_len());
        for q in layout.carried_quantities() {
            slots.push(intern_quantity(&mut quantities, q));
        }
        node_slots.push(slots);
    }

    let mut connection_slots = Vec::with_capacity(connection_ports.len());
    let mut connection_quantities = Vec::with_capacity(connection_ports.len());
    for members in connection_ports {
        let mut local_quantities = Vec::new();
        let mut local_slots = Vec::new();
        for spec in members {
            if let Some(stream) = spec.stream_basis() {
                for q in stream.quantities() {
                    if !local_quantities.iter().any(|known| known == q) {
                        local_quantities.push(q.clone());
                        local_slots.push(intern_quantity(&mut quantities, q));
                    }
                }
            }
        }
        connection_quantities.push(local_quantities);
        connection_slots.push(local_slots);
    }

    let mut boundary_slots = Vec::with_capacity(boundary_ports.len());
    for spec in boundary_ports {
        let mut local_slots = Vec::new();
        if let Some(stream) = spec.stream_basis() {
            for q in stream.quantities() {
                local_slots.push(intern_quantity(&mut quantities, q));
            }
        }
        boundary_slots.push(local_slots);
    }

    (
        CarriedLedgerSchema {
            quantities,
            has_identified: true,
            node_slots,
            connection_slots,
            boundary_slots,
        },
        connection_quantities,
    )
}

/// Summary of one node's carried ledger account for residual evaluation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CarriedNodeSummary {
    /// Cumulative stored-inventory change over the window.
    pub stored_change: f64,
    /// Cumulative net chemical/phase production over the window (`0.0` for inert).
    pub production: f64,
    /// Number of steps where the component returned `Some(inventory)`.
    pub audited_steps: u64,
}

/// Neumaier-compensated scalar accumulator (private helper matching `ledger::Sum`).
#[derive(Debug, Clone, Copy, Default)]
struct CompensatedSum {
    sum: f64,
    compensation: f64,
}

impl CompensatedSum {
    fn add(&mut self, value: f64) {
        let t = self.sum + value;
        if self.sum.abs() >= value.abs() {
            self.compensation += (self.sum - t) + value;
        } else {
            self.compensation += (value - t) + self.sum;
        }
        self.sum = t;
    }

    fn value(self) -> f64 {
        self.sum + self.compensation
    }
}

/// Evaluate the system-wide carried conservation residual for global slot
/// `global_slot` in `schema`:
///
/// `residual = sum(node_stored_change) - sum(boundary_in) - sum(node_production) - sum(connection_defect)`
///
/// Matches [`crate::ledger::Ledger::carried_residual`] sign convention:
/// `stored_change = port_in + production` and `sum(port_in) = boundary_in + connection_defect`,
/// so exact conservation yields `0.0`.
///
/// Returns `None` if:
/// - `ledger_steps == 0` or `global_slot >= schema.len()`, OR
/// - any node that carries `global_slot` has `None` or `audited_steps != ledger_steps`
///   (meaning stored inventory was not measured on every step of the window).
#[must_use]
pub fn carried_residual_semantic<FN, FC, FB>(
    schema: &CarriedLedgerSchema,
    global_slot: usize,
    ledger_steps: u64,
    node_count: usize,
    connection_count: usize,
    boundary_count: usize,
    node_account: FN,
    connection_defect: FC,
    boundary_in: FB,
) -> Option<f64>
where
    FN: Fn(usize, usize) -> Option<CarriedNodeSummary>,
    FC: Fn(usize, usize) -> Option<f64>,
    FB: Fn(usize, usize) -> Option<f64>,
{
    if ledger_steps == 0 || global_slot >= schema.len() {
        return None;
    }
    let mut stored = CompensatedSum::default();
    let mut production = CompensatedSum::default();
    let mut saw_node = false;
    for node in 0..node_count {
        let local_slots = schema.node_slots.get(node)?;
        if let Some(local) = local_slots.iter().position(|&s| s == global_slot) {
            saw_node = true;
            let summary = node_account(node, local)?;
            if summary.audited_steps != ledger_steps {
                return None;
            }
            stored.add(summary.stored_change);
            production.add(summary.production);
        }
    }
    if !saw_node {
        return None;
    }

    let mut boundaries = CompensatedSum::default();
    for boundary in 0..boundary_count {
        let local_slots = schema.boundary_slots.get(boundary)?;
        if let Some(local) = local_slots.iter().position(|&s| s == global_slot) {
            let value = boundary_in(boundary, local)?;
            boundaries.add(value);
        }
    }

    let mut defects = CompensatedSum::default();
    for connection in 0..connection_count {
        let local_slots = schema.connection_slots.get(connection)?;
        if let Some(local) = local_slots.iter().position(|&s| s == global_slot) {
            let value = connection_defect(connection, local)?;
            defects.add(value);
        }
    }

    let mut total = CompensatedSum::default();
    total.add(stored.value());
    total.add(-boundaries.value());
    total.add(-production.value());
    total.add(-defects.value());
    let residual = total.value();
    residual.is_finite().then_some(residual)
}

/// Compute elemental molar totals `(element_symbol, moles)` where
/// `n_e = sum_s A_{e,s} * (m_s / M_s)` [mol] from a component's declared
/// `reaction_basis` and its carried species mass inventories.
///
/// # Strict Missing-Measurement Rule
/// If **any** species with nonzero stoichiometric participation in `elemental`
/// is absent from `carried_quantities`, has `stored_carried[slot] == None`,
/// has a non-finite inventory, or has a non-positive/non-finite molar mass,
/// this function returns `None` rather than silently substituting `0.0`.
#[must_use]
pub fn compute_elemental_moles(
    elemental: &ElementalMatrix,
    species_molar_masses: &[(SpeciesId, MolarMass)],
    carried_quantities: &[StreamQuantity],
    stored_carried: &[Option<f64>],
) -> Option<Vec<(String, f64)>> {
    if carried_quantities.len() != stored_carried.len() {
        return None;
    }
    let elem_count = elemental.row_count();
    let spec_count = elemental.column_count();
    if elem_count == 0 || spec_count == 0 || species_molar_masses.is_empty() {
        return None;
    }
    // Reject non-positive, non-finite, or duplicate species molar masses.
    for (idx, (species, molar_mass)) in species_molar_masses.iter().enumerate() {
        let value = molar_mass.value();
        if !(value.is_finite() && value > 0.0) {
            return None;
        }
        if species_molar_masses[..idx]
            .iter()
            .any(|(known, _)| known == species)
        {
            return None;
        }
    }

    let mut totals = vec![CompensatedSum::default(); elem_count];
    for (col, species_id) in elemental.species().iter().enumerate() {
        let mut active = false;
        for row in 0..elem_count {
            if elemental.get(row, col)? != 0 {
                active = true;
                break;
            }
        }
        if !active {
            continue;
        }
        let (_, molar_mass) = species_molar_masses
            .iter()
            .find(|(known, _)| known == species_id)?;
        let m_kg_per_mol = molar_mass.value();
        if !(m_kg_per_mol.is_finite() && m_kg_per_mol > 0.0) {
            return None;
        }
        // Locate matching SpeciesMass slot in carried_quantities.
        let mut matched_slot = None;
        for (slot, qty) in carried_quantities.iter().enumerate() {
            if let StreamQuantity::SpeciesMass(species) = qty
                && species == species_id
            {
                if matched_slot.is_some() {
                    // Ambiguous duplicate species entry.
                    return None;
                }
                matched_slot = Some(slot);
            }
        }
        let slot = matched_slot?;
        // Strict rule: None inventory MUST invalidate elemental totals.
        let mass_kg = stored_carried.get(slot).copied().flatten()?;
        if !mass_kg.is_finite() {
            return None;
        }
        let moles = mass_kg / m_kg_per_mol;
        if !moles.is_finite() {
            return None;
        }
        for (row, total) in totals.iter_mut().enumerate() {
            let coeff = elemental.get(row, col)?;
            if coeff != 0 {
                let contrib = (coeff as f64) * moles;
                if !contrib.is_finite() {
                    return None;
                }
                total.add(contrib);
            }
        }
    }

    let mut out = Vec::with_capacity(elem_count);
    for (element, total) in elemental.elements().iter().zip(totals) {
        let v = total.value();
        if !v.is_finite() {
            return None;
        }
        out.push((element.as_str().to_owned(), v));
    }
    Some(out)
}
