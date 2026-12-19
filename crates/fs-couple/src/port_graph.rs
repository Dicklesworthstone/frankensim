//! Power-port graph admission, analytic interface equations and the local reed–bore schedule.

use crate::acoustic_realize::AcousticRealizeError;
use crate::render::ReedBoreVoice;
use fs_ports::{CoupleError, JunctionLaw, JunctionSchema, PortSchema, StableId};
use std::collections::{BTreeMap, BTreeSet};

mod orbit;
pub use orbit::{
    DEFAULT_DC_FLOOR_HZ, ExistenceThreshold, IslandEval, LinearPortEval, PhaseEventsEval,
    PortGraphOrbit, TdSweepConfig, ThresholdEnding, ThresholdReport, bore_first_resonance,
    build_reed_bore_orbit, hb_existence_threshold, linear_hopf_threshold, reed_thresholds,
};
mod tangent;
pub use tangent::{JunctionProblem, JunctionRefusal};

/// A node's position in declaration order.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub struct NodeId(usize);

impl NodeId {
    /// Zero-based declaration index of this node.
    #[must_use]
    pub const fn index(self) -> usize {
        self.0
    }
}

/// An admitted graph of lossless junctions in declaration order.
#[derive(Debug)]
pub struct PortGraph {
    junctions: Vec<JunctionSchema>,
    // [node][local port] -> (junction, endpoint in the law's sign vector).
    slots: Vec<Vec<(usize, usize)>>,
}

impl PortGraph {
    /// Ordered executable interfaces with namespaced endpoint schemas.
    #[must_use]
    pub fn junctions(&self) -> &[JunctionSchema] {
        &self.junctions
    }

    /// Number of nodes in declaration order.
    #[must_use]
    pub fn node_count(&self) -> usize {
        self.slots.len()
    }

    /// Node identifiers in declaration order.
    #[must_use]
    pub fn node_ids(&self) -> Vec<NodeId> {
        (0..self.slots.len()).map(NodeId).collect()
    }
}

/// Build a closed local graph from actual owner schemas.
#[derive(Debug, Default)]
pub struct PortGraphBuilder {
    nodes: Vec<Vec<PortSchema>>,
    linked: BTreeMap<(NodeId, usize), (usize, usize)>,
    junctions: Vec<JunctionSchema>,
}

impl PortGraphBuilder {
    /// Declare a node in schedule order without changing its local port order.
    pub fn node(&mut self, ports: &[PortSchema]) -> Result<NodeId, CoupleError> {
        if ports.is_empty() {
            return Err(CoupleError::InvalidJunction {
                field: "empty_node",
            });
        }
        let node = NodeId(self.nodes.len());
        let mut ids = BTreeSet::new();
        let mut scoped = Vec::with_capacity(ports.len());
        for schema in ports {
            if !ids.insert(schema.id()) {
                return Err(CoupleError::DuplicateIdentity {
                    id: schema.id().as_str().to_owned(),
                });
            }
            scoped.push(rename(
                schema,
                StableId::new(scoped_name(node, schema.id()))?,
            )?);
        }
        self.nodes.push(scoped);
        Ok(node)
    }

    /// Bind an admitted law to each of the selected owner ports exactly once.
    /// A refused connection leaves the builder available for another attempt.
    pub fn connect(
        &mut self,
        id: StableId,
        endpoints: &[(NodeId, usize)],
        law: JunctionLaw,
    ) -> Result<(), CoupleError> {
        if self.junctions.iter().any(|junction| junction.id() == &id) {
            return Err(CoupleError::DuplicateIdentity {
                id: id.as_str().to_owned(),
            });
        }
        if !(2..=fs_ports::MAX_JUNCTION_PORTS).contains(&endpoints.len()) {
            return Err(CoupleError::InvalidJunction {
                field: "port_count",
            });
        }
        let mut new_links = BTreeSet::new();
        let mut ports = Vec::with_capacity(endpoints.len());
        for &(node, port) in endpoints {
            let schema = self
                .nodes
                .get(node.0)
                .and_then(|ports| ports.get(port))
                .ok_or(CoupleError::InvalidJunction {
                    field: "unknown_endpoint",
                })?;
            if self.linked.contains_key(&(node, port)) || !new_links.insert((node, port)) {
                return Err(CoupleError::DuplicateIdentity {
                    id: schema.id().as_str().to_owned(),
                });
            }
            ports.push(schema.clone());
        }
        let junction = JunctionSchema::try_new(id, ports, law)?;
        // Commit only after admission. Sorted node order is not endpoint order.
        for (endpoint, &port) in endpoints.iter().enumerate() {
            self.linked.insert(port, (self.junctions.len(), endpoint));
        }
        self.junctions.push(junction);
        Ok(())
    }

    /// Finalize a schedule once every declared port belongs to one junction.
    pub fn build(self) -> Result<PortGraph, CoupleError> {
        if self.junctions.is_empty() {
            return Err(CoupleError::InvalidJunction {
                field: "unconnected_port",
            });
        }
        let mut slots = Vec::with_capacity(self.nodes.len());
        for (node, ports) in self.nodes.iter().enumerate() {
            let mut local = Vec::with_capacity(ports.len());
            for port in 0..ports.len() {
                local.push(*self.linked.get(&(NodeId(node), port)).ok_or(
                    CoupleError::InvalidJunction {
                        field: "unconnected_port",
                    },
                )?);
            }
            slots.push(local);
        }
        Ok(PortGraph {
            junctions: self.junctions,
            slots,
        })
    }
}

fn scoped_name(node: NodeId, port: &StableId) -> String {
    format!("node/{}/{}", node.0, port.as_str())
}

fn rename(schema: &PortSchema, id: StableId) -> Result<PortSchema, CoupleError> {
    PortSchema::try_new(
        id,
        schema.kind(),
        schema.effort_dimensions(),
        schema.flow_dimensions(),
        schema.shape(),
        schema.coordinates().clone(),
        schema.power_pairing(),
        schema.timestamp().clone(),
        schema.conservation_roles().iter().copied(),
    )
}

/// The scalar pressure junction schedule admitted for a reed and its bore.
#[derive(Debug)]
pub(crate) struct ReedBoreGraph {
    topology: PortGraph,
    schedule: ReedBoreSchedule,
}

impl ReedBoreGraph {
    pub(crate) fn new(bore: &PortSchema) -> Result<Self, CoupleError> {
        let reed = rename(bore, StableId::new("reed/outlet")?)?;
        let mut builder = PortGraphBuilder::default();
        let reed = builder.node(&[reed])?;
        let bore = builder.node(std::slice::from_ref(bore))?;
        builder.connect(
            StableId::new("reed-bore/inlet")?,
            &[(reed, 0), (bore, 0)],
            JunctionLaw::CommonEffort {
                flow_signs: vec![1, 1],
            },
        )?;
        Ok(Self {
            topology: builder.build()?,
            schedule: ReedBoreSchedule,
        })
    }

    pub(crate) fn topology(&self) -> &PortGraph {
        &self.topology
    }

    pub(crate) fn schedule(&self) -> ReedBoreSchedule {
        self.schedule
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct ReedBoreSchedule;

impl ReedBoreSchedule {
    pub(crate) fn advance(
        self,
        voice: &mut ReedBoreVoice,
        slot: &mut f64,
    ) -> Result<(), AcousticRealizeError> {
        let source = voice.prepare_reed_source();
        let bore = voice.preview_bore()?;
        let sample = voice.solve_junction(source, bore)?;
        let incoming = voice.advance_bore(&sample)?;
        voice.accept_junction(sample, incoming, slot)
    }
}
