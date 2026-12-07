//! Persistent Moreau--Jean contact stepping bridge for articulated trees.
//!
//! Complements [`super::sustained`] (fixed-witness sustained stepping, left
//! untouched) by exposing dynamic witness migration, parallel-transported
//! friction memory, and explicit retry-pure cost-guarded warmstart from
//! [`crate::moreau_jean`].

#![forbid(unsafe_code)]

pub use crate::moreau_jean::{
    ArticulatedMoreauJeanOutput, ArticulatedMoreauJeanReceipt, ManifoldStepSummary,
    MoreauJeanConfig, MoreauJeanDeterminacy, MoreauJeanError, PenetrationStabilization,
    PersistentArticulatedContact, step_articulated_moreau_jean,
};
