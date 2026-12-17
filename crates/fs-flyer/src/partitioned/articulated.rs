//! Articulated dry/fluid midpoint dynamics re-exported from
//! [`fs_mbd::partitioned::articulated`], with lifting-surface aerodynamics attached.

pub use fs_mbd::partitioned::articulated::*;

/// Lifting-surface aerodynamic coupling on the articulated body tree.
#[path = "articulated/aerodynamics.rs"]
pub mod aerodynamics;
