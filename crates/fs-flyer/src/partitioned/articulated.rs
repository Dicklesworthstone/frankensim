//! Articulated dry/fluid midpoint dynamics re-exported from
//! [`fs_mbd::partitioned::articulated`], with lifting-surface aerodynamics
//! re-exported from [`fs_airscrew::articulated_aero`].

pub use fs_airscrew::articulated_aero as aerodynamics;
pub use fs_mbd::partitioned::articulated::*;
