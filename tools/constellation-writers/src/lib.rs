//! Standard-library-only owners of the constellation wire writers.
#![forbid(unsafe_code)]
#![cfg_attr(windows, feature(windows_by_handle))]

#[path = "../../../xtask/src/bootstrap_provenance.rs"]
pub mod bootstrap_provenance;
#[path = "../../../xtask/src/constellation_lock_writer.rs"]
pub mod constellation_lock_writer;
