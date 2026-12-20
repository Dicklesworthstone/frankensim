//! Exact heatsink identities for the v18 project schema and solve driver v138.
//!
//! Migrating the project to v18 changes its canonical hash. Driver v138 also
//! changes the run ID because the driver version is part of its preimage.
//! `REPORT_HASH` refreshed on committed tree `30a610b474` (bit-identical across
//! repeated runs; `RUN_ID` and `PACKAGE_ROOT` unchanged) after `f9f3e5fade`
//! (no-naked-scalar HTML/JSON verdict & compact summary) and `02e9773050`
//! (Section 2d Defaults Applied).

pub const RUN_ID: &str = "4b1eccb44ead3a73948d113f79461fdb355218f7ab7228df72ecd32214df0187";
pub const REPORT_HASH: &str = "4e3f2bae90bcc77f49d8d13273baad3856d1311044a2507a3e3eb9e321d23f6e";
pub const PACKAGE_ROOT: &str = "c48dc175e4dbd8c5a5f31310b4db581edbf03d5fdc572dc9e3ac0779929bf043";
