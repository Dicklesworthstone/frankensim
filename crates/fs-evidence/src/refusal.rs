//! Shared typed structured refusal record across FrankenSim crates.

/// A typed structured refusal with a stable machine-readable code, human-readable
/// diagnosis, and ranked actionable repairs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Refusal {
    /// Stable machine-readable code.
    pub code: &'static str,
    /// Human-readable diagnosis.
    pub message: String,
    /// Ranked repairs, most likely fix first.
    pub ranked_repairs: Vec<String>,
}

/// Construct a [`Refusal`] with a single primary repair hint.
#[must_use]
pub fn refuse(code: &'static str, message: String, repair: &str) -> Refusal {
    Refusal {
        code,
        message,
        ranked_repairs: vec![repair.into()],
    }
}
