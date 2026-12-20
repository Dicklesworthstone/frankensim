/// Invalid admission or a refused, uncommitted numerical step.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WaveguideError(pub &'static str);

impl core::fmt::Display for WaveguideError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(self.0)
    }
}
impl std::error::Error for WaveguideError {}
