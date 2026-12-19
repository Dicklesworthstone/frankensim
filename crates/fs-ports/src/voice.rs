//! Open audio-rate voice trait and dimensioned generic control contracts
//! (IRP M5.4-W1, bead `frankensim-irp-v5-instrument-realism-pexfp.173`).
//!
//! This module lives in `fs-ports` so any physics crate can implement
//! [`Voice`] without extending a closed enum inside `fs-couple`, and without
//! introducing per-sample boxing or dynamic dispatch. Type erasure occurs once
//! at composition (`Vec<Box<dyn Voice<E>>>`), while audio-rate rendering runs
//! per block into caller-owned pre-allocated scratch buffers.

use core::any::Any;
use fs_qty::Dims;

/// Physical dimension tag for a generic control channel.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ControlDimension {
    /// Exact integer SI dimensions `[m, kg, s, K, A, mol]` from [`fs_qty::Dims`].
    Si(Dims),
    /// Mass-normalized modal generalized force `[N / sqrt(kg) = m * kg^(1/2) * s^-2]`.
    ModalForce,
}

impl From<Dims> for ControlDimension {
    fn from(dims: Dims) -> Self {
        Self::Si(dims)
    }
}

/// Destination of a generic control update within a render context.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum ControlTarget {
    /// Indexed voice slot and named port on that voice.
    Slot {
        /// Zero-based voice slot inside the render context.
        voice: usize,
        /// Canonical port name declared by [`Voice::accepted_controls`].
        port: &'static str,
    },
    /// Indexed voice slot, named port, and zero-based sub-index (e.g. mode index).
    IndexedSlot {
        /// Zero-based voice slot inside the render context.
        voice: usize,
        /// Canonical port name declared by [`Voice::accepted_controls`].
        port: &'static str,
        /// Zero-based sub-index within the voice's admitted basis/port array.
        index: usize,
    },
}

impl ControlTarget {
    /// Zero-based voice slot targeted by this control.
    #[must_use]
    pub const fn voice(&self) -> usize {
        match *self {
            Self::Slot { voice, .. } | Self::IndexedSlot { voice, .. } => voice,
        }
    }

    /// Canonical port name targeted by this control.
    #[must_use]
    pub const fn port(&self) -> &'static str {
        match *self {
            Self::Slot { port, .. } | Self::IndexedSlot { port, .. } => port,
        }
    }

    /// Optional sub-index for indexed ports (`Some(index)` for [`Self::IndexedSlot`]).
    #[must_use]
    pub const fn index(&self) -> Option<usize> {
        match *self {
            Self::Slot { .. } => None,
            Self::IndexedSlot { index, .. } => Some(index),
        }
    }
}

/// Dimensioned physical value carried by a [`Control`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum GestureValue {
    /// Single physical scalar value with explicit dimensions.
    Scalar {
        /// Magnitude in SI units.
        value: f64,
        /// Physical dimension of `value`.
        dims: ControlDimension,
    },
    /// Coupled pair of physical scalar values (e.g. friction speed and normal load).
    Pair {
        /// Primary value in SI units.
        first: f64,
        /// Physical dimension of `first`.
        first_dims: ControlDimension,
        /// Secondary value in SI units.
        second: f64,
        /// Physical dimension of `second`.
        second_dims: ControlDimension,
    },
}

impl GestureValue {
    /// Construct a dimensioned scalar control value.
    #[must_use]
    pub fn scalar(value: f64, dims: impl Into<ControlDimension>) -> Self {
        Self::Scalar {
            value,
            dims: dims.into(),
        }
    }

    /// Construct a coupled pair of dimensioned control values.
    #[must_use]
    pub fn pair(
        first: f64,
        first_dims: impl Into<ControlDimension>,
        second: f64,
        second_dims: impl Into<ControlDimension>,
    ) -> Self {
        Self::Pair {
            first,
            first_dims: first_dims.into(),
            second,
            second_dims: second_dims.into(),
        }
    }
}

/// Declaration of one control port accepted by a [`Voice`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ControlSpec {
    /// Canonical port name matched against [`ControlTarget::port`].
    pub port: &'static str,
    /// Required dimension of the primary value.
    pub dims: ControlDimension,
    /// Required dimension of the secondary value (`Some` iff [`GestureValue::Pair`]).
    pub secondary_dims: Option<ControlDimension>,
    /// Whether this port requires [`ControlTarget::IndexedSlot`].
    pub indexed: bool,
}

impl ControlSpec {
    /// Declare an unindexed scalar control port.
    #[must_use]
    pub const fn scalar(port: &'static str, dims: ControlDimension) -> Self {
        Self {
            port,
            dims,
            secondary_dims: None,
            indexed: false,
        }
    }

    /// Declare an indexed scalar control port (e.g. per-mode force).
    #[must_use]
    pub const fn indexed_scalar(port: &'static str, dims: ControlDimension) -> Self {
        Self {
            port,
            dims,
            secondary_dims: None,
            indexed: true,
        }
    }

    /// Declare an unindexed paired control port (e.g. friction speed + normal force).
    #[must_use]
    pub const fn pair(
        port: &'static str,
        first_dims: ControlDimension,
        second_dims: ControlDimension,
    ) -> Self {
        Self {
            port,
            dims: first_dims,
            secondary_dims: Some(second_dims),
            indexed: false,
        }
    }

    /// Check whether `target` and `value` match this port's indexing and physical dimensions.
    #[must_use]
    pub fn matches(&self, target: &ControlTarget, value: &GestureValue) -> bool {
        if target.port() != self.port || target.index().is_some() != self.indexed {
            return false;
        }
        match (self.secondary_dims, *value) {
            (None, GestureValue::Scalar { dims, .. }) => dims == self.dims,
            (
                Some(sec),
                GestureValue::Pair {
                    first_dims,
                    second_dims,
                    ..
                },
            ) => first_dims == self.dims && second_dims == sec,
            _ => false,
        }
    }
}

/// One generic control update targeting a voice port with a dimensioned value.
#[derive(Clone, Debug, PartialEq)]
pub struct Control {
    /// Destination voice slot and port name.
    pub target: ControlTarget,
    /// Dimensioned physical value.
    pub value: GestureValue,
}

/// Optional physical energy ledger snapshot reported by a [`Voice`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VoiceEnergyLedger {
    /// Instantaneous kinetic energy [J].
    pub kinetic_j: f64,
    /// Instantaneous potential/elastic energy [J].
    pub potential_j: f64,
    /// Cumulative dissipated energy [J].
    pub dissipated_j: f64,
    /// Cumulative externally supplied work [J].
    pub supplied_j: f64,
}

/// Open audio-rate voice hosted by a block render context.
///
/// Implementations are boxed once at composition (`Box<dyn Voice<E>>`) and
/// stepped per block without dynamic allocation inside [`Self::step_block`].
/// Undeclared control targets and dimension mismatches must refuse cleanly
/// in [`Self::validate_control`] and [`Self::apply_control`] without mutating
/// physical state.
pub trait Voice<E> {
    /// Physical sample period [s] of this voice's mechanics clock.
    fn sample_period_s(&self) -> f64;

    /// Nominal integer sample rate [Hz] derived from [`Self::sample_period_s`].
    fn sample_rate_hz(&self) -> u32 {
        let dt = self.sample_period_s();
        if dt.is_finite() && dt > 0.0 {
            (1.0 / dt).round() as u32
        } else {
            0
        }
    }

    /// Declared control ports and physical dimensions accepted by this voice.
    fn accepted_controls(&self) -> &'static [ControlSpec];

    /// Read-only readiness admission check before admitting controls or stepping.
    fn validate_ready(&self) -> Result<(), E> {
        Ok(())
    }

    /// Read-only block-length admission check before stepping `len` samples.
    fn validate_block_len(&self, _len: usize) -> Result<(), E> {
        Ok(())
    }

    /// Read-only admission of a single generic control for this voice.
    fn validate_control(&self, control: &Control) -> Result<(), E>;

    /// Apply a generic control at a block boundary, returning its D17 lift label
    /// (`""` for pure input-parameter moves).
    fn apply_control(&mut self, control: &Control) -> Result<&'static str, E>;

    /// Advance `out.len()` samples, writing physical pressure [Pa] into `out`.
    fn step_block(&mut self, out: &mut [f64]) -> Result<(), E>;

    /// Advance `out.len()` samples and add physical pressure [Pa] into `out`
    /// using caller-provided `scratch` (zero allocation).
    fn block(&mut self, out: &mut [f64], scratch: &mut [f64]) -> Result<(), E> {
        let n = out.len();
        self.step_block(&mut scratch[..n])?;
        for (dst, src) in out.iter_mut().zip(scratch[..n].iter()) {
            *dst += *src;
        }
        Ok(())
    }

    /// Optional energy ledger snapshot of the voice's physical state.
    fn energy_ledger(&self) -> Option<VoiceEnergyLedger> {
        None
    }

    /// Type-erased read-only borrow for typed host inspection without closing the voice set.
    fn as_any(&self) -> &dyn Any;

    /// Type-erased mutable borrow for typed host inspection without closing the voice set.
    fn as_any_mut(&mut self) -> &mut dyn Any;

    /// Consume a boxed voice into `Box<dyn Any>` for lossless ownership recovery without cloning.
    fn into_any(self: Box<Self>) -> Box<dyn Any>;
}

#[cfg(test)]
mod tests {
    use super::*;
    use fs_qty::{Force, Pressure, Velocity};

    #[test]
    fn control_spec_matches_exact_port_indexing_and_dimensions() {
        let pressure_spec = ControlSpec::scalar("blowing_pressure", Pressure::DIMS.into());
        let modal_spec = ControlSpec::indexed_scalar("modal_force", ControlDimension::ModalForce);
        let friction_spec =
            ControlSpec::pair("friction_drive", Velocity::DIMS.into(), Force::DIMS.into());

        assert!(pressure_spec.matches(
            &ControlTarget::Slot {
                voice: 0,
                port: "blowing_pressure",
            },
            &GestureValue::scalar(1500.0, Pressure::DIMS),
        ));
        assert!(!pressure_spec.matches(
            &ControlTarget::Slot {
                voice: 0,
                port: "blowing_pressure",
            },
            &GestureValue::scalar(1500.0, Force::DIMS),
        ));
        assert!(!pressure_spec.matches(
            &ControlTarget::IndexedSlot {
                voice: 0,
                port: "blowing_pressure",
                index: 0,
            },
            &GestureValue::scalar(1500.0, Pressure::DIMS),
        ));
        assert!(modal_spec.matches(
            &ControlTarget::IndexedSlot {
                voice: 1,
                port: "modal_force",
                index: 2,
            },
            &GestureValue::scalar(0.5, ControlDimension::ModalForce),
        ));
        assert!(friction_spec.matches(
            &ControlTarget::Slot {
                voice: 2,
                port: "friction_drive",
            },
            &GestureValue::pair(0.2, Velocity::DIMS, 1.5, Force::DIMS),
        ));
        assert!(!friction_spec.matches(
            &ControlTarget::Slot {
                voice: 2,
                port: "friction_drive",
            },
            &GestureValue::pair(0.2, Force::DIMS, 1.5, Velocity::DIMS),
        ));
    }
}
