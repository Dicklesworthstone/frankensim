//! Causal observation at integer clock ratios for the assembly microphone.
//! The common filter also serves standalone pressure and motion receivers.

use fs_modal::time::decimate::Decimator as Filter;

/// Maximum modal channels admitted by the streaming decimator and Rayleigh observer.
pub const MAX_MODES: usize = 128;

/// Assembly interface to the shared, non-differentiating cascade.
#[derive(Clone, Debug)]
pub struct Decimator(Filter);

impl Decimator {
    /// Construct a cold cascade for a block of interleaved modal accelerations.
    ///
    /// # Errors
    /// Requires a ratio in 1..=16 and channel count in 1..=128.
    pub fn new(ratio: usize, ch: usize) -> Result<Self, &'static str> {
        Filter::new(ratio, ch).map(Self)
    }

    /// Try a block without advancing the committed history.
    ///
    /// # Errors
    /// A short, nonfinite or unrepresentable block invalidates the pending frame.
    pub fn preview(&mut self, inp: &[f64]) -> Result<(), &'static str> {
        self.0.preview(inp).map(|_| ())
    }

    pub(super) fn preview_interval_rates(
        &mut self,
        previous: &[f64],
        endpoints: &[f64],
        input_hz: f64,
    ) -> Result<(), &'static str> {
        self.0
            .preview_interval_rates(previous, endpoints, input_hz)
            .map(|_| ())
    }

    /// The current candidate, empty if there is no uncommitted preview.
    #[must_use]
    pub fn pending(&self) -> &[f64] {
        self.0.candidate().unwrap_or_default()
    }

    /// Advance once for a successful preview. A rejected or already
    /// committed trial cannot enter the delay lines.
    pub fn commit(&mut self) {
        if self.0.candidate().is_some() {
            self.0.commit();
        }
    }

    /// Input mechanics frames per output frame.
    #[must_use]
    pub const fn ratio(&self) -> usize {
        self.0.input_frames()
    }

    /// Linear-phase group delay in output frames.
    #[must_use]
    pub const fn delay_output_frames(&self) -> f64 {
        self.0.delay_output_frames()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use fs_math::det;
    use std::f64::consts::TAU;

    #[test]
    fn g4_rejected_measurements_never_enter_the_delay_lines() {
        for ratio in [1, 2, 6, 16] {
            let mut observer = Decimator::new(ratio, 1).unwrap();
            let mut control = Filter::new(ratio, 1).unwrap();
            let block = vec![0.125; ratio];
            for invalid in [&block[..ratio - 1], &[f64::NAN; 16][..ratio]] {
                observer.preview(&block).unwrap();
                assert!(observer.preview(invalid).is_err());
                assert!(observer.pending().is_empty());
                observer.commit();
            }
            if ratio > 1 {
                assert!(observer.preview(&[f64::MAX; 16][..ratio]).is_err());
                observer.commit();
            }
            for _ in 0..180 {
                observer.preview(&block).unwrap();
                assert_eq!(observer.pending(), control.preview(&block).unwrap());
                control.commit();
                observer.commit();
                observer.commit();
            }
        }
    }

    #[test]
    #[allow(clippy::cast_precision_loss)]
    fn decimator_passband_identity_stopband_rejection_and_refusals() {
        assert!(Decimator::new(0, 1).is_err() && Decimator::new(17, 1).is_err());
        let mut d = Decimator::new(4, 2).unwrap();
        assert!((d.delay_output_frames() - 44.0).abs() < 1e-12 && d.ratio() == 4);
        let (mut pe, mut st, mut blk) = (0.0_f64, 0.0_f64, [0.0; 8]);
        for k in 0..160usize {
            for s in 0..4usize {
                let n = (k * 4 + s) as f64;
                (blk[2 * s], blk[2 * s + 1]) = (
                    det::cos(TAU * 0.1 * n / 4.0),
                    det::cos(TAU * 0.75 * n / 4.0),
                );
            }
            d.preview(&blk).unwrap();
            let (p, q) = (d.pending()[0], d.pending()[1]);
            d.commit();
            if k >= 100 {
                let t = (k * 4 + 3) as f64 / 4.0 - d.delay_output_frames();
                (pe, st) = (pe.max((p - det::cos(TAU * 0.1 * t)).abs()), st.max(q.abs()));
            }
        }
        assert!(pe < 1e-4 && st < 1e-4, "pass={pe} stop={st}");
    }
}
