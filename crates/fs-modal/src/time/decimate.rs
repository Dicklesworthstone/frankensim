//! Causal integer-rate observation of synchronized, interleaved channels.
//! The input can be displacement, velocity, pressure or any sampled field.
//! The stream starts from rest and retains the physical observation delay.
//! Filtering a force before the mechanical solve would change the dynamics.
//! Blackman-Harris windowed sinc; composite ratios use a minimum-work cascade
//! of sparse half-bands and short polyphase stages. The final stage owns the
//! narrow output transition; intermediate stages reject only their foldover.
//! Passband is 0..0.45 of OUTPUT rate. For half-bands, rejection is specified
//! at 0.55 output rate and above (foldover into the retained passband), not
//! in the transition around Nyquist. No future samples or delay compensation.
//! The optional differentiator can observe velocity as acceleration. Its
//! derivative is convolved with the final rate-conversion kernel while cold,
//! not evaluated as a lossy two-sample difference before anti-alias filtering.
use fs_math::det;
use std::f64::consts::PI;

#[derive(Clone, Debug)]
struct Stage {
    ratio: usize,
    channels: usize,
    half: usize,
    center: f64,
    pairs: Vec<(usize, f64)>,
    history: Vec<f64>,
    head: usize,
    antisymmetric: bool,
}
impl Stage {
    fn new(ratio: usize, channels: usize, half: usize, halfband: bool) -> Self {
        let cutoff = if halfband { 0.25 } else { 0.475 / ratio as f64 };
        let coefficient = |offset: usize| {
            let x = offset as f64;
            let phase = PI * x / half as f64;
            let window = 0.35875
                + 0.48829 * det::cos(phase)
                + 0.14128 * det::cos(2.0 * phase)
                + 0.01168 * det::cos(3.0 * phase);
            let sinc = if offset == 0 {
                2.0 * cutoff
            } else if halfband && offset % 2 == 0 {
                0.0
            } else {
                det::sin(2.0 * PI * cutoff * x) / (PI * x)
            };
            sinc * window
        };
        let norm = coefficient(0) + 2.0 * (1..=half).map(coefficient).sum::<f64>();
        let center = coefficient(0) / norm;
        let pairs = (0..half)
            .filter_map(|lag| {
                let value = coefficient(half - lag) / norm;
                (value != 0.0).then_some((lag, value))
            })
            .collect();
        Self {
            ratio,
            channels,
            half,
            center,
            pairs,
            history: vec![0.0; 2 * half * channels],
            head: 0,
            antisymmetric: false,
        }
    }

    /// Cold convolution with a bandlimited derivative at THIS stage's input
    /// clock. sinc'(k)=(-1)^k/k for nonzero integer k. Exact antisymmetry
    /// annihilates DC; the first moment gives SI gain for a velocity ramp.
    /// Removing the window's tiny endpoint pedestal makes it continuous at
    /// its finite support. This is differentiation, not acoustic EQ.
    fn differentiate(&mut self, half: usize, input_rate: f64) {
        let mut original = vec![0.0; 2 * self.half + 1];
        original[self.half] = self.center;
        for &(lag, weight) in &self.pairs {
            original[lag] = weight;
            original[2 * self.half - lag] = weight;
        }
        let mut derivative = vec![0.0; 2 * half + 1];
        let mut moment = 0.0;
        for offset in 1..half {
            let x = offset as f64;
            let phase = PI * x / half as f64;
            let window = 0.35875
                + 0.48829 * det::cos(phase)
                + 0.14128 * det::cos(2.0 * phase)
                + 0.01168 * det::cos(3.0 * phase)
                - (0.35875 - 0.48829 + 0.14128 - 0.01168);
            let weight = if offset % 2 == 0 {
                -window / x
            } else {
                window / x
            };
            derivative[half - offset] = weight;
            derivative[half + offset] = -weight;
            moment += 2.0 * x * weight;
        }
        for value in &mut derivative {
            *value *= input_rate / moment;
        }
        let next_half = self.half + half;
        let mut convolution = vec![0.0; 2 * next_half + 1];
        for (i, a) in original.iter().enumerate() {
            for (j, b) in derivative.iter().enumerate() {
                convolution[i + j] += a * b;
            }
        }
        self.half = next_half;
        self.center = 0.0;
        // Paired evaluation cancels a constant velocity exactly, rather than
        // subtracting large nearly equal weighted sums at microphone scale.
        self.pairs = (0..next_half)
            .filter_map(|lag| {
                let weight = 0.5 * (convolution[lag] - convolution[2 * next_half - lag]);
                (weight != 0.0).then_some((lag, weight))
            })
            .collect();
        self.history = vec![0.0; 2 * next_half * self.channels];
        self.head = 0;
        self.antisymmetric = true;
    }

    // Negative indices address committed history; nonnegative ones address
    // this candidate input block. Preview never writes the delay line.
    // Callers reach back 1..=2*half frames and head < 2*half, so one
    // conditional wrap replaces the integer division (two per tap pair).
    fn history_frame(&self, back: usize) -> usize {
        if self.head >= back {
            self.head - back
        } else {
            self.head + 2 * self.half - back
        }
    }
    fn frame<'a>(&'a self, input: &'a [f64], index: isize) -> &'a [f64] {
        let (data, frame) = if index >= 0 {
            (input, index as usize)
        } else {
            (&self.history[..], self.history_frame(index.unsigned_abs()))
        };
        &data[frame * self.channels..(frame + 1) * self.channels]
    }
    fn preview(&self, input: &[f64], output: &mut [f64]) {
        if self.channels == 1 {
            self.preview_one(input, output);
            return;
        }
        for (frame, out) in output.chunks_exact_mut(self.channels).enumerate() {
            let end = ((frame + 1) * self.ratio - 1) as isize;
            let center = self.frame(input, end - self.half as isize);
            for (value, x) in out.iter_mut().zip(center) {
                *value = self.center * x;
            }
            if self.antisymmetric {
                for &(lag, weight) in &self.pairs {
                    let a = self.frame(input, end - lag as isize);
                    let b = self.frame(input, end - (2 * self.half - lag) as isize);
                    for ((value, a), b) in out.iter_mut().zip(a).zip(b) {
                        *value += weight * (a - b);
                    }
                }
            } else {
                for &(lag, weight) in &self.pairs {
                    let a = self.frame(input, end - lag as isize);
                    let b = self.frame(input, end - (2 * self.half - lag) as isize);
                    for ((value, a), b) in out.iter_mut().zip(a).zip(b) {
                        *value += weight * (a + b);
                    }
                }
            }
        }
    }
    /// One channel (a summed-pressure derivative): the terms of `preview` in
    /// the same order, read as scalars instead of one-element slices, which
    /// cost more than the arithmetic. Bit-identical.
    fn preview_one(&self, input: &[f64], output: &mut [f64]) {
        let at = |index: isize| {
            if index >= 0 {
                input[index as usize]
            } else {
                self.history[self.history_frame(index.unsigned_abs())]
            }
        };
        for (frame, out) in output.iter_mut().enumerate() {
            let end = ((frame + 1) * self.ratio - 1) as isize;
            let mut value = self.center * at(end - self.half as isize);
            if self.antisymmetric {
                for &(lag, weight) in &self.pairs {
                    value += weight
                        * (at(end - lag as isize) - at(end - (2 * self.half - lag) as isize));
                }
            } else {
                for &(lag, weight) in &self.pairs {
                    value += weight
                        * (at(end - lag as isize) + at(end - (2 * self.half - lag) as isize));
                }
            }
            *out = value;
        }
    }
    fn commit(&mut self, input: &[f64]) {
        for frame in input.chunks_exact(self.channels) {
            let offset = self.head * self.channels;
            self.history[offset..offset + self.channels].copy_from_slice(frame);
            self.head = (self.head + 1) % (2 * self.half);
        }
    }
}

/// One output frame per block of `ratio` interleaved input frames. All
/// buffers are prepared once. Preview and commit let an observer reject a
/// candidate measurement without advancing the filter's history.
#[derive(Clone, Debug)]
pub struct Decimator {
    stages: Vec<Stage>,
    buffers: Vec<Vec<f64>>,
    pending: bool,
    ratio: usize,
    channels: usize,
    delay: f64,
    maximum_input_abs: f64,
}
impl Decimator {
    fn maximum_input_abs(stages: &[Stage]) -> f64 {
        if stages.is_empty() {
            return f64::MAX;
        }
        let gain = stages
            .iter()
            .map(|stage| {
                let paired_gain: f64 = stage
                    .pairs
                    .iter()
                    .map(|(_, weight)| 2.0 * weight.abs())
                    .sum();
                (stage.center.abs() + paired_gain).max(1.0)
            })
            .product::<f64>();
        // Bound every intermediate history and every future accumulated sum.
        // The factor of four also leaves room for paired a±b and rounding.
        (f64::MAX / 4.0) / gain
    }

    /// Prepare a unity-gain low-pass cascade. Ratio one is a direct copy.
    ///
    /// # Errors
    /// Requires an integer ratio in 1..=16 and 1..=128 channels.
    pub fn new(ratio: usize, channels: usize) -> Result<Self, &'static str> {
        if !(1..=16).contains(&ratio) || !(1..=128).contains(&channels) {
            return Err("decimator needs 1..16 mechanics frames and 1..128 channels");
        }
        // Minimize paired convolution work over every integer factorization.
        // The search is cold, bounded by the supported ratio, and independent
        // of signal/channel count. A nonfinal stage sees at least twice the
        // audio clock: half=8*factor keeps its passband and first folded image
        // outside the four-term window's main lobe. Only the final stage needs
        // half=80*factor (or 80 for a sparse half-band) at the audio edge.
        let mut work = [0; 17];
        let mut factors = [0; 17];
        for rate in 2..=ratio {
            work[rate] = if rate == 2 { 41 } else { 80 * rate + 1 };
            factors[rate] = rate;
            for factor in 2..rate {
                if rate % factor != 0 {
                    continue;
                }
                let tail = rate / factor;
                let stage_work = if factor == 2 { 9 } else { 8 * factor + 1 };
                let candidate = tail * stage_work + work[tail];
                if candidate < work[rate] {
                    work[rate] = candidate;
                    factors[rate] = factor;
                }
            }
        }
        let mut stages = Vec::new();
        let mut buffers = vec![vec![0.0; ratio * channels]];
        let mut remaining = ratio;
        let mut delay = 0.0;
        while remaining > 1 {
            let factor = factors[remaining];
            let halfband = factor == 2;
            let half = match (halfband, factor == remaining) {
                (true, true) => 80,
                (true, false) => 16,
                (false, true) => 80 * factor,
                (false, false) => 8 * factor,
            };
            delay += half as f64 / remaining as f64;
            stages.push(Stage::new(factor, channels, half, halfband));
            remaining /= factor;
            buffers.push(vec![0.0; remaining * channels]);
        }
        let maximum_input_abs = Self::maximum_input_abs(&stages);
        Ok(Self {
            stages,
            buffers,
            pending: false,
            ratio,
            channels,
            delay,
            maximum_input_abs,
        })
    }

    /// Observe the time derivative of the supplied samples, in units/second.
    /// `output_rate_hz` names the OUTPUT clock; input frames still arrive at
    /// `ratio * output_rate_hz`. Geometry and physical amplitude are untouched.
    ///
    /// Only the last stage is differentiated, preserving upstream sparse
    /// half-bands and avoiding a separate high-rate FIR per input channel.
    /// Extra latency is 48 output frames at ratio one, otherwise 16 divided
    /// by the final stage's ratio. It is included in `delay_output_frames`.
    /// The legacy `new` constructor remains an undifferentiated observer.
    ///
    /// # Errors
    /// Invalid counts, zero clock or an unrepresentable mechanical clock.
    pub fn new_differentiating(
        ratio: usize,
        channels: usize,
        output_rate_hz: u32,
    ) -> Result<Self, &'static str> {
        let mut result = Self::new(ratio, channels)?;
        if output_rate_hz == 0 || output_rate_hz.checked_mul(ratio as u32).is_none() {
            return Err("differentiating decimator needs a positive representable sample clock");
        }
        if result.stages.is_empty() {
            // Identity before differentiation; never exposed as a zero-history
            // runnable stage. The differentiator prepares its entire support.
            result.stages.push(Stage {
                ratio: 1,
                channels,
                half: 0,
                center: 1.0,
                pairs: Vec::new(),
                history: Vec::new(),
                head: 0,
                antisymmetric: false,
            });
            result.buffers.push(vec![0.0; channels]);
        }
        let stage = result.stages.last_mut().expect("derivative stage prepared");
        let half = if stage.ratio == 1 { 48 } else { 16 };
        stage.differentiate(half, f64::from(output_rate_hz) * stage.ratio as f64);
        result.delay += half as f64 / stage.ratio as f64;
        result.maximum_input_abs = Self::maximum_input_abs(&result.stages);
        Ok(result)
    }

    /// Number of input frames required for one output frame.
    #[must_use]
    pub const fn input_frames(&self) -> usize {
        self.ratio
    }
    /// Linear-phase group delay in output frames.
    #[must_use]
    pub const fn delay_output_frames(&self) -> f64 {
        self.delay
    }
    /// Number of coefficient products across all stages and channels.
    #[must_use]
    pub fn multiplies_per_output_frame(&self) -> usize {
        self.stages
            .iter()
            .zip(&self.buffers[1..])
            .map(|(s, out)| (s.pairs.len() + 1) * out.len())
            .sum()
    }
    /// Replace any uncommitted candidate without advancing time.
    ///
    /// # Errors
    /// An incomplete, nonfinite or unrepresentable block invalidates
    /// the candidate. The committed delay lines remain unchanged.
    pub fn preview(&mut self, input: &[f64]) -> Result<&[f64], &'static str> {
        self.pending = false;
        if input.len() != self.ratio * self.channels {
            return Err("decimator input must contain every finite mechanics frame");
        }
        self.buffers[0].copy_from_slice(input);
        self.filter_input()
    }

    /// Observe interval-average rates from a prior frame and interleaved
    /// endpoints. `input_hz` is the clock of the endpoints before filtering.
    /// The first difference uses the last accepted frame of the preceding
    /// block. Keep that frame until the entire observation is accepted.
    ///
    /// Use [`Self::new`] for a single derivative. Backward differences are
    /// centred half an input interval before their endpoints.
    ///
    /// # Errors
    /// Incomplete frames, invalid clocks and unrepresentable rates invalidate
    /// the candidate without advancing any delay line.
    pub fn preview_interval_rates(
        &mut self,
        previous: &[f64],
        endpoints: &[f64],
        input_hz: f64,
    ) -> Result<&[f64], &'static str> {
        self.pending = false;
        let input = &mut self.buffers[0];
        if previous.len() != self.channels || endpoints.len() != input.len() {
            return Err("rate observation needs one preceding frame and every input frame");
        }
        if !input_hz.is_finite() || input_hz <= 0.0 {
            return Err("rate observation needs a positive finite input clock");
        }
        // Prepending one frame aligns each channel with its own predecessor.
        let starts = previous.iter().chain(endpoints);
        for ((dst, end), start) in input.iter_mut().zip(endpoints).zip(starts) {
            *dst = (end - start) * input_hz;
        }
        self.filter_input()
    }

    fn filter_input(&mut self) -> Result<&[f64], &'static str> {
        let admitted = -self.maximum_input_abs..=self.maximum_input_abs;
        if let Some(value) = self.buffers[0]
            .iter()
            .find(|value| !admitted.contains(*value))
        {
            return Err(if value.is_finite() {
                "decimator input would exceed the finite history bound"
            } else {
                "decimator input must contain every finite mechanics frame"
            });
        }
        for (i, stage) in self.stages.iter().enumerate() {
            let (before, after) = self.buffers.split_at_mut(i + 1);
            stage.preview(&before[i], &mut after[0]);
            if after[0].iter().any(|v| !v.is_finite()) {
                return Err("decimator output overflow");
            }
        }
        self.pending = true;
        Ok(self.buffers.last().expect("input buffer always present"))
    }
    /// The latest successful preview, until commit or another trial.
    #[must_use]
    pub fn candidate(&self) -> Option<&[f64]> {
        self.pending
            .then(|| self.buffers[self.stages.len()].as_slice())
    }

    /// Read a prepared frame during a shared receiver transaction.
    ///
    /// # Panics
    /// Requires a successful, uncommitted preview. Use [Self::candidate]
    /// when the calling code does not already know that a frame is ready.
    #[must_use]
    pub fn pending_output(&self) -> &[f64] {
        self.candidate()
            .expect("pending output requires a successful preview")
    }
    /// Retained floating-point filter/history values, excluding object metadata.
    #[must_use]
    pub fn retained_values(&self) -> usize {
        self.buffers.iter().map(Vec::len).sum::<usize>()
            + self
                .stages
                .iter()
                .map(|stage| stage.history.len() + stage.pairs.len())
                .sum::<usize>()
    }
    /// Advance every stage exactly once.
    ///
    /// # Panics
    /// Requires a successful, uncommitted preview.
    pub fn commit(&mut self) {
        assert!(self.pending, "commit requires a successful preview");
        for (stage, input) in self.stages.iter_mut().zip(&self.buffers) {
            stage.commit(input);
        }
        self.pending = false;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// G1/G4. Independent charge ramps at two terminals give signed currents.
    /// Abandoned blocks must leave the preceding endpoint and filter phase intact.
    #[test]
    fn interval_rates_preserve_charge_current_and_retry_phase() {
        for ratio in 1..=16 {
            let mut sensor = Decimator::new(ratio, 2).unwrap();
            let mut reference = sensor.clone();
            let buffers: Vec<_> = sensor.buffers.iter().map(Vec::as_ptr).collect();
            let mut charge = [0.25, -0.5];
            let mut endpoints = vec![0.0; ratio * 2];
            let mut currents = endpoints.clone();
            for block in 0..240 {
                let mut next = charge;
                for i in 0..ratio {
                    let amps = [((block + i) % 7) as f64 - 3.0, -2.0];
                    for j in 0..2 {
                        next[j] += amps[j] / 1024.0;
                        endpoints[2 * i + j] = next[j];
                        currents[2 * i + j] = amps[j];
                    }
                }
                sensor
                    .preview_interval_rates(&charge, &endpoints, 512.0)
                    .unwrap();
                assert!(
                    sensor
                        .preview_interval_rates(&charge, &endpoints, f64::NAN)
                        .is_err()
                );
                assert!(sensor.candidate().is_none());
                assert_eq!(
                    sensor
                        .preview_interval_rates(&charge, &endpoints, 1024.0)
                        .unwrap(),
                    reference.preview(&currents).unwrap()
                );
                sensor.commit();
                reference.commit();
                charge = next;
            }
            assert!(
                sensor
                    .preview_interval_rates(&charge[..1], &endpoints, 1024.)
                    .is_err()
            );
            assert!(
                sensor
                    .preview_interval_rates(&charge, &endpoints[1..], 1024.)
                    .is_err()
            );
            endpoints[0] = f64::MAX;
            assert!(
                sensor
                    .preview_interval_rates(&charge, &endpoints, 1024.)
                    .is_err()
            );
            assert!(sensor.candidate().is_none());
            assert_eq!(
                buffers,
                sensor.buffers.iter().map(Vec::as_ptr).collect::<Vec<_>>()
            );
        }
    }
    fn full_taps(s: &Stage) -> Vec<f64> {
        let mut h = vec![0.0; 2 * s.half + 1];
        h[s.half] = s.center;
        for &(i, w) in &s.pairs {
            h[i] = w;
            h[2 * s.half - i] = if s.antisymmetric { -w } else { w };
        }
        h
    }
    #[test]
    fn staged_stream_matches_independent_full_convolution_at_every_ratio() {
        for ratio in 1..=16 {
            let channels = 3;
            let input: Vec<f64> = (0..ratio * channels * 200)
                .map(|i| (i as f64 * 0.137).sin())
                .collect();
            let mut d = Decimator::new(ratio, channels).unwrap();
            let mut reference = input.clone();
            for stage in &d.stages {
                let h = full_taps(stage);
                let mut next = Vec::new();
                for end in (stage.ratio - 1..reference.len() / channels).step_by(stage.ratio) {
                    for c in 0..channels {
                        next.push(
                            h.iter()
                                .take(end + 1)
                                .enumerate()
                                .map(|(lag, w)| w * reference[(end - lag) * channels + c])
                                .sum::<f64>(),
                        );
                    }
                }
                reference = next;
            }
            for (frame, x) in input.chunks_exact(ratio * channels).enumerate() {
                let out = d.preview(x).unwrap();
                for (a, b) in out
                    .iter()
                    .zip(&reference[frame * channels..(frame + 1) * channels])
                {
                    assert!((a - b).abs() < 2e-14, "ratio {ratio}: {a} vs {b}");
                }
                d.commit();
            }
        }
    }
    #[test]
    fn one_channel_preview_matches_the_multichannel_path_bit_for_bit() {
        for ratio in 1..=16 {
            for differentiating in [false, true] {
                let make = |channels| {
                    if differentiating {
                        Decimator::new_differentiating(ratio, channels, 48_000)
                    } else {
                        Decimator::new(ratio, channels)
                    }
                };
                let (mut one, mut two) = (make(1).unwrap(), make(2).unwrap());
                for frame in 0..400 {
                    let x: Vec<f64> = (0..ratio)
                        .map(|s| ((frame * ratio + s) as f64 * 0.137).sin())
                        .collect();
                    let pair: Vec<f64> = x.iter().flat_map(|&v| [v, -v]).collect();
                    let (a, b) = (one.preview(&x).unwrap()[0], two.preview(&pair).unwrap()[0]);
                    assert_eq!(
                        a.to_bits(),
                        b.to_bits(),
                        "ratio {ratio}, differentiating {differentiating}, frame {frame}"
                    );
                    one.commit();
                    two.commit();
                }
            }
        }
    }
    #[test]
    fn rejection_and_uncommitted_preview_do_not_advance_the_filter() {
        let mut a = Decimator::new(4, 2).unwrap();
        let mut b = Decimator::new(4, 2).unwrap();
        let pointers: Vec<_> = a.buffers.iter().map(|v| v.as_ptr()).collect();
        for i in 0..400 {
            a.preview(&[999.0; 8]).unwrap(); // abandoned candidate
            assert!(a.preview(&[f64::NAN; 8]).is_err());
            assert!(a.preview(&[0.0; 7]).is_err());
            let x = [i as f64 * 0.01; 8];
            assert_eq!(a.preview(&x).unwrap(), b.preview(&x).unwrap());
            a.commit();
            b.commit();
        }
        assert_eq!(
            pointers,
            a.buffers.iter().map(|v| v.as_ptr()).collect::<Vec<_>>()
        );
    }
    #[test]
    fn finite_extreme_input_cannot_poison_a_later_output() {
        let mut bypass = Decimator::new(1, 1).unwrap();
        assert_eq!(bypass.preview(&[f64::MAX]).unwrap(), &[f64::MAX]);
        for ratio in [1, 3, 6] {
            let mut filter = Decimator::new_differentiating(ratio, 1, 48_000).unwrap();
            let mut reference = filter.clone();
            let mut extreme = vec![0.0; ratio];
            extreme[0] = f64::MAX;
            assert_eq!(
                filter.preview(&extreme),
                Err("decimator input would exceed the finite history bound")
            );
            let zeros = vec![0.0; ratio];
            for _ in 0..256 {
                assert_eq!(
                    filter.preview(&zeros).unwrap(),
                    reference.preview(&zeros).unwrap()
                );
                filter.commit();
                reference.commit();
            }
        }
    }
    #[test]
    fn unity_gain_delay_and_bypass_are_explicit() {
        for (ratio, delay) in [
            (1, 0.0),
            (2, 40.0),
            (4, 44.0),
            (8, 46.0),
            (16, 47.0),
            (3, 80.0),
            (6, 44.0),
            (9, 80.0 + 8.0 / 3.0),
            (10, 44.0),
            (12, 44.0),
            (14, 44.0),
            (15, 80.0 + 8.0 / 3.0),
        ] {
            let mut d = Decimator::new(ratio, 1).unwrap();
            assert_eq!(d.delay_output_frames(), delay);
            for frame in 0..400 {
                let y = d.preview(&vec![1.0; ratio]).unwrap()[0];
                d.commit();
                if frame > 170 {
                    assert!((y - 1.0).abs() < 1e-12);
                }
            }
        }
        assert!(Decimator::new(0, 1).is_err());
        assert!(Decimator::new(4, 129).is_err());
    }
    #[test]
    fn composite_rates_reduce_work_without_rescaling_multichannel_observations() {
        // A direct ratio-r kernel costs (80*r+1) paired multiplies. Keep a
        // real work bound: the savings make higher mechanics clocks usable
        // when nonlinear contact/wind harmonics require extra resolution.
        for (ratio, maximum) in [
            (6, 91),
            (9, 316),
            (10, 123),
            (12, 139),
            (14, 155),
            (15, 364),
        ] {
            for channels in [1, 3, 128] {
                let d = Decimator::new(ratio, channels).unwrap();
                let old_work = (80 * ratio + 1) * channels;
                let work = d.multiplies_per_output_frame();
                assert!(work <= maximum * channels, "ratio {ratio}: {work}");
                assert!(
                    work * 5 < old_work * 3,
                    "ratio {ratio}: {work} vs {old_work}"
                );
                assert_eq!(d.input_frames(), ratio);
                let differentiated =
                    Decimator::new_differentiating(ratio, channels, 48_000).unwrap();
                // Differentiation remains at the final clock; it must not
                // erase the savings by filtering every mechanics sample.
                let derivative_work = if ratio % 2 == 0 { 56 } else { 16 };
                assert!(
                    differentiated.multiplies_per_output_frame()
                        <= (maximum + derivative_work) * channels
                );
            }
        }
    }

    #[test]
    fn composite_rate_stream_preserves_harmonic_phase_and_rejects_foldover() {
        let audio_rate = 48_000.0;
        for ratio in [6, 9, 10, 12, 14, 15] {
            for differentiating in [false, true] {
                let mut d = if differentiating {
                    Decimator::new_differentiating(ratio, 1, audio_rate as u32).unwrap()
                } else {
                    Decimator::new(ratio, 1).unwrap()
                };
                let delay = d.delay_output_frames();
                let mut block = vec![0.0; ratio];
                for frame in 0..1024 {
                    for (sub, value) in block.iter_mut().enumerate() {
                        let t = (frame * ratio + sub) as f64 / ratio as f64;
                        // Coherent low/high harmonics plus two unresolved
                        // harmonics whose aliases would enter the audio band.
                        *value = (2.0 * PI * 0.03125 * t).sin()
                            + 0.25 * (2.0 * PI * 0.375 * t).cos()
                            + 0.25 * (2.0 * PI * 1.125 * t).sin()
                            + 0.125 * (2.0 * PI * (0.5 * ratio as f64 - 0.125) * t).cos();
                    }
                    let observed = d.preview(&block).unwrap()[0];
                    d.commit();
                    if frame < 220 {
                        continue;
                    } // finite causal startup
                    let t = (frame + 1) as f64 - 1.0 / ratio as f64 - delay;
                    let low = 2.0 * PI * 0.03125 * t;
                    let high = 2.0 * PI * 0.375 * t;
                    let (observed, expected) = if differentiating {
                        (
                            observed / audio_rate,
                            2.0 * PI * 0.03125 * low.cos() - 0.25 * 2.0 * PI * 0.375 * high.sin(),
                        )
                    } else {
                        (observed, low.sin() + 0.25 * high.cos())
                    };
                    assert!(
                        (observed - expected).abs() < 0.0001,
                        "ratio {ratio}, derivative {differentiating}, frame {frame}: {observed} vs {expected}"
                    );
                }
            }
        }
    }

    #[test]
    fn filter_rejects_foldover_into_the_retained_audio_band() {
        for ratio in 2..=16 {
            let d = Decimator::new(ratio, 1).unwrap();
            let mut ripple = 0.0_f64;
            let mut alias = 0.0_f64;
            for index in 0..=4096 {
                let frequency = ratio as f64 * 0.5 * index as f64 / 4096.0;
                let mut rate = ratio as f64;
                let mut gain = 1.0;
                for stage in &d.stages {
                    let angle = 2.0 * PI * frequency / rate;
                    let response = stage.center
                        + 2.0
                            * stage
                                .pairs
                                .iter()
                                .map(|(lag, w)| w * ((stage.half - lag) as f64 * angle).cos())
                                .sum::<f64>();
                    gain *= response.abs();
                    rate /= stage.ratio as f64;
                }
                if frequency <= 0.45 {
                    ripple = ripple.max((gain - 1.0).abs());
                }
                if frequency >= 0.55 && (frequency - frequency.round()).abs() <= 0.45 {
                    alias = alias.max(gain);
                }
            }
            assert!(ripple < 0.0001, "ratio {ratio}, ripple {ripple}");
            assert!(alias < 0.00001, "ratio {ratio}, foldover {alias}");
        }
    }

    #[test]
    fn differentiating_stream_matches_full_convolution_without_advancing_rejected_trials() {
        for ratio in 1..=16 {
            let channels = 2;
            let input: Vec<f64> = (0..ratio * channels * 240)
                .map(|i| (i as f64 * 0.137).sin())
                .collect();
            let mut d = Decimator::new_differentiating(ratio, channels, 48_000).unwrap();
            let buffers: Vec<_> = d.buffers.iter().map(|v| v.as_ptr()).collect();
            let histories: Vec<_> = d.stages.iter().map(|s| s.history.as_ptr()).collect();
            let mut reference = input.clone();
            for stage in &d.stages {
                let h = full_taps(stage);
                let mut next = Vec::new();
                for end in (stage.ratio - 1..reference.len() / channels).step_by(stage.ratio) {
                    for c in 0..channels {
                        next.push(
                            h.iter()
                                .take(end + 1)
                                .enumerate()
                                .map(|(lag, w)| w * reference[(end - lag) * channels + c])
                                .sum::<f64>(),
                        );
                    }
                }
                reference = next;
            }
            for (frame, x) in input.chunks_exact(ratio * channels).enumerate() {
                d.preview(&vec![999.0; ratio * channels]).unwrap();
                assert!(d.preview(&vec![f64::NAN; ratio * channels]).is_err());
                assert!(d.preview(&x[..x.len() - 1]).is_err());
                let out = d.preview(x).unwrap();
                for (a, b) in out
                    .iter()
                    .zip(&reference[frame * channels..(frame + 1) * channels])
                {
                    assert!((a - b).abs() < 2e-9, "ratio {ratio}: {a} vs {b}");
                }
                d.commit();
            }
            assert_eq!(
                buffers,
                d.buffers.iter().map(|v| v.as_ptr()).collect::<Vec<_>>()
            );
            assert_eq!(
                histories,
                d.stages
                    .iter()
                    .map(|s| s.history.as_ptr())
                    .collect::<Vec<_>>()
            );
        }
    }

    #[test]
    fn differentiating_gain_is_per_second_and_its_delay_is_explicit() {
        for ratio in 1..=16 {
            for rate in [8_000, 48_000, 192_000] {
                let mut d = Decimator::new_differentiating(ratio, 2, rate).unwrap();
                let base = Decimator::new(ratio, 2).unwrap().delay_output_frames();
                let factor = if ratio % 2 == 0 {
                    2
                } else if ratio == 9 || ratio == 15 {
                    3
                } else {
                    ratio
                };
                let extra = if ratio == 1 {
                    48.0
                } else {
                    16.0 / factor as f64
                };
                assert_eq!(d.delay_output_frames(), base + extra);
                for frame in 0..240 {
                    let mut input = Vec::new();
                    for sub in 0..ratio {
                        let t = (frame * ratio + sub) as f64 / (rate as f64 * ratio as f64);
                        input.extend([0.75 * t, 1.0]);
                    }
                    let out = d.preview(&input).unwrap();
                    if frame > 210 {
                        assert!(
                            (out[0] - 0.75).abs() < 1e-9,
                            "ratio {ratio}, rate {rate}: {}",
                            out[0]
                        );
                        assert_eq!(out[1], 0.0);
                    }
                    d.commit();
                }
            }
        }
        assert!(Decimator::new_differentiating(1, 1, 0).is_err());
        assert!(Decimator::new_differentiating(2, 1, u32::MAX).is_err());
        assert!(Decimator::new_differentiating(17, 1, 48_000).is_err());
    }

    #[test]
    fn differentiating_passband_and_foldover_keep_the_physical_derivative_gain() {
        for ratio in 1..=16 {
            let d = Decimator::new_differentiating(ratio, 1, 48_000).unwrap();
            let response = |frequency: f64| {
                let mut rate = ratio as f64;
                let mut gain = 1.0;
                for stage in &d.stages {
                    let angle = 2.0 * PI * frequency / rate;
                    let value = if stage.antisymmetric {
                        2.0 * stage
                            .pairs
                            .iter()
                            .map(|(lag, w)| w * ((stage.half - lag) as f64 * angle).sin())
                            .sum::<f64>()
                    } else {
                        stage.center
                            + 2.0
                                * stage
                                    .pairs
                                    .iter()
                                    .map(|(lag, w)| w * ((stage.half - lag) as f64 * angle).cos())
                                    .sum::<f64>()
                    };
                    gain *= value;
                    rate /= stage.ratio as f64;
                }
                gain / (2.0 * PI * frequency * 48_000.0)
            };
            for i in 1..=512 {
                let f = 0.45 * i as f64 / 512.0;
                assert!((response(f) - 1.0).abs() < 0.0002, "ratio {ratio}, f {f}");
            }
            for i in 1..=1024 {
                let f = 0.5 * ratio as f64 * i as f64 / 1024.0;
                if f >= 0.55 && (f - f.round()).abs() <= 0.45 {
                    assert!(response(f).abs() < 0.00002, "ratio {ratio}, alias {f}");
                }
            }
        }
    }
}
