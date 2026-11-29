//! Authored piecewise-linear signal laws with a closed validity interval.

use core::num::NonZeroUsize;

use fs_exec::Cx;
use fs_exec::solver::snapshot_v2::StateIdentityCharterV2;
use fs_ports::StableId;
use fs_ports::component::{Class, Component, PortSpec, PortTangent, Proposal, Receipt};

use super::{ElementError, finite, positive};

/// A scalar signal map interpolating the authored `(input, output)` knots.
///
/// Both endpoints are included. Inputs outside the table refuse; the law
/// neither clamps nor extrapolates. Its scalar ports are `input` and `output`.
/// At an interior knot the tangent selects the segment to its right, and at
/// the final knot it selects the final segment. This is a generalized
/// derivative at a corner, not a claim of classical differentiability.
///
/// This stateless map has zero physical energy and no per-call allocation.
/// Place a [`super::SampledController`] with unit gain before it to evaluate
/// a sampled input and hold the resulting command between sample events.
#[derive(Debug, Clone)]
pub struct LookupSignal {
    knots: Vec<(f64, f64)>,
    slopes: Vec<f64>,
    ports: [PortSpec; 2],
}

impl LookupSignal {
    /// Admit at least two finite knots with strictly increasing inputs.
    ///
    /// # Errors
    /// Refuses malformed knots or a segment whose width, output difference,
    /// or slope cannot be represented as a finite `f64`.
    pub fn new(knots: Vec<(f64, f64)>) -> Result<Self, ElementError> {
        if knots.len() < 2 {
            return Err(parameter("lookup signal knot count", knots.len() as f64));
        }
        for &(input, output) in &knots {
            finite("lookup signal knot input", input)?;
            finite("lookup signal knot output", output)?;
        }
        let mut slopes = Vec::with_capacity(knots.len() - 1);
        for pair in knots.windows(2) {
            let width = positive("lookup signal segment width", pair[1].0 - pair[0].0)?;
            let difference = finite("lookup signal output difference", pair[1].1 - pair[0].1)?;
            slopes.push(finite("lookup signal slope", difference / width)?);
        }
        Ok(Self {
            knots,
            slopes,
            ports: [
                PortSpec::signal_in(
                    StableId::new("input").expect("static signal name"),
                    NonZeroUsize::MIN,
                ),
                PortSpec::signal_out(
                    StableId::new("output").expect("static signal name"),
                    NonZeroUsize::MIN,
                ),
            ],
        })
    }

    fn segment(&self, dt_s: f64, inputs: &[f64], cx: &Cx<'_>) -> Result<usize, ElementError> {
        cx.checkpoint()?;
        positive("lookup signal timestep [s]", dt_s)?;
        scalar("lookup signal input width", inputs)?;
        let input = finite("lookup signal input", inputs[0])?;
        if input < self.knots[0].0 || input > self.knots[self.knots.len() - 1].0 {
            return Err(parameter(
                "lookup signal input outside authored interval",
                input,
            ));
        }
        Ok((self.knots.partition_point(|&(x, _)| x <= input) - 1).min(self.slopes.len() - 1))
    }

    fn tangent(
        &self,
        dt_s: f64,
        inputs: &[f64],
        seed: &[f64],
        result: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), ElementError> {
        let index = self.segment(dt_s, inputs, cx)?;
        scalar("lookup signal tangent seed width", seed)?;
        scalar("lookup signal tangent result width", result)?;
        let seed = finite("lookup signal tangent seed", seed[0])?;
        let value = finite("lookup signal tangent result", self.slopes[index] * seed)?;
        cx.checkpoint()?;
        result[0] = value;
        Ok(())
    }
}

fn parameter(name: &'static str, value: f64) -> ElementError {
    ElementError::Parameter { name, value }
}

fn scalar(name: &'static str, values: &[f64]) -> Result<(), ElementError> {
    if values.len() == 1 {
        Ok(())
    } else {
        Err(parameter(name, values.len() as f64))
    }
}

impl Component for LookupSignal {
    type State = ();
    type Error = ElementError;

    const STATE_CHARTER: Option<StateIdentityCharterV2> = Some(StateIdentityCharterV2 {
        owner: "fs-system::elements::LookupSignal",
        state_family: "no-state",
        schema_grammar: "(): an authored lookup signal stores nothing",
        codec_grammar: "no words",
        codec_version: 1,
    });

    fn encode_state(&self, (): &(), _words: &mut Vec<u64>) -> bool {
        true
    }

    fn decode_state(&self, words: &[u64]) -> Option<()> {
        words.is_empty().then_some(())
    }

    fn identity_words(&self, words: &mut Vec<u64>) {
        words.push(self.knots.len() as u64);
        for &(input, output) in &self.knots {
            words.extend([input.to_bits(), output.to_bits()]);
        }
    }

    fn ports(&self) -> &[PortSpec] {
        &self.ports
    }

    fn class(&self) -> Class {
        Class::NonSmooth
    }

    fn stored_energy_j(&self, (): &()) -> Result<f64, ElementError> {
        Ok(0.0)
    }

    fn propose(
        &self,
        (): &(),
        dt_s: f64,
        inputs: &[f64],
        _new: &mut (),
        outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<Proposal, ElementError> {
        let index = self.segment(dt_s, inputs, cx)?;
        scalar("lookup signal output width", outputs)?;
        let ((x0, y0), (x1, y1)) = (self.knots[index], self.knots[index + 1]);
        let value = if inputs[0] == x0 {
            y0
        } else if inputs[0] == x1 {
            y1
        } else {
            let fraction = (inputs[0] - x0) / (x1 - x0);
            finite(
                "lookup signal output",
                (1.0 - fraction) * y0 + fraction * y1,
            )?
        };
        cx.checkpoint()?;
        outputs[0] = value;
        Ok(Proposal::Step(Receipt::lossless(0.0, 0.0)))
    }
}

impl PortTangent for LookupSignal {
    fn jvp(
        &self,
        (): &(),
        dt_s: f64,
        inputs: &[f64],
        d_inputs: &[f64],
        d_outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), ElementError> {
        self.tangent(dt_s, inputs, d_inputs, d_outputs, cx)
    }

    fn vjp(
        &self,
        (): &(),
        dt_s: f64,
        inputs: &[f64],
        bar_outputs: &[f64],
        bar_inputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), ElementError> {
        self.tangent(dt_s, inputs, bar_outputs, bar_inputs, cx)
    }
}
