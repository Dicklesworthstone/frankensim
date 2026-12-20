//! Wiring for the historical unison, duplex and pedal cross-checks.
//! Changing pedal positions changes contact connectivity and resistance.
//! The modal span solver and the impact law have no keyboard topology.

use super::{HammerLaw, ImpactBank, Span, SpanModes, Striker, WoolFelt};

#[path = "../../../../data/instruments/descriptions/piano/impact_reference.rs"]
pub(super) mod inputs;

/// Coupling states of the reference assembly.
#[derive(Debug, Clone, Copy)]
pub struct PedalState {
    /// Lift every damper.
    pub sustain: bool,
    /// Strike the first two spans instead of all three.
    pub una_corda: bool,
}

impl ImpactBank {
    /// Assemble the reference unison, passive afterlength and support.
    ///
    /// # Errors
    /// Returns the modal or material admission error.
    pub fn new(
        base: SpanModes,
        unison_detune_cents: f64,
        law: HammerLaw,
        pedals: PedalState,
        bridge_coupling: f64,
    ) -> Result<Self, String> {
        Self::new_with_board(
            base,
            unison_detune_cents,
            law,
            pedals,
            bridge_coupling,
            inputs::SUPPORT,
        )
    }

    /// The same fixture with explicit (frequency in Hz, damping ratio, shape)
    /// support modes, including the orthotropic plate cross-check.
    ///
    /// # Errors
    /// Returns the modal or material admission error.
    pub fn new_with_board(
        base: SpanModes,
        unison_detune_cents: f64,
        law: HammerLaw,
        pedals: PedalState,
        bridge_coupling: f64,
        board_modes: &[(f64, f64, f64)],
    ) -> Result<Self, String> {
        let mut spans = Vec::new();
        for (i, detune) in [-unison_detune_cents, 0.0, unison_detune_cents]
            .into_iter()
            .enumerate()
        {
            spans.push(Span {
                modes: SpanModes {
                    detune_cents: detune,
                    ..base
                },
                modal_mass_kg: inputs::MODAL_MASS_KG,
                contact: (i < 2 || !pedals.una_corda).then_some(inputs::CONTACT_FRACTION),
                support_coupling: bridge_coupling,
                drag_per_s: if pedals.sustain {
                    0.0
                } else {
                    inputs::DRAG_PER_S
                },
            });
        }
        spans.push(Span {
            modes: SpanModes {
                f0_hz: base.f0_hz * inputs::DUPLEX_FREQUENCY_RATIO,
                b_inharmonicity: base.b_inharmonicity * inputs::DUPLEX_STIFFNESS_RATIO,
                detune_cents: 0.0,
                n_modes: inputs::DUPLEX_MODES,
                damping_ratio: base.damping_ratio * inputs::DUPLEX_DAMPING_RATIO,
            },
            modal_mass_kg: inputs::MODAL_MASS_KG,
            contact: None,
            support_coupling: bridge_coupling,
            drag_per_s: 0.0,
        });
        let [f_ref, eps_ref, p, q, crush_fraction, eps_densify] = inputs::FELT;
        let felt = WoolFelt::new(f_ref, eps_ref, p, q, crush_fraction, eps_densify)
            .map_err(|e| format!("felt admits: {e:?}"))?;
        Self::assemble(
            inputs::RATE,
            &spans,
            board_modes,
            inputs::STRIKER,
            felt,
            law,
        )
    }

    /// Reference fixture's middle unison string, or the sole wire.
    #[must_use]
    pub fn middle_string_modal_energies(&self) -> Vec<f64> {
        self.modal_energies(usize::from(self.strings.len() > 1))
            .unwrap_or_default()
    }
}
