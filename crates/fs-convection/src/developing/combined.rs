//! Mean heat transfer of laminar flow in a smooth rectangular channel that the fluid enters at one
//! speed and one temperature, so that both boundary layers grow from the inlet edge.
//!
//! Source: Y. S. Muzychka and M. M. Yovanovich, Laminar Flow Friction and Heat Transfer in
//! Non-Circular Ducts and Channels, Part II: Thermal Problem (2002), Eqs. (30), (47), (51), (52) and
//! Table 2, for walls at one temperature, the average value and the shape parameter 1/10.
//!
//! The source scales with the square root of the flow area. With `s = Dh/sqrt(A) = 2 sqrt(a)/(1+a)`
//! its length group is `s^2/Gz`, and its Nusselt number times `s` is the one on the hydraulic
//! diameter. Three limits are blended: the flat plate at the inlet edge, the thermal entrance of a
//! developed velocity profile, and developed flow.

use super::{CorrelationId, det};
use crate::{
    Ambition, CorrelationCard, DiscrepancyBasis, ModelCard, SourceProvenance, ValidityDomain,
};

struct Limits {
    scale: f64,
    plate: f64,
    entrance: f64,
    developed: f64,
    blend: f64,
}

fn limits(prandtl: f64, graetz: f64, aspect: f64) -> Limits {
    let pi = core::f64::consts::PI;
    let root = det::sqrt(aspect);
    let scale = 2.0 * root / (1.0 + aspect);
    let length = scale * scale / graetz;
    // Fanning friction factor times Reynolds number, both on the square root of the area.
    let friction = 12.0
        / (root
            * (1.0 + aspect)
            * (1.0 - 192.0 * aspect / det::powi(pi, 5) * det::tanh(pi / (2.0 * aspect))));
    let fluid = 0.564
        / det::pow(
            1.0 + det::pow(1.664 * det::pow(prandtl, 1.0 / 6.0), 4.5),
            2.0 / 9.0,
        );
    Limits {
        scale,
        plate: 2.0 * fluid / det::sqrt(length),
        entrance: 1.5 * 0.409 * det::pow(friction / length, 1.0 / 3.0),
        developed: 3.01 * friction / (8.0 * det::sqrt(pi) * det::pow(aspect, 0.1)),
        blend: 1.65_f64.mul_add(det::pow(prandtl, 1.0 / 3.0), 2.27),
    }
}

impl Limits {
    /// The two limits behind the inlet edge, blended with the source's fifth power.
    fn behind(&self) -> f64 {
        det::pow(
            det::powi(self.entrance, 5) + det::powi(self.developed, 5),
            0.2,
        )
    }
}

pub(crate) fn mean_nusselt(prandtl: f64, graetz: f64, aspect: f64) -> f64 {
    let limits = limits(prandtl, graetz, aspect);
    let sum = det::pow(limits.plate, limits.blend) + det::pow(limits.behind(), limits.blend);
    limits.scale * det::pow(sum, 1.0 / limits.blend)
}

/// `d ln Nu / d ln Re` with Pr, the length and the shape held. The flat plate grows with the square
/// root of Gz, the thermal entrance with its cube root, developed flow not at all.
pub(crate) fn reynolds_elasticity(prandtl: f64, graetz: f64, aspect: f64) -> f64 {
    let limits = limits(prandtl, graetz, aspect);
    let plate = det::pow(limits.plate, limits.blend);
    let behind = det::pow(limits.behind(), limits.blend);
    let entrance = det::powi(limits.entrance, 5);
    let share = entrance / (entrance + det::powi(limits.developed, 5));
    (0.5 * plate + share / 3.0 * behind) / (plate + behind)
}

pub(crate) fn card() -> CorrelationCard {
    let id = CorrelationId::RectangularDuctLaminarCwtCombinedEntry;
    let text = |lines: &[&str]| lines.iter().map(ToString::to_string).collect();
    CorrelationCard {
        id,
        model: ModelCard::new(
            id.name(),
            "1.0.0",
            Ambition::Solid,
            text(&[
                "smooth straight channel of rectangular section, walls at one temperature",
                "the fluid enters at one speed and one temperature; both boundary layers grow from the inlet",
                "Nu is the average over the channel length, on the hydraulic diameter",
                "aspect ratio is minor side over major side",
                "constant properties",
                "the source admits Pr > 0.1 and any length; the other axis limits are implementation admission limits",
                "the 20 percent allowance exceeds the 15 percent the authors state, because the relation is up to 18 percent above Shah and London's Table 52 at aspect ratio 0.5",
            ]),
            ValidityDomain::unconstrained()
                .with("L_over_Dh", 0.05, 1.0e6)
                .with("Pr", 0.1, 1_000.0)
                .with("Re", 1.0, 2_300.0)
                .with("aspect_ratio", 0.01, 1.0),
            text(&[
                "transition or turbulence",
                "a velocity profile already developed at the inlet",
                "walls at different temperatures, or fins much cooler at the tip than at the root",
                "axial conduction, buoyancy, viscous dissipation or strong property variation",
                "rough, wavy or interrupted fins; air that passes beside or above the fins",
            ]),
            0.20,
        ),
        source: SourceProvenance {
            citation: "Y. S. Muzychka and M. M. Yovanovich, Laminar Flow Friction and Heat Transfer in Non-Circular Ducts and Channels, Part II: Thermal Problem, Compact Heat Exchangers: A Festschrift on the 60th Birthday of Ramesh K. Shah, Grenoble, 2002, 131-139, Eqs. (30), (47), (51), (52) and Table 2",
            identifier: "http://www.mhtlab.uwaterloo.ca/pdf_papers/mhtl02-12.pdf",
        },
        discrepancy_basis: DiscrepancyBasis::EngineeringAllowance,
    }
}
