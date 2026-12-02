//! Coupling-layer view of the fs-phs Bernoulli valve.
//!
//! The constitutive law lives in [`fs_phs::bernoulli_volume_flow`] and
//! [`fs_phs::quasistatic_aperture_opening`]. This type is only the
//! geometry + closing-pressure data a coupling step carries.

/// Finite pressure phrases on existing coupled valve/tube systems.
#[cfg(feature = "resolved-spatial")]
pub mod performance;

/// Geometry-derived passive radiation loads for characteristic outlets.
pub mod radiation;

/// Geometry/material-derived plate modes driving the same nonlinear slit.
pub mod plate;

/// Stateful, explicitly parameterized moving-slit junction.
pub mod dynamic;
pub(crate) mod moving;
/// Explicit quasisteady wall resistance and separated flow in a uniform slit.
pub mod viscous;
/// Quasi-steady laminar developing flow through a straight slit (Shah 1978), with validity refusals.
pub mod developing;
/// Refinable unsteady no-slip momentum transport across a fixed planar channel.
pub mod slit_channel;
/// Independently moving source blades sharing one fluid/contact interface.
pub mod paired;
/// Several signed structural modes sharing one pressure/flow/contact port.
#[cfg(feature = "resolved-spatial")]
pub mod modal;
mod uniform;
mod valve_wall;
/// Independent blades coupled to regional tubes and physical outlets.
pub mod paired_network;
/// Same-sample material valve feedback from both upstream and downstream ducts.
#[cfg(feature = "resolved-spatial")]
pub mod two_sided;
/// Original material valves on a source-retaining regional network response.
#[cfg(feature = "resolved-spatial")]
pub mod network_line;
/// Moving aperture coupled to a geometry-bound passive uniform tube.
pub mod tube;
/// Exact DG mean-port feedback on the retained nonlinear aperture.
#[cfg(feature = "resolved-spatial")]
pub mod dg;
/// Moving aperture coupled to nonuniform connected tube sections and branches.
pub mod network;
/// Shared source-card moving-boundary descriptions for jet and reed networks.
pub mod material_boundary;
/// Explicit sub-sample acoustic geometry with a declared phase-error budget.
pub mod fractional;
/// Geometry-derived reactive cavity loads for the coupled tube network.
pub mod cavity;
/// Sample-checked passive frequency-dependent boundary loss.
pub mod loss;
/// Geometry-bound, locally reacting compliant walls with retained physical motion.
pub mod wall;

/// Quasistatic aperture: `y = H max(0, 1 − Δp/P_c)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BernoulliAperture {
    /// Rest opening `H` [m].
    pub rest_opening_m: f64,
    /// Slit width `w` [m].
    pub width_m: f64,
    /// Pressure drop that just closes the slit [Pa].
    pub closing_pressure_pa: f64,
}

impl BernoulliAperture {
    /// Opening height at pressure drop `dp = p_upstream − p_downstream`.
    #[must_use]
    pub fn opening_m(self, dp: f64) -> f64 {
        fs_phs::quasistatic_aperture_opening(self.rest_opening_m, self.closing_pressure_pa, dp)
    }

    /// Volume flow [m³/s] through the slit, `U = w y sgn(Δp) √(2|Δp|/ρ)`.
    #[must_use]
    pub fn volume_flow(self, dp: f64, density: f64) -> f64 {
        fs_phs::bernoulli_volume_flow(self.width_m, self.opening_m(dp), dp, density)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn closes_at_the_named_pressure_and_flows_as_sqrt_dp() {
        let a = BernoulliAperture {
            rest_opening_m: 4.0e-4,
            width_m: 0.01,
            closing_pressure_pa: 1_000.0,
        };
        #[allow(clippy::float_cmp)] // EXACT zero pins (never weakened for a lint)
        {
            assert_eq!(a.opening_m(1_000.0), 0.0);
            assert_eq!(a.volume_flow(1_200.0, 1.2), 0.0);
        }
        assert!((a.opening_m(0.0) - 4.0e-4).abs() < 1.0e-16);
        let u1 = a.volume_flow(100.0, 1.2);
        let u4 = a.volume_flow(400.0, 1.2);
        // y halves when Δp goes 100 → 400, √Δp doubles, so U is unchanged
        // at those two points? y(100)=0.9 H, y(400)=0.6 H, √4=2,
        // U4/U1 = (0.6/0.9)*2 = 1.333.
        assert!((u4 / u1 - 4.0_f64.sqrt() * 0.6 / 0.9).abs() < 1.0e-12);
        assert!(u1 > 0.0);
    }
}

/// Geometry-derived distributed viscous and thermal wall losses.
pub mod viscothermal;

/// Fixed-window separated flow using the shared continuous Bernoulli law.
pub mod contraction;
/// Geometry/material-bound nonlinear opening losses on retained duct terminals.
pub mod opening_loss;
