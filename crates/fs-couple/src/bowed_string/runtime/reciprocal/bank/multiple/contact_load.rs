//! Geometry-checked composition of material-string normal and bow contacts,
//! plus joint multi-support compliance maps for one tensioned strip bridging
//! two or more independently moving contacts.
use super::*;
use crate::fiber_ribbon::{
    FiberDirection, FiberRibbonError, TensionedFiberRibbon,
    multi_support::{
        JointContactCompliance, MultiSupportStrip, StripCarrierInertia, UnilateralContactSolution,
        solve_spd_unilateral_lcp,
    },
};
use crate::render::RenderError;
use crate::render::schedule::force::coupled::contact::friction::multiple::normal_load::ContactNormalLoad;

/// The same physical surface's tangent and normal in the retained instrument.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BowContactLoad {
    /// Existing bow/contact index in `source().bows()` order.
    pub bow: usize,
    /// Existing normal-stop index in `source().stops()` order.
    pub stop: usize,
}
fn error(what: &'static str) -> RenderError { RenderError::Control { what } }
fn ribbon_error(err: FiberRibbonError) -> RenderError {
    match err {
        FiberRibbonError::Cancelled => RenderError::Coupled(ModalCouplingError::Cancelled),
        FiberRibbonError::Invalid(what) => error(what),
        _ => error("tensioned strip joint compliance evaluation failed"),
    }
}

/// Joint compliance and mobility map at `k >= 1` moving contacts bridging ONE
/// tensioned strip across multiple supports (strings, rollers, or sheaves).
///
/// Combines the single strip's prestressed elastic + translational + rotational
/// mobility with the supports' coupled normal velocity mobility matrix, so every
/// contact draws momentum from the same moving body without duplicating inertial
/// followers during overlap.
#[derive(Clone, Debug, PartialEq)]
pub struct MovingContactComplianceMap {
    /// Shared strip prestress, bending, translation and rotation compliance map.
    pub strip_compliance: JointContactCompliance,
    /// Row-major `k x k` support-side normal velocity mobility matrix [m/(s*N)].
    pub support_mobility_m_s_n: Vec<f64>,
    /// Row-major `k x k` combined velocity mobility `Y_strip + Y_support` [m/(s*N)].
    pub joint_mobility_m_s_n: Vec<f64>,
    /// Row-major `k x k` combined discrete-step displacement compliance `dt * Y_joint` [m/N].
    pub joint_step_compliance_m_n: Vec<f64>,
}

impl MovingContactComplianceMap {
    /// Number of simultaneously coupled moving contacts.
    #[must_use]
    pub fn contact_count(&self) -> usize {
        self.strip_compliance.contact_count()
    }

    /// Entry `(i, j)` of the combined velocity mobility matrix [m/(s*N)].
    #[must_use]
    pub fn joint_mobility(&self, i: usize, j: usize) -> f64 {
        let k = self.contact_count();
        self.joint_mobility_m_s_n[i * k + j]
    }

    /// Entry `(i, j)` of the combined step displacement compliance matrix [m/N].
    #[must_use]
    pub fn joint_step_compliance(&self, i: usize, j: usize) -> f64 {
        let k = self.contact_count();
        self.joint_step_compliance_m_n[i * k + j]
    }

    /// Solve exact unilateral normal separation `Y_joint R - c = w >= 0`,
    /// `R >= 0`, `R^T w = 0` across all moving contacts on the shared strip.
    /// Separated contacts receive exact `0.0` normal reaction (zero tensile pull).
    pub fn solve_unilateral_reactions(
        &self,
        closing_velocities_m_s: &[f64],
    ) -> Result<UnilateralContactSolution, RenderError> {
        let k = self.contact_count();
        if closing_velocities_m_s.len() != k {
            return Err(error("closing velocity vector must match moving contact count"));
        }
        let (reactions_n, opening_velocities_m_s) =
            solve_spd_unilateral_lcp(&self.joint_mobility_m_s_n, closing_velocities_m_s, k)
                .map_err(ribbon_error)?;
        let reaction_sum_n = reactions_n.iter().sum();
        let reaction_moment_n_m = reactions_n
            .iter()
            .zip(&self.strip_compliance.lever_arms_m)
            .map(|(r, arm)| r * arm)
            .sum();
        let active_count = reactions_n.iter().filter(|&&r| r > 0.0).count();
        Ok(UnilateralContactSolution {
            reactions_n,
            opening_velocities_m_s,
            reaction_sum_n,
            reaction_moment_n_m,
            active_count,
        })
    }
}

/// Build the joint moving-contact compliance map directly from ONE shared
/// `TensionedFiberRibbon` and diagonal support mobilities (e.g. rollers,
/// pulleys, cable guides, or wave-port strings).
pub fn contact_load_joint_compliance(
    ribbon: &TensionedFiberRibbon,
    strip_stations: &[f64],
    support_mobilities_m_s_n: &[f64],
    carrier: StripCarrierInertia,
    dt_s: f64,
) -> Result<MovingContactComplianceMap, RenderError> {
    let strip_compliance = ribbon
        .joint_compliance(strip_stations, FiberDirection::Normal, carrier, dt_s)
        .map_err(ribbon_error)?;
    let k = strip_compliance.contact_count();
    if support_mobilities_m_s_n.len() != k
        || support_mobilities_m_s_n
            .iter()
            .any(|y| !y.is_finite() || *y < 0.0)
    {
        return Err(error(
            "support mobilities must be nonnegative finite and match moving contact count",
        ));
    }
    let mut support_matrix = vec![0.0; k * k];
    let mut joint_mobility_m_s_n = strip_compliance.velocity_mobility_m_s_n.clone();
    for (i, &y_sup) in support_mobilities_m_s_n.iter().enumerate() {
        support_matrix[i * k + i] = y_sup;
        joint_mobility_m_s_n[i * k + i] += y_sup;
    }
    let joint_step_compliance_m_n = joint_mobility_m_s_n.iter().map(|y| dt_s * y).collect();
    Ok(MovingContactComplianceMap {
        strip_compliance,
        support_mobility_m_s_n: support_matrix,
        joint_mobility_m_s_n,
        joint_step_compliance_m_n,
    })
}

impl MultiBowStringBankSource {
    /// Original geometry-checked tangent-to-normal binding, retained in playback.
    #[must_use]
    pub fn bow_contact_loads(&self) -> &[BowContactLoad] { &self.bow_contact_loads }
}
impl MultiBowStringBank {
    /// Return the joint multi-support compliance map across the bank's bound
    /// normal contacts at moving strip coordinates `strip_stations`.
    ///
    /// Uses the retained coupled string/bridge/body network (with fiber modes
    /// excluded so the strip is never double-counted) to compute the exact
    /// support-side mobility matrix at each contact's current moving station,
    /// then adds the single shared `TensionedFiberRibbon`'s prestressed elastic,
    /// translational, and rotational compliance.
    pub fn multi_support_joint_compliance(
        &self,
        strip_stations: &[f64],
        carrier: StripCarrierInertia,
        gate: &CancelGate,
    ) -> Result<MovingContactComplianceMap, RenderError> {
        if gate.is_requested() {
            return Err(RenderError::Coupled(ModalCouplingError::Cancelled));
        }
        let fiber = self
            .source
            .fiber_ribbon()
            .ok_or_else(|| error("multi-support joint compliance requires a bound tensioned fiber ribbon"))?;
        let stop_indices: Vec<usize> = if !self.source.bow_contact_loads.is_empty() {
            self.source.bow_contact_loads.iter().map(|b| b.stop).collect()
        } else if !self.source.stops.is_empty() {
            (0..self.source.stops.len()).collect()
        } else {
            return Err(error(
                "multi-support joint compliance requires bound normal contacts",
            ));
        };
        if strip_stations.len() != stop_indices.len() {
            return Err(error(
                "strip station count must match the bank's bound normal contacts",
            ));
        }
        let dt_s = self.system.sample_period_s();
        let strip_compliance = fiber
            .model()
            .joint_compliance(strip_stations, FiberDirection::Normal, carrier, dt_s)
            .map_err(ribbon_error)?;

        // Identify fiber mode slice so support-side mobility captures strings,
        // bridges, body and cavity without double-counting the shared strip.
        let comp_start = fiber.component_start();
        let comp_end = comp_start + fiber.model().resolution().cells;
        let components = self.system.components();
        let fiber_mode_start: usize = components[..comp_start]
            .iter()
            .map(|c| c.modes().len())
            .sum();
        let fiber_mode_end: usize = fiber_mode_start
            + components[comp_start..comp_end]
                .iter()
                .map(|c| c.modes().len())
                .sum::<usize>();

        let mut support_columns = Vec::with_capacity(stop_indices.len());
        for &stop in &stop_indices {
            let col = self
                .system
                .obstacle_normal_column(stop)
                .ok_or_else(|| error("bound normal contact column is unavailable"))?;
            let mut support_only = col.to_vec();
            support_only[fiber_mode_start..fiber_mode_end].fill(0.0);
            support_columns.push(support_only);
        }
        let support_step = self
            .system
            .normal_step_compliance_matrix(&support_columns, gate)
            .map_err(RenderError::Friction)?;
        let inv_dt = 1.0 / dt_s;
        let support_mobility_m_s_n: Vec<f64> = support_step.iter().map(|c| c * inv_dt).collect();
        let joint_mobility_m_s_n: Vec<f64> = strip_compliance
            .velocity_mobility_m_s_n
            .iter()
            .zip(&support_mobility_m_s_n)
            .map(|(a, b)| a + b)
            .collect();
        let joint_step_compliance_m_n: Vec<f64> =
            joint_mobility_m_s_n.iter().map(|y| dt_s * y).collect();
        Ok(MovingContactComplianceMap {
            strip_compliance,
            support_mobility_m_s_n,
            joint_mobility_m_s_n,
            joint_step_compliance_m_n,
        })
    }

    /// Construct a live multi-support strip solver from this bank's shared
    /// `TensionedFiberRibbon`, sized for its bound normal supports.
    pub fn multi_support_strip(
        &self,
        carrier: StripCarrierInertia,
    ) -> Result<MultiSupportStrip, RenderError> {
        let fiber = self
            .source
            .fiber_ribbon()
            .ok_or_else(|| error("multi-support strip requires a bound tensioned fiber ribbon"))?;
        let count = if !self.source.bow_contact_loads.is_empty() {
            self.source.bow_contact_loads.len()
        } else {
            self.source.stops.len().max(1)
        };
        MultiSupportStrip::from_ribbon(fiber.model(), FiberDirection::Normal, carrier, count)
            .map_err(ribbon_error)
    }

    /// Drive bow friction from the corresponding solved normal contact.
    ///
    /// Both contacts must name the SAME material string and station. A two-plane
    /// string and an explicitly perpendicular `StringStopSide::Along` normal
    /// are required; a missing normal displacement component cannot be guessed.
    /// The normal points from string centre towards the prescribed surface.
    /// If torsion is retained, `normal x tangent = +1` in the source's transverse
    /// frame must match the existing positive-radius surface torque. Opposite
    /// torque orientation refuses, rather than silently changing a live port.
    ///
    /// The original normal law supplies its held reaction to the original
    /// friction law in the SAME joint solve. Contact separation releases traction
    /// automatically. Bow drives for mapped contacts must declare zero normal
    /// force (no extra prescribed load), while speed remains physical input.
    /// Prescribed normal translation uses the existing stop-motion path and its
    /// explicit actuator work. Unmapped bows retain their original semantics.
    ///
    /// This adds no material query, modal reduction, bow-hair structure or time
    /// loop. A normal receiver footprint may be attached to an existing body;
    /// tangential surface motion is externally prescribed unless that same
    /// receiving body is bound through `with_bow_body_surfaces`. Normal and
    /// tangential receiver maps may differ, but must name the same body when
    /// both are dynamically resolved. The original law producers retain
    /// responsibility for material correspondence, contact area and validity.
    ///
    /// Bind once at sample zero, possibly after contact-aware preload. All
    /// accepted vibration, gas/body/cavity sources, interfaces and observers
    /// survive. One normal may supply only one scalar tangential friction law.
    pub fn with_bow_contact_loads(mut self, bindings: Vec<BowContactLoad>, gate: &CancelGate)
        -> Result<Self, RenderError>
    {
        if gate.is_requested() { return Err(RenderError::Coupled(ModalCouplingError::Cancelled)); }
        if bindings.is_empty() { return Ok(self); }
        if self.bow_station_motion_limits().is_some() {
            return Err(error("bind all bow normal contacts before admitting their joint station motion"));
        }
        if !self.source.bow_contact_loads.is_empty() || self.system.samples_rendered() != 0
            || bindings.len() > self.source.bows.len() {
            return Err(error("bow contact loads require one complete binding before playback"));
        }
        let mut resolved = Vec::with_capacity(bindings.len());
        for binding in &bindings {
            if gate.is_requested() { return Err(RenderError::Coupled(ModalCouplingError::Cancelled)); }
            let bow = self.source.bows.get(binding.bow)
                .ok_or_else(|| error("normal-load binding names an absent bow"))?;
            let stop = self.source.stops.get(binding.stop)
                .ok_or_else(|| error("normal-load binding names an absent string stop"))?;
            if bow.location.string != stop.location.string
                || bow.location.station_fraction.to_bits() != stop.location.station_fraction.to_bits() {
                return Err(error("normal and tangential contacts must occupy the same string station"));
            }
            if let Some(surface) = self.system.port(binding.bow).and_then(|port| port.right.as_ref()) {
                if stop.body.as_ref().is_none_or(|body|
                    body.component.checked_add(self.cards.len()) != Some(surface.component)) {
                    return Err(error("resolved normal and tangential surfaces must belong to the same receiving body"));
                }
            }
            let source = &self.source.bank.strings()[bow.location.string].source;
            let MaterialStringSource::WithPolarizations(polarized) = source else {
                return Err(error("contact-driven bowing requires both normal and tangential transverse motion"));
            };
            let stops::StringStopSide::Along(normal) = stop.side else {
                return Err(error("a contact-driven bow requires an explicit normal perpendicular to its tangent"));
            };
            let n = normal.components();
            let t = polarized.directions().bow();
            let dot = n[0]*t[0] + n[1]*t[1];
            if dot.abs() > 1e-12 {
                return Err(error("normal and bow tangent must be perpendicular in the same transverse frame"));
            }
            if source.torsion_source().is_some() {
                let torque_sign = n[0]*t[1] - n[1]*t[0];
                if (torque_sign-1.0).abs() > 1e-12 {
                    return Err(error("normal surface orientation disagrees with the existing torsional bow port"));
                }
            }
            resolved.push(ContactNormalLoad { friction_port: binding.bow, obstacle: binding.stop });
        }
        self.system = self.system.with_contact_normal_loads(resolved, gate).map_err(RenderError::Friction)?;
        self.source.bow_contact_loads = bindings;
        Ok(self)
    }
}
