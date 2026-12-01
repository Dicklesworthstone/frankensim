//! Commercial kitchen electrical & fuel-gas utility network elements:
//! [`BreakerPanelComponent`], [`UtilityDemandMeterComponent`], and
//! [`GasManifoldComponent`].
//!
//! Uses `fs_math::det` transcendentals exclusively (zero `.powi`/`.powf`/libm
//! method calls).

use core::f64::consts::PI;

use fs_exec::Cx;
use fs_exec::solver::snapshot_v2::StateIdentityCharterV2;
use fs_math::det;
use fs_ports::component::{Class, Component, EndOfStep, PortSpec, PortTangent, Proposal, Receipt};

use crate::ledger::Sum;

use super::{
    KitchenElementError, check_len, finite, inputs_finite, non_negative, positive, signal_in_port,
    signal_out_port, unit_interval,
};

/// Conversion factor from inches of water column (`" W.C.`) to Pascals [Pa].
pub const INCHES_WC_TO_PA: f64 = 248.84;

/// Standard natural gas higher heating value conversion: therms per standard m^3
/// (`38.3 MJ/m^3 / 105.505585 MJ/therm`).
pub const NG_THERMS_PER_M3: f64 = 38.3 / 105.505_585;

// ===========================================================================
// 7. BreakerPanelComponent (1-phase & 3-phase NEC 210.20 + I^2*t trip)
// ===========================================================================

/// Accepted state of [`BreakerPanelComponent`].
#[derive(Debug, Clone, PartialEq)]
pub struct BreakerPanelState {
    /// Accumulated inverse-time overload thermal memory [A^2 s] (`>= 0.0`).
    pub thermal_memory_a2_s: f64,
    /// Whether the main breaker has tripped open.
    pub tripped: bool,
    /// Whether NEC 210.20 continuous-load 80% warning is currently active.
    pub nec_warning: bool,
    /// Last accepted bus voltage under load [V].
    pub bus_voltage_v: f64,
    /// Last accepted total bus current [A].
    pub last_total_current_a: f64,
}

impl BreakerPanelState {
    /// Initial closed, unloaded panel state at `nominal_voltage_v` [V].
    pub fn closed(nominal_voltage_v: f64) -> Result<Self, KitchenElementError> {
        Ok(Self {
            thermal_memory_a2_s: 0.0,
            tripped: false,
            nec_warning: false,
            bus_voltage_v: positive("nominal_voltage_v [V]", nominal_voltage_v)?,
            last_total_current_a: 0.0,
        })
    }

    fn is_valid(&self) -> bool {
        self.thermal_memory_a2_s.is_finite()
            && self.thermal_memory_a2_s >= 0.0
            && self.bus_voltage_v.is_finite()
            && self.bus_voltage_v >= 0.0
            && self.last_total_current_a.is_finite()
            && self.last_total_current_a >= 0.0
    }
}

/// Multi-branch commercial electrical breaker panel supporting explicit
/// `phases: u8` (`1 | 3`) with exact single-phase (`V * I * 0.80`) and
/// three-phase (`sqrt(3) * V * I * 0.80`) NEC 210.20 continuous-load rating,
/// feeder voltage sag, and inverse-time `I^2 t` thermal-magnetic trip curve.
///
/// Ports:
/// - `branches`: `SignalIn` width `branch_count` (per-branch load current [A], `>= 0`)
/// - `status`: `SignalOut` width 5 (`[bus_voltage_v, total_current_a, bus_power_w, nec_warning (0|1), trip_event (0|1)]`)
#[derive(Debug, Clone)]
pub struct BreakerPanelComponent {
    phases: u8,
    nominal_voltage_v: f64,
    rated_current_a: f64,
    source_resistance_ohm: f64,
    branch_count: usize,
    thermal_trip_i2t_a2_s: f64,
    magnetic_trip_multiple: f64,
    thermal_cool_tau_s: f64,
    ports: [PortSpec; 2],
}

impl BreakerPanelComponent {
    /// Construct a commercial breaker panel.
    ///
    /// # Errors
    /// Refuses `phases` other than `1` or `3`, `branch_count == 0`, or
    /// out-of-domain electrical parameters.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        phases: u8,
        nominal_voltage_v: f64,
        rated_current_a: f64,
        source_resistance_ohm: f64,
        branch_count: usize,
        thermal_trip_i2t_a2_s: f64,
        magnetic_trip_multiple: f64,
        thermal_cool_tau_s: f64,
    ) -> Result<Self, KitchenElementError> {
        if phases != 1 && phases != 3 {
            return Err(KitchenElementError::InvalidPhases { phases });
        }
        if branch_count == 0 {
            return Err(KitchenElementError::Parameter {
                name: "branch_count",
                value: 0.0,
            });
        }
        let v_nom = positive("nominal_voltage_v [V]", nominal_voltage_v)?;
        let i_rated = positive("rated_current_a [A]", rated_current_a)?;
        let r_src = non_negative("source_resistance_ohm [ohm]", source_resistance_ohm)?;
        let i2t = positive("thermal_trip_i2t_a2_s [A^2 s]", thermal_trip_i2t_a2_s)?;
        let mag = positive("magnetic_trip_multiple", magnetic_trip_multiple)?;
        if mag <= 1.0 {
            return Err(KitchenElementError::Parameter {
                name: "magnetic_trip_multiple must exceed 1.0",
                value: mag,
            });
        }
        let tau = positive("thermal_cool_tau_s [s]", thermal_cool_tau_s)?;
        Ok(Self {
            phases,
            nominal_voltage_v: v_nom,
            rated_current_a: i_rated,
            source_resistance_ohm: r_src,
            branch_count,
            thermal_trip_i2t_a2_s: i2t,
            magnetic_trip_multiple: mag,
            thermal_cool_tau_s: tau,
            ports: [
                signal_in_port("branches", branch_count)?,
                signal_out_port("status", 5)?,
            ],
        })
    }

    /// Phase power multiplier: `1.0` for single-phase, `sqrt(3)` for 3-phase.
    #[must_use]
    pub fn phase_factor(&self) -> f64 {
        if self.phases == 3 {
            det::sqrt(3.0)
        } else {
            1.0
        }
    }

    /// Declared phase count (`1` or `3`).
    #[must_use]
    pub fn phases(&self) -> u8 {
        self.phases
    }

    /// Rated apparent/active bus power [W]: `phase_factor * V_nom * I_rated`.
    #[must_use]
    pub fn rated_power_w(&self) -> f64 {
        self.phase_factor() * self.nominal_voltage_v * self.rated_current_a
    }

    /// Exact NEC 210.20 80% continuous-load power limit [W]:
    /// `V * I * 0.80` (1-phase) or `sqrt(3) * V * I * 0.80` (3-phase).
    #[must_use]
    pub fn nec_210_20_continuous_limit_w(&self) -> f64 {
        0.80 * self.rated_power_w()
    }

    /// NEC 210.20 80% continuous current limit [A].
    #[must_use]
    pub fn nec_210_20_continuous_limit_a(&self) -> f64 {
        0.80 * self.rated_current_a
    }

    fn sum_branch_currents(&self, inputs: &[f64]) -> Result<f64, KitchenElementError> {
        check_len("inputs", inputs.len(), self.branch_count)?;
        let mut total = 0.0_f64;
        for &curr in inputs {
            let c = non_negative("branch_current [A]", curr)?;
            total = finite("total_current [A]", total + c)?;
        }
        Ok(total)
    }

    /// Evaluate updated `I^2 t` thermal memory and whether the breaker trips on
    /// this step (shared identically by `propose`, `jvp`, and `vjp`).
    fn evaluate_trip(
        &self,
        old: &BreakerPanelState,
        dt_s: f64,
        total_i: f64,
    ) -> Result<(f64, bool), KitchenElementError> {
        let mem_next = if total_i > self.rated_current_a {
            let excess = total_i * total_i - self.rated_current_a * self.rated_current_a;
            finite(
                "thermal_memory [A^2 s]",
                old.thermal_memory_a2_s + excess * dt_s,
            )?
        } else {
            finite(
                "thermal_memory [A^2 s]",
                old.thermal_memory_a2_s * det::exp(-dt_s / self.thermal_cool_tau_s),
            )?
        };
        let magnetic_trip = total_i >= self.magnetic_trip_multiple * self.rated_current_a;
        let thermal_trip = mem_next >= self.thermal_trip_i2t_a2_s;
        Ok((mem_next.max(0.0), magnetic_trip || thermal_trip))
    }
}

impl Component for BreakerPanelComponent {
    type State = BreakerPanelState;
    type Error = KitchenElementError;

    const STATE_CHARTER: Option<StateIdentityCharterV2> = Some(StateIdentityCharterV2 {
        owner: "fs-system::elements::kitchen::BreakerPanelComponent",
        state_family: "breaker-panel",
        schema_grammar: "thermal_memory_a2_s f64; tripped u64; nec_warning u64; bus_voltage_v f64; last_total_current_a f64",
        codec_grammar: "five u64 words: thermal_memory bits, tripped flag, nec_warning flag, bus_voltage bits, last_total_current bits",
        codec_version: 1,
    });

    fn encode_state(&self, state: &BreakerPanelState, words: &mut Vec<u64>) -> bool {
        if !state.is_valid() {
            return false;
        }
        words.extend([
            state.thermal_memory_a2_s.to_bits(),
            u64::from(state.tripped),
            u64::from(state.nec_warning),
            state.bus_voltage_v.to_bits(),
            state.last_total_current_a.to_bits(),
        ]);
        true
    }

    fn decode_state(&self, words: &[u64]) -> Option<BreakerPanelState> {
        let &[mem_b, trip_w, warn_w, v_b, i_b] = words else {
            return None;
        };
        let tripped = match trip_w {
            0 => false,
            1 => true,
            _ => return None,
        };
        let nec_warning = match warn_w {
            0 => false,
            1 => true,
            _ => return None,
        };
        let state = BreakerPanelState {
            thermal_memory_a2_s: f64::from_bits(mem_b),
            tripped,
            nec_warning,
            bus_voltage_v: f64::from_bits(v_b),
            last_total_current_a: f64::from_bits(i_b),
        };
        state.is_valid().then_some(state)
    }

    fn identity_words(&self, words: &mut Vec<u64>) {
        words.extend([
            u64::from(self.phases),
            self.nominal_voltage_v.to_bits(),
            self.rated_current_a.to_bits(),
            self.source_resistance_ohm.to_bits(),
            self.branch_count as u64,
            self.thermal_trip_i2t_a2_s.to_bits(),
            self.magnetic_trip_multiple.to_bits(),
            self.thermal_cool_tau_s.to_bits(),
        ]);
    }

    fn ports(&self) -> &[PortSpec] {
        &self.ports
    }

    fn class(&self) -> Class {
        Class::NonSmooth
    }

    fn stored_energy_j(&self, _state: &BreakerPanelState) -> Result<f64, KitchenElementError> {
        Ok(0.0)
    }

    fn next_event_s(&self, state: &BreakerPanelState) -> Option<f64> {
        if !state.is_valid() || state.tripped {
            return None;
        }
        if state.last_total_current_a > self.rated_current_a
            && state.thermal_memory_a2_s < self.thermal_trip_i2t_a2_s
        {
            let excess = state.last_total_current_a * state.last_total_current_a
                - self.rated_current_a * self.rated_current_a;
            if excess > 1.0e-12 {
                let dt = (self.thermal_trip_i2t_a2_s - state.thermal_memory_a2_s) / excess;
                return (dt.is_finite() && dt > 0.0).then_some(dt);
            }
        }
        None
    }

    fn end_of_step(&self, _port: usize) -> EndOfStep {
        EndOfStep::Untold
    }

    fn propose(
        &self,
        old: &BreakerPanelState,
        dt_s: f64,
        inputs: &[f64],
        new: &mut BreakerPanelState,
        outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<Proposal, KitchenElementError> {
        cx.checkpoint()?;
        positive("dt_s [s]", dt_s)?;
        check_len("outputs", outputs.len(), 5)?;
        if !old.is_valid() {
            return Err(KitchenElementError::Parameter {
                name: "old BreakerPanelState",
                value: old.thermal_memory_a2_s,
            });
        }
        let total_i = self.sum_branch_currents(inputs)?;
        let k_phase = self.phase_factor();

        if old.tripped {
            let cooled = finite(
                "cooled thermal memory",
                old.thermal_memory_a2_s * det::exp(-dt_s / self.thermal_cool_tau_s),
            )?;
            *new = BreakerPanelState {
                thermal_memory_a2_s: cooled.max(0.0),
                tripped: true,
                nec_warning: false,
                bus_voltage_v: 0.0,
                last_total_current_a: 0.0,
            };
            outputs.copy_from_slice(&[0.0, 0.0, 0.0, 0.0, 1.0]);
            return Ok(Proposal::Step(Receipt::lossless(0.0, 0.0)));
        }

        let sag_v = finite(
            "voltage_sag [V]",
            k_phase * self.source_resistance_ohm * total_i,
        )?;
        let bus_v = (self.nominal_voltage_v - sag_v).max(0.0);
        let bus_power_w = finite("bus_power [W]", k_phase * bus_v * total_i)?;
        let nec_warning = total_i > self.nec_210_20_continuous_limit_a();

        let (mem_next, tripped) = self.evaluate_trip(old, dt_s, total_i)?;

        *new = BreakerPanelState {
            thermal_memory_a2_s: mem_next,
            tripped,
            nec_warning: nec_warning && !tripped,
            bus_voltage_v: if tripped { 0.0 } else { bus_v },
            last_total_current_a: if tripped { 0.0 } else { total_i },
        };
        outputs[0] = new.bus_voltage_v;
        outputs[1] = new.last_total_current_a;
        outputs[2] = if tripped { 0.0 } else { bus_power_w };
        outputs[3] = if new.nec_warning { 1.0 } else { 0.0 };
        outputs[4] = if tripped { 1.0 } else { 0.0 };
        Ok(Proposal::Step(Receipt::lossless(0.0, 0.0)))
    }
}

impl PortTangent for BreakerPanelComponent {
    fn jvp(
        &self,
        old: &BreakerPanelState,
        dt_s: f64,
        inputs: &[f64],
        d_inputs: &[f64],
        d_outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), KitchenElementError> {
        cx.checkpoint()?;
        positive("dt_s [s]", dt_s)?;
        check_len("d_inputs", d_inputs.len(), self.branch_count)?;
        check_len("d_outputs", d_outputs.len(), 5)?;
        if !old.is_valid() {
            return Err(KitchenElementError::Parameter {
                name: "old BreakerPanelState",
                value: old.thermal_memory_a2_s,
            });
        }
        inputs_finite(d_inputs)?;
        let total_i = self.sum_branch_currents(inputs)?;
        d_outputs.fill(0.0);
        if old.tripped || self.evaluate_trip(old, dt_s, total_i)?.1 {
            return Ok(());
        }
        let k_phase = self.phase_factor();
        let d_i: f64 = d_inputs.iter().sum();
        let raw_v = self.nominal_voltage_v - k_phase * self.source_resistance_ohm * total_i;
        let d_v = if raw_v > 0.0 {
            -k_phase * self.source_resistance_ohm * d_i
        } else {
            0.0
        };
        let bus_v = raw_v.max(0.0);
        d_outputs[0] = finite("dV_bus", d_v)?;
        d_outputs[1] = finite("dI_total", d_i)?;
        d_outputs[2] = finite("dP_bus", k_phase * (bus_v * d_i + total_i * d_v))?;
        Ok(())
    }

    fn vjp(
        &self,
        old: &BreakerPanelState,
        dt_s: f64,
        inputs: &[f64],
        bar_outputs: &[f64],
        bar_inputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), KitchenElementError> {
        cx.checkpoint()?;
        positive("dt_s [s]", dt_s)?;
        check_len("bar_outputs", bar_outputs.len(), 5)?;
        check_len("bar_inputs", bar_inputs.len(), self.branch_count)?;
        if !old.is_valid() {
            return Err(KitchenElementError::Parameter {
                name: "old BreakerPanelState",
                value: old.thermal_memory_a2_s,
            });
        }
        inputs_finite(bar_outputs)?;
        let total_i = self.sum_branch_currents(inputs)?;
        bar_inputs.fill(0.0);
        if old.tripped || self.evaluate_trip(old, dt_s, total_i)?.1 {
            return Ok(());
        }
        let k_phase = self.phase_factor();
        let raw_v = self.nominal_voltage_v - k_phase * self.source_resistance_ohm * total_i;
        let dv_di = if raw_v > 0.0 {
            -k_phase * self.source_resistance_ohm
        } else {
            0.0
        };
        let bus_v = raw_v.max(0.0);
        let dp_di = k_phase * (bus_v + total_i * dv_di);
        let bar_i = finite(
            "bar I_total",
            dv_di * bar_outputs[0] + bar_outputs[1] + dp_di * bar_outputs[2],
        )?;
        bar_inputs.fill(bar_i);
        Ok(())
    }
}

// ===========================================================================
// 8. UtilityDemandMeterComponent (exact 15-min / 900 s rolling peak kW)
// ===========================================================================

/// Accepted state of [`UtilityDemandMeterComponent`].
#[derive(Debug, Clone, PartialEq)]
pub struct UtilityDemandMeterState {
    /// Piecewise-constant `(dt_s, electric_power_kw)` intervals retained within
    /// the trailing billing demand window (`sum dt_s <= window_s`), ordered
    /// oldest-to-newest.
    pub window_segments: Vec<(f64, f64)>,
    /// Current trailing rolling-window average demand [kW].
    pub rolling_demand_kw: f64,
    /// Peak rolling-window demand observed over the billing period [kW].
    pub peak_demand_kw: f64,
    /// Cumulative electrical energy consumed [kWh].
    pub cumulative_kwh: f64,
    /// Cumulative fuel-gas volume consumed [standard m^3].
    pub cumulative_gas_m3: f64,
    /// Cumulative fuel-gas energy consumed [therms].
    pub cumulative_gas_therms: f64,
}

impl Default for UtilityDemandMeterState {
    fn default() -> Self {
        Self::zero()
    }
}

impl UtilityDemandMeterState {
    /// Zeroed meter state at billing-period start.
    #[must_use]
    pub fn zero() -> Self {
        Self {
            window_segments: Vec::new(),
            rolling_demand_kw: 0.0,
            peak_demand_kw: 0.0,
            cumulative_kwh: 0.0,
            cumulative_gas_m3: 0.0,
            cumulative_gas_therms: 0.0,
        }
    }

    fn is_valid(&self) -> bool {
        self.rolling_demand_kw.is_finite()
            && self.rolling_demand_kw >= 0.0
            && self.peak_demand_kw.is_finite()
            && self.peak_demand_kw >= 0.0
            && self.cumulative_kwh.is_finite()
            && self.cumulative_kwh >= 0.0
            && self.cumulative_gas_m3.is_finite()
            && self.cumulative_gas_m3 >= 0.0
            && self.cumulative_gas_therms.is_finite()
            && self.cumulative_gas_therms >= 0.0
            && self
                .window_segments
                .iter()
                .all(|&(d, p)| d.is_finite() && d > 0.0 && p.is_finite() && p >= 0.0)
    }
}

/// Commercial electric + gas utility demand meter implementing an exact
/// rolling **15-minute (900 s)** sliding-window average kW peak demand
/// integrator alongside cumulative kWh, gas m^3, and gas therms.
///
/// Ports:
/// - `loads`: `SignalIn` width 2 (`[electric_power_kw >= 0, gas_flow_m3_s >= 0]`)
/// - `meter`: `SignalOut` width 5 (`[rolling_demand_kw, peak_demand_kw, cumulative_kwh, cumulative_gas_m3, cumulative_gas_therms]`)
#[derive(Debug, Clone)]
pub struct UtilityDemandMeterComponent {
    window_s: f64,
    therms_per_m3: f64,
    ports: [PortSpec; 2],
}

impl UtilityDemandMeterComponent {
    /// Standard commercial utility meter with a `900.0 s` (15-minute) demand
    /// window and natural gas HHV (`NG_THERMS_PER_M3`).
    pub fn standard_15min() -> Result<Self, KitchenElementError> {
        Self::new(900.0, NG_THERMS_PER_M3)
    }

    /// Custom billing demand window `window_s` [s] (`> 0`) and fuel-gas therm
    /// conversion `therms_per_m3` [therms/m^3] (`> 0`).
    pub fn new(window_s: f64, therms_per_m3: f64) -> Result<Self, KitchenElementError> {
        Ok(Self {
            window_s: positive("window_s [s]", window_s)?,
            therms_per_m3: positive("therms_per_m3", therms_per_m3)?,
            ports: [signal_in_port("loads", 2)?, signal_out_port("meter", 5)?],
        })
    }

    /// Sliding demand window duration [s] (default `900.0`).
    #[must_use]
    pub fn window_s(&self) -> f64 {
        self.window_s
    }

    /// Retain the suffix needed by the next step, coalescing adjacent equal loads.
    fn retain_window(
        &self,
        old: &UtilityDemandMeterState,
        dt_s: f64,
        power_kw: f64,
    ) -> Vec<(f64, f64)> {
        let new_s = dt_s.min(self.window_s);
        let mut kept = vec![(new_s, power_kw)];
        let mut remaining = self.window_s - new_s;
        for &(seg_s, seg_kw) in old.window_segments.iter().rev() {
            if remaining <= 0.0 {
                break;
            }
            let take = seg_s.min(remaining);
            if let Some(last) = kept.last_mut()
                && last.1.to_bits() == seg_kw.to_bits()
            {
                last.0 += take;
            } else {
                kept.push((take, seg_kw));
            }
            remaining -= take;
        }
        kept.reverse();
        kept
    }

    /// With constant incoming power, the trailing average is piecewise linear.
    /// Its extrema occur at step endpoints or when a historical load edge
    /// leaves the window. At an edge, the window holds a suffix of the old
    /// history and `elapsed_s` of the new load. Missing pre-start history
    /// contributes zero. After a full window only the new load remains.
    fn read_window(
        &self,
        old: &UtilityDemandMeterState,
        dt_s: f64,
        power_kw: f64,
    ) -> Result<WindowReading, KitchenElementError> {
        let new_s = dt_s.min(self.window_s);
        let keep_s = self.window_s - new_s;
        let mut suffix_s = Sum::default();
        let mut suffix_kws = Sum::default();
        let mut end_kws = Sum::default();
        end_kws.add(new_s * power_kw);
        let mut peak_kw = old.peak_demand_kw;
        let mut peak_fraction = 0.0;

        for &(seg_s, seg_kw) in old.window_segments.iter().rev() {
            let retained_s = suffix_s.interval_to(keep_s);
            if retained_s > 0.0 {
                end_kws.add(retained_s.min(seg_s) * seg_kw);
            }
            suffix_s.add(seg_s);
            let elapsed_s = suffix_s.interval_to(self.window_s);
            if elapsed_s <= 0.0 {
                break;
            }
            suffix_kws.add(seg_s * seg_kw);
            if elapsed_s < new_s {
                let mut window_kws = suffix_kws;
                window_kws.add(elapsed_s * power_kw);
                let kw = finite("peak_demand_kw [kW]", window_kws.value() / self.window_s)?;
                if kw > peak_kw {
                    peak_kw = kw;
                    peak_fraction = elapsed_s / self.window_s;
                }
            }
        }
        let rolling_kw = finite("rolling_demand_kw [kW]", end_kws.value() / self.window_s)?;
        if rolling_kw > peak_kw {
            peak_kw = rolling_kw;
            peak_fraction = new_s / self.window_s;
        }
        Ok(WindowReading {
            rolling_kw,
            peak_kw,
            peak_fraction,
        })
    }
}

struct WindowReading {
    rolling_kw: f64,
    peak_kw: f64,
    // Sensitivity to the current load at the active peak. Ties with the
    // previously latched peak keep its zero sensitivity.
    peak_fraction: f64,
}

impl Component for UtilityDemandMeterComponent {
    type State = UtilityDemandMeterState;
    type Error = KitchenElementError;

    const STATE_CHARTER: Option<StateIdentityCharterV2> = Some(StateIdentityCharterV2 {
        owner: "fs-system::elements::kitchen::UtilityDemandMeterComponent",
        state_family: "utility-demand-meter",
        schema_grammar: "rolling_demand_kw f64; peak_demand_kw f64; cumulative_kwh f64; cumulative_gas_m3 f64; cumulative_gas_therms f64; seg_count u64; window_segments: [(dt_s f64, power_kw f64)]",
        codec_grammar: "five f64 bit words, u64 segment count, then 2*seg_count f64 bit words",
        codec_version: 1,
    });

    fn encode_state(&self, state: &UtilityDemandMeterState, words: &mut Vec<u64>) -> bool {
        if !state.is_valid() {
            return false;
        }
        words.extend([
            state.rolling_demand_kw.to_bits(),
            state.peak_demand_kw.to_bits(),
            state.cumulative_kwh.to_bits(),
            state.cumulative_gas_m3.to_bits(),
            state.cumulative_gas_therms.to_bits(),
            state.window_segments.len() as u64,
        ]);
        for &(d, p) in &state.window_segments {
            words.extend([d.to_bits(), p.to_bits()]);
        }
        true
    }

    fn decode_state(&self, words: &[u64]) -> Option<UtilityDemandMeterState> {
        if words.len() < 6 {
            return None;
        }
        let count = usize::try_from(words[5]).ok()?;
        let expected_len = 6_usize.checked_add(count.checked_mul(2)?)?;
        if words.len() != expected_len {
            return None;
        }
        let mut segments = Vec::with_capacity(count);
        for i in 0..count {
            let d = f64::from_bits(words[6 + 2 * i]);
            let p = f64::from_bits(words[6 + 2 * i + 1]);
            segments.push((d, p));
        }
        let state = UtilityDemandMeterState {
            window_segments: segments,
            rolling_demand_kw: f64::from_bits(words[0]),
            peak_demand_kw: f64::from_bits(words[1]),
            cumulative_kwh: f64::from_bits(words[2]),
            cumulative_gas_m3: f64::from_bits(words[3]),
            cumulative_gas_therms: f64::from_bits(words[4]),
        };
        state.is_valid().then_some(state)
    }

    fn identity_words(&self, words: &mut Vec<u64>) {
        words.extend([self.window_s.to_bits(), self.therms_per_m3.to_bits()]);
    }

    fn ports(&self) -> &[PortSpec] {
        &self.ports
    }

    fn class(&self) -> Class {
        Class::Smooth
    }

    fn stored_energy_j(
        &self,
        _state: &UtilityDemandMeterState,
    ) -> Result<f64, KitchenElementError> {
        Ok(0.0)
    }

    fn end_of_step(&self, _port: usize) -> EndOfStep {
        EndOfStep::Untold
    }

    fn propose(
        &self,
        old: &UtilityDemandMeterState,
        dt_s: f64,
        inputs: &[f64],
        new: &mut UtilityDemandMeterState,
        outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<Proposal, KitchenElementError> {
        cx.checkpoint()?;
        positive("dt_s [s]", dt_s)?;
        check_len("inputs", inputs.len(), 2)?;
        check_len("outputs", outputs.len(), 5)?;
        if !old.is_valid() {
            return Err(KitchenElementError::Parameter {
                name: "old UtilityDemandMeterState",
                value: old.peak_demand_kw,
            });
        }
        let power_kw = non_negative("electric_power_kw [kW]", inputs[0])?;
        let gas_m3_s = non_negative("gas_flow_m3_s [m^3/s]", inputs[1])?;

        let reading = self.read_window(old, dt_s, power_kw)?;
        let rolling_demand_kw = reading.rolling_kw;
        let peak_demand_kw = reading.peak_kw;
        let cumulative_kwh = finite(
            "cumulative_kwh [kWh]",
            old.cumulative_kwh + power_kw * (dt_s / 3600.0),
        )?;
        let cumulative_gas_m3 = finite(
            "cumulative_gas_m3 [m^3]",
            old.cumulative_gas_m3 + gas_m3_s * dt_s,
        )?;
        let cumulative_gas_therms = finite(
            "cumulative_gas_therms [therms]",
            cumulative_gas_m3 * self.therms_per_m3,
        )?;

        *new = UtilityDemandMeterState {
            window_segments: self.retain_window(old, dt_s, power_kw),
            rolling_demand_kw,
            peak_demand_kw,
            cumulative_kwh,
            cumulative_gas_m3,
            cumulative_gas_therms,
        };
        outputs[0] = rolling_demand_kw;
        outputs[1] = peak_demand_kw;
        outputs[2] = cumulative_kwh;
        outputs[3] = cumulative_gas_m3;
        outputs[4] = cumulative_gas_therms;
        Ok(Proposal::Step(Receipt::lossless(0.0, 0.0)))
    }
}

impl PortTangent for UtilityDemandMeterComponent {
    fn jvp(
        &self,
        old: &UtilityDemandMeterState,
        dt_s: f64,
        inputs: &[f64],
        d_inputs: &[f64],
        d_outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), KitchenElementError> {
        cx.checkpoint()?;
        positive("dt_s [s]", dt_s)?;
        check_len("inputs", inputs.len(), 2)?;
        check_len("d_inputs", d_inputs.len(), 2)?;
        check_len("d_outputs", d_outputs.len(), 5)?;
        if !old.is_valid() {
            return Err(KitchenElementError::Parameter {
                name: "old UtilityDemandMeterState",
                value: old.peak_demand_kw,
            });
        }
        let power_kw = non_negative("electric_power_kw [kW]", inputs[0])?;
        non_negative("gas_flow_m3_s [m^3/s]", inputs[1])?;
        inputs_finite(d_inputs)?;

        let reading = self.read_window(old, dt_s, power_kw)?;
        let w_frac = dt_s.min(self.window_s) / self.window_s;
        let d_roll = finite("d_rolling_kw", w_frac * d_inputs[0])?;
        d_outputs[0] = d_roll;
        d_outputs[1] = finite("d_peak_kw", reading.peak_fraction * d_inputs[0])?;
        d_outputs[2] = finite("d_kwh", (dt_s / 3600.0) * d_inputs[0])?;
        d_outputs[3] = finite("d_gas_m3", dt_s * d_inputs[1])?;
        d_outputs[4] = finite("d_gas_therms", dt_s * self.therms_per_m3 * d_inputs[1])?;
        Ok(())
    }

    fn vjp(
        &self,
        old: &UtilityDemandMeterState,
        dt_s: f64,
        inputs: &[f64],
        bar_outputs: &[f64],
        bar_inputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), KitchenElementError> {
        cx.checkpoint()?;
        positive("dt_s [s]", dt_s)?;
        check_len("inputs", inputs.len(), 2)?;
        check_len("bar_outputs", bar_outputs.len(), 5)?;
        check_len("bar_inputs", bar_inputs.len(), 2)?;
        if !old.is_valid() {
            return Err(KitchenElementError::Parameter {
                name: "old UtilityDemandMeterState",
                value: old.peak_demand_kw,
            });
        }
        let power_kw = non_negative("electric_power_kw [kW]", inputs[0])?;
        non_negative("gas_flow_m3_s [m^3/s]", inputs[1])?;
        inputs_finite(bar_outputs)?;

        let reading = self.read_window(old, dt_s, power_kw)?;
        let w_frac = dt_s.min(self.window_s) / self.window_s;
        bar_inputs[0] = finite(
            "bar power_kw",
            w_frac * bar_outputs[0]
                + reading.peak_fraction * bar_outputs[1]
                + (dt_s / 3600.0) * bar_outputs[2],
        )?;
        bar_inputs[1] = finite(
            "bar gas_m3_s",
            dt_s * (bar_outputs[3] + self.therms_per_m3 * bar_outputs[4]),
        )?;
        Ok(())
    }
}

// ===========================================================================
// 9. GasManifoldComponent (3/4"-2" Darcy-Weisbach NG & LPG header)
// ===========================================================================

/// Commercial kitchen fuel-gas preset defining physical properties and standard
/// supply / appliance-regulator pressures.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GasFuel {
    /// Natural gas: 7" W.C. supply regulated to 4" W.C. appliance manifold.
    NaturalGas,
    /// Propane LPG: 11" W.C. supply regulated to 10" W.C. appliance manifold.
    PropaneLpg,
}

impl GasFuel {
    /// Standard gas density at manifold conditions [kg/m^3].
    #[must_use]
    pub const fn density_kg_m3(self) -> f64 {
        match self {
            Self::NaturalGas => 0.717,
            Self::PropaneLpg => 1.882,
        }
    }

    /// Standard dynamic viscosity [Pa s].
    #[must_use]
    pub const fn viscosity_pa_s(self) -> f64 {
        match self {
            Self::NaturalGas => 1.10e-5,
            Self::PropaneLpg => 8.20e-6,
        }
    }

    /// Higher heating value [J/m^3].
    #[must_use]
    pub const fn hhv_j_m3(self) -> f64 {
        match self {
            Self::NaturalGas => 38.3e6,
            Self::PropaneLpg => 93.2e6,
        }
    }

    /// Nominal upstream supply pressure [inches W.C.].
    #[must_use]
    pub const fn default_supply_wc(self) -> f64 {
        match self {
            Self::NaturalGas => 7.0,
            Self::PropaneLpg => 11.0,
        }
    }

    /// Nominal appliance manifold regulator setpoint [inches W.C.].
    #[must_use]
    pub const fn default_regulator_wc(self) -> f64 {
        match self {
            Self::NaturalGas => 4.0,
            Self::PropaneLpg => 10.0,
        }
    }
}

/// Accepted state of [`GasManifoldComponent`].
#[derive(Debug, Clone, PartialEq)]
pub struct GasManifoldState {
    /// Regulated manifold gauge pressure delivered to burners [Pa].
    pub manifold_pressure_pa: f64,
    /// Darcy-Weisbach friction pressure drop along the supply header [Pa].
    pub header_pressure_drop_pa: f64,
    /// Total volumetric gas flow across all open branches [m^3/s].
    pub total_flow_m3_s: f64,
    /// Cumulative volumetric gas delivered [m^3].
    pub cumulative_gas_m3: f64,
    /// Fractional burner thermal-input droop `1 - sqrt(P_manifold / P_reg)` in `[0, 1]`.
    pub btu_droop_fraction: f64,
}

impl GasManifoldState {
    /// Initial zero-flow state at `regulator_setpoint_wc` [inches W.C.].
    pub fn quiescent(regulator_setpoint_wc: f64) -> Result<Self, KitchenElementError> {
        let p_wc = positive("regulator_setpoint_wc [in W.C.]", regulator_setpoint_wc)?;
        Ok(Self {
            manifold_pressure_pa: p_wc * INCHES_WC_TO_PA,
            header_pressure_drop_pa: 0.0,
            total_flow_m3_s: 0.0,
            cumulative_gas_m3: 0.0,
            btu_droop_fraction: 0.0,
        })
    }

    fn is_valid(&self) -> bool {
        self.manifold_pressure_pa.is_finite()
            && self.manifold_pressure_pa >= 0.0
            && self.header_pressure_drop_pa.is_finite()
            && self.header_pressure_drop_pa >= 0.0
            && self.total_flow_m3_s.is_finite()
            && self.total_flow_m3_s >= 0.0
            && self.cumulative_gas_m3.is_finite()
            && self.cumulative_gas_m3 >= 0.0
            && (0.0..=1.0).contains(&self.btu_droop_fraction)
    }
}

/// Commercial 3/4"–2" gas supply header with Darcy-Weisbach friction pressure
/// drop (Haaland turbulent / Hagen-Poiseuille laminar with smooth transition)
/// feeding an appliance pressure regulator and parallel burner valves.
///
/// Naturally predicts monotonic header pressure drop and real burner BTU droop
/// when multiple parallel burners, charbroilers, and fryers open simultaneously.
///
/// Ports:
/// - `valves`: `SignalIn` width `N` (valve opening fraction `u_i in [0, 1]` per branch)
/// - `manifold`: `SignalOut` width `4 + N` (`[manifold_pressure_wc, header_drop_wc, total_flow_m3_s, total_thermal_power_w, branch_power_w_0..N]`)
#[derive(Debug, Clone)]
pub struct GasManifoldComponent {
    fuel: GasFuel,
    supply_pressure_pa: f64,
    regulator_setpoint_pa: f64,
    header_diameter_m: f64,
    header_length_m: f64,
    roughness_m: f64,
    branch_orifice_kv: Vec<f64>,
    ports: [PortSpec; 2],
}

impl GasManifoldComponent {
    /// Construct a commercial gas manifold using standard fuel-gas supply &
    /// regulator pressures (`7" -> 4" W.C.` for NG, `11" -> 10" W.C.` for LPG).
    ///
    /// `branch_orifice_kv`: per-branch volumetric flow coefficient
    /// `Q_i = u_i * kv_i * sqrt(P_manifold_pa)` [m^3 / (s * Pa^(1/2))].
    pub fn standard(
        fuel: GasFuel,
        header_diameter_m: f64,
        header_length_m: f64,
        branch_orifice_kv: Vec<f64>,
    ) -> Result<Self, KitchenElementError> {
        Self::new(
            fuel,
            fuel.default_supply_wc(),
            fuel.default_regulator_wc(),
            header_diameter_m,
            header_length_m,
            4.5e-5, // commercial Schedule 40 black steel roughness [m]
            branch_orifice_kv,
        )
    }

    /// Construct a fully parameterized gas header & manifold.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        fuel: GasFuel,
        supply_pressure_wc: f64,
        regulator_setpoint_wc: f64,
        header_diameter_m: f64,
        header_length_m: f64,
        roughness_m: f64,
        branch_orifice_kv: Vec<f64>,
    ) -> Result<Self, KitchenElementError> {
        let p_sup = positive("supply_pressure_wc [in W.C.]", supply_pressure_wc)? * INCHES_WC_TO_PA;
        let p_reg =
            positive("regulator_setpoint_wc [in W.C.]", regulator_setpoint_wc)? * INCHES_WC_TO_PA;
        if p_reg > p_sup {
            return Err(KitchenElementError::Parameter {
                name: "regulator_setpoint_wc cannot exceed supply_pressure_wc",
                value: regulator_setpoint_wc,
            });
        }
        let d = positive("header_diameter_m [m]", header_diameter_m)?;
        let len = positive("header_length_m [m]", header_length_m)?;
        let eps = non_negative("roughness_m [m]", roughness_m)?;
        if branch_orifice_kv.is_empty() {
            return Err(KitchenElementError::Parameter {
                name: "branch_orifice_kv must be non-empty",
                value: 0.0,
            });
        }
        for &kv in &branch_orifice_kv {
            positive("branch_orifice_kv", kv)?;
        }
        let n = branch_orifice_kv.len();
        Ok(Self {
            fuel,
            supply_pressure_pa: p_sup,
            regulator_setpoint_pa: p_reg,
            header_diameter_m: d,
            header_length_m: len,
            roughness_m: eps,
            branch_orifice_kv,
            ports: [
                signal_in_port("valves", n)?,
                signal_out_port("manifold", 4 + n)?,
            ],
        })
    }

    /// Darcy-Weisbach friction factor `f_D(Re, eps/D)` using `fs_math::det`
    /// only (Hagen-Poiseuille laminar, Haaland turbulent, smooth Hermite blend
    /// across transitional `Re in [2300, 4000]`).
    fn darcy_friction_factor(&self, re: f64) -> f64 {
        let rel_rough = self.roughness_m / self.header_diameter_m;
        let f_lam = |r: f64| 64.0 / r.max(1.0);
        let f_turb = |r: f64| {
            let term = det::pow(rel_rough / 3.7, 1.11) + 6.9 / r.max(1.0);
            let log10_term = det::ln(term) / det::ln(10.0);
            let inv_sqrt_f = -1.8 * log10_term;
            if inv_sqrt_f > 1.0e-6 {
                1.0 / (inv_sqrt_f * inv_sqrt_f)
            } else {
                0.1
            }
        };
        if re <= 2300.0 {
            f_lam(re)
        } else if re >= 4000.0 {
            f_turb(re)
        } else {
            let t = (re - 2300.0) / 1700.0;
            let w = t * t * (3.0 - 2.0 * t);
            (1.0 - w) * f_lam(re) + w * f_turb(re)
        }
    }

    /// Darcy-Weisbach header friction pressure drop [Pa] at volumetric flow `q_m3_s >= 0`.
    #[must_use]
    pub fn header_pressure_drop_pa(&self, q_m3_s: f64) -> f64 {
        if !(q_m3_s.is_finite() && q_m3_s > 0.0) {
            return 0.0;
        }
        let area = 0.25 * PI * self.header_diameter_m * self.header_diameter_m;
        let vel = q_m3_s / area;
        let rho = self.fuel.density_kg_m3();
        let mu = self.fuel.viscosity_pa_s();
        let re = rho * vel * self.header_diameter_m / mu;
        if re < 1.0e-9 {
            // Exact creeping Hagen-Poiseuille limit: dP = 128 * mu * L * Q / (pi * D^4)
            let d2 = self.header_diameter_m * self.header_diameter_m;
            return 128.0 * mu * self.header_length_m * q_m3_s / (PI * d2 * d2);
        }
        let f_d = self.darcy_friction_factor(re);
        f_d * (self.header_length_m / self.header_diameter_m) * (0.5 * rho * vel * vel)
    }

    /// Solve the coupled monotone Darcy-Weisbach + regulator + orifice balance:
    /// `Q = K_eff * sqrt(min(P_reg, max(P_supply - dP_pipe(Q), 0)))`.
    ///
    /// Returns `(q_total_m3_s, p_manifold_pa, dp_header_pa)`.
    fn solve_operating_point(&self, k_eff: f64) -> (f64, f64, f64) {
        if k_eff <= 0.0 {
            return (0.0, self.regulator_setpoint_pa, 0.0);
        }
        // Check first if the regulator holds full setpoint pressure:
        let q_regulated = k_eff * det::sqrt(self.regulator_setpoint_pa);
        let dp_at_reg = self.header_pressure_drop_pa(q_regulated);
        if self.supply_pressure_pa - dp_at_reg >= self.regulator_setpoint_pa {
            return (q_regulated, self.regulator_setpoint_pa, dp_at_reg);
        }
        // Header pressure drops below regulator setpoint -> regulator wide open;
        // solve monotone root F(Q) = Q - K_eff * sqrt(max(P_sup - dP(Q), 0)) = 0
        // on `[0, q_regulated]` where F(0) <= 0 and F(q_regulated) > 0.
        let mut lo = 0.0_f64;
        let mut hi = q_regulated;
        for _ in 0..80 {
            let mid = 0.5 * (lo + hi);
            let p_in = (self.supply_pressure_pa - self.header_pressure_drop_pa(mid)).max(0.0);
            let rhs = k_eff * det::sqrt(p_in);
            if mid < rhs {
                lo = mid;
            } else {
                hi = mid;
            }
            if hi - lo <= 1.0e-14 * hi.max(1.0e-15) {
                break;
            }
        }
        let q = 0.5 * (lo + hi);
        let dp = self.header_pressure_drop_pa(q);
        let p_man = (self.supply_pressure_pa - dp)
            .min(self.regulator_setpoint_pa)
            .max(0.0);
        (q, p_man, dp)
    }

    fn effective_kv(&self, inputs: &[f64]) -> Result<f64, KitchenElementError> {
        check_len("inputs", inputs.len(), self.branch_orifice_kv.len())?;
        let mut k_eff = 0.0_f64;
        for (&u_raw, &kv) in inputs.iter().zip(&self.branch_orifice_kv) {
            let u = unit_interval("valve opening u", u_raw)?;
            k_eff = finite("effective_kv", k_eff + u * kv)?;
        }
        Ok(k_eff)
    }

    /// Fuel preset.
    #[must_use]
    pub fn fuel(&self) -> GasFuel {
        self.fuel
    }

    /// Regulated setpoint pressure [inches W.C.].
    #[must_use]
    pub fn regulator_setpoint_wc(&self) -> f64 {
        self.regulator_setpoint_pa / INCHES_WC_TO_PA
    }
}

impl Component for GasManifoldComponent {
    type State = GasManifoldState;
    type Error = KitchenElementError;

    const STATE_CHARTER: Option<StateIdentityCharterV2> = Some(StateIdentityCharterV2 {
        owner: "fs-system::elements::kitchen::GasManifoldComponent",
        state_family: "gas-manifold",
        schema_grammar: "manifold_pressure_pa f64; header_pressure_drop_pa f64; total_flow_m3_s f64; cumulative_gas_m3 f64; btu_droop_fraction f64",
        codec_grammar: "five u64 words: IEEE-754 bits in schema order",
        codec_version: 1,
    });

    fn encode_state(&self, state: &GasManifoldState, words: &mut Vec<u64>) -> bool {
        if !state.is_valid() {
            return false;
        }
        words.extend([
            state.manifold_pressure_pa.to_bits(),
            state.header_pressure_drop_pa.to_bits(),
            state.total_flow_m3_s.to_bits(),
            state.cumulative_gas_m3.to_bits(),
            state.btu_droop_fraction.to_bits(),
        ]);
        true
    }

    fn decode_state(&self, words: &[u64]) -> Option<GasManifoldState> {
        let &[pm, dp, q, cum, droop] = words else {
            return None;
        };
        let state = GasManifoldState {
            manifold_pressure_pa: f64::from_bits(pm),
            header_pressure_drop_pa: f64::from_bits(dp),
            total_flow_m3_s: f64::from_bits(q),
            cumulative_gas_m3: f64::from_bits(cum),
            btu_droop_fraction: f64::from_bits(droop),
        };
        state.is_valid().then_some(state)
    }

    fn identity_words(&self, words: &mut Vec<u64>) {
        words.extend([
            match self.fuel {
                GasFuel::NaturalGas => 1_u64,
                GasFuel::PropaneLpg => 2_u64,
            },
            self.supply_pressure_pa.to_bits(),
            self.regulator_setpoint_pa.to_bits(),
            self.header_diameter_m.to_bits(),
            self.header_length_m.to_bits(),
            self.roughness_m.to_bits(),
            self.branch_orifice_kv.len() as u64,
        ]);
        for &kv in &self.branch_orifice_kv {
            words.push(kv.to_bits());
        }
    }

    fn ports(&self) -> &[PortSpec] {
        &self.ports
    }

    fn class(&self) -> Class {
        Class::Smooth
    }

    fn stored_energy_j(&self, _state: &GasManifoldState) -> Result<f64, KitchenElementError> {
        Ok(0.0)
    }

    fn end_of_step(&self, _port: usize) -> EndOfStep {
        EndOfStep::Untold
    }

    fn propose(
        &self,
        old: &GasManifoldState,
        dt_s: f64,
        inputs: &[f64],
        new: &mut GasManifoldState,
        outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<Proposal, KitchenElementError> {
        cx.checkpoint()?;
        positive("dt_s [s]", dt_s)?;
        let n = self.branch_orifice_kv.len();
        check_len("outputs", outputs.len(), 4 + n)?;
        if !old.is_valid() {
            return Err(KitchenElementError::Parameter {
                name: "old GasManifoldState",
                value: old.manifold_pressure_pa,
            });
        }
        let k_eff = self.effective_kv(inputs)?;
        let (q_total, p_man, dp_header) = self.solve_operating_point(k_eff);
        let sqrt_p = det::sqrt(p_man);
        let hhv = self.fuel.hhv_j_m3();
        let total_power_w = finite("total_thermal_power_w [W]", q_total * hhv)?;
        let ratio = (p_man / self.regulator_setpoint_pa).clamp(0.0, 1.0);
        let droop = (1.0 - det::sqrt(ratio)).clamp(0.0, 1.0);
        let cum_gas = finite(
            "cumulative_gas_m3 [m^3]",
            old.cumulative_gas_m3 + q_total * dt_s,
        )?;

        *new = GasManifoldState {
            manifold_pressure_pa: p_man,
            header_pressure_drop_pa: dp_header,
            total_flow_m3_s: q_total,
            cumulative_gas_m3: cum_gas,
            btu_droop_fraction: droop,
        };
        outputs[0] = p_man / INCHES_WC_TO_PA;
        outputs[1] = dp_header / INCHES_WC_TO_PA;
        outputs[2] = q_total;
        outputs[3] = total_power_w;
        for (idx, (&u, &kv)) in inputs.iter().zip(&self.branch_orifice_kv).enumerate() {
            outputs[4 + idx] = finite("branch_power_w [W]", u * kv * sqrt_p * hhv)?;
        }
        Ok(Proposal::Step(Receipt::lossless(0.0, 0.0)))
    }
}

impl PortTangent for GasManifoldComponent {
    fn jvp(
        &self,
        old: &GasManifoldState,
        dt_s: f64,
        inputs: &[f64],
        d_inputs: &[f64],
        d_outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), KitchenElementError> {
        cx.checkpoint()?;
        positive("dt_s [s]", dt_s)?;
        let n = self.branch_orifice_kv.len();
        check_len("d_inputs", d_inputs.len(), n)?;
        check_len("d_outputs", d_outputs.len(), 4 + n)?;
        if !old.is_valid() {
            return Err(KitchenElementError::Parameter {
                name: "old GasManifoldState",
                value: old.manifold_pressure_pa,
            });
        }
        inputs_finite(d_inputs)?;
        let k_eff = self.effective_kv(inputs)?;
        let dk_eff: f64 = d_inputs
            .iter()
            .zip(&self.branch_orifice_kv)
            .map(|(&du, &kv)| du * kv)
            .sum();

        let (q, p_man, dp_header) = self.solve_operating_point(k_eff);
        let sqrt_p = det::sqrt(p_man);
        let hhv = self.fuel.hhv_j_m3();

        // Derivative of header drop w.r.t. Q via centered finite difference
        // on the smooth Darcy-Weisbach law.
        let dq_eps = (1.0e-6 * q).max(1.0e-10);
        let ddp_dq = if q > dq_eps {
            (self.header_pressure_drop_pa(q + dq_eps) - self.header_pressure_drop_pa(q - dq_eps))
                / (2.0 * dq_eps)
        } else {
            (self.header_pressure_drop_pa(q + dq_eps) - dp_header) / dq_eps
        };

        let in_droop =
            self.supply_pressure_pa - dp_header < self.regulator_setpoint_pa && p_man > 0.0;
        let (dq_dk, dp_man_dk) = if in_droop {
            // Q = K * sqrt(P_sup - dP(Q)) => dQ/dK = sqrt(P_man) / (1 + K * dP'(Q) / (2 * sqrt(P_man)))
            let denom = 1.0 + k_eff * ddp_dq / (2.0 * sqrt_p);
            let dq_dk = sqrt_p / denom.max(1.0e-12);
            (dq_dk, -ddp_dq * dq_dk)
        } else {
            (sqrt_p, 0.0)
        };

        let dq = finite("dQ", dq_dk * dk_eff)?;
        let dp_man = finite("dP_man", dp_man_dk * dk_eff)?;
        let ddp_hdr = finite("ddP_hdr", ddp_dq * dq)?;
        let d_sqrt_p = if sqrt_p > 1.0e-12 {
            dp_man / (2.0 * sqrt_p)
        } else {
            0.0
        };

        d_outputs[0] = dp_man / INCHES_WC_TO_PA;
        d_outputs[1] = ddp_hdr / INCHES_WC_TO_PA;
        d_outputs[2] = dq;
        d_outputs[3] = finite("dP_tot", dq * hhv)?;
        for (idx, ((&u, &du), &kv)) in inputs
            .iter()
            .zip(d_inputs)
            .zip(&self.branch_orifice_kv)
            .enumerate()
        {
            d_outputs[4 + idx] = finite("d_branch_power", kv * hhv * (du * sqrt_p + u * d_sqrt_p))?;
        }
        Ok(())
    }

    fn vjp(
        &self,
        old: &GasManifoldState,
        dt_s: f64,
        inputs: &[f64],
        bar_outputs: &[f64],
        bar_inputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), KitchenElementError> {
        cx.checkpoint()?;
        positive("dt_s [s]", dt_s)?;
        let n = self.branch_orifice_kv.len();
        check_len("bar_outputs", bar_outputs.len(), 4 + n)?;
        check_len("bar_inputs", bar_inputs.len(), n)?;
        inputs_finite(bar_outputs)?;
        // Evaluate exact VJP via unit-basis columns of the linear JVP map
        // (guaranteed exact adjoint of `jvp` for any N).
        let mut e_in = vec![0.0; n];
        let mut col_out = vec![0.0; 4 + n];
        for col in 0..n {
            e_in[col] = 1.0;
            self.jvp(old, dt_s, inputs, &e_in, &mut col_out, cx)?;
            e_in[col] = 0.0;
            let dot: f64 = col_out
                .iter()
                .zip(bar_outputs)
                .map(|(&dy, &by)| dy * by)
                .sum();
            bar_inputs[col] = finite("bar u", dot)?;
        }
        Ok(())
    }
}
