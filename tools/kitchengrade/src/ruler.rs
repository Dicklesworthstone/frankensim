//! Dual repeatability rulers, conservation residual ruler, raw-SI zero-peak-normalization
//! enforcement, and explicit red grader refusals for `kitchengrade`.

use std::collections::BTreeMap;

/// Default `KQ0` relative conservation residual ceiling (`< 1e-9` per plan §6.1).
pub const DEFAULT_KQ0_CONSERVATION_LIMIT: f64 = 1e-9;

/// Minimum allowed camera unoccluded visibility fraction (`70%` per plan §6.1 & §8.3).
pub const MIN_CAMERA_VISIBILITY_FRACTION: f64 = 0.70;

/// Physical Kelvin envelope outside which a thermal probe is treated as detached/faulted.
pub const MIN_PHYSICAL_TEMP_K: f64 = 190.0;
/// Upper Kelvin envelope for commercial kitchen thermal probes.
pub const MAX_PHYSICAL_TEMP_K: f64 = 1200.0;

/// Raw coherent SI physical units permitted on graded telemetry traces.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SiUnit {
    /// Temperature in Kelvin `[K]`.
    Kelvin,
    /// Power in Watts `[W]`.
    Watt,
    /// Pressure in Pascals `[Pa]`.
    Pascal,
    /// Mass in kilograms `[kg]`.
    Kilogram,
    /// Mass flow rate `[kg/s]`.
    KilogramPerSecond,
    /// Volumetric flow rate `[m^3/s]`.
    CubicMeterPerSecond,
    /// Relative humidity ratio in `[0, 1]` `[RH]`.
    RelativeHumidity,
    /// Time in seconds `[s]`.
    Second,
    /// Energy in Joules `[J]`.
    Joule,
    /// Dimensionless physical ratio (e.g. IoU or capture fraction).
    Dimensionless,
}

impl SiUnit {
    /// Canonical SI unit symbol.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Kelvin => "K",
            Self::Watt => "W",
            Self::Pascal => "Pa",
            Self::Kilogram => "kg",
            Self::KilogramPerSecond => "kg/s",
            Self::CubicMeterPerSecond => "m^3/s",
            Self::RelativeHumidity => "RH",
            Self::Second => "s",
            Self::Joule => "J",
            Self::Dimensionless => "1",
        }
    }

    /// Parse a strict SI unit tag; refuses rescaled/normalized tags like `"normalized"` or `"pct_peak"`.
    pub fn parse_strict(raw: &str) -> Result<Self, GraderRefusal> {
        match raw {
            "K" => Ok(Self::Kelvin),
            "W" => Ok(Self::Watt),
            "Pa" => Ok(Self::Pascal),
            "kg" => Ok(Self::Kilogram),
            "kg/s" => Ok(Self::KilogramPerSecond),
            "m^3/s" => Ok(Self::CubicMeterPerSecond),
            "RH" => Ok(Self::RelativeHumidity),
            "s" => Ok(Self::Second),
            "J" => Ok(Self::Joule),
            "1" => Ok(Self::Dimensionless),
            other => Err(GraderRefusal::new(
                RefusalCode::PeakNormalizedTraceDetected,
                format!(
                    "non-SI or rescaled unit {other:?} refused; zero-peak-normalization rule \
                     requires raw SI units (K, W, Pa, kg, kg/s, m^3/s, RH, s, J, 1)"
                ),
            )),
        }
    }
}

/// The Kitchen Ruler physical metrics: the ten of plan §6.2 / bead KM8.1, then the two of an
/// appliance cooking test (ASTM F1361's heavy load: production capacity and cooking-energy
/// efficiency), then a hood test's capture-and-containment exhaust rate (ASTM F1704). New kinds
/// go at the end, so the order (and so the primary metric) of every existing request is
/// unchanged. Lower error value is always better across every metric.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum MetricKind {
    /// Core temperature trace RMSE `[C]` (= `[K]` delta).
    CoreRmseC,
    /// Surface temperature trace RMSE `[C]` (= `[K]` delta).
    SurfaceRmseC,
    /// Appliance recovery time absolute error `[s]`.
    RecoveryTimeS,
    /// Cook/moisture yield loss absolute error `[pct]`.
    YieldLossPct,
    /// Cumulative energy consumption absolute error `[kWh]`.
    EnergyKwh,
    /// Crust crispness sog-out duration absolute error `[min]`.
    SogOutMin,
    /// Walk-in cooler peak air excursion absolute error `[F]` delta.
    WalkinPeakF,
    /// Type I/II exhaust hood capture efficiency absolute error `[pct]`.
    HoodCapturePct,
    /// Commissary dock-out P90 makespan absolute error `[min]`.
    DockOutP90Min,
    /// 4K virtual-frustum occupancy IoU gap (`|iou_cand - iou_ref|`, dimensionless).
    OccupancyIou,
    /// Appliance production capacity (food cooked per hour at the test's end point) absolute
    /// error `[kg/h]`.
    ProductionCapacityKgH,
    /// Appliance cooking-energy efficiency (energy to food over energy in) absolute error `[pct]`
    /// (percentage points).
    CookingEfficiencyPct,
    /// Hood capture-and-containment exhaust rate (the least exhaust at which the hood captures
    /// and contains the appliance's plume, ASTM F1704) absolute error `[cfm]`.
    CaptureExhaustCfm,
}

impl MetricKind {
    /// Canonical metric name matching plan §6.2 and bead KM8.1.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::CoreRmseC => "core_rmse_c",
            Self::SurfaceRmseC => "surface_rmse_c",
            Self::RecoveryTimeS => "recovery_time_s",
            Self::YieldLossPct => "yield_loss_pct",
            Self::EnergyKwh => "energy_kwh",
            Self::SogOutMin => "sog_out_min",
            Self::WalkinPeakF => "walkin_peak_f",
            Self::HoodCapturePct => "hood_capture_pct",
            Self::DockOutP90Min => "dock_out_p90_min",
            Self::OccupancyIou => "occupancy_iou",
            Self::ProductionCapacityKgH => "production_capacity_kg_h",
            Self::CookingEfficiencyPct => "cooking_efficiency_pct",
            Self::CaptureExhaustCfm => "capture_exhaust_cfm",
        }
    }

    /// Display unit of the graded error metric.
    #[must_use]
    pub const fn error_unit(self) -> &'static str {
        match self {
            Self::CoreRmseC | Self::SurfaceRmseC => "K",
            Self::RecoveryTimeS => "s",
            Self::YieldLossPct | Self::HoodCapturePct | Self::CookingEfficiencyPct => "pct",
            Self::EnergyKwh => "kWh",
            Self::SogOutMin | Self::DockOutP90Min => "min",
            Self::WalkinPeakF => "degF",
            Self::OccupancyIou => "1",
            Self::ProductionCapacityKgH => "kg/h",
            Self::CaptureExhaustCfm => "cfm",
        }
    }
}

/// Explicit red grader refusal codes (never silently dropped).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum RefusalCode {
    /// Thermal probe detached, open-circuit, out of physical envelope, or unphysical slew spike.
    ProbeDetached,
    /// Unoccluded 4K camera visibility dropped below 70%.
    CameraOccludedBelow70Pct,
    /// Digital scale tare drift exceeded allowable mass uncertainty.
    ScaleTareDrift,
    /// Holdout scenario leaked into calibration window or calibration ID set.
    HoldoutLeakageDetected,
    /// Trace was peak-normalized, rescaled, or lacked raw SI physical units.
    PeakNormalizedTraceDetected,
    /// Holdout manifest violated the >= 25% permanently locked holdout rule.
    HoldoutPartitionViolation,
    /// Non-finite number, empty trace, mismatched timestamp grid, or malformed ruler.
    NonFiniteOrInvalidInput,
}

impl RefusalCode {
    /// Exact PascalCase wire code matching bead KM8.1 specification.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ProbeDetached => "ProbeDetached",
            Self::CameraOccludedBelow70Pct => "CameraOccludedBelow70Pct",
            Self::ScaleTareDrift => "ScaleTareDrift",
            Self::HoldoutLeakageDetected => "HoldoutLeakageDetected",
            Self::PeakNormalizedTraceDetected => "PeakNormalizedTraceDetected",
            Self::HoldoutPartitionViolation => "HoldoutPartitionViolation",
            Self::NonFiniteOrInvalidInput => "NonFiniteOrInvalidInput",
        }
    }
}

/// One typed red grader refusal with diagnostic context.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GraderRefusal {
    /// Machine-readable refusal code.
    pub code: RefusalCode,
    /// Human-readable reason explaining why grading refused.
    pub detail: String,
}

impl GraderRefusal {
    /// Construct a typed grader refusal.
    #[must_use]
    pub fn new(code: RefusalCode, detail: impl Into<String>) -> Self {
        Self {
            code,
            detail: detail.into(),
        }
    }
}

/// Dual repeatability ruler for a single physical metric.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RepeatabilityRuler {
    /// Repeat-trial physical spread of the exact same recipe/appliance/menu (tighter bound).
    pub strict_bound: Option<f64>,
    /// Cross-load / cross-day physical spread across neighboring loads or days (wider bound).
    pub loose_bound: Option<f64>,
}

/// Verdict for one metric evaluated against its dual repeatability ruler.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RulerVerdict {
    /// Inside repeat-trial strict repeatability (`error <= strict`).
    Inside,
    /// Outside strict repeatability, inside cross-load/day loose repeatability.
    LooseOnly,
    /// Worse than the applicable repeatability ruler(s).
    Outside,
    /// No repeatability ruler is available for this metric (honest ungraded signal).
    NoRuler,
}

impl RulerVerdict {
    /// Stable canonical wire string matching bead KM8.1.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Inside => "inside",
            Self::LooseOnly => "loose-only",
            Self::Outside => "outside",
            Self::NoRuler => "no-ruler",
        }
    }
}

impl RepeatabilityRuler {
    /// Validate ruler bounds and classify a non-negative finite `error`.
    pub fn evaluate(self, metric: MetricKind, error: f64) -> Result<RulerVerdict, GraderRefusal> {
        if !error.is_finite() || error < 0.0 {
            return Err(GraderRefusal::new(
                RefusalCode::NonFiniteOrInvalidInput,
                format!(
                    "metric {} error {error} must be finite and >= 0",
                    metric.as_str()
                ),
            ));
        }
        if let Some(s) = self.strict_bound
            && (!s.is_finite() || s < 0.0)
        {
            return Err(GraderRefusal::new(
                RefusalCode::NonFiniteOrInvalidInput,
                format!(
                    "metric {} strict_bound {s} must be finite and >= 0",
                    metric.as_str()
                ),
            ));
        }
        if let Some(l) = self.loose_bound
            && (!l.is_finite() || l < 0.0)
        {
            return Err(GraderRefusal::new(
                RefusalCode::NonFiniteOrInvalidInput,
                format!(
                    "metric {} loose_bound {l} must be finite and >= 0",
                    metric.as_str()
                ),
            ));
        }
        if let (Some(s), Some(l)) = (self.strict_bound, self.loose_bound)
            && l < s
        {
            return Err(GraderRefusal::new(
                RefusalCode::NonFiniteOrInvalidInput,
                format!(
                    "metric {} ruler invalid: loose_bound ({l}) < strict_bound ({s})",
                    metric.as_str()
                ),
            ));
        }
        let verdict = match (self.strict_bound, self.loose_bound) {
            (Some(s), Some(l)) => {
                if error <= s {
                    RulerVerdict::Inside
                } else if error <= l {
                    RulerVerdict::LooseOnly
                } else {
                    RulerVerdict::Outside
                }
            }
            (Some(s), None) => {
                if error <= s {
                    RulerVerdict::Inside
                } else {
                    RulerVerdict::Outside
                }
            }
            (None, Some(l)) => {
                if error <= l {
                    RulerVerdict::LooseOnly
                } else {
                    RulerVerdict::Outside
                }
            }
            (None, None) => RulerVerdict::NoRuler,
        };
        Ok(verdict)
    }

    /// Reference scale for dimensionless composite error normalization across heterogeneous metrics.
    #[must_use]
    pub fn normalization_scale(self) -> f64 {
        self.strict_bound
            .filter(|&v| v.is_finite() && v > 0.0)
            .or_else(|| self.loose_bound.filter(|&v| v.is_finite() && v > 0.0))
            .unwrap_or(1.0)
    }
}

/// Conservation residual ruler (`KQ0` energy/mass/elemental closure audit).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ConservationAudit {
    /// Relative energy balance defect `|Delta E - Q_net| / E_scale`.
    pub energy_residual_rel: f64,
    /// Relative total mass balance defect `|Delta M - m_net| / M_scale`.
    pub mass_residual_rel: f64,
    /// Optional relative elemental stoichiometry defect `||E * n_prod|| / scale`.
    pub elemental_residual_rel: Option<f64>,
    /// Maximum permissible `KQ0` relative residual (defaults to `1e-9`).
    pub kq0_limit: f64,
}

/// Evaluated result of the conservation residual ruler.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ConservationVerdict {
    /// Relative energy balance defect.
    pub energy_residual_rel: f64,
    /// Relative mass balance defect.
    pub mass_residual_rel: f64,
    /// Optional relative elemental balance defect.
    pub elemental_residual_rel: Option<f64>,
    /// Hard `KQ0` ceiling enforced.
    pub kq0_limit: f64,
    /// `true` iff all residuals are finite, non-negative, and `<= kq0_limit`.
    pub passed: bool,
}

impl ConservationAudit {
    /// Evaluate conservation closure fail-closed against `kq0_limit`.
    pub fn evaluate(self) -> Result<ConservationVerdict, GraderRefusal> {
        if !self.kq0_limit.is_finite() || self.kq0_limit <= 0.0 {
            return Err(GraderRefusal::new(
                RefusalCode::NonFiniteOrInvalidInput,
                format!("kq0_limit {} must be finite and > 0", self.kq0_limit),
            ));
        }
        if !self.energy_residual_rel.is_finite() || self.energy_residual_rel < 0.0 {
            return Err(GraderRefusal::new(
                RefusalCode::NonFiniteOrInvalidInput,
                format!(
                    "energy_residual_rel {} must be finite and >= 0",
                    self.energy_residual_rel
                ),
            ));
        }
        if !self.mass_residual_rel.is_finite() || self.mass_residual_rel < 0.0 {
            return Err(GraderRefusal::new(
                RefusalCode::NonFiniteOrInvalidInput,
                format!(
                    "mass_residual_rel {} must be finite and >= 0",
                    self.mass_residual_rel
                ),
            ));
        }
        if let Some(el) = self.elemental_residual_rel
            && (!el.is_finite() || el < 0.0)
        {
            return Err(GraderRefusal::new(
                RefusalCode::NonFiniteOrInvalidInput,
                format!("elemental_residual_rel {el} must be finite and >= 0"),
            ));
        }
        let elemental_ok = self
            .elemental_residual_rel
            .is_none_or(|el| el <= self.kq0_limit);
        let passed = self.energy_residual_rel <= self.kq0_limit
            && self.mass_residual_rel <= self.kq0_limit
            && elemental_ok;
        Ok(ConservationVerdict {
            energy_residual_rel: self.energy_residual_rel,
            mass_residual_rel: self.mass_residual_rel,
            elemental_residual_rel: self.elemental_residual_rel,
            kq0_limit: self.kq0_limit,
            passed,
        })
    }
}

/// A raw physical time-series trace in SI units (never peak-normalized).
#[derive(Debug, Clone, PartialEq)]
pub struct PhysicalTrace {
    /// Human/machine channel label (e.g., `"core_temp_k"`).
    pub label: String,
    /// Strictly monotonic timestamps in seconds `[s]`.
    pub timestamps_s: Vec<f64>,
    /// Measured or simulated physical values in `unit`.
    pub values: Vec<f64>,
    /// Coherent SI unit of `values`.
    pub unit: SiUnit,
    /// Must be `false`; `true` triggers immediate `PeakNormalizedTraceDetected` refusal.
    pub peak_normalized: bool,
}

/// Telemetry quality signals checked for physical sensor refusals.
#[derive(Debug, Clone, PartialEq)]
pub struct TelemetryHealth {
    /// Explicit probe-detachment hardware flag if set by data logger.
    pub probe_detached_flag: bool,
    /// Maximum physically admissible thermal probe slew rate `[K/s]` (default `25.0 K/s`).
    pub max_probe_slew_k_per_s: f64,
    /// Unoccluded 4K camera visibility fraction in `[0, 1]`, if camera parity is active.
    pub camera_visibility_fraction: Option<f64>,
    /// Pre/post digital scale tare drift `[kg]`, if mass/yield measurement is active.
    pub scale_tare_drift_kg: Option<f64>,
    /// Maximum admissible absolute scale tare drift `[kg]` (default `0.005 kg` = 5 g).
    pub max_scale_tare_drift_kg: f64,
}

impl Default for TelemetryHealth {
    fn default() -> Self {
        Self {
            probe_detached_flag: false,
            max_probe_slew_k_per_s: 25.0,
            camera_visibility_fraction: None,
            scale_tare_drift_kg: None,
            max_scale_tare_drift_kg: 0.005,
        }
    }
}

/// Validate a raw SI physical trace against peak-normalization, non-finite inputs, and
/// probe-detachment anomalies.
#[allow(clippy::too_many_lines)]
pub fn validate_raw_si_trace(
    trace: &PhysicalTrace,
    health: &TelemetryHealth,
    refusals: &mut Vec<GraderRefusal>,
) {
    if trace.peak_normalized {
        refusals.push(GraderRefusal::new(
            RefusalCode::PeakNormalizedTraceDetected,
            format!(
                "trace {:?} has peak_normalized=true; zero-peak-normalization rule forbids \
                 rescaled traces",
                trace.label
            ),
        ));
        return;
    }
    if trace.timestamps_s.is_empty() || trace.timestamps_s.len() != trace.values.len() {
        refusals.push(GraderRefusal::new(
            RefusalCode::NonFiniteOrInvalidInput,
            format!(
                "trace {:?} has empty or mismatched timestamps ({}) vs values ({})",
                trace.label,
                trace.timestamps_s.len(),
                trace.values.len()
            ),
        ));
        return;
    }

    for (i, (&t, &v)) in trace
        .timestamps_s
        .iter()
        .zip(trace.values.iter())
        .enumerate()
    {
        if !t.is_finite() || !v.is_finite() {
            refusals.push(GraderRefusal::new(
                RefusalCode::NonFiniteOrInvalidInput,
                format!(
                    "trace {:?} sample[{i}] has non-finite timestamp={t} or value={v}",
                    trace.label
                ),
            ));
            return;
        }
        if i > 0 && !(t > trace.timestamps_s[i - 1]) {
            refusals.push(GraderRefusal::new(
                RefusalCode::NonFiniteOrInvalidInput,
                format!(
                    "trace {:?} timestamps are not strictly increasing at index {i} ({} <= {})",
                    trace.label,
                    t,
                    trace.timestamps_s[i - 1]
                ),
            ));
            return;
        }
    }

    if trace.unit == SiUnit::Kelvin {
        // Detect rescaled [0, 1] or [-1, 1] normalized traces masquerading as Kelvin.
        let all_unit_band = trace.values.iter().all(|&v| (-1.5..=1.5).contains(&v));
        if all_unit_band {
            refusals.push(GraderRefusal::new(
                RefusalCode::PeakNormalizedTraceDetected,
                format!(
                    "Kelvin trace {:?} lies entirely within [-1.5, 1.5]; appears peak-normalized \
                     instead of raw physical Kelvin [{MIN_PHYSICAL_TEMP_K}, {MAX_PHYSICAL_TEMP_K}]",
                    trace.label
                ),
            ));
            return;
        }

        for (i, &temp_k) in trace.values.iter().enumerate() {
            if !(MIN_PHYSICAL_TEMP_K..=MAX_PHYSICAL_TEMP_K).contains(&temp_k) {
                refusals.push(GraderRefusal::new(
                    RefusalCode::ProbeDetached,
                    format!(
                        "Kelvin trace {:?} sample[{i}]={temp_k} K outside physical probe range \
                         [{MIN_PHYSICAL_TEMP_K}, {MAX_PHYSICAL_TEMP_K}] K",
                        trace.label
                    ),
                ));
                return;
            }
            if i > 0
                && health.max_probe_slew_k_per_s.is_finite()
                && health.max_probe_slew_k_per_s > 0.0
            {
                let dt = trace.timestamps_s[i] - trace.timestamps_s[i - 1];
                let slew = (temp_k - trace.values[i - 1]).abs() / dt;
                if slew > health.max_probe_slew_k_per_s {
                    refusals.push(GraderRefusal::new(
                        RefusalCode::ProbeDetached,
                        format!(
                            "Kelvin trace {:?} slew {slew:.3} K/s at sample[{i}] exceeds physical \
                             probe attachment limit {:.3} K/s",
                            trace.label, health.max_probe_slew_k_per_s
                        ),
                    ));
                    return;
                }
            }
        }
    } else if trace.unit == SiUnit::RelativeHumidity {
        for (i, &rh) in trace.values.iter().enumerate() {
            if !(0.0..=1.0).contains(&rh) {
                refusals.push(GraderRefusal::new(
                    RefusalCode::NonFiniteOrInvalidInput,
                    format!(
                        "RH trace {:?} sample[{i}]={rh} outside physical [0.0, 1.0] ratio",
                        trace.label
                    ),
                ));
                return;
            }
        }
    }
}

/// Evaluate non-trace sensor telemetry health flags (`ProbeDetached`,
/// `CameraOccludedBelow70Pct`, `ScaleTareDrift`).
pub fn check_telemetry_health(health: &TelemetryHealth, refusals: &mut Vec<GraderRefusal>) {
    if health.probe_detached_flag {
        refusals.push(GraderRefusal::new(
            RefusalCode::ProbeDetached,
            "telemetry logger flagged detached thermocouple probe".to_string(),
        ));
    }
    if let Some(vis) = health.camera_visibility_fraction
        && !(MIN_CAMERA_VISIBILITY_FRACTION..=1.0).contains(&vis)
    {
        refusals.push(GraderRefusal::new(
            RefusalCode::CameraOccludedBelow70Pct,
            format!(
                "unoccluded 4K camera visibility {vis:.4} is below required 0.70 threshold \
                 (or invalid)"
            ),
        ));
    }
    if let Some(drift) = health.scale_tare_drift_kg {
        if !health.max_scale_tare_drift_kg.is_finite() || health.max_scale_tare_drift_kg < 0.0 {
            refusals.push(GraderRefusal::new(
                RefusalCode::NonFiniteOrInvalidInput,
                format!(
                    "max_scale_tare_drift_kg {} must be finite and >= 0",
                    health.max_scale_tare_drift_kg
                ),
            ));
        } else if !drift.is_finite() || drift.abs() > health.max_scale_tare_drift_kg {
            refusals.push(GraderRefusal::new(
                RefusalCode::ScaleTareDrift,
                format!(
                    "scale tare drift {drift:.6} kg exceeds maximum allowed {:.6} kg",
                    health.max_scale_tare_drift_kg
                ),
            ));
        }
    }
}

/// Compute root-mean-square error between two aligned physical series.
pub fn compute_rmse(candidate: &[f64], reference: &[f64]) -> Result<f64, GraderRefusal> {
    if candidate.is_empty() || candidate.len() != reference.len() {
        return Err(GraderRefusal::new(
            RefusalCode::NonFiniteOrInvalidInput,
            format!(
                "cannot compute RMSE on empty or mismatched series ({} vs {})",
                candidate.len(),
                reference.len()
            ),
        ));
    }
    let mut sum_sq = 0.0_f64;
    for (&c, &r) in candidate.iter().zip(reference.iter()) {
        if !c.is_finite() || !r.is_finite() {
            return Err(GraderRefusal::new(
                RefusalCode::NonFiniteOrInvalidInput,
                "non-finite sample encountered during RMSE calculation".to_string(),
            ));
        }
        let d = c - r;
        sum_sq += d * d;
    }
    let mse = sum_sq / (candidate.len() as f64);
    Ok(mse.sqrt())
}

/// Verify two timestamp grids match point-for-point within `1e-9 s`.
pub fn verify_timestamp_alignment(
    cand_t: &[f64],
    ref_t: &[f64],
    label: &str,
) -> Result<(), GraderRefusal> {
    if cand_t.len() != ref_t.len() {
        return Err(GraderRefusal::new(
            RefusalCode::NonFiniteOrInvalidInput,
            format!(
                "timestamp length mismatch for {label}: candidate={} reference={}",
                cand_t.len(),
                ref_t.len()
            ),
        ));
    }
    for (i, (&ct, &rt)) in cand_t.iter().zip(ref_t.iter()).enumerate() {
        if (ct - rt).abs() > 1e-9 {
            return Err(GraderRefusal::new(
                RefusalCode::NonFiniteOrInvalidInput,
                format!("timestamp misalignment for {label} at sample[{i}]: {ct} s vs {rt} s"),
            ));
        }
    }
    Ok(())
}

/// Evaluated error and dual-ruler verdict for one metric.
#[derive(Debug, Clone, PartialEq)]
pub struct MetricGrade {
    /// Metric kind.
    pub metric: MetricKind,
    /// Candidate physical error (`>= 0`, lower is better).
    pub candidate_error: f64,
    /// Dual repeatability ruler used.
    pub ruler: RepeatabilityRuler,
    /// Resulting dual-ruler verdict.
    pub verdict: RulerVerdict,
}

/// Compute normalized dimensionless composite error across an ordered metric map.
#[must_use]
pub fn composite_normalized_error(
    errors: &BTreeMap<MetricKind, f64>,
    rulers: &BTreeMap<MetricKind, RepeatabilityRuler>,
) -> f64 {
    if errors.is_empty() {
        return 0.0;
    }
    let mut total = 0.0_f64;
    for (metric, &err) in errors {
        let scale = rulers
            .get(metric)
            .copied()
            .unwrap_or(RepeatabilityRuler {
                strict_bound: None,
                loose_bound: None,
            })
            .normalization_scale();
        total += err / scale;
    }
    total / (errors.len() as f64)
}
