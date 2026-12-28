//! Photovoltaic module: the five-parameter single-diode circuit fitted to
//! a datasheet, over cell temperature and irradiance (FE B-W2-PV.1, FS-K16).
//!
//! `I = I_L - I_0 (exp(x/a) - 1) - x G_sh` with the junction voltage
//! `x = V + I R_s`. The parameters follow W. De Soto, S. A. Klein and
//! W. A. Beckman, "Improvement and validation of a model for photovoltaic
//! array performance", Solar Energy 80 (2006) 78-88:
//!
//! - `a = a_ref T/T_ref`;
//! - `I_L = (S/S_ref) (I_L,ref + alpha (T - T_ref))`;
//! - `I_0 = I_0,ref (T/T_ref)^3 exp(E_g,ref/(k T_ref) - E_g(T)/(k T))`, with
//!   `E_g(T) = E_g,ref (1 + c (T - T_ref))`;
//! - `G_sh = G_sh,ref S/S_ref`, and `R_s` constant.
//!
//! [`PvModule::fit`] finds the five reference parameters from the card's own
//! short-circuit, open-circuit and maximum-power points (a point and zero
//! slope of the power there) and its open-circuit temperature coefficient,
//! taken [`COEFFICIENT_STEP_K`] above the reference. When those would need a
//! negative shunt conductance, the ideal shunt is taken if the coefficient it
//! gives lies inside the card's own band; otherwise the card is refused.
//!
//! Every quantity is a function of `x` alone, so each characteristic point is
//! one bracketed root, found by bisection to adjacent floating-point values.
//! Its temperature and irradiance responses are exact derivatives of the same
//! equations.
//!
//! No claim: one operating state of identical, uniformly lit modules without
//! mismatch, bypass or blocking diodes, soiling, ageing or spectral shift.
//! The card states its data and the box they hold in; nothing is defaulted
//! and nothing outside the box is computed.

use crate::det;

/// Boltzmann's constant over the elementary charge [eV/K]; exact in the 2019 SI.
const BOLTZMANN_EV_PER_K: f64 = 1.380_649e-23 / 1.602_176_634e-19;
/// Where the fit imposes the open-circuit temperature coefficient, above the
/// reference temperature, as De Soto et al. do [K].
pub const COEFFICIENT_STEP_K: f64 = 10.0;
/// Range of ideality factors the fit searches.
const IDEALITY: [f64; 2] = [0.3, 3.0];
const IDEALITY_STEPS: u32 = 270;
const SERIES_STEPS: u32 = 64;

/// Cell temperature and irradiance.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PvCondition {
    /// Cell temperature [K].
    pub cell_temperature_k: f64,
    /// Irradiance on the module plane [W/m^2].
    pub irradiance_w_m2: f64,
}

/// The conditions a card's data hold in, each low then high.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PvValidity {
    /// Cell temperature [K].
    pub cell_temperature_k: [f64; 2],
    /// Irradiance [W/m^2].
    pub irradiance_w_m2: [f64; 2],
}

/// One module's data as its card states them.
#[derive(Debug, Clone, PartialEq)]
pub struct PvDatasheet {
    /// Cells in series between the terminals.
    pub cells_in_series: u32,
    /// The condition of the four points below.
    pub reference: PvCondition,
    /// Short-circuit current [A].
    pub isc_a: f64,
    /// Open-circuit voltage [V].
    pub voc_v: f64,
    /// Current at maximum power [A].
    pub imp_a: f64,
    /// Voltage at maximum power [V].
    pub vmp_v: f64,
    /// Temperature coefficient of the short-circuit current [A/K].
    pub alpha_isc_a_per_k: f64,
    /// Temperature coefficient of the open-circuit voltage [V/K], negative.
    pub beta_voc_v_per_k: f64,
    /// Half width of that coefficient's band [V/K]; `None` when the card
    /// states no spread.
    pub beta_voc_half_width_v_per_k: Option<f64>,
    /// Band gap of the cell material at the reference temperature [eV].
    pub band_gap_ev: f64,
    /// Relative change of the band gap per kelvin [1/K].
    pub band_gap_relative_per_k: f64,
    /// Where the data hold. Contains the reference condition.
    pub validity: PvValidity,
}

/// Why a module, state or array is not computed.
#[derive(Debug, Clone, PartialEq)]
pub enum PvError {
    /// A card value no module can have.
    InvalidCard {
        /// Field of [`PvDatasheet`].
        property: &'static str,
        /// What it has to satisfy.
        requirement: &'static str,
    },
    /// No physical parameters give the card's points and coefficient.
    NotRepresentable {
        /// What failed.
        reason: &'static str,
        /// The open-circuit coefficient of the nearest physical fit [V/K].
        nearest_beta_voc_v_per_k: Option<f64>,
    },
    /// A condition outside the card's box.
    OutOfValidity {
        /// `cell_temperature_k` or `irradiance_w_m2`.
        property: &'static str,
        /// The requested value.
        value: f64,
        /// The card's range.
        validity: [f64; 2],
    },
}

impl core::fmt::Display for PvError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::InvalidCard {
                property,
                requirement,
            } => write!(f, "card field {property}: {requirement}"),
            Self::NotRepresentable {
                reason,
                nearest_beta_voc_v_per_k,
            } => {
                write!(
                    f,
                    "the single-diode circuit cannot give this card: {reason}"
                )?;
                nearest_beta_voc_v_per_k.map_or(Ok(()), |beta| {
                    write!(
                        f,
                        "; its nearest fit has a coefficient of {beta} V/K for the open-circuit voltage"
                    )
                })
            }
            Self::OutOfValidity {
                property,
                value,
                validity: [lo, hi],
            } => write!(
                f,
                "{property} {value} is outside the card's validity box [{lo}, {hi}]"
            ),
        }
    }
}

impl std::error::Error for PvError {}

/// A quantity and its exact partial derivatives.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PvQuantity {
    /// The value, in the quantity's unit.
    pub value: f64,
    /// Change per kelvin of cell temperature at fixed irradiance.
    pub per_kelvin: f64,
    /// Change per W/m^2 of irradiance at fixed cell temperature.
    pub per_w_m2: f64,
}

impl PvQuantity {
    fn times(self, k: f64) -> Self {
        Self {
            value: k * self.value,
            per_kelvin: k * self.per_kelvin,
            per_w_m2: k * self.per_w_m2,
        }
    }

    fn product(a: Self, b: Self) -> Self {
        Self {
            value: a.value * b.value,
            per_kelvin: a.per_kelvin.mul_add(b.value, a.value * b.per_kelvin),
            per_w_m2: a.per_w_m2.mul_add(b.value, a.value * b.per_w_m2),
        }
    }
}

/// The characteristic points of a module, string or group in one condition.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PvPoint {
    /// Open-circuit voltage [V].
    pub voc_v: PvQuantity,
    /// Short-circuit current [A].
    pub isc_a: PvQuantity,
    /// Voltage at maximum power [V].
    pub vmp_v: PvQuantity,
    /// Current at maximum power [A].
    pub imp_a: PvQuantity,
    /// Maximum power [W].
    pub pmp_w: PvQuantity,
}

impl PvPoint {
    /// `modules` like this one in series, in `strings` like strings in
    /// parallel. Identical modules in one condition share voltage and current
    /// equally, so nothing is solved again.
    #[must_use]
    pub fn array(&self, modules: u32, strings: u32) -> Self {
        let (m, s) = (f64::from(modules), f64::from(strings));
        Self {
            voc_v: self.voc_v.times(m),
            isc_a: self.isc_a.times(s),
            vmp_v: self.vmp_v.times(m),
            imp_a: self.imp_a.times(s),
            pmp_w: self.pmp_w.times(m * s),
        }
    }
}

/// The open-circuit voltage of one module in a cold condition, both ways.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PvColdVoltage {
    /// The circuit's value and responses.
    pub circuit: PvQuantity,
    /// The card's straight line through its reference point [V]. It holds at
    /// the card's reference irradiance.
    pub linear_v: f64,
    /// Half width of either, from the coefficient's band times the distance
    /// from the reference temperature [V]; `None` when the card states none.
    pub half_width_v: Option<f64>,
}

/// The circuit's parameters in one condition, with their derivatives.
#[derive(Debug, Clone, Copy)]
struct Circuit {
    a: f64,
    photo: f64,
    saturation: f64,
    series: f64,
    shunt: f64,
}

impl Circuit {
    /// `I(x)`, `I'(x)` and `I''(x)`.
    fn current(&self, x: f64) -> [f64; 3] {
        let k = self.saturation / self.a;
        let e = det::exp(x / self.a);
        [
            self.photo - self.saturation * det::expm1(x / self.a) - self.shunt * x,
            -k * e - self.shunt,
            -k / self.a * e,
        ]
    }

    /// `dP/dx` for `P = V I`, and its derivative in `x`.
    fn power_slope(&self, x: f64) -> [f64; 2] {
        let [i, d, dd] = self.current(x);
        let r = self.series;
        [
            i + x * d - 2.0 * r * i * d,
            2.0 * d + x * dd - 2.0 * r * (d * d + i * dd),
        ]
    }

    /// Junction voltages of open circuit, short circuit and maximum power.
    fn points(&self) -> [f64; 3] {
        let mut above = self.a;
        while self.current(above)[0] > 0.0 {
            above *= 2.0;
        }
        let open = root(0.0, above, |x| self.current(x)[0]);
        // V = x - R_s I(x) rises with x, from -R_s I_L to the open voltage.
        let short = root(0.0, open, |x| x - self.series * self.current(x)[0]);
        let peak = root(short, open, |x| self.power_slope(x)[0]);
        [open, short, peak]
    }
}

/// The root of `f` in `[lo, hi]`, where it changes sign once, to adjacent
/// floating-point values.
fn root(mut lo: f64, mut hi: f64, f: impl Fn(f64) -> f64) -> f64 {
    let below = f(lo) > 0.0;
    loop {
        let mid = f64::midpoint(lo, hi);
        if mid <= lo || mid >= hi {
            return mid;
        }
        if (f(mid) > 0.0) == below {
            lo = mid;
        } else {
            hi = mid;
        }
    }
}

/// A module whose circuit reproduces its card.
#[derive(Debug, Clone, PartialEq)]
pub struct PvModule {
    sheet: PvDatasheet,
    a: f64,
    photo: f64,
    saturation: f64,
    series: f64,
    shunt: f64,
}

/// The five reference parameters, for the receipt.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PvParameters {
    /// Modified ideality factor `N_s n k T_ref / q` [V].
    pub a_v: f64,
    /// Ideality factor `n` of one cell.
    pub ideality: f64,
    /// Photocurrent [A].
    pub photocurrent_a: f64,
    /// Diode saturation current [A].
    pub saturation_a: f64,
    /// Series resistance [ohm].
    pub series_ohm: f64,
    /// Shunt conductance [S]; zero for the ideal shunt.
    pub shunt_s: f64,
    /// The open-circuit coefficient the circuit has over
    /// [`COEFFICIENT_STEP_K`] [V/K].
    pub beta_voc_v_per_k: f64,
}

impl PvModule {
    /// Fit the circuit to `sheet`.
    ///
    /// # Errors
    /// [`PvError::InvalidCard`] and [`PvError::NotRepresentable`].
    pub fn fit(sheet: &PvDatasheet) -> Result<Self, PvError> {
        admit(sheet)?;
        let thermal = f64::from(sheet.cells_in_series)
            * BOLTZMANN_EV_PER_K
            * sheet.reference.cell_temperature_k;
        let step = (IDEALITY[1] - IDEALITY[0]) / f64::from(IDEALITY_STEPS);
        let beta = sheet.beta_voc_v_per_k;
        let mut previous: Option<Self> = None;
        for k in 0..=IDEALITY_STEPS {
            let a = thermal * step.mul_add(f64::from(k), IDEALITY[0]);
            let Some(module) = Self::through_points(sheet, a) else {
                if previous.is_some() {
                    break;
                }
                continue;
            };
            let Some(before) = previous.replace(module.clone()) else {
                // The signed coefficient and the shunt both fall as `a`
                // rises, so a card already passed here has no circuit.
                if module.shunt < 0.0 || module.coefficient() < beta {
                    return Err(PvError::NotRepresentable {
                        reason: "the points or the coefficient need an ideality factor below 0.3",
                        nearest_beta_voc_v_per_k: Some(module.coefficient()),
                    });
                }
                continue;
            };
            let at = |a: f64| Self::through_points(sheet, a);
            if module.shunt < 0.0 {
                // The ideal shunt, unless the coefficient is met before it.
                let edge = root(before.a, module.a, |a| at(a).map_or(-1.0, |m| m.shunt));
                let mut ideal = at(edge).unwrap_or(before.clone());
                ideal.shunt = ideal.shunt.max(0.0);
                let nearest = ideal.coefficient();
                if nearest > beta {
                    let allowed = sheet.beta_voc_half_width_v_per_k.unwrap_or(0.0);
                    if nearest - beta <= allowed {
                        return Ok(ideal);
                    }
                    return Err(PvError::NotRepresentable {
                        reason: "the coefficient needs a negative shunt conductance",
                        nearest_beta_voc_v_per_k: Some(nearest),
                    });
                }
            }
            if module.coefficient() <= beta {
                let a = root(before.a, module.a, |a| {
                    at(a).map_or(-1.0, |m| m.coefficient() - beta)
                });
                return at(a).ok_or(PvError::NotRepresentable {
                    reason: "no series resistance makes the stated point the maximum of power",
                    nearest_beta_voc_v_per_k: None,
                });
            }
        }
        Err(PvError::NotRepresentable {
            reason: "no series resistance makes the stated point the maximum of power, or the coefficient needs an ideality factor above 3",
            nearest_beta_voc_v_per_k: previous.map(|m| m.coefficient()),
        })
    }

    /// The circuit with this `a` through the card's three points, with the
    /// power flat at the third: the smallest such series resistance.
    fn through_points(sheet: &PvDatasheet, a: f64) -> Option<Self> {
        let most = (sheet.voc_v - sheet.vmp_v) / sheet.imp_a;
        let slope = |series: f64| {
            let m = Self::with_series(sheet, a, series);
            let x = series.mul_add(sheet.imp_a, sheet.vmp_v);
            m.circuit(&sheet.reference).power_slope(x)[0]
        };
        let mut before = (0.0, slope(0.0));
        for k in 1..SERIES_STEPS {
            let series = most * f64::from(k) / f64::from(SERIES_STEPS);
            let here = slope(series);
            if (here > 0.0) != (before.1 > 0.0) {
                let module = Self::with_series(sheet, a, root(before.0, series, slope));
                return (module.saturation > 0.0 && module.photo > 0.0).then_some(module);
            }
            before = (series, here);
        }
        None
    }

    /// With `a` and `R_s` given, the three points are linear in the photo,
    /// saturation and shunt terms. The exponentials are taken relative to the
    /// open-circuit one, which keeps them representable.
    fn with_series(sheet: &PvDatasheet, a: f64, series: f64) -> Self {
        let open = sheet.voc_v;
        let e = |x: f64| det::exp((x - open) / a) - det::exp(-open / a);
        let short = (series * sheet.isc_a, sheet.isc_a);
        let peak = (series.mul_add(sheet.imp_a, sheet.vmp_v), sheet.imp_a);
        let (e_short, e_peak) = (e(open) - e(short.0), e(open) - e(peak.0));
        let (x_short, x_peak) = (open - short.0, open - peak.0);
        let det = e_short.mul_add(x_peak, -(x_short * e_peak));
        let scaled = short.1.mul_add(x_peak, -(x_short * peak.1)) / det;
        let shunt = e_short.mul_add(peak.1, -(e_peak * short.1)) / det;
        Self {
            sheet: sheet.clone(),
            a,
            photo: scaled.mul_add(e(open), shunt * open),
            saturation: scaled * det::exp(-open / a),
            series,
            shunt,
        }
    }

    fn coefficient(&self) -> f64 {
        let warm = PvCondition {
            cell_temperature_k: self.sheet.reference.cell_temperature_k + COEFFICIENT_STEP_K,
            ..self.sheet.reference
        };
        (self.circuit(&warm).points()[0] - self.sheet.voc_v) / COEFFICIENT_STEP_K
    }

    /// The fitted reference parameters.
    #[must_use]
    pub fn parameters(&self) -> PvParameters {
        let thermal = f64::from(self.sheet.cells_in_series)
            * BOLTZMANN_EV_PER_K
            * self.sheet.reference.cell_temperature_k;
        PvParameters {
            a_v: self.a,
            ideality: self.a / thermal,
            photocurrent_a: self.photo,
            saturation_a: self.saturation,
            series_ohm: self.series,
            shunt_s: self.shunt,
            beta_voc_v_per_k: self.coefficient(),
        }
    }

    /// The card the circuit was fitted to.
    #[must_use]
    pub const fn datasheet(&self) -> &PvDatasheet {
        &self.sheet
    }

    fn circuit(&self, at: &PvCondition) -> Circuit {
        let s = &self.sheet;
        let (t0, t) = (s.reference.cell_temperature_k, at.cell_temperature_k);
        let light = at.irradiance_w_m2 / s.reference.irradiance_w_m2;
        let ratio = t / t0;
        let gap = s.band_gap_ev * s.band_gap_relative_per_k.mul_add(t - t0, 1.0);
        let lift = s.band_gap_ev / (BOLTZMANN_EV_PER_K * t0) - gap / (BOLTZMANN_EV_PER_K * t);
        Circuit {
            a: self.a * ratio,
            photo: light * s.alpha_isc_a_per_k.mul_add(t - t0, self.photo),
            saturation: self.saturation * ratio * ratio * ratio * det::exp(lift),
            series: self.series,
            shunt: self.shunt * light,
        }
    }

    /// Whether `at` lies in the card's box.
    ///
    /// # Errors
    /// [`PvError::OutOfValidity`], temperature first.
    pub fn admits(&self, at: &PvCondition) -> Result<(), PvError> {
        let b = &self.sheet.validity;
        for (property, value, validity) in [
            (
                "cell_temperature_k",
                at.cell_temperature_k,
                b.cell_temperature_k,
            ),
            ("irradiance_w_m2", at.irradiance_w_m2, b.irradiance_w_m2),
        ] {
            if !(value >= validity[0] && value <= validity[1]) {
                return Err(PvError::OutOfValidity {
                    property,
                    value,
                    validity,
                });
            }
        }
        Ok(())
    }

    /// One module's characteristic points in the condition `at`.
    ///
    /// # Errors
    /// [`PvError::OutOfValidity`].
    pub fn point(&self, at: &PvCondition) -> Result<PvPoint, PvError> {
        self.admits(at)?;
        let c = self.circuit(at);
        let [open, short, peak] = c.points();
        let voltage = |x: f64, dx: [f64; 2], i: f64, di: [f64; 2]| PvQuantity {
            value: x - c.series * i,
            per_kelvin: dx[0] - c.series * di[0],
            per_w_m2: dx[1] - c.series * di[1],
        };
        let quantity = |value: f64, d: [f64; 2]| PvQuantity {
            value,
            per_kelvin: d[0],
            per_w_m2: d[1],
        };

        // Open circuit: I(x) = 0, so dx = -I_theta / I'.
        let [_, slope, _] = c.current(open);
        let [by, _] = self.sensitivity(&c, at, open);
        let voc_v = quantity(open, by.map(|b| -b / slope));

        // Short circuit: x = R_s I(x), so dI = I_theta / (1 - R_s I').
        let [i, slope, _] = c.current(short);
        let [by, _] = self.sensitivity(&c, at, short);
        let isc_a = quantity(i, by.map(|b| b / (1.0 - c.series * slope)));

        // Maximum power: dP/dx = I + x I' - 2 R_s I I' = 0.
        let [i, slope, _] = c.current(peak);
        let [by, by_slope] = self.sensitivity(&c, at, peak);
        let curvature = c.power_slope(peak)[1];
        let mut dx = [0.0; 2];
        for k in 0..2 {
            let moved =
                by[k] + peak * by_slope[k] - 2.0 * c.series * (by[k] * slope + i * by_slope[k]);
            dx[k] = -moved / curvature;
        }
        let di = [0, 1].map(|k| slope.mul_add(dx[k], by[k]));
        let vmp_v = voltage(peak, dx, i, di);
        let imp_a = quantity(i, di);
        Ok(PvPoint {
            voc_v,
            isc_a,
            vmp_v,
            imp_a,
            pmp_w: PvQuantity::product(vmp_v, imp_a),
        })
    }

    /// The partial derivatives of `I(x)` and of `I'(x)` by cell temperature
    /// and by irradiance, at fixed junction voltage.
    fn sensitivity(&self, c: &Circuit, at: &PvCondition, x: f64) -> [[f64; 2]; 2] {
        let s = &self.sheet;
        let (t0, t) = (s.reference.cell_temperature_k, at.cell_temperature_k);
        let light = at.irradiance_w_m2 / s.reference.irradiance_w_m2;
        // d ln(I_0)/dT: 3/T + (E_g(T) - T dE_g/dT) / (k T^2).
        let gap = s.band_gap_ev * s.band_gap_relative_per_k.mul_add(-t0, 1.0);
        let growth = 3.0 / t + gap / (BOLTZMANN_EV_PER_K * t * t);
        let e = det::exp(x / c.a);
        let k = c.saturation / c.a;
        let per_kelvin = light * s.alpha_isc_a_per_k - c.saturation * growth * det::expm1(x / c.a)
            + k * x / t * e;
        let slope_per_kelvin = -k * e * (growth - 1.0 / t - x / (c.a * t));
        let photo = c.photo / at.irradiance_w_m2;
        let shunt = c.shunt / at.irradiance_w_m2;
        [[per_kelvin, photo - shunt * x], [slope_per_kelvin, -shunt]]
    }

    /// The terminal current of one module at the voltage `v` [A], negative
    /// where the module is driven backwards.
    ///
    /// # Errors
    /// [`PvError::OutOfValidity`].
    pub fn current_at(&self, at: &PvCondition, v: f64) -> Result<f64, PvError> {
        self.admits(at)?;
        let c = self.circuit(at);
        let terminal = |x: f64| x - c.series * c.current(x)[0] - v;
        let mut reach = c.a;
        while terminal(-reach) > 0.0 || terminal(reach) < 0.0 {
            reach *= 2.0;
        }
        Ok(c.current(root(-reach, reach, terminal))[0])
    }

    /// One module's open-circuit voltage at `at`, beside the card's straight
    /// line at that temperature and the coefficient's band.
    ///
    /// # Errors
    /// [`PvError::OutOfValidity`].
    pub fn cold_voltage(&self, at: &PvCondition) -> Result<PvColdVoltage, PvError> {
        let away = at.cell_temperature_k - self.sheet.reference.cell_temperature_k;
        Ok(PvColdVoltage {
            circuit: self.point(at)?.voc_v,
            linear_v: self.sheet.beta_voc_v_per_k.mul_add(away, self.sheet.voc_v),
            half_width_v: self
                .sheet
                .beta_voc_half_width_v_per_k
                .map(|width| width * away.abs()),
        })
    }
}

fn admit(s: &PvDatasheet) -> Result<(), PvError> {
    let need = |holds: bool, property, requirement| {
        holds.then_some(()).ok_or(PvError::InvalidCard {
            property,
            requirement,
        })
    };
    let positive = |x: f64| x.is_finite() && x > 0.0;
    need(
        (1..=10_000).contains(&s.cells_in_series),
        "cells_in_series",
        "1 to 10000 cells",
    )?;
    need(positive(s.isc_a), "isc_a", "finite and positive")?;
    need(positive(s.voc_v), "voc_v", "finite and positive")?;
    need(
        positive(s.imp_a) && s.imp_a < s.isc_a,
        "imp_a",
        "positive and below the short-circuit current",
    )?;
    need(
        positive(s.vmp_v) && s.vmp_v < s.voc_v,
        "vmp_v",
        "positive and below the open-circuit voltage",
    )?;
    need(
        s.alpha_isc_a_per_k.is_finite(),
        "alpha_isc_a_per_k",
        "finite",
    )?;
    need(
        s.beta_voc_v_per_k.is_finite() && s.beta_voc_v_per_k < 0.0,
        "beta_voc_v_per_k",
        "finite and negative",
    )?;
    need(
        s.beta_voc_half_width_v_per_k
            .is_none_or(|w| w.is_finite() && w >= 0.0),
        "beta_voc_half_width_v_per_k",
        "finite and not negative",
    )?;
    need(
        positive(s.band_gap_ev) && s.band_gap_ev < 10.0,
        "band_gap_ev",
        "positive and below 10 eV",
    )?;
    need(
        s.band_gap_relative_per_k.abs() < 1e-2,
        "band_gap_relative_per_k",
        "below 0.01 per kelvin in size",
    )?;
    let [t, l] = [s.validity.cell_temperature_k, s.validity.irradiance_w_m2];
    let holds =
        |[lo, hi]: [f64; 2], at: f64| positive(lo) && hi.is_finite() && lo <= at && at <= hi;
    need(
        holds(t, s.reference.cell_temperature_k),
        "validity.cell_temperature_k",
        "a positive range that contains the reference temperature",
    )?;
    need(
        holds(l, s.reference.irradiance_w_m2),
        "validity.irradiance_w_m2",
        "a positive range that contains the reference irradiance",
    )?;
    need(
        t.iter().all(|t| {
            s.alpha_isc_a_per_k
                .mul_add(t - s.reference.cell_temperature_k, s.isc_a)
                > 0.0
        }),
        "alpha_isc_a_per_k",
        "a short-circuit current that stays positive over the validity box",
    )
}
