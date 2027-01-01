//! Conservative 1D `[S]` Arbitrary Lagrangian-Eulerian (ALE) finite-volume
//! multiphase deformable porous-media solver.
//!
//! # Conservation & Thermodynamic Contract
//! - **Single absolute enthalpy datum:** Every cell stores total enthalpy `H_i`
//!   [J] on the `janaf-298.15K-formation` datum shared with `fs-thermochem` and
//!   `fs-ports` (`kitchen_gas_v1`, `kitchen_liquid_v1`). Formation enthalpy and
//!   condensed-phase reaction enthalpy `sum_r Delta_H_r * m_s * xi_r` live
//!   inside `H_i` so no reaction heat source appears on the total-enthalpy PDE
//!   right-hand side (zero First-Law double-counting).
//! - **Yeast ethanol closure (Round-2 Physics #6):** `PorousCellState` tracks
//!   liquid and vapor ethanol `(m_etoh_l, m_etoh_v)` alongside fermentable
//!   glucose `m_sugar` and `m_co2` so `C6H12O6 -> 2 C2H5OH + 2 CO2` retains
//!   51.14% ethanol mass and vents vapor ethanol to `kitchen_gas_v1::C2H5OH`.
//! - **4-phase capillary & permeability closures:** Regularized van Genuchten
//!   `P_c(S_e)` on open non-ice/non-oil pore space `S_open = max(1 - S_ice - S_o, 1e-4)`,
//!   Corey `k_rw = S_e^m` (`m = 3` for capillary media, `0` for protein hydrogels), and gas
//!   `k_rg(S_g) = smooth_clamp(S_g, 0, 1)`, linear in the true
//!   gas saturation as in the food frying and roasting models.
//! - **ALE deformation & freezing expansion (Round-2 Physics #2 & #7):**
//!   `dV_i/dt = (eps_dot_shrink + eps_dot_expand + eps_dot_freeze) * V_i`
//!   includes +9.06% Ice Ih freezing expansion so `S_g` never goes negative on
//!   freezing, and explicitly audits the `[S]` isobaric enthalpy gauge work
//!   bound `sum_i (|P_g - P_atm| * |Delta_V| + V * |Delta_P_g|)` on every step.
//! - **Cross-ISA determinism:** All transcendentals route strictly through
//!   [`fs_math::det`].

use crate::PorousError;
use crate::kinetics::{
    FDA_DANGER_ZONE_HIGH_K, FDA_DANGER_ZONE_LOW_K, KineticsPack, KineticsState,
    MOLAR_MASS_AIR_KG_MOL, MOLAR_MASS_CO2_KG_MOL, MOLAR_MASS_ETOH_KG_MOL,
    MOLAR_MASS_GLUCOSE_KG_MOL, MOLAR_MASS_H2O_KG_MOL, UNIVERSAL_GAS_CONSTANT_J_MOL_K,
    crust_crispness_margin_k, integrate_kinetics_subcycled_at, pasteurization_step_s,
};
use core::f64::consts::PI;
use fs_exec::Cx;
use fs_math::det::{exp, ln, pow, sqrt, tanh};
use fs_qty::Temperature;
use fs_thermochem::caloric::proximate::{
    ChoiOkosEvaluator, ChoiOkosTable, ConductivityMixingModel,
    H2O_LIQUID_FORMATION_ENTHALPY_298K_J_KG, ICE_POINT_K, JANAF_REFERENCE_TEMPERATURE_K,
    ProximateComposition, ProximateEvalConfig, ProximateFractions,
};
use fs_thermochem::caloric::sorption::GabIsothermV1;

/// Minimum admitted 1D finite-volume cell count.
pub const MIN_CELLS: usize = 2;
/// Maximum admitted 1D finite-volume cell count (bounded RULE 1.1 safety).
pub const MAX_CELLS: usize = 512;
/// Largest ratio between neighbouring cell widths a graded grid uses
/// ([`Geometry1d::graded_volumes`]); finite volumes lose accuracy on faster-growing cells.
pub const MAX_GRADING_RATIO: f64 = 1.5;
/// Minimum physical porosity bound.
pub const POROSITY_MIN: f64 = 0.02;
/// Maximum physical porosity bound.
pub const POROSITY_MAX: f64 = 0.96;
/// Minimum retained gas saturation floor protecting ideal-gas pressure from `0/0`.
pub const GAS_SATURATION_FLOOR: f64 = 1.0e-3;
/// Standard atmospheric pressure [Pa].
pub const STANDARD_ATMOSPHERE_PA: f64 = 101_325.0;
/// JANAF 298.15 K formation enthalpy of gaseous `H2O(g)` [J/kg] (`-241.826 kJ/mol`).
pub const H2O_VAPOR_FORMATION_ENTHALPY_298K_J_KG: f64 = -241_826.0 / 0.018_015_268;
/// JANAF 298.15 K formation enthalpy of gaseous `CO2(g)` [J/kg] (`-393.510 kJ/mol`).
pub const CO2_GAS_FORMATION_ENTHALPY_298K_J_KG: f64 = -393_510.0 / MOLAR_MASS_CO2_KG_MOL;
/// JANAF 298.15 K formation enthalpy of liquid `C2H5OH(l)` [J/kg] (`-277.690 kJ/mol`).
pub const ETOH_LIQUID_FORMATION_ENTHALPY_298K_J_KG: f64 = -277_690.0 / MOLAR_MASS_ETOH_KG_MOL;
/// JANAF 298.15 K formation enthalpy of gaseous `C2H5OH(g)` [J/kg] (`-235.100 kJ/mol`).
pub const ETOH_VAPOR_FORMATION_ENTHALPY_298K_J_KG: f64 = -235_100.0 / MOLAR_MASS_ETOH_KG_MOL;
/// JANAF 298.15 K formation enthalpy of mobile triglyceride oil [J/kg] (triolein baseline).
pub const OIL_FORMATION_ENTHALPY_298K_J_KG: f64 = -2_150_000.0;

/// Specific heat constants [J/(kg K)] for gas/vapor/ethanol/oil species.
const CP_VAPOR_J_KG_K: f64 = 1_864.0;
const CP_DRY_AIR_J_KG_K: f64 = 1_006.0;
const CP_CO2_J_KG_K: f64 = 846.0;
const CP_ETOH_LIQ_J_KG_K: f64 = 2_440.0;
const CP_ETOH_VAP_J_KG_K: f64 = 1_420.0;
const CP_OIL_J_KG_K: f64 = 2_050.0;
const CP_SUGAR_J_KG_K: f64 = 1_244.0;

/// Reference condensed phase densities [kg/m^3].
const RHO_WATER_KG_M3: f64 = 998.0;
const RHO_ICE_KG_M3: f64 = 916.7;
const RHO_OIL_KG_M3: f64 = 915.0;
const RHO_ETOH_LIQ_KG_M3: f64 = 789.0;

/// Dynamic viscosities [Pa s] (temperature-adjusted in transport).
const MU_WATER_REF_PA_S: f64 = 6.5e-4;
const MU_GAS_REF_PA_S: f64 = 2.0e-5;
const MU_OIL_REF_PA_S: f64 = 8.0e-3;
/// Binary vapor-air diffusivity at 350 K, 1 atm [m^2/s].
const D_VAPOR_AIR_REF_M2_S: f64 = 3.2e-5;
/// Binary ethanol-air diffusivity at 350 K, 1 atm [m^2/s].
const D_ETOH_AIR_REF_M2_S: f64 = 1.6e-5;
/// Binary CO2-air diffusivity at 350 K, 1 atm [m^2/s].
const D_CO2_AIR_REF_M2_S: f64 = 2.1e-5;

/// Smooth `C^infty` clamping into `[lo, hi]` with bounded monotone slope.
#[must_use]
pub fn smooth_clamp(x: f64, lo: f64, hi: f64) -> f64 {
    if !x.is_finite() || hi <= lo {
        return lo;
    }
    let half = 0.5 * (hi - lo);
    if half <= 0.0 {
        return lo;
    }
    // Smooth saturation only inside narrow boundary margin (2% of span) so interior is exact.
    let margin = (0.02 * half).max(1.0e-12);
    let inner_lo = lo + margin;
    let inner_hi = hi - margin;
    if (inner_lo..=inner_hi).contains(&x) {
        return x;
    }
    if x < inner_lo {
        let excess = (inner_lo - x) / margin;
        (inner_lo - margin * tanh(excess)).clamp(lo, hi)
    } else {
        let excess = (x - inner_hi) / margin;
        (inner_hi + margin * tanh(excess)).clamp(lo, hi)
    }
}

// Wagner-Pruss liquid branch, in order of powers 1, 1.5, 3, 3.5, 4, 7.5 of 1 - T/Tc.
const WATER_CRITICAL_K: f64 = 647.096;
const WATER_CRITICAL_PA: f64 = 22.064e6;
const WATER_WAGNER: [f64; 6] = [
    -7.859_517_83,
    1.844_082_59,
    -11.786_649_7,
    22.680_741_1,
    -15.961_871_9,
    1.801_225_02,
];

/// Saturation vapor pressure of pure water [Pa] using Wagner-Pruss IAPWS-95
/// (`T >= 273.15 K`) and Wagner-Riethmann-Feistel (2011) Ice Ih sublimation
/// (`T < 273.15 K`), strictly via [`fs_math::det`].
#[must_use]
pub fn saturation_vapor_pressure_water_pa(temperature_k: f64) -> f64 {
    const T_T: f64 = 273.16;
    const P_T: f64 = 611.657;
    if !temperature_k.is_finite() || temperature_k <= 100.0 {
        return 0.0;
    }
    let t_k = temperature_k.clamp(150.0, 646.5);
    if t_k < ICE_POINT_K {
        // Wagner, Riethmann, Feistel, Harvey (2011) IAPWS Ice Ih sublimation curve.
        let theta = t_k / T_T;
        let ln_p = -0.212_144_006e2 * pow(theta, 0.333_333_333e-2)
            + 0.273_203_819e2 * pow(theta, 1.206_666_67)
            - 0.610_598_130e1 * pow(theta, 1.703_333_33);
        return P_T * exp((ln_p / theta).clamp(-700.0, 80.0));
    }
    // Wagner & Pruss (2002) IAPWS-95 liquid-vapor saturation curve.
    let tau = (1.0 - t_k / WATER_CRITICAL_K).max(1.0e-9);
    let [a, b, c, d, e, f] = WATER_WAGNER;
    let poly = a * tau
        + b * pow(tau, 1.5)
        + c * tau * tau * tau
        + d * pow(tau, 3.5)
        + e * tau * tau * tau * tau
        + f * pow(tau, 7.5);
    WATER_CRITICAL_PA * exp(((WATER_CRITICAL_K / t_k) * poly).clamp(-700.0, 80.0))
}

/// Liquid branch only, 273.16..640 K. Invert in log space without evaluating
/// three full pressure curves per Newton step. For g = ln(p_sat/Pc) = Tc F(τ)/T,
/// τ = 1 - T/Tc gives dg/dT = -(g + F'(τ))/T.
fn boiling_log_pressure(t: f64) -> (f64, f64) {
    let [a, b, c, d, e, f] = WATER_WAGNER;
    let tau = 1.0 - t / WATER_CRITICAL_K;
    let root = sqrt(tau);
    let tau2 = tau * tau;
    let tau3 = tau2 * tau;
    let high = f * tau3 * tau3 * root;
    let poly = tau * (a + b * root + tau2 * (c + d * root + e * tau) + high);
    let derivative =
        a + 1.5 * b * root + tau2 * (3.0 * c + 3.5 * d * root + 4.0 * e * tau) + 7.5 * high;
    let g = (WATER_CRITICAL_K / t) * poly;
    (g, -(g + derivative) / t)
}

/// Boiling point [K] of water at activity `a_w` under gas pressure `p_pa`, the temperature where
/// `a_w p_sat(T) = p` on [`saturation_vapor_pressure_water_pa`], and its slope `dT_b/dp` [K/Pa].
/// Safeguarded Newton on `ln p_sat` between the triple point and 640 K; pressures outside that
/// range return the bound with a zero slope.
#[must_use]
pub fn boiling_point_k(p_pa: f64, a_w: f64) -> (f64, f64) {
    const T_LO: f64 = 273.16;
    const T_HI: f64 = 640.0;
    // Use the forward curve's exact cutoffs, including at the two endpoints.
    static LIMITS: std::sync::LazyLock<(f64, f64)> = std::sync::LazyLock::new(|| {
        (
            saturation_vapor_pressure_water_pa(T_LO),
            saturation_vapor_pressure_water_pa(T_HI),
        )
    });
    if !(p_pa.is_finite() && p_pa > 0.0) {
        return (T_LO, 0.0);
    }
    let pressure = p_pa / a_w.clamp(1.0e-4, 1.0);
    if pressure <= LIMITS.0 {
        return (T_LO, 0.0);
    }
    if pressure >= LIMITS.1 {
        return (T_HI, 0.0);
    }
    let target = ln(pressure / WATER_CRITICAL_PA);
    let (mut lo, mut hi) = (T_LO, T_HI);
    let mut t = 373.15;
    for _ in 0..60 {
        let (g, slope) = boiling_log_pressure(t);
        let f = g - target;
        let correction = f / slope;
        // At a rounded root the Newton proposal can equal t. Test it before
        // tightening the bracket or the safeguard would bisect away from the root.
        if correction.abs() <= 1.0e-10 {
            t = (t - correction).clamp(lo, hi);
            break;
        }
        if f < 0.0 {
            lo = t;
        } else {
            hi = t;
        }
        let mut next = t - correction;
        if !(next > lo && next < hi) {
            next = 0.5 * (lo + hi);
        }
        let done = (next - t).abs() <= 1.0e-10;
        t = next;
        if done {
            break;
        }
    }
    (t, 1.0 / (p_pa * boiling_log_pressure(t).1))
}

/// Saturation vapor pressure of pure ethanol `C2H5OH` [Pa] (Antoine fit valid
/// 270..450 K, boiling point 351.44 K at 101325 Pa).
#[must_use]
pub fn saturation_vapor_pressure_ethanol_pa(temperature_k: f64) -> f64 {
    if !temperature_k.is_finite() || temperature_k <= 180.0 {
        return 0.0;
    }
    let t_k = temperature_k.clamp(220.0, 500.0);
    // NIST WebBook Antoine parameters (bar, K) converted to Pa:
    // log10(P_bar) = 5.24677 - 1598.673 / (T - 46.424)
    let log10_bar = 5.246_77 - 1_598.673 / (t_k - 46.424);
    1.0e5 * pow(10.0, log10_bar.clamp(-12.0, 4.0))
}

/// 1D symmetric geometry for conservative finite-volume porous transport.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Geometry1d {
    /// Planar 1D slab with cross-sectional area `area_m2` and total thickness `thickness_m`.
    /// Cell volumes are `V_i = A * (x_{i+1} - x_i)`.
    Slab {
        /// Cross-sectional face area `A` [m^2].
        area_m2: f64,
        /// Initial slab thickness `L` [m].
        thickness_m: f64,
    },
    /// Axisymmetric 1D cylinder with outer radius `radius_m` and axial length `length_m`.
    /// Cell volumes are `V_i = pi * (r_{i+1}^2 - r_i^2) * L`.
    Cylinder {
        /// Initial outer radius `R` [m].
        radius_m: f64,
        /// Axial length `L` [m].
        length_m: f64,
    },
    /// Radially symmetric 1D sphere with outer radius `radius_m`.
    /// Cell volumes are `V_i = (4/3) * pi * (r_{i+1}^3 - r_i^3)`.
    Sphere {
        /// Initial outer radius `R` [m].
        radius_m: f64,
    },
    /// A closed body as nested similar shells: out to coordinate `r` it holds
    /// `volume_m3 * (r / R)^3` and its shell face there has area `area_m2 * (r / R)^2`, with
    /// `R = radius_m`. Cell volumes are `V_i = volume_m3 * ((r_{i+1} / R)^3 - (r_i / R)^3)`.
    /// The body keeps its own outer surface and volume; `R` is its conduction length, since a
    /// face passes its area over the node spacing in `r`. A sphere is the case
    /// `area_m2 = 4 pi R^2` and `volume_m3 = (4/3) pi R^3`; for another shape the caller
    /// chooses `R` (a shape factor), and says how.
    Shells {
        /// Conduction length `R` [m]: the coordinate of the outer face.
        radius_m: f64,
        /// Outer surface area `A` [m^2].
        area_m2: f64,
        /// Volume `V` [m^3].
        volume_m3: f64,
    },
}

impl Geometry1d {
    /// Validate positive finite geometric dimensions.
    pub fn validate(&self) -> Result<(), PorousError> {
        match *self {
            Self::Slab {
                area_m2,
                thickness_m,
            } => {
                check_pos("geometry.area_m2", area_m2)?;
                check_pos("geometry.thickness_m", thickness_m)?;
            }
            Self::Cylinder { radius_m, length_m } => {
                check_pos("geometry.radius_m", radius_m)?;
                check_pos("geometry.length_m", length_m)?;
            }
            Self::Sphere { radius_m } => {
                check_pos("geometry.radius_m", radius_m)?;
            }
            Self::Shells {
                radius_m,
                area_m2,
                volume_m3,
            } => {
                check_pos("geometry.radius_m", radius_m)?;
                check_pos("geometry.area_m2", area_m2)?;
                check_pos("geometry.volume_m3", volume_m3)?;
            }
        }
        Ok(())
    }

    /// Initial characteristic extent `L` or `R` [m].
    #[must_use]
    pub const fn extent_m(&self) -> f64 {
        match *self {
            Self::Slab { thickness_m, .. } => thickness_m,
            Self::Cylinder { radius_m, .. }
            | Self::Sphere { radius_m }
            | Self::Shells { radius_m, .. } => radius_m,
        }
    }

    /// Face area at coordinate `r` [m].
    #[must_use]
    pub fn face_area_m2(&self, r: f64) -> f64 {
        match *self {
            Self::Slab { area_m2, .. } => area_m2,
            Self::Cylinder { length_m, .. } => 2.0 * PI * r.max(0.0) * length_m,
            Self::Sphere { .. } => 4.0 * PI * r.max(0.0) * r.max(0.0),
            Self::Shells {
                radius_m, area_m2, ..
            } => {
                let s = r.max(0.0) / radius_m;
                area_m2 * s * s
            }
        }
    }

    /// Exact shell volume between face coordinates `r_lo` and `r_hi` [m^3].
    #[must_use]
    pub fn cell_volume_m3(&self, r_lo: f64, r_hi: f64) -> f64 {
        match *self {
            Self::Slab { area_m2, .. } => area_m2 * (r_hi - r_lo),
            Self::Cylinder { length_m, .. } => PI * (r_hi * r_hi - r_lo * r_lo) * length_m,
            Self::Sphere { .. } => (4.0 / 3.0) * PI * (r_hi * r_hi * r_hi - r_lo * r_lo * r_lo),
            Self::Shells {
                radius_m,
                volume_m3,
                ..
            } => {
                let (a, b) = (r_lo / radius_m, r_hi / radius_m);
                volume_m3 * (b * b * b - a * a * a)
            }
        }
    }

    /// Node coordinate [m] of the cell between faces `r_lo` < `r_hi`: the cell's volume
    /// centroid. A cell's state is its volume mean, so its node sits at the mean coordinate of
    /// its volume, which every distance to a neighbour or a face is measured from. For a slab
    /// this is the midpoint. A curved cell's centroid lies outward of its midpoint; a sphere's
    /// centre ball (`r_lo` = 0) has it at 3/4 of its radius and a cylinder's at 2/3, not 1/2.
    /// The factored forms avoid cancellation in thin shells.
    #[must_use]
    pub fn node_coord_m(&self, r_lo: f64, r_hi: f64) -> f64 {
        let (a, b) = (r_lo, r_hi);
        match *self {
            Self::Slab { .. } => 0.5 * (a + b),
            // (2/3) (b^3 - a^3) / (b^2 - a^2)
            Self::Cylinder { .. } => (2.0 / 3.0) * (a * a + a * b + b * b) / (a + b),
            // (3/4) (b^4 - a^4) / (b^3 - a^3): a shell's volume grows as r^3 like a sphere's.
            Self::Sphere { .. } | Self::Shells { .. } => {
                0.75 * (a + b) * (a * a + b * b) / (a * a + a * b + b * b)
            }
        }
    }

    /// Node coordinates [m] of every cell from its `N + 1` face coordinates
    /// (see [`Self::node_coord_m`]).
    #[must_use]
    pub fn node_coords(&self, faces: &[f64]) -> Vec<f64> {
        faces
            .windows(2)
            .map(|f| self.node_coord_m(f[0], f[1]))
            .collect()
    }

    /// Reconstruct outer face coordinate `r_hi` from `r_lo` and exact cell volume `v_m3`.
    #[must_use]
    pub fn next_face_coord_m(&self, r_lo: f64, v_m3: f64) -> f64 {
        let v = v_m3.max(0.0);
        match *self {
            Self::Slab { area_m2, .. } => r_lo + v / area_m2,
            Self::Cylinder { length_m, .. } => sqrt(r_lo * r_lo + v / (PI * length_m)),
            Self::Sphere { .. } => pow(r_lo * r_lo * r_lo + (3.0 * v) / (4.0 * PI), 1.0 / 3.0),
            Self::Shells {
                radius_m,
                volume_m3,
                ..
            } => {
                let a = r_lo / radius_m;
                radius_m * pow(a * a * a + v / volume_m3, 1.0 / 3.0)
            }
        }
    }

    /// Reconstruct all `N + 1` face coordinates from exact cell volumes into
    /// `faces` without reallocating once `faces` has capacity `volumes.len() + 1`.
    pub(crate) fn face_coords_from_volumes_into(&self, volumes: &[f64], faces: &mut Vec<f64>) {
        faces.clear();
        faces.reserve(volumes.len() + 1);
        faces.push(0.0);
        let mut r = 0.0;
        for &v in volumes {
            r = self.next_face_coord_m(r, v);
            faces.push(r);
        }
    }

    /// Reconstruct all `N + 1` face coordinates from exact cell volumes (GCL exact).
    #[must_use]
    pub fn face_coords_from_volumes(&self, volumes: &[f64]) -> Vec<f64> {
        let mut faces = Vec::with_capacity(volumes.len() + 1);
        self.face_coords_from_volumes_into(volumes, &mut faces);
        faces
    }

    /// Initial uniform-radial-step cell volumes for `n_cells`.
    pub fn initial_volumes(&self, n_cells: usize) -> Result<Vec<f64>, PorousError> {
        self.validate()?;
        if !(MIN_CELLS..=MAX_CELLS).contains(&n_cells) {
            return Err(PorousError::InvalidConfig {
                parameter: "n_cells",
                reason: "cell count must lie in [2, 512]",
            });
        }
        let dr = self.extent_m() / (n_cells as f64);
        let mut vols = Vec::with_capacity(n_cells);
        for i in 0..n_cells {
            let r0 = (i as f64) * dr;
            let r1 = ((i + 1) as f64) * dr;
            vols.push(self.cell_volume_m3(r0, r1));
        }
        Ok(vols)
    }

    /// Initial cell volumes for `n_cells` with the radial steps graded toward the faces that
    /// need them: the first cell at the inner face `inner_cell_m` thick and at the outer face
    /// `outer_cell_m` thick, the steps growing geometrically by one common ratio (found by
    /// bisection) toward the middle or the other face. The ratio stops at
    /// [`MAX_GRADING_RATIO`]; too few cells to reach the asked thickness within it get thicker
    /// first cells instead. A face asking for a cell no thinner than the uniform step, or `None`
    /// at both faces, gives the uniform grid of [`Self::initial_volumes`]. A surface that dries,
    /// crusts or boils needs a thin first cell: a uniform 3-5 mm outer cell sits at the wet
    /// bulb until all of it has dried.
    ///
    /// # Errors
    /// The geometry or cell count is refused, or a first-cell thickness is not positive.
    pub fn graded_volumes(
        &self,
        n_cells: usize,
        inner_cell_m: Option<f64>,
        outer_cell_m: Option<f64>,
    ) -> Result<Vec<f64>, PorousError> {
        let uniform = self.initial_volumes(n_cells)?;
        for w in [inner_cell_m, outer_cell_m].into_iter().flatten() {
            check_pos("graded first cell thickness", w)?;
        }
        let extent = self.extent_m();
        let step = extent / (n_cells as f64);
        let inner = inner_cell_m.filter(|&w| w < step);
        let outer = outer_cell_m.filter(|&w| w < step);
        if inner.is_none() && outer.is_none() {
            return Ok(uniform);
        }
        // Cells grown from each refined face: all of them from a lone face, half from each of two.
        let (n_in, n_out) = match (inner, outer) {
            (Some(_), Some(_)) => (n_cells / 2, n_cells - n_cells / 2),
            (Some(_), None) => (n_cells, 0),
            _ => (0, n_cells),
        };
        let first_in = inner.unwrap_or(step);
        let first_out = outer.unwrap_or(step);
        let widths = |ratio: f64| -> Vec<f64> {
            let mut w: Vec<f64> = (0..n_in).map(|k| first_in * pow(ratio, k as f64)).collect();
            w.extend((0..n_out).rev().map(|k| first_out * pow(ratio, k as f64)));
            w
        };
        let (mut lo, mut hi) = (1.0_f64, 2.0_f64);
        while widths(hi).iter().sum::<f64>() < extent {
            hi *= 2.0;
        }
        for _ in 0..100 {
            let mid = 0.5 * (lo + hi);
            if widths(mid).iter().sum::<f64>() < extent {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let w = widths((0.5 * (lo + hi)).min(MAX_GRADING_RATIO));
        let total: f64 = w.iter().sum();
        let mut r0 = 0.0;
        let mut vols = Vec::with_capacity(n_cells);
        for (k, wk) in w.iter().enumerate() {
            let r1 = if k + 1 == n_cells {
                extent
            } else {
                r0 + wk * extent / total
            };
            vols.push(self.cell_volume_m3(r0, r1));
            r0 = r1;
        }
        Ok(vols)
    }

    /// Append deterministic identity words describing this geometry.
    pub fn append_identity_words(&self, words: &mut Vec<u64>) {
        match *self {
            Self::Slab {
                area_m2,
                thickness_m,
            } => {
                words.extend([0_u64, area_m2.to_bits(), thickness_m.to_bits()]);
            }
            Self::Cylinder { radius_m, length_m } => {
                words.extend([1_u64, radius_m.to_bits(), length_m.to_bits()]);
            }
            Self::Sphere { radius_m } => {
                words.extend([2_u64, radius_m.to_bits()]);
            }
            Self::Shells {
                radius_m,
                area_m2,
                volume_m3,
            } => {
                words.extend([
                    3_u64,
                    radius_m.to_bits(),
                    area_m2.to_bits(),
                    volume_m3.to_bits(),
                ]);
            }
        }
    }
}

/// Optional constant-property thermal override for analytical G1 benchmarks
/// (Neumann Stefan freezing/thawing and Luikov coupled drying) using the exact
/// same conservative FVM discretization and `janaf-298.15K-formation` datum.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ConstantThermalOverride {
    /// Constant liquid/unfrozen specific heat `c_{p,liq}` [J/(kg K)].
    pub cp_liquid_j_kg_k: f64,
    /// Constant frozen/ice specific heat `c_{p,ice}` [J/(kg K)].
    pub cp_ice_j_kg_k: f64,
    /// Constant dry solid specific heat `c_{p,solid}` [J/(kg K)].
    pub cp_solid_j_kg_k: f64,
    /// Constant liquid-phase effective thermal conductivity `k_liq` [W/(m K)].
    pub k_liquid_w_m_k: f64,
    /// Constant ice-phase effective thermal conductivity `k_ice` [W/(m K)].
    pub k_ice_w_m_k: f64,
    /// Constant latent heat of fusion `L_f` [J/kg] (`>= 0`).
    pub latent_fusion_j_kg: f64,
    /// Sharp/regularized freezing temperature `T_m` [K].
    pub t_freeze_k: f64,
    /// Half-width of `C^1` smooth phase transition zone `delta_T` [K] (`> 0`).
    pub mushy_delta_t_k: f64,
}

impl ConstantThermalOverride {
    /// Validate analytical override parameters.
    pub fn validate(&self) -> Result<(), PorousError> {
        check_pos("override.cp_liquid_j_kg_k", self.cp_liquid_j_kg_k)?;
        check_pos("override.cp_ice_j_kg_k", self.cp_ice_j_kg_k)?;
        check_pos("override.cp_solid_j_kg_k", self.cp_solid_j_kg_k)?;
        check_pos("override.k_liquid_w_m_k", self.k_liquid_w_m_k)?;
        check_pos("override.k_ice_w_m_k", self.k_ice_w_m_k)?;
        check_nonneg("override.latent_fusion_j_kg", self.latent_fusion_j_kg)?;
        check_pos("override.t_freeze_k", self.t_freeze_k)?;
        check_pos("override.mushy_delta_t_k", self.mushy_delta_t_k)?;
        Ok(())
    }
}

/// Optional Luikov coupled heat-and-mass drying diffusion closure.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LuikovCouplingSpec {
    /// Enable implicit Crank-Nicolson Luikov moisture diffusion + Soret thermodiffusion.
    pub enabled: bool,
    /// Effective moisture diffusivity `D_m` [m^2/s].
    pub moisture_diffusivity_m2_s: f64,
    /// Thermogradient (Soret) coefficient `delta_T` [1/K] (`>= 0`).
    pub thermogradient_coeff_1_per_k: f64,
    /// Phase-change criterion `epsilon in [0, 1]` coupling latent evaporation to moisture change.
    pub phase_change_criterion: f64,
    /// Latent heat of vaporization `L_v` [J/kg] used when `phase_change_criterion > 0`.
    pub latent_vaporization_j_kg: f64,
}

impl LuikovCouplingSpec {
    /// Disabled Luikov override (uses full Datta/Whitaker Darcy + capillary + evaporation).
    #[must_use]
    pub const fn disabled() -> Self {
        Self {
            enabled: false,
            moisture_diffusivity_m2_s: 0.0,
            thermogradient_coeff_1_per_k: 0.0,
            phase_change_criterion: 0.0,
            latent_vaporization_j_kg: 2_260_000.0,
        }
    }

    /// Validate parameters.
    pub fn validate(&self) -> Result<(), PorousError> {
        check_nonneg(
            "luikov.moisture_diffusivity_m2_s",
            self.moisture_diffusivity_m2_s,
        )?;
        check_nonneg(
            "luikov.thermogradient_coeff_1_per_k",
            self.thermogradient_coeff_1_per_k,
        )?;
        check_finite("luikov.phase_change_criterion", self.phase_change_criterion)?;
        if !(0.0..=1.0).contains(&self.phase_change_criterion) {
            return Err(PorousError::InvalidConfig {
                parameter: "luikov.phase_change_criterion",
                reason: "must lie in [0, 1]",
            });
        }
        check_nonneg(
            "luikov.latent_vaporization_j_kg",
            self.latent_vaporization_j_kg,
        )?;
        Ok(())
    }
}

/// The skin a dough closes over while it bakes: vapour crosses it far more slowly than it crosses
/// the open crumb below. The resistance sits in the outermost `thickness_m` of the food, in
/// proportion to the share of its water each part has lost, so raw dough has none.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DriedCrustSpec {
    /// Thickness of the dense skin [m].
    pub thickness_m: f64,
    /// Vapour permeability of the skin over that of still air, in (0, 1].
    pub vapor_share_of_air: f64,
}

impl DriedCrustSpec {
    /// Wheat bread crust: 3.5e-12 kg/(m s Pa) through pieces about 1.3 mm thick at 25 C, against
    /// 1.87e-10 for still air there (A. Hirte, "Extending crispness", Wageningen University 2011,
    /// tables 2-1 and 4-1, section 4.2.3; https://edepot.wur.nl/221072). Its crumb let vapour
    /// through nearly as easily as air. Measured cold and, across four doughs, between 2.5e-12
    /// and 3.6e-12; that the ratio to air holds at oven temperature is an assumption.
    #[must_use]
    pub const fn wheat_bread() -> Self {
        Self {
            thickness_m: 1.3e-3,
            vapor_share_of_air: 0.0187,
        }
    }

    /// Validate the two numbers.
    pub fn validate(&self) -> Result<(), PorousError> {
        check_pos("capillary.dried_crust.thickness_m", self.thickness_m)?;
        check_pos(
            "capillary.dried_crust.vapor_share_of_air",
            self.vapor_share_of_air,
        )?;
        if self.vapor_share_of_air > 1.0 {
            return Err(PorousError::InvalidConfig {
                parameter: "capillary.dried_crust.vapor_share_of_air",
                reason: "a crust passes at most what still air passes",
            });
        }
        Ok(())
    }

    /// The vapour conductance [kg/(s Pa)] left of an open face's film `g_film` over `area_m2`
    /// when `dried_m` of the skin has dried out, at film temperature `t_film_k`: the film and the
    /// skin in series.
    #[must_use]
    pub fn behind_film(&self, g_film: f64, area_m2: f64, dried_m: f64, t_film_k: f64) -> f64 {
        if dried_m <= 0.0 {
            return g_film;
        }
        let g_skin =
            area_m2 * self.vapor_share_of_air * D_VAPOR_AIR_REF_M2_S * MOLAR_MASS_H2O_KG_MOL
                / (UNIVERSAL_GAS_CONSTANT_J_MOL_K * t_film_k * dried_m);
        g_film * g_skin / (g_film + g_skin)
    }
}

/// 4-phase van Genuchten capillary pressure and Darcy/Fickian transport closure.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CapillaryClosureSpec {
    /// Intrinsic Darcy gas permeability `K` [m^2].
    pub intrinsic_permeability_m2: f64,
    /// Liquid-to-gas intrinsic permeability ratio `K_w / K in (0, 1]` capturing
    /// cellular membrane resistance in intact plant/meat tissues (Datta 2007).
    pub liquid_permeability_factor: f64,
    /// Irreducible liquid water saturation `S_{wr} in [0, 0.4]`.
    pub irreducible_water_saturation: f64,
    /// Van Genuchten capillary entry pressure `P_0` [Pa].
    pub van_genuchten_p0_pa: f64,
    /// Van Genuchten shape exponent `n > 1.0` (`m = 1 - 1/n`).
    pub van_genuchten_n: f64,
    /// Oil capillary suction pressure scale `P_{c,oil}` [Pa] for post-fry imbibition.
    pub oil_capillary_pressure_pa: f64,
    /// Protein denaturation expulsion pressure scale `P_{exp,max}` [Pa].
    pub expulsion_pressure_scale_pa: f64,
    /// Non-equilibrium water evaporation mass-transfer coefficient `K_evap` [1/s].
    pub evaporation_rate_coeff_per_s: f64,
    /// Non-equilibrium ethanol vaporization coefficient `K_etoh` [1/s].
    pub ethanol_evap_rate_coeff_per_s: f64,
    /// Gas-phase pore tortuosity factor `tau in (0, 1]`.
    pub gas_tortuosity: f64,
    /// Supplemental capillary moisture diffusivity [m^2/s] for bound-water redistribution.
    pub bound_water_diffusivity_m2_s: f64,
    /// Saturation exponent `p >= 0` modulating liquid bound-water diffusivity as
    /// `D_bw(S_e) = D_bw * S_e^p` with harmonic face averaging. `0` is constant
    /// diffusivity; `p > 0` shuts off liquid wicking into a desiccated crust so
    /// moisture crosses a dry crust as vapour through the pores (INRAE crust model).
    pub bound_water_moisture_exponent: f64,
    /// Exponent of the liquid relative permeability `k_rw = S_e^m`: 3 for a capillary medium
    /// (plant tissue, crumb), whose liquid paths close as it dries; 0 for a protein hydrogel
    /// (muscle), whose water moves through the swollen network at a permeability drying does not
    /// collapse (the Flory-Rehner meat-cooking models).
    pub liquid_relperm_exponent: f64,
    /// The dense skin a dough forms as it bakes; `None` for a food whose dried layer stays as open
    /// to vapour as the rest.
    pub dried_crust: Option<DriedCrustSpec>,
}

impl CapillaryClosureSpec {
    /// Standard meat/braise transport parameters (endomysial/perimysial muscle channels). The
    /// liquid permeability, 1e-16 m^2 (a three-hundredth of the gas channels' 3e-14 m^2), is
    /// fitted between two failures. At half the gas value cooked juice left a 32 mm steak 30 %
    /// lighter after a seven-minute sear, the meat in a crowded pan dried in a minute instead of
    /// steaming, and the heat that juice carried in overshot the rest. At the muscle gel's
    /// 1e-17 m^2 (the Flory-Rehner meat-cooking model, Meat Science 2007, which pairs it with a
    /// stiffer network than this closure's expulsion pressure) juice stayed in a braise, a roast
    /// and a steamed breast that gained weight. Fitted value: a 35 mm beef cut purges 6.5 % in
    /// 2 h at 55 C and 21.5 % at 75 C sous vide, a 25 mm braise shrinks 31 % in 40 min at 95 C,
    /// and a 32 mm steak seared on two 220 C faces reaches 52 C in 8 min and rises 11.7 K at rest.
    #[must_use]
    pub const fn meat_default() -> Self {
        Self {
            intrinsic_permeability_m2: 3.0e-14,
            liquid_permeability_factor: 1.0 / 300.0,
            irreducible_water_saturation: 0.08,
            van_genuchten_p0_pa: 8_000.0,
            van_genuchten_n: 2.2,
            oil_capillary_pressure_pa: 3_500.0,
            expulsion_pressure_scale_pa: 55_000.0,
            evaporation_rate_coeff_per_s: 20.0,
            ethanol_evap_rate_coeff_per_s: 15.0,
            gas_tortuosity: 0.5,
            bound_water_diffusivity_m2_s: 1.5e-9,
            bound_water_moisture_exponent: 2.0,
            liquid_relperm_exponent: 0.0,
            dried_crust: None,
        }
    }

    /// Deep-frying potato transport parameters (higher crust gas permeability,
    /// low intact-cell liquid permeability, and strong post-fry oil suction).
    #[must_use]
    pub const fn potato_fry_default() -> Self {
        Self {
            intrinsic_permeability_m2: 1.5e-14,
            liquid_permeability_factor: 0.01,
            irreducible_water_saturation: 0.04,
            van_genuchten_p0_pa: 12_000.0,
            van_genuchten_n: 2.0,
            oil_capillary_pressure_pa: 9_000.0,
            expulsion_pressure_scale_pa: 0.0,
            evaporation_rate_coeff_per_s: 250.0,
            ethanol_evap_rate_coeff_per_s: 15.0,
            gas_tortuosity: 0.6,
            bound_water_diffusivity_m2_s: 2.5e-9,
            bound_water_moisture_exponent: 0.0,
            liquid_relperm_exponent: 3.0,
            dried_crust: None,
        }
    }

    /// Bread dough/crumb porous transport parameters (Zhang & Datta 2006: high gas
    /// pore permeability `K_g ~ 4e-13 m^2`, low bound-gel liquid permeability `K_w ~ 4e-16 m^2`).
    #[must_use]
    pub const fn bread_dough_default() -> Self {
        Self {
            intrinsic_permeability_m2: 4.0e-13,
            liquid_permeability_factor: 1.0e-3,
            irreducible_water_saturation: 0.05,
            van_genuchten_p0_pa: 6_000.0,
            van_genuchten_n: 2.0,
            oil_capillary_pressure_pa: 2_000.0,
            expulsion_pressure_scale_pa: 0.0,
            evaporation_rate_coeff_per_s: 35.0,
            ethanol_evap_rate_coeff_per_s: 30.0,
            gas_tortuosity: 0.65,
            bound_water_diffusivity_m2_s: 2.0e-9,
            bound_water_moisture_exponent: 0.0,
            liquid_relperm_exponent: 3.0,
            dried_crust: Some(DriedCrustSpec::wheat_bread()),
        }
    }

    /// Zero-advection thermal-only transport (for pure Stefan conduction benchmarks).
    #[must_use]
    pub const fn zero_transport() -> Self {
        Self {
            intrinsic_permeability_m2: 0.0,
            liquid_permeability_factor: 1.0,
            irreducible_water_saturation: 0.05,
            van_genuchten_p0_pa: 5_000.0,
            van_genuchten_n: 2.0,
            oil_capillary_pressure_pa: 0.0,
            expulsion_pressure_scale_pa: 0.0,
            evaporation_rate_coeff_per_s: 0.0,
            ethanol_evap_rate_coeff_per_s: 0.0,
            gas_tortuosity: 0.5,
            bound_water_diffusivity_m2_s: 0.0,
            bound_water_moisture_exponent: 0.0,
            liquid_relperm_exponent: 3.0,
            dried_crust: None,
        }
    }

    /// Validate closure parameters.
    pub fn validate(&self) -> Result<(), PorousError> {
        check_nonneg(
            "capillary.intrinsic_permeability_m2",
            self.intrinsic_permeability_m2,
        )?;
        check_pos(
            "capillary.liquid_permeability_factor",
            self.liquid_permeability_factor,
        )?;
        if self.liquid_permeability_factor > 1.0 {
            return Err(PorousError::InvalidConfig {
                parameter: "capillary.liquid_permeability_factor",
                reason: "liquid_permeability_factor must lie in (0, 1]",
            });
        }
        check_finite(
            "capillary.irreducible_water_saturation",
            self.irreducible_water_saturation,
        )?;
        if !(0.0..=0.5).contains(&self.irreducible_water_saturation) {
            return Err(PorousError::InvalidConfig {
                parameter: "capillary.irreducible_water_saturation",
                reason: "must lie in [0, 0.5]",
            });
        }
        check_nonneg("capillary.van_genuchten_p0_pa", self.van_genuchten_p0_pa)?;
        check_finite("capillary.van_genuchten_n", self.van_genuchten_n)?;
        if self.van_genuchten_n <= 1.0 {
            return Err(PorousError::InvalidConfig {
                parameter: "capillary.van_genuchten_n",
                reason: "van Genuchten n must be strictly > 1.0",
            });
        }
        check_nonneg(
            "capillary.oil_capillary_pressure_pa",
            self.oil_capillary_pressure_pa,
        )?;
        check_nonneg(
            "capillary.expulsion_pressure_scale_pa",
            self.expulsion_pressure_scale_pa,
        )?;
        check_nonneg(
            "capillary.evaporation_rate_coeff_per_s",
            self.evaporation_rate_coeff_per_s,
        )?;
        check_nonneg(
            "capillary.ethanol_evap_rate_coeff_per_s",
            self.ethanol_evap_rate_coeff_per_s,
        )?;
        check_pos("capillary.gas_tortuosity", self.gas_tortuosity)?;
        if self.gas_tortuosity > 1.0 {
            return Err(PorousError::InvalidConfig {
                parameter: "capillary.gas_tortuosity",
                reason: "tortuosity must lie in (0, 1]",
            });
        }
        check_nonneg(
            "capillary.bound_water_diffusivity_m2_s",
            self.bound_water_diffusivity_m2_s,
        )?;
        check_nonneg(
            "capillary.bound_water_moisture_exponent",
            self.bound_water_moisture_exponent,
        )?;
        check_nonneg(
            "capillary.liquid_relperm_exponent",
            self.liquid_relperm_exponent,
        )?;
        if let Some(crust) = self.dried_crust {
            crust.validate()?;
        }
        Ok(())
    }

    /// Evaluate 4-phase mobile saturation `S_e`, regularized van Genuchten
    /// capillary pressure `P_c(S_e)` [Pa], Corey liquid `k_rw = S_e^m` (`m` the closure's
    /// [`Self::liquid_relperm_exponent`]), and the gas relative
    /// permeability `k_rg = S_g`, linear in the true gas saturation as in the food porous-media
    /// frying and roasting models (Halder, Dhall & Datta 2007, `1 - 1.1 S_w`; Warning et al.,
    /// `S_g`). A soil's cubic law left wet cooking tissue at 10-20 % gas with a hundredth of that
    /// mobility, too little to carry off the steam its own boiling raised.
    #[must_use]
    pub fn evaluate_four_phase(
        &self,
        s_w: f64,
        s_ice: f64,
        s_o: f64,
        s_g: f64,
    ) -> (f64, f64, f64, f64) {
        let s_open = (1.0 - s_ice - s_o).max(1.0e-4);
        let denom = (s_open - self.irreducible_water_saturation).max(1.0e-4);
        let raw_se = (s_w - self.irreducible_water_saturation) / denom;
        let s_e = smooth_clamp(raw_se, 1.0e-4, 1.0 - 1.0e-4);
        let m = 1.0 - 1.0 / self.van_genuchten_n;
        let inner = (pow(s_e, -1.0 / m) - 1.0).max(0.0);
        let p_c = self.van_genuchten_p0_pa * pow(inner, 1.0 / self.van_genuchten_n);
        let k_rw = pow(s_e, self.liquid_relperm_exponent);
        let k_rg = smooth_clamp(s_g, 0.0, 1.0);
        (s_e, p_c, k_rw, k_rg)
    }
}

/// 1D ALE volumetric deformation law parameters (protein shrinkage, yeast/steam
/// dough oven-spring with gelatinization setting, and freezing +9% ice expansion).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AleDeformationSpec {
    /// Enable protein/drying volumetric shrinkage.
    pub shrinkage_enabled: bool,
    /// Enable viscoelastic gas-pore inflation (proofing & oven-spring).
    pub dough_expansion_enabled: bool,
    /// Enable Ice Ih +9.06% freezing volumetric expansion strain `eps_dot_freeze`.
    pub freezing_expansion_enabled: bool,
    /// Viscosity [Pa s] of the dough between its bubbles, before setting, as a slow stretch or
    /// squeeze of dense dough measures it (three times the shear viscosity).
    pub dough_matrix_viscosity_pa_s: f64,
    /// Stiffness multiplier `gamma_set` when starch/gluten sets (`60-80 C`).
    pub dough_setting_stiffness_gain: f64,
    /// Setting midpoint temperature [K] (`~343.15 K = 70 C`).
    pub dough_setting_temp_k: f64,
    /// Setting transition width [K] (`~5 K`).
    pub dough_setting_width_k: f64,
    /// Maximum allowed volumetric expansion ratio `V / V_0` (`> 1.0`, e.g. `4.0`).
    pub max_volume_ratio: f64,
    /// Drying shrinkage coupling coefficient `alpha_dry >= 0`.
    pub drying_shrinkage_coeff: f64,
}

impl AleDeformationSpec {
    /// Rigid fixed-mesh mode (still permits optional freezing expansion if toggled).
    #[must_use]
    pub const fn rigid() -> Self {
        Self {
            shrinkage_enabled: false,
            dough_expansion_enabled: false,
            freezing_expansion_enabled: false,
            dough_matrix_viscosity_pa_s: 1.0e8,
            dough_setting_stiffness_gain: 200.0,
            dough_setting_temp_k: 343.15,
            dough_setting_width_k: 5.0,
            max_volume_ratio: 4.0,
            drying_shrinkage_coeff: 0.0,
        }
    }

    /// Freezing-safe rigid-cooking mode (enables +9% freezing ice expansion).
    #[must_use]
    pub const fn freezing_enabled_default() -> Self {
        Self {
            freezing_expansion_enabled: true,
            ..Self::rigid()
        }
    }

    /// Muscle-meat thermal denaturation shrinkage + freezing expansion.
    #[must_use]
    pub const fn meat_shrinkage_default() -> Self {
        Self {
            shrinkage_enabled: true,
            dough_expansion_enabled: false,
            freezing_expansion_enabled: true,
            dough_matrix_viscosity_pa_s: 1.0e8,
            dough_setting_stiffness_gain: 200.0,
            dough_setting_temp_k: 343.15,
            dough_setting_width_k: 5.0,
            max_volume_ratio: 2.0,
            drying_shrinkage_coeff: 0.12,
        }
    }

    /// Yeast bread dough proofing + oven-spring locked at 60-80 C starch/gluten setting.
    #[must_use]
    pub const fn bread_oven_spring_default() -> Self {
        Self {
            shrinkage_enabled: false,
            dough_expansion_enabled: true,
            freezing_expansion_enabled: true,
            // Strong flour, 66 % water, no yeast and no improver, creep under 499 Pa: 9.1e5
            // (4.8e5 to 12.2e5 with reducers and oxidizers; Matsushita and others, Food Science
            // and Technology Research 25, 2019, 237-243, table 1, doi 10.3136/fstr.25.237).
            // That warm dough is thinner until its starch swells is left out.
            dough_matrix_viscosity_pa_s: 9.1e5,
            dough_setting_stiffness_gain: 800.0,
            dough_setting_temp_k: 343.15, // 70 C crumb setting
            dough_setting_width_k: 5.0,
            max_volume_ratio: 4.5,
            drying_shrinkage_coeff: 0.0,
        }
    }

    /// Gas overpressure over the rate of volumetric strain [Pa s] for dough that is `gas` parts
    /// bubbles by volume. A bubble of radius a in its shell of incompressible liquid of shear
    /// viscosity s needs 4 s (a'/a) (1 - gas), and the whole swells at 3 gas (a'/a), so the ratio
    /// is (4/3) s (1 - gas) / gas: well-risen dough gives way far more easily than raw dough.
    #[must_use]
    pub fn swelling_viscosity_pa_s(&self, gas: f64) -> f64 {
        let gas = gas.clamp(1.0e-3, 1.0 - 1.0e-3);
        4.0 / 9.0 * self.dough_matrix_viscosity_pa_s * (1.0 - gas) / gas
    }

    /// Validate ALE parameters.
    pub fn validate(&self) -> Result<(), PorousError> {
        check_pos(
            "ale.dough_matrix_viscosity_pa_s",
            self.dough_matrix_viscosity_pa_s,
        )?;
        check_nonneg(
            "ale.dough_setting_stiffness_gain",
            self.dough_setting_stiffness_gain,
        )?;
        check_pos("ale.dough_setting_temp_k", self.dough_setting_temp_k)?;
        check_pos("ale.dough_setting_width_k", self.dough_setting_width_k)?;
        check_pos("ale.max_volume_ratio", self.max_volume_ratio)?;
        if self.max_volume_ratio < 1.0 {
            return Err(PorousError::InvalidConfig {
                parameter: "ale.max_volume_ratio",
                reason: "max_volume_ratio must be >= 1.0",
            });
        }
        check_nonneg("ale.drying_shrinkage_coeff", self.drying_shrinkage_coeff)?;
        Ok(())
    }

    /// Viscoelastic dough setting factor in `[0, 1]` transitioning over `60-80 C`
    /// plus starch gelatinization progress `xi_gel`.
    #[must_use]
    pub fn setting_lock_fraction(&self, temperature_k: f64, xi_starch_gel: f64) -> f64 {
        let thermal_set = 0.5
            * (1.0
                + tanh(
                    ((temperature_k - self.dough_setting_temp_k) / self.dough_setting_width_k)
                        .clamp(-40.0, 40.0),
                ));
        let gel_set = xi_starch_gel.clamp(0.0, 1.0);
        (0.5 * thermal_set + 0.5 * gel_set).clamp(0.0, 1.0)
    }
}

/// Declared First-Law boundary-work contract for the `[S]` 1D porous solver.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum EnthalpyGaugeContract {
    /// `[S]` isobaric enthalpy gauge on `janaf-298.15K-formation`: audits
    /// `sum_i (|P_g - P_atm| * |Delta_V| + V * |Delta_P_g|)` every step.
    IsobaricEnthalpyS {
        /// Maximum admitted non-isobaric work ratio before warning/refusal.
        max_work_ratio: f64,
        /// If `true`, steps exceeding `max_work_ratio` refuse with
        /// [`PorousError::IsobaricGaugeExceeded`].
        enforce_strict: bool,
    },
}

impl Default for EnthalpyGaugeContract {
    fn default() -> Self {
        Self::IsobaricEnthalpyS {
            max_work_ratio: 0.05,
            enforce_strict: false,
        }
    }
}

/// Complete thermophysical, sorption, transport, deformation, and kinetics
/// specification for a 1D porous food/material body.
#[derive(Debug, Clone, PartialEq)]
pub struct PorousMaterialSpec {
    /// Initial condensed proximate composition (`KM0.2` Choi-Okos).
    pub proximate: ProximateComposition,
    /// GAB moisture sorption isotherm (`KM0.1`).
    pub sorption: GabIsothermV1,
    /// 4-phase capillary and Darcy/Fickian transport closure.
    pub capillary: CapillaryClosureSpec,
    /// 1D ALE deformation specification.
    pub ale: AleDeformationSpec,
    /// Card-driven culinary kinetics pack.
    pub kinetics: KineticsPack,
    /// Optional Luikov coupled drying closure.
    pub luikov: LuikovCouplingSpec,
    /// Optional constant-property thermal override for analytical G1 benchmarks.
    pub constant_thermal_override: Option<ConstantThermalOverride>,
    /// Intrinsic dry solid skeleton density `rho_s` [kg/m^3].
    pub solid_density_kg_m3: f64,
    /// Initial gas-phase porosity `phi_g0` (`S_g0 * phi_0`) in `[0.01, 0.70]`.
    pub initial_gas_volume_fraction: f64,
    /// Initial fermentable glucose mass fraction of total dry solids `[0, 0.5]`.
    pub initial_sugar_fraction_of_solids: f64,
    /// Reference atmospheric pressure `P_atm` [Pa].
    pub ambient_pressure_pa: f64,
    /// Dry-basis moisture threshold defining desiccated crust (`crust_mm` probe).
    pub crust_moisture_threshold: f64,
    /// Whether the gas sits as bubbles in a continuous condensed matrix (a dough, a crumb), so
    /// heat is conducted round it. A solver given a Krischer fraction uses that instead.
    pub gas_in_bubbles: bool,
    /// Declared First-Law enthalpy gauge contract.
    pub enthalpy_gauge: EnthalpyGaugeContract,
}

impl PorousMaterialSpec {
    /// Validate every sub-specification.
    pub fn validate(&self) -> Result<(), PorousError> {
        self.capillary.validate()?;
        self.ale.validate()?;
        self.kinetics.validate()?;
        self.luikov.validate()?;
        if let Some(ov) = self.constant_thermal_override {
            ov.validate()?;
        }
        check_pos("material.solid_density_kg_m3", self.solid_density_kg_m3)?;
        check_finite(
            "material.initial_gas_volume_fraction",
            self.initial_gas_volume_fraction,
        )?;
        if !(0.005..=0.80).contains(&self.initial_gas_volume_fraction) {
            return Err(PorousError::InvalidConfig {
                parameter: "material.initial_gas_volume_fraction",
                reason: "must lie in [0.005, 0.80]",
            });
        }
        check_finite(
            "material.initial_sugar_fraction_of_solids",
            self.initial_sugar_fraction_of_solids,
        )?;
        if !(0.0..=0.50).contains(&self.initial_sugar_fraction_of_solids) {
            return Err(PorousError::InvalidConfig {
                parameter: "material.initial_sugar_fraction_of_solids",
                reason: "must lie in [0.0, 0.50]",
            });
        }
        check_pos("material.ambient_pressure_pa", self.ambient_pressure_pa)?;
        check_pos(
            "material.crust_moisture_threshold",
            self.crust_moisture_threshold,
        )?;
        let EnthalpyGaugeContract::IsobaricEnthalpyS { max_work_ratio, .. } = self.enthalpy_gauge;
        check_pos("material.enthalpy_gauge.max_work_ratio", max_work_ratio)?;
        Ok(())
    }

    /// Lean beef muscle preset (USDA proximate 73% water, 21% protein, 5% fat, 1% ash).
    pub fn lean_beef() -> Result<Self, PorousError> {
        let proximate = ProximateComposition::from_fractions_with_raoult_freezing(
            ProximateFractions {
                water: 0.73,
                protein: 0.21,
                fat: 0.05,
                carbohydrate: 0.0,
                fiber: 0.0,
                ash: 0.01,
            },
            0.4,
            0.09,
        )?;
        Ok(Self {
            proximate,
            sorption: GabIsothermV1::lean_beef_v1(),
            capillary: CapillaryClosureSpec::meat_default(),
            ale: AleDeformationSpec::meat_shrinkage_default(),
            kinetics: KineticsPack::beef_steak(),
            luikov: LuikovCouplingSpec::disabled(),
            constant_thermal_override: None,
            solid_density_kg_m3: 1_310.0,
            initial_gas_volume_fraction: 0.04,
            initial_sugar_fraction_of_solids: 0.0,
            ambient_pressure_pa: STANDARD_ATMOSPHERE_PA,
            crust_moisture_threshold: 0.35,
            gas_in_bubbles: false,
            enthalpy_gauge: EnthalpyGaugeContract::default(),
        })
    }

    /// Potato tissue preset (USDA proximate 79% water, 2% protein, 17% carb, 1.5% fiber, 0.5% ash).
    pub fn potato_fry() -> Result<Self, PorousError> {
        let proximate = ProximateComposition::from_fractions_with_raoult_freezing(
            ProximateFractions {
                water: 0.79,
                protein: 0.02,
                fat: 0.0,
                carbohydrate: 0.17,
                fiber: 0.015,
                ash: 0.005,
            },
            0.4,
            0.18,
        )?;
        Ok(Self {
            proximate,
            sorption: GabIsothermV1::potato_tissue_v1(),
            capillary: CapillaryClosureSpec::potato_fry_default(),
            ale: AleDeformationSpec::freezing_enabled_default(),
            kinetics: KineticsPack::potato_fry(),
            luikov: LuikovCouplingSpec::disabled(),
            constant_thermal_override: None,
            solid_density_kg_m3: 1_540.0,
            initial_gas_volume_fraction: 0.06,
            initial_sugar_fraction_of_solids: 0.0,
            ambient_pressure_pa: STANDARD_ATMOSPHERE_PA,
            crust_moisture_threshold: 0.30,
            gas_in_bubbles: false,
            enthalpy_gauge: EnthalpyGaugeContract::default(),
        })
    }

    /// Rigid, inert 99%-water Stefan phase-change slab preset with freezing
    /// point `t_freeze_k` [K] and zero capillary/ALE/reaction transport.
    pub fn stefan_water_slab(t_freeze_k: f64) -> Result<Self, PorousError> {
        let mut mat = Self::lean_beef()?;
        mat.proximate = ProximateComposition::new(
            ProximateFractions {
                water: 0.99,
                protein: 0.01,
                fat: 0.0,
                carbohydrate: 0.0,
                fiber: 0.0,
                ash: 0.0,
            },
            0.0,
            t_freeze_k,
        )?;
        mat.initial_gas_volume_fraction = 0.01;
        mat.capillary = CapillaryClosureSpec::zero_transport();
        mat.ale = AleDeformationSpec::rigid();
        mat.kinetics = KineticsPack::inert();
        mat.luikov = LuikovCouplingSpec::disabled();
        Ok(mat)
    }

    /// Yeast bread dough preset (42% water, 9% protein, 2% fat, 45% carb, 1% fiber, 1% ash,
    /// 6% fermentable glucose of dry solids, initial air porosity 0.18).
    pub fn bread_dough() -> Result<Self, PorousError> {
        let proximate = ProximateComposition::from_fractions_with_raoult_freezing(
            ProximateFractions {
                water: 0.42,
                protein: 0.09,
                fat: 0.02,
                carbohydrate: 0.45,
                fiber: 0.01,
                ash: 0.01,
            },
            0.4,
            0.22,
        )?;
        Ok(Self {
            proximate,
            sorption: GabIsothermV1::bread_crumb_v1(),
            capillary: CapillaryClosureSpec::bread_dough_default(),
            ale: AleDeformationSpec::bread_oven_spring_default(),
            kinetics: KineticsPack::bread_dough(),
            luikov: LuikovCouplingSpec::disabled(),
            constant_thermal_override: None,
            solid_density_kg_m3: 1_480.0,
            initial_gas_volume_fraction: 0.18,
            initial_sugar_fraction_of_solids: 0.06,
            ambient_pressure_pa: STANDARD_ATMOSPHERE_PA,
            crust_moisture_threshold: 0.18,
            gas_in_bubbles: true,
            enthalpy_gauge: EnthalpyGaugeContract::default(),
        })
    }

    /// Glucose formation enthalpy [J/kg] pinned consistently to the card's
    /// `delta_h_ferm_j_per_mol_co2` so `C6H12O6 -> 2 C2H5OH(l) + 2 CO2(g)`
    /// releases `-2 * delta_h_ferm_j_per_mol_co2` automatically under constant `H_i`.
    #[must_use]
    pub fn sugar_formation_enthalpy_298k_j_kg(&self) -> f64 {
        let products_molar =
            2.0 * ETOH_LIQUID_FORMATION_ENTHALPY_298K_J_KG * MOLAR_MASS_ETOH_KG_MOL
                + 2.0 * CO2_GAS_FORMATION_ENTHALPY_298K_J_KG * MOLAR_MASS_CO2_KG_MOL;
        let delta_h_per_mol_glucose = 2.0 * self.kinetics.fermentation.delta_h_ferm_j_per_mol_co2;
        (products_molar - delta_h_per_mol_glucose) / MOLAR_MASS_GLUCOSE_KG_MOL
    }
}

/// Primary conservative cell state on the moving 1D ALE finite-volume mesh.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PorousCellState {
    /// Moving cell volume `V_i(t)` [m^3].
    pub volume_m3: f64,
    /// Structural dry solid matrix mass `M_{s,i}` [kg].
    pub m_s: f64,
    /// Fermentable glucose (`C6H12O6`) mass `M_{sugar,i}` [kg].
    pub m_sugar: f64,
    /// Liquid water mass `M_{w,i}` [kg].
    pub m_w: f64,
    /// Ice Ih mass `M_{ice,i}` [kg].
    pub m_ice: f64,
    /// Water vapor mass `M_{v,i}` [kg].
    pub m_v: f64,
    /// Dry gas / air mass `M_{a,i}` [kg].
    pub m_a: f64,
    /// Imbibed mobile lipid / frying oil mass `M_{o,i}` [kg].
    pub m_o: f64,
    /// Carbon dioxide mass `M_{CO2,i}` [kg].
    pub m_co2: f64,
    /// Liquid fermentation ethanol mass `M_{EtOH,l,i}` [kg] (Round-2 Physics #6).
    pub m_etoh_l: f64,
    /// Vapor fermentation ethanol mass `M_{EtOH,v,i}` [kg] (Round-2 Physics #6).
    pub m_etoh_v: f64,
    /// Total cell enthalpy `H_i` [J] on `janaf-298.15K-formation` including
    /// formation enthalpy and `sum_r Delta_H_r * m_s * xi_r`.
    pub total_enthalpy_j: f64,
    /// Cell temperature `T_i` [K] consistent with `total_enthalpy_j`.
    pub temperature_k: f64,
    /// Cell kinetic progress vector and safety integrals.
    pub kinetics: KineticsState,
}

impl PorousCellState {
    /// Total conserved cell mass [kg].
    #[must_use]
    pub fn total_mass_kg(&self) -> f64 {
        self.m_s
            + self.m_sugar
            + self.m_w
            + self.m_ice
            + self.m_v
            + self.m_a
            + self.m_o
            + self.m_co2
            + self.m_etoh_l
            + self.m_etoh_v
    }

    /// Total dry solid mass (`m_s + m_sugar`) [kg].
    #[must_use]
    pub fn total_dry_solid_kg(&self) -> f64 {
        self.m_s + self.m_sugar
    }

    /// Dry-basis liquid moisture content `X_w = m_w / (m_s + m_sugar)`.
    #[must_use]
    pub fn dry_basis_water(&self) -> f64 {
        let dry = self.total_dry_solid_kg();
        if dry > 1.0e-15 { self.m_w / dry } else { 0.0 }
    }

    /// Cell porosity `phi = clamp(1 - V_s / V, POROSITY_MIN, POROSITY_MAX)`.
    #[must_use]
    pub fn porosity(&self, rho_solid_kg_m3: f64) -> f64 {
        if self.volume_m3 <= 0.0 || rho_solid_kg_m3 <= 0.0 {
            return POROSITY_MIN;
        }
        let v_solid = self.total_dry_solid_kg() / rho_solid_kg_m3;
        (1.0 - v_solid / self.volume_m3).clamp(POROSITY_MIN, POROSITY_MAX)
    }

    /// Phase saturations `(S_w, S_ice, S_o, S_g)` summing identically to `1.0`.
    #[must_use]
    pub fn saturations(&self, rho_solid_kg_m3: f64) -> (f64, f64, f64, f64) {
        let phi = self.porosity(rho_solid_kg_m3);
        let v_pore = (phi * self.volume_m3).max(1.0e-18);
        let v_liq = self.m_w / RHO_WATER_KG_M3 + self.m_etoh_l / RHO_ETOH_LIQ_KG_M3;
        let v_ice = self.m_ice / RHO_ICE_KG_M3;
        let v_oil = self.m_o / RHO_OIL_KG_M3;
        let mut s_w = (v_liq / v_pore).max(0.0);
        let mut s_ice = (v_ice / v_pore).max(0.0);
        let mut s_o = (v_oil / v_pore).max(0.0);
        let s_cond = s_w + s_ice + s_o;
        let max_cond = 1.0 - GAS_SATURATION_FLOOR;
        if s_cond > max_cond && s_cond > 0.0 {
            let scale = max_cond / s_cond;
            s_w *= scale;
            s_ice *= scale;
            s_o *= scale;
        }
        let s_g = (1.0 - s_w - s_ice - s_o).max(GAS_SATURATION_FLOOR);
        (s_w, s_ice, s_o, s_g)
    }

    /// True uncompressed gas saturation `1 - (V_liq + V_ice + V_oil) / V_pore`
    /// without flooring (used to verify Round-2 Physics #7 `S_g > 0` strictly!).
    #[must_use]
    pub fn raw_gas_saturation(&self, rho_solid_kg_m3: f64) -> f64 {
        let phi = self.porosity(rho_solid_kg_m3);
        let v_pore = (phi * self.volume_m3).max(1.0e-18);
        let v_cond = self.m_w / RHO_WATER_KG_M3
            + self.m_etoh_l / RHO_ETOH_LIQ_KG_M3
            + self.m_ice / RHO_ICE_KG_M3
            + self.m_o / RHO_OIL_KG_M3;
        1.0 - v_cond / v_pore
    }

    /// Ideal-gas pore pressure `P_g` [Pa] and partial pressures `(p_v, p_co2, p_etoh_v)` [Pa].
    #[must_use]
    pub fn gas_pressures_pa(&self, rho_solid_kg_m3: f64) -> (f64, f64, f64, f64) {
        let phi = self.porosity(rho_solid_kg_m3);
        let (_, _, _, s_g) = self.saturations(rho_solid_kg_m3);
        let v_gas = (phi * s_g * self.volume_m3).max(1.0e-18);
        let rt_over_v = UNIVERSAL_GAS_CONSTANT_J_MOL_K * self.temperature_k / v_gas;
        let p_v = (self.m_v / MOLAR_MASS_H2O_KG_MOL) * rt_over_v;
        let p_a = (self.m_a / MOLAR_MASS_AIR_KG_MOL) * rt_over_v;
        let p_co2 = (self.m_co2 / MOLAR_MASS_CO2_KG_MOL) * rt_over_v;
        let p_etoh = (self.m_etoh_v / MOLAR_MASS_ETOH_KG_MOL) * rt_over_v;
        (p_v + p_a + p_co2 + p_etoh, p_v, p_co2, p_etoh)
    }

    /// Validate all cell masses, volume, enthalpy, temperature, and kinetics.
    pub fn validate(&self) -> Result<(), PorousError> {
        check_pos("cell.volume_m3", self.volume_m3)?;
        check_pos("cell.temperature_k", self.temperature_k)?;
        check_finite("cell.total_enthalpy_j", self.total_enthalpy_j)?;
        for (name, m) in [
            ("cell.m_s", self.m_s),
            ("cell.m_sugar", self.m_sugar),
            ("cell.m_w", self.m_w),
            ("cell.m_ice", self.m_ice),
            ("cell.m_v", self.m_v),
            ("cell.m_a", self.m_a),
            ("cell.m_o", self.m_o),
            ("cell.m_co2", self.m_co2),
            ("cell.m_etoh_l", self.m_etoh_l),
            ("cell.m_etoh_v", self.m_etoh_v),
        ] {
            check_nonneg(name, m)?;
        }
        self.kinetics.validate()
    }
}

/// Complete 1D ALE porous body state across all `N` cells.
#[derive(Debug, Clone, PartialEq)]
pub struct PorousState1d {
    /// Elapsed physical simulation time [s].
    pub time_s: f64,
    /// Initial total body mass [kg] (for `cook_yield_ppm`).
    pub initial_mass_kg: f64,
    /// Initial total body volume [m^3] (for `volume_ratio`).
    pub initial_volume_m3: f64,
    /// Ordered finite-volume cells from inner/center (`0`) to outer surface (`N - 1`).
    pub cells: Vec<PorousCellState>,
}

impl PorousState1d {
    /// Total conserved mass across all cells [kg].
    #[must_use]
    pub fn total_mass_kg(&self) -> f64 {
        self.cells.iter().map(PorousCellState::total_mass_kg).sum()
    }

    /// Total conserved enthalpy across all cells [J] on `janaf-298.15K-formation`.
    #[must_use]
    pub fn total_enthalpy_j(&self) -> f64 {
        self.cells.iter().map(|c| c.total_enthalpy_j).sum()
    }

    /// Total current volume [m^3].
    #[must_use]
    pub fn total_volume_m3(&self) -> f64 {
        self.cells.iter().map(|c| c.volume_m3).sum()
    }

    /// Volume ratio `V(t) / V(0)`.
    #[must_use]
    pub fn volume_ratio(&self) -> f64 {
        if self.initial_volume_m3 > 0.0 {
            self.total_volume_m3() / self.initial_volume_m3
        } else {
            1.0
        }
    }

    /// Retained mass yield fraction `M(t) / M(0)`.
    #[must_use]
    pub fn yield_ratio(&self) -> f64 {
        if self.initial_mass_kg > 0.0 {
            self.total_mass_kg() / self.initial_mass_kg
        } else {
            1.0
        }
    }

    /// Total liquid + vapor + ice water inventory [kg].
    #[must_use]
    pub fn total_h2o_kg(&self) -> f64 {
        self.cells.iter().map(|c| c.m_w + c.m_ice + c.m_v).sum()
    }

    /// Total liquid + vapor ethanol inventory [kg].
    #[must_use]
    pub fn total_etoh_kg(&self) -> f64 {
        self.cells.iter().map(|c| c.m_etoh_l + c.m_etoh_v).sum()
    }

    /// Total CO2 inventory [kg].
    #[must_use]
    pub fn total_co2_kg(&self) -> f64 {
        self.cells.iter().map(|c| c.m_co2).sum()
    }

    /// Total imbibed oil inventory [kg].
    #[must_use]
    pub fn total_oil_kg(&self) -> f64 {
        self.cells.iter().map(|c| c.m_o).sum()
    }

    /// Total fermentable glucose inventory [kg].
    #[must_use]
    pub fn total_sugar_kg(&self) -> f64 {
        self.cells.iter().map(|c| c.m_sugar).sum()
    }

    /// Minimum interior temperature [K] across all cells.
    #[must_use]
    pub fn coldest_temperature_k(&self) -> f64 {
        self.cells
            .iter()
            .map(|c| c.temperature_k)
            .fold(f64::INFINITY, f64::min)
    }

    /// Coldest-node cumulative USDA FSIS pasteurization integral `P_{T_ref}^z` [s].
    #[must_use]
    pub fn coldest_pasteurization_s(&self) -> f64 {
        self.cells
            .iter()
            .map(|c| c.kinetics.pasteurization_s)
            .fold(f64::INFINITY, f64::min)
    }

    /// Worst-cell cumulative FDA danger-zone residence time [s].
    #[must_use]
    pub fn max_fda_danger_zone_s(&self) -> f64 {
        self.cells
            .iter()
            .map(|c| c.kinetics.fda_danger_zone_s)
            .fold(0.0, f64::max)
    }
}

/// Boundary condition mode at one face of the 1D porous body.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum FaceFluxMode {
    /// Zero heat and zero mass flux (adiabatic / symmetry axis).
    Insulated,
    /// Prescribed surface temperature `t_surface_k` [K] (held exactly at the face, conducted
    /// across the face cell's node-to-face distance)
    /// and optional prescribed dry-basis surface moisture `x_w_surface` (for Luikov).
    Dirichlet {
        /// Surface temperature [K].
        t_surface_k: f64,
        /// Optional prescribed dry-basis surface moisture `X_w` (`None` = zero mass flux).
        x_w_surface: Option<f64>,
    },
    /// Convective Robin heat + vapor/gas/oil exchange with ambient/fryer/oven fluid.
    Convective {
        /// Convective + radiative surface heat-transfer coefficient `h` [W/(m^2 K)].
        h_conv_w_m2_k: f64,
        /// Ambient fluid temperature `T_inf` [K].
        t_ambient_k: f64,
        /// Vapor/gas surface mass-transfer coefficient `h_m` [m/s].
        h_mass_m_s: f64,
        /// Ambient water vapor partial pressure `p_{v,inf}` [Pa].
        p_vapor_ambient_pa: f64,
        /// Ambient total pressure `P_inf` [Pa].
        p_ambient_pa: f64,
        /// External oil film availability (`true` during frying immersion AND post-lift
        /// cooling so negative `Delta P_g` drives capillary oil imbibition).
        surface_oil_film: bool,
        /// External oil hydraulic conductance [m / (Pa s)] (`K_surf / (mu_o * delta_film)`).
        oil_transfer_conductance_m_per_pa_s: f64,
        /// Optional Luikov convective mass Biot transfer coefficient `h_m_luikov` [m/s]
        /// with equilibrium surface moisture `x_w_eq`.
        luikov_mass_transfer: Option<(f64, f64)>,
        /// Net absorbed radiative sensible heat flux at the face [W/m^2] (positive INTO body).
        /// Enters the thermal face balance and surface temperature reconstruction while leaving
        /// ambient air temperature, ambient vapour partial pressure, and `h_mass_m_s` unchanged
        /// (`0.0` is bit-identical to pure convection).
        q_rad_w_m2: f64,
    },
    /// Prescribed heat flow `q_in_w` [W] positive INTO body (used by `fs-ports::Component`).
    PrescribedHeat {
        /// Total heat rate [W] entering through this face.
        q_in_w: f64,
    },
}

/// Full boundary conditions for one standalone `PorousSolver1d` step.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BoundaryCondition1d {
    /// Inner face (`r = 0`; must be `Insulated` for `Cylinder`/`Sphere` symmetry).
    pub inner: FaceFluxMode,
    /// Outer face (`r = R` or `x = L`).
    pub outer: FaceFluxMode,
}

/// Time-stepping and implicit solver tolerances for [`PorousSolver1d`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StepConfig1d {
    /// Time-integration implicitness weight `theta in [0.5, 1.0]` (`0.5` = Crank-Nicolson
    /// 2nd-order; `1.0` = Backward Euler L-stable).
    pub theta: f64,
    /// Maximum Newton/Picard iterations per implicit conduction solve.
    pub max_newton_iters: usize,
    /// Relative enthalpy residual tolerance for implicit thermal convergence.
    pub thermal_rel_tol: f64,
}

impl Default for StepConfig1d {
    fn default() -> Self {
        Self {
            theta: 0.5,
            max_newton_iters: 24,
            thermal_rel_tol: 1.0e-11,
        }
    }
}

/// Explicit stream inflows applied directly to the outer cell by `PorousBody1d`.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct DirectBoundaryStreamIn {
    /// Gas-stream enthalpy rate [W] positive INTO body.
    pub gas_enthalpy_rate_w: f64,
    /// Gas-stream species mass rates [kg/s] positive INTO body.
    pub gas_dm_v_kg_s: f64,
    /// Gas-stream ethanol vapor mass rate [kg/s] positive INTO body.
    pub gas_dm_etoh_v_kg_s: f64,
    /// Gas-stream CO2 mass rate [kg/s] positive INTO body.
    pub gas_dm_co2_kg_s: f64,
    /// Gas-stream dry/inert gas mass rate [kg/s] positive INTO body.
    pub gas_dm_a_kg_s: f64,
    /// Liquid-stream enthalpy rate [W] positive INTO body.
    pub liq_enthalpy_rate_w: f64,
    /// Liquid-stream water mass rate [kg/s] positive INTO body.
    pub liq_dm_w_kg_s: f64,
    /// Liquid-stream ethanol liquid mass rate [kg/s] positive INTO body.
    pub liq_dm_etoh_l_kg_s: f64,
    /// Liquid-stream triglyceride oil mass rate [kg/s] positive INTO body.
    pub liq_dm_o_kg_s: f64,
    /// Liquid-stream glucose sugar mass rate [kg/s] positive INTO body.
    pub liq_dm_sugar_kg_s: f64,
}

/// Conservation, convergence, and `[S]` isobaric-gauge audit receipt for one step.
#[derive(Debug, Clone, PartialEq)]
pub struct StepReceipt1d {
    /// Exact net heat entering through inner face over the step [J].
    pub inner_heat_in_j: f64,
    /// Exact net heat entering through outer face over the step [J].
    pub outer_heat_in_j: f64,
    /// Exact net stream enthalpy entering through boundaries over the step [J].
    pub boundary_stream_enthalpy_in_j: f64,
    /// Exact total volumetric heat applied over the step [J].
    pub volumetric_heat_in_j: f64,
    /// Exact net boundary mass entering over the step [kg].
    pub boundary_mass_in_kg: f64,
    /// Step-average inner surface temperature [K].
    pub inner_surface_temp_k: f64,
    /// Step-average outer surface temperature [K].
    pub outer_surface_temp_k: f64,
    /// Total glucose consumed by yeast fermentation across all cells [kg].
    pub total_sugar_consumed_kg: f64,
    /// Total ethanol produced by yeast fermentation across all cells [kg].
    pub total_etoh_produced_kg: f64,
    /// Total CO2 produced by yeast fermentation across all cells [kg].
    pub total_co2_produced_kg: f64,
    /// Reconstructed ALE mesh face velocities `v_{mesh,i+1/2}` [m/s] (length `N + 1`).
    pub mesh_face_velocities_m_s: Vec<f64>,
    /// Final nonlinear thermal residual norm.
    pub thermal_residual: f64,
    /// Number of Newton iterations taken in the thermal solve.
    pub thermal_iterations: usize,
    /// Audited non-isobaric boundary/compressibility work bound
    /// `sum_i (|P_g - P_atm| * |Delta_V| + V * |Delta_P_g|)` [J].
    pub isobaric_work_bound_j: f64,
    /// Dimensionless ratio of `isobaric_work_bound_j` to thermal energy scale.
    pub isobaric_work_ratio: f64,
    /// Whether `isobaric_work_ratio <= max_work_ratio`.
    pub isobaric_gauge_within_bound: bool,
    /// Relative total mass conservation defect `|Delta M - M_in| / max(M, 1)`.
    pub mass_conservation_defect: f64,
    /// Relative total enthalpy conservation defect `|Delta H - E_in| / max(|H|, |E_in|, 1)`.
    pub enthalpy_conservation_defect: f64,
}

/// Conservative 1D ALE finite-volume deformable multiphase porous solver.
#[derive(Debug, Clone)]
pub struct PorousSolver1d {
    geometry: Geometry1d,
    n_cells: usize,
    initial_cell_volumes: Vec<f64>,
    material: PorousMaterialSpec,
    step_config: StepConfig1d,
    choi_table: ChoiOkosTable,
    choi_eval: ChoiOkosEvaluator,
}

impl PorousSolver1d {
    /// Construct and validate a 1D ALE porous solver.
    pub fn new(
        geometry: Geometry1d,
        n_cells: usize,
        material: PorousMaterialSpec,
        step_config: StepConfig1d,
    ) -> Result<Self, PorousError> {
        let initial_cell_volumes = geometry.initial_volumes(n_cells)?;
        material.validate()?;
        check_finite("step_config.theta", step_config.theta)?;
        if !(0.5..=1.0).contains(&step_config.theta) {
            return Err(PorousError::InvalidConfig {
                parameter: "step_config.theta",
                reason: "theta must lie in [0.5, 1.0]",
            });
        }
        if step_config.max_newton_iters == 0 {
            return Err(PorousError::InvalidConfig {
                parameter: "step_config.max_newton_iters",
                reason: "max_newton_iters must be >= 1",
            });
        }
        check_pos("step_config.thermal_rel_tol", step_config.thermal_rel_tol)?;
        let choi_table = ChoiOkosTable::ashrae_1986();
        let choi_eval = ChoiOkosEvaluator::new(choi_table.clone(), ProximateEvalConfig::default())?;
        Ok(Self {
            geometry,
            n_cells,
            initial_cell_volumes,
            material,
            step_config,
            choi_table,
            choi_eval,
        })
    }

    /// Geometry specification.
    #[must_use]
    pub const fn geometry(&self) -> Geometry1d {
        self.geometry
    }

    /// Number of 1D finite-volume cells.
    #[must_use]
    pub const fn n_cells(&self) -> usize {
        self.n_cells
    }

    /// Use the material card's Krischer series fraction for conduction
    /// through the evolving solid, liquid, ice, oil and gas volume fractions.
    /// Constant-property benchmark overrides still take precedence.
    ///
    /// # Errors
    /// The fraction must be finite and in `[0, 1]`.
    pub fn with_krischer_anisotropy(mut self, anisotropy_factor: f64) -> Result<Self, PorousError> {
        let config = ProximateEvalConfig {
            conductivity_model: ConductivityMixingModel::Krischer { anisotropy_factor },
            ..self.choi_eval.config()
        };
        self.choi_eval = self.choi_eval.with_config(config)?;
        Ok(self)
    }

    /// The solver with its cells graded toward the faces, first cells `inner_cell_m` and
    /// `outer_cell_m` thick (see [`Geometry1d::graded_volumes`]); states built afterwards use
    /// the graded cells.
    ///
    /// # Errors
    /// A first-cell thickness is not positive.
    pub fn with_graded_cells(
        mut self,
        inner_cell_m: Option<f64>,
        outer_cell_m: Option<f64>,
    ) -> Result<Self, PorousError> {
        self.initial_cell_volumes =
            self.geometry
                .graded_volumes(self.n_cells, inner_cell_m, outer_cell_m)?;
        Ok(self)
    }

    /// Initial cell volumes [m^3], innermost first.
    #[must_use]
    pub fn initial_cell_volumes(&self) -> &[f64] {
        &self.initial_cell_volumes
    }

    /// Material, capillary, ALE, and kinetics specification.
    #[must_use]
    pub const fn material(&self) -> &PorousMaterialSpec {
        &self.material
    }

    /// Step solver configuration.
    #[must_use]
    pub const fn step_config(&self) -> StepConfig1d {
        self.step_config
    }

    /// Construct a uniform initial state at `(initial_temp_k, initial_oil_saturation)`
    /// with exact equilibrium Ice Ih fraction, vapor pressure, and `janaf-298.15K-formation`
    /// total enthalpy.
    pub fn initial_uniform_state(
        &self,
        initial_temp_k: f64,
        initial_oil_saturation: f64,
    ) -> Result<PorousState1d, PorousError> {
        check_pos("initial_temp_k", initial_temp_k)?;
        check_finite("initial_oil_saturation", initial_oil_saturation)?;
        if !(0.0..=0.5).contains(&initial_oil_saturation) {
            return Err(PorousError::InvalidScalar {
                quantity: "initial_oil_saturation",
                value: initial_oil_saturation,
                reason: "must lie in [0, 0.5]",
            });
        }
        let volumes = self.initial_cell_volumes.clone();
        let mut cells = Vec::with_capacity(self.n_cells);
        for &v in &volumes {
            cells.push(self.build_initial_cell(v, initial_temp_k, initial_oil_saturation));
        }
        let initial_mass_kg: f64 = cells.iter().map(PorousCellState::total_mass_kg).sum();
        let initial_volume_m3: f64 = volumes.iter().sum();
        Ok(PorousState1d {
            time_s: 0.0,
            initial_mass_kg,
            initial_volume_m3,
            cells,
        })
    }

    /// Build a custom non-uniform initial state from per-cell `(temperature_k, dry_basis_water)`
    /// profiles (useful for insulated food carrier pre-fried crust/core gradients or Luikov initial profiles).
    pub fn initial_profile_state(
        &self,
        temps_k: &[f64],
        dry_basis_water: &[f64],
        oil_mass_per_solid: Option<&[f64]>,
    ) -> Result<PorousState1d, PorousError> {
        if temps_k.len() != self.n_cells || dry_basis_water.len() != self.n_cells {
            return Err(PorousError::InvalidConfig {
                parameter: "initial_profile",
                reason: "profile slice lengths must equal n_cells",
            });
        }
        if let Some(oil) = oil_mass_per_solid
            && oil.len() != self.n_cells
        {
            return Err(PorousError::InvalidConfig {
                parameter: "oil_mass_per_solid",
                reason: "oil slice length must equal n_cells",
            });
        }
        let volumes = self.initial_cell_volumes.clone();
        let mut cells = Vec::with_capacity(self.n_cells);
        for i in 0..self.n_cells {
            let t_k = check_pos("profile.temp_k", temps_k[i])?;
            let x_w = check_nonneg("profile.dry_basis_water", dry_basis_water[i])?;
            let x_o = oil_mass_per_solid.map_or(0.0, |slice| slice[i]);
            check_nonneg("profile.oil_mass_per_solid", x_o)?;
            let mut cell = self.build_initial_cell(volumes[i], t_k, 0.0);
            let dry_tot = cell.total_dry_solid_kg();
            let total_h2o = dry_tot * x_w;
            let (m_w, m_ice) = self.split_water_ice(total_h2o, dry_tot, t_k);
            cell.m_w = m_w;
            cell.m_ice = m_ice;
            cell.m_o = dry_tot * x_o;
            // Ensure volume fits condensed phases + gas cushion.
            let v_cond = cell.total_dry_solid_kg() / self.material.solid_density_kg_m3
                + cell.m_w / RHO_WATER_KG_M3
                + cell.m_ice / RHO_ICE_KG_M3
                + cell.m_o / RHO_OIL_KG_M3;
            let min_v = v_cond / (1.0 - self.material.initial_gas_volume_fraction.max(0.02));
            if cell.volume_m3 < min_v {
                cell.volume_m3 = min_v;
            }
            self.equilibrate_initial_gas_and_enthalpy(&mut cell);
            cells.push(cell);
        }
        let initial_mass_kg: f64 = cells.iter().map(PorousCellState::total_mass_kg).sum();
        let initial_volume_m3: f64 = cells.iter().map(|c| c.volume_m3).sum();
        Ok(PorousState1d {
            time_s: 0.0,
            initial_mass_kg,
            initial_volume_m3,
            cells,
        })
    }

    fn build_initial_cell(&self, volume_m3: f64, t_k: f64, oil_sat: f64) -> PorousCellState {
        let p = &self.material.proximate;
        let x_w_cond = p.water();
        let x_solids_cond = p.solids();
        let v_gas_frac = self.material.initial_gas_volume_fraction;
        let v_cond_avail = volume_m3 * (1.0 - v_gas_frac);
        // Solve condensed mass from exact phase volumes: m_cond * (x_s/rho_s + x_w/rho_w) = v_cond
        let inv_rho_cond =
            x_solids_cond / self.material.solid_density_kg_m3 + x_w_cond / RHO_WATER_KG_M3;
        let m_cond = if inv_rho_cond > 0.0 {
            v_cond_avail * (1.0 - oil_sat) / inv_rho_cond
        } else {
            0.0
        };
        let m_dry_total = m_cond * x_solids_cond;
        let m_sugar = m_dry_total * self.material.initial_sugar_fraction_of_solids;
        let m_s = (m_dry_total - m_sugar).max(0.0);
        let m_h2o_total = m_cond * x_w_cond;
        let (m_w, m_ice) = self.split_water_ice(m_h2o_total, m_dry_total, t_k);
        let m_o = v_cond_avail * oil_sat * RHO_OIL_KG_M3;

        let mut cell = PorousCellState {
            volume_m3,
            m_s,
            m_sugar,
            m_w,
            m_ice,
            m_v: 0.0,
            m_a: 0.0,
            m_o,
            m_co2: 0.0,
            m_etoh_l: 0.0,
            m_etoh_v: 0.0,
            total_enthalpy_j: 0.0,
            temperature_k: t_k,
            kinetics: KineticsState::fresh(),
        };
        // If initial temperature is frozen, apply freezing expansion so S_g matches target.
        if self.material.ale.freezing_expansion_enabled && m_ice > 0.0 {
            let dv_freeze = m_ice * (1.0 / RHO_ICE_KG_M3 - 1.0 / RHO_WATER_KG_M3);
            cell.volume_m3 += dv_freeze;
        }
        self.equilibrate_initial_gas_and_enthalpy(&mut cell);
        cell
    }

    fn equilibrate_initial_gas_and_enthalpy(&self, cell: &mut PorousCellState) {
        let phi = cell.porosity(self.material.solid_density_kg_m3);
        let (_, _, _, s_g) = cell.saturations(self.material.solid_density_kg_m3);
        let v_gas = (phi * s_g * cell.volume_m3).max(1.0e-18);
        let aw = self.cell_water_activity(cell);
        let p_atm = self.material.ambient_pressure_pa;
        let p_v = (aw * saturation_vapor_pressure_water_pa(cell.temperature_k)).min(0.95 * p_atm);
        let p_a = (p_atm - p_v).max(0.05 * p_atm);
        let denom = UNIVERSAL_GAS_CONSTANT_J_MOL_K * cell.temperature_k;
        cell.m_v = (p_v * v_gas / denom) * MOLAR_MASS_H2O_KG_MOL;
        cell.m_a = (p_a * v_gas / denom) * MOLAR_MASS_AIR_KG_MOL;
        cell.total_enthalpy_j = self.cell_enthalpy_j(cell, cell.temperature_k);
    }

    /// Evaluate cell water activity `a_w in (0, 1]` via `KM0.1` `GabIsothermV1`,
    /// smoothly transitioning to `1.0` above the GAB bound-water ceiling (free capillary water).
    #[must_use]
    pub fn cell_water_activity(&self, cell: &PorousCellState) -> f64 {
        let x_w = cell.dry_basis_water();
        if x_w <= 1.0e-12 {
            return 1.0e-4;
        }
        let [t_min, t_max] = self.material.sorption.temperature_domain();
        let t_eval = Temperature::new(cell.temperature_k.clamp(t_min.value(), t_max.value()));
        let aw_cap = 0.992;
        let Ok(x_cap) = self.material.sorption.equilibrium_moisture(aw_cap, t_eval) else {
            return (x_w / (x_w + 0.15)).clamp(1.0e-4, 1.0);
        };
        if x_w <= x_cap {
            self.material
                .sorption
                .water_activity(x_w, t_eval)
                .map_or(aw_cap, |aw| aw.clamp(1.0e-4, 1.0))
        } else {
            let xm = self.material.sorption.monolayer_moisture_xm().max(0.02);
            let excess = (x_w - x_cap) / (2.0 * xm);
            (1.0 - (1.0 - aw_cap) * exp((-excess).clamp(-700.0, 0.0))).clamp(aw_cap, 1.0)
        }
    }

    /// Split total condensed water `m_h2o_total` into `(m_w, m_ice)` at `temperature_k`
    /// using either `KM0.2` piecewise `C^1`-regularized Chen-Heldman or the
    /// analytical constant-property override.
    #[must_use]
    pub fn split_water_ice(
        &self,
        m_h2o_total: f64,
        m_dry_total: f64,
        temperature_k: f64,
    ) -> (f64, f64) {
        if m_h2o_total <= 0.0 {
            return (0.0, 0.0);
        }
        if let Some(ov) = self.material.constant_thermal_override {
            let frac_ice = smooth_step_down(temperature_k, ov.t_freeze_k, ov.mushy_delta_t_k);
            let m_ice = m_h2o_total * frac_ice;
            return ((m_h2o_total - m_ice).max(0.0), m_ice);
        }
        let t_f = self.material.proximate.initial_freezing_point_k();
        if temperature_k >= t_f {
            return (m_h2o_total, 0.0);
        }
        let m_cond = m_h2o_total + m_dry_total;
        if m_cond <= 1.0e-18 {
            return (m_h2o_total, 0.0);
        }
        let x_w = (m_h2o_total / m_cond).clamp(0.0, 1.0);
        let frac_ice = self.chen_heldman_ice_fraction_of_water(x_w, temperature_k);
        let m_ice = (m_h2o_total * frac_ice).clamp(0.0, m_h2o_total);
        ((m_h2o_total - m_ice).max(0.0), m_ice)
    }

    fn chen_heldman_ice_fraction_of_water(&self, x_w_condensed: f64, temperature_k: f64) -> f64 {
        if x_w_condensed <= 1.0e-12 {
            return 0.0;
        }
        let t_clamped = temperature_k.clamp(223.15, 523.15);
        // Reuse KM0.2 ChoiOkosEvaluator directly on the material's ProximateComposition.
        if let Ok((x_ice_ref, _)) = self
            .choi_eval
            .ice_fraction_and_derivative(&self.material.proximate, Temperature::new(t_clamped))
        {
            let w_ref = self.material.proximate.water().max(1.0e-12);
            return (x_ice_ref / w_ref).clamp(0.0, 1.0);
        }
        let t_f = self.material.proximate.initial_freezing_point_k();
        smooth_step_down(t_clamped, t_f, 0.05)
    }

    /// Water specific enthalpy `h_w(T)` [J/kg] on `janaf-298.15K-formation` datum.
    #[must_use]
    pub fn water_enthalpy_janaf_j_kg(&self, temperature_k: f64) -> f64 {
        if let Some(ov) = self.material.constant_thermal_override {
            return H2O_LIQUID_FORMATION_ENTHALPY_298K_J_KG
                + ov.cp_liquid_j_kg_k * (temperature_k - JANAF_REFERENCE_TEMPERATURE_K);
        }
        let t_c = temperature_k - ICE_POINT_K;
        let offset = self.choi_table.water_janaf_datum_offset_j_kg();
        // Smooth C^1 linear extension above 150 C (or below -40 C) prevents quadratic downturn.
        let h_0c = if t_c > 150.0 {
            self.choi_table.water_enthalpy_0c_ref(150.0)
                + self.choi_table.water_cp(150.0) * (t_c - 150.0)
        } else if t_c < -40.0 {
            self.choi_table.water_enthalpy_0c_ref(-40.0)
                + self.choi_table.water_cp(-40.0) * (t_c + 40.0)
        } else {
            self.choi_table.water_enthalpy_0c_ref(t_c)
        };
        h_0c + offset
    }

    /// Ice Ih specific enthalpy `h_ice(T)` [J/kg] on `janaf-298.15K-formation` datum.
    #[must_use]
    pub fn ice_enthalpy_janaf_j_kg(&self, temperature_k: f64) -> f64 {
        if let Some(ov) = self.material.constant_thermal_override {
            let h_liq_at_tm = self.water_enthalpy_janaf_j_kg(ov.t_freeze_k);
            return (h_liq_at_tm - ov.latent_fusion_j_kg)
                + ov.cp_ice_j_kg_k * (temperature_k - ov.t_freeze_k);
        }
        let t_c = temperature_k - ICE_POINT_K;
        let offset = self.choi_table.water_janaf_datum_offset_j_kg();
        let h_0c = if t_c < -40.0 {
            self.choi_table.ice_enthalpy_0c_ref(-40.0)
                + self.choi_table.ice_cp.eval(-40.0) * (t_c + 40.0)
        } else {
            self.choi_table.ice_enthalpy_0c_ref(t_c)
        };
        h_0c + offset
    }

    /// Water vapor specific enthalpy `h_v(T)` [J/kg] on `janaf-298.15K-formation` datum.
    #[must_use]
    pub fn vapor_enthalpy_janaf_j_kg(&self, temperature_k: f64) -> f64 {
        H2O_VAPOR_FORMATION_ENTHALPY_298K_J_KG
            + CP_VAPOR_J_KG_K * (temperature_k - JANAF_REFERENCE_TEMPERATURE_K)
    }

    /// Mobile oil specific enthalpy [J/kg] on the `janaf-298.15K-formation` datum: what a face
    /// books for oil it takes up from a bath at `temperature_k`.
    #[must_use]
    pub fn oil_enthalpy_janaf_j_kg(&self, temperature_k: f64) -> f64 {
        OIL_FORMATION_ENTHALPY_298K_J_KG
            + CP_OIL_J_KG_K * (temperature_k - JANAF_REFERENCE_TEMPERATURE_K)
    }

    /// Dry solid sensible specific enthalpy `h_{s,sens}(T)` [J/kg] anchored at 298.15 K.
    #[must_use]
    pub fn solid_sensible_enthalpy_j_kg(&self, temperature_k: f64) -> f64 {
        if let Some(ov) = self.material.constant_thermal_override {
            return ov.cp_solid_j_kg_k * (temperature_k - JANAF_REFERENCE_TEMPERATURE_K);
        }
        let cp_s = self.solid_cp_j_kg_k(temperature_k);
        // Integrate dry-solid proximate mixture smoothly from T_ref = 298.15 K.
        let dt = temperature_k - JANAF_REFERENCE_TEMPERATURE_K;
        let cp_ref = self.solid_cp_j_kg_k(JANAF_REFERENCE_TEMPERATURE_K);
        0.5 * (cp_ref + cp_s) * dt
    }

    fn solid_cp_j_kg_k(&self, temperature_k: f64) -> f64 {
        if let Some(ov) = self.material.constant_thermal_override {
            return ov.cp_solid_j_kg_k;
        }
        let t_c = (temperature_k - ICE_POINT_K).clamp(-40.0, 150.0);
        let p = &self.material.proximate;
        let s_tot = p.solids().max(1.0e-12);
        let num = p.protein() * self.choi_table.protein.cp.eval(t_c)
            + p.fat() * self.choi_table.fat.cp.eval(t_c)
            + p.carbohydrate() * self.choi_table.carbohydrate.cp.eval(t_c)
            + p.fiber() * self.choi_table.fiber.cp.eval(t_c)
            + p.ash() * self.choi_table.ash.cp.eval(t_c);
        (num / s_tot).max(800.0)
    }

    /// Evaluate exact total cell enthalpy `H_i(T)` [J] on `janaf-298.15K-formation`,
    /// including equilibrium Ice Ih split at `temperature_k` and condensed-phase
    /// reaction enthalpy `m_s * sum_r Delta_H_r * xi_r`.
    #[must_use]
    pub fn cell_enthalpy_j(&self, cell: &PorousCellState, temperature_k: f64) -> f64 {
        let m_h2o_cond = cell.m_w + cell.m_ice;
        let (m_w_eq, m_ice_eq) =
            self.split_water_ice(m_h2o_cond, cell.total_dry_solid_kg(), temperature_k);
        let dt_ref = temperature_k - JANAF_REFERENCE_TEMPERATURE_K;
        let h_rxn = self
            .material
            .kinetics
            .reaction_enthalpy_j_per_kg_solid(&cell.kinetics);
        let h_sugar = self.material.sugar_formation_enthalpy_298k_j_kg() + CP_SUGAR_J_KG_K * dt_ref;
        let h_a = CP_DRY_AIR_J_KG_K * dt_ref;
        let h_o = OIL_FORMATION_ENTHALPY_298K_J_KG + CP_OIL_J_KG_K * dt_ref;
        let h_co2 = CO2_GAS_FORMATION_ENTHALPY_298K_J_KG + CP_CO2_J_KG_K * dt_ref;
        let h_etoh_l = ETOH_LIQUID_FORMATION_ENTHALPY_298K_J_KG + CP_ETOH_LIQ_J_KG_K * dt_ref;
        let h_etoh_v = ETOH_VAPOR_FORMATION_ENTHALPY_298K_J_KG + CP_ETOH_VAP_J_KG_K * dt_ref;

        cell.m_s * (self.solid_sensible_enthalpy_j_kg(temperature_k) + h_rxn)
            + cell.m_sugar * h_sugar
            + m_w_eq * self.water_enthalpy_janaf_j_kg(temperature_k)
            + m_ice_eq * self.ice_enthalpy_janaf_j_kg(temperature_k)
            + cell.m_v * self.vapor_enthalpy_janaf_j_kg(temperature_k)
            + cell.m_a * h_a
            + cell.m_o * h_o
            + cell.m_co2 * h_co2
            + cell.m_etoh_l * h_etoh_l
            + cell.m_etoh_v * h_etoh_v
    }

    fn cell_constant_enthalpy_datum_j(&self, cell: &PorousCellState) -> f64 {
        let h_rxn = self
            .material
            .kinetics
            .reaction_enthalpy_j_per_kg_solid(&cell.kinetics);
        cell.m_s * h_rxn
            + cell.m_sugar * self.material.sugar_formation_enthalpy_298k_j_kg()
            + (cell.m_w + cell.m_ice) * H2O_LIQUID_FORMATION_ENTHALPY_298K_J_KG
            + cell.m_v * H2O_VAPOR_FORMATION_ENTHALPY_298K_J_KG
            + cell.m_o * OIL_FORMATION_ENTHALPY_298K_J_KG
            + cell.m_co2 * CO2_GAS_FORMATION_ENTHALPY_298K_J_KG
            + cell.m_etoh_l * ETOH_LIQUID_FORMATION_ENTHALPY_298K_J_KG
            + cell.m_etoh_v * ETOH_VAPOR_FORMATION_ENTHALPY_298K_J_KG
    }

    fn cell_enthalpy_above_datum_j(
        &self,
        cell: &PorousCellState,
        temperature_k: f64,
        ov: ConstantThermalOverride,
    ) -> f64 {
        let m_h2o_cond = cell.m_w + cell.m_ice;
        let (m_w_eq, m_ice_eq) =
            self.split_water_ice(m_h2o_cond, cell.total_dry_solid_kg(), temperature_k);
        let dt_ref = temperature_k - JANAF_REFERENCE_TEMPERATURE_K;
        let h_w_sens = ov.cp_liquid_j_kg_k * dt_ref;
        let h_ice_sens = ov.cp_liquid_j_kg_k * (ov.t_freeze_k - JANAF_REFERENCE_TEMPERATURE_K)
            - ov.latent_fusion_j_kg
            + ov.cp_ice_j_kg_k * (temperature_k - ov.t_freeze_k);
        cell.m_s * (ov.cp_solid_j_kg_k * dt_ref)
            + cell.m_sugar * (CP_SUGAR_J_KG_K * dt_ref)
            + m_w_eq * h_w_sens
            + m_ice_eq * h_ice_sens
            + cell.m_v * (CP_VAPOR_J_KG_K * dt_ref)
            + cell.m_a * (CP_DRY_AIR_J_KG_K * dt_ref)
            + cell.m_o * (CP_OIL_J_KG_K * dt_ref)
            + cell.m_co2 * (CP_CO2_J_KG_K * dt_ref)
            + cell.m_etoh_l * (CP_ETOH_LIQ_J_KG_K * dt_ref)
            + cell.m_etoh_v * (CP_ETOH_VAP_J_KG_K * dt_ref)
    }

    /// Apparent cell heat capacity `C_{app,i} = dH_i / dT` [J/K] (strictly positive).
    #[must_use]
    pub fn cell_heat_capacity_j_k(&self, cell: &PorousCellState, temperature_k: f64) -> f64 {
        if let Some(ov) = self.material.constant_thermal_override {
            let m_h2o = cell.m_w + cell.m_ice;
            let (f_ice, df_ice_dt) = if m_h2o > 0.0 {
                smooth_step_down_and_deriv(temperature_k, ov.t_freeze_k, ov.mushy_delta_t_k)
            } else {
                (0.0, 0.0)
            };
            let m_ice = m_h2o * f_ice;
            let m_w = (m_h2o - m_ice).max(0.0);
            let latent_term = m_h2o
                * df_ice_dt
                * ((ov.cp_ice_j_kg_k - ov.cp_liquid_j_kg_k) * (temperature_k - ov.t_freeze_k)
                    - ov.latent_fusion_j_kg);
            let cap = cell.m_s * ov.cp_solid_j_kg_k
                + cell.m_sugar * CP_SUGAR_J_KG_K
                + m_w * ov.cp_liquid_j_kg_k
                + m_ice * ov.cp_ice_j_kg_k
                + latent_term
                + cell.m_v * CP_VAPOR_J_KG_K
                + cell.m_a * CP_DRY_AIR_J_KG_K
                + cell.m_o * CP_OIL_J_KG_K
                + cell.m_co2 * CP_CO2_J_KG_K
                + cell.m_etoh_l * CP_ETOH_LIQ_J_KG_K
                + cell.m_etoh_v * CP_ETOH_VAP_J_KG_K;
            return cap.max(1.0e-6);
        }
        let eps = 1.0e-4;
        let t_minus = (temperature_k - eps).max(1.0);
        let denom = (temperature_k + eps) - t_minus;
        let h_plus = self.cell_enthalpy_j(cell, temperature_k + eps);
        let h_minus = self.cell_enthalpy_j(cell, t_minus);
        ((h_plus - h_minus) / denom).max(1.0e-6)
    }

    /// The film that condensate a face cell's pores cannot take forms as it runs off. Of the
    /// vapour the face condenses at the cell's temperature over `dt_s`, `excess_kg` found no
    /// room in the open pores: it gives up its latent heat, and the heat of cooling to the
    /// cell, on its way off. Returned as a heat-transfer coefficient on `area_m2` [W/(m^2 K)]
    /// with the dew point of the ambient vapour [K]: the secant from the cell's temperature to
    /// the dew point, where a film stops forming. The conduction solve applies it implicitly,
    /// so condensation holds a steamed face near the dew point as it does in a steamer, rather
    /// than the excess being lost with its heat. `None` without an excess or at or above the
    /// dew point.
    pub(crate) fn condensate_film(
        &self,
        cell: &PorousCellState,
        excess_kg: f64,
        area_m2: f64,
        dt_s: f64,
        t_ambient_k: f64,
        p_vapor_ambient_pa: f64,
    ) -> Option<(f64, f64)> {
        if excess_kg <= 0.0 || area_m2 <= 0.0 || dt_s <= 0.0 {
            return None;
        }
        let t_k = cell.temperature_k;
        let (t_dew_k, _) = boiling_point_k(p_vapor_ambient_pa, 1.0);
        let per_kg =
            self.vapor_enthalpy_janaf_j_kg(t_ambient_k) - self.water_enthalpy_janaf_j_kg(t_k);
        if t_dew_k <= t_k || per_kg <= 0.0 {
            return None;
        }
        Some((
            excess_kg * per_kg / (dt_s * area_m2 * (t_dew_k - t_k)),
            t_dew_k,
        ))
    }

    /// Invert `H_i -> (T_i, m_w, m_ice)` to `< 1e-12` relative enthalpy accuracy
    /// using safeguarded Newton-bisection.
    pub fn invert_enthalpy_to_temperature(
        &self,
        cell: &PorousCellState,
        target_h_j: f64,
        guess_t_k: f64,
    ) -> Result<(f64, f64, f64), PorousError> {
        check_finite("target_h_j", target_h_j)?;
        let mut t = guess_t_k.clamp(120.0, 1_500.0);
        let scale = target_h_j.abs().max(1.0);
        let tol = 1.0e-12 * scale;
        let mut lo = 100.0_f64;
        let mut hi = 2_000.0_f64;

        for _ in 0..48 {
            let h = self.cell_enthalpy_j(cell, t);
            let r = h - target_h_j;
            if r.abs() <= tol {
                let (m_w, m_ice) =
                    self.split_water_ice(cell.m_w + cell.m_ice, cell.total_dry_solid_kg(), t);
                return Ok((t, m_w, m_ice));
            }
            if r < 0.0 {
                lo = lo.max(t);
            } else {
                hi = hi.min(t);
            }
            let c_app = self.cell_heat_capacity_j_k(cell, t);
            let mut t_next = t - r / c_app;
            if !t_next.is_finite() || t_next <= lo || t_next >= hi {
                t_next = 0.5 * (lo + hi);
            }
            if (t_next - t).abs() <= 1.0e-12 * t.max(1.0) {
                t = t_next;
                let (m_w, m_ice) =
                    self.split_water_ice(cell.m_w + cell.m_ice, cell.total_dry_solid_kg(), t);
                return Ok((t, m_w, m_ice));
            }
            t = t_next;
        }
        let final_r = (self.cell_enthalpy_j(cell, t) - target_h_j).abs();
        if final_r <= 1.0e-9 * scale {
            let (m_w, m_ice) =
                self.split_water_ice(cell.m_w + cell.m_ice, cell.total_dry_solid_kg(), t);
            return Ok((t, m_w, m_ice));
        }
        Err(PorousError::SolverConvergence {
            stage: "enthalpy-temperature-inversion",
            residual: final_r,
            tolerance: tol,
        })
    }

    fn invert_enthalpy_above_datum_to_temperature(
        &self,
        cell: &PorousCellState,
        target_h_rel_j: f64,
        guess_t_k: f64,
        ov: ConstantThermalOverride,
    ) -> Result<(f64, f64, f64), PorousError> {
        check_finite("target_h_rel_j", target_h_rel_j)?;
        let mut t = guess_t_k.clamp(120.0, 2_000.0);
        let cap_scale = self.cell_heat_capacity_j_k(cell, t) * t.max(1.0);
        let scale = target_h_rel_j.abs().max(cap_scale).max(1.0);
        let tol = 1.0e-13 * scale;
        let mut lo = 100.0_f64;
        let mut hi = 2_000.0_f64;

        for _ in 0..48 {
            let h = self.cell_enthalpy_above_datum_j(cell, t, ov);
            let r = h - target_h_rel_j;
            if r.abs() <= tol {
                let (m_w, m_ice) =
                    self.split_water_ice(cell.m_w + cell.m_ice, cell.total_dry_solid_kg(), t);
                return Ok((t, m_w, m_ice));
            }
            if r < 0.0 {
                lo = lo.max(t);
            } else {
                hi = hi.min(t);
            }
            let c_app = self.cell_heat_capacity_j_k(cell, t);
            let newton_step = -r / c_app;
            if newton_step.is_finite() && newton_step.abs() <= 4.0 * f64::EPSILON * t.max(1.0) {
                t = (t + newton_step).clamp(lo, hi);
                let (m_w, m_ice) =
                    self.split_water_ice(cell.m_w + cell.m_ice, cell.total_dry_solid_kg(), t);
                return Ok((t, m_w, m_ice));
            }
            let mut t_next = t + newton_step;
            if !t_next.is_finite() || t_next <= lo || t_next >= hi {
                t_next = 0.5 * (lo + hi);
            }
            if (t_next - t).abs() <= 1.0e-14 * t.max(1.0) {
                t = t_next;
                let (m_w, m_ice) =
                    self.split_water_ice(cell.m_w + cell.m_ice, cell.total_dry_solid_kg(), t);
                return Ok((t, m_w, m_ice));
            }
            t = t_next;
        }
        let final_r = (self.cell_enthalpy_above_datum_j(cell, t, ov) - target_h_rel_j).abs();
        if final_r <= 1.0e-10 * scale {
            let (m_w, m_ice) =
                self.split_water_ice(cell.m_w + cell.m_ice, cell.total_dry_solid_kg(), t);
            return Ok((t, m_w, m_ice));
        }
        Err(PorousError::SolverConvergence {
            stage: "enthalpy-temperature-inversion",
            residual: final_r,
            tolerance: tol,
        })
    }

    /// Whether this solver configuration is pure rigid inert thermal conduction
    /// (plus constant-property enthalpy-method phase change) with an exact
    /// analytical tridiagonal tangent.
    #[must_use]
    pub fn supports_exact_thermal_tangent(&self) -> bool {
        let mat = &self.material;
        let cap = &mat.capillary;
        mat.constant_thermal_override.is_some()
            && cap.intrinsic_permeability_m2 == 0.0
            && cap.bound_water_diffusivity_m2_s == 0.0
            && cap.evaporation_rate_coeff_per_s == 0.0
            && cap.ethanol_evap_rate_coeff_per_s == 0.0
            && !mat.luikov.enabled
            && mat.kinetics.is_chemically_inert()
            && !mat.ale.shrinkage_enabled
            && !mat.ale.dough_expansion_enabled
            && !mat.ale.freezing_expansion_enabled
    }

    /// Effective cell thermal conductivity `k` [W/(m K)] and its temperature
    /// derivative `dk/dT` [W/(m K^2)] for constant-property phase-change overrides.
    #[must_use]
    pub(crate) fn cell_conductivity_and_deriv(
        &self,
        cell: &PorousCellState,
        temperature_k: f64,
    ) -> (f64, f64) {
        if let Some(ov) = self.material.constant_thermal_override {
            let (f_ice, df_ice_dt) =
                smooth_step_down_and_deriv(temperature_k, ov.t_freeze_k, ov.mushy_delta_t_k);
            let k = (1.0 - f_ice) * ov.k_liquid_w_m_k + f_ice * ov.k_ice_w_m_k;
            let dk_dt = df_ice_dt * (ov.k_ice_w_m_k - ov.k_liquid_w_m_k);
            return (k, dk_dt);
        }
        (self.cell_thermal_conductivity_w_m_k(cell, temperature_k), 0.0)
    }

    /// Share of its first water that a cell has lost, in [0, 1].
    pub(crate) fn share_of_water_lost(&self, cell: &PorousCellState) -> f64 {
        let p = &self.material.proximate;
        let first_x = (p.water() / p.solids().max(1.0e-12)).max(1.0e-12);
        (1.0 - cell.dry_basis_water() / first_x).clamp(0.0, 1.0)
    }

    /// Dried thickness [m] within the outermost `skin_m` at the inner or outer face: each cell's
    /// part of the skin times the share of its first water that it has lost.
    fn dried_skin_m(
        &self,
        cells: &[PorousCellState],
        faces: &[f64],
        outer: bool,
        skin_m: f64,
    ) -> f64 {
        let n = cells.len();
        let (mut dried_m, mut left_m) = (0.0, skin_m);
        for k in 0..n {
            let i = if outer { n - 1 - k } else { k };
            let part_m = (faces[i + 1] - faces[i]).min(left_m);
            dried_m += part_m * self.share_of_water_lost(&cells[i]);
            left_m -= part_m;
            if left_m <= 0.0 {
                break;
            }
        }
        dried_m
    }

    /// Effective cell thermal conductivity `k_eff(T, S_alpha, phi)` [W/(m K)].
    #[must_use]
    pub fn cell_thermal_conductivity_w_m_k(
        &self,
        cell: &PorousCellState,
        temperature_k: f64,
    ) -> f64 {
        let (s_w, s_ice, s_o, s_g) = cell.saturations(self.material.solid_density_kg_m3);
        if let Some(ov) = self.material.constant_thermal_override {
            let f_ice = smooth_step_down(temperature_k, ov.t_freeze_k, ov.mushy_delta_t_k);
            return (1.0 - f_ice) * ov.k_liquid_w_m_k + f_ice * ov.k_ice_w_m_k;
        }
        let t_c = (temperature_k - ICE_POINT_K).clamp(-40.0, 150.0);
        let phi = cell.porosity(self.material.solid_density_kg_m3);
        let k_water = self.choi_table.water_conductivity.eval(t_c).max(0.45);
        let k_ice = self.choi_table.ice_conductivity.eval(t_c).max(1.5);
        let k_oil = self.choi_table.fat.conductivity.eval(t_c).max(0.12);
        let k_gas = self.choi_table.gas_conductivity.eval(t_c).max(0.02);
        let p = &self.material.proximate;
        let s_tot = p.solids().max(1.0e-12);
        let k_solid = ((p.protein() * self.choi_table.protein.conductivity.eval(t_c)
            + p.fat() * self.choi_table.fat.conductivity.eval(t_c)
            + p.carbohydrate() * self.choi_table.carbohydrate.conductivity.eval(t_c)
            + p.fiber() * self.choi_table.fiber.conductivity.eval(t_c)
            + p.ash() * self.choi_table.ash.conductivity.eval(t_c))
            / s_tot)
            .max(0.15);

        // Parallel and series bounds at the current phase volumes.
        let f_solid = 1.0 - phi;
        let f_w = phi * s_w;
        let f_ice = phi * s_ice;
        let f_o = phi * s_o;
        let f_g = phi * s_g;
        let k_par = f_solid * k_solid + f_w * k_water + f_ice * k_ice + f_o * k_oil + f_g * k_gas;
        let inv_ser = f_solid / k_solid + f_w / k_water + f_ice / k_ice + f_o / k_oil + f_g / k_gas;
        let k_ser = 1.0 / inv_ser.max(1.0e-12);
        let k_cond = match self.choi_eval.config().conductivity_model {
            // Krischer mixes thermal resistances (Physical Properties of
            // Foods, 2006, eq. 3.27). Keep pore vapor transport separate.
            ConductivityMixingModel::Krischer {
                anisotropy_factor: f,
            } => 1.0 / ((1.0 - f) / k_par + f / k_ser),
            _ if self.material.gas_in_bubbles => {
                // Maxwell-Eucken twice: solids and oil dispersed in the water and ice, then the
                // gas dispersed in that matrix. A dough at 48 % water and 25 C gives 0.356, 0.286,
                // 0.222 and 0.162 W/(m K) at 15, 30, 45 and 60 % gas. Measured in proving dough:
                // 0.421 - 0.134 e - 0.219 e^(1/2), so 0.316, 0.261, 0.214 and 0.171 (Zuniga and
                // Le-Bail, Food and Bioproducts Processing 87, 2009, doi
                // 10.1016/j.fbp.2008.04.002; the relation as a search index quotes the abstract,
                // the paper itself not read).
                let f_wet = f_w + f_ice;
                let k_wet = if f_wet > 0.0 {
                    (f_w * k_water + f_ice * k_ice) / f_wet
                } else {
                    k_water
                };
                let (mut num, mut den) = (0.0, 0.0);
                for (f, k) in [(f_solid, k_solid), (f_o, k_oil), (f_wet, k_wet)] {
                    let w = f / (2.0 * k_wet + k);
                    num += w * k;
                    den += w;
                }
                let k_matrix = num / den.max(1.0e-12);
                let (base, less) = (2.0 * k_matrix + k_gas, k_matrix - k_gas);
                k_matrix * (base - 2.0 * f_g * less) / (base + f_g * less)
            }
            _ => {
                // Presets without a specified structure retain their gas-dependent blend.
                let weight_par = (0.65 - 0.35 * f_g).clamp(0.25, 0.70);
                (weight_par * k_par + (1.0 - weight_par) * k_ser).max(0.025)
            }
        };
        // De Vries (1958) / Krischer-Rohnalter intra-pore evaporation-condensation
        // thermal conductivity in moist gas-filled pores (drives the Zhang-Datta
        // bread-baking crumb heat-pipe while vanishing in dry crust S_e -> 0 or frozen tissue).
        let k_evap_cond = if self.material.capillary.evaporation_rate_coeff_per_s > 0.0
            && temperature_k > ICE_POINT_K
            && s_w > self.material.capillary.irreducible_water_saturation
            && f_g > 1.0e-4
        {
            let (s_e, _, _, _) = self
                .material
                .capillary
                .evaluate_four_phase(s_w, s_ice, s_o, s_g);
            let p_atm = self.material.ambient_pressure_pa.max(1.0);
            let aw = self.cell_water_activity(cell);
            let p_v_eq = (aw * saturation_vapor_pressure_water_pa(temperature_k)).min(0.85 * p_atm);
            let h_fg = (self.vapor_enthalpy_janaf_j_kg(temperature_k)
                - self.water_enthalpy_janaf_j_kg(temperature_k))
            .max(2.0e6);
            let rt = UNIVERSAL_GAS_CONSTANT_J_MOL_K * temperature_k;
            let dp_dt = p_v_eq * (MOLAR_MASS_H2O_KG_MOL * h_fg) / (rt * temperature_k);
            let stefan_factor = p_atm / (p_atm - p_v_eq).max(0.15 * p_atm);
            (f_g * self.material.capillary.gas_tortuosity
                * s_e
                * D_VAPOR_AIR_REF_M2_S
                * (MOLAR_MASS_H2O_KG_MOL / rt)
                * stefan_factor
                * dp_dt
                * h_fg)
                .clamp(0.0, 2.5)
        } else {
            0.0
        };
        k_cond + k_evap_cond
    }

    /// Advance the 1D ALE multiphase porous state by `dt_s` under standalone
    /// [`BoundaryCondition1d`] and optional per-cell integrated volumetric heat
    /// loads `volumetric_heat_w` [W] (`Q_i = q'''_i * V_i`).
    pub fn advance_step(
        &self,
        old: &PorousState1d,
        dt_s: f64,
        bc: BoundaryCondition1d,
        volumetric_heat_w: Option<&[f64]>,
        cx: &Cx<'_>,
    ) -> Result<(PorousState1d, StepReceipt1d), PorousError> {
        self.advance_step_with_streams(
            old,
            dt_s,
            bc,
            DirectBoundaryStreamIn::default(),
            volumetric_heat_w,
            cx,
        )
    }

    /// Advance one step with explicit boundary stream inflows (used by [`crate::PorousBody1d`]).
    pub fn advance_step_with_streams(
        &self,
        old: &PorousState1d,
        dt_s: f64,
        bc: BoundaryCondition1d,
        direct_streams: DirectBoundaryStreamIn,
        volumetric_heat_w: Option<&[f64]>,
        cx: &Cx<'_>,
    ) -> Result<(PorousState1d, StepReceipt1d), PorousError> {
        let mut scratch = PorousScratch1d::default();
        let mut next = PorousState1d {
            time_s: old.time_s,
            initial_mass_kg: old.initial_mass_kg,
            initial_volume_m3: old.initial_volume_m3,
            cells: Vec::with_capacity(old.cells.len()),
        };
        let receipt = self.advance_step_with_streams_into(
            old,
            dt_s,
            bc,
            direct_streams,
            volumetric_heat_w,
            &mut next,
            &mut scratch,
            true,
            cx,
        )?;
        Ok((next, receipt))
    }

    /// Zero-allocation-when-warm counterpart of [`Self::advance_step_with_streams`],
    /// writing the next state in-place into `dst` and reusing all temporary buffers
    /// inside `scratch`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn advance_step_with_streams_into(
        &self,
        old: &PorousState1d,
        dt_s: f64,
        bc: BoundaryCondition1d,
        direct_streams: DirectBoundaryStreamIn,
        volumetric_heat_w: Option<&[f64]>,
        dst: &mut PorousState1d,
        scratch: &mut PorousScratch1d,
        emit_face_velocities: bool,
        cx: &Cx<'_>,
    ) -> Result<StepReceipt1d, PorousError> {
        cx.checkpoint()?;
        validate_step_inputs(self, old, dt_s, bc, volumetric_heat_w)?;

        let old_mass = old.total_mass_kg();
        let old_enthalpy = old.total_enthalpy_j();
        let rho_s = self.material.solid_density_kg_m3;
        scratch.old_vols.clear();
        scratch.old_p_g.clear();
        scratch.old_v_gas.clear();
        scratch.old_temps.clear();
        for c in &old.cells {
            scratch.old_vols.push(c.volume_m3);
            scratch.old_p_g.push(c.gas_pressures_pa(rho_s).0);
            scratch
                .old_v_gas
                .push(c.porosity(rho_s) * c.saturations(rho_s).3 * c.volume_m3);
            scratch.old_temps.push(c.temperature_k);
        }
        self.geometry
            .face_coords_from_volumes_into(&scratch.old_vols, &mut scratch.old_faces);

        // Step A: Card-driven stiff kinetics subcycling (single-accounting: H_i unchanged!).
        dst.time_s = old.time_s + dt_s;
        dst.initial_mass_kg = old.initial_mass_kg;
        dst.initial_volume_m3 = old.initial_volume_m3;
        dst.cells.clear();
        dst.cells.extend_from_slice(&old.cells);
        let (tot_sugar_used, tot_etoh_prod, tot_co2_prod) = self.step_kinetics_all_cells(
            &mut dst.cells,
            dt_s,
            bc,
            &scratch.old_faces,
            &mut scratch.shrink_strains,
            cx,
        )?;

        // Step B: Conservative multiphase mass transport + boundary streams + phase evaporation
        // (Strang-split first half-step for Luikov moisture diffusion so coupled T-X_w is O(dt^2)).
        let (mut bdry_mass_in_kg, mut bdry_stream_h_in_j, films) =
            self.step_mass_and_phase_change(&mut dst.cells, dt_s, bc, direct_streams, scratch, cx)?;

        // Step C: ALE deformation (poroelastic denaturation shrinkage tracking expelled water +
        // viscoelastic dough oven-spring).
        self.step_ale_deformation(&mut dst.cells, &scratch.shrink_strains, dt_s);

        // Step D: Implicit second-order conservative conduction + enthalpy-temperature inversion,
        // with any condensate film running off a face in that face's heat transfer.
        scratch.q_vol.clear();
        match volumetric_heat_w {
            Some(slice) => scratch.q_vol.extend_from_slice(slice),
            None => scratch.q_vol.resize(self.n_cells, 0.0),
        }
        let heat_bc = BoundaryCondition1d {
            inner: with_runoff_film(bc.inner, films[0]),
            outer: with_runoff_film(bc.outer, films[1]),
        };
        let thermal_out = self.step_implicit_conduction(&mut dst.cells, dt_s, heat_bc, scratch, cx)?;

        // Step D2: Strang-split second half-step for Luikov coupled moisture diffusion.
        if self.material.luikov.enabled {
            scratch.vols.clear();
            for c in &dst.cells {
                scratch.vols.push(c.volume_m3);
            }
            self.geometry
                .face_coords_from_volumes_into(&scratch.vols, &mut scratch.faces);
            scratch.centers.clear();
            for i in 0..self.n_cells {
                scratch.centers.push(
                    self.geometry
                        .node_coord_m(scratch.faces[i], scratch.faces[i + 1]),
                );
            }
            let (lm2, lh2) =
                self.step_luikov_moisture_diffusion(&mut dst.cells, 0.5 * dt_s, bc, scratch)?;
            bdry_mass_in_kg += lm2;
            bdry_stream_h_in_j += lh2;
            for cell in &mut dst.cells {
                let (t_new, m_w_new, m_ice_new) = self.invert_enthalpy_to_temperature(
                    cell,
                    cell.total_enthalpy_j,
                    cell.temperature_k,
                )?;
                cell.temperature_k = t_new;
                cell.m_w = m_w_new;
                cell.m_ice = m_ice_new;
            }
        }

        // Step E: Freezing volumetric expansion strain (+9% Ice Ih) & GCL mesh face velocities.
        self.apply_freezing_ale_expansion(&mut dst.cells, &old.cells);
        let mesh_face_velocities_m_s = if emit_face_velocities {
            scratch.vols.clear();
            for c in &dst.cells {
                scratch.vols.push(c.volume_m3);
            }
            self.geometry
                .face_coords_from_volumes_into(&scratch.vols, &mut scratch.faces);
            scratch
                .old_faces
                .iter()
                .zip(&scratch.faces)
                .map(|(&r0, &r1)| (r1 - r0) / dt_s)
                .collect()
        } else {
            Vec::new()
        };

        self.build_step_receipt(
            dst,
            old_mass,
            old_enthalpy,
            &scratch.old_vols,
            &scratch.old_v_gas,
            &scratch.old_p_g,
            bdry_mass_in_kg,
            bdry_stream_h_in_j,
            &scratch.q_vol,
            dt_s,
            thermal_out,
            (tot_sugar_used, tot_etoh_prod, tot_co2_prod),
            mesh_face_velocities_m_s,
        )
    }

    fn step_kinetics_all_cells(
        &self,
        cells: &mut [PorousCellState],
        dt_s: f64,
        bc: BoundaryCondition1d,
        faces: &[f64],
        shrink_strains: &mut Vec<f64>,
        cx: &Cx<'_>,
    ) -> Result<(f64, f64, f64), PorousError> {
        let mut tot_sugar = 0.0;
        let mut tot_etoh = 0.0;
        let mut tot_co2 = 0.0;
        let n = cells.len();
        shrink_strains.clear();
        shrink_strains.reserve(n);
        if self.material.kinetics.is_chemically_inert() {
            if dt_s > 0.0 {
                let safety = &self.material.kinetics.safety;
                for cell in cells.iter_mut() {
                    cell.kinetics.pasteurization_s += pasteurization_step_s(
                        safety,
                        cell.temperature_k,
                        cell.temperature_k,
                        dt_s,
                    )?;
                    if cell.temperature_k > FDA_DANGER_ZONE_LOW_K
                        && cell.temperature_k < FDA_DANGER_ZONE_HIGH_K
                    {
                        cell.kinetics.fda_danger_zone_s += dt_s;
                    }
                    shrink_strains.push(0.0);
                }
            } else {
                shrink_strains.resize(n, 0.0);
            }
            return Ok((0.0, 0.0, 0.0));
        }
        for (idx, cell) in cells.iter_mut().enumerate() {
            let aw = self.cell_water_activity(cell);
            let x_w = cell.dry_basis_water();
            // Surface browning occurs at the exposed boundary face rather than half a cell deep.
            let maillard_temp_k = if idx + 1 == n && !matches!(bc.outer, FaceFluxMode::Insulated) {
                let area = self.geometry.face_area_m2(faces[n]);
                let center = self.geometry.node_coord_m(faces[n - 1], faces[n]);
                let dx = (faces[n] - center).max(1.0e-12);
                let k_cell = self.cell_thermal_conductivity_w_m_k(cell, cell.temperature_k);
                reconstruct_face_temp(bc.outer, cell.temperature_k, area, dx, k_cell)
            } else if idx == 0 && !matches!(bc.inner, FaceFluxMode::Insulated) {
                let area = self.geometry.face_area_m2(faces[0]);
                let center = self.geometry.node_coord_m(faces[0], faces[1]);
                let dx = (center - faces[0]).max(1.0e-12);
                let k_cell = self.cell_thermal_conductivity_w_m_k(cell, cell.temperature_k);
                reconstruct_face_temp(bc.inner, cell.temperature_k, area, dx, k_cell)
            } else {
                cell.temperature_k
            };
            let out = integrate_kinetics_subcycled_at(
                &self.material.kinetics,
                &cell.kinetics,
                cell.temperature_k,
                maillard_temp_k,
                aw,
                x_w,
                cell.m_s,
                cell.m_sugar,
                dt_s,
                cx,
            )?;
            cell.kinetics = out.state;
            if out.dm_sugar_consumed_kg > 0.0 {
                cell.m_sugar = (cell.m_sugar - out.dm_sugar_consumed_kg).max(0.0);
                cell.m_etoh_l += out.dm_etoh_produced_kg;
                cell.m_co2 += out.dm_co2_produced_kg;
                tot_sugar += out.dm_sugar_consumed_kg;
                tot_etoh += out.dm_etoh_produced_kg;
                tot_co2 += out.dm_co2_produced_kg;
            }
            // Re-invert constant H_i -> T_i so reaction enthalpy changes T_i immediately
            // with ZERO enthalpy creation or double-counting!
            let (t_new, m_w_new, m_ice_new) = self.invert_enthalpy_to_temperature(
                cell,
                cell.total_enthalpy_j,
                cell.temperature_k,
            )?;
            cell.temperature_k = t_new;
            cell.m_w = m_w_new;
            cell.m_ice = m_ice_new;
            shrink_strains.push(out.d_shrink_strain);
        }
        Ok((tot_sugar, tot_etoh, tot_co2))
    }

    fn cell_denaturation_target_volume_m3(&self, idx: usize, cell: &PorousCellState) -> f64 {
        let v_init = self
            .initial_cell_volumes
            .get(idx)
            .copied()
            .unwrap_or(cell.volume_m3);
        let k_prot = &self.material.kinetics.protein;
        let cum_strain = k_prot.shrinkage_myosin * cell.kinetics.myosin
            + k_prot.shrinkage_actin * cell.kinetics.actin
            + k_prot.shrinkage_collagen * cell.kinetics.collagen
            + self.material.kinetics.egg.syneresis_shrinkage * cell.kinetics.egg_ovalbumin;
        v_init * exp(-cum_strain.clamp(0.0, 0.85))
    }

    fn cell_expulsion_pressure_pa(&self, idx: usize, cell: &PorousCellState) -> f64 {
        let scale = self.material.capillary.expulsion_pressure_scale_pa;
        if scale <= 0.0 {
            return 0.0;
        }
        let rho_s = self.material.solid_density_kg_m3;
        let v_solid = cell.total_dry_solid_kg() / rho_s;
        let v_cond = v_solid
            + cell.m_w / RHO_WATER_KG_M3
            + cell.m_etoh_l / RHO_ETOH_LIQ_KG_M3
            + cell.m_ice / RHO_ICE_KG_M3
            + cell.m_o / RHO_OIL_KG_M3;
        let min_gas_frac = self
            .material
            .initial_gas_volume_fraction
            .clamp(GAS_SATURATION_FLOOR, 0.05);
        let v_eff = cell.volume_m3.max(v_cond / (1.0 - min_gas_frac));
        let v_eq = self.cell_denaturation_target_volume_m3(idx, cell);
        let excess_strain = ((v_eff / v_eq.max(1.0e-18)) - 1.0).max(0.0);
        // Biot / Flory-Rehner poroelastic squeezing pressure: proportional to undrained
        // volumetric strain above the denatured skeleton equilibrium volume.
        scale * (3.0 * excess_strain).min(1.5)
    }

    fn step_ale_deformation(
        &self,
        cells: &mut [PorousCellState],
        shrink_strains: &[f64],
        dt_s: f64,
    ) {
        let ale = &self.material.ale;
        let rho_s = self.material.solid_density_kg_m3;
        let p_atm = self.material.ambient_pressure_pa;
        let v_init_per_cell = &self.initial_cell_volumes;
        // Liquid saturation of the fresh tissue (its pores hold the initial gas fraction).
        let sw_fresh = 1.0
            - self
                .material
                .initial_gas_volume_fraction
                .clamp(GAS_SATURATION_FLOOR, 0.05);

        for (i, cell) in cells.iter_mut().enumerate() {
            let v_init = v_init_per_cell.get(i).copied().unwrap_or(cell.volume_m3);
            let mut d_eps = 0.0;
            let mut v_shrink_target = cell.volume_m3;
            if ale.shrinkage_enabled {
                d_eps += shrink_strains[i];
                // Drying shrinkage is a state of the cell, `-coeff (s_w,fresh - s_w)`, not a sum of
                // the per-step saturation losses: that sum ratchets (shrinking raises s_w, drying
                // lowers it again, and only the losses count), and it closed a 0.25 mm surface
                // cell to half its volume in five minutes and then to a pore-free skin. Water
                // frozen in place has not left: ice counts with the liquid.
                let (s_liq, s_ice, _, _) = cell.saturations(rho_s);
                let dry_strain = ale.drying_shrinkage_coeff * (sw_fresh - s_liq - s_ice).max(0.0);
                v_shrink_target =
                    self.cell_denaturation_target_volume_m3(i, cell) * exp(-dry_strain);
            }
            if ale.dough_expansion_enabled {
                let (p_g, _, _, _) = cell.gas_pressures_pa(rho_s);
                let overpressure = (p_g - p_atm).max(0.0);
                if overpressure > 0.0 {
                    let lock = ale.setting_lock_fraction(
                        cell.temperature_k,
                        cell.kinetics.starch_gelatinization,
                    );
                    let gas = cell.porosity(rho_s) * cell.saturations(rho_s).3;
                    let eff_visc = ale.swelling_viscosity_pa_s(gas)
                        * (1.0 + ale.dough_setting_stiffness_gain * lock);
                    // Strain rate = (P_g - P_atm) / eta_eff; damped so volume never overshoots P_atm.
                    let max_expand_ratio = (p_g / p_atm).min(1.5);
                    let eps_dot = overpressure / eff_visc;
                    d_eps += (eps_dot * dt_s).min(ln(max_expand_ratio.max(1.0)));
                }
            }
            let mut v_candidate = cell.volume_m3 * exp(d_eps.clamp(-0.5, 0.5));
            if ale.shrinkage_enabled && v_shrink_target < v_candidate {
                v_candidate = v_shrink_target;
            }
            let rho_ice_eff = if ale.freezing_expansion_enabled {
                RHO_ICE_KG_M3
            } else {
                RHO_WATER_KG_M3
            };
            let v_solid = cell.total_dry_solid_kg() / rho_s;
            let v_cond = v_solid
                + cell.m_w / RHO_WATER_KG_M3
                + cell.m_etoh_l / RHO_ETOH_LIQ_KG_M3
                + cell.m_ice / rho_ice_eff
                + cell.m_o / RHO_OIL_KG_M3;
            let min_gas_frac = if ale.shrinkage_enabled {
                self.material
                    .initial_gas_volume_fraction
                    .clamp(GAS_SATURATION_FLOOR, 0.05)
            } else {
                GAS_SATURATION_FLOOR
            };
            let v_floor = (v_cond / (1.0 - min_gas_frac)).max(v_solid / (1.0 - POROSITY_MIN));
            let v_ceil = (v_init * ale.max_volume_ratio).max(v_floor);
            cell.volume_m3 = v_candidate.clamp(v_floor, v_ceil);
        }
    }

    fn apply_freezing_ale_expansion(
        &self,
        cells: &mut [PorousCellState],
        old_cells: &[PorousCellState],
    ) {
        if !self.material.ale.freezing_expansion_enabled {
            return;
        }
        let rho_s = self.material.solid_density_kg_m3;
        let dv_per_kg_ice = 1.0 / RHO_ICE_KG_M3 - 1.0 / RHO_WATER_KG_M3;
        for (cell, old_cell) in cells.iter_mut().zip(old_cells) {
            let dm_ice = cell.m_ice - old_cell.m_ice;
            let v_target = cell.volume_m3 + dm_ice * dv_per_kg_ice;
            let v_solid = cell.total_dry_solid_kg() / rho_s;
            let v_cond = v_solid
                + cell.m_w / RHO_WATER_KG_M3
                + cell.m_etoh_l / RHO_ETOH_LIQ_KG_M3
                + cell.m_ice / RHO_ICE_KG_M3
                + cell.m_o / RHO_OIL_KG_M3;
            let v_floor =
                (v_cond / (1.0 - 2.0 * GAS_SATURATION_FLOOR)).max(v_solid / (1.0 - POROSITY_MIN));
            cell.volume_m3 = v_target.max(v_floor);
        }
    }

    fn step_mass_and_phase_change(
        &self,
        cells: &mut [PorousCellState],
        dt_s: f64,
        bc: BoundaryCondition1d,
        direct_streams: DirectBoundaryStreamIn,
        scratch: &mut PorousScratch1d,
        cx: &Cx<'_>,
    ) -> Result<(f64, f64, [Option<(f64, f64)>; 2]), PorousError> {
        cx.checkpoint()?;
        let n = cells.len();
        scratch.vols.clear();
        for c in cells.iter() {
            scratch.vols.push(c.volume_m3);
        }
        self.geometry
            .face_coords_from_volumes_into(&scratch.vols, &mut scratch.faces);
        scratch.centers.clear();
        for i in 0..n {
            scratch.centers.push(
                self.geometry
                    .node_coord_m(scratch.faces[i], scratch.faces[i + 1]),
            );
        }

        let mut bdry_mass_in = 0.0;
        let mut bdry_enthalpy_in = 0.0;

        // 1. Optional Strang-split first half-step Crank-Nicolson Luikov moisture diffusion.
        if self.material.luikov.enabled {
            let (luik_m, luik_h) =
                self.step_luikov_moisture_diffusion(cells, 0.5 * dt_s, bc, scratch)?;
            bdry_mass_in += luik_m;
            bdry_enthalpy_in += luik_h;
        }

        // In the boiling regime the pore gas moves in step 7, solved implicitly with the boiling;
        // otherwise by explicit Darcy flow (step 2) and face venting (step 3).
        let boiling = self.boiling_regime(cells, bc);

        // 2. Conservative multiphase Darcy + implicit capillary/bound-water + implicit expulsion.
        //    When evaporation or open-face vapor transfer is active, interior Fickian water-vapor
        //    diffusion, local water phase change, and open-face vapor exchange are solved together
        //    in step 3b (`step_implicit_vapor_and_evaporation`).
        let do_implicit_vapor = self.material.capillary.evaporation_rate_coeff_per_s > 0.0
            || matches!(bc.inner, FaceFluxMode::Convective { h_mass_m_s, .. } if h_mass_m_s > 0.0)
            || matches!(bc.outer, FaceFluxMode::Convective { h_mass_m_s, .. } if h_mass_m_s > 0.0);
        if self.material.capillary.intrinsic_permeability_m2 > 0.0
            || self.material.capillary.bound_water_diffusivity_m2_s > 0.0
        {
            let (exp_drip_m, exp_drip_h) = self.step_interior_multiphase_fluxes(
                cells,
                dt_s,
                bc,
                !boiling,
                !do_implicit_vapor,
                scratch,
            )?;
            bdry_mass_in += exp_drip_m;
            bdry_enthalpy_in += exp_drip_h;
        }

        // 3. Coupled implicit Fickian vapor diffusion + local water phase change + open-face
        //    convective vapor exchange (when active), followed by remaining boundary mass
        //    transfers (CO2/EtOH exchange, Darcy gas venting/air inflow, post-fry oil imbibition).
        let mut films = [None, None];
        if do_implicit_vapor {
            let (vap_m, vap_h, vap_films) =
                self.step_implicit_vapor_and_evaporation(cells, dt_s, bc, scratch)?;
            bdry_mass_in += vap_m;
            bdry_enthalpy_in += vap_h;
            films = vap_films;
        }
        let (conv_m, conv_h, conv_films) = self.step_convective_mass_boundaries(
            cells,
            &scratch.faces,
            dt_s,
            bc,
            !boiling,
            !do_implicit_vapor,
        );
        bdry_mass_in += conv_m;
        bdry_enthalpy_in += conv_h;
        if !do_implicit_vapor {
            films = conv_films;
        }

        // 4. Direct fs-ports stream inflows on outer cell.
        let (stream_m, stream_h) = apply_direct_streams(cells, dt_s, direct_streams)?;
        bdry_mass_in += stream_m;
        bdry_enthalpy_in += stream_h;

        // 5. Local implicit non-equilibrium ethanol (and fallback water) evaporation (H_i constant).
        let k_evap_local = if !do_implicit_vapor {
            self.material.capillary.evaporation_rate_coeff_per_s
        } else {
            0.0
        };
        let has_local_evap =
            k_evap_local > 0.0 || self.material.capillary.ethanol_evap_rate_coeff_per_s > 0.0;
        self.step_local_evaporation(cells, dt_s, !do_implicit_vapor);

        // 6. Refresh cell temperatures to match post-mass enthalpies before conduction.
        // Skip the per-cell inversion when steps 1-5 performed no transport or phase transfer.
        let has_direct_stream = direct_streams.gas_dm_v_kg_s != 0.0
            || direct_streams.gas_dm_etoh_v_kg_s != 0.0
            || direct_streams.gas_dm_co2_kg_s != 0.0
            || direct_streams.gas_dm_a_kg_s != 0.0
            || direct_streams.gas_enthalpy_rate_w != 0.0
            || direct_streams.liq_dm_w_kg_s != 0.0
            || direct_streams.liq_dm_etoh_l_kg_s != 0.0
            || direct_streams.liq_dm_o_kg_s != 0.0
            || direct_streams.liq_dm_sugar_kg_s != 0.0
            || direct_streams.liq_enthalpy_rate_w != 0.0;
        let mass_or_enthalpy_changed = self.material.luikov.enabled
            || self.material.capillary.intrinsic_permeability_m2 > 0.0
            || self.material.capillary.bound_water_diffusivity_m2_s > 0.0
            || do_implicit_vapor
            || conv_m != 0.0
            || conv_h != 0.0
            || has_direct_stream
            || has_local_evap;
        if mass_or_enthalpy_changed {
            for cell in cells.iter_mut() {
                let (t_new, m_w_new, m_ice_new) = self.invert_enthalpy_to_temperature(
                    cell,
                    cell.total_enthalpy_j,
                    cell.temperature_k,
                )?;
                cell.temperature_k = t_new;
                cell.m_w = m_w_new;
                cell.m_ice = m_ice_new;
            }
        }

        // 7. Boiling regime: the pore gas pressure field solved implicitly, heat above each wet
        //    cell's boiling point at its end-of-step pressure becoming vapour that the field
        //    carries to lower pressure and out of the open faces.
        if boiling {
            let (boil_m, boil_h) =
                self.step_implicit_gas_and_boiling(cells, dt_s, bc, scratch)?;
            bdry_mass_in += boil_m;
            bdry_enthalpy_in += boil_h;
        }

        Ok((bdry_mass_in, bdry_enthalpy_in, films))
    }

    fn step_luikov_moisture_diffusion(
        &self,
        cells: &mut [PorousCellState],
        dt_s: f64,
        bc: BoundaryCondition1d,
        scratch: &mut PorousScratch1d,
    ) -> Result<(f64, f64), PorousError> {
        let n = cells.len();
        let d_m = self.material.luikov.moisture_diffusivity_m2_s;
        if d_m <= 0.0 {
            return Ok((0.0, 0.0));
        }
        let delta_t = self.material.luikov.thermogradient_coeff_1_per_k;
        let theta = self.step_config.theta;
        let faces = &scratch.faces;
        let centers = &scratch.centers;
        scratch.x_old.clear();
        scratch.t_now.clear();
        scratch.m_dry.clear();
        scratch.rho_s_bulk.clear();
        for c in cells.iter() {
            scratch.x_old.push(c.dry_basis_water());
            scratch.t_now.push(c.temperature_k);
            let m = c.total_dry_solid_kg().max(1.0e-15);
            scratch.m_dry.push(m);
            scratch.rho_s_bulk.push(m / c.volume_m3);
        }

        // Face moisture conductances g_{i+1/2} = A_{i+1/2} * rho_{s,bulk} * D_m / d_{i+1/2} [kg/s].
        scratch.g_int.resize(n.saturating_sub(1), 0.0);
        for i in 0..n - 1 {
            let area = self.geometry.face_area_m2(faces[i + 1]);
            let dist = (centers[i + 1] - centers[i]).max(1.0e-12);
            let rho_f = 2.0 * scratch.rho_s_bulk[i] * scratch.rho_s_bulk[i + 1]
                / (scratch.rho_s_bulk[i] + scratch.rho_s_bulk[i + 1]).max(1.0e-15);
            scratch.g_int[i] = area * rho_f * d_m / dist;
        }

        let (g_lo, x_lo_inf, t_lo_soret) = luikov_face_bc(
            bc.inner,
            self.geometry.face_area_m2(faces[0]),
            (centers[0] - faces[0]).max(1.0e-12),
            scratch.rho_s_bulk[0],
            d_m,
        );
        let (g_hi, x_hi_inf, t_hi_soret) = luikov_face_bc(
            bc.outer,
            self.geometry.face_area_m2(faces[n]),
            (faces[n] - centers[n - 1]).max(1.0e-12),
            scratch.rho_s_bulk[n - 1],
            d_m,
        );

        scratch.a.resize(n, 0.0);
        scratch.a.fill(0.0);
        scratch.b.resize(n, 0.0);
        scratch.b.fill(0.0);
        scratch.c.resize(n, 0.0);
        scratch.c.fill(0.0);
        scratch.rhs.resize(n, 0.0);
        scratch.rhs.fill(0.0);

        for i in 0..n {
            let mut diag = scratch.m_dry[i] / dt_s;
            let mut r_val = (scratch.m_dry[i] / dt_s) * scratch.x_old[i];
            if i > 0 {
                let g = scratch.g_int[i - 1];
                let soret = g * delta_t * (scratch.t_now[i - 1] - scratch.t_now[i]);
                scratch.a[i] = -theta * g;
                diag += theta * g;
                r_val += (1.0 - theta) * g * (scratch.x_old[i - 1] - scratch.x_old[i]) + soret;
            } else if g_lo > 0.0 {
                let soret_lo = t_lo_soret.map_or(0.0, |ts| g_lo * delta_t * (ts - scratch.t_now[0]));
                diag += theta * g_lo;
                r_val += theta * g_lo * x_lo_inf
                    + (1.0 - theta) * g_lo * (x_lo_inf - scratch.x_old[0])
                    + soret_lo;
            }
            if i + 1 < n {
                let g = scratch.g_int[i];
                let soret = g * delta_t * (scratch.t_now[i + 1] - scratch.t_now[i]);
                scratch.c[i] = -theta * g;
                diag += theta * g;
                r_val += (1.0 - theta) * g * (scratch.x_old[i + 1] - scratch.x_old[i]) + soret;
            } else if g_hi > 0.0 {
                let soret_hi =
                    t_hi_soret.map_or(0.0, |ts| g_hi * delta_t * (ts - scratch.t_now[n - 1]));
                diag += theta * g_hi;
                r_val += theta * g_hi * x_hi_inf
                    + (1.0 - theta) * g_hi * (x_hi_inf - scratch.x_old[n - 1])
                    + soret_hi;
            }
            scratch.b[i] = diag;
            scratch.rhs[i] = r_val;
        }

        solve_tridiagonal_into(
            &scratch.a,
            &scratch.b,
            &scratch.c,
            &scratch.rhs,
            &mut scratch.tri_c,
            &mut scratch.tri_d,
            &mut scratch.tri_x,
        )?;
        Ok(self.apply_luikov_face_transfers(
            cells,
            &scratch.x_old,
            &scratch.tri_x,
            &scratch.t_now,
            &scratch.g_int,
            (g_lo, x_lo_inf, t_lo_soret),
            (g_hi, x_hi_inf, t_hi_soret),
            dt_s,
            &mut scratch.dm_total,
            &mut scratch.dh_total,
        ))
    }

    #[allow(clippy::too_many_arguments)]
    fn apply_luikov_face_transfers(
        &self,
        cells: &mut [PorousCellState],
        x_old: &[f64],
        x_new: &[f64],
        t_now: &[f64],
        g_int: &[f64],
        lo_bc: (f64, f64, Option<f64>),
        hi_bc: (f64, f64, Option<f64>),
        dt_s: f64,
        dm_total: &mut Vec<f64>,
        dh_total: &mut Vec<f64>,
    ) -> (f64, f64) {
        let n = cells.len();
        let theta = self.step_config.theta;
        let delta_t = self.material.luikov.thermogradient_coeff_1_per_k;
        let eps_lv = self.material.luikov.phase_change_criterion
            * self.material.luikov.latent_vaporization_j_kg;
        dm_total.resize(n, 0.0);
        dm_total.fill(0.0);
        dh_total.resize(n, 0.0);
        dh_total.fill(0.0);
        for i in 0..n - 1 {
            let dx_eff =
                theta * (x_new[i + 1] - x_new[i]) + (1.0 - theta) * (x_old[i + 1] - x_old[i]);
            let dm = dt_s * g_int[i] * (dx_eff + delta_t * (t_now[i + 1] - t_now[i]));
            let t_up = if dm >= 0.0 { t_now[i + 1] } else { t_now[i] };
            let h_up = self.water_enthalpy_janaf_j_kg(t_up) + eps_lv;
            dm_total[i] += dm;
            dm_total[i + 1] -= dm;
            dh_total[i] += dm * h_up;
            dh_total[i + 1] -= dm * h_up;
        }
        let mut bdry_m = 0.0;
        let mut bdry_h = 0.0;
        for (idx, (g_b, x_inf, t_soret)) in [(0, lo_bc), (n - 1, hi_bc)] {
            if g_b > 0.0 {
                let soret = t_soret.map_or(0.0, |ts| g_b * delta_t * (ts - t_now[idx]));
                let flux = g_b
                    * (theta * (x_inf - x_new[idx]) + (1.0 - theta) * (x_inf - x_old[idx]))
                    + soret;
                let dm = dt_s * flux;
                let dh = dm * (self.water_enthalpy_janaf_j_kg(t_now[idx]) + eps_lv);
                dm_total[idx] += dm;
                dh_total[idx] += dh;
                bdry_m += dm;
                bdry_h += dh;
            }
        }
        for i in 0..n {
            cells[i].m_w = (cells[i].m_w + dm_total[i]).max(0.0);
            cells[i].total_enthalpy_j += dh_total[i];
        }
        (bdry_m, bdry_h)
    }

    /// Interior transport: liquid by implicit capillary suction + moisture-dependent bound-water
    /// diffusion, implicit Biot/Flory-Rehner expulsion (with open-face drip), and implicit
    /// gas-pressure-driven flow; gas species by binary diffusion and, when `darcy_gas`, by Darcy
    /// flow (in the boiling regime the gas field is solved implicitly instead).
    fn step_interior_multiphase_fluxes(
        &self,
        cells: &mut [PorousCellState],
        dt_s: f64,
        bc: BoundaryCondition1d,
        darcy_gas: bool,
        explicit_vapor_diffusion: bool,
        scratch: &mut PorousScratch1d,
    ) -> Result<(f64, f64), PorousError> {
        let n = cells.len();
        if n < 2 {
            return Ok((0.0, 0.0));
        }
        self.sample_cell_transport_into(cells, &mut scratch.snaps);
        let cap = &self.material.capillary;
        let nf = n - 1;
        self.gas_driven_liquid_kg_into(cells, dt_s, scratch)?;
        self.implicit_liquid_diff_cap_into(cells, dt_s, scratch)?;
        let face_drip = self.implicit_expulsion_drip_into(cells, dt_s, bc, scratch)?;
        scratch.dm_w.resize(nf, 0.0);
        scratch.dm_w.fill(0.0);
        scratch.dm_v.resize(nf, 0.0);
        scratch.dm_v.fill(0.0);
        scratch.dm_a.resize(nf, 0.0);
        scratch.dm_a.fill(0.0);
        scratch.dm_co2.resize(nf, 0.0);
        scratch.dm_co2.fill(0.0);
        scratch.dm_etoh_v.resize(nf, 0.0);
        scratch.dm_etoh_v.fill(0.0);
        scratch.dm_o.resize(nf, 0.0);
        scratch.dm_o.fill(0.0);
        let faces = &scratch.faces;
        let centers = &scratch.centers;
        let snaps = &scratch.snaps;
        let dm_w_pg_faces = &scratch.dm_w_pg;
        let dm_w_dc_faces = &scratch.dm_w_diff_cap;
        let dm_w_exp_faces = &scratch.dm_w_exp;
        let dm_w = &mut scratch.dm_w;
        let dm_v = &mut scratch.dm_v;
        let dm_a = &mut scratch.dm_a;
        let dm_co2 = &mut scratch.dm_co2;
        let dm_etoh_v = &mut scratch.dm_etoh_v;
        let dm_o = &mut scratch.dm_o;

        for i in 0..nf {
            let area = self.geometry.face_area_m2(faces[i + 1]);
            let dist = (centers[i + 1] - centers[i]).max(1.0e-12);
            let k_perm = cap.intrinsic_permeability_m2;
            let sl = snaps[i];
            let sr = snaps[i + 1];

            dm_w[i] = dm_w_dc_faces[i] + dm_w_pg_faces[i] + dm_w_exp_faces[i];

            let krg_f = 0.5 * (sl.k_rg + sr.k_rg);
            let rho_gf = 0.5 * (sl.rho_g + sr.rho_g);
            let q_g_darcy =
                -area * rho_gf * (krg_f * k_perm / MU_GAS_REF_PA_S) * (sr.p_g - sl.p_g) / dist;
            let up = if q_g_darcy >= 0.0 { sl } else { sr };
            let p_avg = (0.5 * (sl.p_g + sr.p_g)).max(1.0);
            let v_g_eff = (sl.v_gas * sr.v_gas) / (sl.v_gas + sr.v_gas).max(1.0e-30);
            let dm_g_eq = rho_gf * v_g_eff * (sl.p_g - sr.p_g) / p_avg;
            let dm_g_lim = 0.40 * dm_g_eq.abs();
            let dm_g_darcy = if darcy_gas {
                (dt_s * q_g_darcy).clamp(-dm_g_lim, dm_g_lim)
            } else {
                0.0
            };

            let phi_sg_f = 0.5 * (sl.phi_sg + sr.phi_sg);
            let diff_base = area * phi_sg_f * cap.gas_tortuosity * rho_gf / dist;
            let j_v = -diff_base * D_VAPOR_AIR_REF_M2_S * (sr.y_v - sl.y_v);
            let j_co2 = -diff_base * D_CO2_AIR_REF_M2_S * (sr.y_co2 - sl.y_co2);
            let j_etoh = -diff_base * D_ETOH_AIR_REF_M2_S * (sr.y_etoh - sl.y_etoh);
            let m_g_eff = (sl.m_gas * sr.m_gas) / (sl.m_gas + sr.m_gas).max(1.0e-30);
            let lim_jv = 0.40 * m_g_eff * (sl.y_v - sr.y_v).abs();
            let lim_jco2 = 0.40 * m_g_eff * (sl.y_co2 - sr.y_co2).abs();
            let lim_jetoh = 0.40 * m_g_eff * (sl.y_etoh - sr.y_etoh).abs();
            let dm_j_v = if explicit_vapor_diffusion {
                (dt_s * j_v).clamp(-lim_jv, lim_jv)
            } else {
                0.0
            };
            let dm_j_co2 = (dt_s * j_co2).clamp(-lim_jco2, lim_jco2);
            let dm_j_etoh = (dt_s * j_etoh).clamp(-lim_jetoh, lim_jetoh);
            let dm_j_air = -(dm_j_v + dm_j_co2 + dm_j_etoh);
            let y_a_up = (1.0 - up.y_v - up.y_co2 - up.y_etoh).clamp(0.0, 1.0);
            dm_v[i] = dm_g_darcy * up.y_v + dm_j_v;
            dm_co2[i] = dm_g_darcy * up.y_co2 + dm_j_co2;
            dm_etoh_v[i] = dm_g_darcy * up.y_etoh + dm_j_etoh;
            dm_a[i] = dm_g_darcy * y_a_up + dm_j_air;

            let kro_f = 0.5 * (sl.s_o + sr.s_o);
            let q_o =
                -area * RHO_OIL_KG_M3 * (kro_f * k_perm / MU_OIL_REF_PA_S) * (sr.p_g - sl.p_g)
                    / dist;
            dm_o[i] = dt_s * q_o;
        }

        let limit = |dm: &mut [f64],
                     masses: &mut Vec<f64>,
                     out_total: &mut Vec<f64>,
                     scale: &mut Vec<f64>,
                     f: fn(&PorousCellState) -> f64| {
            masses.clear();
            for c in cells.iter() {
                masses.push(f(c));
            }
            limit_face_transfers_into(dm, masses, out_total, scale);
        };
        limit(
            &mut scratch.dm_w,
            &mut scratch.limit_masses,
            &mut scratch.limit_out,
            &mut scratch.limit_scale,
            |c| c.m_w,
        );
        limit(
            &mut scratch.dm_v,
            &mut scratch.limit_masses,
            &mut scratch.limit_out,
            &mut scratch.limit_scale,
            |c| c.m_v,
        );
        limit(
            &mut scratch.dm_a,
            &mut scratch.limit_masses,
            &mut scratch.limit_out,
            &mut scratch.limit_scale,
            |c| c.m_a,
        );
        limit(
            &mut scratch.dm_co2,
            &mut scratch.limit_masses,
            &mut scratch.limit_out,
            &mut scratch.limit_scale,
            |c| c.m_co2,
        );
        limit(
            &mut scratch.dm_etoh_v,
            &mut scratch.limit_masses,
            &mut scratch.limit_out,
            &mut scratch.limit_scale,
            |c| c.m_etoh_v,
        );
        limit(
            &mut scratch.dm_o,
            &mut scratch.limit_masses,
            &mut scratch.limit_out,
            &mut scratch.limit_scale,
            |c| c.m_o,
        );

        let mut m_w_before_faces = [0.0_f64; 2];
        m_w_before_faces[0] = cells[0].m_w;
        m_w_before_faces[1] = cells[n - 1].m_w;
        let p_exp_faces = [scratch.snaps[0].p_exp, scratch.snaps[n - 1].p_exp];

        self.apply_interior_species_divergence(
            cells,
            &scratch.dm_w,
            &scratch.dm_v,
            &scratch.dm_a,
            &scratch.dm_co2,
            &scratch.dm_etoh_v,
            &scratch.dm_o,
        );

        // Apply implicit open-face expulsion drip after interior liquid redistribution so
        // through-flow from interior cells reaches the face without cell-width throttling.
        // If a surface cell is already desiccated (`p_exp == 0`), only the juice that flowed
        // into it during this step passes through as drip (preserving its bound water and
        // never re-wetting the dry crust).
        let (mut drip_m, mut drip_h) = (0.0, 0.0);
        for (slot, idx, raw_out_kg) in [(0, 0, face_drip[0]), (1, n - 1, face_drip[1])] {
            if raw_out_kg > 0.0 && cells[idx].m_w > 0.0 {
                let cap_out = if p_exp_faces[slot] > 0.0 {
                    0.85 * cells[idx].m_w
                } else {
                    (cells[idx].m_w - m_w_before_faces[slot]).max(0.0)
                };
                let dm_out = raw_out_kg.min(cap_out);
                if dm_out > 0.0 {
                    cells[idx].m_w = (cells[idx].m_w - dm_out).max(0.0);
                    let dh = -dm_out * self.water_enthalpy_janaf_j_kg(cells[idx].temperature_k);
                    cells[idx].total_enthalpy_j += dh;
                    drip_m -= dm_out;
                    drip_h += dh;
                }
            }
        }
        Ok((drip_m, drip_h))
    }

    /// Implicit conservative M-matrix solve for interior capillary suction and moisture-dependent
    /// bound-water diffusion.
    ///
    /// Capillary suction always uses Corey cubic relative permeability `k_{rw,cap} = S_e^3` with
    /// distance-weighted harmonic face resistance so `D_cap(S_e) -> 0` cleanly in a desiccated
    /// crust (eliminating the `S_e -> 0` capillary singularity when `liquid_relperm_exponent == 0`
    /// is used for saturated hydrogel expulsion). Bound-water diffusivity is modulated as
    /// `D_bw * S_e^{bound_water_moisture_exponent}` with harmonic face resistance.
    fn implicit_liquid_diff_cap_into(
        &self,
        cells: &[PorousCellState],
        dt_s: f64,
        scratch: &mut PorousScratch1d,
    ) -> Result<(), PorousError> {
        let n = cells.len();
        let nf = n - 1;
        scratch.dm_w_diff_cap.resize(nf, 0.0);
        scratch.dm_w_diff_cap.fill(0.0);
        let cap = &self.material.capillary;
        let k_w_perm = cap.intrinsic_permeability_m2 * cap.liquid_permeability_factor;
        let has_cap = k_w_perm > 0.0 && cap.van_genuchten_p0_pa > 0.0;
        let has_bw = cap.bound_water_diffusivity_m2_s > 0.0;
        if !has_cap && !has_bw {
            return Ok(());
        }
        let rho_s = self.material.solid_density_kg_m3;
        scratch.alpha_plus.resize(nf, 0.0);
        scratch.alpha_minus.resize(nf, 0.0);
        let mut any_cond = false;
        for i in 0..nf {
            let area = self.geometry.face_area_m2(scratch.faces[i + 1]);
            let d_l = (scratch.faces[i + 1] - scratch.centers[i]).max(1.0e-12);
            let d_r = (scratch.centers[i + 1] - scratch.faces[i + 1]).max(1.0e-12);
            let sl = scratch.snaps[i];
            let sr = scratch.snaps[i + 1];

            let dist = d_l + d_r;
            let g_cap = if has_cap {
                let dsw = (sl.s_w - sr.s_w).abs();
                let dse = (sl.s_e - sr.s_e).abs();
                if dsw > 1.0e-12 && dse > 1.0e-12 {
                    // Exact Kirchhoff potential difference across [s_lo, s_hi]:
                    //   Delta Phi_cap = int_{s_lo}^{s_hi} u^3 (-dP_c/du) du
                    //                 = s_lo^3 P_c(s_lo) - s_hi^3 P_c(s_hi)
                    //                   + 3 * int_{s_lo}^{s_hi} u^2 P_c(u) du
                    // Evaluated with 2-point Gauss-Legendre quadrature. This is finite and
                    // singularity-free as s_lo -> 0 (vanishing as s_hi^{3 - 1/(nm)}), avoids
                    // harmonic deadlocking when a dry crust rehydrates during rest, and vanishes
                    // identically across dry-dry faces.
                    let (s_lo, s_hi) = if sl.s_e <= sr.s_e {
                        (sl.s_e, sr.s_e)
                    } else {
                        (sr.s_e, sl.s_e)
                    };
                    let pc_of_se = |se: f64| -> f64 {
                        if se <= 1.0e-12 || se >= 1.0 - 1.0e-12 {
                            return 0.0;
                        }
                        let m_vg = 1.0 - 1.0 / cap.van_genuchten_n;
                        let inv_m = 1.0 / m_vg.max(1.0e-6);
                        let term = (pow(se, -inv_m) - 1.0).max(0.0);
                        cap.van_genuchten_p0_pa * pow(term, 1.0 / cap.van_genuchten_n)
                    };
                    let mid = 0.5 * (s_lo + s_hi);
                    let half = 0.5 * (s_hi - s_lo);
                    let gp = 0.577_350_269_189_625_8 * half;
                    let u1 = (mid - gp).max(1.0e-9);
                    let u2 = (mid + gp).max(1.0e-9);
                    let bdry_lo = if s_lo > 1.0e-9 {
                        s_lo * s_lo * s_lo * pc_of_se(s_lo)
                    } else {
                        0.0
                    };
                    let bdry_hi = s_hi * s_hi * s_hi * pc_of_se(s_hi);
                    let quad = 3.0
                        * half
                        * (u1 * u1 * pc_of_se(u1) + u2 * u2 * pc_of_se(u2));
                    let dphi = (bdry_lo - bdry_hi + quad).max(0.0);
                    area * RHO_WATER_KG_M3 * (k_w_perm / MU_WATER_REF_PA_S) * (dphi / dsw) / dist
                } else {
                    0.0
                }
            } else {
                0.0
            };

            let g_bw = if has_bw {
                let p_bw = cap.bound_water_moisture_exponent;
                // Exact Kirchhoff integral average of S_e^p over [s_l, s_r]:
                // (s_l^{p+1} - s_r^{p+1}) / ((p+1) * (s_l - s_r)).
                let f_kirch = if p_bw == 0.0 {
                    1.0
                } else if (sl.s_e - sr.s_e).abs() < 1.0e-9 {
                    pow(0.5 * (sl.s_e + sr.s_e), p_bw)
                } else {
                    let pp1 = p_bw + 1.0;
                    ((pow(sl.s_e, pp1) - pow(sr.s_e, pp1)) / (pp1 * (sl.s_e - sr.s_e))).max(0.0)
                };
                let rho_s_f = 2.0 * sl.rho_s_bulk * sr.rho_s_bulk
                    / (sl.rho_s_bulk + sr.rho_s_bulk).max(1.0e-15);
                area * rho_s_f * cap.bound_water_diffusivity_m2_s * f_kirch / dist
            } else {
                0.0
            };

            let cap_l =
                (cells[i].porosity(rho_s) * cells[i].volume_m3 * RHO_WATER_KG_M3).max(1.0e-15);
            let cap_r = (cells[i + 1].porosity(rho_s) * cells[i + 1].volume_m3 * RHO_WATER_KG_M3)
                .max(1.0e-15);
            let m_dry_l = cells[i].total_dry_solid_kg().max(1.0e-15);
            let m_dry_r = cells[i + 1].total_dry_solid_kg().max(1.0e-15);
            let ap = g_cap / cap_l + g_bw / m_dry_l;
            let am = g_cap / cap_r + g_bw / m_dry_r;
            scratch.alpha_plus[i] = ap;
            scratch.alpha_minus[i] = am;
            if ap > 0.0 || am > 0.0 {
                any_cond = true;
            }
        }
        if !any_cond {
            return Ok(());
        }
        scratch.a.resize(n, 0.0);
        scratch.a.fill(0.0);
        scratch.b.resize(n, 1.0);
        scratch.b.fill(1.0);
        scratch.c.resize(n, 0.0);
        scratch.c.fill(0.0);
        scratch.rhs.resize(n, 0.0);
        for i in 0..n {
            let mut diag = 1.0;
            if i > 0 {
                scratch.a[i] = -dt_s * scratch.alpha_plus[i - 1];
                diag += dt_s * scratch.alpha_minus[i - 1];
            }
            if i + 1 < n {
                scratch.c[i] = -dt_s * scratch.alpha_minus[i];
                diag += dt_s * scratch.alpha_plus[i];
            }
            scratch.b[i] = diag;
            scratch.rhs[i] = cells[i].m_w;
        }
        solve_tridiagonal_into(
            &scratch.a,
            &scratch.b,
            &scratch.c,
            &scratch.rhs,
            &mut scratch.tri_c,
            &mut scratch.tri_d,
            &mut scratch.tri_x,
        )?;
        for i in 0..nf {
            scratch.dm_w_diff_cap[i] = dt_s
                * (scratch.alpha_plus[i] * scratch.tri_x[i]
                    - scratch.alpha_minus[i] * scratch.tri_x[i + 1]);
        }
        Ok(())
    }

    /// Implicit Biot/Flory-Rehner denaturation expulsion solve for interior liquid transport and
    /// open-face drip loss `[inner_drip_out_kg, outer_drip_out_kg]`.
    fn implicit_expulsion_drip_into(
        &self,
        cells: &[PorousCellState],
        dt_s: f64,
        bc: BoundaryCondition1d,
        scratch: &mut PorousScratch1d,
    ) -> Result<[f64; 2], PorousError> {
        let n = cells.len();
        let nf = n - 1;
        scratch.dm_w_exp.resize(nf, 0.0);
        scratch.dm_w_exp.fill(0.0);
        let cap = &self.material.capillary;
        let scale = cap.expulsion_pressure_scale_pa;
        let k_w_perm = cap.intrinsic_permeability_m2 * cap.liquid_permeability_factor;
        if scale <= 0.0 || k_w_perm <= 0.0 || !scratch.snaps.iter().any(|s| s.p_exp > 0.0) {
            return Ok([0.0, 0.0]);
        }
        let min_gas_frac = self
            .material
            .initial_gas_volume_fraction
            .clamp(GAS_SATURATION_FLOOR, 0.05);
        // Positive hydrostatic denaturation pressure squeezes free juice through macro-channels
        // using the card's `k_rw` attenuated by crust desiccation `(0.20 + 0.80 * S_e^2)`: wet
        // tissue (`S_e ~ 0.9`) retains ~85% of full permeability, while a case-hardened crust
        // (`S_e -> 0`) narrows macro-channels to 20% rather than sealing completely.
        // Cells not actively squeezing (`p_exp == 0`, e.g. desiccated surface crust or cold core)
        // act as incompressible zero-storage Darcy conduits (`cap_dt = 0`) so expelled juice
        // passes straight out open faces as pan drippings without soaking the dry crust.
        let exp_k_rw = |s: CellTransportSnapshot| -> f64 {
            s.k_rw * (0.20 + 0.80 * s.s_e * s.s_e)
        };
        scratch.lam.clear();
        for i in 0..nf {
            let area = self.geometry.face_area_m2(scratch.faces[i + 1]);
            let d_l = (scratch.faces[i + 1] - scratch.centers[i]).max(1.0e-12);
            let d_r = (scratch.centers[i + 1] - scratch.faces[i + 1]).max(1.0e-12);
            let k_l = exp_k_rw(scratch.snaps[i]);
            let k_r = exp_k_rw(scratch.snaps[i + 1]);
            let r_harm = d_l / k_l.max(1.0e-30) + d_r / k_r.max(1.0e-30);
            let tau = if r_harm.is_finite() && r_harm > 0.0 {
                area * RHO_WATER_KG_M3 * (k_w_perm / MU_WATER_REF_PA_S) / r_harm
            } else {
                0.0
            };
            scratch.lam.push(tau);
        }
        let mut tau_face = [0.0_f64; 2];
        for (slot, idx, mode, face_r) in [
            (0, 0, bc.inner, scratch.faces[0]),
            (1, n - 1, bc.outer, scratch.faces[n]),
        ] {
            if matches!(mode, FaceFluxMode::Convective { .. }) {
                let area = self.geometry.face_area_m2(face_r);
                if area > 0.0 {
                    let d_face = (face_r - scratch.centers[idx]).abs().max(1.0e-5);
                    tau_face[slot] = area
                        * RHO_WATER_KG_M3
                        * (exp_k_rw(scratch.snaps[idx]) * k_w_perm / MU_WATER_REF_PA_S)
                        / d_face;
                }
            }
        }
        if tau_face[0] <= 0.0 && tau_face[1] <= 0.0 {
            return Ok([0.0, 0.0]);
        }
        scratch.a.resize(n, 0.0);
        scratch.a.fill(0.0);
        scratch.b.resize(n, 1.0);
        scratch.b.fill(1.0);
        scratch.c.resize(n, 0.0);
        scratch.c.fill(0.0);
        scratch.rhs.resize(n, 0.0);
        scratch.rhs.fill(0.0);
        for i in 0..n {
            let p0 = scratch.snaps[i].p_exp;
            let cap_dt = if p0 > 0.0 {
                let v_eq = self
                    .cell_denaturation_target_volume_m3(i, &cells[i])
                    .max(1.0e-18);
                let c_exp = v_eq * (1.0 - min_gas_frac) * RHO_WATER_KG_M3 / (3.0 * scale);
                c_exp / dt_s
            } else {
                0.0
            };
            let lo = if i > 0 { scratch.lam[i - 1] } else { 0.0 };
            let hi = if i + 1 < n { scratch.lam[i] } else { 0.0 };
            let tf = (if i == 0 { tau_face[0] } else { 0.0 })
                + (if i + 1 == n { tau_face[1] } else { 0.0 });
            let diag = cap_dt + lo + hi + tf;
            if diag > 0.0 {
                scratch.a[i] = -lo / diag;
                scratch.b[i] = 1.0;
                scratch.c[i] = -hi / diag;
                scratch.rhs[i] = cap_dt * p0 / diag;
            } else {
                scratch.b[i] = 1.0;
                scratch.rhs[i] = 0.0;
            }
        }
        solve_tridiagonal_into(
            &scratch.a,
            &scratch.b,
            &scratch.c,
            &scratch.rhs,
            &mut scratch.tri_c,
            &mut scratch.tri_d,
            &mut scratch.tri_x,
        )?;
        for i in 0..nf {
            scratch.dm_w_exp[i] =
                scratch.lam[i] * (scratch.tri_x[i] - scratch.tri_x[i + 1]) * dt_s;
        }
        Ok([
            (tau_face[0] * scratch.tri_x[0] * dt_s).max(0.0),
            (tau_face[1] * scratch.tri_x[n - 1] * dt_s).max(0.0),
        ])
    }

    fn gas_driven_liquid_kg_into(
        &self,
        cells: &[PorousCellState],
        dt_s: f64,
        scratch: &mut PorousScratch1d,
    ) -> Result<(), PorousError> {
        let n = scratch.snaps.len();
        let cap = &self.material.capillary;
        let min_gas_frac = if self.material.ale.shrinkage_enabled {
            self.material
                .initial_gas_volume_fraction
                .clamp(GAS_SATURATION_FLOOR, 0.05)
        } else {
            GAS_SATURATION_FLOOR
        };
        let rho_s = self.material.solid_density_kg_m3;
        scratch.v_floor.clear();
        for cell in cells {
            let v_cond = cell.total_dry_solid_kg() / rho_s
                + cell.m_w / RHO_WATER_KG_M3
                + cell.m_etoh_l / RHO_ETOH_LIQ_KG_M3
                + cell.m_ice / RHO_ICE_KG_M3
                + cell.m_o / RHO_OIL_KG_M3;
            scratch
                .v_floor
                .push(v_cond * min_gas_frac / (1.0 - min_gas_frac));
        }
        let k_w = cap.intrinsic_permeability_m2 * cap.liquid_permeability_factor;
        let eff_k_rw = |s: CellTransportSnapshot| -> f64 {
            s.k_rw.min(s.s_e * s.s_e * s.s_e)
        };
        scratch.lam.clear();
        for i in 0..n - 1 {
            let d_l = (scratch.faces[i + 1] - scratch.centers[i]).max(1.0e-12);
            let d_r = (scratch.centers[i + 1] - scratch.faces[i + 1]).max(1.0e-12);
            let k_l = eff_k_rw(scratch.snaps[i]);
            let k_r = eff_k_rw(scratch.snaps[i + 1]);
            let r_harm = d_l / k_l.max(1.0e-30) + d_r / k_r.max(1.0e-30);
            let lam_i = if r_harm.is_finite() && r_harm > 0.0 {
                self.geometry.face_area_m2(scratch.faces[i + 1]) * (k_w / MU_WATER_REF_PA_S)
                    / r_harm
            } else {
                0.0
            };
            scratch.lam.push(lam_i);
        }
        scratch.dm_w_pg.resize(n - 1, 0.0);
        if k_w <= 0.0 || scratch.lam.iter().all(|&l| l <= 0.0) {
            scratch.dm_w_pg.fill(0.0);
            return Ok(());
        }
        scratch.b.resize(n, 1.0);
        scratch.b.fill(1.0);
        scratch.a.resize(n, 0.0);
        scratch.a.fill(0.0);
        scratch.c.resize(n, 0.0);
        scratch.c.fill(0.0);
        scratch.rhs.resize(n, 0.0);
        scratch.rhs.fill(0.0);
        for i in 0..n {
            let p0 = scratch.snaps[i].p_g.max(1.0);
            let cap_i = (scratch.snaps[i].v_gas - scratch.v_floor[i])
                .max(1.0e-6 * scratch.snaps[i].v_gas)
                / p0
                / dt_s;
            let lo = if i > 0 { scratch.lam[i - 1] } else { 0.0 };
            let hi = if i + 1 < n { scratch.lam[i] } else { 0.0 };
            let diag = cap_i + lo + hi;
            if diag > 0.0 {
                scratch.a[i] = -lo / diag;
                scratch.c[i] = -hi / diag;
                scratch.rhs[i] = cap_i * p0 / diag;
            } else {
                scratch.rhs[i] = p0;
            }
        }
        solve_tridiagonal_into(
            &scratch.a,
            &scratch.b,
            &scratch.c,
            &scratch.rhs,
            &mut scratch.tri_c,
            &mut scratch.tri_d,
            &mut scratch.tri_x,
        )?;
        for i in 0..n - 1 {
            scratch.dm_w_pg[i] =
                RHO_WATER_KG_M3 * scratch.lam[i] * (scratch.tri_x[i] - scratch.tri_x[i + 1]) * dt_s;
        }
        Ok(())
    }

    fn sample_cell_transport_into(
        &self,
        cells: &[PorousCellState],
        snaps: &mut Vec<CellTransportSnapshot>,
    ) {
        let rho_s = self.material.solid_density_kg_m3;
        let cap = &self.material.capillary;
        snaps.clear();
        for (idx, c) in cells.iter().enumerate() {
            let phi = c.porosity(rho_s);
            let (s_w, s_ice, s_o, s_g) = c.saturations(rho_s);
            let (s_e, _, k_rw, k_rg) = cap.evaluate_four_phase(s_w, s_ice, s_o, s_g);
            let (p_g, _, _, _) = c.gas_pressures_pa(rho_s);
            let p_exp = self.cell_expulsion_pressure_pa(idx, c);
            let m_gas = (c.m_v + c.m_a + c.m_co2 + c.m_etoh_v).max(1.0e-18);
            let v_gas = (phi * s_g * c.volume_m3).max(1.0e-18);
            snaps.push(CellTransportSnapshot {
                s_w,
                s_e,
                p_g,
                p_exp,
                k_rw,
                k_rg,
                s_o,
                phi_sg: phi * s_g,
                v_gas,
                m_gas,
                rho_g: m_gas / v_gas,
                y_v: c.m_v / m_gas,
                y_co2: c.m_co2 / m_gas,
                y_etoh: c.m_etoh_v / m_gas,
                rho_s_bulk: c.total_dry_solid_kg() / c.volume_m3,
            });
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn apply_interior_species_divergence(
        &self,
        cells: &mut [PorousCellState],
        dm_w: &[f64],
        dm_v: &[f64],
        dm_a: &[f64],
        dm_co2: &[f64],
        dm_etoh_v: &[f64],
        dm_o: &[f64],
    ) {
        let nf = dm_w.len();
        for i in 0..nf {
            let t_l = cells[i].temperature_k;
            let t_r = cells[i + 1].temperature_k;
            let (left, right) = cells.split_at_mut(i + 1);
            let cl = &mut left[i];
            let cr = &mut right[0];
            transfer_species_and_enthalpy(
                dm_w[i],
                self.water_enthalpy_janaf_j_kg(t_l),
                self.water_enthalpy_janaf_j_kg(t_r),
                &mut cl.m_w,
                &mut cr.m_w,
                &mut cl.total_enthalpy_j,
                &mut cr.total_enthalpy_j,
            );
            transfer_species_and_enthalpy(
                dm_v[i],
                self.vapor_enthalpy_janaf_j_kg(t_l),
                self.vapor_enthalpy_janaf_j_kg(t_r),
                &mut cl.m_v,
                &mut cr.m_v,
                &mut cl.total_enthalpy_j,
                &mut cr.total_enthalpy_j,
            );
            transfer_species_and_enthalpy(
                dm_a[i],
                CP_DRY_AIR_J_KG_K * (t_l - JANAF_REFERENCE_TEMPERATURE_K),
                CP_DRY_AIR_J_KG_K * (t_r - JANAF_REFERENCE_TEMPERATURE_K),
                &mut cl.m_a,
                &mut cr.m_a,
                &mut cl.total_enthalpy_j,
                &mut cr.total_enthalpy_j,
            );
            transfer_species_and_enthalpy(
                dm_co2[i],
                CO2_GAS_FORMATION_ENTHALPY_298K_J_KG
                    + CP_CO2_J_KG_K * (t_l - JANAF_REFERENCE_TEMPERATURE_K),
                CO2_GAS_FORMATION_ENTHALPY_298K_J_KG
                    + CP_CO2_J_KG_K * (t_r - JANAF_REFERENCE_TEMPERATURE_K),
                &mut cl.m_co2,
                &mut cr.m_co2,
                &mut cl.total_enthalpy_j,
                &mut cr.total_enthalpy_j,
            );
            transfer_species_and_enthalpy(
                dm_etoh_v[i],
                ETOH_VAPOR_FORMATION_ENTHALPY_298K_J_KG
                    + CP_ETOH_VAP_J_KG_K * (t_l - JANAF_REFERENCE_TEMPERATURE_K),
                ETOH_VAPOR_FORMATION_ENTHALPY_298K_J_KG
                    + CP_ETOH_VAP_J_KG_K * (t_r - JANAF_REFERENCE_TEMPERATURE_K),
                &mut cl.m_etoh_v,
                &mut cr.m_etoh_v,
                &mut cl.total_enthalpy_j,
                &mut cr.total_enthalpy_j,
            );
            transfer_species_and_enthalpy(
                dm_o[i],
                OIL_FORMATION_ENTHALPY_298K_J_KG
                    + CP_OIL_J_KG_K * (t_l - JANAF_REFERENCE_TEMPERATURE_K),
                OIL_FORMATION_ENTHALPY_298K_J_KG
                    + CP_OIL_J_KG_K * (t_r - JANAF_REFERENCE_TEMPERATURE_K),
                &mut cl.m_o,
                &mut cr.m_o,
                &mut cl.total_enthalpy_j,
                &mut cr.total_enthalpy_j,
            );
        }
    }

    /// Coupled implicit M-matrix solve for interior Fickian water-vapor diffusion through porous
    /// media, Clausius-Clapeyron-damped local non-equilibrium evaporation, and open-face
    /// convective vapor exchange (with condensate film runoff when condensing past pore capacity).
    ///
    /// Solving `p_v[0..n]` implicitly across the whole column allows water vapor evaporated at a
    /// subsurface wet-dry front to diffuse smoothly across one or many sub-millimetre dry crust
    /// cells in a single step without explicit CFL throttling, while preserving exact discrete
    /// mass conservation, non-negative `m_w` and `m_v`, and First-Law enthalpy closure.
    #[allow(clippy::too_many_lines)]
    fn step_implicit_vapor_and_evaporation(
        &self,
        cells: &mut [PorousCellState],
        dt_s: f64,
        bc: BoundaryCondition1d,
        scratch: &mut PorousScratch1d,
    ) -> Result<(f64, f64, [Option<(f64, f64)>; 2]), PorousError> {
        let n = cells.len();
        if n == 0 {
            return Ok((0.0, 0.0, [None, None]));
        }
        let rho_s = self.material.solid_density_kg_m3;
        let cap = &self.material.capillary;
        let k_evap = cap.evaporation_rate_coeff_per_s;

        // Interior harmonic Fickian vapor diffusion conductances g_v [kg/(s Pa)].
        // Bulk cells use Bruggeman gas-phase connectivity `m = phi * S_g^2 * tau * D_v`, so wet
        // cores (`S_g <= 0.15`) resist sub-boiling vapor short-circuiting. At a receding wet-dry
        // front (wet cell facing a gas-percolating dry neighbor), the liquid meniscus sits at
        // `(1 - S_e) * d` behind the shared face rather than at the center of the wet cell,
        // eliminating finite-volume cell-width throttling on coarse vs fine grids.
        let nf = n.saturating_sub(1);
        scratch.tau.clear();
        for i in 0..nf {
            let area = self.geometry.face_area_m2(scratch.faces[i + 1]);
            let d_l = (scratch.faces[i + 1] - scratch.centers[i]).max(1.0e-12);
            let d_r = (scratch.centers[i + 1] - scratch.faces[i + 1]).max(1.0e-12);
            let phi_l = cells[i].porosity(rho_s);
            let phi_r = cells[i + 1].porosity(rho_s);
            let (sw_l, sice_l, so_l, sg_l) = cells[i].saturations(rho_s);
            let (sw_r, sice_r, so_r, sg_r) = cells[i + 1].saturations(rho_s);
            let (se_l, _, _, _) = cap.evaluate_four_phase(sw_l, sice_l, so_l, sg_l);
            let (se_r, _, _, _) = cap.evaluate_four_phase(sw_r, sice_r, so_r, sg_r);
            let t_f = 0.5 * (cells[i].temperature_k + cells[i + 1].temperature_k).max(150.0);
            let half_res = |d: f64, phi_s: f64, sg_s: f64, se_s: f64, sg_other: f64| -> f64 {
                let m_self = phi_s * (sg_s * sg_s) * cap.gas_tortuosity * D_VAPOR_AIR_REF_M2_S;
                let r_bulk = if m_self > 1.0e-30 {
                    d / m_self
                } else {
                    f64::INFINITY
                };
                let perc_other = ((sg_other - 0.15).max(0.0) / 0.35).min(1.0);
                if perc_other > 0.0 && se_s > 0.0 {
                    let m_open = (phi_s
                        * (sg_other * sg_other)
                        * cap.gas_tortuosity
                        * D_VAPOR_AIR_REF_M2_S)
                        .max(m_self);
                    let r_front = if m_open > 1.0e-30 {
                        (1.0 - se_s) * d / m_open
                    } else {
                        f64::INFINITY
                    };
                    (1.0 - perc_other) * r_bulk + perc_other * r_bulk.min(r_front)
                } else {
                    r_bulk
                }
            };
            let r_tot = half_res(d_l, phi_l, sg_l, se_l, sg_r)
                + half_res(d_r, phi_r, sg_r, se_r, sg_l);
            let g_v = if r_tot.is_finite() && r_tot > 0.0 {
                area * (MOLAR_MASS_H2O_KG_MOL / (UNIVERSAL_GAS_CONSTANT_J_MOL_K * t_f)) / r_tot
            } else {
                0.0
            };
            scratch.tau.push(g_v);
        }

        // Open-face convective vapor conductances g_face [kg/(s Pa)] and ambient vapor pressures.
        let mut g_face_orig = [0.0_f64; 2];
        let mut g_face_active = [0.0_f64; 2];
        let mut p_amb_face = [0.0_f64; 2];
        let mut t_amb_face = [298.15_f64; 2];
        let mut area_face = [0.0_f64; 2];
        let mut max_cond_face = [0.0_f64; 2];
        let mut face_condensing_film = [false; 2];
        let mut face_raw_cond_kg = [0.0_f64; 2];
        for (slot, idx, mode, face_r) in [
            (0, 0, bc.inner, scratch.faces[0]),
            (1, n - 1, bc.outer, scratch.faces[n]),
        ] {
            if let FaceFluxMode::Convective {
                h_mass_m_s,
                t_ambient_k,
                p_vapor_ambient_pa,
                ..
            } = mode
                && h_mass_m_s > 0.0
            {
                let area = self.geometry.face_area_m2(face_r);
                if area > 0.0 {
                    let t_film = 0.5 * (cells[idx].temperature_k + t_ambient_k).max(150.0);
                    let gf = area * h_mass_m_s * MOLAR_MASS_H2O_KG_MOL
                        / (UNIVERSAL_GAS_CONSTANT_J_MOL_K * t_film);
                    let phi = cells[idx].porosity(rho_s);
                    let (_, _, _, s_g) = cells[idx].saturations(rho_s);
                    let max_cond = (0.25
                        * phi
                        * (s_g - GAS_SATURATION_FLOOR).max(0.0)
                        * cells[idx].volume_m3
                        * RHO_WATER_KG_M3)
                        .max(0.0);
                    g_face_orig[slot] = gf;
                    // Vapour leaving crosses the crust; steam condensing on the outside does not.
                    g_face_active[slot] = self.material.capillary.dried_crust.map_or(gf, |crust| {
                        let dried_m =
                            self.dried_skin_m(cells, &scratch.faces, slot == 1, crust.thickness_m);
                        crust.behind_film(gf, area, dried_m, t_film)
                    });
                    p_amb_face[slot] = p_vapor_ambient_pa;
                    t_amb_face[slot] = t_ambient_k;
                    area_face[slot] = area;
                    max_cond_face[slot] = max_cond;
                }
            }
        }

        // Cell vapor capacitances c_v = V_gas * M_w / (R T) [kg/Pa], starting partial pressures,
        // equilibrium vapor pressures, and local phase-equilibrium evaporation conductances.
        // In wet tissue (s_w > 0), liquid equilibrates locally with pore vapor across the wetted
        // pore surface and open convective face, damped on the thermal penetration depth so
        // thin crust cells never overshoot wet-bulb temperature or throttle evaporation by dx.
        scratch.c_gas.clear();
        scratch.p0.clear();
        scratch.p_out.clear(); // reuse for p_v_eq[i]
        scratch.v_floor.clear(); // reuse for g_evap_eff[i] [kg/(s Pa)]
        scratch.lam.clear(); // reuse for g_cond_cap[i] [kg/(s Pa)] (bounded sorption)
        scratch.limit_masses.clear(); // reuse for max_evap_kg[i]
        scratch.limit_out.clear(); // reuse for fixed_evap_rate[i] [kg/s] (NaN => linear)
        for (i, cell) in cells.iter().enumerate() {
            let phi = cell.porosity(rho_s);
            let (_, _, _, s_g) = cell.saturations(rho_s);
            let v_gas = (phi * s_g * cell.volume_m3).max(1.0e-18);
            let t_k = cell.temperature_k.max(150.0);
            let rt = UNIVERSAL_GAS_CONSTANT_J_MOL_K * t_k;
            let c_v = (v_gas * MOLAR_MASS_H2O_KG_MOL / rt).max(1.0e-30);
            let p_v0 = cell.m_v / c_v;
            let aw = self.cell_water_activity(cell);
            let p_v_eq = aw * saturation_vapor_pressure_water_pa(t_k);
            // Bounded single-cell vapor relaxation rate `<= c_v / dt` matching
            // `step_local_evaporation`: applies to dry glassy sorption/condensation so an
            // empty dry crust cannot act as an infinite vapor vacuum sink.
            let g_pore = if k_evap > 0.0 {
                (k_evap * c_v) / (1.0 + dt_s * k_evap)
            } else {
                0.0
            };
            let g_evap = if k_evap > 0.0 && cell.m_w > 0.0 {
                // Smoothly hand off evaporation to `step_implicit_gas_and_boiling` as a wet cell
                // reaches its atmospheric boiling point (`p_v_eq -> p_atm`, air fraction `y_a -> 0`),
                // preventing double-counted vapor escape and artificial core depressurization in
                // boiling zones (e.g. air frying and high-heat searing).
                let p_atm = self.material.ambient_pressure_pa.max(1.0);
                let sub_boil = ((p_atm - p_v_eq) / (0.05 * p_atm)).clamp(0.0, 1.0);
                let g_open_face = (if i == 0 { g_face_orig[0] } else { 0.0 })
                    + (if i + 1 == n { g_face_orig[1] } else { 0.0 });
                // Evaporation from liquid water draws from the dense liquid phase across the
                // total pore volume (`phi * V`) plus open-face area; natural slowdown as the
                // crust desiccates comes from the GAB isotherm (`a_w(X_w) -> 0`) and its exact
                // sorption Jacobian `dp_{v,eq}/dm_w` together with thermal-penetration damping.
                let g_pore_evap =
                    sub_boil * k_evap * (phi * cell.volume_m3 * MOLAR_MASS_H2O_KG_MOL / rt);
                let g_raw = g_pore.max(g_pore_evap) + sub_boil * 50.0 * g_open_face;
                let h_fg = (self.vapor_enthalpy_janaf_j_kg(t_k)
                    - self.water_enthalpy_janaf_j_kg(t_k))
                .max(2.0e6);
                let c_cell = self.cell_heat_capacity_j_k(cell, t_k).max(1.0e-12);
                let k_th = self.cell_thermal_conductivity_w_m_k(cell, t_k);
                let rho_cp = (c_cell / cell.volume_m3.max(1.0e-18)).max(1.0e5);
                let l_th = sqrt((k_th / rho_cp * dt_s).max(1.0e-12));
                let a_mid = 0.5
                    * (self.geometry.face_area_m2(scratch.faces[i])
                        + self.geometry.face_area_m2(scratch.faces[i + 1]));
                let c_eff = c_cell.max(rho_cp * a_mid * l_th);
                let dp_dt = p_v_eq * (MOLAR_MASS_H2O_KG_MOL * h_fg) / (rt * t_k);
                let x_w = cell.dry_basis_water();
                let dx_probe = (0.05 * x_w).max(1.0e-4);
                let mut probe = *cell;
                let m_dry = cell.total_dry_solid_kg().max(1.0e-15);
                probe.m_w = (x_w + dx_probe) * m_dry;
                let aw_hi = self.cell_water_activity(&probe);
                let daw_dx = ((aw_hi - aw) / dx_probe).max(0.0);
                let dp_dmw = saturation_vapor_pressure_water_pa(t_k) * daw_dx / m_dry;
                g_raw / (1.0 + dt_s * g_raw * ((h_fg / c_eff) * dp_dt + dp_dmw))
            } else {
                0.0
            };
            scratch.c_gas.push(c_v);
            scratch.p0.push(p_v0);
            scratch.p_out.push(p_v_eq);
            scratch.v_floor.push(g_evap);
            scratch.lam.push(g_pore);
            scratch.limit_masses.push(0.85 * cell.m_w);
            scratch.limit_out.push(f64::NAN);
        }

        scratch.a.resize(n, 0.0);
        scratch.b.resize(n, 1.0);
        scratch.c.resize(n, 0.0);
        scratch.rhs.resize(n, 0.0);

        // Solve linear M-matrix; iterate at most 6 times to enforce liquid depletion caps (m_w >= 0),
        // bounded dry-pore condensation/adsorption, and open-face condensation film runoff.
        for _iter in 0..6 {
            for i in 0..n {
                let c_dt = scratch.c_gas[i] / dt_s;
                let lo = if i > 0 { scratch.tau[i - 1] } else { 0.0 };
                let hi = if i + 1 < n { scratch.tau[i] } else { 0.0 };
                let (gf, gf_pamb) = {
                    let mut g = 0.0;
                    let mut gp = 0.0;
                    if i == 0 {
                        g += g_face_active[0];
                        gp += g_face_active[0] * p_amb_face[0];
                    }
                    if i + 1 == n {
                        g += g_face_active[1];
                        gp += g_face_active[1] * p_amb_face[1];
                    }
                    (g, gp)
                };
                let (ge, ge_rhs) = if scratch.limit_out[i].is_nan() {
                    (scratch.v_floor[i], scratch.v_floor[i] * scratch.p_out[i])
                } else {
                    (0.0, scratch.limit_out[i])
                };
                let diag = (c_dt + lo + hi + gf + ge).max(f64::MIN_POSITIVE);
                scratch.a[i] = -lo / diag;
                scratch.b[i] = 1.0;
                scratch.c[i] = -hi / diag;
                scratch.rhs[i] = (c_dt * scratch.p0[i] + gf_pamb + ge_rhs) / diag;
            }
            solve_tridiagonal_into(
                &scratch.a,
                &scratch.b,
                &scratch.c,
                &scratch.rhs,
                &mut scratch.tri_c,
                &mut scratch.tri_d,
                &mut scratch.tri_x,
            )?;

            let mut changed = false;
            for i in 0..n {
                if scratch.limit_out[i].is_nan() && scratch.v_floor[i] > 0.0 {
                    let dm_evap = dt_s * scratch.v_floor[i] * (scratch.p_out[i] - scratch.tri_x[i]);
                    if dm_evap > scratch.limit_masses[i] {
                        scratch.limit_out[i] = scratch.limit_masses[i] / dt_s;
                        changed = true;
                    } else if dm_evap < 0.0 && scratch.v_floor[i] > scratch.lam[i] {
                        // Internal condensation/adsorption uses bounded single-cell relaxation.
                        scratch.v_floor[i] = scratch.lam[i];
                        changed = true;
                    }
                }
            }
            for (slot, idx) in [(0, 0), (1, n - 1)] {
                if g_face_active[slot] > 0.0 {
                    let dm_in =
                        dt_s * g_face_active[slot] * (p_amb_face[slot] - scratch.tri_x[idx]);
                    if dm_in > 0.0 {
                        let raw_cond = dt_s
                            * g_face_orig[slot]
                            * (p_amb_face[slot] - scratch.p_out[idx]).max(0.0);
                        face_condensing_film[slot] = true;
                        face_raw_cond_kg[slot] = raw_cond.max(dm_in);
                        g_face_active[slot] = 0.0;
                        changed = true;
                    }
                }
            }
            if !changed {
                break;
            }
        }

        // Apply exact conservative interior vapor diffusion fluxes (with upwind vapor enthalpy).
        for i in 0..nf {
            let dm = dt_s * scratch.tau[i] * (scratch.tri_x[i] - scratch.tri_x[i + 1]);
            let t_l = cells[i].temperature_k;
            let t_r = cells[i + 1].temperature_k;
            let (left, right) = cells.split_at_mut(i + 1);
            let cl = &mut left[i];
            let cr = &mut right[0];
            let h_up = if dm >= 0.0 {
                self.vapor_enthalpy_janaf_j_kg(t_l)
            } else {
                self.vapor_enthalpy_janaf_j_kg(t_r)
            };
            cl.m_v -= dm;
            cr.m_v += dm;
            cl.total_enthalpy_j -= dm * h_up;
            cr.total_enthalpy_j += dm * h_up;
        }

        // Apply local phase change (m_w <-> m_v at strictly constant cell total enthalpy H_i).
        for i in 0..n {
            let dm_evap = if scratch.limit_out[i].is_nan() {
                dt_s * scratch.v_floor[i] * (scratch.p_out[i] - scratch.tri_x[i])
            } else {
                scratch.limit_out[i] * dt_s
            };
            let dm_clamped = dm_evap.clamp(-cells[i].m_v.max(0.0), cells[i].m_w);
            cells[i].m_w = (cells[i].m_w - dm_clamped).max(0.0);
            cells[i].m_v = (cells[i].m_v + dm_clamped).max(0.0);
        }

        // Apply open-face vapor exchange (evaporation out of m_v, or condensation into m_w + film).
        let (mut bdry_m, mut bdry_h) = (0.0, 0.0);
        let mut films = [None, None];
        for (slot, idx) in [(0, 0), (1, n - 1)] {
            if face_condensing_film[slot] {
                let raw_dm_v = face_raw_cond_kg[slot];
                let dm_v = raw_dm_v.min(max_cond_face[slot]);
                films[slot] = self.condensate_film(
                    &cells[idx],
                    (raw_dm_v - dm_v).max(0.0),
                    area_face[slot],
                    dt_s,
                    t_amb_face[slot],
                    p_amb_face[slot],
                );
                cells[idx].m_w += dm_v;
                let dh = dm_v * self.vapor_enthalpy_janaf_j_kg(t_amb_face[slot]);
                cells[idx].total_enthalpy_j += dh;
                bdry_m += dm_v;
                bdry_h += dh;
            } else if g_face_active[slot] > 0.0 {
                let dm_in = dt_s * g_face_active[slot] * (p_amb_face[slot] - scratch.tri_x[idx]);
                if dm_in < 0.0 {
                    let take_v = (-dm_in).min(cells[idx].m_v);
                    cells[idx].m_v = (cells[idx].m_v - take_v).max(0.0);
                    let take_w = ((-dm_in) - take_v).min(cells[idx].m_w);
                    cells[idx].m_w = (cells[idx].m_w - take_w).max(0.0);
                    let actual_in = -(take_v + take_w);
                    let dh = actual_in * self.vapor_enthalpy_janaf_j_kg(cells[idx].temperature_k);
                    cells[idx].total_enthalpy_j += dh;
                    bdry_m += actual_in;
                    bdry_h += dh;
                }
            }
        }
        for cell in cells.iter_mut() {
            if cell.m_v < 0.0 && cell.m_v > -1.0e-18 {
                cell.m_v = 0.0;
            }
        }
        Ok((bdry_m, bdry_h, films))
    }

    /// Mass across the open faces: vapour exchange with the surroundings, drip, oil uptake and,
    /// when `vent_gas`, pore gas venting (in the boiling regime the implicit gas step vents).
    /// Returns the mass and stream enthalpy in, and the inner and outer faces' condensate films
    /// for the conduction solve.
    fn step_convective_mass_boundaries(
        &self,
        cells: &mut [PorousCellState],
        faces: &[f64],
        dt_s: f64,
        bc: BoundaryCondition1d,
        vent_gas: bool,
        do_water_vapor_exchange: bool,
    ) -> (f64, f64, [Option<(f64, f64)>; 2]) {
        let mut tot_m = 0.0;
        let mut tot_h = 0.0;
        let mut films = [None; 2];
        let n = cells.len();
        if let FaceFluxMode::Convective {
            h_mass_m_s,
            t_ambient_k,
            p_vapor_ambient_pa,
            p_ambient_pa,
            surface_oil_film,
            oil_transfer_conductance_m_per_pa_s,
            ..
        } = bc.inner
        {
            let area = self.geometry.face_area_m2(faces[0]);
            let (m, h, film) = self.apply_convective_face_mass(
                0,
                &mut cells[0],
                area,
                dt_s,
                h_mass_m_s,
                t_ambient_k,
                p_vapor_ambient_pa,
                p_ambient_pa,
                surface_oil_film,
                oil_transfer_conductance_m_per_pa_s,
                vent_gas,
                do_water_vapor_exchange,
            );
            tot_m += m;
            tot_h += h;
            films[0] = film;
        }
        if let FaceFluxMode::Convective {
            h_mass_m_s,
            t_ambient_k,
            p_vapor_ambient_pa,
            p_ambient_pa,
            surface_oil_film,
            oil_transfer_conductance_m_per_pa_s,
            ..
        } = bc.outer
        {
            let area = self.geometry.face_area_m2(faces[n]);
            let (m, h, film) = self.apply_convective_face_mass(
                n - 1,
                &mut cells[n - 1],
                area,
                dt_s,
                h_mass_m_s,
                t_ambient_k,
                p_vapor_ambient_pa,
                p_ambient_pa,
                surface_oil_film,
                oil_transfer_conductance_m_per_pa_s,
                vent_gas,
                do_water_vapor_exchange,
            );
            tot_m += m;
            tot_h += h;
            films[1] = film;
        }
        (tot_m, tot_h, films)
    }

    #[allow(clippy::too_many_arguments)]
    fn apply_convective_face_mass(
        &self,
        cell_idx: usize,
        cell: &mut PorousCellState,
        area_m2: f64,
        dt_s: f64,
        h_mass_m_s: f64,
        t_ambient_k: f64,
        p_vapor_ambient_pa: f64,
        p_ambient_pa: f64,
        surface_oil_film: bool,
        oil_conductance_m_per_pa_s: f64,
        vent_gas: bool,
        do_water_vapor_exchange: bool,
    ) -> (f64, f64, Option<(f64, f64)>) {
        if area_m2 <= 0.0 {
            return (0.0, 0.0, None);
        }
        let rho_s = self.material.solid_density_kg_m3;
        let (_, _, p_co2, p_etoh) = cell.gas_pressures_pa(rho_s);
        let t_film = 0.5 * (cell.temperature_k + t_ambient_k);
        let rt = UNIVERSAL_GAS_CONSTANT_J_MOL_K * t_film;
        let mut dm_sum = 0.0;
        let mut dh_sum = 0.0;
        let mut film = None;

        // 1. Convective vapor exchange (positive INTO cell; bounded so m_v + m_w >= 0).
        //    When `do_water_vapor_exchange` is false, water vapor was already solved implicitly
        //    in `step_implicit_vapor_and_evaporation` alongside pore diffusion and evaporation.
        if h_mass_m_s > 0.0 {
            if do_water_vapor_exchange {
                let aw = self.cell_water_activity(cell);
                let p_v_surf = aw * saturation_vapor_pressure_water_pa(cell.temperature_k);
                let raw_dm_v = dt_s
                    * area_m2
                    * h_mass_m_s
                    * (p_vapor_ambient_pa - p_v_surf)
                    * MOLAR_MASS_H2O_KG_MOL
                    / rt;
                let max_out = 0.85 * (cell.m_v + cell.m_w);
                let phi = cell.porosity(rho_s);
                let (_, _, _, s_g) = cell.saturations(rho_s);
                let max_condense = (0.25
                    * phi
                    * (s_g - GAS_SATURATION_FLOOR).max(0.0)
                    * cell.volume_m3
                    * RHO_WATER_KG_M3)
                    .max(0.0);
                let dm_v = raw_dm_v.clamp(-max_out, max_condense);
                film = self.condensate_film(
                    cell,
                    raw_dm_v - dm_v.max(0.0),
                    area_m2,
                    dt_s,
                    t_ambient_k,
                    p_vapor_ambient_pa,
                );
                if dm_v >= 0.0 {
                    cell.m_w += dm_v; // condensation wets surface
                } else {
                    let take_v = (-dm_v).min(cell.m_v);
                    cell.m_v -= take_v;
                    let take_w = ((-dm_v) - take_v).min(cell.m_w);
                    cell.m_w -= take_w;
                }
                let h_v_stream = if dm_v >= 0.0 {
                    self.vapor_enthalpy_janaf_j_kg(t_ambient_k)
                } else {
                    self.vapor_enthalpy_janaf_j_kg(cell.temperature_k)
                };
                cell.total_enthalpy_j += dm_v * h_v_stream;
                dm_sum += dm_v;
                dh_sum += dm_v * h_v_stream;
            }

            // Ethanol vapor venting to kitchen_gas_v1::C2H5OH.
            if cell.m_etoh_v > 0.0 && p_etoh > 0.0 {
                let raw_dm_etoh =
                    -dt_s * area_m2 * h_mass_m_s * p_etoh * MOLAR_MASS_ETOH_KG_MOL / rt;
                let dm_etoh = raw_dm_etoh.max(-0.9 * cell.m_etoh_v);
                cell.m_etoh_v += dm_etoh;
                let h_etoh = ETOH_VAPOR_FORMATION_ENTHALPY_298K_J_KG
                    + CP_ETOH_VAP_J_KG_K * (cell.temperature_k - JANAF_REFERENCE_TEMPERATURE_K);
                cell.total_enthalpy_j += dm_etoh * h_etoh;
                dm_sum += dm_etoh;
                dh_sum += dm_etoh * h_etoh;
            }

            // CO2 venting during baking/proofing (pressure + diffusive release).
            if cell.m_co2 > 0.0 && p_co2 > 40.0 {
                let raw_dm_co2 =
                    -dt_s * area_m2 * (0.25 * h_mass_m_s) * (p_co2 - 40.0) * MOLAR_MASS_CO2_KG_MOL
                        / rt;
                let dm_co2 = raw_dm_co2.max(-0.5 * cell.m_co2);
                cell.m_co2 += dm_co2;
                let h_co2 = CO2_GAS_FORMATION_ENTHALPY_298K_J_KG
                    + CP_CO2_J_KG_K * (cell.temperature_k - JANAF_REFERENCE_TEMPERATURE_K);
                cell.total_enthalpy_j += dm_co2 * h_co2;
                dm_sum += dm_co2;
                dh_sum += dm_co2 * h_co2;
            }
        }

        // 2. Pressure-driven Darcy bulk gas exchange & superheated boiling escape on open faces
        //    (venting when P_g > P_ambient; ambient air inflow into oil-free dry pores when
        //    P_g < P_ambient so drying crusts do not drop into a vacuum).
        let allow_air_inflow = !surface_oil_film && h_mass_m_s > 0.0;
        if (vent_gas && (h_mass_m_s > 0.0 || surface_oil_film)) || allow_air_inflow {
            let (dm_vent, dh_vent) = self.apply_face_gas_pressure_venting(
                cell,
                area_m2,
                dt_s,
                t_ambient_k,
                p_vapor_ambient_pa,
                p_ambient_pa,
                vent_gas && (h_mass_m_s > 0.0 || surface_oil_film),
                allow_air_inflow,
            );
            dm_sum += dm_vent;
            dh_sum += dh_vent;
        }

        // 3. Denaturation drip-loss expulsion is solved implicitly in
        //    `step_interior_multiphase_fluxes`; keep cell_idx used only for post-fry oil below.
        let _ = cell_idx;

        if surface_oil_film && oil_conductance_m_per_pa_s > 0.0 {
            let (p_g_now, _, _, _) = cell.gas_pressures_pa(rho_s);
            let (dm_o, dh_o) = self.apply_face_oil_imbibition(
                cell,
                area_m2,
                dt_s,
                p_g_now,
                p_ambient_pa,
                t_ambient_k,
                oil_conductance_m_per_pa_s,
            );
            dm_sum += dm_o;
            dh_sum += dh_o;
        }

        (dm_sum, dh_sum, film)
    }

    /// Darcy gas conductance [m^3/(s Pa)] from a face cell's centre out through an open face of
    /// `area_m2`: `A k k_rg / (mu dr)`, with the surface relative permeability floored at a
    /// quarter of the gas saturation and the half-cell path at 0.1 mm.
    fn face_gas_conductance_m3_pa_s(&self, cell: &PorousCellState, area_m2: f64) -> f64 {
        let cap = &self.material.capillary;
        let (s_w, s_ice, s_o, s_g) = cell.saturations(self.material.solid_density_kg_m3);
        let (_, _, _, k_rg) = cap.evaluate_four_phase(s_w, s_ice, s_o, s_g);
        let k_rg_surf = k_rg.max(0.25 * s_g);
        let dr_surf = (0.5 * cell.volume_m3 / area_m2).max(1.0e-4);
        area_m2 * (k_rg_surf * cap.intrinsic_permeability_m2 / MU_GAS_REF_PA_S) / dr_surf
    }

    #[allow(clippy::too_many_arguments)]
    fn apply_face_gas_pressure_venting(
        &self,
        cell: &mut PorousCellState,
        area_m2: f64,
        dt_s: f64,
        t_ambient_k: f64,
        p_vapor_ambient_pa: f64,
        p_ambient_pa: f64,
        allow_vent_out: bool,
        allow_air_inflow: bool,
    ) -> (f64, f64) {
        let cap = &self.material.capillary;
        if cap.intrinsic_permeability_m2 <= 0.0 {
            return (0.0, 0.0);
        }
        let rho_s = self.material.solid_density_kg_m3;
        let phi = cell.porosity(rho_s);
        let (_, _, _, s_g) = cell.saturations(rho_s);
        let g_vol = self.face_gas_conductance_m3_pa_s(cell, area_m2);
        let mut dm_sum = 0.0;
        let mut dh_sum = 0.0;

        // A. Darcy bulk gas exchange: vent out when P_g > P_ambient; draw ambient air in on
        //    unsealed dry-air faces when P_g < P_ambient so drying pores stay near P_ambient.
        let (p_g, _, _, _) = cell.gas_pressures_pa(rho_s);
        let m_gas = cell.m_v + cell.m_a + cell.m_co2 + cell.m_etoh_v;
        if allow_vent_out && p_g > p_ambient_pa && m_gas > 1.0e-18 {
            let v_gas = (phi * s_g * cell.volume_m3).max(1.0e-18);
            let rho_g = m_gas / v_gas;
            let raw_out = dt_s * rho_g * g_vol * (p_g - p_ambient_pa);
            let relax_cap = ((p_g - p_ambient_pa) / p_g) * m_gas;
            let dm_out = raw_out.min(relax_cap).min(0.95 * m_gas);
            let frac = dm_out / m_gas;
            let dv = frac * cell.m_v;
            let da = frac * cell.m_a;
            let dc = frac * cell.m_co2;
            let de = frac * cell.m_etoh_v;
            cell.m_v = (cell.m_v - dv).max(0.0);
            cell.m_a = (cell.m_a - da).max(0.0);
            cell.m_co2 = (cell.m_co2 - dc).max(0.0);
            cell.m_etoh_v = (cell.m_etoh_v - de).max(0.0);
            let dt_ref = cell.temperature_k - JANAF_REFERENCE_TEMPERATURE_K;
            let dh = -(dv * self.vapor_enthalpy_janaf_j_kg(cell.temperature_k)
                + da * (CP_DRY_AIR_J_KG_K * dt_ref)
                + dc * (CO2_GAS_FORMATION_ENTHALPY_298K_J_KG + CP_CO2_J_KG_K * dt_ref)
                + de * (ETOH_VAPOR_FORMATION_ENTHALPY_298K_J_KG + CP_ETOH_VAP_J_KG_K * dt_ref));
            cell.total_enthalpy_j += dh;
            dm_sum -= dm_out;
            dh_sum += dh;
        } else if allow_air_inflow && p_g < p_ambient_pa && p_ambient_pa > 0.0 {
            let v_gas = (phi * s_g * cell.volume_m3).max(1.0e-18);
            let p_v_amb = p_vapor_ambient_pa.clamp(0.0, p_ambient_pa);
            let p_a_amb = (p_ambient_pa - p_v_amb).max(0.0);
            let rt_amb = UNIVERSAL_GAS_CONSTANT_J_MOL_K * t_ambient_k.max(150.0);
            let rho_v_amb = p_v_amb * MOLAR_MASS_H2O_KG_MOL / rt_amb;
            let rho_a_amb = p_a_amb * MOLAR_MASS_AIR_KG_MOL / rt_amb;
            let rho_amb = (rho_v_amb + rho_a_amb).max(1.0e-12);
            let y_v_amb = rho_v_amb / rho_amb;
            let y_a_amb = 1.0 - y_v_amb;
            // Effective molar mass of incoming ambient gas to bound exact pressure equilibration.
            let inv_m_amb = y_v_amb / MOLAR_MASS_H2O_KG_MOL + y_a_amb / MOLAR_MASS_AIR_KG_MOL;
            let dm_eq = ((p_ambient_pa - p_g) * v_gas
                / (UNIVERSAL_GAS_CONSTANT_J_MOL_K * cell.temperature_k.max(150.0) * inv_m_amb))
                .max(0.0);
            let raw_in = dt_s * rho_amb * g_vol * (p_ambient_pa - p_g);
            let dm_in = raw_in.min(dm_eq);
            if dm_in > 0.0 {
                let dv = dm_in * y_v_amb;
                let da = dm_in * y_a_amb;
                cell.m_v += dv;
                cell.m_a += da;
                let dh = dv * self.vapor_enthalpy_janaf_j_kg(t_ambient_k)
                    + da * (CP_DRY_AIR_J_KG_K * (t_ambient_k - JANAF_REFERENCE_TEMPERATURE_K));
                cell.total_enthalpy_j += dh;
                dm_sum += dm_in;
                dh_sum += dh;
            }
        }

        // B. Superheated Darcy boiling escape when a_w * P_sat(T) > P_ambient (e.g. deep frying):
        //    continuous liquid->vapor escape throttled in series by evaporation kinetics, Darcy
        //    permeability, and Clausius-Clapeyron superheat enthalpy above local boiling point.
        if allow_vent_out && cap.evaporation_rate_coeff_per_s > 0.0 && cell.m_w > 0.0 {
            let aw = self.cell_water_activity(cell);
            let p_v_eq = aw * saturation_vapor_pressure_water_pa(cell.temperature_k);
            if p_v_eq > p_ambient_pa {
                let t_k = cell.temperature_k;
                let h_v = self.vapor_enthalpy_janaf_j_kg(t_k);
                let h_w = self.water_enthalpy_janaf_j_kg(t_k);
                let h_fg = (h_v - h_w).max(2.0e6);
                let rho_v =
                    (p_v_eq * MOLAR_MASS_H2O_KG_MOL) / (UNIVERSAL_GAS_CONSTANT_J_MOL_K * t_k);
                let g_darcy_m = rho_v * g_vol;
                let g_evap_m = cap.evaporation_rate_coeff_per_s
                    * (phi * cell.volume_m3)
                    * MOLAR_MASS_H2O_KG_MOL
                    / (UNIVERSAL_GAS_CONSTANT_J_MOL_K * t_k);
                let g_series = (g_darcy_m * g_evap_m) / (g_darcy_m + g_evap_m).max(1.0e-30);
                let dt_superheat = (UNIVERSAL_GAS_CONSTANT_J_MOL_K * t_k * t_k
                    / (MOLAR_MASS_H2O_KG_MOL * h_fg))
                    * ln(p_v_eq / p_ambient_pa);
                let c_cell = self.cell_heat_capacity_j_k(cell, t_k);
                let energy_cap = (0.85 * c_cell * dt_superheat / h_fg).max(0.0);
                let dm_boil = (dt_s * g_series * (p_v_eq - p_ambient_pa))
                    .min(energy_cap)
                    .min(0.85 * cell.m_w);
                if dm_boil > 0.0 {
                    cell.m_w = (cell.m_w - dm_boil).max(0.0);
                    let dh = -dm_boil * h_v;
                    cell.total_enthalpy_j += dh;
                    dm_sum -= dm_boil;
                    dh_sum += dh;
                }
            }
        }

        (dm_sum, dh_sum)
    }

    #[allow(clippy::too_many_arguments)]
    fn apply_face_oil_imbibition(
        &self,
        cell: &mut PorousCellState,
        area_m2: f64,
        dt_s: f64,
        p_g: f64,
        p_ambient_pa: f64,
        t_ambient_k: f64,
        oil_conductance_m_per_pa_s: f64,
    ) -> (f64, f64) {
        let rho_s = self.material.solid_density_kg_m3;
        let (_, _, _, s_g) = cell.saturations(rho_s);
        let open_gas_space = (s_g - 2.0 * GAS_SATURATION_FLOOR).max(0.0);
        let phi = cell.porosity(rho_s);
        let dp_suction =
            (p_ambient_pa + self.material.capillary.oil_capillary_pressure_pa - p_g).max(0.0);
        if dp_suction <= 0.0 || open_gas_space <= 0.0 {
            return (0.0, 0.0);
        }
        let perm_factor = open_gas_space * open_gas_space;
        let raw_dm_o =
            dt_s * area_m2 * RHO_OIL_KG_M3 * oil_conductance_m_per_pa_s * perm_factor * dp_suction;
        let max_oil_in = 0.85 * phi * open_gas_space * cell.volume_m3 * RHO_OIL_KG_M3;
        let dm_o = raw_dm_o.min(max_oil_in.max(0.0));
        cell.m_o += dm_o;
        let h_o = OIL_FORMATION_ENTHALPY_298K_J_KG
            + CP_OIL_J_KG_K * (t_ambient_k - JANAF_REFERENCE_TEMPERATURE_K);
        cell.total_enthalpy_j += dm_o * h_o;
        (dm_o, dm_o * h_o)
    }

    fn step_local_evaporation(
        &self,
        cells: &mut [PorousCellState],
        dt_s: f64,
        do_water: bool,
    ) {
        let k_evap = if do_water {
            self.material.capillary.evaporation_rate_coeff_per_s
        } else {
            0.0
        };
        let k_etoh = self.material.capillary.ethanol_evap_rate_coeff_per_s;
        if k_evap <= 0.0 && k_etoh <= 0.0 {
            return;
        }
        let rho_s = self.material.solid_density_kg_m3;
        for cell in cells.iter_mut() {
            let phi = cell.porosity(rho_s);
            let (_, _, _, s_g) = cell.saturations(rho_s);
            let v_gas = (phi * s_g * cell.volume_m3).max(1.0e-18);
            let rt = UNIVERSAL_GAS_CONSTANT_J_MOL_K * cell.temperature_k;

            // Water non-equilibrium evaporation/condensation (H_i strictly unchanged!).
            if k_evap > 0.0 {
                let (_, p_v, _, _) = cell.gas_pressures_pa(rho_s);
                let aw = self.cell_water_activity(cell);
                let p_v_eq = aw * saturation_vapor_pressure_water_pa(cell.temperature_k);
                let factor =
                    (dt_s * k_evap * v_gas * MOLAR_MASS_H2O_KG_MOL / rt) / (1.0 + dt_s * k_evap);
                let raw_dm = factor * (p_v_eq - p_v);
                // Cap single-step vaporization so vapor pressure stays realistic and m_w/m_v >= 0.
                let dm = raw_dm.clamp(-cell.m_v, 0.5 * cell.m_w);
                cell.m_w -= dm;
                cell.m_v += dm;
            }

            // Ethanol non-equilibrium evaporation/condensation (Round-2 Physics #6).
            if k_etoh > 0.0 && (cell.m_etoh_l > 0.0 || cell.m_etoh_v > 0.0) {
                let (_, _, _, p_etoh) = cell.gas_pressures_pa(rho_s);
                let n_w = cell.m_w / MOLAR_MASS_H2O_KG_MOL;
                let n_e = cell.m_etoh_l / MOLAR_MASS_ETOH_KG_MOL;
                let x_e = if n_w + n_e > 1.0e-15 {
                    n_e / (n_w + n_e)
                } else {
                    0.0
                };
                // Dilute aqueous ethanol activity coefficient gamma_EtOH ~ 3.5 (Raoult/NRTL limit).
                let p_e_eq =
                    (3.5 * x_e).min(1.0) * saturation_vapor_pressure_ethanol_pa(cell.temperature_k);
                let factor =
                    (dt_s * k_etoh * v_gas * MOLAR_MASS_ETOH_KG_MOL / rt) / (1.0 + dt_s * k_etoh);
                let raw_dm = factor * (p_e_eq - p_etoh);
                let dm = raw_dm.clamp(-cell.m_etoh_v, 0.5 * cell.m_etoh_l);
                cell.m_etoh_l -= dm;
                cell.m_etoh_v += dm;
            }
        }
    }

    /// Whether the step is in the boiling regime: some wet cell is hotter than its water's
    /// boiling point at the lowest gas pressure in the body or at an open face, so its vapour can
    /// boil off as fast as the pore gas carries it away. The gas pressure field is then solved
    /// implicitly with the boiling ([`Self::step_implicit_gas_and_boiling`]); below it explicit
    /// Darcy flow and face venting move the pore gas.
    fn boiling_regime(&self, cells: &[PorousCellState], bc: BoundaryCondition1d) -> bool {
        let rho_s = self.material.solid_density_kg_m3;
        let mut p_low = cells
            .iter()
            .map(|c| c.gas_pressures_pa(rho_s).0)
            .fold(f64::INFINITY, f64::min);
        for mode in [bc.inner, bc.outer] {
            if let FaceFluxMode::Convective { p_ambient_pa, .. } = mode
                && face_open_to_gas(mode)
            {
                p_low = p_low.min(p_ambient_pa);
            }
        }
        cells.iter().any(|c| {
            c.m_w > 0.0 && c.temperature_k > boiling_point_k(p_low, self.cell_water_activity(c)).0
        })
    }

    /// The boiling regime's gas step: the pore gas pressure field solved implicitly, with water
    /// boiling wherever its equilibrium vapour pressure exceeds the end-of-step gas pressure.
    ///
    /// A wet cell boils when `a_w p_sat(T)` exceeds its gas pressure: within the step the heat
    /// above the boiling point `T_b(p)` (where `a_w p_sat(T_b) = p`) at the end-of-step pressure
    /// becomes vapour, and the pore gas flows by Darcy's law to lower pressure and out of open
    /// faces. Venting lowers the pressure and so the boiling point, boiling raises them, and the
    /// end-of-step pressures `p` solve, cell by cell,
    ///
    /// `c_i (p_i - p0_i) / dt + sum_j tau_ij (p_i - p_j) + tau_face,i (p_i - p_amb)+ = G_i(p_i)`,
    ///
    /// with `c_i = m_gas,i / p0_i` the pore gas's capacitance [kg/Pa], `tau` the Darcy gas
    /// transmissibilities [kg/(s Pa)] between cells and out of the open faces, and
    /// `G_i = C_i max(0, T_i - T_b(p_i)) / (h_fg dt)` [kg/s]. `G` falls as `p` rises, so the
    /// Jacobian is a tridiagonal M-matrix; Newton, damped on the residual, converges, and
    /// `p >= 0` keeps every cell's gas. Explicit gas transport cannot do this: a wet cell can
    /// boil off no more than its own pore gas volume of vapour per step and its gas can move only
    /// a fraction of what equalises two cells, a few thousandths of the steam a frying or
    /// roasting front raises, and wet tissue climbed the saturation curve to 150-160 C at 5-6 bar
    /// where real food holds near 100 C.
    ///
    /// Returns the mass and enthalpy that left through open faces (negative).
    #[allow(clippy::too_many_lines)]
    fn step_implicit_gas_and_boiling(
        &self,
        cells: &mut [PorousCellState],
        dt_s: f64,
        bc: BoundaryCondition1d,
        scratch: &mut PorousScratch1d,
    ) -> Result<(f64, f64), PorousError> {
        let n = cells.len();
        let k_perm = self.material.capillary.intrinsic_permeability_m2;
        if n == 0 || k_perm <= 0.0 {
            return Ok((0.0, 0.0));
        }
        self.sample_cell_transport_into(cells, &mut scratch.snaps);
        scratch.boil.clear();
        for (cell, s) in cells.iter().zip(&scratch.snaps) {
            let a_w = self.cell_water_activity(cell);
            let t_k = cell.temperature_k;
            let (t_b, _) = boiling_point_k(s.p_g, a_w);
            let h_fg = (self.vapor_enthalpy_janaf_j_kg(t_b)
                - self.water_enthalpy_janaf_j_kg(t_b))
            .max(1.0e6);
            scratch.boil.push((
                self.cell_heat_capacity_j_k(cell, t_k) / h_fg,
                a_w,
                t_k,
                0.85 * cell.m_w,
            ));
        }
        scratch.tau.clear();
        for i in 0..n - 1 {
            let (sl, sr) = (scratch.snaps[i], scratch.snaps[i + 1]);
            let dist = (scratch.centers[i + 1] - scratch.centers[i]).max(1.0e-12);
            scratch.tau.push(
                self.geometry.face_area_m2(scratch.faces[i + 1])
                    * 0.5
                    * (sl.rho_g + sr.rho_g)
                    * (0.5 * (sl.k_rg + sr.k_rg) * k_perm / MU_GAS_REF_PA_S)
                    / dist,
            );
        }
        scratch.tau_face.resize(n, 0.0);
        scratch.tau_face.fill(0.0);
        scratch.p_out.resize(n, f64::INFINITY);
        scratch.p_out.fill(f64::INFINITY);
        for (idx, mode, face_r) in [
            (0, bc.inner, scratch.faces[0]),
            (n - 1, bc.outer, scratch.faces[n]),
        ] {
            let area = self.geometry.face_area_m2(face_r);
            if let FaceFluxMode::Convective { p_ambient_pa, .. } = mode
                && face_open_to_gas(mode)
                && area > 0.0
            {
                scratch.tau_face[idx] +=
                    scratch.snaps[idx].rho_g * self.face_gas_conductance_m3_pa_s(&cells[idx], area);
                scratch.p_out[idx] = scratch.p_out[idx].min(p_ambient_pa);
            }
        }
        scratch.p0.clear();
        scratch.c_gas.clear();
        for s in &scratch.snaps {
            let p0_i = s.p_g.max(1.0);
            scratch.p0.push(p0_i);
            scratch.c_gas.push(s.m_gas / p0_i);
        }
        scratch.p_boil.clear();
        scratch.p_boil.extend_from_slice(&scratch.p0);
        scratch.f_boil.resize(n, 0.0);
        scratch.b.resize(n, 1.0);
        scratch.b.fill(1.0);
        scratch.a.resize(n, 0.0);
        scratch.a.fill(0.0);
        scratch.c.resize(n, 0.0);
        scratch.c.fill(0.0);
        scratch.rhs.resize(n, 0.0);
        scratch.rhs.fill(0.0);
        scratch.trial_boil.resize(n, 0.0);
        scratch.f_trial_boil.resize(n, 0.0);

        let boil = &scratch.boil;
        let tau = &scratch.tau;
        let tau_face = &scratch.tau_face;
        let p_out = &scratch.p_out;
        let p0 = &scratch.p0;
        let c_gas = &scratch.c_gas;
        let rate = |i: usize, p: f64| -> (f64, f64) {
            let (c_over_l, a_w, t_k, most) = boil[i];
            let (t_b, dtb_dp) = boiling_point_k(p, a_w);
            let boiled = c_over_l * (t_k - t_b);
            if boiled <= 0.0 || most <= 0.0 {
                (0.0, 0.0)
            } else if boiled >= most {
                (most / dt_s, 0.0)
            } else {
                (boiled / dt_s, -c_over_l * dtb_dp / dt_s)
            }
        };
        let vent = |i: usize, p: f64| tau_face[i] * (p - p_out[i]).max(0.0);
        let residual = |p: &[f64], f: &mut [f64]| {
            for i in 0..n {
                let mut v = c_gas[i] * (p[i] - p0[i]) / dt_s + vent(i, p[i]) - rate(i, p[i]).0;
                if i > 0 {
                    v += tau[i - 1] * (p[i] - p[i - 1]);
                }
                if i + 1 < n {
                    v += tau[i] * (p[i] - p[i + 1]);
                }
                f[i] = v;
            }
            f.iter().fold(0.0_f64, |m, v| m.max(v.abs()))
        };

        let mut norm = residual(&scratch.p_boil, &mut scratch.f_boil);
        for _ in 0..60 {
            for i in 0..n {
                let mut diag = c_gas[i] / dt_s - rate(i, scratch.p_boil[i]).1;
                if scratch.p_boil[i] > p_out[i] {
                    diag += tau_face[i];
                }
                let lo = if i > 0 { tau[i - 1] } else { 0.0 };
                let hi = if i + 1 < n { tau[i] } else { 0.0 };
                let diag = (diag + lo + hi).max(f64::MIN_POSITIVE);
                scratch.a[i] = -lo / diag;
                scratch.c[i] = -hi / diag;
                scratch.rhs[i] = -scratch.f_boil[i] / diag;
            }
            solve_tridiagonal_into(
                &scratch.a,
                &scratch.b,
                &scratch.c,
                &scratch.rhs,
                &mut scratch.tri_c,
                &mut scratch.tri_d,
                &mut scratch.tri_x,
            )?;
            let mut lambda = 1.0;
            let trial_norm = loop {
                for ((t, pi), s) in scratch
                    .trial_boil
                    .iter_mut()
                    .zip(&scratch.p_boil)
                    .zip(&scratch.tri_x)
                {
                    *t = (pi + lambda * s).max(0.0);
                }
                let tn = residual(&scratch.trial_boil, &mut scratch.f_trial_boil);
                if tn <= norm || lambda < 1.0e-3 {
                    break tn;
                }
                lambda *= 0.5;
            };
            let moved = scratch
                .p_boil
                .iter()
                .zip(&scratch.trial_boil)
                .fold(0.0_f64, |m, (x, y)| m.max((y - x).abs() / (x + y + 1.0)));
            scratch.p_boil.copy_from_slice(&scratch.trial_boil);
            scratch.f_boil.copy_from_slice(&scratch.f_trial_boil);
            norm = trial_norm;
            if moved <= 1.0e-12 || norm <= 0.0 {
                break;
            }
        }

        for i in 0..n {
            let cell = &mut cells[i];
            let boiled = (rate(i, scratch.p_boil[i]).0 * dt_s).min(cell.m_w);
            cell.m_w -= boiled;
            cell.m_v += boiled;
        }
        scratch.flow_boil.clear();
        for i in 0..n - 1 {
            scratch
                .flow_boil
                .push(tau[i] * (scratch.p_boil[i] - scratch.p_boil[i + 1]) * dt_s);
        }
        scratch.order_boil.clear();
        scratch.order_boil.extend(0..n);
        let p_ref = &scratch.p_boil;
        scratch
            .order_boil
            .sort_by(|&x, &y| p_ref[y].total_cmp(&p_ref[x]).then(x.cmp(&y)));
        let (mut out_m, mut out_h) = (0.0, 0.0);
        for &i in &scratch.order_boil {
            let to_lo = if i > 0 {
                (-scratch.flow_boil[i - 1]).max(0.0)
            } else {
                0.0
            };
            let to_hi = if i + 1 < n {
                scratch.flow_boil[i].max(0.0)
            } else {
                0.0
            };
            let to_face = vent(i, scratch.p_boil[i]) * dt_s;
            let total = to_lo + to_hi + to_face;
            let src = cells[i];
            let held = src.m_v + src.m_a + src.m_co2 + src.m_etoh_v;
            if total <= 0.0 || held <= 0.0 {
                continue;
            }
            let scale = (0.95 * held / total).min(1.0) / held;
            let dt_ref = src.temperature_k - JANAF_REFERENCE_TEMPERATURE_K;
            let h_v = self.vapor_enthalpy_janaf_j_kg(src.temperature_k);
            let h_a = CP_DRY_AIR_J_KG_K * dt_ref;
            let h_c = CO2_GAS_FORMATION_ENTHALPY_298K_J_KG + CP_CO2_J_KG_K * dt_ref;
            let h_e = ETOH_VAPOR_FORMATION_ENTHALPY_298K_J_KG + CP_ETOH_VAP_J_KG_K * dt_ref;
            for (target, q) in [
                (i.checked_sub(1), to_lo),
                (Some(i + 1), to_hi),
                (None, to_face),
            ] {
                if q <= 0.0 {
                    continue;
                }
                let f = q * scale;
                let (dv, da, dc, de) = (f * src.m_v, f * src.m_a, f * src.m_co2, f * src.m_etoh_v);
                let dh = dv * h_v + da * h_a + dc * h_c + de * h_e;
                let from = &mut cells[i];
                from.m_v = (from.m_v - dv).max(0.0);
                from.m_a = (from.m_a - da).max(0.0);
                from.m_co2 = (from.m_co2 - dc).max(0.0);
                from.m_etoh_v = (from.m_etoh_v - de).max(0.0);
                from.total_enthalpy_j -= dh;
                if let Some(j) = target.filter(|&j| j < n) {
                    let to = &mut cells[j];
                    to.m_v += dv;
                    to.m_a += da;
                    to.m_co2 += dc;
                    to.m_etoh_v += de;
                    to.total_enthalpy_j += dh;
                } else {
                    out_m -= dv + da + dc + de;
                    out_h -= dh;
                }
            }
        }
        for cell in cells.iter_mut() {
            let (t_k, m_w, m_ice) = self.invert_enthalpy_to_temperature(
                cell,
                cell.total_enthalpy_j,
                cell.temperature_k,
            )?;
            cell.temperature_k = t_k;
            cell.m_w = m_w;
            cell.m_ice = m_ice;
        }
        Ok((out_m, out_h))
    }

    fn step_implicit_conduction(
        &self,
        cells: &mut [PorousCellState],
        dt_s: f64,
        bc: BoundaryCondition1d,
        scratch: &mut PorousScratch1d,
        cx: &Cx<'_>,
    ) -> Result<ThermalSolveOut, PorousError> {
        let n = cells.len();
        scratch.vols.clear();
        scratch.h_base.clear();
        scratch.h_base_rel.clear();
        scratch.k_old.clear();
        scratch.t_cur.clear();
        let use_rel_datum = self.material.constant_thermal_override.is_some();
        for (i, c) in cells.iter().enumerate() {
            scratch.vols.push(c.volume_m3);
            scratch.h_base.push(c.total_enthalpy_j);
            if use_rel_datum {
                scratch
                    .h_base_rel
                    .push(c.total_enthalpy_j - self.cell_constant_enthalpy_datum_j(c));
            }
            scratch
                .k_old
                .push(self.cell_thermal_conductivity_w_m_k(c, scratch.old_temps[i]));
            scratch.t_cur.push(c.temperature_k);
        }
        self.geometry
            .face_coords_from_volumes_into(&scratch.vols, &mut scratch.faces);
        scratch.centers.clear();
        for i in 0..n {
            scratch.centers.push(
                self.geometry
                    .node_coord_m(scratch.faces[i], scratch.faces[i + 1]),
            );
        }

        self.interior_conductances_into(
            &scratch.faces,
            &scratch.centers,
            &scratch.k_old,
            &mut scratch.g_int_old,
        );
        let b_lo_old = thermal_face_bc(
            bc.inner,
            self.geometry.face_area_m2(scratch.faces[0]),
            (scratch.centers[0] - scratch.faces[0]).max(1.0e-12),
            scratch.k_old[0],
        );
        let b_hi_old = thermal_face_bc(
            bc.outer,
            self.geometry.face_area_m2(scratch.faces[n]),
            (scratch.faces[n] - scratch.centers[n - 1]).max(1.0e-12),
            scratch.k_old[n - 1],
        );
        assemble_conduction_power_into(
            &scratch.old_temps,
            &scratch.g_int_old,
            b_lo_old,
            b_hi_old,
            &mut scratch.q_explicit,
        );

        let mut iters = 0_usize;
        let h_scale = if use_rel_datum {
            scratch
                .h_base_rel
                .iter()
                .map(|v| v.abs())
                .fold(1.0_f64, f64::max)
                .max(1.0)
        } else {
            scratch
                .h_base
                .iter()
                .map(|v| v.abs())
                .fold(1.0_f64, f64::max)
                .max(1.0)
        };
        let tol = self.step_config.thermal_rel_tol * h_scale;
        let roundoff_floor = 256.0 * f64::EPSILON * h_scale;
        let initial_tol = if use_rel_datum {
            tol.min(16.0 * f64::EPSILON * h_scale)
        } else {
            tol
        };
        let step_tol = if use_rel_datum { 1.0e-13 } else { 1.0e-12 };

        scratch.a.resize(n, 0.0);
        scratch.a.fill(0.0);
        scratch.b.resize(n, 0.0);
        scratch.b.fill(0.0);
        scratch.c.resize(n, 0.0);
        scratch.c.fill(0.0);
        scratch.rhs.resize(n, 0.0);
        scratch.rhs.fill(0.0);
        scratch.t_trial.resize(n, 0.0);

        let (mut b_lo, mut b_hi, mut residual_norm, mut res_l2) =
            self.evaluate_conduction_residual(cells, bc, dt_s, false, true, scratch);

        if residual_norm > initial_tol {
            for iter in 0..self.step_config.max_newton_iters {
                cx.checkpoint()?;
                iters = iter + 1;
                let (next_b_lo, next_b_hi, next_linf, next_l2, max_delta, backtracked) = self
                    .conduction_newton_iteration(
                        cells,
                        bc,
                        dt_s,
                        tol,
                        roundoff_floor,
                        b_lo,
                        b_hi,
                        res_l2,
                        scratch,
                    )?;
                b_lo = next_b_lo;
                b_hi = next_b_hi;
                residual_norm = next_linf;
                res_l2 = next_l2;
                if residual_norm <= tol || (!backtracked && max_delta <= step_tol) {
                    break;
                }
            }
        }

        // Final exact conservative enthalpy projection so internal conductive fluxes
        // telescope identically to < 1e-13! `scratch.k_cur`, `scratch.g_int_cur`,
        // `scratch.q_cur`, `b_lo`, and `b_hi` are already evaluated at the final `scratch.t_cur`.
        self.project_conduction_solution(
            cells,
            b_lo_old,
            b_hi_old,
            b_lo,
            b_hi,
            bc,
            dt_s,
            residual_norm,
            iters,
            scratch,
        )
    }

    fn evaluate_conduction_residual(
        &self,
        cells: &[PorousCellState],
        bc: BoundaryCondition1d,
        dt_s: f64,
        use_trial: bool,
        write_rhs: bool,
        scratch: &mut PorousScratch1d,
    ) -> (LinearThermalFaceBc, LinearThermalFaceBc, f64, f64) {
        let n = cells.len();
        let theta = self.step_config.theta;
        scratch.k_cur.clear();
        for i in 0..n {
            let t_i = if use_trial {
                scratch.t_trial[i]
            } else {
                scratch.t_cur[i]
            };
            scratch
                .k_cur
                .push(self.cell_thermal_conductivity_w_m_k(&cells[i], t_i));
        }
        self.interior_conductances_into(
            &scratch.faces,
            &scratch.centers,
            &scratch.k_cur,
            &mut scratch.g_int_cur,
        );
        let b_lo = thermal_face_bc(
            bc.inner,
            self.geometry.face_area_m2(scratch.faces[0]),
            (scratch.centers[0] - scratch.faces[0]).max(1.0e-12),
            scratch.k_cur[0],
        );
        let b_hi = thermal_face_bc(
            bc.outer,
            self.geometry.face_area_m2(scratch.faces[n]),
            (scratch.faces[n] - scratch.centers[n - 1]).max(1.0e-12),
            scratch.k_cur[n - 1],
        );
        assemble_conduction_power_into(
            if use_trial {
                &scratch.t_trial
            } else {
                &scratch.t_cur
            },
            &scratch.g_int_cur,
            b_lo,
            b_hi,
            &mut scratch.q_cur,
        );

        let mut linf = 0.0_f64;
        let mut l2_sq = 0.0_f64;
        for i in 0..n {
            let t_i = if use_trial {
                scratch.t_trial[i]
            } else {
                scratch.t_cur[i]
            };
            let dh_i = if let Some(ov) = self.material.constant_thermal_override {
                self.cell_enthalpy_above_datum_j(&cells[i], t_i, ov) - scratch.h_base_rel[i]
            } else {
                self.cell_enthalpy_j(&cells[i], t_i) - scratch.h_base[i]
            };
            let net_power =
                theta * scratch.q_cur[i] + (1.0 - theta) * scratch.q_explicit[i] + scratch.q_vol[i];
            let res_i = dh_i - dt_s * net_power;
            if write_rhs {
                scratch.rhs[i] = -res_i;
            }
            linf = linf.max(res_i.abs());
            l2_sq += res_i * res_i;
        }
        (b_lo, b_hi, linf, l2_sq.sqrt())
    }

    #[allow(clippy::too_many_arguments)]
    fn assemble_conduction_jacobian_into(
        &self,
        cells: &[PorousCellState],
        temps: &[f64],
        faces: &[f64],
        centers: &[f64],
        k_cur: &[f64],
        g_int_cur: &[f64],
        b_lo: LinearThermalFaceBc,
        b_hi: LinearThermalFaceBc,
        dt_s: f64,
        include_dk_dt: bool,
        a: &mut [f64],
        b: &mut [f64],
        c: &mut [f64],
    ) {
        let n = cells.len();
        let theta = self.step_config.theta;
        for i in 0..n {
            a[i] = 0.0;
            b[i] = self.cell_heat_capacity_j_k(&cells[i], temps[i]);
            c[i] = 0.0;
        }
        b[0] += dt_s * theta * b_lo.conductance_w_k;
        b[n - 1] += dt_s * theta * b_hi.conductance_w_k;

        let use_dk = include_dk_dt && self.material.constant_thermal_override.is_some();
        for i in 0..n.saturating_sub(1) {
            let g_i = g_int_cur[i];
            let mut dq_dti = -g_i;
            let mut dq_dtj = g_i;
            if use_dk {
                let d_l = (faces[i + 1] - centers[i]).max(1.0e-12);
                let d_r = (centers[i + 1] - faces[i + 1]).max(1.0e-12);
                let k_l = k_cur[i];
                let k_r = k_cur[i + 1];
                let r_th = (d_l / k_l + d_r / k_r).max(1.0e-18);
                let (_, dk_l) = self.cell_conductivity_and_deriv(&cells[i], temps[i]);
                let (_, dk_r) = self.cell_conductivity_and_deriv(&cells[i + 1], temps[i + 1]);
                let delta_t = temps[i + 1] - temps[i];
                let factor = g_i / r_th;
                if dk_l != 0.0 {
                    let dg_di = factor * (d_l / (k_l * k_l)) * dk_l;
                    dq_dti += dg_di * delta_t;
                }
                if dk_r != 0.0 {
                    let dg_dj = factor * (d_r / (k_r * k_r)) * dk_r;
                    dq_dtj += dg_dj * delta_t;
                }
            }
            let scale = dt_s * theta;
            b[i] -= scale * dq_dti;
            c[i] -= scale * dq_dtj;
            a[i + 1] += scale * dq_dti;
            b[i + 1] += scale * dq_dtj;
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn conduction_newton_iteration(
        &self,
        cells: &[PorousCellState],
        bc: BoundaryCondition1d,
        dt_s: f64,
        tol: f64,
        roundoff_floor: f64,
        b_lo: LinearThermalFaceBc,
        b_hi: LinearThermalFaceBc,
        res_l2: f64,
        scratch: &mut PorousScratch1d,
    ) -> Result<(LinearThermalFaceBc, LinearThermalFaceBc, f64, f64, f64, bool), PorousError> {
        let n = cells.len();
        let use_dk = self.material.constant_thermal_override.is_some();

        self.assemble_conduction_jacobian_into(
            cells,
            &scratch.t_cur,
            &scratch.faces,
            &scratch.centers,
            &scratch.k_cur,
            &scratch.g_int_cur,
            b_lo,
            b_hi,
            dt_s,
            use_dk,
            &mut scratch.a,
            &mut scratch.b,
            &mut scratch.c,
        );

        let mut used_dk = use_dk;
        if used_dk {
            let strictly_diag_dom = (0..n)
                .all(|i| scratch.b[i] > scratch.a[i].abs() + scratch.c[i].abs());
            if !strictly_diag_dom {
                used_dk = false;
                self.assemble_conduction_jacobian_into(
                    cells,
                    &scratch.t_cur,
                    &scratch.faces,
                    &scratch.centers,
                    &scratch.k_cur,
                    &scratch.g_int_cur,
                    b_lo,
                    b_hi,
                    dt_s,
                    false,
                    &mut scratch.a,
                    &mut scratch.b,
                    &mut scratch.c,
                );
            }
        }

        let solved = solve_tridiagonal_into(
            &scratch.a,
            &scratch.b,
            &scratch.c,
            &scratch.rhs,
            &mut scratch.tri_c,
            &mut scratch.tri_d,
            &mut scratch.tri_x,
        );
        if solved.is_err() && used_dk {
            used_dk = false;
            self.assemble_conduction_jacobian_into(
                cells,
                &scratch.t_cur,
                &scratch.faces,
                &scratch.centers,
                &scratch.k_cur,
                &scratch.g_int_cur,
                b_lo,
                b_hi,
                dt_s,
                false,
                &mut scratch.a,
                &mut scratch.b,
                &mut scratch.c,
            );
            solve_tridiagonal_into(
                &scratch.a,
                &scratch.b,
                &scratch.c,
                &scratch.rhs,
                &mut scratch.tri_c,
                &mut scratch.tri_d,
                &mut scratch.tri_x,
            )?;
        } else {
            solved?;
        }
        let max_delta = scratch
            .tri_x
            .iter()
            .map(|v| v.abs())
            .fold(0.0_f64, f64::max);
        let alpha_full = if max_delta > 80.0 {
            80.0 / max_delta
        } else {
            1.0
        };

        // Evaluate the full Newton step first and carry its residual straight
        // into the next iteration (one residual evaluation per normal step).
        // Only backtrack when a step genuinely overshoots above roundoff
        // (e.g. jumping across a narrow phase-change mushy zone).
        for i in 0..n {
            scratch.t_trial[i] =
                (scratch.t_cur[i] + alpha_full * scratch.tri_x[i]).clamp(120.0, 2_000.0);
        }
        let (t_b_lo, t_b_hi, trial_linf, trial_l2) =
            self.evaluate_conduction_residual(cells, bc, dt_s, true, true, scratch);
        if trial_l2 < res_l2 || trial_linf <= tol || res_l2 <= roundoff_floor {
            scratch.t_cur.copy_from_slice(&scratch.t_trial);
            return Ok((t_b_lo, t_b_hi, trial_linf, trial_l2, max_delta, false));
        }

        let mut alpha = 0.5 * alpha_full;
        for _ in 0..24 {
            for i in 0..n {
                scratch.t_trial[i] =
                    (scratch.t_cur[i] + alpha * scratch.tri_x[i]).clamp(120.0, 2_000.0);
            }
            let (c_b_lo, c_b_hi, cand_linf, cand_l2) =
                self.evaluate_conduction_residual(cells, bc, dt_s, true, true, scratch);
            if cand_l2 < res_l2 || cand_linf <= tol {
                scratch.t_cur.copy_from_slice(&scratch.t_trial);
                return Ok((c_b_lo, c_b_hi, cand_linf, cand_l2, max_delta, true));
            }
            alpha *= 0.5;
        }

        // All 24 halvings stayed above `res_l2`: trapped in a non-zero local
        // minimum of `||R||_2` caused by a sharp conductivity jump `k_ice/k_liq`
        // (e.g. low-latent-heat ablation). Re-evaluate the residual at `t_cur`
        // and take one bounded fixed-`k` Picard step to cross the hump cleanly.
        let (base_b_lo, base_b_hi, _, _) =
            self.evaluate_conduction_residual(cells, bc, dt_s, false, true, scratch);
        if used_dk {
            self.assemble_conduction_jacobian_into(
                cells,
                &scratch.t_cur,
                &scratch.faces,
                &scratch.centers,
                &scratch.k_cur,
                &scratch.g_int_cur,
                base_b_lo,
                base_b_hi,
                dt_s,
                false,
                &mut scratch.a,
                &mut scratch.b,
                &mut scratch.c,
            );
            solve_tridiagonal_into(
                &scratch.a,
                &scratch.b,
                &scratch.c,
                &scratch.rhs,
                &mut scratch.tri_c,
                &mut scratch.tri_d,
                &mut scratch.tri_x,
            )?;
        }
        let picard_max = scratch
            .tri_x
            .iter()
            .map(|v| v.abs())
            .fold(0.0_f64, f64::max);
        let escape_alpha = if picard_max > 40.0 {
            40.0 / picard_max
        } else {
            1.0
        };
        for i in 0..n {
            scratch.t_cur[i] =
                (scratch.t_cur[i] + escape_alpha * scratch.tri_x[i]).clamp(120.0, 2_000.0);
        }
        let (f_b_lo, f_b_hi, f_linf, f_l2) =
            self.evaluate_conduction_residual(cells, bc, dt_s, false, true, scratch);
        Ok((f_b_lo, f_b_hi, f_linf, f_l2, picard_max, true))
    }

    #[allow(clippy::too_many_arguments)]
    fn project_conduction_solution(
        &self,
        cells: &mut [PorousCellState],
        b_lo_old: LinearThermalFaceBc,
        b_hi_old: LinearThermalFaceBc,
        b_lo_fin: LinearThermalFaceBc,
        b_hi_fin: LinearThermalFaceBc,
        bc: BoundaryCondition1d,
        dt_s: f64,
        residual: f64,
        iterations: usize,
        scratch: &mut PorousScratch1d,
    ) -> Result<ThermalSolveOut, PorousError> {
        let n = cells.len();
        let theta = self.step_config.theta;

        for i in 0..n {
            let net_p =
                theta * scratch.q_cur[i] + (1.0 - theta) * scratch.q_explicit[i] + scratch.q_vol[i];
            let h_exact = scratch.h_base[i] + dt_s * net_p;
            cells[i].total_enthalpy_j = h_exact;
            let (t_pol, m_w_pol, m_ice_pol) =
                if let Some(ov) = self.material.constant_thermal_override {
                    let h_exact_rel = scratch.h_base_rel[i] + dt_s * net_p;
                    self.invert_enthalpy_above_datum_to_temperature(
                        &cells[i],
                        h_exact_rel,
                        scratch.t_cur[i],
                        ov,
                    )?
                } else {
                    self.invert_enthalpy_to_temperature(&cells[i], h_exact, scratch.t_cur[i])?
                };
            cells[i].temperature_k = t_pol;
            cells[i].m_w = m_w_pol;
            cells[i].m_ice = m_ice_pol;
        }

        let inner_heat_in_j = dt_s
            * (theta * b_lo_fin.power_in(scratch.t_cur[0])
                + (1.0 - theta) * b_lo_old.power_in(scratch.old_temps[0]));
        let outer_heat_in_j = dt_s
            * (theta * b_hi_fin.power_in(scratch.t_cur[n - 1])
                + (1.0 - theta) * b_hi_old.power_in(scratch.old_temps[n - 1]));
        let area_lo = self.geometry.face_area_m2(scratch.faces[0]);
        let area_hi = self.geometry.face_area_m2(scratch.faces[n]);
        let dx_lo = scratch.centers[0] - scratch.faces[0];
        let dx_hi = scratch.faces[n] - scratch.centers[n - 1];
        let t_surf_in = theta
            * reconstruct_face_temp(bc.inner, scratch.t_cur[0], area_lo, dx_lo, scratch.k_cur[0])
            + (1.0 - theta)
                * reconstruct_face_temp(
                    bc.inner,
                    scratch.old_temps[0],
                    area_lo,
                    dx_lo,
                    scratch.k_old[0],
                );
        let t_surf_out = theta
            * reconstruct_face_temp(
                bc.outer,
                scratch.t_cur[n - 1],
                area_hi,
                dx_hi,
                scratch.k_cur[n - 1],
            )
            + (1.0 - theta)
                * reconstruct_face_temp(
                    bc.outer,
                    scratch.old_temps[n - 1],
                    area_hi,
                    dx_hi,
                    scratch.k_old[n - 1],
                );

        Ok(ThermalSolveOut {
            inner_heat_in_j,
            outer_heat_in_j,
            inner_surface_temp_k: t_surf_in,
            outer_surface_temp_k: t_surf_out,
            residual,
            iterations,
        })
    }

    fn interior_conductances_into(
        &self,
        faces: &[f64],
        centers: &[f64],
        k_cells: &[f64],
        g: &mut Vec<f64>,
    ) {
        let n = k_cells.len();
        g.clear();
        g.reserve(n.saturating_sub(1));
        for i in 0..n.saturating_sub(1) {
            let area = self.geometry.face_area_m2(faces[i + 1]);
            let d_l = (faces[i + 1] - centers[i]).max(1.0e-12);
            let d_r = (centers[i + 1] - faces[i + 1]).max(1.0e-12);
            // Exact harmonic thermal resistance across possibly non-uniform ALE cells!
            let r_th = d_l / k_cells[i] + d_r / k_cells[i + 1];
            g.push(area / r_th.max(1.0e-18));
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn build_step_receipt(
        &self,
        next: &PorousState1d,
        old_mass: f64,
        old_enthalpy: f64,
        old_vols: &[f64],
        old_v_gas: &[f64],
        old_p_g: &[f64],
        bdry_mass_in_kg: f64,
        bdry_stream_h_in_j: f64,
        q_vol: &[f64],
        dt_s: f64,
        thermal: ThermalSolveOut,
        ferm_totals: (f64, f64, f64),
        mesh_face_velocities_m_s: Vec<f64>,
    ) -> Result<StepReceipt1d, PorousError> {
        let rho_s = self.material.solid_density_kg_m3;
        let p_atm = self.material.ambient_pressure_pa;
        let mut work_bound_j = 0.0;
        let mut cap_scale_j = 0.0;
        for (i, cell) in next.cells.iter().enumerate() {
            let (p_new, _, _, _) = cell.gas_pressures_pa(rho_s);
            let p_mid = 0.5 * (old_p_g[i] + p_new);
            let new_v_gas = cell.porosity(rho_s) * cell.saturations(rho_s).3 * cell.volume_m3;
            let v_gas_mid = 0.5 * (old_v_gas[i] + new_v_gas);
            let dv = (cell.volume_m3 - old_vols[i]).abs();
            let dp = (p_new - old_p_g[i]).abs();
            work_bound_j += (p_mid - p_atm).abs() * dv + v_gas_mid * dp;
            cap_scale_j += self.cell_heat_capacity_j_k(cell, cell.temperature_k);
        }
        let vol_heat_in_j: f64 = dt_s * q_vol.iter().sum::<f64>();
        let total_e_in_j =
            thermal.inner_heat_in_j + thermal.outer_heat_in_j + bdry_stream_h_in_j + vol_heat_in_j;
        let dh_step = next.total_enthalpy_j() - old_enthalpy;
        let energy_scale = dh_step.abs().max(cap_scale_j).max(1.0);
        let work_ratio = work_bound_j / energy_scale;
        let EnthalpyGaugeContract::IsobaricEnthalpyS {
            max_work_ratio,
            enforce_strict,
        } = self.material.enthalpy_gauge;
        let within_bound = work_ratio <= max_work_ratio;
        if enforce_strict && !within_bound {
            return Err(PorousError::IsobaricGaugeExceeded {
                work_bound_j,
                work_ratio,
                max_ratio: max_work_ratio,
            });
        }
        let new_mass = next.total_mass_kg();
        let mass_defect =
            ((new_mass - old_mass) - bdry_mass_in_kg).abs() / old_mass.max(new_mass).max(1.0);
        let h_defect = (dh_step - total_e_in_j).abs()
            / old_enthalpy
                .abs()
                .max(next.total_enthalpy_j().abs())
                .max(total_e_in_j.abs())
                .max(1.0);

        Ok(StepReceipt1d {
            inner_heat_in_j: thermal.inner_heat_in_j,
            outer_heat_in_j: thermal.outer_heat_in_j,
            boundary_stream_enthalpy_in_j: bdry_stream_h_in_j,
            volumetric_heat_in_j: vol_heat_in_j,
            boundary_mass_in_kg: bdry_mass_in_kg,
            inner_surface_temp_k: thermal.inner_surface_temp_k,
            outer_surface_temp_k: thermal.outer_surface_temp_k,
            total_sugar_consumed_kg: ferm_totals.0,
            total_etoh_produced_kg: ferm_totals.1,
            total_co2_produced_kg: ferm_totals.2,
            mesh_face_velocities_m_s,
            thermal_residual: thermal.residual,
            thermal_iterations: thermal.iterations,
            isobaric_work_bound_j: work_bound_j,
            isobaric_work_ratio: work_ratio,
            isobaric_gauge_within_bound: within_bound,
            mass_conservation_defect: mass_defect,
            enthalpy_conservation_defect: h_defect,
        })
    }

    /// Measure desiccated crust thickness [mm] counting contiguous outer cells
    /// whose dry-basis moisture dropped below `crust_moisture_threshold`, or that
    /// passed `373.15 K` and lost half their first water. Heat alone does not make
    /// crust: the wet crumb of a baked loaf sits at the boiling point too.
    #[must_use]
    pub fn crust_thickness_mm(&self, state: &PorousState1d) -> f64 {
        let n = state.cells.len();
        let mut crust_start = n;
        while crust_start > 0 {
            let c = &state.cells[crust_start - 1];
            if c.dry_basis_water() <= self.material.crust_moisture_threshold
                || (c.temperature_k >= 373.15 && self.share_of_water_lost(c) >= 0.5)
            {
                crust_start -= 1;
            } else {
                break;
            }
        }
        if crust_start == n {
            return 0.0;
        }
        let mut r = 0.0;
        let mut r_start = 0.0;
        for (i, c) in state.cells.iter().enumerate() {
            if i == crust_start {
                r_start = r;
            }
            r = self.geometry.next_face_coord_m(r, c.volume_m3);
        }
        1_000.0 * (r - r_start)
    }

    /// Evaluate the outer crust Gordon-Taylor crispness margin `T_g(w_w) - T_crust` [K].
    pub fn outer_crust_crispness_margin_k(
        &self,
        state: &PorousState1d,
    ) -> Result<f64, PorousError> {
        let Some(outer) = state.cells.last() else {
            return Err(PorousError::InvalidConfig {
                parameter: "state.cells",
                reason: "state must contain at least one cell",
            });
        };
        crust_crispness_margin_k(
            &self.material.kinetics.gordon_taylor,
            outer.dry_basis_water(),
            outer.temperature_k,
        )
    }
    /// Record the converged pure-thermal step state inside `scratch.tangent_cache`
    /// so subsequent `PortTangent::jvp` / `vjp` calls at the same `(old, dt_s, inputs)`
    /// reuse the solved temperature profile with zero extra nonlinear solves.
    pub(crate) fn record_thermal_tangent_cache(
        &self,
        old_cells: &[PorousCellState],
        old_aux_gas: [f64; 6],
        dt_s: f64,
        inputs: &[f64],
        q_inner: f64,
        q_outer: f64,
        new_cells: &[PorousCellState],
        scratch: &mut PorousScratch1d,
    ) {
        let cache = &mut scratch.tangent_cache;
        cache.valid = true;
        cache.jac_ready = false;
        cache.dt_s_bits = dt_s.to_bits();
        cache.old_aux_gas_bits = old_aux_gas.map(f64::to_bits);
        cache.inputs_bits.clear();
        cache.inputs_bits.extend(inputs.iter().map(|v| v.to_bits()));
        cache.old_cells.clone_from_slice_or_resize(old_cells);
        cache.q_inner = q_inner;
        cache.q_outer = q_outer;
        cache.faces.clone_from(&scratch.faces);
        cache.centers.clone_from(&scratch.centers);
        cache.k_old.clone_from(&scratch.k_old);
        cache.t_old.clone_from(&scratch.old_temps);
        cache.t_cur.clone_from(&scratch.t_cur);
        cache.k_cur.clone_from(&scratch.k_cur);
        cache.g_int_cur.clone_from(&scratch.g_int_cur);
        cache.new_cells.clone_from_slice_or_resize(new_cells);
    }

    /// Ensure `scratch.tangent_cache` holds the exact tridiagonal Jacobian and
    /// linearized output sensitivities for the cached converged thermal state.
    pub(crate) fn prepare_thermal_tangent_jacobian(
        &self,
        include_inner_heat: bool,
        scratch: &mut PorousScratch1d,
    ) -> Result<(), PorousError> {
        let cache = &mut scratch.tangent_cache;
        if cache.jac_ready {
            return Ok(());
        }
        let Some(ov) = self.material.constant_thermal_override else {
            return Err(PorousError::InvalidConfig {
                parameter: "PortTangent",
                reason: "exact thermal tangent requires constant_thermal_override",
            });
        };
        let n = cache.new_cells.len();
        let dt_s = f64::from_bits(cache.dt_s_bits);
        let theta = self.step_config.theta;
        cache.jac_a.resize(n, 0.0);
        cache.jac_b.resize(n, 0.0);
        cache.jac_c.resize(n, 0.0);
        let zero_bc = LinearThermalFaceBc {
            conductance_w_k: 0.0,
            t_ref_k: 300.0,
            fixed_power_w: 0.0,
        };
        self.assemble_conduction_jacobian_into(
            &cache.new_cells,
            &cache.t_cur,
            &cache.faces,
            &cache.centers,
            &cache.k_cur,
            &cache.g_int_cur,
            zero_bc,
            zero_bc,
            dt_s,
            true,
            &mut cache.jac_a,
            &mut cache.jac_b,
            &mut cache.jac_c,
        );

        let area_lo = self.geometry.face_area_m2(cache.faces[0]);
        let dx_lo = cache.centers[0] - cache.faces[0];
        let (k_lo, dk_lo) = self.cell_conductivity_and_deriv(&cache.new_cells[0], cache.t_cur[0]);
        let (c_in_t, c_in_q) = if include_inner_heat {
            prescribed_heat_face_temp_derivs(
                theta,
                cache.t_cur[0],
                cache.t_old[0],
                cache.q_inner,
                area_lo,
                dx_lo,
                k_lo,
                dk_lo,
                cache.k_old[0],
            )
        } else {
            (0.0, 0.0)
        };
        let area_hi = self.geometry.face_area_m2(cache.faces[n]);
        let dx_hi = cache.faces[n] - cache.centers[n - 1];
        let (k_hi, dk_hi) =
            self.cell_conductivity_and_deriv(&cache.new_cells[n - 1], cache.t_cur[n - 1]);
        let (c_out_t, c_out_q) = prescribed_heat_face_temp_derivs(
            theta,
            cache.t_cur[n - 1],
            cache.t_old[n - 1],
            cache.q_outer,
            area_hi,
            dx_hi,
            k_hi,
            dk_hi,
            cache.k_old[n - 1],
        );

        let outer = &cache.new_cells[n - 1];
        let rho_s = self.material.solid_density_kg_m3;
        let (p_g, _, _, _) = outer.gas_pressures_pa(rho_s);
        let phi = outer.porosity(rho_s);
        let v_pore = (phi * outer.volume_m3).max(1.0e-18);
        let v_cond = outer.m_w / RHO_WATER_KG_M3
            + outer.m_etoh_l / RHO_ETOH_LIQ_KG_M3
            + outer.m_ice / RHO_ICE_KG_M3
            + outer.m_o / RHO_OIL_KG_M3;
        let s_cond = v_cond / v_pore;
        let max_cond = 1.0 - GAS_SATURATION_FLOOR;
        let (_, _, _, s_g) = outer.saturations(rho_s);
        let v_gas_raw = phi * s_g * outer.volume_m3;
        let m_h2o_out = outer.m_w + outer.m_ice;
        let (_, df_ice_out) =
            smooth_step_down_and_deriv(outer.temperature_k, ov.t_freeze_k, ov.mushy_delta_t_k);
        let outer_dpg_dt = if s_cond < max_cond && v_gas_raw > 1.0e-18 {
            let dv_gas_dt =
                -m_h2o_out * df_ice_out * (1.0 / RHO_ICE_KG_M3 - 1.0 / RHO_WATER_KG_M3);
            p_g / outer.temperature_k - (p_g / v_gas_raw) * dv_gas_dt
        } else {
            p_g / outer.temperature_k
        };
        let m_gas_tot = (outer.m_v + outer.m_etoh_v + outer.m_co2 + outer.m_a).max(1.0e-18);
        let outer_dhg_dt = (outer.m_v / m_gas_tot) * CP_VAPOR_J_KG_K
            + (outer.m_etoh_v / m_gas_tot) * 1_420.0
            + (outer.m_co2 / m_gas_tot) * 846.0
            + (outer.m_a / m_gas_tot) * 1_006.0;

        let eps = 1.0e-5_f64.min(0.01 * ov.mushy_delta_t_k.max(1.0e-4));
        let mut cell_plus = outer.clone();
        cell_plus.temperature_k = outer.temperature_k + eps;
        let (mw_p, mice_p) = self.split_water_ice(
            m_h2o_out,
            outer.total_dry_solid_kg(),
            cell_plus.temperature_k,
        );
        cell_plus.m_w = mw_p;
        cell_plus.m_ice = mice_p;
        let mut cell_minus = outer.clone();
        cell_minus.temperature_k = (outer.temperature_k - eps).max(1.0);
        let (mw_m, mice_m) = self.split_water_ice(
            m_h2o_out,
            outer.total_dry_solid_kg(),
            cell_minus.temperature_k,
        );
        cell_minus.m_w = mw_m;
        cell_minus.m_ice = mice_m;
        let span = cell_plus.temperature_k - cell_minus.temperature_k;
        let outer_daw_dt =
            (self.cell_water_activity(&cell_plus) - self.cell_water_activity(&cell_minus)) / span;
        let outer_dcrisp_dt = if df_ice_out == 0.0 || outer.total_dry_solid_kg() <= 1.0e-18 {
            -1.0
        } else {
            let gt = &self.material.kinetics.gordon_taylor;
            let x_w = outer.dry_basis_water();
            let denom = 1.0 + gt.k_gt * x_w;
            let dtg_dxw = gt.k_gt * (gt.tg_water_k - gt.tg_solid_k) / (denom * denom);
            let dxw_dt = -(m_h2o_out / outer.total_dry_solid_kg()) * df_ice_out;
            dtg_dxw * dxw_dt - 1.0
        };

        cache.c_in_t = c_in_t;
        cache.c_in_q = c_in_q;
        cache.c_out_t = c_out_t;
        cache.c_out_q = c_out_q;
        cache.outer_dpg_dt = outer_dpg_dt;
        cache.outer_dhg_dt = outer_dhg_dt;
        cache.outer_daw_dt = outer_daw_dt;
        cache.outer_dcrisp_dt = outer_dcrisp_dt;
        cache.jac_ready = true;
        Ok(())
    }

    /// Solve `J * dT = rhs` using the cached exact tridiagonal conduction Jacobian
    /// with partial pivoting (handles indefinite `dk/dT` entries cleanly).
    pub(crate) fn solve_cached_thermal_jacobian(
        scratch: &mut PorousScratch1d,
    ) -> Result<(), PorousError> {
        let cache = &scratch.tangent_cache;
        solve_tridiagonal_pivoted_into(
            &cache.jac_a,
            &cache.jac_b,
            &cache.jac_c,
            &scratch.rhs,
            &mut scratch.a,
            &mut scratch.b,
            &mut scratch.c,
            &mut scratch.tri_c,
            &mut scratch.tri_x,
        )
    }

    /// Solve `J^T * lambda = rhs` using the transpose of the cached tridiagonal Jacobian
    /// with partial pivoting.
    pub(crate) fn solve_cached_thermal_jacobian_transpose(
        scratch: &mut PorousScratch1d,
    ) -> Result<(), PorousError> {
        let cache = &scratch.tangent_cache;
        let n = cache.jac_b.len();
        scratch.tri_d.resize(n, 0.0);
        scratch.t_trial.resize(n, 0.0);
        if n > 0 {
            scratch.tri_d[0] = 0.0;
            scratch.t_trial[n - 1] = 0.0;
        }
        for i in 1..n {
            scratch.tri_d[i] = cache.jac_c[i - 1];
        }
        for i in 0..n.saturating_sub(1) {
            scratch.t_trial[i] = cache.jac_a[i + 1];
        }
        solve_tridiagonal_pivoted_into(
            &scratch.tri_d,
            &cache.jac_b,
            &scratch.t_trial,
            &scratch.rhs,
            &mut scratch.a,
            &mut scratch.b,
            &mut scratch.c,
            &mut scratch.tri_c,
            &mut scratch.tri_x,
        )
    }
}

#[derive(Debug, Default)]
pub(crate) struct ThermalTangentCache {
    pub(crate) valid: bool,
    pub(crate) jac_ready: bool,
    dt_s_bits: u64,
    old_aux_gas_bits: [u64; 6],
    inputs_bits: Vec<u64>,
    old_cells: Vec<PorousCellState>,
    q_inner: f64,
    q_outer: f64,
    faces: Vec<f64>,
    centers: Vec<f64>,
    k_old: Vec<f64>,
    t_old: Vec<f64>,
    t_cur: Vec<f64>,
    k_cur: Vec<f64>,
    g_int_cur: Vec<f64>,
    new_cells: Vec<PorousCellState>,
    jac_a: Vec<f64>,
    jac_b: Vec<f64>,
    jac_c: Vec<f64>,
    pub(crate) c_in_t: f64,
    pub(crate) c_in_q: f64,
    pub(crate) c_out_t: f64,
    pub(crate) c_out_q: f64,
    pub(crate) outer_dpg_dt: f64,
    pub(crate) outer_dhg_dt: f64,
    pub(crate) outer_daw_dt: f64,
    pub(crate) outer_dcrisp_dt: f64,
}

impl ThermalTangentCache {
    pub(crate) fn matches(
        &self,
        old_cells: &[PorousCellState],
        old_aux_gas: [f64; 6],
        dt_s: f64,
        inputs: &[f64],
    ) -> bool {
        self.valid
            && self.dt_s_bits == dt_s.to_bits()
            && self.old_aux_gas_bits == old_aux_gas.map(f64::to_bits)
            && self.inputs_bits.len() == inputs.len()
            && self
                .inputs_bits
                .iter()
                .zip(inputs)
                .all(|(&a, &b)| a == b.to_bits())
            && self.old_cells.as_slice() == old_cells
    }
}

trait CloneSliceReuse<T> {
    fn clone_from_slice_or_resize(&mut self, src: &[T]);
}

impl<T: Clone> CloneSliceReuse<T> for Vec<T> {
    fn clone_from_slice_or_resize(&mut self, src: &[T]) {
        self.clear();
        self.extend_from_slice(src);
    }
}

#[allow(clippy::too_many_arguments)]
fn prescribed_heat_face_temp_derivs(
    theta: f64,
    t_cur: f64,
    t_old: f64,
    q_in_w: f64,
    area_m2: f64,
    dx_m: f64,
    k_cur: f64,
    dk_cur_dt: f64,
    k_old: f64,
) -> (f64, f64) {
    let (cur_t, cur_q) = if area_m2 <= 0.0 || k_cur <= 0.0 {
        (1.0, 0.0)
    } else {
        let raw = t_cur + (q_in_w / area_m2) * dx_m / k_cur;
        if raw <= 1.0 {
            (0.0, 0.0)
        } else {
            (
                1.0 - (q_in_w / area_m2) * dx_m * dk_cur_dt / (k_cur * k_cur),
                dx_m / (area_m2 * k_cur),
            )
        }
    };
    let old_q = if area_m2 <= 0.0 || k_old <= 0.0 {
        0.0
    } else {
        let raw = t_old + (q_in_w / area_m2) * dx_m / k_old;
        if raw <= 1.0 {
            0.0
        } else {
            dx_m / (area_m2 * k_old)
        }
    };
    (theta * cur_t, theta * cur_q + (1.0 - theta) * old_q)
}

#[derive(Debug, Default)]
pub(crate) struct PorousScratch1d {
    old_vols: Vec<f64>,
    old_faces: Vec<f64>,
    old_p_g: Vec<f64>,
    old_v_gas: Vec<f64>,
    old_temps: Vec<f64>,
    q_vol: Vec<f64>,
    shrink_strains: Vec<f64>,
    vols: Vec<f64>,
    faces: Vec<f64>,
    centers: Vec<f64>,
    x_old: Vec<f64>,
    t_now: Vec<f64>,
    m_dry: Vec<f64>,
    rho_s_bulk: Vec<f64>,
    g_int: Vec<f64>,
    a: Vec<f64>,
    b: Vec<f64>,
    c: Vec<f64>,
    pub(crate) rhs: Vec<f64>,
    tri_c: Vec<f64>,
    tri_d: Vec<f64>,
    pub(crate) tri_x: Vec<f64>,
    dm_total: Vec<f64>,
    dh_total: Vec<f64>,
    snaps: Vec<CellTransportSnapshot>,
    dm_w: Vec<f64>,
    dm_v: Vec<f64>,
    dm_a: Vec<f64>,
    dm_co2: Vec<f64>,
    dm_etoh_v: Vec<f64>,
    dm_o: Vec<f64>,
    dm_w_pg: Vec<f64>,
    dm_w_diff_cap: Vec<f64>,
    dm_w_exp: Vec<f64>,
    alpha_plus: Vec<f64>,
    alpha_minus: Vec<f64>,
    v_floor: Vec<f64>,
    lam: Vec<f64>,
    limit_masses: Vec<f64>,
    limit_out: Vec<f64>,
    limit_scale: Vec<f64>,
    h_base: Vec<f64>,
    h_base_rel: Vec<f64>,
    k_old: Vec<f64>,
    g_int_old: Vec<f64>,
    q_explicit: Vec<f64>,
    t_cur: Vec<f64>,
    t_trial: Vec<f64>,
    k_cur: Vec<f64>,
    g_int_cur: Vec<f64>,
    q_cur: Vec<f64>,
    boil: Vec<(f64, f64, f64, f64)>,
    tau: Vec<f64>,
    tau_face: Vec<f64>,
    p_out: Vec<f64>,
    p0: Vec<f64>,
    c_gas: Vec<f64>,
    p_boil: Vec<f64>,
    f_boil: Vec<f64>,
    trial_boil: Vec<f64>,
    f_trial_boil: Vec<f64>,
    flow_boil: Vec<f64>,
    order_boil: Vec<usize>,
    pub(crate) tangent_cache: ThermalTangentCache,
    pub(crate) tangent_tmp_state: Option<PorousState1d>,
}

#[derive(Debug, Clone, Copy)]
struct CellTransportSnapshot {
    s_w: f64,
    s_e: f64,
    p_g: f64,
    p_exp: f64,
    k_rw: f64,
    k_rg: f64,
    s_o: f64,
    phi_sg: f64,
    v_gas: f64,
    m_gas: f64,
    rho_g: f64,
    y_v: f64,
    y_co2: f64,
    y_etoh: f64,
    rho_s_bulk: f64,
}

#[derive(Clone, Copy)]
struct ThermalSolveOut {
    inner_heat_in_j: f64,
    outer_heat_in_j: f64,
    inner_surface_temp_k: f64,
    outer_surface_temp_k: f64,
    residual: f64,
    iterations: usize,
}

#[derive(Clone, Copy)]
struct LinearThermalFaceBc {
    conductance_w_k: f64,
    t_ref_k: f64,
    fixed_power_w: f64,
}

impl LinearThermalFaceBc {
    fn power_in(self, cell_temp_k: f64) -> f64 {
        self.conductance_w_k * (self.t_ref_k - cell_temp_k) + self.fixed_power_w
    }
}

/// A convective face as its conduction sees it with a condensate `film` running off it (see
/// [`PorousSolver1d::condensate_film`]): the film's coefficient to the dew point joins the
/// face's own to the ambient, `h (T_inf - T) + h_c (T_dew - T) = (h + h_c) (T* - T)`. Any
/// other face, or no film, is unchanged.
pub(crate) fn with_runoff_film(mode: FaceFluxMode, film: Option<(f64, f64)>) -> FaceFluxMode {
    match (mode, film) {
        (
            FaceFluxMode::Convective {
                h_conv_w_m2_k,
                t_ambient_k,
                h_mass_m_s,
                p_vapor_ambient_pa,
                p_ambient_pa,
                surface_oil_film,
                oil_transfer_conductance_m_per_pa_s,
                luikov_mass_transfer,
                q_rad_w_m2,
            },
            Some((h_c, t_dew_k)),
        ) if h_c > 0.0 => {
            let h = h_conv_w_m2_k + h_c;
            FaceFluxMode::Convective {
                h_conv_w_m2_k: h,
                t_ambient_k: (h_conv_w_m2_k * t_ambient_k + h_c * t_dew_k) / h,
                h_mass_m_s,
                p_vapor_ambient_pa,
                p_ambient_pa,
                surface_oil_film,
                oil_transfer_conductance_m_per_pa_s,
                luikov_mass_transfer,
                q_rad_w_m2,
            }
        }
        _ => mode,
    }
}

fn thermal_face_bc(
    mode: FaceFluxMode,
    area_m2: f64,
    node_face_m: f64,
    k_cell: f64,
) -> LinearThermalFaceBc {
    match mode {
        FaceFluxMode::Insulated => LinearThermalFaceBc {
            conductance_w_k: 0.0,
            t_ref_k: 300.0,
            fixed_power_w: 0.0,
        },
        FaceFluxMode::Dirichlet { t_surface_k, .. } => LinearThermalFaceBc {
            conductance_w_k: area_m2 * k_cell / node_face_m.max(1.0e-12),
            t_ref_k: t_surface_k,
            fixed_power_w: 0.0,
        },
        FaceFluxMode::Convective {
            h_conv_w_m2_k,
            t_ambient_k,
            q_rad_w_m2,
            ..
        } => {
            let u_eff = if h_conv_w_m2_k > 0.0 {
                1.0 / (1.0 / h_conv_w_m2_k + node_face_m / k_cell.max(1.0e-12))
            } else {
                0.0
            };
            let fixed_power_w = if q_rad_w_m2 == 0.0 {
                0.0
            } else {
                let g_int = k_cell.max(1.0e-12) / node_face_m.max(1.0e-12);
                area_m2 * q_rad_w_m2 * (g_int / (h_conv_w_m2_k + g_int).max(1.0e-12))
            };
            LinearThermalFaceBc {
                conductance_w_k: area_m2 * u_eff,
                t_ref_k: t_ambient_k,
                fixed_power_w,
            }
        }
        FaceFluxMode::PrescribedHeat { q_in_w } => LinearThermalFaceBc {
            conductance_w_k: 0.0,
            t_ref_k: 300.0,
            fixed_power_w: q_in_w,
        },
    }
}

fn reconstruct_face_temp(
    mode: FaceFluxMode,
    t_cell_k: f64,
    area_m2: f64,
    node_face_m: f64,
    k_cell: f64,
) -> f64 {
    match mode {
        FaceFluxMode::Insulated => t_cell_k,
        FaceFluxMode::Dirichlet { t_surface_k, .. } => t_surface_k,
        FaceFluxMode::Convective {
            h_conv_w_m2_k,
            t_ambient_k,
            q_rad_w_m2,
            ..
        } => {
            let g_int = k_cell / node_face_m.max(1.0e-12);
            if q_rad_w_m2 == 0.0 {
                (h_conv_w_m2_k * t_ambient_k + g_int * t_cell_k)
                    / (h_conv_w_m2_k + g_int).max(1.0e-12)
            } else {
                ((h_conv_w_m2_k * t_ambient_k + g_int * t_cell_k + q_rad_w_m2)
                    / (h_conv_w_m2_k + g_int).max(1.0e-12))
                .max(1.0)
            }
        }
        FaceFluxMode::PrescribedHeat { q_in_w } => {
            if area_m2 <= 0.0 || k_cell <= 0.0 {
                t_cell_k
            } else {
                let q_flux = q_in_w / area_m2;
                (t_cell_k + q_flux * node_face_m / k_cell).max(1.0)
            }
        }
    }
}

fn assemble_conduction_power_into(
    temps: &[f64],
    g_int: &[f64],
    b_lo: LinearThermalFaceBc,
    b_hi: LinearThermalFaceBc,
    power: &mut Vec<f64>,
) {
    let n = temps.len();
    power.resize(n, 0.0);
    power.fill(0.0);
    power[0] += b_lo.power_in(temps[0]);
    power[n - 1] += b_hi.power_in(temps[n - 1]);
    for i in 0..n - 1 {
        let q_right_to_left = g_int[i] * (temps[i + 1] - temps[i]);
        power[i] += q_right_to_left;
        power[i + 1] -= q_right_to_left;
    }
}

fn luikov_face_bc(
    mode: FaceFluxMode,
    area_m2: f64,
    node_face_m: f64,
    rho_s_bulk: f64,
    d_m: f64,
) -> (f64, f64, Option<f64>) {
    match mode {
        FaceFluxMode::Dirichlet {
            t_surface_k,
            x_w_surface: Some(x_s),
        } => (
            area_m2 * rho_s_bulk * d_m / node_face_m.max(1.0e-12),
            x_s,
            Some(t_surface_k),
        ),
        FaceFluxMode::Convective {
            luikov_mass_transfer: Some((h_m, x_eq)),
            ..
        } if h_m > 0.0 => {
            let u_m = 1.0 / (1.0 / h_m + node_face_m / d_m.max(1.0e-18));
            (area_m2 * rho_s_bulk * u_m, x_eq, None)
        }
        _ => (0.0, 0.0, None),
    }
}

fn apply_direct_streams(
    cells: &mut [PorousCellState],
    dt_s: f64,
    s: DirectBoundaryStreamIn,
) -> Result<(f64, f64), PorousError> {
    let last_idx = cells.len() - 1;
    let c = &mut cells[last_idx];
    let updates = [
        ("m_v", &mut c.m_v, dt_s * s.gas_dm_v_kg_s),
        ("m_etoh_v", &mut c.m_etoh_v, dt_s * s.gas_dm_etoh_v_kg_s),
        ("m_co2", &mut c.m_co2, dt_s * s.gas_dm_co2_kg_s),
        ("m_a", &mut c.m_a, dt_s * s.gas_dm_a_kg_s),
        ("m_w", &mut c.m_w, dt_s * s.liq_dm_w_kg_s),
        ("m_etoh_l", &mut c.m_etoh_l, dt_s * s.liq_dm_etoh_l_kg_s),
        ("m_o", &mut c.m_o, dt_s * s.liq_dm_o_kg_s),
        ("m_sugar", &mut c.m_sugar, dt_s * s.liq_dm_sugar_kg_s),
    ];
    let mut tot_m = 0.0;
    for (name, slot, dm) in updates {
        let next_val = *slot + dm;
        if next_val < -1.0e-12 {
            return Err(PorousError::DepletedInventory {
                cell: last_idx,
                species: name,
            });
        }
        *slot = next_val.max(0.0);
        tot_m += dm;
    }
    let dh = dt_s * (s.gas_enthalpy_rate_w + s.liq_enthalpy_rate_w);
    c.total_enthalpy_j += dh;
    Ok((tot_m, dh))
}

fn transfer_species_and_enthalpy(
    dm: f64,
    h_l: f64,
    h_r: f64,
    m_l: &mut f64,
    m_r: &mut f64,
    h_cell_l: &mut f64,
    h_cell_r: &mut f64,
) {
    let dm_eff = if dm >= 0.0 {
        dm.min(*m_l)
    } else {
        dm.max(-*m_r)
    };
    *m_l = (*m_l - dm_eff).max(0.0);
    *m_r = (*m_r + dm_eff).max(0.0);
    let h_up = if dm_eff >= 0.0 { h_l } else { h_r };
    *h_cell_l -= dm_eff * h_up;
    *h_cell_r += dm_eff * h_up;
}

/// Whether pore gas can leave through a face: open to moist air (`h_mass > 0`) or to a frying
/// or griddle film, the faces [`PorousSolver1d`] vents.
fn face_open_to_gas(mode: FaceFluxMode) -> bool {
    matches!(
        mode,
        FaceFluxMode::Convective { h_mass_m_s, surface_oil_film, .. }
            if h_mass_m_s > 0.0 || surface_oil_film
    )
}

/// Positivity-preserving flux limiter keeping exact skew-symmetry `F_{i->i+1} = -F_{i+1->i}`.
fn limit_face_transfers_into(
    dm_faces: &mut [f64],
    cell_masses: &[f64],
    out_total: &mut Vec<f64>,
    scale: &mut Vec<f64>,
) {
    let n = cell_masses.len();
    out_total.resize(n, 0.0);
    out_total.fill(0.0);
    for (i, &dm) in dm_faces.iter().enumerate() {
        if dm > 0.0 {
            out_total[i] += dm;
        } else if dm < 0.0 {
            out_total[i + 1] += -dm;
        }
    }
    scale.resize(n, 1.0);
    scale.fill(1.0);
    for i in 0..n {
        let avail = 0.85 * cell_masses[i].max(0.0);
        if out_total[i] > avail && out_total[i] > 0.0 {
            scale[i] = avail / out_total[i];
        }
    }
    for (i, dm) in dm_faces.iter_mut().enumerate() {
        if *dm > 0.0 {
            *dm *= scale[i];
        } else if *dm < 0.0 {
            *dm *= scale[i + 1];
        }
    }
}

/// Smooth `C^2` monotone quintic Hermite step from `1.0` (`T <= T_m - dT`) down to
/// `0.0` (`T >= T_m + dT`).
fn smooth_step_down(t_k: f64, t_m: f64, delta_t: f64) -> f64 {
    smooth_step_down_and_deriv(t_k, t_m, delta_t).0
}

/// Value and exact temperature derivative `d(f_ice)/dT` [1/K] of [`smooth_step_down`].
fn smooth_step_down_and_deriv(t_k: f64, t_m: f64, delta_t: f64) -> (f64, f64) {
    let lo = t_m - delta_t;
    let hi = t_m + delta_t;
    if t_k <= lo {
        (1.0, 0.0)
    } else if t_k >= hi {
        (0.0, 0.0)
    } else {
        let width = 2.0 * delta_t;
        let s = (t_k - lo) / width;
        let one_minus_s = 1.0 - s;
        let val = 1.0 - s * s * s * (10.0 - 15.0 * s + 6.0 * s * s);
        let deriv = -(30.0 * s * s * one_minus_s * one_minus_s) / width;
        (val, deriv)
    }
}

/// Deterministic `O(N)` Thomas algorithm for diagonally dominant tridiagonal systems.
fn solve_tridiagonal_into(
    a: &[f64],
    b: &[f64],
    c: &[f64],
    rhs: &[f64],
    c_prime: &mut Vec<f64>,
    d_prime: &mut Vec<f64>,
    x: &mut Vec<f64>,
) -> Result<(), PorousError> {
    let n = b.len();
    if n == 0 || a.len() != n || c.len() != n || rhs.len() != n {
        return Err(PorousError::InvalidConfig {
            parameter: "tridiagonal",
            reason: "mismatched or empty tridiagonal buffers",
        });
    }
    c_prime.resize(n, 0.0);
    d_prime.resize(n, 0.0);
    if !b[0].is_finite() || b[0].abs() <= 1.0e-30 {
        return Err(PorousError::SolverConvergence {
            stage: "tridiagonal",
            residual: f64::INFINITY,
            tolerance: 1.0e-12,
        });
    }
    c_prime[0] = c[0] / b[0];
    d_prime[0] = rhs[0] / b[0];
    for i in 1..n {
        let denom = b[i] - a[i] * c_prime[i - 1];
        if !denom.is_finite() || denom.abs() <= 1.0e-30 {
            return Err(PorousError::SolverConvergence {
                stage: "tridiagonal",
                residual: f64::INFINITY,
                tolerance: 1.0e-12,
            });
        }
        c_prime[i] = if i + 1 < n { c[i] / denom } else { 0.0 };
        d_prime[i] = (rhs[i] - a[i] * d_prime[i - 1]) / denom;
    }
    x.resize(n, 0.0);
    x[n - 1] = d_prime[n - 1];
    for i in (0..n - 1).rev() {
        x[i] = d_prime[i] - c_prime[i] * x[i + 1];
    }
    if !x.iter().all(|v| v.is_finite()) {
        return Err(PorousError::SolverConvergence {
            stage: "tridiagonal",
            residual: f64::INFINITY,
            tolerance: 1.0e-12,
        });
    }
    Ok(())
}

/// Deterministic `O(N)` partial-pivoted tridiagonal solver (LAPACK `dgtsv` recurrence)
/// for general nonsingular (including indefinite) tridiagonal linear systems.
#[allow(clippy::too_many_arguments)]
fn solve_tridiagonal_pivoted_into(
    a: &[f64],
    b: &[f64],
    c: &[f64],
    rhs: &[f64],
    dl: &mut Vec<f64>,
    dd: &mut Vec<f64>,
    du: &mut Vec<f64>,
    du2: &mut Vec<f64>,
    x: &mut Vec<f64>,
) -> Result<(), PorousError> {
    let n = b.len();
    if n == 0 || a.len() != n || c.len() != n || rhs.len() != n {
        return Err(PorousError::InvalidConfig {
            parameter: "tridiagonal",
            reason: "mismatched or empty tridiagonal buffers",
        });
    }
    dl.clear();
    dl.extend_from_slice(a);
    dd.clear();
    dd.extend_from_slice(b);
    du.clear();
    du.extend_from_slice(c);
    du2.resize(n, 0.0);
    du2.fill(0.0);
    x.clear();
    x.extend_from_slice(rhs);

    for i in 0..n.saturating_sub(1) {
        if dd[i].abs() >= dl[i + 1].abs() {
            if !dd[i].is_finite() || dd[i].abs() <= 1.0e-30 {
                return Err(PorousError::SolverConvergence {
                    stage: "tridiagonal-pivoted",
                    residual: f64::INFINITY,
                    tolerance: 1.0e-12,
                });
            }
            let mult = dl[i + 1] / dd[i];
            dd[i + 1] -= mult * du[i];
            x[i + 1] -= mult * x[i];
        } else {
            if !dl[i + 1].is_finite() || dl[i + 1].abs() <= 1.0e-30 {
                return Err(PorousError::SolverConvergence {
                    stage: "tridiagonal-pivoted",
                    residual: f64::INFINITY,
                    tolerance: 1.0e-12,
                });
            }
            let mult = dd[i] / dl[i + 1];
            dd[i] = dl[i + 1];
            let old_du_i = du[i];
            du[i] = dd[i + 1];
            dd[i + 1] = old_du_i - mult * dd[i + 1];
            if i + 2 < n {
                du2[i] = du[i + 1];
                du[i + 1] = -mult * du[i + 1];
            }
            let old_x_i = x[i];
            x[i] = x[i + 1];
            x[i + 1] = old_x_i - mult * x[i + 1];
        }
    }
    if !dd[n - 1].is_finite() || dd[n - 1].abs() <= 1.0e-30 {
        return Err(PorousError::SolverConvergence {
            stage: "tridiagonal-pivoted",
            residual: f64::INFINITY,
            tolerance: 1.0e-12,
        });
    }
    x[n - 1] /= dd[n - 1];
    if n >= 2 {
        x[n - 2] = (x[n - 2] - du[n - 2] * x[n - 1]) / dd[n - 2];
    }
    for i in (0..n.saturating_sub(2)).rev() {
        x[i] = (x[i] - du[i] * x[i + 1] - du2[i] * x[i + 2]) / dd[i];
    }
    if !x.iter().all(|v| v.is_finite()) {
        return Err(PorousError::SolverConvergence {
            stage: "tridiagonal-pivoted",
            residual: f64::INFINITY,
            tolerance: 1.0e-12,
        });
    }
    Ok(())
}

fn validate_step_inputs(
    solver: &PorousSolver1d,
    old: &PorousState1d,
    dt_s: f64,
    bc: BoundaryCondition1d,
    volumetric_heat_w: Option<&[f64]>,
) -> Result<(), PorousError> {
    check_pos("dt_s", dt_s)?;
    if old.cells.len() != solver.n_cells {
        return Err(PorousError::InvalidConfig {
            parameter: "state.cells",
            reason: "cell count does not match solver n_cells",
        });
    }
    check_finite("state.time_s", old.time_s)?;
    for cell in &old.cells {
        cell.validate()?;
    }
    validate_face_bc("bc.inner", bc.inner)?;
    validate_face_bc("bc.outer", bc.outer)?;
    if matches!(
        solver.geometry,
        Geometry1d::Cylinder { .. } | Geometry1d::Sphere { .. } | Geometry1d::Shells { .. }
    ) && !matches!(bc.inner, FaceFluxMode::Insulated)
    {
        return Err(PorousError::InvalidConfig {
            parameter: "bc.inner",
            reason: "cylinder/sphere/shells symmetry center requires Insulated inner boundary",
        });
    }
    if let Some(q) = volumetric_heat_w {
        if q.len() != solver.n_cells {
            return Err(PorousError::InvalidConfig {
                parameter: "volumetric_heat_w",
                reason: "volumetric heat slice length must equal n_cells",
            });
        }
        for &val in q {
            check_finite("volumetric_heat_w", val)?;
        }
    }
    Ok(())
}

fn validate_face_bc(name: &'static str, mode: FaceFluxMode) -> Result<(), PorousError> {
    match mode {
        FaceFluxMode::Insulated => Ok(()),
        FaceFluxMode::Dirichlet {
            t_surface_k,
            x_w_surface,
        } => {
            check_pos(name, t_surface_k)?;
            if let Some(xw) = x_w_surface {
                check_nonneg(name, xw)?;
            }
            Ok(())
        }
        FaceFluxMode::Convective {
            h_conv_w_m2_k,
            t_ambient_k,
            h_mass_m_s,
            p_vapor_ambient_pa,
            p_ambient_pa,
            oil_transfer_conductance_m_per_pa_s,
            luikov_mass_transfer,
            q_rad_w_m2,
            ..
        } => {
            check_nonneg(name, h_conv_w_m2_k)?;
            check_pos(name, t_ambient_k)?;
            check_nonneg(name, h_mass_m_s)?;
            check_nonneg(name, p_vapor_ambient_pa)?;
            check_pos(name, p_ambient_pa)?;
            check_nonneg(name, oil_transfer_conductance_m_per_pa_s)?;
            check_finite(name, q_rad_w_m2)?;
            if let Some((hm, xeq)) = luikov_mass_transfer {
                check_nonneg(name, hm)?;
                check_nonneg(name, xeq)?;
            }
            Ok(())
        }
        FaceFluxMode::PrescribedHeat { q_in_w } => {
            check_finite(name, q_in_w)?;
            Ok(())
        }
    }
}

fn check_finite(quantity: &'static str, value: f64) -> Result<f64, PorousError> {
    if !value.is_finite() {
        return Err(PorousError::InvalidScalar {
            quantity,
            value,
            reason: "must be finite",
        });
    }
    Ok(value)
}

fn check_nonneg(quantity: &'static str, value: f64) -> Result<f64, PorousError> {
    check_finite(quantity, value)?;
    if value < 0.0 {
        return Err(PorousError::InvalidScalar {
            quantity,
            value,
            reason: "must be nonnegative",
        });
    }
    Ok(value)
}

fn check_pos(quantity: &'static str, value: f64) -> Result<f64, PorousError> {
    check_finite(quantity, value)?;
    if value <= 0.0 {
        return Err(PorousError::InvalidScalar {
            quantity,
            value,
            reason: "must be strictly positive",
        });
    }
    Ok(value)
}
