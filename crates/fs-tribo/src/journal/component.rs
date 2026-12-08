//! Executable [`fs_ports::component::Component`] adapter for concentric
//! finite-gap and Sommerfeld (1904) eccentric full-film journal bearings.
//!
//! # Physics and constitutive law
//!
//! For a concentric finite-gap journal (`inner_radius_m = r_i`,
//! `outer_radius_m = r_o = r_i + c`, `length_m = L`), angular momentum
//! conservation gives the exact Newtonian Couette resistance factor
//! [`JournalGeometry::resistance_factor_m3`]:
//!
//! ```text
//! F_0 = 4 * pi * L * r_i^2 * r_o^2 / (r_o^2 - r_i^2)    [m^3]
//! ```
//!
//! (which approaches Petrov's law `2 * pi * L * r_i^3 / c` for narrow clearances
//! `c << r_i`). At steady eccentricity ratio `epsilon = e / c in [0, 1)`,
//! Sommerfeld's exact 1904 full-film (`2*pi`) Reynolds solution amplifies the
//! journal viscous friction torque by
//!
//! ```text
//! M(epsilon) = 2 * (1 + 2 * epsilon^2) / ((2 + epsilon^2) * sqrt(1 - epsilon^2))
//! ```
//!
//! (`M(0) = 1` identically). The resisting torque and viscous dissipation rate
//! under relative angular velocity `d_omega = omega_a - omega_b` and live
//! dynamic viscosity `mu(T)` are:
//!
//! ```text
//! K_geom = F_0 * M(epsilon)
//! tau    = K_geom * mu(T) * d_omega
//! P_diss = tau * d_omega = K_geom * mu(T) * d_omega^2 >= 0
//! ```
//!
//! Ports, in order:
//! - `a`: rotational power port (`FlowIn`, `omega_a` [rad/s] -> `+tau` [N·m])
//! - `b`: rotational power port (`FlowIn`, `omega_b` [rad/s] -> `-tau` [N·m])
//! - `heat`: thermal port (`EffortIn`, live film temperature `T` [K] -> `-P_diss` [W])
//!
//! When backed by an immutable [`MaterialCard`] through
//! [`ComponentParameterBlock`], every proposal refreshes `mu(T)` (either from
//! `dynamic_viscosity` directly or from `density(T) * kinematic_viscosity(T)`)
//! at the live port temperature `T` and returns exact analytic `PortTangent`
//! (`jvp` and `vjp`) using the card's own `axis_sensitivity`. Leaving the
//! card's declared temperature validity domain returns a typed
//! [`JournalBearingError`] refusal without extrapolating or mutating outputs.
//!
//! No claim: cavitation / half-Sommerfeld film rupture, squeeze-film radial
//! dynamics (`de/dt`), short-bearing axial end leakage, fluid inertia, or
//! non-Newtonian shear thinning (use [`super::GeneralizedNewtonianJournal`] for
//! shear-thinning Couette snapshots).

#![deny(unsafe_code)]

use core::fmt;
use core::num::NonZeroUsize;
use std::sync::Arc;

use fs_exec::Cx;
use fs_exec::solver::snapshot_v2::StateIdentityCharterV2;
use fs_matdb::{MaterialCard, QueryPoint};
use fs_material::graph::{ComponentParameterBlock, LiveAxisCurve};
use fs_material::state_point::{
    MaterialPropertySelection, MaterialStatePointError, ScalarAdmissibility,
    ScalarPropertyRequirement,
};
use fs_ports::component::{
    Class, Component, EndOfStep, PortRole, PortSpec, PortTangent, Proposal, Receipt, StageResidual,
};
use fs_ports::{PortKind, StableId};
use fs_qty::Dims;

use super::JournalGeometry;
use crate::TriboError;

const DYNAMIC_VISCOSITY_DIMS: Dims = Dims([-1, 1, -1, 0, 0, 0]);
const DENSITY_DIMS: Dims = Dims([-3, 1, 0, 0, 0, 0]);
const KINEMATIC_VISCOSITY_DIMS: Dims = Dims([2, 0, -1, 0, 0, 0]);

/// Typed refusal surface for [`JournalBearing`].
#[derive(Debug)]
pub enum JournalBearingError {
    /// Underlying `fs-tribo` geometry or parameter refusal.
    Tribo(TriboError),
    /// Material card query, domain exit, or axis mismatch refusal.
    CardQuery(String),
    /// Invalid parameter, port width, or non-finite input/output.
    Invalid {
        /// Offending field or quantity name.
        field: &'static str,
        /// Human-readable reason.
        detail: String,
    },
    /// Non-positive or non-finite heat-port temperature.
    Temperature {
        /// Temperature value received on the `heat` port [K].
        kelvin: f64,
    },
    /// Cooperative cancellation observed through `Cx`.
    Cancelled,
}

impl fmt::Display for JournalBearingError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Tribo(err) => write!(f, "journal bearing tribo error: {err:?}"),
            Self::CardQuery(detail) => write!(f, "journal bearing material card refused: {detail}"),
            Self::Invalid { field, detail } => {
                write!(f, "journal bearing invalid `{field}`: {detail}")
            }
            Self::Temperature { kelvin } => {
                write!(f, "journal bearing requires T > 0 K, got {kelvin}")
            }
            Self::Cancelled => write!(f, "journal bearing step cancelled"),
        }
    }
}

impl std::error::Error for JournalBearingError {}

impl From<TriboError> for JournalBearingError {
    fn from(value: TriboError) -> Self {
        Self::Tribo(value)
    }
}

/// How [`JournalBearing`] resolves dynamic viscosity `mu(T)` from a material card.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum JournalViscositySource {
    /// Read a `dynamic_viscosity` claim directly [Pa·s].
    DynamicViscosity {
        /// Claim property name on the card.
        property: String,
    },
    /// Derive `mu(T) = density(T) * kinematic_viscosity(T)` [Pa·s].
    DensityTimesKinematic {
        /// Density claim property name [kg/m^3].
        density_property: String,
        /// Kinematic viscosity claim property name [m^2/s].
        kinematic_property: String,
    },
}

/// Exact Sommerfeld (1904) full-film (`2*pi`) journal friction torque multiplier
/// `M(epsilon) = 2 * (1 + 2 * epsilon^2) / ((2 + epsilon^2) * sqrt(1 - epsilon^2))`.
///
/// Equals `1.0` at `epsilon = 0.0` (concentric Couette flow) and diverges as
/// `epsilon -> 1^-` (contact limit).
///
/// # Errors
/// [`TriboError::InvalidInput`] if `eccentricity_ratio` is non-finite or not in `[0.0, 1.0)`.
pub fn sommerfeld_torque_multiplier(eccentricity_ratio: f64) -> Result<f64, TriboError> {
    if !(eccentricity_ratio.is_finite() && (0.0..1.0).contains(&eccentricity_ratio)) {
        return Err(TriboError::InvalidInput {
            field: "journal_eccentricity_ratio",
        });
    }
    let eps2 = eccentricity_ratio * eccentricity_ratio;
    let mult = 2.0 * (1.0 + 2.0 * eps2) / ((2.0 + eps2) * (1.0 - eps2).sqrt());
    if !(mult.is_finite() && mult >= 1.0) {
        return Err(TriboError::InvalidInput {
            field: "journal_sommerfeld_multiplier",
        });
    }
    Ok(mult)
}

#[derive(Clone, Debug)]
enum FastJournalViscosity {
    Dynamic(LiveAxisCurve),
    DensityTimesKinematic {
        density: LiveAxisCurve,
        kinematic: LiveAxisCurve,
    },
}

#[derive(Clone, Debug)]
enum ViscosityBacking {
    Constant {
        mu_pa_s: f64,
    },
    LiveCard {
        card: Arc<MaterialCard>,
        block: ComponentParameterBlock,
        temperature_axis: String,
        source: JournalViscositySource,
        selection: MaterialPropertySelection,
        fast: Option<FastJournalViscosity>,
    },
}

/// Concentric finite-gap and Sommerfeld eccentric hydrodynamic journal bearing
/// [`Component`] with optional live card-backed `mu(T)` coupling.
#[derive(Clone, Debug)]
pub struct JournalBearing {
    geometry: JournalGeometry,
    eccentricity_ratio: f64,
    sommerfeld_multiplier: f64,
    torque_factor_m3: f64,
    backing: ViscosityBacking,
    ports: [PortSpec; 3],
}

fn bearing_ports() -> [PortSpec; 3] {
    let rot = |name| {
        PortSpec::power(
            StableId::new(name).expect("static port name"),
            PortKind::RotationalTorqueAngularVelocity,
            PortRole::FlowIn,
            NonZeroUsize::MIN,
        )
        .expect("scalar rotational power port")
    };
    [
        rot("a"),
        rot("b"),
        PortSpec::heat(
            StableId::new("heat").expect("static port name"),
            PortRole::EffortIn,
        )
        .expect("thermal outlet"),
    ]
}

fn map_sp_err(err: MaterialStatePointError) -> JournalBearingError {
    JournalBearingError::CardQuery(format!("{err}"))
}

impl JournalBearing {
    /// Build a journal bearing with constant dynamic viscosity `mu_pa_s` [Pa·s].
    ///
    /// Declares `output_input_mask = 0b011` and linear mechanical ports so the
    /// composition driver can cache its linear core (`linear_core_cached`) across
    /// constant-`dt_s` steps with zero warm allocations.
    ///
    /// # Errors
    /// Returns [`JournalBearingError`] if geometry, eccentricity ratio, or
    /// viscosity is invalid.
    pub fn constant(
        geometry: JournalGeometry,
        eccentricity_ratio: f64,
        dynamic_viscosity_pa_s: f64,
    ) -> Result<Self, JournalBearingError> {
        let base_factor = geometry.resistance_factor_m3()?;
        let mult = sommerfeld_torque_multiplier(eccentricity_ratio)?;
        if !(dynamic_viscosity_pa_s.is_finite() && dynamic_viscosity_pa_s > 0.0) {
            return Err(JournalBearingError::Invalid {
                field: "dynamic_viscosity_pa_s",
                detail: format!("must be positive finite, got {dynamic_viscosity_pa_s}"),
            });
        }
        let torque_factor_m3 = base_factor * mult;
        if !(torque_factor_m3.is_finite() && torque_factor_m3 > 0.0) {
            return Err(JournalBearingError::Invalid {
                field: "torque_factor_m3",
                detail: format!("overflowed: {torque_factor_m3}"),
            });
        }
        Ok(Self {
            geometry,
            eccentricity_ratio,
            sommerfeld_multiplier: mult,
            torque_factor_m3,
            backing: ViscosityBacking::Constant {
                mu_pa_s: dynamic_viscosity_pa_s,
            },
            ports: bearing_ports(),
        })
    }

    /// Build a journal bearing whose dynamic viscosity `mu(T)` is refreshed live
    /// from `card` at the `heat` port's temperature via [`ComponentParameterBlock`].
    ///
    /// If `temperature_axis` is `None`, the card is evaluated once at
    /// `reference_point` and held constant; when `Some(axis)`, every step
    /// refreshes `mu(T)` and its exact derivative `d(mu)/dT` at the live port
    /// temperature, refusing loudly outside the card's validity domain.
    ///
    /// # Errors
    /// Returns [`JournalBearingError`] if geometry, eccentricity ratio, or
    /// initial material resolution fails.
    #[allow(clippy::too_many_arguments)]
    pub fn from_card(
        component_id: impl Into<String>,
        geometry: JournalGeometry,
        eccentricity_ratio: f64,
        card: Arc<MaterialCard>,
        reference_point: &QueryPoint,
        temperature_axis: Option<String>,
        source: JournalViscositySource,
        selection: MaterialPropertySelection,
    ) -> Result<Self, JournalBearingError> {
        let base_factor = geometry.resistance_factor_m3()?;
        let mult = sommerfeld_torque_multiplier(eccentricity_ratio)?;
        let torque_factor_m3 = base_factor * mult;
        if !(torque_factor_m3.is_finite() && torque_factor_m3 > 0.0) {
            return Err(JournalBearingError::Invalid {
                field: "torque_factor_m3",
                detail: format!("overflowed: {torque_factor_m3}"),
            });
        }

        let reqs: Vec<ScalarPropertyRequirement> = match &source {
            JournalViscositySource::DynamicViscosity { property } => {
                vec![
                    ScalarPropertyRequirement::try_new(
                        property,
                        DYNAMIC_VISCOSITY_DIMS,
                        ScalarAdmissibility::StrictlyPositive,
                    )
                    .map_err(map_sp_err)?,
                ]
            }
            JournalViscositySource::DensityTimesKinematic {
                density_property,
                kinematic_property,
            } => vec![
                ScalarPropertyRequirement::try_new(
                    density_property,
                    DENSITY_DIMS,
                    ScalarAdmissibility::StrictlyPositive,
                )
                .map_err(map_sp_err)?,
                ScalarPropertyRequirement::try_new(
                    kinematic_property,
                    KINEMATIC_VISCOSITY_DIMS,
                    ScalarAdmissibility::StrictlyPositive,
                )
                .map_err(map_sp_err)?,
            ],
        };

        let block = ComponentParameterBlock::from_material_card(
            component_id,
            &card,
            reference_point,
            &reqs,
            selection.clone(),
        )
        .map_err(map_sp_err)?;

        let backing = match temperature_axis {
            Some(axis) => {
                if !reference_point.axes().contains_key(&axis) {
                    return Err(JournalBearingError::CardQuery(format!(
                        "reference query point is missing temperature axis `{axis}`"
                    )));
                }
                let fast = match &source {
                    JournalViscositySource::DynamicViscosity { property } => block
                        .prepare_live_axis(&card, property, &axis, &selection)
                        .map(FastJournalViscosity::Dynamic),
                    JournalViscositySource::DensityTimesKinematic {
                        density_property,
                        kinematic_property,
                    } => block
                        .prepare_live_axis(&card, density_property, &axis, &selection)
                        .zip(block.prepare_live_axis(&card, kinematic_property, &axis, &selection))
                        .map(|(density, kinematic)| FastJournalViscosity::DensityTimesKinematic {
                            density,
                            kinematic,
                        }),
                };
                ViscosityBacking::LiveCard {
                    card,
                    block,
                    temperature_axis: axis,
                    source,
                    selection,
                    fast,
                }
            }
            None => {
                let mu_pa_s = extract_mu_only(&block, &source)?;
                ViscosityBacking::Constant { mu_pa_s }
            }
        };

        Ok(Self {
            geometry,
            eccentricity_ratio,
            sommerfeld_multiplier: mult,
            torque_factor_m3,
            backing,
            ports: bearing_ports(),
        })
    }

    /// Underlying concentric cylinder dimensions.
    #[must_use]
    pub const fn geometry(&self) -> JournalGeometry {
        self.geometry
    }

    /// Declared steady eccentricity ratio `epsilon = e / c in [0, 1)`.
    #[must_use]
    pub const fn eccentricity_ratio(&self) -> f64 {
        self.eccentricity_ratio
    }

    /// Sommerfeld full-film torque multiplier `M(epsilon) >= 1`.
    #[must_use]
    pub const fn sommerfeld_multiplier(&self) -> f64 {
        self.sommerfeld_multiplier
    }

    /// Effective geometric torque factor `K_geom = F_0 * M(epsilon)` [m^3],
    /// such that `tau = K_geom * mu(T) * (omega_a - omega_b)`.
    #[must_use]
    pub const fn torque_factor_m3(&self) -> f64 {
        self.torque_factor_m3
    }

    /// Whether viscosity is refreshed live from a material card at `T`.
    #[must_use]
    pub const fn is_temperature_dependent(&self) -> bool {
        matches!(self.backing, ViscosityBacking::LiveCard { .. })
    }

    /// Exact Sommerfeld (1904) full-film radial load capacity [N] for narrow
    /// clearance `c = r_o - r_i` at dynamic viscosity `mu_pa_s` and relative
    /// angular speed `omega_rad_s`:
    /// `W = (12 * pi * mu * |omega| * L * r_i^3 / c^2) * eps / ((2 + eps^2) * sqrt(1 - eps^2))`.
    #[must_use]
    pub fn sommerfeld_load_n(&self, mu_pa_s: f64, omega_rad_s: f64) -> f64 {
        let c = self.geometry.outer_radius_m - self.geometry.inner_radius_m;
        let eps = self.eccentricity_ratio;
        let eps2 = eps * eps;
        (12.0
            * core::f64::consts::PI
            * mu_pa_s
            * omega_rad_s.abs()
            * self.geometry.length_m
            * self.geometry.inner_radius_m.powi(3)
            / (c * c))
            * (eps / ((2.0 + eps2) * (1.0 - eps2).sqrt()))
    }

    /// Exact Sommerfeld friction variable `f * (r_i / c) = (1 + 2 * eps^2) / (3 * eps)`
    /// for eccentric operation (`eps > 0`), or `None` when concentric (`eps == 0`).
    #[must_use]
    pub fn petrov_sommerfeld_friction_number(&self) -> Option<f64> {
        let eps = self.eccentricity_ratio;
        (eps > 0.0).then(|| (1.0 + 2.0 * eps * eps) / (3.0 * eps))
    }

    /// Evaluate `(mu_pa_s, dmu_dt_pa_s_per_k)` at live temperature `kelvin` [K].
    ///
    /// # Errors
    /// Returns [`JournalBearingError`] when `kelvin <= 0`, non-finite, or
    /// outside the bound card's declared validity domain.
    pub fn viscosity_and_slope(&self, kelvin: f64) -> Result<(f64, f64), JournalBearingError> {
        if !(kelvin.is_finite() && kelvin > 0.0) {
            return Err(JournalBearingError::Temperature { kelvin });
        }
        match &self.backing {
            ViscosityBacking::Constant { mu_pa_s } => Ok((*mu_pa_s, 0.0)),
            ViscosityBacking::LiveCard {
                card,
                block,
                temperature_axis,
                source,
                selection,
                fast,
            } => {
                if let Some(fast_eval) = fast {
                    let evaluated = match fast_eval {
                        FastJournalViscosity::Dynamic(curve) => curve.evaluate(kelvin),
                        FastJournalViscosity::DensityTimesKinematic { density, kinematic } => {
                            density
                                .evaluate(kelvin)
                                .zip(kinematic.evaluate(kelvin))
                                .map(|((rho, drho), (nu, dnu))| {
                                    (rho * nu, drho * nu + rho * dnu)
                                })
                        }
                    };
                    if let Some((mu, dmu_dt)) = evaluated
                        && mu.is_finite()
                        && mu > 0.0
                        && dmu_dt.is_finite()
                    {
                        return Ok((mu, dmu_dt));
                    }
                }
                let live_point = block
                    .query_point
                    .clone()
                    .with(temperature_axis, kelvin)
                    .map_err(|e| JournalBearingError::CardQuery(format!("{e}")))?;
                let refreshed = block
                    .refresh_material(card, &live_point, selection.clone())
                    .map_err(map_sp_err)?;
                extract_mu_and_slope(&refreshed, temperature_axis, source)
            }
        }
    }

    fn parse_inputs(
        &self,
        dt_s: f64,
        inputs: &[f64],
    ) -> Result<(f64, f64, f64), JournalBearingError> {
        if !(dt_s.is_finite() && dt_s > 0.0) {
            return Err(JournalBearingError::Invalid {
                field: "dt_s",
                detail: format!("must be positive finite, got {dt_s}"),
            });
        }
        if inputs.len() != 3 {
            return Err(JournalBearingError::Invalid {
                field: "inputs",
                detail: format!("expected 3 inputs, got {}", inputs.len()),
            });
        }
        for &v in inputs {
            if !v.is_finite() {
                return Err(JournalBearingError::Invalid {
                    field: "inputs",
                    detail: format!("non-finite input {v}"),
                });
            }
        }
        let kelvin = inputs[2];
        if !(kelvin.is_finite() && kelvin > 0.0) {
            return Err(JournalBearingError::Temperature { kelvin });
        }
        Ok((inputs[0], inputs[1], kelvin))
    }
}

fn extract_mu_only(
    block: &ComponentParameterBlock,
    source: &JournalViscositySource,
) -> Result<f64, JournalBearingError> {
    let mu = match source {
        JournalViscositySource::DynamicViscosity { property } => block
            .parameter(property)
            .ok_or_else(|| {
                JournalBearingError::CardQuery(format!("missing resolved `{property}`"))
            })?
            .value_si,
        JournalViscositySource::DensityTimesKinematic {
            density_property,
            kinematic_property,
        } => {
            let rho = block
                .parameter(density_property)
                .ok_or_else(|| {
                    JournalBearingError::CardQuery(format!("missing resolved `{density_property}`"))
                })?
                .value_si;
            let nu = block
                .parameter(kinematic_property)
                .ok_or_else(|| {
                    JournalBearingError::CardQuery(format!(
                        "missing resolved `{kinematic_property}`"
                    ))
                })?
                .value_si;
            rho * nu
        }
    };
    if !(mu.is_finite() && mu > 0.0) {
        return Err(JournalBearingError::Invalid {
            field: "dynamic_viscosity",
            detail: format!("resolved non-positive or non-finite viscosity {mu}"),
        });
    }
    Ok(mu)
}

fn extract_mu_and_slope(
    block: &ComponentParameterBlock,
    temperature_axis: &str,
    source: &JournalViscositySource,
) -> Result<(f64, f64), JournalBearingError> {
    let (mu, dmu_dt) = match source {
        JournalViscositySource::DynamicViscosity { property } => {
            let p = block.parameter(property).ok_or_else(|| {
                JournalBearingError::CardQuery(format!("missing resolved `{property}`"))
            })?;
            let slope = p
                .axis_sensitivity
                .get(temperature_axis)
                .copied()
                .unwrap_or(0.0);
            (p.value_si, slope)
        }
        JournalViscositySource::DensityTimesKinematic {
            density_property,
            kinematic_property,
        } => {
            let rho = block.parameter(density_property).ok_or_else(|| {
                JournalBearingError::CardQuery(format!("missing resolved `{density_property}`"))
            })?;
            let nu = block.parameter(kinematic_property).ok_or_else(|| {
                JournalBearingError::CardQuery(format!("missing resolved `{kinematic_property}`"))
            })?;
            let drho = rho
                .axis_sensitivity
                .get(temperature_axis)
                .copied()
                .unwrap_or(0.0);
            let dnu = nu
                .axis_sensitivity
                .get(temperature_axis)
                .copied()
                .unwrap_or(0.0);
            (
                rho.value_si * nu.value_si,
                drho * nu.value_si + rho.value_si * dnu,
            )
        }
    };
    if !(mu.is_finite() && mu > 0.0 && dmu_dt.is_finite()) {
        return Err(JournalBearingError::Invalid {
            field: "dynamic_viscosity",
            detail: format!("resolved invalid mu={mu}, dmu/dT={dmu_dt}"),
        });
    }
    Ok((mu, dmu_dt))
}

impl Component for JournalBearing {
    type State = ();
    type Error = JournalBearingError;

    const STATE_CHARTER: Option<StateIdentityCharterV2> = Some(StateIdentityCharterV2 {
        owner: "fs-tribo::journal::component::JournalBearing",
        state_family: "stateless-journal-bearing",
        schema_grammar: "empty stateless journal bearing marker",
        codec_grammar: "0 u64 words",
        codec_version: 1,
    });

    fn encode_state(&self, (): &(), _words: &mut Vec<u64>) -> bool {
        true
    }

    fn decode_state(&self, words: &[u64]) -> Option<()> {
        words.is_empty().then_some(())
    }

    fn identity_words(&self, words: &mut Vec<u64>) {
        words.push(u64::from_le_bytes(*b"jbear001"));
        words.push(self.geometry.inner_radius_m.to_bits());
        words.push(self.geometry.outer_radius_m.to_bits());
        words.push(self.geometry.length_m.to_bits());
        words.push(self.eccentricity_ratio.to_bits());
        match &self.backing {
            ViscosityBacking::Constant { mu_pa_s } => {
                words.push(0);
                words.push(mu_pa_s.to_bits());
            }
            ViscosityBacking::LiveCard {
                card,
                temperature_axis,
                ..
            } => {
                words.push(1);
                for &b in card.content_hash().as_bytes() {
                    words.push(u64::from(b));
                }
                words.push(temperature_axis.len() as u64);
                for &b in temperature_axis.as_bytes() {
                    words.push(u64::from(b));
                }
            }
        }
    }

    fn ports(&self) -> &[PortSpec] {
        &self.ports
    }

    fn class(&self) -> Class {
        Class::Smooth
    }

    fn end_of_step(&self, _port: usize) -> EndOfStep {
        EndOfStep::Midpoint
    }

    fn output_input_mask(&self, _output_port: usize) -> u64 {
        if self.is_temperature_dependent() {
            0b111
        } else {
            0b011
        }
    }

    fn output_nonlinear_mask(&self, output_port: usize) -> u64 {
        if self.is_temperature_dependent() {
            0b111
        } else if output_port == 2 {
            0b011
        } else {
            0
        }
    }

    fn stored_energy_j(&self, (): &()) -> Result<f64, JournalBearingError> {
        Ok(0.0)
    }

    fn propose(
        &self,
        (): &(),
        dt_s: f64,
        inputs: &[f64],
        (): &mut (),
        outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<Proposal, JournalBearingError> {
        cx.checkpoint().map_err(|_| JournalBearingError::Cancelled)?;
        if outputs.len() != 3 {
            return Err(JournalBearingError::Invalid {
                field: "outputs",
                detail: format!("expected 3 outputs, got {}", outputs.len()),
            });
        }
        let (omega_a, omega_b, kelvin) = self.parse_inputs(dt_s, inputs)?;
        let (mu, _) = self.viscosity_and_slope(kelvin)?;
        let d_omega = omega_a - omega_b;
        let coeff = self.torque_factor_m3 * mu;
        let torque = coeff * d_omega;
        let power_w = torque * d_omega;
        let dissipated_j = power_w * dt_s;
        let entropy_j_per_k = dissipated_j / kelvin;
        if !(torque.is_finite()
            && power_w.is_finite()
            && dissipated_j.is_finite()
            && dissipated_j >= 0.0
            && entropy_j_per_k.is_finite())
        {
            return Err(JournalBearingError::Invalid {
                field: "journal_response",
                detail: format!("non-finite response torque={torque}, power={power_w}"),
            });
        }
        outputs[0] = torque;
        outputs[1] = -torque;
        outputs[2] = -power_w;
        let scale = (torque * omega_a * dt_s).abs()
            + (torque * omega_b * dt_s).abs()
            + dissipated_j;
        Ok(Proposal::Step(Receipt {
            stored_change_j: 0.0,
            dissipated_j,
            numerical_loss_j: 0.0,
            entropy_generated_j_per_k: entropy_j_per_k,
            energy_tolerance_j: 64.0 * f64::EPSILON * scale,
            residual: 0.0,
            tolerance: 0.0,
        }))
    }
}

impl PortTangent for JournalBearing {
    fn jvp(
        &self,
        (): &(),
        dt_s: f64,
        inputs: &[f64],
        d_inputs: &[f64],
        d_outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), JournalBearingError> {
        cx.checkpoint().map_err(|_| JournalBearingError::Cancelled)?;
        if d_inputs.len() != 3 || d_outputs.len() != 3 {
            return Err(JournalBearingError::Invalid {
                field: "tangent",
                detail: format!(
                    "expected len 3, got d_inputs={} d_outputs={}",
                    d_inputs.len(),
                    d_outputs.len()
                ),
            });
        }
        for &v in d_inputs {
            if !v.is_finite() {
                return Err(JournalBearingError::Invalid {
                    field: "d_inputs",
                    detail: format!("non-finite tangent input {v}"),
                });
            }
        }
        let (omega_a, omega_b, kelvin) = self.parse_inputs(dt_s, inputs)?;
        let (mu, dmu_dt) = self.viscosity_and_slope(kelvin)?;
        let d_omega = omega_a - omega_b;
        let d_domega = d_inputs[0] - d_inputs[1];
        let d_t = d_inputs[2];
        let k = self.torque_factor_m3;
        let d_torque = k * (mu * d_domega + dmu_dt * d_omega * d_t);
        let d_heat = -k * (2.0 * mu * d_omega * d_domega + dmu_dt * d_omega * d_omega * d_t);
        d_outputs[0] = d_torque;
        d_outputs[1] = -d_torque;
        d_outputs[2] = d_heat;
        Ok(())
    }

    fn vjp(
        &self,
        (): &(),
        dt_s: f64,
        inputs: &[f64],
        bar_outputs: &[f64],
        bar_inputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), JournalBearingError> {
        cx.checkpoint().map_err(|_| JournalBearingError::Cancelled)?;
        if bar_outputs.len() != 3 || bar_inputs.len() != 3 {
            return Err(JournalBearingError::Invalid {
                field: "tangent",
                detail: format!(
                    "expected len 3, got bar_outputs={} bar_inputs={}",
                    bar_outputs.len(),
                    bar_inputs.len()
                ),
            });
        }
        for &v in bar_outputs {
            if !v.is_finite() {
                return Err(JournalBearingError::Invalid {
                    field: "bar_outputs",
                    detail: format!("non-finite adjoint input {v}"),
                });
            }
        }
        let (omega_a, omega_b, kelvin) = self.parse_inputs(dt_s, inputs)?;
        let (mu, dmu_dt) = self.viscosity_and_slope(kelvin)?;
        let d_omega = omega_a - omega_b;
        let k = self.torque_factor_m3;
        let bar_tau = bar_outputs[0] - bar_outputs[1];
        let bar_heat = bar_outputs[2];
        let bar_domega = k * mu * (bar_tau - 2.0 * d_omega * bar_heat);
        let bar_t = k * dmu_dt * (d_omega * bar_tau - d_omega * d_omega * bar_heat);
        bar_inputs[0] = bar_domega;
        bar_inputs[1] = -bar_domega;
        bar_inputs[2] = bar_t;
        Ok(())
    }
}

impl StageResidual for JournalBearing {
    fn unknowns(&self) -> usize {
        0
    }

    fn initial_guess(
        &self,
        (): &(),
        dt_s: f64,
        inputs: &[f64],
        z: &mut [f64],
    ) -> Result<(), JournalBearingError> {
        if !z.is_empty() {
            return Err(JournalBearingError::Invalid {
                field: "z",
                detail: format!("expected 0 stage unknowns, got {}", z.len()),
            });
        }
        let (_, _, kelvin) = self.parse_inputs(dt_s, inputs)?;
        let _ = self.viscosity_and_slope(kelvin)?;
        Ok(())
    }

    fn residual(
        &self,
        (): &(),
        dt_s: f64,
        inputs: &[f64],
        z: &[f64],
        r: &mut [f64],
        outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), JournalBearingError> {
        if !z.is_empty() || !r.is_empty() {
            return Err(JournalBearingError::Invalid {
                field: "z",
                detail: format!("expected 0 stage unknowns, got {}", z.len()),
            });
        }
        let mut scratch = ();
        let _ = self.propose(&(), dt_s, inputs, &mut scratch, outputs, cx)?;
        Ok(())
    }

    fn jvp_z(
        &self,
        (): &(),
        _dt_s: f64,
        _inputs: &[f64],
        _z: &[f64],
        _dz: &[f64],
        _dr: &mut [f64],
        d_outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), JournalBearingError> {
        cx.checkpoint().map_err(|_| JournalBearingError::Cancelled)?;
        d_outputs.fill(0.0);
        Ok(())
    }

    fn vjp_z(
        &self,
        (): &(),
        _dt_s: f64,
        _inputs: &[f64],
        _z: &[f64],
        _bar_r: &[f64],
        _bar_outputs: &[f64],
        _bar_z: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), JournalBearingError> {
        cx.checkpoint().map_err(|_| JournalBearingError::Cancelled)?;
        Ok(())
    }

    fn accept(
        &self,
        (): &(),
        dt_s: f64,
        inputs: &[f64],
        z: &[f64],
        new: &mut (),
        cx: &Cx<'_>,
    ) -> Result<Receipt, JournalBearingError> {
        if !z.is_empty() {
            return Err(JournalBearingError::Invalid {
                field: "z",
                detail: format!("expected 0 stage unknowns, got {}", z.len()),
            });
        }
        let mut outputs = [0.0_f64; 3];
        match self.propose(&(), dt_s, inputs, new, &mut outputs, cx)? {
            Proposal::Step(receipt) => Ok(receipt),
            Proposal::Shorten { dt_s } => Err(JournalBearingError::Invalid {
                field: "shorten",
                detail: format!("unexpected shorten request {dt_s}"),
            }),
        }
    }
}
