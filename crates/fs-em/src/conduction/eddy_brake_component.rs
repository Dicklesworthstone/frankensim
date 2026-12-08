//! Executable [`fs_ports::component::Component`] adapter for a 2-D FEEC
//! motional eddy-current brake ([`EddyCurrentBrake`]).
//!
//! # First-principles 2-D FEEC derivation
//!
//! A conducting plate (`L_x x L_y x h`, uniform live scalar conductivity
//! `sigma(T)`) moves at speed `v` along `x` through a localized normal
//! magnetic field `B_z(x, y)` (pole footprint `pole_length_x_m x pole_width_y_m`)
//! in the low-magnetic-Reynolds-number regime (`Rm = mu_0 * sigma * h * v << 1`).
//! Charge continuity with insulating outer edges requires
//!
//! ```text
//! div( sigma(T) * (-grad V + u x B) ) = 0   in Omega,   n . J = 0   on dOmega.
//! ```
//!
//! Because `sigma(T)` is spatially uniform and cancels from the homogeneous
//! boundary-value problem, `V = v * V_unit(x, y)` is strictly linear in `v`
//! and independent of `sigma(T)`. At construction, [`EddyCurrentBrake`] solves
//! [`super::PlanarConduction::solve_with_motion`] ONCE on a structured 2-D
//! triangle mesh of the plate at unit conductivity (`sigma_unit = 1 S/m`) and
//! unit speed (`v_unit = 1 m/s`) to obtain the exact FEEC geometric braking
//! factor
//!
//! ```text
//! G_em = h * integral_Omega | -grad V_unit + e_x x B |^2 dA   [T^2 * m^3]
//! ```
//!
//! and the emergent dimensionless Smythe/Cadwell return-path efficiency
//! `alpha_feec = G_em / (B_z^2 * A_pole * h) in [0, 1]` directly from the PDE
//! (with zero fitted constants). The resulting port law is:
//!
//! - Translational (`EddyMotionKind::Translational`):
//!   `F = G_em * sigma(T) * (v_a - v_b)`, `P_joule = F * (v_a - v_b) >= 0`.
//! - Rotational (`EddyMotionKind::Rotational { effective_radius_m: r_p }`):
//!   `tau = (G_em * r_p^2) * sigma(T) * (omega_a - omega_b)`,
//!   `P_joule = tau * (omega_a - omega_b) >= 0`.
//!
//! Ports, in order:
//! - `a`: power port (`FlowIn`, `v_a` or `omega_a` -> `+F` or `+tau`)
//! - `b`: power port (`FlowIn`, `v_b` or `omega_b` -> `-F` or `-tau`)
//! - `heat`: thermal port (`EffortIn`, live plate temperature `T` [K] -> `-P_joule` [W])
//!
//! When backed by an immutable [`MaterialCard`] through
//! [`ComponentParameterBlock`], every proposal refreshes `sigma(T)` (from
//! `electrical_conductivity` or `1 / electrical_resistivity`) and its exact
//! derivative `d(sigma)/dT` at the live port temperature `T`, refusing loudly
//! outside the card's declared temperature validity domain.
//!
//! No claim: high-magnetic-Reynolds-number inductive armature reaction (`Rm >= 1`),
//! skin-depth attenuation at high frequency, Hall effect, spatial temperature
//! gradients across the plate, or moving-mesh pole entry/exit transients.

#![deny(unsafe_code)]

use core::fmt;
use core::num::NonZeroUsize;
use std::sync::Arc;

use fs_evidence::ValidityDomain;
use fs_exec::Cx;
use fs_exec::solver::snapshot_v2::StateIdentityCharterV2;
use fs_feec::weighted::WeightedAssemblyLimits;
use fs_matdb::{
    ClaimSet, InterpolationPolicy, MaterialCard, MaterialStateId, PropertyClaim, PropertyKey,
    PropertyValue, Provenance, QueryPoint, UncertaintyModel,
};
use fs_material::conductor::{
    ELECTRICAL_CONDUCTIVITY_DIMS, ELECTRICAL_CONDUCTIVITY_PROPERTY, ElectricalPropertyBasis,
    resolve_conductor_state_with_basis,
};
use fs_material::graph::{ComponentParameterBlock, LiveAxisCurve};
use fs_material::state_point::{
    MaterialPropertySelection, MaterialStatePointError, ScalarAdmissibility,
    ScalarPropertyRequirement,
};
use fs_ports::component::{
    Class, Component, EndOfStep, PortRole, PortSpec, PortTangent, Proposal, Receipt, StageResidual,
};
use fs_ports::{PortKind, StableId};
use fs_rep_mesh::{Metric2, TriComplex2};
use fs_solver::CheckedCgConfig;

use super::motion::ConductionMotion;
use super::{ConductionControls, ConductionError, PlanarConduction};

/// Motion kinematics of an [`EddyCurrentBrake`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum EddyMotionKind {
    /// Linear sliding plate/rail (`MechanicalForceVelocity`).
    Translational,
    /// Spinning disk/drum passing a magnet pole centered at `effective_radius_m`
    /// (`RotationalTorqueAngularVelocity`).
    Rotational {
        /// Effective radial lever arm of the magnetic pole footprint [m].
        effective_radius_m: f64,
    },
}

/// Geometry, magnet pole footprint, and 2-D FEEC discretization for
/// [`EddyCurrentBrake`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EddyBrakeConfig {
    /// Conducting plate length along the direction of motion `x` [m].
    pub plate_length_x_m: f64,
    /// Conducting plate width transverse to motion `y` [m].
    pub plate_width_y_m: f64,
    /// Out-of-plane plate thickness `h` [m].
    pub thickness_m: f64,
    /// Magnetic pole footprint length along `x` (`<= plate_length_x_m`) [m].
    pub pole_length_x_m: f64,
    /// Magnetic pole footprint width along `y` (`<= plate_width_y_m`) [m].
    pub pole_width_y_m: f64,
    /// Normal magnetic flux density `B_z` inside the pole footprint [T].
    pub flux_density_t: f64,
    /// Number of structured grid cells along `x` (`>= 2`).
    pub nx: usize,
    /// Number of structured grid cells along `y` (`>= 2`).
    pub ny: usize,
    /// Translational or rotational port kinematics.
    pub motion: EddyMotionKind,
}

/// Typed refusal surface for [`EddyCurrentBrake`].
#[derive(Debug)]
pub enum EddyBrakeError {
    /// Underlying `fs-em` 2-D FEEC conduction/motion solver refusal.
    Feec(ConductionError),
    /// Material card query, domain exit, or axis mismatch refusal.
    CardQuery(String),
    /// Invalid parameter, mesh dimension, or non-finite input/output.
    Invalid {
        /// Offending parameter or field name.
        field: &'static str,
        /// Human-readable reason.
        detail: String,
    },
    /// Non-positive or non-finite heat-port temperature.
    Temperature {
        /// Temperature received on the `heat` port [K].
        kelvin: f64,
    },
    /// Cooperative cancellation observed through `Cx`.
    Cancelled,
}

impl fmt::Display for EddyBrakeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Feec(err) => write!(f, "eddy-current brake FEEC solve refused: {err:?}"),
            Self::CardQuery(detail) => {
                write!(f, "eddy-current brake material card refused: {detail}")
            }
            Self::Invalid { field, detail } => {
                write!(f, "eddy-current brake invalid `{field}`: {detail}")
            }
            Self::Temperature { kelvin } => {
                write!(f, "eddy-current brake requires T > 0 K, got {kelvin}")
            }
            Self::Cancelled => write!(f, "eddy-current brake step cancelled"),
        }
    }
}

impl std::error::Error for EddyBrakeError {}

impl From<ConductionError> for EddyBrakeError {
    fn from(value: ConductionError) -> Self {
        Self::Feec(value)
    }
}

#[derive(Clone, Debug)]
enum ConductivityBacking {
    Constant {
        sigma_s_m: f64,
    },
    LiveCard {
        card: Arc<MaterialCard>,
        block: ComponentParameterBlock,
        temperature_axis: String,
        property: String,
        basis: ElectricalPropertyBasis,
        selection: MaterialPropertySelection,
        fast: Option<LiveAxisCurve>,
    },
}

/// 2-D FEEC motional eddy-current brake [`Component`] with optional live
/// card-backed `sigma(T)` thermal coupling.
#[derive(Clone, Debug)]
pub struct EddyCurrentBrake {
    config: EddyBrakeConfig,
    /// Exact 2-D FEEC geometric braking factor `G_em` [T^2 * m^3] computed by
    /// `PlanarConduction::solve_with_motion` at unit conductivity and unit speed.
    feec_braking_factor_t2_m3: f64,
    /// Effective port coefficient (`G_em` for translational, `G_em * r_p^2` for rotational).
    port_factor: f64,
    /// Emergent dimensionless return-path efficiency `G_em / (B^2 * A_pole * h)`.
    return_path_factor: f64,
    /// Residual `|P_joule + P_mech|` of the construction-time 2-D FEEC solve [W].
    feec_power_balance_residual_w: f64,
    backing: ConductivityBacking,
    ports: [PortSpec; 3],
}

fn validate_config(cfg: &EddyBrakeConfig) -> Result<(), EddyBrakeError> {
    let check_pos = |field: &'static str, v: f64| {
        if !(v.is_finite() && v > 0.0) {
            return Err(EddyBrakeError::Invalid {
                field,
                detail: format!("must be positive finite, got {v}"),
            });
        }
        Ok(())
    };
    check_pos("plate_length_x_m", cfg.plate_length_x_m)?;
    check_pos("plate_width_y_m", cfg.plate_width_y_m)?;
    check_pos("thickness_m", cfg.thickness_m)?;
    check_pos("pole_length_x_m", cfg.pole_length_x_m)?;
    check_pos("pole_width_y_m", cfg.pole_width_y_m)?;
    if cfg.pole_length_x_m > cfg.plate_length_x_m * (1.0 + 1.0e-12) {
        return Err(EddyBrakeError::Invalid {
            field: "pole_length_x_m",
            detail: format!(
                "pole length {} m exceeds plate length {} m",
                cfg.pole_length_x_m, cfg.plate_length_x_m
            ),
        });
    }
    if cfg.pole_width_y_m > cfg.plate_width_y_m * (1.0 + 1.0e-12) {
        return Err(EddyBrakeError::Invalid {
            field: "pole_width_y_m",
            detail: format!(
                "pole width {} m exceeds plate width {} m",
                cfg.pole_width_y_m, cfg.plate_width_y_m
            ),
        });
    }
    if !(cfg.flux_density_t.is_finite() && cfg.flux_density_t != 0.0) {
        return Err(EddyBrakeError::Invalid {
            field: "flux_density_t",
            detail: format!("must be finite and non-zero, got {}", cfg.flux_density_t),
        });
    }
    if cfg.nx < 2 || cfg.ny < 2 {
        return Err(EddyBrakeError::Invalid {
            field: "mesh_resolution",
            detail: format!("nx={} and ny={} must both be >= 2", cfg.nx, cfg.ny),
        });
    }
    if cfg.nx.saturating_mul(cfg.ny) > 4096 {
        return Err(EddyBrakeError::Invalid {
            field: "mesh_resolution",
            detail: format!(
                "nx * ny = {} exceeds safety cap 4096 cells",
                cfg.nx.saturating_mul(cfg.ny)
            ),
        });
    }
    if let EddyMotionKind::Rotational { effective_radius_m } = cfg.motion {
        check_pos("effective_radius_m", effective_radius_m)?;
    }
    Ok(())
}

fn brake_ports(motion: EddyMotionKind) -> [PortSpec; 3] {
    let kind = match motion {
        EddyMotionKind::Translational => PortKind::MechanicalForceVelocity,
        EddyMotionKind::Rotational { .. } => PortKind::RotationalTorqueAngularVelocity,
    };
    let mech = |name| {
        PortSpec::power(
            StableId::new(name).expect("static port name"),
            kind,
            PortRole::FlowIn,
            NonZeroUsize::MIN,
        )
        .expect("scalar mechanical power port")
    };
    [
        mech("a"),
        mech("b"),
        PortSpec::heat(
            StableId::new("heat").expect("static port name"),
            PortRole::EffortIn,
        )
        .expect("thermal outlet"),
    ]
}

fn unit_conductor_state() -> Result<fs_material::conductor::ResolvedConductorState, EddyBrakeError> {
    let mut claims = ClaimSet::new();
    claims
        .insert_claim(PropertyClaim {
            key: PropertyKey::new(
                ELECTRICAL_CONDUCTIVITY_PROPERTY,
                ELECTRICAL_CONDUCTIVITY_DIMS,
            ),
            value: PropertyValue::Scalar {
                value: 1.0,
                dims: ELECTRICAL_CONDUCTIVITY_DIMS,
            },
            validity: ValidityDomain::unconstrained(),
            interpolation: InterpolationPolicy::ConstantWithinValidity,
            uncertainty: UncertaintyModel::Unstated,
            observations: Vec::new(),
            provenance: Provenance {
                source: "dimensionless unit-conductivity basis for linear FEEC geometry factor"
                    .to_owned(),
                license: "internal-basis".to_owned(),
                artifact: None,
            },
        })
        .map_err(|e| EddyBrakeError::CardQuery(format!("unit basis claim: {e}")))?;
    let card = MaterialCard::assemble(
        MaterialStateId {
            chemistry: "unit-conductivity-basis".to_owned(),
            phase: "solid".to_owned(),
            process: "feec-geometry".to_owned(),
            revision: 0,
        },
        claims,
        Vec::new(),
    )
    .map_err(|e| EddyBrakeError::CardQuery(format!("unit basis card: {e}")))?;
    resolve_conductor_state_with_basis(
        &card,
        &QueryPoint::new(),
        MaterialPropertySelection::SingleClaimOnly,
        ElectricalPropertyBasis::Conductivity,
    )
    .map_err(|e| EddyBrakeError::CardQuery(format!("unit basis state: {e}")))
}

/// Solve the 2-D FEEC motional eddy-current PDE `div(-grad V + e_x x B) = 0`
/// on the structured plate mesh to extract `(G_em, return_path_factor, power_balance_residual_w)`.
///
/// Exploits exact odd `y`-symmetry (`B_z(x, -y) = B_z(x, y)` => `u x B = (0, -B_z)`
/// is even in `y` => `V(x, -y) = -V(x, y)` => `V(x, 0) = 0` identically on the
/// horizontal symmetry midline) by solving the upper half-plate
/// `[-L_x/2, +L_x/2] x [0, +L_y/2]` with exact `V = 0` along the `y = 0`
/// exterior edge chain and homogeneous insulating outer edges, then doubling
/// the recovered Joule and mechanical powers.
fn solve_feec_geometry_factor(cfg: &EddyBrakeConfig) -> Result<(f64, f64, f64), EddyBrakeError> {
    let nx = cfg.nx;
    let ny_half = cfg.ny.div_ceil(2).max(2);
    let dx = cfg.plate_length_x_m / (nx as f64);
    let dy = (0.5 * cfg.plate_width_y_m) / (ny_half as f64);
    let x0 = -0.5 * cfg.plate_length_x_m;

    let mut vertices = Vec::with_capacity((nx + 1) * (ny_half + 1));
    for iy in 0..=ny_half {
        let y = (iy as f64) * dy;
        for ix in 0..=nx {
            let x = x0 + (ix as f64) * dx;
            vertices.push([x, y]);
        }
    }
    let idx = |ix: usize, iy: usize| (iy * (nx + 1) + ix) as u32;
    let mut triangles: Vec<[u32; 3]> = Vec::with_capacity(2 * nx * ny_half);
    let mut bz = Vec::with_capacity(2 * nx * ny_half);
    let half_px = 0.5 * cfg.pole_length_x_m;
    let half_py = 0.5 * cfg.pole_width_y_m;

    for iy in 0..ny_half {
        for ix in 0..nx {
            let v00 = idx(ix, iy);
            let v10 = idx(ix + 1, iy);
            let v11 = idx(ix + 1, iy + 1);
            let v01 = idx(ix, iy + 1);
            // Alternate cell diagonals for symmetric x/y isotropy.
            let pair = if (ix + iy).is_multiple_of(2) {
                [[v00, v10, v11], [v00, v11, v01]]
            } else {
                [[v00, v10, v01], [v10, v11, v01]]
            };
            for tri in pair {
                let cx = (vertices[tri[0] as usize][0]
                    + vertices[tri[1] as usize][0]
                    + vertices[tri[2] as usize][0])
                    / 3.0;
                let cy = (vertices[tri[0] as usize][1]
                    + vertices[tri[1] as usize][1]
                    + vertices[tri[2] as usize][1])
                    / 3.0;
                let in_pole = cx.abs() <= half_px + 1.0e-15 && cy <= half_py + 1.0e-15;
                triangles.push(tri);
                bz.push(if in_pole { cfg.flux_density_t } else { 0.0 });
            }
        }
    }

    let n_tris = triangles.len();
    let n_verts = vertices.len();
    let mesh = TriComplex2::from_indexed_triangles(
        "eddy-current-brake-plate-half",
        vertices,
        triangles,
        Metric2::planar(cfg.thickness_m).map_err(|e| EddyBrakeError::Invalid {
            field: "thickness_m",
            detail: format!("planar metric refused: {e:?}"),
        })?,
    )
    .map_err(|e| EddyBrakeError::Invalid {
        field: "mesh",
        detail: format!("plate TriComplex2 refused: {e:?}"),
    })?;

    let unit = unit_conductor_state()?;
    let limits = WeightedAssemblyLimits {
        max_cells: n_tris.max(16),
        max_dofs: mesh.vertices().len().max(mesh.edges().len()).max(16),
        max_triplets: (n_tris * 9).max(256),
    };
    let problem = PlanarConduction::new(mesh, vec![unit; n_tris], limits, &mut || false)?;
    let velocity = vec![[1.0, 0.0]; n_tris];
    let ideal_g =
        cfg.flux_density_t * cfg.flux_density_t * cfg.pole_length_x_m * cfg.pole_width_y_m * cfg.thickness_m;
    let controls = ConductionControls {
        linear: CheckedCgConfig {
            tolerance: 1.0e-12,
            max_iterations: (n_verts * 4).max(500),
            max_corrections: 4,
        },
        current_tolerance_a: 1.0e-9 * ideal_g.sqrt().max(1.0),
        power_tolerance_w: 1.0e-9 * ideal_g.max(1.0),
    };
    // Exact odd-symmetry equipotential V(x, 0) = 0 along the y = 0 midline edge chain.
    let midline_bc: Vec<(usize, f64)> = (0..=nx).map(|ix| (ix, 0.0)).collect();
    let field = problem.solve_with_motion(
        &midline_bc,
        &[],
        ConductionMotion {
            velocity_m_s: &velocity,
            normal_flux_density_t: &bz,
        },
        controls,
        &mut || false,
    )?;

    let g_em = 2.0 * field.joule_power_w();
    let p_mech = 2.0 * field.mechanical_power_w();
    let balance_res = (g_em + p_mech).abs();
    if !(g_em.is_finite() && g_em >= 0.0 && balance_res.is_finite()) {
        return Err(EddyBrakeError::Invalid {
            field: "feec_braking_factor",
            detail: format!("non-finite or negative FEEC Joule power {g_em}"),
        });
    }
    if balance_res > 1.0e-6 * g_em.max(ideal_g).max(1.0e-12) {
        return Err(EddyBrakeError::Invalid {
            field: "feec_power_balance",
            detail: format!("FEEC Lorentz-Joule mismatch: |{g_em} + {p_mech}| = {balance_res}"),
        });
    }
    let alpha = if ideal_g > 0.0 { g_em / ideal_g } else { 0.0 };
    Ok((g_em, alpha, balance_res))
}

fn map_sp_err(err: MaterialStatePointError) -> EddyBrakeError {
    EddyBrakeError::CardQuery(format!("{err}"))
}

impl EddyCurrentBrake {
    /// Build an eddy-current brake with constant scalar conductivity
    /// `conductivity_s_m` [S/m], solving the 2-D FEEC motional conduction PDE
    /// once at construction.
    ///
    /// Declares `output_input_mask = 0b011` and linear mechanical ports so the
    /// composition driver caches its linear core (`linear_core_cached = true`)
    /// with zero warm heap allocations.
    ///
    /// # Errors
    /// Returns [`EddyBrakeError`] if geometry, magnetic flux, conductivity, or
    /// the 2-D FEEC solve is invalid.
    pub fn constant(
        config: EddyBrakeConfig,
        conductivity_s_m: f64,
    ) -> Result<Self, EddyBrakeError> {
        validate_config(&config)?;
        if !(conductivity_s_m.is_finite() && conductivity_s_m > 0.0) {
            return Err(EddyBrakeError::Invalid {
                field: "conductivity_s_m",
                detail: format!("must be positive finite, got {conductivity_s_m}"),
            });
        }
        let (g_em, alpha, balance_res) = solve_feec_geometry_factor(&config)?;
        let port_factor = match config.motion {
            EddyMotionKind::Translational => g_em,
            EddyMotionKind::Rotational { effective_radius_m } => {
                g_em * effective_radius_m * effective_radius_m
            }
        };
        Ok(Self {
            config,
            feec_braking_factor_t2_m3: g_em,
            port_factor,
            return_path_factor: alpha,
            feec_power_balance_residual_w: balance_res,
            backing: ConductivityBacking::Constant {
                sigma_s_m: conductivity_s_m,
            },
            ports: brake_ports(config.motion),
        })
    }

    /// Build an eddy-current brake whose scalar conductivity `sigma(T)` (or
    /// `1 / rho(T)`) is refreshed live from `card` at the `heat` port's
    /// temperature via [`ComponentParameterBlock`].
    ///
    /// # Errors
    /// Returns [`EddyBrakeError`] if geometry, FEEC solve, or initial card
    /// resolution fails.
    #[allow(clippy::too_many_arguments)]
    pub fn from_card(
        component_id: impl Into<String>,
        config: EddyBrakeConfig,
        card: Arc<MaterialCard>,
        reference_point: &QueryPoint,
        temperature_axis: Option<String>,
        property: impl Into<String>,
        basis: ElectricalPropertyBasis,
        selection: MaterialPropertySelection,
    ) -> Result<Self, EddyBrakeError> {
        validate_config(&config)?;
        let property = property.into();
        let req = ScalarPropertyRequirement::try_new(
            &property,
            basis.dimensions(),
            ScalarAdmissibility::StrictlyPositive,
        )
        .map_err(map_sp_err)?;
        let block = ComponentParameterBlock::from_material_card(
            component_id,
            &card,
            reference_point,
            &[req],
            selection.clone(),
        )
        .map_err(map_sp_err)?;

        let (g_em, alpha, balance_res) = solve_feec_geometry_factor(&config)?;
        let port_factor = match config.motion {
            EddyMotionKind::Translational => g_em,
            EddyMotionKind::Rotational { effective_radius_m } => {
                g_em * effective_radius_m * effective_radius_m
            }
        };

        let backing = match temperature_axis {
            Some(axis) => {
                if !reference_point.axes().contains_key(&axis) {
                    return Err(EddyBrakeError::CardQuery(format!(
                        "reference query point is missing temperature axis `{axis}`"
                    )));
                }
                let fast = block.prepare_live_axis(&card, &property, &axis, &selection);
                ConductivityBacking::LiveCard {
                    card,
                    block,
                    temperature_axis: axis,
                    property,
                    basis,
                    selection,
                    fast,
                }
            }
            None => {
                let raw = block
                    .parameter(&property)
                    .ok_or_else(|| {
                        EddyBrakeError::CardQuery(format!("missing resolved `{property}`"))
                    })?
                    .value_si;
                let sigma = match basis {
                    ElectricalPropertyBasis::Conductivity => raw,
                    ElectricalPropertyBasis::Resistivity => raw.recip(),
                };
                if !(sigma.is_finite() && sigma > 0.0) {
                    return Err(EddyBrakeError::Invalid {
                        field: "conductivity_s_m",
                        detail: format!("resolved invalid sigma={sigma}"),
                    });
                }
                ConductivityBacking::Constant { sigma_s_m: sigma }
            }
        };

        Ok(Self {
            config,
            feec_braking_factor_t2_m3: g_em,
            port_factor,
            return_path_factor: alpha,
            feec_power_balance_residual_w: balance_res,
            backing,
            ports: brake_ports(config.motion),
        })
    }

    /// Declared brake geometry, pole footprint, flux density, and mesh config.
    #[must_use]
    pub const fn config(&self) -> &EddyBrakeConfig {
        &self.config
    }

    /// Exact 2-D FEEC geometric braking factor `G_em` [T^2 * m^3] computed by
    /// `PlanarConduction::solve_with_motion`.
    #[must_use]
    pub const fn feec_braking_factor_t2_m3(&self) -> f64 {
        self.feec_braking_factor_t2_m3
    }

    /// Effective port braking factor (`G_em` for translational, `G_em * r_p^2`
    /// for rotational).
    #[must_use]
    pub const fn port_factor(&self) -> f64 {
        self.port_factor
    }

    /// Emergent dimensionless return-path efficiency `alpha = G_em / (B^2 * A_pole * h)`.
    #[must_use]
    pub const fn return_path_factor(&self) -> f64 {
        self.return_path_factor
    }

    /// Lorentz-vs-Joule power balance residual from the construction-time 2-D
    /// FEEC solve [W].
    #[must_use]
    pub const fn feec_power_balance_residual_w(&self) -> f64 {
        self.feec_power_balance_residual_w
    }

    /// Whether conductivity is refreshed live from a material card at `T`.
    #[must_use]
    pub const fn is_temperature_dependent(&self) -> bool {
        matches!(self.backing, ConductivityBacking::LiveCard { .. })
    }

    /// Evaluate `(sigma_s_m, dsigma_dt_s_m_per_k)` at live temperature `kelvin` [K].
    ///
    /// # Errors
    /// Returns [`EddyBrakeError`] when `kelvin <= 0`, non-finite, or outside
    /// the bound card's declared validity domain.
    pub fn conductivity_and_slope(&self, kelvin: f64) -> Result<(f64, f64), EddyBrakeError> {
        if !(kelvin.is_finite() && kelvin > 0.0) {
            return Err(EddyBrakeError::Temperature { kelvin });
        }
        match &self.backing {
            ConductivityBacking::Constant { sigma_s_m } => Ok((*sigma_s_m, 0.0)),
            ConductivityBacking::LiveCard {
                card,
                block,
                temperature_axis,
                property,
                basis,
                selection,
                fast,
            } => {
                if let Some(curve) = fast
                    && let Some((raw, draw_dt)) = curve.evaluate(kelvin)
                {
                    let (sigma, dsigma_dt) = match basis {
                        ElectricalPropertyBasis::Conductivity => (raw, draw_dt),
                        ElectricalPropertyBasis::Resistivity => {
                            let inv = raw.recip();
                            (inv, -draw_dt * inv * inv)
                        }
                    };
                    if sigma.is_finite() && sigma > 0.0 && dsigma_dt.is_finite() {
                        return Ok((sigma, dsigma_dt));
                    }
                }
                let live_point = block
                    .query_point
                    .clone()
                    .with(temperature_axis, kelvin)
                    .map_err(|e| EddyBrakeError::CardQuery(format!("{e}")))?;
                let refreshed = block
                    .refresh_material(card, &live_point, selection.clone())
                    .map_err(map_sp_err)?;
                let param = refreshed.parameter(property).ok_or_else(|| {
                    EddyBrakeError::CardQuery(format!("missing resolved `{property}`"))
                })?;
                let raw = param.value_si;
                let draw_dt = param
                    .axis_sensitivity
                    .get(temperature_axis)
                    .copied()
                    .unwrap_or(0.0);
                let (sigma, dsigma_dt) = match basis {
                    ElectricalPropertyBasis::Conductivity => (raw, draw_dt),
                    ElectricalPropertyBasis::Resistivity => {
                        let inv = raw.recip();
                        (inv, -draw_dt * inv * inv)
                    }
                };
                if !(sigma.is_finite() && sigma > 0.0 && dsigma_dt.is_finite()) {
                    return Err(EddyBrakeError::Invalid {
                        field: "conductivity",
                        detail: format!("resolved invalid sigma={sigma}, dsigma/dT={dsigma_dt}"),
                    });
                }
                Ok((sigma, dsigma_dt))
            }
        }
    }

    fn parse_inputs(
        &self,
        dt_s: f64,
        inputs: &[f64],
    ) -> Result<(f64, f64, f64), EddyBrakeError> {
        if !(dt_s.is_finite() && dt_s > 0.0) {
            return Err(EddyBrakeError::Invalid {
                field: "dt_s",
                detail: format!("must be positive finite, got {dt_s}"),
            });
        }
        if inputs.len() != 3 {
            return Err(EddyBrakeError::Invalid {
                field: "inputs",
                detail: format!("expected 3 inputs, got {}", inputs.len()),
            });
        }
        for &v in inputs {
            if !v.is_finite() {
                return Err(EddyBrakeError::Invalid {
                    field: "inputs",
                    detail: format!("non-finite input {v}"),
                });
            }
        }
        let kelvin = inputs[2];
        if !(kelvin.is_finite() && kelvin > 0.0) {
            return Err(EddyBrakeError::Temperature { kelvin });
        }
        Ok((inputs[0], inputs[1], kelvin))
    }
}

impl Component for EddyCurrentBrake {
    type State = ();
    type Error = EddyBrakeError;

    const STATE_CHARTER: Option<StateIdentityCharterV2> = Some(StateIdentityCharterV2 {
        owner: "fs-em::conduction::eddy_brake_component::EddyCurrentBrake",
        state_family: "stateless-eddy-current-brake",
        schema_grammar: "empty stateless eddy-current brake marker",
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
        words.push(u64::from_le_bytes(*b"eddyb001"));
        words.push(self.config.plate_length_x_m.to_bits());
        words.push(self.config.plate_width_y_m.to_bits());
        words.push(self.config.thickness_m.to_bits());
        words.push(self.config.pole_length_x_m.to_bits());
        words.push(self.config.pole_width_y_m.to_bits());
        words.push(self.config.flux_density_t.to_bits());
        words.push(self.config.nx as u64);
        words.push(self.config.ny as u64);
        match self.config.motion {
            EddyMotionKind::Translational => words.push(0),
            EddyMotionKind::Rotational { effective_radius_m } => {
                words.push(1);
                words.push(effective_radius_m.to_bits());
            }
        }
        words.push(self.feec_braking_factor_t2_m3.to_bits());
        match &self.backing {
            ConductivityBacking::Constant { sigma_s_m } => {
                words.push(0);
                words.push(sigma_s_m.to_bits());
            }
            ConductivityBacking::LiveCard {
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

    fn stored_energy_j(&self, (): &()) -> Result<f64, EddyBrakeError> {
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
    ) -> Result<Proposal, EddyBrakeError> {
        cx.checkpoint().map_err(|_| EddyBrakeError::Cancelled)?;
        if outputs.len() != 3 {
            return Err(EddyBrakeError::Invalid {
                field: "outputs",
                detail: format!("expected 3 outputs, got {}", outputs.len()),
            });
        }
        let (u_a, u_b, kelvin) = self.parse_inputs(dt_s, inputs)?;
        let (sigma, _) = self.conductivity_and_slope(kelvin)?;
        let du = u_a - u_b;
        let effort = self.port_factor * sigma * du;
        let power_w = effort * du;
        let dissipated_j = power_w * dt_s;
        let entropy_j_per_k = dissipated_j / kelvin;
        if !(effort.is_finite()
            && power_w.is_finite()
            && dissipated_j.is_finite()
            && dissipated_j >= 0.0
            && entropy_j_per_k.is_finite())
        {
            return Err(EddyBrakeError::Invalid {
                field: "eddy_response",
                detail: format!("non-finite response effort={effort}, power={power_w}"),
            });
        }
        outputs[0] = effort;
        outputs[1] = -effort;
        outputs[2] = -power_w;
        let scale = (effort * u_a * dt_s).abs() + (effort * u_b * dt_s).abs() + dissipated_j;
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

impl PortTangent for EddyCurrentBrake {
    fn jvp(
        &self,
        (): &(),
        dt_s: f64,
        inputs: &[f64],
        d_inputs: &[f64],
        d_outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), EddyBrakeError> {
        cx.checkpoint().map_err(|_| EddyBrakeError::Cancelled)?;
        if d_inputs.len() != 3 || d_outputs.len() != 3 {
            return Err(EddyBrakeError::Invalid {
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
                return Err(EddyBrakeError::Invalid {
                    field: "d_inputs",
                    detail: format!("non-finite tangent input {v}"),
                });
            }
        }
        let (u_a, u_b, kelvin) = self.parse_inputs(dt_s, inputs)?;
        let (sigma, dsigma_dt) = self.conductivity_and_slope(kelvin)?;
        let du = u_a - u_b;
        let d_du = d_inputs[0] - d_inputs[1];
        let d_t = d_inputs[2];
        let k = self.port_factor;
        let d_effort = k * (sigma * d_du + dsigma_dt * du * d_t);
        let d_heat = -k * (2.0 * sigma * du * d_du + dsigma_dt * du * du * d_t);
        d_outputs[0] = d_effort;
        d_outputs[1] = -d_effort;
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
    ) -> Result<(), EddyBrakeError> {
        cx.checkpoint().map_err(|_| EddyBrakeError::Cancelled)?;
        if bar_outputs.len() != 3 || bar_inputs.len() != 3 {
            return Err(EddyBrakeError::Invalid {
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
                return Err(EddyBrakeError::Invalid {
                    field: "bar_outputs",
                    detail: format!("non-finite adjoint input {v}"),
                });
            }
        }
        let (u_a, u_b, kelvin) = self.parse_inputs(dt_s, inputs)?;
        let (sigma, dsigma_dt) = self.conductivity_and_slope(kelvin)?;
        let du = u_a - u_b;
        let k = self.port_factor;
        let bar_eff = bar_outputs[0] - bar_outputs[1];
        let bar_heat = bar_outputs[2];
        let bar_du = k * sigma * (bar_eff - 2.0 * du * bar_heat);
        let bar_t = k * dsigma_dt * (du * bar_eff - du * du * bar_heat);
        bar_inputs[0] = bar_du;
        bar_inputs[1] = -bar_du;
        bar_inputs[2] = bar_t;
        Ok(())
    }
}

impl StageResidual for EddyCurrentBrake {
    fn unknowns(&self) -> usize {
        0
    }

    fn initial_guess(
        &self,
        (): &(),
        dt_s: f64,
        inputs: &[f64],
        z: &mut [f64],
    ) -> Result<(), EddyBrakeError> {
        if !z.is_empty() {
            return Err(EddyBrakeError::Invalid {
                field: "z",
                detail: format!("expected 0 stage unknowns, got {}", z.len()),
            });
        }
        let (_, _, kelvin) = self.parse_inputs(dt_s, inputs)?;
        let _ = self.conductivity_and_slope(kelvin)?;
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
    ) -> Result<(), EddyBrakeError> {
        if !z.is_empty() || !r.is_empty() {
            return Err(EddyBrakeError::Invalid {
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
    ) -> Result<(), EddyBrakeError> {
        cx.checkpoint().map_err(|_| EddyBrakeError::Cancelled)?;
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
    ) -> Result<(), EddyBrakeError> {
        cx.checkpoint().map_err(|_| EddyBrakeError::Cancelled)?;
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
    ) -> Result<Receipt, EddyBrakeError> {
        if !z.is_empty() {
            return Err(EddyBrakeError::Invalid {
                field: "z",
                detail: format!("expected 0 stage unknowns, got {}", z.len()),
            });
        }
        let mut outputs = [0.0_f64; 3];
        match self.propose(&(), dt_s, inputs, new, &mut outputs, cx)? {
            Proposal::Step(receipt) => Ok(receipt),
            Proposal::Shorten { dt_s } => Err(EddyBrakeError::Invalid {
                field: "shorten",
                detail: format!("unexpected shorten request {dt_s}"),
            }),
        }
    }
}
