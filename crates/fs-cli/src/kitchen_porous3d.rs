//! Native 3-D porous hotel-pan and coupled griddle/skillet food-plate drivers
//! backed by `fs-porous` (`porous-3d`, bead `frankensim-jm0o9.4.2`).
//!
//! Two native-only capabilities:
//! 1. [`HotelPan3dRun`] wraps [`PorousSolver3d`] on [`Geometry3d::HexBox3d`]
//!    to model 3-D hotel pans with active heat and moisture transfer through
//!    all four pan side walls in addition to top and bottom faces (uniform
//!    grid capped at [`MAX_CELLS_3D`] = 4,096 cells, one uniform boundary
//!    condition per face). Existing 1-D pan-cooling grades are untouched; this
//!    driver exposes the 3-D side-wall capability with `basis: "ungraded"`.
//! 2. [`GriddlePatty3dRun`] wraps [`CoupledPanPorous3dDriver`] and
//!    [`PorousBody3d`] to couple a 3-D anisotropically deforming food body
//!    monolithically to a 3-D metallic skillet ([`PanSubstrate3dConfig::cast_iron_skillet`])
//!    or commercial griddle plate ([`pan_substrate_from_griddle`]), reporting
//!    through-thickness temperatures (`bottom`, `mid_depth`, `volume_mean`,
//!    `top`), plate temperature drop, joint energy conservation, and muscle
//!    fiber curling ([`CurlingMetrics::curvature_1_per_m`] and
//!    [`CurlingMetrics::tip_lift_mm`]).
//!
//! Native only: this file is outside `apps/kitchen-lab/engine-run`'s included
//! browser modules, so `porous-3d` adds zero bytes to the browser WASM bundle.

#![forbid(unsafe_code)]

use fs_exec::Cx;
use fs_porous::solver1d::{STANDARD_ATMOSPHERE_PA, saturation_vapor_pressure_water_pa};
use fs_porous::solver3d::MAX_CELLS_3D;
use fs_porous::{
    AleDeformationSpec, AnisotropicDeformationSpec, BoundaryCondition3d, CoupledPanPorous3dDriver,
    CoupledPanStepReceipt, CurlingMetrics, FaceFluxMode, Geometry3d, PanSubstrate3dConfig,
    PanSubstrate3dState, PorousBody3d, PorousBody3dConfig, PorousBody3dState, PorousMaterialSpec,
    PorousSolver3d, PorousState3d, StepConfig3d,
};

use crate::kitchen_appliance::GriddleSpec;
use crate::kitchen_food::{ClosureFamily, FoodCard, material};

/// Basis label for every 3-D porous hotel-pan and griddle-plate output
/// (bead `frankensim-jm0o9.4.2`).
pub const POROUS_3D_BASIS: &str = "ungraded";

/// Explicit scope boundary of the uniform-grid 3-D porous driver.
pub const POROUS_3D_NO_CLAIM: &str = "uniform hexahedral grid (<= 4,096 cells) with one uniform \
    boundary condition per face; does not modify or replace the committed 1-D FPT pan-cooling \
    or ASTM F1275 griddle grades";

/// Face boundary condition for one face of a 3-D hotel pan.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum PanFaceCondition {
    /// Adiabatic, impermeable face.
    Insulated,
    /// Convective air or vapor face with optional absorbed radiative heat flux
    /// [W/m^2] and optional moisture evaporation (`h_mass_m_s > 0`).
    Air {
        /// Bulk air temperature [K].
        t_k: f64,
        /// Relative humidity in `[0, 1]`.
        rh: f64,
        /// Convective heat transfer coefficient [W/(m^2 K)].
        h_w_m2_k: f64,
        /// Mass transfer coefficient [m/s] (`0.0` for moisture-tight wall/lid).
        h_mass_m_s: f64,
        /// Absorbed radiative heat flux [W/m^2].
        q_rad_w_m2: f64,
    },
    /// Impermeable pan wall (metal/plastic pan side or bottom) transferring
    /// sensible heat with overall wall + external film coefficient `u_w_m2_k`
    /// [W/(m^2 K)] to surrounding air or bath at `t_k` [K].
    PanWall {
        /// Surrounding medium (walk-in air, shelf, ice bath, or steam well) [K].
        t_k: f64,
        /// Overall heat transfer coefficient from food surface to medium [W/(m^2 K)].
        u_w_m2_k: f64,
    },
}

impl PanFaceCondition {
    fn to_face_flux(self, p_ambient_pa: f64) -> Result<FaceFluxMode, String> {
        if !(p_ambient_pa.is_finite() && p_ambient_pa > 0.0) {
            return Err(format!("p_ambient_pa must be positive, got {p_ambient_pa}"));
        }
        match self {
            Self::Insulated => Ok(FaceFluxMode::Insulated),
            Self::Air {
                t_k,
                rh,
                h_w_m2_k,
                h_mass_m_s,
                q_rad_w_m2,
            } => {
                if !(t_k.is_finite() && t_k > 0.0) {
                    return Err(format!("air face t_k must be positive, got {t_k}"));
                }
                if !(rh.is_finite() && (0.0..=1.0).contains(&rh)) {
                    return Err(format!("air face rh must be in [0, 1], got {rh}"));
                }
                if !(h_w_m2_k.is_finite() && h_w_m2_k >= 0.0) {
                    return Err(format!("air face h_w_m2_k must be >= 0, got {h_w_m2_k}"));
                }
                if !(h_mass_m_s.is_finite() && h_mass_m_s >= 0.0) {
                    return Err(format!(
                        "air face h_mass_m_s must be >= 0, got {h_mass_m_s}"
                    ));
                }
                if !q_rad_w_m2.is_finite() {
                    return Err(format!(
                        "air face q_rad_w_m2 must be finite, got {q_rad_w_m2}"
                    ));
                }
                let p_vap = rh * saturation_vapor_pressure_water_pa(t_k);
                Ok(FaceFluxMode::Convective {
                    h_conv_w_m2_k: h_w_m2_k,
                    t_ambient_k: t_k,
                    h_mass_m_s,
                    p_vapor_ambient_pa: p_vap,
                    p_ambient_pa,
                    surface_oil_film: false,
                    oil_transfer_conductance_m_per_pa_s: 0.0,
                    luikov_mass_transfer: None,
                    q_rad_w_m2,
                })
            }
            Self::PanWall { t_k, u_w_m2_k } => {
                if !(t_k.is_finite() && t_k > 0.0) {
                    return Err(format!("pan wall t_k must be positive, got {t_k}"));
                }
                if !(u_w_m2_k.is_finite() && u_w_m2_k >= 0.0) {
                    return Err(format!("pan wall u_w_m2_k must be >= 0, got {u_w_m2_k}"));
                }
                Ok(FaceFluxMode::Convective {
                    h_conv_w_m2_k: u_w_m2_k,
                    t_ambient_k: t_k,
                    h_mass_m_s: 0.0,
                    p_vapor_ambient_pa: 0.0,
                    p_ambient_pa,
                    surface_oil_film: false,
                    oil_transfer_conductance_m_per_pa_s: 0.0,
                    luikov_mass_transfer: None,
                    q_rad_w_m2: 0.0,
                })
            }
        }
    }
}

/// 3-D hotel pan geometry and grid configuration.
#[derive(Debug, Clone, PartialEq)]
pub struct HotelPan3dSpec {
    /// Pan interior length along `x` [m] (e.g. `0.508` full, `0.305` half).
    pub lx_m: f64,
    /// Pan interior width along `y` [m] (e.g. `0.305` full, `0.254` half).
    pub ly_m: f64,
    /// Product fill depth along `z` [m] (e.g. `0.076` 3 in, `0.102` 4 in, `0.152` 6 in).
    pub food_depth_m: f64,
    /// Uniform grid counts `(nx, ny, nz)` satisfying `nx * ny * nz <= MAX_CELLS_3D`.
    pub grid: [usize; 3],
    /// Porous food material specification.
    pub material: PorousMaterialSpec,
    /// Anisotropic deformation model (`uniaxial_1d_collapse` for rigid/cooling pans).
    pub anisotropic: AnisotropicDeformationSpec,
    /// Ambient atmospheric pressure [Pa].
    pub p_ambient_pa: f64,
}

impl HotelPan3dSpec {
    /// Build a rigid 3-D hotel pan from a [`FoodCard`] and [`ClosureFamily`]
    /// using standard hotel-pan interior dimensions (`lx_m`, `ly_m`,
    /// `food_depth_m`).
    ///
    /// # Errors
    /// Returns an error if the food card cannot be converted to a valid porous
    /// material specification.
    pub fn from_food_card(
        card: &FoodCard,
        family: ClosureFamily,
        lx_m: f64,
        ly_m: f64,
        food_depth_m: f64,
        grid: [usize; 3],
    ) -> Result<Self, String> {
        let (mut mat, _) = material(card, family)?;
        mat.ale = AleDeformationSpec::rigid();
        Ok(Self {
            lx_m,
            ly_m,
            food_depth_m,
            grid,
            material: mat,
            anisotropic: AnisotropicDeformationSpec::uniaxial_1d_collapse(),
            p_ambient_pa: STANDARD_ATMOSPHERE_PA,
        })
    }

    /// Standard third-size hotel pan (`0.305 m x 0.165 m`) filled to
    /// `food_depth_m`.
    ///
    /// # Errors
    /// Returns an error if the food card is invalid.
    pub fn third_pan(
        card: &FoodCard,
        family: ClosureFamily,
        food_depth_m: f64,
        grid: [usize; 3],
    ) -> Result<Self, String> {
        Self::from_food_card(card, family, 0.305, 0.165, food_depth_m, grid)
    }

    /// Standard half-size hotel pan (`0.305 m x 0.254 m`) filled to
    /// `food_depth_m`.
    ///
    /// # Errors
    /// Returns an error if the food card is invalid.
    pub fn half_pan(
        card: &FoodCard,
        family: ClosureFamily,
        food_depth_m: f64,
        grid: [usize; 3],
    ) -> Result<Self, String> {
        Self::from_food_card(card, family, 0.305, 0.254, food_depth_m, grid)
    }
}

/// Summary metrics after one 3-D hotel-pan step.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HotelPan3dStep {
    /// Always `"ungraded"` (`POROUS_3D_BASIS`).
    pub basis: &'static str,
    /// Elapsed simulation time [s].
    pub elapsed_s: f64,
    /// Geometric core cell temperature [K].
    pub core_temp_k: f64,
    /// Outer corner cell temperature [K].
    pub corner_temp_k: f64,
    /// Volume-weighted mean temperature across all 3-D cells [K].
    pub volume_mean_temp_k: f64,
    /// Top center surface-layer cell temperature [K].
    pub top_center_temp_k: f64,
    /// Bottom center layer cell temperature [K].
    pub bottom_center_temp_k: f64,
    /// Total water mass remaining in the pan [kg].
    pub total_water_kg: f64,
    /// Relative mass conservation defect of the step.
    pub mass_conservation_defect: f64,
    /// Relative formation-enthalpy conservation defect of the step.
    pub enthalpy_conservation_defect: f64,
}

/// Time-stepping 3-D hotel-pan driver over [`PorousSolver3d`].
#[derive(Debug, Clone)]
pub struct HotelPan3dRun {
    solver: PorousSolver3d,
    state: PorousState3d,
    p_ambient_pa: f64,
    elapsed_s: f64,
}

impl HotelPan3dRun {
    /// Construct a 3-D hotel-pan run at uniform initial temperature `t0_k` [K].
    ///
    /// # Errors
    /// Returns an error if the grid exceeds `MAX_CELLS_3D` (4,096) or if
    /// `fs-porous` refuses the geometry, material, or initial state.
    pub fn new(spec: HotelPan3dSpec, t0_k: f64) -> Result<Self, String> {
        let [nx, ny, nz] = spec.grid;
        let total = nx
            .checked_mul(ny)
            .and_then(|v| v.checked_mul(nz))
            .ok_or_else(|| "hotel pan 3-D grid overflow".to_owned())?;
        if total == 0 || total > MAX_CELLS_3D {
            return Err(format!(
                "hotel pan 3-D cell count {total} must be in 1..={MAX_CELLS_3D}"
            ));
        }
        let geom = Geometry3d::HexBox3d {
            lx_m: spec.lx_m,
            ly_m: spec.ly_m,
            lz_m: spec.food_depth_m,
            nx,
            ny,
            nz,
        };
        let solver = PorousSolver3d::new(
            geom,
            spec.material,
            spec.anisotropic,
            StepConfig3d {
                theta: 1.0,
                ..StepConfig3d::default()
            },
        )
        .map_err(|e| format!("PorousSolver3d::new: {e:?}"))?;
        let state = solver
            .initial_uniform_state(t0_k, 0.0)
            .map_err(|e| format!("PorousSolver3d::initial_uniform_state: {e:?}"))?;
        Ok(Self {
            solver,
            state,
            p_ambient_pa: spec.p_ambient_pa,
            elapsed_s: 0.0,
        })
    }

    /// Always `"ungraded"`.
    #[must_use]
    pub const fn basis(&self) -> &'static str {
        POROUS_3D_BASIS
    }

    /// Underlying [`PorousSolver3d`].
    #[must_use]
    pub const fn solver(&self) -> &PorousSolver3d {
        &self.solver
    }

    /// Current 3-D porous state.
    #[must_use]
    pub const fn state(&self) -> &PorousState3d {
        &self.state
    }

    /// Advance the 3-D hotel pan by `dt_s` [s] with uniform face conditions on
    /// the top face, bottom face, and four pan side walls.
    ///
    /// # Errors
    /// Returns an error if any boundary condition is invalid or the 3-D step fails.
    pub fn step(
        &mut self,
        dt_s: f64,
        top: PanFaceCondition,
        bottom: PanFaceCondition,
        side_walls: PanFaceCondition,
        cx: &Cx<'_>,
    ) -> Result<HotelPan3dStep, String> {
        let top_bc = top.to_face_flux(self.p_ambient_pa)?;
        let bot_bc = bottom.to_face_flux(self.p_ambient_pa)?;
        let side_bc = side_walls.to_face_flux(self.p_ambient_pa)?;
        let bc = BoundaryCondition3d {
            x_neg: side_bc,
            x_pos: side_bc,
            y_neg: side_bc,
            y_pos: side_bc,
            z_neg: bot_bc,
            z_pos: top_bc,
        };
        let (next, rec) = self
            .solver
            .advance_step(&self.state, dt_s, bc, None, cx)
            .map_err(|e| format!("PorousSolver3d::advance_step: {e:?}"))?;
        self.state = next;
        self.elapsed_s += dt_s;

        let geom = self.solver.geometry();
        let (nx, ny, nz) = geom.dims();
        let core_temp_k = self.state.cells[geom.core_index()].temperature_k;
        let corner_temp_k = self.state.cells[geom.corner_index()].temperature_k;
        let top_center_temp_k = self.state.cells[geom.idx(nx / 2, ny / 2, nz - 1)].temperature_k;
        let bottom_center_temp_k = self.state.cells[geom.idx(nx / 2, ny / 2, 0)].temperature_k;

        let mut v_sum = 0.0;
        let mut tv_sum = 0.0;
        let mut total_water_kg = 0.0;
        for cell in &self.state.cells {
            v_sum += cell.volume_m3;
            tv_sum += cell.volume_m3 * cell.temperature_k;
            total_water_kg += cell.m_w + cell.m_ice + cell.m_v;
        }
        let volume_mean_temp_k = tv_sum / v_sum;

        Ok(HotelPan3dStep {
            basis: POROUS_3D_BASIS,
            elapsed_s: self.elapsed_s,
            core_temp_k,
            corner_temp_k,
            volume_mean_temp_k,
            top_center_temp_k,
            bottom_center_temp_k,
            total_water_kg,
            mass_conservation_defect: rec.mass_conservation_defect,
            enthalpy_conservation_defect: rec.enthalpy_conservation_defect,
        })
    }
}

/// Build a [`PanSubstrate3dConfig`] directly from a commercial [`GriddleSpec`]
/// (plate thickness, density, specific heat, thermal conductivity) and a
/// declared plate-to-food interfacial contact conductance [W/(m^2 K)].
///
/// # Errors
/// Returns an error if the resulting substrate configuration fails `fs-porous`
/// validation.
pub fn pan_substrate_from_griddle(
    griddle: &GriddleSpec,
    nz_pan: usize,
    contact_conductance_w_m2_k: f64,
) -> Result<PanSubstrate3dConfig, String> {
    let cfg = PanSubstrate3dConfig {
        thickness_m: griddle.thickness_m,
        nz_pan,
        density_kg_m3: griddle.plate_rho_kg_m3,
        cp_j_kg_k: griddle.plate_cp_j_kg_k,
        k_w_m_k: griddle.plate_k_w_m_k,
        contact_conductance_w_m2_k,
    };
    cfg.validate()
        .map_err(|e| format!("pan_substrate_from_griddle: {e:?}"))?;
    Ok(cfg)
}

/// Configuration for a monolithically coupled 3-D food-on-plate cooking run
/// (cast-iron skillet or commercial griddle plate with muscle fiber curling
/// and edge/tip lift).
#[derive(Debug, Clone, PartialEq)]
pub struct GriddlePatty3dSpec {
    /// Food footprint length along `x` [m].
    pub lx_m: f64,
    /// Food footprint width along `y` [m].
    pub ly_m: f64,
    /// Food thickness along `z` [m].
    pub thickness_m: f64,
    /// Uniform food grid `(nx, ny, nz)`.
    pub grid: [usize; 3],
    /// Porous food material specification.
    pub material: PorousMaterialSpec,
    /// Anisotropic deformation specification driving curling and tip lift.
    pub anisotropic: AnisotropicDeformationSpec,
    /// Metallic skillet or griddle substrate beneath the food.
    pub substrate: PanSubstrate3dConfig,
}

impl GriddlePatty3dSpec {
    /// Beef patty/steak seared on the `fs-porous` 5 mm cast-iron skillet preset
    /// with anisotropic steak-fiber curling enabled.
    ///
    /// # Errors
    /// Returns an error if `PorousMaterialSpec::lean_beef` fails.
    pub fn beef_on_cast_iron_skillet(
        lx_m: f64,
        ly_m: f64,
        thickness_m: f64,
        grid: [usize; 3],
    ) -> Result<Self, String> {
        let mat = PorousMaterialSpec::lean_beef()
            .map_err(|e| format!("PorousMaterialSpec::lean_beef: {e:?}"))?;
        Ok(Self {
            lx_m,
            ly_m,
            thickness_m,
            grid,
            material: mat,
            anisotropic: AnisotropicDeformationSpec::steak_fiber_default(),
            substrate: PanSubstrate3dConfig::cast_iron_skillet(),
        })
    }

    /// Food card patty/cut seared on a commercial [`GriddleSpec`] plate with
    /// declared interfacial contact conductance [W/(m^2 K)].
    ///
    /// # Errors
    /// Returns an error if the food card or griddle substrate is invalid.
    #[allow(clippy::too_many_arguments)]
    pub fn from_food_and_griddle(
        card: &FoodCard,
        family: ClosureFamily,
        griddle: &GriddleSpec,
        lx_m: f64,
        ly_m: f64,
        thickness_m: f64,
        grid: [usize; 3],
        nz_pan: usize,
        contact_conductance_w_m2_k: f64,
    ) -> Result<Self, String> {
        let (mat, _) = material(card, family)?;
        let substrate = pan_substrate_from_griddle(griddle, nz_pan, contact_conductance_w_m2_k)?;
        let anisotropic = match family {
            ClosureFamily::Muscle => AnisotropicDeformationSpec::steak_fiber_default(),
            ClosureFamily::PlantTissue | ClosureFamily::Dough => {
                AnisotropicDeformationSpec::isotropic_3d()
            }
        };
        Ok(Self {
            lx_m,
            ly_m,
            thickness_m,
            grid,
            material: mat,
            anisotropic,
            substrate,
        })
    }
}

/// Summary after one monolithically coupled 3-D food-plate step.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GriddlePatty3dStep {
    /// Always `"ungraded"` (`POROUS_3D_BASIS`).
    pub basis: &'static str,
    /// Elapsed cooking time [s].
    pub elapsed_s: f64,
    /// Mean bottom food-layer temperature [K] (`k = 0`, plate contact side).
    pub bottom_mean_temp_k: f64,
    /// Mid-depth center temperature [K] (`k = nz / 2`).
    pub mid_depth_temp_k: f64,
    /// Volume-weighted mean food temperature [K].
    pub volume_mean_temp_k: f64,
    /// Mean top food-layer temperature [K] (`k = nz - 1`).
    pub top_mean_temp_k: f64,
    /// Mean top-layer metallic plate/skillet temperature directly under the food [K].
    pub plate_surface_mean_temp_k: f64,
    /// Net interfacial heat transferred from metallic plate into food during step [J].
    pub interface_heat_to_food_j: f64,
    /// Joint pan+food relative energy conservation defect.
    pub joint_energy_defect: f64,
    /// Matrix-free Krylov (FGMRES) iterations performed in the monolithic solve.
    pub krylov_iters: usize,
    /// Through-thickness curvature and edge/tip lift away from the hot plate.
    pub curling: CurlingMetrics,
}

/// Monolithically coupled 3-D food + metallic griddle/skillet cooking driver
/// over [`CoupledPanPorous3dDriver`].
#[derive(Debug, Clone)]
pub struct GriddlePatty3dRun {
    driver: CoupledPanPorous3dDriver,
    food_state: PorousBody3dState,
    pan_state: PanSubstrate3dState,
    n_foot: usize,
    nz_pan: usize,
    elapsed_s: f64,
}

impl GriddlePatty3dRun {
    /// Construct a coupled 3-D food-on-plate run with uniform initial food
    /// temperature `food_t0_k` [K] and preheated plate temperature `plate_t0_k` [K].
    ///
    /// # Errors
    /// Returns an error if `fs-porous` refuses the geometry, substrate, or states.
    pub fn new(spec: GriddlePatty3dSpec, food_t0_k: f64, plate_t0_k: f64) -> Result<Self, String> {
        let [nx, ny, nz] = spec.grid;
        let nz_pan = spec.substrate.nz_pan;
        let body = PorousBody3d::new(PorousBody3dConfig {
            geometry: Geometry3d::HexBox3d {
                lx_m: spec.lx_m,
                ly_m: spec.ly_m,
                lz_m: spec.thickness_m,
                nx,
                ny,
                nz,
            },
            material: spec.material,
            anisotropic: spec.anisotropic,
            step_config: StepConfig3d {
                theta: 1.0,
                ..StepConfig3d::default()
            },
            include_volumetric_heat: false,
        })
        .map_err(|e| format!("PorousBody3d::new: {e:?}"))?;

        let driver = CoupledPanPorous3dDriver::new(body, spec.substrate)
            .map_err(|e| format!("CoupledPanPorous3dDriver::new: {e:?}"))?;
        let food_state = driver
            .body()
            .initial_uniform_state(food_t0_k, 0.0)
            .map_err(|e| format!("PorousBody3d::initial_uniform_state: {e:?}"))?;
        let pan_state = driver
            .initial_pan_state(plate_t0_k)
            .map_err(|e| format!("CoupledPanPorous3dDriver::initial_pan_state: {e:?}"))?;

        Ok(Self {
            driver,
            food_state,
            pan_state,
            n_foot: nx * ny,
            nz_pan,
            elapsed_s: 0.0,
        })
    }

    /// Always `"ungraded"`.
    #[must_use]
    pub const fn basis(&self) -> &'static str {
        POROUS_3D_BASIS
    }

    /// Advance the coupled 3-D food + metallic plate system by `dt_s` [s] under
    /// uniform bottom burner/element flux `burner_flux_w_m2` [W/m^2] and
    /// uniform per-footprint-cell top heat input `top_heat_per_cell_w` [W].
    ///
    /// # Errors
    /// Returns an error if the monolithic Krylov step fails.
    pub fn step(
        &mut self,
        dt_s: f64,
        burner_flux_w_m2: f64,
        top_heat_per_cell_w: f64,
        cx: &Cx<'_>,
    ) -> Result<(GriddlePatty3dStep, CoupledPanStepReceipt), String> {
        let burner = vec![burner_flux_w_m2; self.n_foot];
        let top = vec![top_heat_per_cell_w; self.n_foot];
        let (next_food, next_pan, rec) = self
            .driver
            .advance_coupled_step(&self.food_state, &self.pan_state, dt_s, &burner, &top, cx)
            .map_err(|e| format!("CoupledPanPorous3dDriver::advance_coupled_step: {e:?}"))?;
        self.food_state = next_food;
        self.pan_state = next_pan;
        self.elapsed_s += dt_s;

        let geom = self.driver.body().solver().geometry();
        let (nx, ny, nz) = geom.dims();
        let inner = &self.food_state.inner;

        let mut bot_sum = 0.0;
        let mut top_sum = 0.0;
        for j in 0..ny {
            for i in 0..nx {
                bot_sum += inner.cells[geom.idx(i, j, 0)].temperature_k;
                top_sum += inner.cells[geom.idx(i, j, nz - 1)].temperature_k;
            }
        }
        let bottom_mean_temp_k = bot_sum / (self.n_foot as f64);
        let top_mean_temp_k = top_sum / (self.n_foot as f64);
        let mid_depth_temp_k = inner.cells[geom.idx(nx / 2, ny / 2, nz / 2)].temperature_k;

        let mut v_sum = 0.0;
        let mut tv_sum = 0.0;
        for cell in &inner.cells {
            v_sum += cell.volume_m3;
            tv_sum += cell.volume_m3 * cell.temperature_k;
        }
        let volume_mean_temp_k = tv_sum / v_sum;

        // Top metallic pan layer sits at indices `[(nz_pan - 1) * n_foot .. nz_pan * n_foot]`.
        let top_pan_start = (self.nz_pan - 1) * self.n_foot;
        let plate_surface_mean_temp_k = self.pan_state.temps_k
            [top_pan_start..top_pan_start + self.n_foot]
            .iter()
            .sum::<f64>()
            / (self.n_foot as f64);

        let summary = GriddlePatty3dStep {
            basis: POROUS_3D_BASIS,
            elapsed_s: self.elapsed_s,
            bottom_mean_temp_k,
            mid_depth_temp_k,
            volume_mean_temp_k,
            top_mean_temp_k,
            plate_surface_mean_temp_k,
            interface_heat_to_food_j: rec.interface_heat_to_food_j,
            joint_energy_defect: rec.joint_energy_defect,
            krylov_iters: rec.krylov_iters,
            curling: rec.food_curling,
        };
        Ok((summary, rec))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kitchen_appliance::{GriddleSpec, f_to_k, with_cx};
    use crate::kitchen_food::embedded_food_card;
    use fs_porous::{BoundaryCondition1d, Geometry1d, PorousSolver1d, StepConfig1d};

    fn beef_card() -> FoodCard {
        FoodCard::parse(
            "beef-ground-80-20-patty",
            embedded_food_card("beef-ground-80-20-patty").expect("embedded beef patty card"),
        )
        .expect("parse beef patty card")
    }

    fn marinara_card() -> FoodCard {
        FoodCard::parse(
            "sauce-marinara-tomato",
            embedded_food_card("sauce-marinara-tomato").expect("embedded marinara card"),
        )
        .expect("parse marinara card")
    }

    /// Bead `frankensim-jm0o9.4.2` item 1:
    /// - 3-D hotel pan with adiabatic side walls collapses onto `PorousSolver1d`.
    /// - Enabling active pan side-wall cooling accelerates corner & volume-mean
    ///   cooling strictly relative to adiabatic side walls while conserving
    ///   mass and formation enthalpy to `< 1e-10`.
    /// - Grid sizes above `MAX_CELLS_3D` (4,096) are refused.
    /// - Outputs carry `basis: "ungraded"`.
    #[test]
    fn hotel_pan_3d_side_walls_accelerate_cooling_and_collapse_to_1d_when_adiabatic() {
        let card = marinara_card();
        let depth_m = 0.076; // 3-in hotel pan fill

        // Oversized grid (> 4,096 cells) must be refused cleanly.
        let bad_spec =
            HotelPan3dSpec::third_pan(&card, ClosureFamily::PlantTissue, depth_m, [17, 17, 15])
                .expect("build spec");
        assert!(HotelPan3dRun::new(bad_spec, 333.15).is_err());

        let t0_k = 333.15; // 60 C hot product entering walk-in
        let air_k = 276.15; // 3 C walk-in air
        let top_air = PanFaceCondition::Air {
            t_k: air_k,
            rh: 0.75,
            h_w_m2_k: 12.0,
            h_mass_m_s: 0.002,
            q_rad_w_m2: 0.0,
        };
        let bot_shelf = PanFaceCondition::PanWall {
            t_k: air_k,
            u_w_m2_k: 18.0,
        };
        let cold_walls = PanFaceCondition::PanWall {
            t_k: air_k,
            u_w_m2_k: 22.0,
        };

        let spec_adiabatic =
            HotelPan3dSpec::third_pan(&card, ClosureFamily::PlantTissue, depth_m, [4, 4, 5])
                .expect("adiabatic spec");
        let mat_1d = spec_adiabatic.material.clone();
        let spec_walls = spec_adiabatic.clone();

        let mut run_adiabatic = HotelPan3dRun::new(spec_adiabatic, t0_k).expect("3d adiabatic");
        let mut run_walls = HotelPan3dRun::new(spec_walls, t0_k).expect("3d active walls");
        assert_eq!(run_adiabatic.basis(), "ungraded");
        assert_eq!(run_walls.basis(), "ungraded");

        // Matched 1-D slab reference for the adiabatic-side-wall collapse check.
        let solver_1d = PorousSolver1d::new(
            Geometry1d::Slab {
                area_m2: 0.305 * 0.165,
                thickness_m: depth_m,
            },
            5,
            mat_1d,
            StepConfig1d {
                theta: 1.0,
                ..StepConfig1d::default()
            },
        )
        .expect("1d solver");
        let mut st_1d = solver_1d.initial_uniform_state(t0_k, 0.0).expect("1d init");
        let bc_1d = BoundaryCondition1d {
            inner: bot_shelf
                .to_face_flux(STANDARD_ATMOSPHERE_PA)
                .expect("bot bc"),
            outer: top_air
                .to_face_flux(STANDARD_ATMOSPHERE_PA)
                .expect("top bc"),
        };

        with_cx(9_421, |cx| {
            let mut last_ad = None;
            let mut last_wall = None;
            for _ in 0..10 {
                let s_ad = run_adiabatic
                    .step(60.0, top_air, bot_shelf, PanFaceCondition::Insulated, cx)
                    .expect("adiabatic step");
                let s_wall = run_walls
                    .step(60.0, top_air, bot_shelf, cold_walls, cx)
                    .expect("side-wall step");
                let (next_1d, _) = solver_1d
                    .advance_step(&st_1d, 60.0, bc_1d, None, cx)
                    .expect("1d step");
                st_1d = next_1d;

                assert_eq!(s_ad.basis, "ungraded");
                assert_eq!(s_wall.basis, "ungraded");
                assert!(s_ad.mass_conservation_defect < 1.0e-10);
                assert!(s_ad.enthalpy_conservation_defect < 1.0e-10);
                assert!(s_wall.mass_conservation_defect < 1.0e-10);
                assert!(s_wall.enthalpy_conservation_defect < 1.0e-10);
                last_ad = Some(s_ad);
                last_wall = Some(s_wall);
            }

            let ad = last_ad.expect("steps ran");
            let wall = last_wall.expect("steps ran");
            let core_1d = st_1d.cells[2].temperature_k;
            assert!(
                (ad.core_temp_k - core_1d).abs() < 1.0e-6,
                "adiabatic 3-D core ({}) must collapse to 1-D core ({core_1d})",
                ad.core_temp_k
            );
            assert!(
                wall.corner_temp_k < wall.core_temp_k - 5.0,
                "active side-wall corner ({:.2} K) must cool faster than core ({:.2} K)",
                wall.corner_temp_k,
                wall.core_temp_k
            );
            assert!(
                wall.volume_mean_temp_k < ad.volume_mean_temp_k - 1.0,
                "active side-wall mean ({:.2} K) must cool faster than adiabatic-wall ({:.2} K)",
                wall.volume_mean_temp_k,
                ad.volume_mean_temp_k
            );
        });
    }

    /// Bead `frankensim-jm0o9.4.2` item 2:
    /// - Monolithic `CoupledPanPorous3dDriver` sears a 3-D beef cut on both
    ///   `PanSubstrate3dConfig::cast_iron_skillet()` and a commercial steel
    ///   [`GriddleSpec`] plate.
    /// - Conserves joint pan+food energy to `< 1e-10`, drives nonzero muscle
    ///   fiber curling (`curvature_1_per_m > 0`, `tip_lift_mm > 0`), reports
    ///   mid-depth and volume-mean temperatures, and increases interface heat
    ///   transfer with a hotter griddle plate.
    #[test]
    fn griddle_and_skillet_3d_coupled_driver_conserves_energy_and_tracks_curl_and_tip_lift() {
        let skillet_spec =
            GriddlePatty3dSpec::beef_on_cast_iron_skillet(0.11, 0.09, 0.020, [4, 4, 4])
                .expect("skillet spec");
        let mut skillet =
            GriddlePatty3dRun::new(skillet_spec, 283.15, 473.15).expect("skillet run");
        assert_eq!(skillet.basis(), "ungraded");

        let griddle = GriddleSpec {
            plate_m: [0.914, 0.610],
            thickness_m: 0.0127,
            plate_k_w_m_k: 45.0,
            plate_rho_kg_m3: 7_850.0,
            plate_cp_j_kg_k: 480.0,
            emissivity: 0.35,
            zones: 3,
            zone_w: 5_400.0,
            differential_k: 4.0,
            attached_j_k_m2: 18_000.0,
            chassis_w_m2_k: 8.0,
        };
        let card = beef_card();
        let griddle_spec = GriddlePatty3dSpec::from_food_and_griddle(
            &card,
            ClosureFamily::Muscle,
            &griddle,
            0.10,
            0.10,
            0.016,
            [3, 3, 4],
            2,
            1_400.0,
        )
        .expect("griddle patty spec");
        let mut cool_plate = GriddlePatty3dRun::new(griddle_spec.clone(), 280.15, f_to_k(325.0))
            .expect("cool griddle");
        let mut hot_plate =
            GriddlePatty3dRun::new(griddle_spec, 280.15, f_to_k(375.0)).expect("hot griddle");

        with_cx(9_422, |cx| {
            let mut total_krylov = 0_usize;
            let mut last_skillet = None;
            for _ in 0..24 {
                let (st, _) = skillet.step(5.0, 14_000.0, 0.0, cx).expect("skillet step");
                assert_eq!(st.basis, "ungraded");
                assert!(
                    st.joint_energy_defect < 1.0e-10,
                    "skillet joint energy defect {}",
                    st.joint_energy_defect
                );
                assert!(st.interface_heat_to_food_j > 0.0);
                total_krylov += st.krylov_iters;
                last_skillet = Some(st);
            }
            let sk = last_skillet.expect("skillet ran");
            assert!(total_krylov > 0);
            assert!(
                sk.bottom_mean_temp_k > sk.mid_depth_temp_k + 25.0
                    && sk.mid_depth_temp_k > sk.top_mean_temp_k + 1.0,
                "expected vertical sear gradient bot={:.1} > mid={:.1} > top={:.1}",
                sk.bottom_mean_temp_k,
                sk.mid_depth_temp_k,
                sk.top_mean_temp_k
            );
            assert!(
                sk.curling.curvature_1_per_m > 0.0 && sk.curling.tip_lift_mm > 0.0,
                "expected positive sear curling & tip lift, got {:?}",
                sk.curling
            );

            // Commercial griddle plate ordering: 375 F plate transfers strictly more
            // heat and lifts mid-depth & volume-mean patty temperature above 325 F plate.
            let mut q_cool = 0.0;
            let mut q_hot = 0.0;
            let mut last_cool = None;
            let mut last_hot = None;
            let zone_flux = griddle.zone_w / griddle.zone_area_m2();
            for _ in 0..24 {
                let (sc, _) = cool_plate
                    .step(5.0, zone_flux, 0.0, cx)
                    .expect("cool griddle step");
                let (sh, _) = hot_plate
                    .step(5.0, zone_flux, 0.0, cx)
                    .expect("hot griddle step");
                assert!(sc.joint_energy_defect < 1.0e-10);
                assert!(sh.joint_energy_defect < 1.0e-10);
                q_cool += sc.interface_heat_to_food_j;
                q_hot += sh.interface_heat_to_food_j;
                last_cool = Some(sc);
                last_hot = Some(sh);
            }
            let sc = last_cool.expect("cool ran");
            let sh = last_hot.expect("hot ran");
            assert!(q_hot > q_cool);
            assert!(
                sh.mid_depth_temp_k > sc.mid_depth_temp_k,
                "hot mid ({:.2} K) must exceed cool mid ({:.2} K)",
                sh.mid_depth_temp_k,
                sc.mid_depth_temp_k
            );
            assert!(
                sh.volume_mean_temp_k > sc.volume_mean_temp_k + 1.0,
                "hot mean ({:.2} K) must exceed cool mean ({:.2} K) + 1 K",
                sh.volume_mean_temp_k,
                sc.volume_mean_temp_k
            );
            assert!(sh.curling.tip_lift_mm > 0.0);
        });
    }
}
