//! Free-surface LBM (bead tfz.19): Körner-lineage mass-tracking VOF.
//! Interface cells carry a partial mass m (fill fraction κ = m/ρ);
//! mass moves along streaming links with PAIRWISE-ANTISYMMETRIC
//! exchange terms (so the ledger balances exactly by construction),
//! missing populations from gas neighbors are reconstructed with the
//! atmospheric-pressure anti-population closure by default (optionally loaded
//! by prescribed gas pressure and a Laplace term from fill-field curvature), and cell conversions
//! (fluid ↔ interface ↔ gas) redistribute signed mass with its donor's
//! physical momentum through adjacent capacity. Unlocated mass or unresolved
//! conversion refuses the complete step. The battery gates the ledger at 1e-10 relative
//! EVERY step. Legacy contact-line fixtures remain MODEL-BRACKETED;
//! explicitly assigned planar angles reach the actual curvature stencil.
//! The material owner can evolve a source-pinned hysteresis/Cox angle field;
//! its numerical contact-line estimate does not claim measured calibration.

mod curvature;
pub(crate) mod hydrostatic;
mod impulse;
mod momentum;
pub use momentum::{
    ConversionMomentumReport2, ConversionRedistribution2, FreeSurfaceMomentumError2,
};
mod pressure;
pub use pressure::{
    FreeSurfacePressureError2, FreeSurfacePressureMomentumError2, GasPressureLink2,
};
pub(crate) mod wetting;
pub use wetting::{ContactAngleError2, PlanarWall2};

use crate::core2::{Cell, ForceRebindError2, Grid};
use crate::{CS2, E, OPP, Q, equilibrium};
use fs_matdb::{InterfaceSystemCard, MatDbError, MaterialAnswer, QueryPoint, SelectionPolicy};
use fs_qty::{Dims, QtyAny};

/// MatDB property name consumed for the lower wetting-hysteresis endpoint.
pub const RECEDING_CONTACT_ANGLE_PROPERTY: &str = "receding-contact-angle";
/// MatDB property name consumed for the upper wetting-hysteresis endpoint.
pub const ADVANCING_CONTACT_ANGLE_PROPERTY: &str = "advancing-contact-angle";
/// MatDB query/curve axis carrying absolute contact-line speed.
pub const DYNAMIC_WETTING_SPEED_AXIS: &str = "contact_line_speed";
/// Required SI dimensions of the dynamic-wetting speed axis (`m s^-1`).
pub const DYNAMIC_WETTING_SPEED_DIMS: Dims = Dims([1, 0, -1, 0, 0, 0]);

/// Wall wetting model for the curvature fill-field ghost — the
/// contact-line bracket per the plan's honesty clause.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ContactModel {
    /// Neutral (≈90°): wall ghost copies the adjacent cell's fill.
    Neutral,
    /// Wetting: wall ghost is full (φ = 1) — the fluid is drawn along
    /// the wall.
    Wetting,
}

/// Selected contact-line response, including an explicitly equilibrium closure.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ContactLineRegime2 {
    /// A static equilibrium angle, or zero resolved speed in an explicitly
    /// selected equilibrium rate model. This does not assert contact-line pinning.
    Equilibrium,
    /// Resolved receding motion, or geometric depinning below a sourced
    /// receding threshold while the observed speed remains in the deadband.
    Receding,
    /// A static reaction inside the model's declared pinning interval.
    /// This boundary classification does not certify exact zero native motion.
    Pinned,
    /// Resolved advancing motion, or geometric depinning above a sourced
    /// advancing threshold while the observed speed remains in the deadband.
    Advancing,
}

/// System- and endpoint-provenance-bound wetting selection for one interface.
///
/// Both material answers are retained even when only one endpoint is selected.
/// A pinned answer deliberately has no selected angle: its admissible output is
/// the full receding-to-advancing bracket, not an invented static value.
#[derive(Debug, Clone, PartialEq)]
#[must_use]
pub struct DynamicWettingAnswer2 {
    /// Canonical identity of the ordered, history-bearing interface card.
    pub interface_system_hash: [u8; 32],
    /// Directional regime selected by the signed speed and deadband.
    pub regime: ContactLineRegime2,
    /// Caller-supplied signed contact-line speed in SI metres per second.
    pub signed_contact_line_speed: f64,
    /// Symmetric pinning deadband in SI metres per second.
    pub pinning_speed: f64,
    /// Receipt-bearing receding-angle answer at the absolute speed.
    pub receding: MaterialAnswer,
    /// Receipt-bearing advancing-angle answer at the absolute speed.
    pub advancing: MaterialAnswer,
    /// Selected endpoint angle in radians, or `None` while pinned.
    pub selected_angle_radians: Option<f64>,
}

/// Fail-closed diagnostics for dynamic wetting-card admission and selection.
#[derive(Debug, Clone, PartialEq)]
pub enum DynamicWettingError2 {
    /// The underlying material query refused.
    MatDb(MatDbError),
    /// A caller-supplied speed does not carry SI velocity dimensions.
    SpeedDimsMismatch {
        /// Name of the rejected input.
        input: &'static str,
        /// Dimensions carried by the input.
        dims: Dims,
    },
    /// The signed contact-line speed is not finite.
    NonFiniteSpeed {
        /// Exact rejected floating-point representation.
        bits: u64,
    },
    /// The pinning speed is negative or non-finite.
    InvalidPinningSpeed {
        /// Exact rejected floating-point representation.
        bits: u64,
    },
    /// A contact-angle claim is not dimensionless (radians).
    NonDimensionlessAngle {
        /// Name of the rejected property.
        property: &'static str,
        /// Dimensions carried by the material answer.
        dims: Dims,
    },
    /// A speed-dependent angle curve labels its abscissa with non-velocity dimensions.
    ContactLineSpeedDimsMismatch {
        /// Name of the rejected angle property.
        property: &'static str,
        /// Dimensions declared by the selected curve's speed abscissa.
        dims: Dims,
    },
    /// A contact-angle answer is not finite and strictly inside `(0, pi)`.
    AngleOutOfRange {
        /// Name of the rejected property.
        property: &'static str,
        /// Rejected SI value in radians.
        value: f64,
    },
    /// The card's lower endpoint exceeds its upper endpoint.
    ReversedHysteresis {
        /// Receding angle in radians.
        receding: f64,
        /// Advancing angle in radians.
        advancing: f64,
    },
}

impl core::fmt::Display for DynamicWettingError2 {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::MatDb(error) => write!(f, "dynamic wetting material query refused: {error}"),
            Self::SpeedDimsMismatch { input, dims } => write!(
                f,
                "dynamic wetting input '{input}' carries {dims:?}, expected SI velocity dimensions {DYNAMIC_WETTING_SPEED_DIMS:?}"
            ),
            Self::NonFiniteSpeed { bits } => write!(
                f,
                "signed contact-line speed is non-finite (bits {bits:#018x})"
            ),
            Self::InvalidPinningSpeed { bits } => write!(
                f,
                "pinning speed must be finite and nonnegative (bits {bits:#018x})"
            ),
            Self::NonDimensionlessAngle { property, dims } => write!(
                f,
                "dynamic wetting property '{property}' must be dimensionless radians, got {dims:?}"
            ),
            Self::ContactLineSpeedDimsMismatch { property, dims } => write!(
                f,
                "dynamic wetting property '{property}' declares '{DYNAMIC_WETTING_SPEED_AXIS}' with {dims:?}, expected SI velocity dimensions {DYNAMIC_WETTING_SPEED_DIMS:?}"
            ),
            Self::AngleOutOfRange { property, value } => write!(
                f,
                "dynamic wetting property '{property}' must be finite and strictly inside (0, pi) radians, got {value}"
            ),
            Self::ReversedHysteresis {
                receding,
                advancing,
            } => write!(
                f,
                "dynamic wetting hysteresis is reversed: receding angle {receding} exceeds advancing angle {advancing} radians"
            ),
        }
    }
}

impl core::error::Error for DynamicWettingError2 {
    fn source(&self) -> Option<&(dyn core::error::Error + 'static)> {
        match self {
            Self::MatDb(error) => Some(error),
            _ => None,
        }
    }
}

impl From<MatDbError> for DynamicWettingError2 {
    fn from(error: MatDbError) -> Self {
        Self::MatDb(error)
    }
}

/// Query and select a system- and endpoint-provenance-bound contact-angle bracket.
///
/// Both speed inputs are runtime-dimensioned [`QtyAny`] values in coherent SI
/// and must carry velocity dimensions. The query point is cloned and its
/// `contact_line_speed` axis is replaced by the absolute supplied speed. Both
/// receding and advancing claims must answer under the same explicit selection
/// policy. Positive speed selects the advancing endpoint, negative speed
/// selects the receding endpoint, and the closed deadband
/// `[-pinning_speed, pinning_speed]` remains unselected.
///
/// This adapter performs admission and selection only. It does not impose the
/// returned angle in `FreeSurface::phi_at` or claim a contact-line law. The
/// caller-supplied pinning deadband is retained but carries no independent
/// calibration evidence or MatDB usage receipt.
///
/// # Errors
/// [`DynamicWettingError2`] for invalid speeds, material-query refusal,
/// dimensional or angular invalidity, or a reversed hysteresis bracket.
pub fn query_dynamic_wetting2(
    card: &InterfaceSystemCard,
    point: &QueryPoint,
    signed_contact_line_speed: QtyAny,
    pinning_speed: QtyAny,
    policy: SelectionPolicy,
) -> Result<DynamicWettingAnswer2, DynamicWettingError2> {
    if signed_contact_line_speed.dims != DYNAMIC_WETTING_SPEED_DIMS {
        return Err(DynamicWettingError2::SpeedDimsMismatch {
            input: "signed_contact_line_speed",
            dims: signed_contact_line_speed.dims,
        });
    }
    if pinning_speed.dims != DYNAMIC_WETTING_SPEED_DIMS {
        return Err(DynamicWettingError2::SpeedDimsMismatch {
            input: "pinning_speed",
            dims: pinning_speed.dims,
        });
    }
    let signed_contact_line_speed = signed_contact_line_speed.value;
    let pinning_speed = pinning_speed.value;
    if !signed_contact_line_speed.is_finite() {
        return Err(DynamicWettingError2::NonFiniteSpeed {
            bits: signed_contact_line_speed.to_bits(),
        });
    }
    if !pinning_speed.is_finite() || pinning_speed < 0.0 {
        return Err(DynamicWettingError2::InvalidPinningSpeed {
            bits: pinning_speed.to_bits(),
        });
    }

    let query_point = point
        .clone()
        .with(DYNAMIC_WETTING_SPEED_AXIS, signed_contact_line_speed.abs())?;
    let receding = card
        .claims()
        .query(RECEDING_CONTACT_ANGLE_PROPERTY, &query_point, policy)?;
    let advancing = card
        .claims()
        .query(ADVANCING_CONTACT_ANGLE_PROPERTY, &query_point, policy)?;

    let receding_angle = checked_contact_angle(card, RECEDING_CONTACT_ANGLE_PROPERTY, &receding)?;
    let advancing_angle =
        checked_contact_angle(card, ADVANCING_CONTACT_ANGLE_PROPERTY, &advancing)?;
    if receding_angle > advancing_angle {
        return Err(DynamicWettingError2::ReversedHysteresis {
            receding: receding_angle,
            advancing: advancing_angle,
        });
    }

    let (regime, selected_angle_radians) = if signed_contact_line_speed > pinning_speed {
        (ContactLineRegime2::Advancing, Some(advancing_angle))
    } else if signed_contact_line_speed < -pinning_speed {
        (ContactLineRegime2::Receding, Some(receding_angle))
    } else {
        (ContactLineRegime2::Pinned, None)
    };

    Ok(DynamicWettingAnswer2 {
        interface_system_hash: card.content_hash().0,
        regime,
        signed_contact_line_speed,
        pinning_speed,
        receding,
        advancing,
        selected_angle_radians,
    })
}

fn checked_contact_angle(
    card: &InterfaceSystemCard,
    property: &'static str,
    answer: &MaterialAnswer,
) -> Result<f64, DynamicWettingError2> {
    let selected_claim =
        card.claims()
            .claim(answer.receipt.selected)
            .ok_or(DynamicWettingError2::MatDb(MatDbError::ReceiptMismatch {
                field: "selected",
            }))?;
    for (axis, dims) in selected_claim.value.axes() {
        if axis == DYNAMIC_WETTING_SPEED_AXIS && dims != DYNAMIC_WETTING_SPEED_DIMS {
            return Err(DynamicWettingError2::ContactLineSpeedDimsMismatch { property, dims });
        }
    }
    let sample = &answer.evidence.value;
    if sample.dims != Dims::NONE {
        return Err(DynamicWettingError2::NonDimensionlessAngle {
            property,
            dims: sample.dims,
        });
    }
    let value = sample.value;
    if !value.is_finite() || value <= 0.0 || value >= core::f64::consts::PI {
        return Err(DynamicWettingError2::AngleOutOfRange { property, value });
    }
    Ok(value)
}

/// Free-surface simulation state.
#[derive(Clone)]
pub struct FreeSurface {
    /// The lattice (flags: Fluid/Interface/Gas/Wall).
    pub grid: Grid,
    /// Per-cell tracked mass (meaningful for Interface; Fluid uses
    /// Σf, Gas is 0).
    pub mass: Vec<f64>,
    /// Surface tension in lattice units (finite and nonnegative; 0 = off).
    /// Convert SI tension with `sigma_lu = sigma_si * dt^2 / (rho_si * dx^3)`.
    pub sigma: f64,
    /// Contact-line model (curvature ghost at walls).
    pub contact: ContactModel,
    /// Unresolved conversion mass with no adjacent interface recipient.
    /// It remains in the ledger; no location is available to redistribute it.
    /// Every stepping entry requires zero carry because it has no represented
    /// momentum. An unresolved conversion refuses instead of creating carry.
    pub carry: f64,
    /// Cell-conversion statistics (cumulative).
    pub conversions: ConversionStats,
    redistribution: ConversionRedistribution2,
    scratch: Vec<[f64; Q]>,
    fill_raw: Vec<f64>,
    fill_smooth: Vec<f64>,
    planar_contact: Option<wetting::PlanarContactAngle2>,
    planar_contact_field: Option<wetting::PlanarContactField2>,
}

/// Cumulative conversion ledger.
#[derive(Debug, Clone, Copy, Default)]
pub struct ConversionStats {
    /// Interface → fluid events.
    pub to_fluid: u64,
    /// Interface → gas events.
    pub to_gas: u64,
    /// Gas → interface events (closure repair).
    pub gas_to_interface: u64,
    /// Fluid → interface events (closure repair).
    pub fluid_to_interface: u64,
}

const EPS: f64 = 1e-3;

// At a full interface the signed link balance and the streamed population
// sum represent the same inventory at rest, but round independently. Budget
// one rounding per term in each sum, in units of the local carrier density.
// This is only for the upper endpoint. A dry cell has no such inventory.
pub(crate) fn full_cell_roundoff<const N: usize>(mass: f64, rho: f64) -> bool {
    mass > rho && mass - rho <= (2 * N) as f64 * f64::EPSILON * rho
}

impl FreeSurface {
    /// Build from a grid whose flags are already set (Fluid regions,
    /// Gas elsewhere, Wall boundaries). Interface cells are inserted
    /// automatically between fluid and gas; masses initialized
    /// (fluid = ρ, interface = ρ/2).
    ///
    /// # Panics
    /// If surface tension is outside the conservative explicit capillary-wave
    /// domain [`crate::EXPLICIT_CAPILLARY_LATTICE_LIMIT`] at the reference or
    /// actual wet-cell density, or a fluid cell touches a gas cell after
    /// interface insertion (impossible by construction).
    #[must_use]
    pub fn new(mut grid: Grid, sigma: f64, contact: ContactModel) -> FreeSurface {
        assert!(
            crate::admit_explicit_capillary_coefficient(sigma),
            "surface tension exceeds conservative explicit capillary-wave domain"
        );
        let (nx, ny) = (grid.nx, grid.ny);
        // Insert interface cells: any fluid cell with a gas neighbor.
        let mut promote = Vec::new();
        for y in 0..ny {
            for x in 0..nx {
                let i = grid.idx(x, y);
                if grid.flags[i] != Cell::Fluid {
                    continue;
                }
                for q in 1..Q {
                    if let Some(nb) = neighbor(&grid, x, y, q)
                        && grid.flags[nb] == Cell::Gas
                    {
                        promote.push(i);
                        break;
                    }
                }
            }
        }
        for i in promote {
            grid.flags[i] = Cell::Interface;
        }
        let mut mass = vec![0.0f64; nx * ny];
        for (i, m) in mass.iter_mut().enumerate().take(nx * ny) {
            match grid.flags[i] {
                Cell::Fluid | Cell::Interface => {
                    let density = grid.f[i].iter().sum();
                    assert!(
                        crate::admit_explicit_capillary_density(sigma, density),
                        "surface tension exceeds conservative explicit capillary-wave domain at initial density"
                    );
                    *m = if grid.flags[i] == Cell::Fluid { density } else { 0.5 * density };
                }
                _ => {}
            }
        }
        let fs = FreeSurface {
            grid,
            mass,
            sigma,
            contact,
            carry: 0.0,
            conversions: ConversionStats::default(),
            redistribution: ConversionRedistribution2::default(),
            scratch: Vec::new(),
            fill_raw: vec![0.0; nx * ny],
            fill_smooth: vec![0.0; nx * ny],
            planar_contact: None,
            planar_contact_field: None,
        };
        fs.assert_closure();
        fs
    }

    fn assert_closure(&self) {
        for y in 0..self.grid.ny {
            for x in 0..self.grid.nx {
                let i = self.grid.idx(x, y);
                if self.grid.flags[i] != Cell::Fluid {
                    continue;
                }
                for q in 1..Q {
                    if let Some(nb) = neighbor(&self.grid, x, y, q) {
                        assert!(
                            self.grid.flags[nb] != Cell::Gas,
                            "closure violated: fluid touches gas at ({x},{y})"
                        );
                    }
                }
            }
        }
    }

    /// Replace held acceleration in lattice units without advancing the liquid.
    ///
    /// Uses the original Grid force-frame transform and this surface's reusable
    /// collision scratch. Existing external forces remain held. Physical fluid
    /// momentum/stress and density are preserved to population roundoff; tracked
    /// interface mass, topology, capillarity and conversion history do not change.
    /// Invalid inputs leave accepted state unchanged, though scratch may change.
    pub fn rebind_gravity(&mut self, gravity: [f64; 2]) -> Result<(), ForceRebindError2> {
        self.grid.rebind_gravity(gravity, &mut self.scratch)
    }

    /// Replace held lattice acceleration and external volume-force density.
    ///
    /// Supply one external vector per native cell, including gas and walls.
    /// The total force remains `rho*g + external`. This applies no impulse or
    /// work and performs no interface conversion; the next original step uses
    /// the new held load. Admission and publication are atomic as in
    /// [`Grid::rebind_forcing`], with no additional persistent force storage.
    pub fn rebind_forcing(
        &mut self,
        gravity: [f64; 2],
        external: &[[f64; 2]],
    ) -> Result<(), ForceRebindError2> {
        self.grid.rebind_forcing(gravity, external, &mut self.scratch)
    }

    /// Fill fraction of a cell (fluid 1, gas 0, interface m/ρ).
    /// The admitted positive liquid density is used without an absolute floor:
    /// changing density units must not change liquid volume or curvature.
    #[must_use]
    pub fn fill(&self, i: usize) -> f64 {
        match self.grid.flags[i] {
            Cell::Fluid => 1.0,
            Cell::Interface => {
                let rho: f64 = self.grid.f[i].iter().sum();
                (self.mass[i] / rho).clamp(0.0, 1.0)
            }
            _ => 0.0,
        }
    }

    /// The strict ledger: Σ_fluid Σf + Σ_interface m + carry.
    #[must_use]
    pub fn ledger_mass(&self) -> f64 {
        let mut total = self.carry;
        for i in 0..self.grid.nx * self.grid.ny {
            match self.grid.flags[i] {
                Cell::Fluid => total += self.grid.f[i].iter().sum::<f64>(),
                Cell::Interface => total += self.mass[i],
                _ => {}
            }
        }
        total
    }

    /// Count of connected fluid+interface components (4-connectivity)
    /// — the breaking-jet fragment counter.
    #[must_use]
    pub fn fragment_count(&self) -> usize {
        let (nx, ny) = (self.grid.nx, self.grid.ny);
        let wet = |i: usize| matches!(self.grid.flags[i], Cell::Fluid | Cell::Interface);
        let mut seen = vec![false; nx * ny];
        let mut count = 0;
        for start in 0..nx * ny {
            if !wet(start) || seen[start] {
                continue;
            }
            count += 1;
            let mut stack = vec![start];
            seen[start] = true;
            while let Some(i) = stack.pop() {
                let (x, y) = (i % nx, i / nx);
                for q in [1usize, 2, 3, 4] {
                    if let Some(nb) = neighbor(&self.grid, x, y, q)
                        && wet(nb)
                        && !seen[nb]
                    {
                        seen[nb] = true;
                        stack.push(nb);
                    }
                }
            }
        }
        count
    }

    /// Smoothed fill field + curvature-adjusted reference density for
    /// interface reconstruction at cell i.
    fn reference_density(&self, x: usize, y: usize) -> f64 {
        if self.sigma == 0.0 {
            return 1.0;
        }
        let kappa = self.curvature(x, y);
        self.sigma.mul_add(kappa / CS2, 1.0)
    }

    /// Fill-field value with the wall ghost per contact model.
    fn phi_at(&self, i: usize, from: usize) -> f64 {
        match self.grid.flags[i] {
            Cell::Wall => match self.contact {
                ContactModel::Neutral => self.fill_smooth[from],
                ContactModel::Wetting => 1.0,
            },
            _ => self.fill_smooth[i],
        }
    }

    /// Outward liquid curvature in inverse lattice cells. Resolved, wall-free
    /// interfaces use conservative height functions; incomplete stencils retain
    /// the smoothed normal-divergence fallback and its one-cell curvature cap.
    fn curvature(&self, x: usize, y: usize) -> f64 {
        let g = &self.grid;
        let i = g.idx(x, y);
        // Normal components at the four face neighbors via one-sided
        // gradients of the smoothed field; divergence by differencing.
        let phi = |dx: i32, dy: i32| -> f64 {
            if let Some(value) = self.planar_angle_ghost([
                x as i64 + i64::from(dx),
                y as i64 + i64::from(dy),
            ]) {
                return value;
            }
            let xx = offset_coord(x, dx, g.nx, g.periodic_x);
            let yy = offset_coord(y, dy, g.ny, g.periodic_y);
            match (xx, yy) {
                (Some(a), Some(b)) => self.phi_at(g.idx(a, b), i),
                _ => self.fill_smooth[i],
            }
        };
        // The original normal-divergence operator sees axial wall ghosts two
        // cells away. A height stencil must not bypass that wetting support.
        let wall_free = [(-2, 0), (2, 0), (0, -2), (0, 2)]
            .into_iter()
            .all(|(dx, dy)| {
                match (
                    offset_coord(x, dx, g.nx, g.periodic_x),
                    offset_coord(y, dy, g.ny, g.periodic_y),
                ) {
                    (Some(xx), Some(yy)) => g.flags[g.idx(xx, yy)] != Cell::Wall,
                    _ => false,
                }
            });
        let gradient = [phi(1, 0) - phi(-1, 0), phi(0, 1) - phi(0, -1)];
        if wall_free
            && let Some(kappa) = curvature::height_curvature2(gradient, |dx, dy| {
                let xx = offset_coord(x, dx, g.nx, g.periodic_x)?;
                let yy = offset_coord(y, dy, g.ny, g.periodic_y)?;
                let sample = g.idx(xx, yy);
                (g.flags[sample] != Cell::Wall).then_some(self.fill_raw[sample])
            })
        {
            return kappa.clamp(-1.0, 1.0);
        }
        let nhat = |dx: i32, dy: i32| -> [f64; 2] {
            let gx = (phi(dx + 1, dy) - phi(dx - 1, dy)) / 2.0;
            let gy = (phi(dx, dy + 1) - phi(dx, dy - 1)) / 2.0;
            let m = gx.hypot(gy).max(1e-9);
            [-gx / m, -gy / m]
        };
        let div = (nhat(1, 0)[0] - nhat(-1, 0)[0]) / 2.0 + (nhat(0, 1)[1] - nhat(0, -1)[1]) / 2.0;
        div.clamp(-1.0, 1.0)
    }

    fn refresh_fill(&mut self) {
        let (nx, ny) = (self.grid.nx, self.grid.ny);
        // One frozen geometry serves capillary pressure and antisymmetric
        // mass exchange. Wall ghosts cannot observe masses already changed
        // during this step's streaming traversal.
        for i in 0..nx * ny {
            self.fill_raw[i] = self.fill(i);
        }
        for y in 0..ny {
            for x in 0..nx {
                let i = self.grid.idx(x, y);
                if self.grid.flags[i] == Cell::Wall {
                    self.fill_smooth[i] = self.fill_raw[i];
                    continue;
                }
                let mut acc = self.fill_raw[i];
                let mut count = 1.0;
                for q in 1..Q {
                    if let Some(value) = self.planar_angle_ghost_in([
                        x as i64 + i64::from(E[q].0),
                        y as i64 + i64::from(E[q].1),
                    ], &self.fill_raw) {
                        acc += value;
                        count += 1.0;
                    } else if let Some(nb) = neighbor(&self.grid, x, y, q)
                        && self.grid.flags[nb] != Cell::Wall
                    {
                        acc += self.fill_raw[nb];
                        count += 1.0;
                    }
                }
                self.fill_smooth[i] = acc / count;
            }
        }
    }

    /// One free-surface step: collide, mass exchange + reconstruction
    /// + stream, then carry signed conversion mass and its physical momentum
    /// through adjacent capacity. The selected angular policy also applies.
    /// Uses the same staged owner as [`Self::step_with_momentum`]; no part of a
    /// refused step is published. Use that entry for typed errors and a
    /// conversion balance.
    ///
    /// # Panics
    /// If the surface tension or actual pre-step/streamed liquid density leaves
    /// the conservative explicit capillary-wave domain. Refuses before mutating
    /// physical state.
    /// Also refuses a changed planar wall topology or a conflicting legacy
    /// contact model after assigning an equilibrium angle.
    /// Also panics on an inadmissible gas-pressure endpoint, unresolved local
    /// mass/momentum, insufficient conversion capacity or a wet state outside
    /// the finite positive-population, low-Mach domain. Every refusal preserves
    /// the accepted populations, tracked liquid mass and conversion counters.
    pub fn step(&mut self) {
        self.step_with_momentum(&fs_exec::CancelGate::new_clock_free())
            .expect("conservative free-surface step");
    }

    fn stream_step(
        &mut self,
        gate: Option<&fs_exec::CancelGate>,
    ) -> Result<(), FreeSurfaceMomentumError2> {
        self.stream_step_with_pressure(gate, None)
            .map_err(|error| match error {
                FreeSurfacePressureError2::Cancelled => FreeSurfaceMomentumError2::Cancelled,
                FreeSurfacePressureError2::Invalid { reason, .. } => {
                    FreeSurfaceMomentumError2::Invalid(reason)
                }
            })
    }

    // All stepping entries share collision, mass exchange and force-consistent
    // gas reconstruction before the same conservative conversion owner admits
    // and publishes their complete candidate.
    fn stream_step_with_pressure(
        &mut self,
        gate: Option<&fs_exec::CancelGate>,
        pressure: Option<&pressure::GasPressure2<'_>>,
    ) -> Result<(), FreeSurfacePressureError2> {
        pressure::check_cancel(gate)?;
        if !crate::admit_explicit_capillary_coefficient(self.sigma) {
            return Err(FreeSurfacePressureError2::Invalid {
                coordinates: None,
                reason: "surface tension exceeds conservative explicit capillary-wave domain",
            });
        }
        if let Some(contact) = self.planar_contact {
            if self.contact != ContactModel::Neutral || self.admit_planar_wall(contact.wall).is_err() {
                return Err(FreeSurfacePressureError2::Invalid {
                    coordinates: None,
                    reason: "planar wetting wall topology or neutral fallback changed after admission",
                });
            }
        }
        if let Some(field) = &self.planar_contact_field {
            if self.contact != ContactModel::Neutral || self.admit_planar_wall(field.wall).is_err() {
                return Err(FreeSurfacePressureError2::Invalid {
                    coordinates: None,
                    reason: "dynamic wetting wall topology or neutral fallback changed after admission",
                });
            }
        }
        let (nx, ny) = (self.grid.nx, self.grid.ny);
        self.refresh_fill();
        self.grid.collide_into(&mut self.scratch);
        let post = std::mem::take(&mut self.scratch);
        // Complete gas reconstruction before publishing populations or mass.
        let mut new_f = self.grid.f.clone();
        for y in 0..ny {
            pressure::check_cancel(gate)?;
            for x in 0..nx {
                let i = self.grid.idx(x, y);
                let flag = self.grid.flags[i];
                if !matches!(flag, Cell::Fluid | Cell::Interface) {
                    continue;
                }
                // Stream (pull) with reconstruction from gas sources.
                let mm = self.grid.moments(i);
                if !crate::admit_explicit_capillary_density(self.sigma, mm.rho) {
                    return Err(FreeSurfacePressureError2::Invalid {
                        coordinates: Some([x, y]),
                        reason: "surface tension exceeds conservative explicit capillary-wave domain at current density",
                    });
                }
                // Curvature, physical velocity and the Guo half-source frame
                // are common to this cell. Only a distinct link load requires
                // another gas equilibrium evaluation.
                let mut gas_equilibrium = pressure::GasEquilibrium2::default();
                let mut body_pressure_source: Option<[f64; Q]> = None;
                for q in 0..Q {
                    let src = self.grid.source(x, y, q);
                    new_f[i][q] = match src {
                        Some(s) if self.grid.flags[s] == Cell::Gas => {
                            // The held external force is already known. Gravity's
                            // rho*g term must use the streamed endpoint density;
                            // retain its even source for a single scalar closure.
                            // Keep the historical constant-force arithmetic exact.
                            let force = if self.grid.g == [0.0; 2] {
                                core::array::from_fn(|d| {
                                    mm.rho * self.grid.g[d] + self.grid.fext[i][d]
                                })
                            } else {
                                let e = [f64::from(E[q].0), f64::from(E[q].1)];
                                let eu = e[0] * mm.u[0] + e[1] * mm.u[1];
                                let eg = e[0] * self.grid.g[0] + e[1] * self.grid.g[1];
                                let ug = mm.u[0] * self.grid.g[0] + mm.u[1] * self.grid.g[1];
                                body_pressure_source.get_or_insert([0.0; Q])[q] =
                                    crate::W[q] * (-ug / CS2 + eu * eg / (CS2 * CS2));
                                self.grid.fext[i]
                            };
                            let eq = gas_equilibrium.at_link(
                                || self.reference_density(x, y),
                                mm.u,
                                force,
                                pressure,
                                GasPressureLink2 {
                                    liquid_cell: [x, y],
                                    gas_cell: [s % nx, s / nx],
                                    incoming_direction: q,
                                },
                            )?;
                            eq[q] + eq[OPP[q]] - post[i][OPP[q]]
                        }
                        Some(s) if self.grid.flags[s] == Cell::Wall => post[i][OPP[q]],
                        Some(s) => post[s][q],
                        None => post[i][OPP[q]],
                    };
                }
                if let Some(coefficients) = body_pressure_source {
                    // f_next[q] = f_base[q] - rho_next*A_q on gas links only.
                    // Summing gives rho_next = sum(f_base)/(1 + sum(A)). This
                    // is physical force evolution, not a held-load reframe.
                    let denominator = 1.0 + coefficients.iter().sum::<f64>();
                    let rho = new_f[i].iter().sum::<f64>() / denominator;
                    if !denominator.is_finite()
                        || denominator <= 0.0
                        || !rho.is_finite()
                        || rho <= 0.0
                    {
                        return Err(FreeSurfacePressureError2::Invalid {
                            coordinates: Some([x, y]),
                            reason: "density-dependent gas pressure has no positive finite endpoint",
                        });
                    }
                    for (population, coefficient) in new_f[i].iter_mut().zip(coefficients) {
                        if coefficient != 0.0 {
                            *population -= rho * coefficient;
                        }
                    }
                    let actual: f64 = new_f[i].iter().sum();
                    let allowance =
                        64.0 * f64::EPSILON * new_f[i].iter().map(|value| value.abs()).sum::<f64>();
                    if !allowance.is_finite() || actual <= 0.0 || (actual - rho).abs() > allowance {
                        return Err(FreeSurfacePressureError2::Invalid {
                            coordinates: Some([x, y]),
                            reason: "density-dependent gas pressure exceeds population roundoff",
                        });
                    }
                }
                // A dry interface has zero tracked mass, not zero carrier
                // density. Enforce that denominator even with capillarity off,
                // before either populations or mass are published.
                if !crate::admit_explicit_capillary_density(self.sigma, new_f[i].iter().sum()) {
                    return Err(FreeSurfacePressureError2::Invalid {
                        coordinates: Some([x, y]),
                        reason: "nonpositive or nonfinite streamed density, or explicit capillary-wave bound exceeded",
                    });
                }
            }
        }
        pressure::check_cancel(gate)?;
        // The same antisymmetric exchange uses the frozen post populations
        // and pre-step fill. No extra buffer or duplicate link work is needed;
        // a late pressure refusal cannot leave an earlier cell's mass changed.
        // Fluid cells' Σf tracks their mass through ordinary streaming.
        for y in 0..ny {
            for x in 0..nx {
                let i = self.grid.idx(x, y);
                if self.grid.flags[i] != Cell::Interface {
                    continue;
                }
                let mut dm = 0.0f64;
                for q in 1..Q {
                    if let Some(nb) = neighbor(&self.grid, x, y, q) {
                        let w = match self.grid.flags[nb] {
                            Cell::Fluid => 1.0,
                            Cell::Interface => f64::midpoint(self.fill_raw[i], self.fill_raw[nb]),
                            _ => 0.0,
                        };
                        if w > 0.0 {
                            dm += w * (post[nb][OPP[q]] - post[i][q]);
                        }
                    }
                }
                self.mass[i] += dm;
            }
        }
        self.grid.f = new_f;
        self.scratch = post;
        Ok(())
    }

    fn conversion_cascade(
        &mut self,
        mut report: Option<&mut ConversionMomentumReport2>,
        mut capture_source: impl FnMut(&Self, usize),
    ) -> Result<Vec<(usize, f64)>, FreeSurfaceMomentumError2> {
        let (nx, ny) = (self.grid.nx, self.grid.ny);
        let conservative = report.is_some();
        let tolerance = if conservative { 0.0 } else { EPS };
        // Fluid mass is Σf; interface mass tracked. Conversions:
        let mut excess = Vec::new();
        let mut to_fluid = Vec::new();
        let mut to_gas = Vec::new();
        for i in 0..nx * ny {
            if self.grid.flags[i] != Cell::Interface {
                continue;
            }
            let rho: f64 = self.grid.f[i].iter().sum();
            if let Some(report) = report.as_deref_mut()
                && full_cell_roundoff::<Q>(self.mass[i], rho)
            {
                report.record_full_cell_roundoff(self.mass[i] - rho, self.grid.moments(i).u)?;
                self.mass[i] = rho;
            } else if self.mass[i] > (1.0 + tolerance) * rho {
                to_fluid.push(i);
            } else if self.mass[i] < -tolerance * rho {
                to_gas.push(i);
            }
        }
        // Interface → fluid: retain each local excess; gas neighbors become
        // interface (closure).
        for &i in &to_fluid {
            capture_source(self, i);
            let rho: f64 = self.grid.f[i].iter().sum();
            excess.push((i, self.mass[i] - rho));
            self.grid.flags[i] = Cell::Fluid;
            self.mass[i] = rho;
            self.conversions.to_fluid += 1;
            let (x, y) = (i % nx, i / nx);
            for q in 1..Q {
                if let Some(nb) = neighbor(&self.grid, x, y, q)
                    && self.grid.flags[nb] == Cell::Gas
                {
                    // Initialize from the average of wet neighbors.
                    let (nbx, nby) = (nb % nx, nb / nx);
                    let mut rho_avg = 0.0;
                    let mut u_avg = [0.0f64; 2];
                    let mut cnt = 0.0;
                    for q2 in 1..Q {
                        if let Some(nn) = neighbor(&self.grid, nbx, nby, q2)
                            && matches!(self.grid.flags[nn], Cell::Fluid | Cell::Interface)
                        {
                            let m2 = self.grid.moments(nn);
                            rho_avg += m2.rho;
                            u_avg[0] += m2.u[0];
                            u_avg[1] += m2.u[1];
                            cnt += 1.0;
                        }
                    }
                    if cnt > 0.0 {
                        rho_avg /= cnt;
                        u_avg[0] /= cnt;
                        u_avg[1] /= cnt;
                    } else {
                        rho_avg = 1.0;
                    }
                    // Neighbors supply physical (half-force corrected)
                    // velocity. Initialize the receiving cell in its own Guo
                    // frame, including its density-dependent gravity and
                    // independently prescribed force density. An unshifted
                    // equilibrium would add another F/(2 rho) velocity; merely
                    // shifting u would leave a spurious F F/(4 rho) stress.
                    let force = core::array::from_fn(|d| {
                        rho_avg * self.grid.g[d] + self.grid.fext[nb][d]
                    });
                    let mut populations = equilibrium(rho_avg, u_avg[0], u_avg[1]);
                    if force != [0.0; 2] {
                        crate::thermal::forcing::reframe2(
                            &mut populations, u_avg, [0.0; 2], force,
                        );
                    }
                    if conservative {
                        // Validate before this new wet cell becomes a donor
                        // for the next initialization in the same cascade.
                        momentum::admit_initialized_cell(&populations, force)?;
                    }
                    self.grid.f[nb] = populations;
                    self.grid.flags[nb] = Cell::Interface;
                    self.mass[nb] = 0.0;
                    self.conversions.gas_to_interface += 1;
                }
            }
        }
        // Interface → gas: retain each local deficit; fluid neighbors become
        // interface (their Σf IS their mass — ledger unchanged).
        for &i in &to_gas {
            if self.grid.flags[i] != Cell::Interface {
                continue; // may have been re-flagged by the cascade
            }
            capture_source(self, i);
            excess.push((i, self.mass[i]));
            self.grid.flags[i] = Cell::Gas;
            self.mass[i] = 0.0;
            self.conversions.to_gas += 1;
            let (x, y) = (i % nx, i / nx);
            for q in 1..Q {
                if let Some(nb) = neighbor(&self.grid, x, y, q)
                    && self.grid.flags[nb] == Cell::Fluid
                {
                    self.grid.flags[nb] = Cell::Interface;
                    self.mass[nb] = self.grid.f[nb].iter().sum();
                    self.conversions.fluid_to_interface += 1;
                }
            }
        }
        Ok(excess)
    }

    // Historical mass-only reference for the existing conversion fixtures.
    // All public steps use the conservative momentum owner instead.
    #[cfg(test)]
    fn apply_conversions(&mut self) {
        let excess = self
            .conversion_cascade(None, |_, _| {})
            .expect("legacy conversion has no momentum admission");
        let nx = self.grid.nx;
// Redistribute after the flag cascade, only beside each converted
        // cell. A global pool would change distant droplets' capillary pressure
        // and exchange their heat even though no physical link joins them.
        for (i, amount) in excess {
            if amount == 0.0 {
                continue;
            }
            let (x, y) = (i % nx, i / nx);
            let mut recipients = [0; Q - 1];
            let mut count = 0;
            for q in 1..Q {
                if let Some(nb) = neighbor(&self.grid, x, y, q)
                    && self.grid.flags[nb] == Cell::Interface
                    && !recipients[..count].contains(&nb)
                {
                    // Small periodic domains can map several links to one cell.
                    recipients[count] = nb;
                    count += 1;
                }
            }
            if count == 0 {
                // This scalar ledger has no spatial provenance. Retain an
                // orphan excess/debt instead of feeding a disconnected drop.
                self.carry += amount;
                continue;
            }
            let share = amount / count as f64;
            let mut remaining = amount;
            for (j, &recipient) in recipients[..count].iter().enumerate() {
                let transfer = if j + 1 == count { remaining } else { share };
                self.mass[recipient] += transfer;
                remaining -= transfer;
            }
        }
    }
}

fn offset_coord(coord: usize, delta: i32, n: usize, periodic: bool) -> Option<usize> {
    assert!(n > 0, "grid dimension must be positive");
    let mut out = coord;
    if delta >= 0 {
        for _ in 0..delta {
            if out + 1 == n {
                if periodic {
                    out = 0;
                } else {
                    return None;
                }
            } else {
                out += 1;
            }
        }
    } else {
        for _ in 0..(-delta) {
            if out == 0 {
                if periodic {
                    out = n - 1;
                } else {
                    return None;
                }
            } else {
                out -= 1;
            }
        }
    }
    Some(out)
}

/// Neighbor cell index in direction q (None across non-periodic
/// boundaries).
fn neighbor(grid: &Grid, x: usize, y: usize, q: usize) -> Option<usize> {
    let (ex, ey) = E[q];
    let xx = offset_coord(x, ex, grid.nx, grid.periodic_x)?;
    let yy = offset_coord(y, ey, grid.ny, grid.periodic_y)?;
    Some(grid.idx(xx, yy))
}

/// A closed-box dam-break fixture: walls on all four sides, a fluid
/// column of `a × 2a` cells in the lower-left corner, gas elsewhere,
/// gravity `g` pointing down.
#[must_use]
pub fn dam_break(
    nx: usize,
    ny: usize,
    a: usize,
    g: f64,
    sigma: f64,
    contact: ContactModel,
) -> FreeSurface {
    let mut grid = Grid::uniform(nx, ny, 0.55);
    grid.periodic_x = false;
    grid.periodic_y = false;
    for i in 0..nx * ny {
        grid.flags[i] = Cell::Gas;
    }
    for x in 0..nx {
        let b = grid.idx(x, 0);
        grid.flags[b] = Cell::Wall;
        let t = grid.idx(x, ny - 1);
        grid.flags[t] = Cell::Wall;
    }
    for y in 0..ny {
        let l = grid.idx(0, y);
        grid.flags[l] = Cell::Wall;
        let r = grid.idx(nx - 1, y);
        grid.flags[r] = Cell::Wall;
    }
    for y in 1..=(2 * a).min(ny - 2) {
        for x in 1..=a.min(nx - 2) {
            let i = grid.idx(x, y);
            grid.flags[i] = Cell::Fluid;
        }
    }
    grid.rebind_gravity([0.0, -g], &mut Vec::new())
        .expect("dam-break gravity must admit a finite physical rest state");
    FreeSurface::new(grid, sigma, contact)
}

/// Surge-front x position (rightmost wet cell in the bottom fluid
/// row), in cells from the left wall.
#[must_use]
pub fn surge_front(fs: &FreeSurface) -> usize {
    let mut front = 0;
    for x in 1..fs.grid.nx - 1 {
        let i = fs.grid.idx(x, 1);
        if matches!(fs.grid.flags[i], Cell::Fluid | Cell::Interface) {
            front = x;
        }
    }
    front
}

#[cfg(test)]
mod capillary_tests {
    use super::*;

    #[test]
    fn g3_fill_volume_and_curvature_ignore_density_normalization() {
        // The same disk and physical mass can be represented with reciprocal
        // choices of lattice density and density unit. Geometry uses m/rho,
        // including below the former absolute 1e-12 density floor. This tests
        // initial geometry, not the separate reference-one pressure boundary.
        let make = |scale: f64| {
            let mut grid = Grid::uniform(12, 12, 0.8);
            grid.periodic_x = false;
            grid.periodic_y = false;
            let mut fills = vec![0.0; 144];
            for y in 0..12 {
                for x in 0..12 {
                    let cell = grid.idx(x, y);
                    let radius = (x as f64 - 5.5).hypot(y as f64 - 5.5);
                    let fill = (4.5 - radius).clamp(0.0, 1.0);
                    fills[cell] = fill;
                    grid.flags[cell] = if fill == 0.0 {
                        Cell::Gas
                    } else if fill == 1.0 {
                        Cell::Fluid
                    } else {
                        Cell::Interface
                    };
                    let density = scale * (0.75 + 0.125 * ((x + 2 * y) % 5) as f64);
                    grid.f[cell] = equilibrium(density, 0.02, -0.01);
                }
            }
            let mut surface = FreeSurface::new(grid, 0.0, ContactModel::Neutral);
            for (cell, fill) in fills.iter().enumerate() {
                surface.mass[cell] = fill * surface.grid.f[cell].iter().sum::<f64>();
            }
            surface.refresh_fill();
            (surface, fills.iter().sum::<f64>())
        };
        let (reference, expected_volume) = make(1.0);
        for scale in [2.0_f64.powi(-60), 2.0_f64.powi(-40), 2.0_f64.powi(40)] {
            let (surface, _) = make(scale);
            assert_eq!(surface.fill_raw, reference.fill_raw);
            assert_eq!(surface.fill_smooth, reference.fill_smooth);
            let volume: f64 = (0..144).map(|cell| surface.fill(cell)).sum();
            assert!((volume - expected_volume).abs() < 2e-13);
            assert_eq!(surface.ledger_mass() / scale, reference.ledger_mass());
            let mut curved = 0;
            for y in 0..12 {
                for x in 0..12 {
                    let cell = surface.grid.idx(x, y);
                    if surface.grid.flags[cell] == Cell::Interface {
                        let curvature = surface.curvature(x, y);
                        assert_eq!(curvature, reference.curvature(x, y));
                        curved += usize::from(curvature.abs() > 0.01);
                    }
                }
            }
            assert!(curved > 0);
        }
    }

    #[test]
    fn g0_zero_density_wet_initial_cell_is_refused_without_a_floor() {
        let mut grid = Grid::uniform(4, 4, 0.8);
        grid.f[5] = [0.0; Q];
        assert!(
            std::panic::catch_unwind(|| { FreeSurface::new(grid, 0.0, ContactModel::Neutral) })
                .is_err()
        );
    }

    #[test]
    fn g0_zero_tension_stream_refuses_nonpositive_density_before_publication() {
        let mut grid = Grid::uniform(8, 8, 0.8);
        grid.flags.fill(Cell::Gas);
        let cell = grid.idx(3, 3);
        grid.flags[cell] = Cell::Interface;
        grid.f[cell] = equilibrium(12.0, 0.0, 0.0);
        let mut surface = FreeSurface::new(grid, 0.0, ContactModel::Neutral);
        let before = surface.clone();
        // All eight moving links face gas at rho=1. At rest this pressure
        // reconstruction would give rho_next=(10-rho)/9 < 0. Positive initial
        // density alone is insufficient to admit this finite timestep.
        assert!(
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                surface.step();
            }))
            .is_err()
        );
        assert_eq!(surface.grid.f, before.grid.f);
        assert_eq!(surface.grid.flags, before.grid.flags);
        assert_eq!(surface.mass, before.mass);
        assert_eq!(surface.carry, before.carry);
        assert_eq!(surface.ledger_mass(), before.ledger_mass());
        assert_eq!(surface.conversions.to_fluid, 0);
        assert_eq!(surface.conversions.gas_to_interface, 0);
    }

    #[test]
    fn g0_dry_interface_retains_positive_carrier_density() {
        let mut grid = Grid::uniform(8, 8, 0.8);
        grid.flags.fill(Cell::Gas);
        let cell = grid.idx(3, 3);
        grid.flags[cell] = Cell::Interface;
        let mut surface = FreeSurface::new(grid, 0.0, ContactModel::Neutral);
        // Newly created interface cells carry an interpolated liquid carrier
        // with zero liquid inventory until mass arrives through a wet link.
        surface.mass[cell] = 0.0;
        assert_eq!(surface.fill(cell), 0.0);
        surface.step();
        assert_eq!(surface.grid.flags[cell], Cell::Interface);
        assert_eq!(surface.fill(cell), 0.0);
        assert_eq!(surface.ledger_mass(), 0.0);
        let state = surface.grid.moments(cell);
        assert!(state.rho.is_finite() && state.rho > 0.0);
        assert!(state.u.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn g1_conversion_preserves_physical_velocity_and_stress_at_unequal_density() {
        for density_scale in [0.4, 1.0, 2.5] {
            let mut sim = separated_drops();
            let velocity = [0.03, -0.01];
            sim.grid.g = [0.005, -0.003];
            for cell in 0..sim.grid.f.len() {
                sim.grid.fext[cell] = [0.002 * (1.0 + (cell % 3) as f64), -0.003];
                if matches!(sim.grid.flags[cell], Cell::Fluid | Cell::Interface) {
                    let rho = density_scale * (0.9 + 0.05 * (cell % 5) as f64);
                    let force = core::array::from_fn(|d| {
                        rho * sim.grid.g[d] + sim.grid.fext[cell][d]
                    });
                    let mut f = equilibrium(rho, velocity[0], velocity[1]);
                    crate::thermal::forcing::reframe2(&mut f, velocity, [0.0; 2], force);
                    sim.grid.f[cell] = f;
                    sim.mass[cell] = 0.5 * f.iter().sum::<f64>();
                }
            }
            let donor = sim.grid.idx(7, 5);
            sim.mass[donor] = 1.2 * sim.grid.f[donor].iter().sum::<f64>();
            let old_flags = sim.grid.flags.clone();
            let mass = sim.ledger_mass();
            sim.apply_conversions();
            assert!((sim.ledger_mass() - mass).abs() < 2e-12);
            let mut created = 0;
            for (cell, &old) in old_flags.iter().enumerate() {
                if old != Cell::Gas || sim.grid.flags[cell] != Cell::Interface {
                    continue;
                }
                created += 1;
                let actual = sim.grid.moments(cell);
                let force: [f64; 2] = core::array::from_fn(|d| {
                    actual.rho * sim.grid.g[d] + sim.grid.fext[cell][d]
                });
                for a in 0..2 {
                    assert!((actual.u[a] - velocity[a]).abs() < 2e-14);
                    for b in 0..2 {
                        // Independent physical second moment: restore the
                        // Guo half-source tensor, then compare with rho(cs²I+uu).
                        let raw = sim.grid.f[cell].iter().zip(E).map(|(f, e)| {
                            let e = [f64::from(e.0), f64::from(e.1)];
                            f * e[a] * e[b]
                        }).sum::<f64>();
                        let physical = raw
                            + 0.5 * (actual.u[a] * force[b] + actual.u[b] * force[a]);
                        let expected = actual.rho
                            * (velocity[a] * velocity[b] + if a == b { CS2 } else { 0.0 });
                        assert!((physical - expected).abs() < 2e-14 * density_scale);
                    }
                }
            }
            assert!(created > 0);
        }
    }

    fn separated_drops() -> FreeSurface {
        let mut grid = Grid::uniform(24, 12, 0.8);
        grid.periodic_x = false;
        grid.periodic_y = false;
        for y in 0..12 {
            for x in 0..24 {
                let i = grid.idx(x, y);
                grid.flags[i] =
                    if (3..8).contains(&y) && ((3..8).contains(&x) || (16..21).contains(&x)) {
                        Cell::Fluid
                    } else {
                        Cell::Gas
                    };
            }
        }
        FreeSurface::new(grid, 0.002, ContactModel::Neutral)
    }

    #[test]
    fn g0_conversion_excess_and_debt_stay_with_their_drop() {
        for amount in [0.25, -0.25] {
            let mut sim = separated_drops();
            let donor = sim.grid.idx(7, 5);
            assert_eq!(sim.grid.flags[donor], Cell::Interface);
            let rho = sim.grid.f[donor].iter().sum::<f64>();
            sim.mass[donor] = if amount > 0.0 { rho + amount } else { amount };
            let mass = sim.ledger_mass();
            let distant: Vec<_> = (0..sim.mass.len())
                .filter(|&i| i % sim.grid.nx >= 14)
                .map(|i| (i, sim.mass[i].to_bits(), sim.grid.flags[i], sim.grid.f[i]))
                .collect();
            sim.apply_conversions();
            assert!((sim.ledger_mass() - mass).abs() < 1e-12);
            assert_eq!(sim.carry, 0.0);
            assert_eq!(
                sim.grid.flags[donor],
                if amount > 0.0 { Cell::Fluid } else { Cell::Gas }
            );
            for (i, mass_bits, flag, populations) in distant {
                assert_eq!(sim.mass[i].to_bits(), mass_bits);
                assert_eq!(sim.grid.flags[i], flag);
                assert_eq!(sim.grid.f[i], populations);
            }
        }
    }

    #[test]
    fn g0_unlocated_carry_does_not_feed_a_disconnected_interface() {
        let mut sim = separated_drops();
        let donor = sim.grid.idx(11, 5);
        sim.grid.flags[donor] = Cell::Interface;
        sim.mass[donor] = -0.25;
        let distant = sim.mass.clone();
        let mass = sim.ledger_mass();
        sim.apply_conversions();
        assert_eq!(sim.carry, -0.25);
        assert!((sim.ledger_mass() - mass).abs() < 1e-12);
        for (i, &before) in distant.iter().enumerate() {
            if i != donor {
                assert_eq!(sim.mass[i].to_bits(), before.to_bits());
            }
        }
        let retained = sim.mass.clone();
        sim.apply_conversions();
        assert_eq!(sim.carry, -0.25);
        assert_eq!(sim.mass, retained);
    }

    fn planar_wall_fixture() -> FreeSurface {
        let mut grid = Grid::uniform(12, 12, 0.8);
        grid.periodic_x = false;
        grid.periodic_y = false;
        for y in 0..12 {
            for x in 0..12 {
                let i = grid.idx(x, y);
                grid.flags[i] = if x == 0 {
                    Cell::Wall
                } else if y < 5 {
                    Cell::Fluid
                } else {
                    Cell::Gas
                };
            }
        }
        let mut sim = FreeSurface::new(grid, 0.002, ContactModel::Neutral);
        sim.refresh_fill();
        sim
    }

    #[test]
    fn wall_curvature_uses_the_frozen_geometry_until_refresh() {
        let mut sim = planar_wall_fixture();
        let interface = sim.grid.idx(1, 4);
        let wall = sim.grid.idx(0, 4);
        let ghost = sim.phi_at(wall, interface);
        let pressure_density = sim.reference_density(1, 4);
        sim.mass[interface] *= 0.1;
        assert_eq!(sim.phi_at(wall, interface), ghost);
        assert_eq!(sim.reference_density(1, 4), pressure_density);
        sim.refresh_fill();
        assert_ne!(sim.phi_at(wall, interface), ghost);
    }

    #[test]
    fn height_function_preserves_the_existing_wetting_stencil() {
        let mut sim = planar_wall_fixture();
        // The three height columns at x=1,2,3 do not touch x=0, but
        // normal divergence uses the wall ghost at x-2. Preserve that law.
        let neutral = sim.reference_density(2, 4);
        sim.contact = ContactModel::Wetting;
        let wetting = sim.reference_density(2, 4);
        assert!((neutral - wetting).abs() > 1e-9);
    }

    #[test]
    fn planar_capillary_equilibrium_has_no_pressure_or_velocity_jump() {
        let mut grid = Grid::uniform(16, 16, 0.8);
        grid.periodic_y = false;
        for y in 8..16 {
            for x in 0..16 {
                let i = grid.idx(x, y);
                grid.flags[i] = Cell::Gas;
            }
        }
        let mut sim = FreeSurface::new(grid, 0.003, ContactModel::Neutral);
        let initial_mass = sim.ledger_mass();
        for _ in 0..20 {
            sim.step();
        }
        assert!((sim.ledger_mass() - initial_mass).abs() < 1e-11);
        for i in 0..16 * 16 {
            if matches!(sim.grid.flags[i], Cell::Fluid | Cell::Interface) {
                let state = sim.grid.moments(i);
                assert!((state.rho - 1.0).abs() < 1e-12);
                assert!(state.u[0].hypot(state.u[1]) < 1e-12);
            }
        }
    }

    #[test]
    fn g0_public_capillarity_or_density_change_refuses_before_the_dense_step_mutates_state() {
        for reduce_density in [false, true] {
            let mut sim = planar_wall_fixture();
            if reduce_density {
                sim.sigma = 0.06;
                let cell = sim.grid.idx(2, 4);
                assert_eq!(sim.grid.flags[cell], Cell::Interface);
                sim.grid.f[cell] = equilibrium(0.5, 0.0, 0.0);
                sim.mass[cell] *= 0.5;
            } else {
                sim.sigma = 1.01 * crate::EXPLICIT_CAPILLARY_LATTICE_LIMIT;
            }
            let populations = sim.grid.f.clone();
            let mass = sim.mass.clone();
            let flags = sim.grid.flags.clone();
            assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| sim.step())).is_err());
            assert_eq!(sim.grid.f, populations);
            assert_eq!(sim.mass, mass);
            assert_eq!(sim.grid.flags, flags);
        }
    }
}
