//! Free-surface 3-D on sparse active tiles (bead sxnm, plan §15.3): the
//! pour primitive's physics layer.
//!
//! This is a FAITHFUL PORT of the 2-D Körner-style VOF machinery in
//! `crate::freesurface` onto the D3Q19 sparse active-tile grid — the same
//! cell taxonomy (fluid / interface / gas), the same pairwise-antisymmetric
//! mass exchange, the same gas-side population reconstruction, the same
//! conversion cascade carrying signed mass and physical momentum, and the same
//! surface-tension reference-density port. Resolved interfaces use volume-
//! fraction height functions; incomplete stencils retain smoothed-fill
//! curvature with the contact-model wall ghost. An opt-in planar equilibrium
//! contact-angle boundary supplies a geometric wall ghost to that same
//! curvature and pressure-reconstruction operator.
//!
//! Sparse specifics owned by this layer:
//! - Streaming treats inactive tiles and out-of-domain space as WALL (exactly
//!   the sparse sweep's convention); interface cells are inserted only between
//!   fluid and gas. Height geometry treats unallocated interior nonsolid tiles
//!   as empty gas, so storage maintenance does not move a resolved surface.
//! - Tile activation as fluid advances: when the conversion cascade must
//!   promote a gas cell that lives in an inactive in-domain tile, that tile
//!   is activated first (equilibrium-initialized, all lanes gas, zero
//!   tracked mass) — the WS1-D hook this bead exists to consume.
//! - Per-lane classification and tracked mass are keyed by Morton key, so
//!   slot reshuffles from activation cannot move free-surface state.
//!
//! Determinism: every sweep runs in ascending Morton-key order and
//! ascending lane order; conversion cascades process cells in collection
//! order; ties cannot depend on activation history (the sparse layer
//! guarantees set-only ordering).
//!
//! No-claims: this layer claims mass-ledger conservation (tracked per step,
//! worst violation exposed) and deterministic replay — not throughput, not
//! turbulence physics or calibrated contact-line dynamics. Height functions
//! require a resolved single interface; near walls and unresolved topology
//! the smoothed-fill closure remains. The imposed equilibrium-angle
//! closure is limited to one planar domain wall; it supplies no hysteresis,
//! thermocapillary stress, moving contact-line geometry or surface-energy balance.
//! Prescribed tangential motion of a completely flooded domain wall is a
//! separate optional entry; its geometric plane and liquid cell coverage stay fixed.

use std::collections::BTreeMap;

use fs_exec::CancelGate;

use crate::lattice3::{D3q19, ViscousLattice3};

use super::sparse::{SparseError3, SparseGrid3, demorton3, morton3};
use super::{CollisionError3, E3, OPP3, Q3, TILE, equilibrium3};

pub mod rheology;
/// Explicit local Smagorinsky exploration on the original wet-cell trajectory.
pub mod sgs;
mod kinematics;
pub use kinematics::{
    FreeSurfaceKinematics3, FreeSurfaceKinematicsError3, FreeSurfaceKinematicsSample3,
    FreeSurfaceKinematicsWorkspace3, WetGradientStencil3,
};

mod initial;
pub use initial::FreeSurfaceInitialCell3;
pub(crate) mod pressure;
pub use pressure::GasPressureLink3;
mod curvature;
mod forcing;
pub use forcing::BodyAccelerationField3;
mod conversion_momentum;
mod impulse;
pub use impulse::{
    FreeSurfaceImpulseCandidate3, FreeSurfaceImpulseCell3, FreeSurfaceImpulseReadback3,
    FreeSurfaceImpulseStencil3,
};
mod refinement;
pub use refinement::{DyadicRefinementControls3, DyadicRefinementInventory3, DyadicRefinementReport3};
pub use conversion_momentum::ConversionMomentumReport3;
mod geometry;
mod motion;
mod solid_loads;
pub use solid_loads::{SubmergedSolid3, SubmergedSolidLoadControls3, SubmergedSolidLoads3};
pub use motion::{
    PlanarPistonRemapReport3, PlanarRigidWallMotion3, PlanarRigidWallPairReport3, PlanarRigidWallReport3,
    PlanarWallFaceExchange3, PlanarWallFieldControls3, PlanarWallFieldReport3,
    PlanarWallMotionReport3, PlanarWallVelocityField3,
};
pub(crate) mod thermocapillary;
pub(crate) mod transport;
mod bulk;
pub(crate) mod wetting;
#[cfg(test)]
#[path = "freesurface3/wetting/smoothing_tests.rs"]
mod wetting_smoothing_tests;
use transport::{MassLocation3, MassTransport3};

/// Free-surface mass/geometry semantics, independent of the D3Q19 core.
/// Version 2 replaces the legacy global conversion pool with neighbor-local
/// transfers. This intentionally changes evolving fill, pressure and pour bits;
/// the core collision/streaming surface and its goldens are unchanged.
/// Version 3 initializes ingress and newly wet cells in the full Guo source
/// frame, interpolating physical velocity across unequal neighbor densities.
/// Version 4 reconstructs gas links in that same physical source frame.
/// Version 5 removes absolute density/mass floors from volume fractions and
/// conservation readback, preserving geometry at every admitted density scale.
/// Streamed density must stay positive even when surface tension is zero.
/// Version 6 makes capacity-bounded physical momentum conversion the default
/// for every constructor, including ordinary and pressure-driven stepping.
/// Explicit `LegacyGlobal` replay retains its historical conversion and gas
/// reconstruction arithmetic.
/// Version 7 extends imposed planar-angle ghosts through raw-fill smoothing,
/// preventing artificial curvature at an affine contact interface. Neutral
/// and unassigned walls retain their original averaging arithmetic.
/// Version 8 shares raw-volume height-graph selection between Laplace pressure
/// and local surface traction, independent of empty interior gas allocation.
/// Wall/contact-angle fallback arithmetic is unchanged.
pub const FREE_SURFACE3_BIT_SEMANTICS_VERSION: u32 = 8;

/// Conversion semantics for new simulations versus historical trajectory replay.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ConversionRedistribution3 {
    /// Historical mass-only transfers to surviving neighboring interfaces.
    /// This explicit replay policy does not preserve conversion momentum.
    Local,
    /// Bound each local route by actual mass/capacity and carry its physical
    /// momentum. Refuse unlocated carry or unsupported geometry; report signed
    /// numerical kinetic change without turning it into heat. The default for
    /// ordinary and pressure-driven native stepping.
    #[default]
    ConservativeLocal,
    /// Reproduce version-1 global pooling, including its nonlocal mass and heat
    /// mixing between disconnected drops. Intended only for historical replay.
    LegacyGlobal,
    /// Preserve mass and both momenta separately on each actual connected
    /// conversion route set. A least-change rotation corrects cell relocation;
    /// unresolved spin, Mach excess or population readback errors refuse.
    /// Numerical kinetic change is reported, never converted to physical heat.
    /// The remap changes mass first moments: this is not a Galilean-invariant
    /// geometric projection or a claim about the complete VOF timestep.
    ConservativeLocalAngular,
}

impl ConversionRedistribution3 {
    fn preserves_momentum(self) -> bool {
        matches!(self, Self::ConservativeLocal | Self::ConservativeLocalAngular)
    }
}

/// D3Q19 lattice speed of sound squared.
const CS2_3: f64 = 1.0 / 3.0;

/// Cells per tile (4×4×4).
const TILE_CELLS: usize = TILE * TILE * TILE;

/// Conversion hysteresis band, identical to the 2-D crate's `EPS`.
const EPS: f64 = 1e-3;

/// Per-cell free-surface classification (walls are NOT a cell state here:
/// inactive tiles and out-of-domain space are wall by sparse convention).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Cell3 {
    /// Fully wetted; mass is `Σf` implicitly.
    Fluid,
    /// Partially filled; mass tracked explicitly.
    Interface,
    /// Empty; carries no mass and its populations are never read.
    Gas,
}

/// Contact-line model for the wall ghost of the fill field — the 2-D
/// crate's `ContactModel`, re-declared here so the sparse layer does not
/// depend on the dense 2-D module.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ContactModel3 {
    /// Wall mirrors the querying cell's fill (≈ 90° contact angle).
    Neutral,
    /// Wall reads as fully wet (spreading).
    Wetting,
}

/// One planar domain wall carrying an imposed equilibrium contact angle.
/// Internal solid tiles and the other five domain walls retain their existing
/// neutral ghost; this does not infer normals for a staircase substrate.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PlanarWall3 {
    /// Minimum x face, inward wall normal +x.
    XMin,
    /// Maximum x face, inward wall normal -x.
    XMax,
    /// Minimum y face, inward wall normal +y.
    YMin,
    /// Maximum y face, inward wall normal -y.
    YMax,
    /// Minimum z face, inward wall normal +z.
    ZMin,
    /// Maximum z face, inward wall normal -z.
    ZMax,
}

impl PlanarWall3 {
    fn axis(self) -> usize {
        match self {
            Self::XMin | Self::XMax => 0,
            Self::YMin | Self::YMax => 1,
            Self::ZMin | Self::ZMax => 2,
        }
    }

    fn upper(self) -> bool {
        matches!(self, Self::XMax | Self::YMax | Self::ZMax)
    }
}

#[derive(Debug, Clone, Copy)]
struct PlanarContactAngle3 {
    wall: PlanarWall3,
    angle_radians: f64,
    cotangent: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct PlanarPiston3 {
    wall: PlanarWall3,
    depth_cells: usize,
}

/// Cumulative conversion ledger (port of the 2-D `ConversionStats`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ConversionStats3 {
    /// Interface → fluid events.
    pub to_fluid: u64,
    /// Interface → gas events.
    pub to_gas: u64,
    /// Gas → interface events (closure repair).
    pub gas_to_interface: u64,
    /// Fluid → interface events (closure repair).
    pub fluid_to_interface: u64,
    /// Tiles activated because fluid advanced into them.
    pub tiles_activated: u64,
}

/// Typed refusal from free-surface construction or a step.
#[derive(Debug, Clone, PartialEq)]
pub enum FreeSurfaceError3 {
    /// The underlying sparse grid refused.
    Grid(SparseError3),
    /// The shared per-cell collision kernel refused at a wet cell.
    Collision {
        /// Morton key of the refusing tile.
        tile_key: u64,
        /// Lane (0..64) of the refusing cell.
        lane: usize,
        /// The underlying refusal.
        source: CollisionError3,
    },
    /// Construction found no fluid cell (an all-gas free surface is a
    /// degenerate fixture, refused rather than silently simulated).
    NoFluid,
    /// The imposed angle or its finite-difference ghost slope is inadmissible.
    InvalidContactAngle,
    /// Initial liquid state cannot be represented without changing its mass
    /// or physical velocity. No candidate is published on this refusal.
    InvalidInitialState {
        /// Offending cell, if the refusal concerns one supplied cell.
        coordinates: Option<[usize; 3]>,
        /// Failed admission condition.
        reason: &'static str,
    },
    /// An imposed gas pressure or its combined capillary reconstruction is
    /// outside the declared weak-compressibility domain.
    InvalidGasPressure {
        /// Liquid interface cell, if the refusal concerns a sampled pressure.
        coordinates: Option<[usize; 3]>,
        /// Failed pressure admission condition.
        reason: &'static str,
    },
    /// Prescribed wall motion or its accepted fluid endpoint is unsupported.
    InvalidWallMotion {
        /// Offending cell for a local geometry, population or velocity refusal.
        coordinates: Option<[usize; 3]>,
        /// Failed physical or numerical admission condition.
        reason: &'static str,
    },
    /// A bounded companion transport could not retain the native mass routes.
    Transport(&'static str),
    /// Cancellation was observed before physical state publication.
    Cancelled,
}

impl core::fmt::Display for FreeSurfaceError3 {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            FreeSurfaceError3::Grid(err) => write!(f, "sparse grid refused: {err}"),
            FreeSurfaceError3::Collision {
                tile_key,
                lane,
                source,
            } => write!(
                f,
                "free-surface collision refused at tile key {tile_key:#x} lane {lane}: {source}"
            ),
            FreeSurfaceError3::NoFluid => f.write_str("free-surface fixture contains no fluid"),
            FreeSurfaceError3::InvalidContactAngle => f.write_str(
                "contact angle must lie in (0, pi) radians with a representable wall slope",
            ),
            FreeSurfaceError3::InvalidInitialState {
                coordinates,
                reason,
            } => {
                write!(
                    f,
                    "free-surface initial state at {coordinates:?} refused: {reason}"
                )
            }
            FreeSurfaceError3::InvalidGasPressure {
                coordinates,
                reason,
            } => write!(f, "free-surface gas pressure at {coordinates:?} refused: {reason}"),
            FreeSurfaceError3::InvalidWallMotion { coordinates, reason } => {
                write!(f, "free-surface wall motion at {coordinates:?} refused: {reason}")
            }
            FreeSurfaceError3::Transport(reason) => {
                write!(f, "free-surface companion transport refused: {reason}")
            }
            FreeSurfaceError3::Cancelled => {
                f.write_str("free-surface step cancelled before publication")
            }
        }
    }
}

impl std::error::Error for FreeSurfaceError3 {}

impl From<SparseError3> for FreeSurfaceError3 {
    fn from(err: SparseError3) -> Self {
        FreeSurfaceError3::Grid(err)
    }
}

/// Per-tile free-surface state, keyed by Morton key (slot-reshuffle proof).
#[derive(Clone)]
struct FsTile {
    cells: [Cell3; TILE_CELLS],
    mass: [f64; TILE_CELLS],
}

impl FsTile {
    fn all_gas() -> FsTile {
        FsTile {
            cells: [Cell3::Gas; TILE_CELLS],
            mass: [0.0; TILE_CELLS],
        }
    }
}

/// Wet-cell state from the native sparse populations and tracked fill.
///
/// Velocity includes the same Guo half-force correction used by collision.
/// Density and velocity are numerical lattice quantities, not a gas EOS.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FreeSurfaceSample3 {
    /// Fluid or interface; gas cells have no liquid sample.
    pub cell: Cell3,
    /// Native tracked liquid fill fraction.
    pub fill_fraction: f64,
    /// Sum of the wet cell's populations (reference density one).
    pub density: f64,
    /// Lattice velocity including half the actual retained Guo force density.
    pub velocity: [f64; 3],
}

/// 3-D free surface over a sparse active-tile D3Q19 grid.
#[derive(Clone)]
pub struct FreeSurface3 {
    grid: SparseGrid3,
    tiles: BTreeMap<u64, FsTile>,
    /// Permanently solid tiles (tank walls, fixtures): advance-driven
    /// activation refuses to open these — they are wall FOREVER, unlike
    /// plain inactive tiles which are merely not-yet-reached gas.
    solid: std::collections::BTreeSet<u64>,
    /// Surface tension coefficient (0 = off), 2-D port.
    sigma: f64,
    /// Source-evolved coefficients on the current wet cells. The original
    /// scalar path remains unchanged when all coefficients equal `sigma`.
    local_sigma: Option<BTreeMap<(u64, usize), f64>>,
    /// Source-owned independent trace rates, complete for every accepted wet
    /// cell. A missing rate never falls back to the reference collision.
    local_bulk_relaxation: Option<BTreeMap<(u64, usize), f64>>,
    redistribution: ConversionRedistribution3,
    contact: ContactModel3,
    planar_contact: Option<PlanarContactAngle3>,
    planar_contact_field: Option<wetting::PlanarContactField3>,
    /// Optional integer-cell piston occupying a complete slab from one domain face.
    planar_piston: Option<PlanarPiston3>,
    /// Accepted geometry/resolution publication count. Fluid-only steps do not change it.
    geometry_epoch: u64,
    /// In Local mode, unresolved mass with no adjacent interface recipient.
    /// It remains in the ledger; no location is available to redistribute it.
    carry: f64,
    conversions: ConversionStats3,
    /// Accepted conversion-only account for the explicitly conservative mode.
    conversion_momentum: Option<ConversionMomentumReport3>,
    /// Worst single-step relative ledger violation observed so far —
    /// the bead demands this be logged, not assumed.
    worst_step_violation: f64,
    /// Smoothed fill field, refreshed at the top of each step.
    fill_smooth: BTreeMap<u64, [f64; TILE_CELLS]>,
    /// Accepted force frame of each wet population. Independent held fields
    /// omit a uniform reference frame; acceleration keeps a complete history.
    local_force: Option<BTreeMap<(u64, usize), [f64; 3]>>,
    /// Uniform or affine acceleration in fixed grid coordinates. Its complete
    /// accepted F=rho*a(x) history remains in local_force; None preserves held forces.
    body_acceleration: Option<BodyAccelerationField3>,
    /// Material-owned uniform gravity, retained when a complete coupled force
    /// temporarily owns the Guo frame. Independent acceleration clears it.
    material_gravity: Option<[f64; 3]>,
    /// Only the non-gravitational part of the material field is held.
    split_material_gravity: bool,
}

impl core::fmt::Debug for FreeSurface3 {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("FreeSurface3")
            .field("active_tiles", &self.tiles.len())
            .field("sigma", &self.sigma)
            .field("redistribution", &self.redistribution)
            .field("contact", &self.contact)
            .field("planar_contact", &self.planar_contact)
            .field("planar_piston", &self.planar_piston)
            .field("geometry_epoch", &self.geometry_epoch)
            .field("body_acceleration", &self.body_acceleration)
            .field("material_gravity", &self.material_gravity)
            .field("split_material_gravity", &self.split_material_gravity)
            .field("carry", &self.carry)
            .field("conversions", &self.conversions)
            .field("worst_step_violation", &self.worst_step_violation)
            .finish_non_exhaustive()
    }
}

/// Local (x, y, z) of a lane, inverse of the sparse layer's lane packing.
fn lane_coords(lane: usize) -> (usize, usize, usize) {
    (lane % TILE, (lane / TILE) % TILE, lane / (TILE * TILE))
}

fn lane_of(lx: usize, ly: usize, lz: usize) -> usize {
    (lz * TILE + ly) * TILE + lx
}

impl FreeSurface3 {
    /// Bound shared by the height-function and fallback curvature estimates.
    /// This numerical clamp is not an assertion about physical interface shape.
    pub const CURVATURE_LIMIT: f64 = 1.0;

    /// Sample a wet cell by global coordinates, using the native population
    /// moments and Guo force convention. Gas, wall and out-of-domain return None.
    /// This is a read-only diagnostic; it cannot change the solver trajectory.
    #[must_use]
    pub fn sample_at(&self, x: usize, y: usize, z: usize) -> Option<FreeSurfaceSample3> {
        if self.planar_piston_contains([x as i64, y as i64, z as i64]) {
            return None;
        }
        let (slot, lane) = self.grid.resolve_source(
            i64::try_from(x).ok()?,
            i64::try_from(y).ok()?,
            i64::try_from(z).ok()?,
        )?;
        let key = self.grid.active_keys()[slot];
        let cell = self.tiles.get(&key)?.cells[lane];
        if cell == Cell3::Gas {
            return None;
        }
        let (density, raw_velocity) = self.grid.cell_macros(slot, lane);
        let force = self.force_at_lane(key, lane);
        Some(FreeSurfaceSample3 {
            cell,
            fill_fraction: self.fill(key, lane),
            density,
            velocity: core::array::from_fn(|axis| raw_velocity[axis] + 0.5 * force[axis] / density),
        })
    }

    /// Build a free surface over an `nx × ny × nz` domain: `fluid`
    /// classifies each global cell; tiles containing fluid plus their
    /// in-domain neighbor margin are activated (the margin holds the gas
    /// the interface will advance into); everything else stays inactive
    /// (wall). Interface cells are inserted between fluid and gas exactly
    /// as in 2-D (fluid cell with ≥1 gas neighbor), masses initialized
    /// (fluid `Σf`, interface `Σf/2`), and fluid/gas closure is asserted.
    ///
    /// # Errors
    /// [`FreeSurfaceError3::Grid`] for inadmissible dims,
    /// [`FreeSurfaceError3::NoFluid`] for an all-gas fixture.
    ///
    /// # Panics
    /// If interface insertion fails to separate fluid from gas
    /// (impossible by construction).
    pub fn new(
        nx: usize,
        ny: usize,
        nz: usize,
        tau: f64,
        gravity: [f64; 3],
        sigma: f64,
        contact: ContactModel3,
        fluid: impl Fn(usize, usize, usize) -> bool,
    ) -> Result<FreeSurface3, FreeSurfaceError3> {
        Self::with_solid_tiles(nx, ny, nz, tau, gravity, sigma, contact, &[], fluid)
    }

    /// [`FreeSurface3::new`] with permanently solid tiles (tank walls and
    /// fixtures at tile granularity): solid tiles are never activated —
    /// not at construction, not by fluid advance — so they behave as
    /// walls for streaming, exchange, and the fill-field ghost alike.
    ///
    /// # Errors
    /// As [`FreeSurface3::new`]; also refuses nonfinite/negative tension or a
    /// coefficient that can make the clamped capillary boundary density
    /// nonpositive or exceed [`crate::EXPLICIT_CAPILLARY_LATTICE_LIMIT`] via
    /// [`FreeSurfaceError3::InvalidInitialState`].
    ///
    /// # Panics
    /// If interface insertion fails to separate fluid from gas, or if a
    /// fluid cell is declared inside a solid tile (contradictory fixture).
    #[allow(clippy::too_many_arguments)]
    pub fn with_solid_tiles(
        nx: usize,
        ny: usize,
        nz: usize,
        tau: f64,
        gravity: [f64; 3],
        sigma: f64,
        contact: ContactModel3,
        solid_tiles: &[(u32, u32, u32)],
        fluid: impl Fn(usize, usize, usize) -> bool,
    ) -> Result<FreeSurface3, FreeSurfaceError3> {
        if !sigma.is_finite() || sigma < 0.0 || sigma * Self::CURVATURE_LIMIT / CS2_3 >= 1.0 {
            return Err(FreeSurfaceError3::InvalidInitialState {
                coordinates: None,
                reason: "capillary boundary density can be nonpositive",
            });
        }
        if !crate::admit_explicit_capillary_coefficient(sigma) {
            return Err(FreeSurfaceError3::InvalidInitialState {
                coordinates: None,
                reason: "surface tension exceeds conservative explicit capillary-wave bound",
            });
        }
        let mut grid = SparseGrid3::new(nx, ny, nz, tau, gravity)?;
        let solid: std::collections::BTreeSet<u64> = solid_tiles
            .iter()
            .map(|&(tx, ty, tz)| morton3(tx, ty, tz))
            .collect();
        let (ntx, nty, ntz) = grid.tile_dims();

        // Fluid tiles + in-domain neighbor margin.
        let mut fluid_tiles: Vec<(u32, u32, u32)> = Vec::new();
        for tz in 0..ntz {
            for ty in 0..nty {
                for tx in 0..ntx {
                    let has_fluid = (0..TILE_CELLS).any(|lane| {
                        let (lx, ly, lz) = lane_coords(lane);
                        fluid(tx * TILE + lx, ty * TILE + ly, tz * TILE + lz)
                    });
                    if has_fluid {
                        #[allow(clippy::cast_possible_truncation)]
                        let coords = (tx as u32, ty as u32, tz as u32);
                        assert!(
                            !solid.contains(&morton3(coords.0, coords.1, coords.2)),
                            "fixture declares fluid inside solid tile {coords:?}"
                        );
                        fluid_tiles.push(coords);
                    }
                }
            }
        }
        if fluid_tiles.is_empty() {
            return Err(FreeSurfaceError3::NoFluid);
        }
        let mut active: Vec<(u32, u32, u32)> = Vec::new();
        for &(tx, ty, tz) in &fluid_tiles {
            for dz in -1i64..=1 {
                for dy in -1i64..=1 {
                    for dx in -1i64..=1 {
                        let (ax, ay, az) =
                            (i64::from(tx) + dx, i64::from(ty) + dy, i64::from(tz) + dz);
                        if ax >= 0
                            && ay >= 0
                            && az >= 0
                            && (ax as usize) < ntx
                            && (ay as usize) < nty
                            && (az as usize) < ntz
                        {
                            #[allow(clippy::cast_possible_truncation)]
                            let coords = (ax as u32, ay as u32, az as u32);
                            if !solid.contains(&morton3(coords.0, coords.1, coords.2)) {
                                active.push(coords);
                            }
                        }
                    }
                }
            }
        }
        active.sort_unstable();
        active.dedup();
        grid.activate_tiles(&active)?;

        // Classify lanes; populations are already at rest equilibrium.
        let mut tiles: BTreeMap<u64, FsTile> = BTreeMap::new();
        for &key in grid.active_keys() {
            let (tx, ty, tz) = demorton3(key);
            let mut tile = FsTile::all_gas();
            for lane in 0..TILE_CELLS {
                let (lx, ly, lz) = lane_coords(lane);
                if fluid(
                    tx as usize * TILE + lx,
                    ty as usize * TILE + ly,
                    tz as usize * TILE + lz,
                ) {
                    tile.cells[lane] = Cell3::Fluid;
                }
            }
            tiles.insert(key, tile);
        }

        let mut fs = FreeSurface3 {
            grid,
            tiles,
            solid,
            sigma,
            local_sigma: None,
            local_bulk_relaxation: None,
            redistribution: ConversionRedistribution3::default(),
            contact,
            planar_contact: None,
            planar_contact_field: None,
            planar_piston: None,
            geometry_epoch: 0,
            carry: 0.0,
            conversions: ConversionStats3::default(),
            conversion_momentum: None,
            worst_step_violation: 0.0,
            fill_smooth: BTreeMap::new(),
            local_force: None,
            body_acceleration: None,
            material_gravity: None,
            split_material_gravity: false,
        };

        // Interface insertion: any fluid cell with a gas neighbor.
        let mut promote: Vec<(u64, usize)> = Vec::new();
        for (&key, tile) in &fs.tiles {
            for lane in 0..TILE_CELLS {
                if tile.cells[lane] != Cell3::Fluid {
                    continue;
                }
                for q in 1..Q3 {
                    if matches!(
                        fs.neighbor_state(key, lane, q),
                        Neighbor::Active(_, _, Cell3::Gas)
                    ) {
                        promote.push((key, lane));
                        break;
                    }
                }
            }
        }
        for &(key, lane) in &promote {
            fs.tiles.get_mut(&key).expect("promoted key active").cells[lane] = Cell3::Interface;
        }

        // Mass init: fluid = Σf, interface = Σf/2.
        for &key in &fs.tiles.keys().copied().collect::<Vec<_>>() {
            let slot = fs.grid.slot_of(key).expect("active");
            let tile = fs.tiles.get_mut(&key).expect("active");
            for lane in 0..TILE_CELLS {
                let rho: f64 = fs.grid.populations(slot, lane).iter().sum();
                tile.mass[lane] = match tile.cells[lane] {
                    Cell3::Fluid => rho,
                    Cell3::Interface => 0.5 * rho,
                    Cell3::Gas => 0.0,
                };
            }
        }
        fs.assert_closure();
        Ok(fs)
    }

    /// Number of accepted geometry or grid-resolution publications. Fluid-only steps leave
    /// this unchanged, so a solid owner can reject stale geometry observations.
    #[must_use]
    pub const fn geometry_epoch(&self) -> u64 {
        self.geometry_epoch
    }

    fn planar_piston_contains(&self, position: [i64; 3]) -> bool {
        let Some(piston) = self.planar_piston else {
            return false;
        };
        if position.into_iter().any(|v| v < 0) {
            return false;
        }
        let dims = self.grid.tile_dims();
        let extents = [dims.0 * TILE, dims.1 * TILE, dims.2 * TILE];
        let axis = piston.wall.axis();
        let coordinate = position[axis] as usize;
        if coordinate >= extents[axis] {
            return false;
        }
        if piston.wall.upper() {
            coordinate >= extents[axis] - piston.depth_cells
        } else {
            coordinate < piston.depth_cells
        }
    }

    fn assert_closure(&self) {
        for (&key, tile) in &self.tiles {
            for lane in 0..TILE_CELLS {
                if tile.cells[lane] != Cell3::Fluid {
                    continue;
                }
                for q in 1..Q3 {
                    assert!(
                        !matches!(
                            self.neighbor_state(key, lane, q),
                            Neighbor::Active(_, _, Cell3::Gas)
                        ),
                        "closure violated: fluid touches gas at key {key:#x} lane {lane}"
                    );
                }
            }
        }
    }

    /// Fill fraction (fluid 1, gas 0, interface `m/ρ` clamped) — 2-D port.
    /// Uses the actual admitted density, without a unit-dependent lower floor.
    #[must_use]
    pub fn fill(&self, key: u64, lane: usize) -> f64 {
        let tile = &self.tiles[&key];
        match tile.cells[lane] {
            Cell3::Fluid => 1.0,
            Cell3::Interface => {
                let slot = self.grid.slot_of(key).expect("active");
                let rho: f64 = self.grid.populations(slot, lane).iter().sum();
                (tile.mass[lane] / rho).clamp(0.0, 1.0)
            }
            Cell3::Gas => 0.0,
        }
    }

    /// The strict ledger: `Σ_fluid Σf + Σ_interface m + carry` — 2-D port.
    #[must_use]
    pub fn ledger_mass(&self) -> f64 {
        let mut total = self.carry;
        for (&key, tile) in &self.tiles {
            let slot = self.grid.slot_of(key).expect("active");
            for lane in 0..TILE_CELLS {
                match tile.cells[lane] {
                    Cell3::Fluid => {
                        total += self.grid.populations(slot, lane).iter().sum::<f64>();
                    }
                    Cell3::Interface => total += tile.mass[lane],
                    Cell3::Gas => {}
                }
            }
        }
        total
    }

    /// Ledger mass restricted to cells whose GLOBAL coordinates satisfy
    /// `region` (fluid Σf + interface m; the global carry is NOT included
    /// — read it via [`FreeSurface3::carry`] when partitioning the full
    /// ledger, since redistribution mass belongs to no one region).
    #[must_use]
    pub fn region_mass(&self, region: impl Fn(usize, usize, usize) -> bool) -> f64 {
        let mut total = 0.0;
        for (&key, tile) in &self.tiles {
            let slot = self.grid.slot_of(key).expect("active");
            let (tx, ty, tz) = demorton3(key);
            for lane in 0..TILE_CELLS {
                let (lx, ly, lz) = lane_coords(lane);
                if !region(
                    tx as usize * TILE + lx,
                    ty as usize * TILE + ly,
                    tz as usize * TILE + lz,
                ) {
                    continue;
                }
                match tile.cells[lane] {
                    Cell3::Fluid => {
                        total += self.grid.populations(slot, lane).iter().sum::<f64>();
                    }
                    Cell3::Interface => total += tile.mass[lane],
                    Cell3::Gas => {}
                }
            }
        }
        total
    }

    /// The conversion-conservation carry (global, unregioned). Orphan mass or
    /// debt stays here in Local mode, without redistribution along unknown routes.
    #[must_use]
    pub fn carry(&self) -> f64 {
        self.carry
    }

    /// Select conversion semantics explicitly. Constructors use
    /// [`ConversionRedistribution3::ConservativeLocal`].
    /// The legacy choice exists to replay previously frozen version-1 results;
    /// it does not provide spatially local drop or thermal transport.
    /// ConservativeLocal additionally transports physical conversion momentum,
    /// bounds actual receiving inventories, and refuses unlocated carry. Its
    /// numerical kinetic change is available through conversion_momentum_report.
    /// ConservativeLocalAngular also closes cell-centre angular momentum on
    /// each actual connected route set, refusing unresolved rotational motion.
    #[must_use]
    pub fn with_conversion_redistribution(mut self, model: ConversionRedistribution3) -> Self {
        self.redistribution = model;
        self.conversion_momentum = None;
        self
    }

    /// Most recent accepted conservative conversion account in lattice units.
    /// It excludes the momentum/energy evolution of collision and streaming.
    #[must_use]
    pub const fn conversion_momentum_report(&self) -> Option<&ConversionMomentumReport3> {
        self.conversion_momentum.as_ref()
    }

    /// Cumulative conversion statistics.
    #[must_use]
    pub fn conversions(&self) -> ConversionStats3 {
        self.conversions
    }

    /// Worst single-step relative ledger violation observed so far.
    #[must_use]
    pub fn worst_step_violation(&self) -> f64 {
        self.worst_step_violation
    }

    /// Cell state at (key, lane).
    #[must_use]
    pub fn cell(&self, key: u64, lane: usize) -> Cell3 {
        self.tiles[&key].cells[lane]
    }

    /// The wrapped sparse grid (read-only view).
    #[must_use]
    pub fn grid(&self) -> &SparseGrid3 {
        &self.grid
    }

    /// Fixed complete domain dimensions, including inactive gas and solid cells.
    /// Coupled native trials can bound plane scans and possible later tile
    /// activation before cloning population state.
    #[must_use]
    pub fn domain_cells(&self) -> [usize; 3] {
        let (nx, ny, nz) = self.grid.tile_dims();
        [nx * TILE, ny * TILE, nz * TILE]
    }

    /// The authoritative native molecular collision law. Local material/SGS
    /// relaxation does not replace this reference law.
    #[must_use]
    pub fn collision_model(&self) -> super::CollisionModel3 {
        self.grid.collision().0
    }

    /// Select TRT with an authored positive even/odd relaxation product,
    /// retaining the exact current molecular shear relaxation, populations and
    /// source frame. Local viscosity changes then preserve this product.
    /// This is not a wall-error guarantee for arbitrary forcing or geometry.
    /// Invalid or unrepresentable parameters refuse before changing the law.
    pub fn set_trt_magic(&mut self, magic: f64) -> Result<(), CollisionError3> {
        let tau = match self.collision_model() {
            super::CollisionModel3::Bgk { tau } | super::CollisionModel3::Trt { tau, .. } => tau,
            super::CollisionModel3::CentralMoment { second_order_rate, .. }
            | super::CollisionModel3::CentralMomentBulk { shear_rate: second_order_rate, .. }
            | super::CollisionModel3::ReducedCumulant { second_order_rate, .. } => {
                1.0 / second_order_rate
            }
        };
        self.grid
            .set_collision_model(super::CollisionModel3::Trt { tau, magic })?;
        self.local_bulk_relaxation = None;
        Ok(())
    }

    /// Select independent volumetric relaxation while retaining the current
    /// molecular shear relaxation, populations, force frame and liquid mass.
    /// The bulk coefficient is `zeta/rho = (2/9)(1/bulk_rate - 1/2)` in lattice
    /// units. Local material shear updates preserve both authored rates.
    /// This changes the trace constitutive response without advancing time;
    /// it does not initialize a different velocity gradient or pressure field.
    /// Invalid rates refuse before changing the accepted collision law.
    pub fn set_central_moment_bulk(
        &mut self,
        bulk_rate: f64,
        higher_order_rate: f64,
    ) -> Result<(), CollisionError3> {
        let shear_rate = match self.collision_model() {
            super::CollisionModel3::Bgk { tau } | super::CollisionModel3::Trt { tau, .. } => 1.0 / tau,
            super::CollisionModel3::CentralMoment { second_order_rate, .. }
            | super::CollisionModel3::ReducedCumulant { second_order_rate, .. } => second_order_rate,
            super::CollisionModel3::CentralMomentBulk { shear_rate, .. } => shear_rate,
        };
        self.grid.set_collision_model(super::CollisionModel3::CentralMomentBulk {
            shear_rate,
            bulk_rate,
            higher_order_rate,
        })?;
        self.local_bulk_relaxation = None;
        Ok(())
    }

    /// Impose a homogeneous equilibrium angle through the liquid at one planar
    /// domain face. Other walls use the neutral closure. The angle is not a
    /// dynamic contact-line law or a claim of calibrated sessile-drop accuracy.
    /// Exactly pi/2 preserves the existing neutral trajectory bit for bit.
    ///
    /// # Errors
    /// Refuses invalid angles before changing the boundary condition.
    pub fn set_planar_contact_angle(
        &mut self,
        wall: PlanarWall3,
        angle_radians: f64,
    ) -> Result<(), FreeSurfaceError3> {
        if !angle_radians.is_finite()
            || angle_radians <= 0.0
            || angle_radians >= core::f64::consts::PI
        {
            return Err(FreeSurfaceError3::InvalidContactAngle);
        }
        let cotangent = if angle_radians == core::f64::consts::FRAC_PI_2 {
            0.0
        } else {
            let (sin, cos) = fs_math::det::sin_cos(angle_radians);
            cos / sin
        };
        let stencil_bound = 4.0 * cotangent;
        if !stencil_bound.is_finite() || !(stencil_bound * stencil_bound).is_finite() {
            return Err(FreeSurfaceError3::InvalidContactAngle);
        }
        self.planar_contact = Some(PlanarContactAngle3 {
            wall,
            angle_radians,
            cotangent,
        });
        self.planar_contact_field = None;
        self.contact = ContactModel3::Neutral;
        Ok(())
    }

    /// The explicitly assigned domain wall and equilibrium angle [rad].
    #[must_use]
    pub fn planar_contact_angle(&self) -> Option<(PlanarWall3, f64)> {
        self.planar_contact.map(|c| (c.wall, c.angle_radians))
    }

    /// Highest global z coordinate carrying fluid or interface — the 3-D
    /// front-position probe for Martin-Moyce style fixtures reads an axis
    /// extreme; callers pick the axis by fixture orientation.
    #[must_use]
    pub fn wet_extent(&self) -> Option<(i64, i64, i64)> {
        let mut extent: Option<(i64, i64, i64)> = None;
        for (&key, tile) in &self.tiles {
            let (tx, ty, tz) = demorton3(key);
            for lane in 0..TILE_CELLS {
                if matches!(tile.cells[lane], Cell3::Fluid | Cell3::Interface) {
                    let (lx, ly, lz) = lane_coords(lane);
                    let g = (
                        i64::from(tx) * TILE as i64 + lx as i64,
                        i64::from(ty) * TILE as i64 + ly as i64,
                        i64::from(tz) * TILE as i64 + lz as i64,
                    );
                    extent = Some(match extent {
                        None => g,
                        Some((mx, my, mz)) => (mx.max(g.0), my.max(g.1), mz.max(g.2)),
                    });
                }
            }
        }
        extent
    }

    /// Surge-front x position: the maximum global x among fluid/interface
    /// cells with `z < z_below` — the 3-D analog of the 2-D battery's
    /// bottom-row `surge_front` probe (restricting to the bottom slab
    /// keeps splashes out of the front measurement).
    #[must_use]
    pub fn surge_front_x(&self, z_below: usize) -> Option<i64> {
        let mut front: Option<i64> = None;
        for (&key, tile) in &self.tiles {
            let (tx, ty, tz) = demorton3(key);
            let _ = ty;
            for lane in 0..TILE_CELLS {
                if matches!(tile.cells[lane], Cell3::Fluid | Cell3::Interface) {
                    let (lx, _ly, lz) = lane_coords(lane);
                    let gz = tz as usize * TILE + lz;
                    if gz < z_below {
                        let gx = i64::from(tx) * TILE as i64 + lx as i64;
                        front = Some(front.map_or(gx, |f| f.max(gx)));
                    }
                }
            }
        }
        front
    }

    /// Neighbor of (key, lane) in direction `q` (see [`Neighbor`]).
    fn neighbor_state(&self, key: u64, lane: usize, q: usize) -> Neighbor {
        let (tx, ty, tz) = demorton3(key);
        let (lx, ly, lz) = lane_coords(lane);
        let gx = i64::from(tx) * TILE as i64 + lx as i64 + i64::from(E3[q].0);
        let gy = i64::from(ty) * TILE as i64 + ly as i64 + i64::from(E3[q].1);
        let gz = i64::from(tz) * TILE as i64 + lz as i64 + i64::from(E3[q].2);
        if self.planar_piston_contains([gx, gy, gz]) {
            return Neighbor::Wall;
        }
        match self.grid.resolve_source(gx, gy, gz) {
            None => Neighbor::Wall,
            Some((slot, nb_lane)) => {
                let nb_key = self.grid.active_keys()[slot];
                Neighbor::Active(nb_key, nb_lane, self.tiles[&nb_key].cells[nb_lane])
            }
        }
    }

    /// Global coordinates of the tile+lane cell.
    fn global_of(key: u64, lane: usize) -> (i64, i64, i64) {
        let (tx, ty, tz) = demorton3(key);
        let (lx, ly, lz) = lane_coords(lane);
        (
            i64::from(tx) * TILE as i64 + lx as i64,
            i64::from(ty) * TILE as i64 + ly as i64,
            i64::from(tz) * TILE as i64 + lz as i64,
        )
    }

    /// Smoothed-fill value with the wall ghost per contact model (2-D
    /// `phi_at` port): `from` is the querying cell.
    fn phi_or_ghost(&self, gx: i64, gy: i64, gz: i64, from: (u64, usize)) -> f64 {
        if self.planar_piston_contains([gx, gy, gz]) {
            return self
                .planar_angle_ghost([gx, gy, gz])
                .unwrap_or_else(|| match self.contact {
                    ContactModel3::Neutral => self.fill_smooth[&from.0][from.1],
                    ContactModel3::Wetting => 1.0,
                });
        }
        match self.grid.resolve_source(gx, gy, gz) {
            None => self
                .planar_angle_ghost([gx, gy, gz])
                .unwrap_or_else(|| match self.contact {
                    ContactModel3::Neutral => self.fill_smooth[&from.0][from.1],
                    ContactModel3::Wetting => 1.0,
                }),
            Some((slot, lane)) => {
                let key = self.grid.active_keys()[slot];
                self.fill_smooth[&key][lane]
            }
        }
    }

    // Geometric equilibrium closure: with n_w pointing from wall into fluid,
    // outward liquid normal n = -grad(phi)/|grad(phi)| must satisfy
    // n.n_w = cos(theta). Thus d(phi)/d(n_w) = -|grad_t(phi)| cot(theta).
    // Extend the fill into the wall without clipping its derivative.
    // The same closure acts on raw fractions before smoothing and on the
    // smoothed geometry during curvature reconstruction. Omitting raw wall
    // samples first bends an affine interface at the prescribed angle.
    // Tracked liquid mass is never edited here.
    fn planar_angle_ghost(&self, position: [i64; 3]) -> Option<f64> {
        self.planar_angle_ghost_in(position, &self.fill_smooth)
    }

    fn planar_angle_ghost_in(
        &self,
        mut position: [i64; 3],
        fill: &BTreeMap<u64, [f64; TILE_CELLS]>,
    ) -> Option<f64> {
        let dims = self.grid.tile_dims();
        let extents = [dims.0 * TILE, dims.1 * TILE, dims.2 * TILE];
        let sample = |p: [i64; 3]| -> Option<f64> {
            let (slot, lane) = self.grid.resolve_source(p[0], p[1], p[2])?;
            Some(fill[&self.grid.active_keys()[slot]][lane])
        };
        let neutral_axis = self.planar_neutral_transverse_axis();
        let mut reflected = false;
        if let Some(axis) = neutral_axis {
            let extent = extents[axis] as i64;
            // Even reflection across the physical wall at a cell face gives
            // zero normal derivative. Apply it before looking up the sourced
            // angle, so diagonal corner ghosts retain the same original claim.
            if position[axis] < 0 {
                position[axis] = position[axis].checked_neg()?.checked_sub(1)?;
                reflected = true;
            } else if position[axis] >= extent {
                position[axis] = (2 * extent - 1).checked_sub(position[axis])?;
                reflected = true;
            }
            if !(0..extent).contains(&position[axis]) {
                return None;
            }
        }
        let Some(contact) = self.planar_contact_at(position) else {
            return if reflected { sample(position) } else { None };
        };
        if contact.cotangent == 0.0 && neutral_axis.is_none() {
            return None;
        }
        let axis = contact.wall.axis();
        let edge = if contact.wall.upper() {
            extents[axis] as i64 - 1
        } else {
            0
        };
        let distance = if contact.wall.upper() {
            position[axis] - edge
        } else {
            -position[axis]
        };
        if distance <= 0 {
            return if reflected { sample(position) } else { None };
        }
        let mut base = position;
        base[axis] = edge;
        let value = sample(base)?;
        let mut tangent_squared = 0.0;
        for tangent in 0..3 {
            if tangent == axis {
                continue;
            }
            if neutral_axis == Some(tangent)
                && (base[tangent] == 0 || base[tangent] + 1 == extents[tangent] as i64)
            {
                // The corner normal satisfies BOTH wall conditions. A
                // one-sided tangent estimate here would contradict the
                // independent neutral wall and the height-graph patch metric.
                continue;
            }
            let mut plus = base;
            let mut minus = base;
            plus[tangent] += 1;
            minus[tangent] -= 1;
            let derivative = match (sample(plus), sample(minus)) {
                (Some(p), Some(m)) => (p - m) / 2.0,
                (Some(p), None) => p - value,
                (None, Some(m)) => value - m,
                (None, None) => 0.0,
            };
            tangent_squared += derivative * derivative;
        }
        Some(value + distance as f64 * tangent_squared.sqrt() * contact.cotangent)
    }

    /// Refresh the smoothed fill field, including imposed planar-angle ghosts.
    /// Return the same immutable raw fractions for pre-collision mass exchange.
    /// Other walls retain their original non-wall averaging convention.
    fn refresh_fill(
        &mut self,
        gate: &CancelGate,
    ) -> Result<BTreeMap<u64, [f64; TILE_CELLS]>, FreeSurfaceError3> {
        let mut raw: BTreeMap<u64, [f64; TILE_CELLS]> = BTreeMap::new();
        for &key in self.tiles.keys() {
            check_cancel(gate)?;
            raw.insert(key, core::array::from_fn(|lane| self.fill(key, lane)));
        }
        let mut smooth = BTreeMap::new();
        let has_planar_contact = self.planar_contact.is_some() || self.planar_contact_field.is_some();
        for &key in self.tiles.keys() {
            check_cancel(gate)?;
            let mut vals = [0.0; TILE_CELLS];
            for (lane, out) in vals.iter_mut().enumerate() {
                let mut acc = raw[&key][lane];
                let mut count = 1.0;
                for q in 1..Q3 {
                    match self.neighbor_state(key, lane, q) {
                        Neighbor::Active(nb_key, nb_lane, _) => {
                            acc += raw[&nb_key][nb_lane];
                            count += 1.0;
                        }
                        Neighbor::Wall if has_planar_contact => {
                            let (x, y, z) = Self::global_of(key, lane);
                            let position = [
                                x + i64::from(E3[q].0),
                                y + i64::from(E3[q].1),
                                z + i64::from(E3[q].2),
                            ];
                            if let Some(value) = self.planar_angle_ghost_in(position, &raw) {
                                acc += value;
                                count += 1.0;
                            }
                        }
                        Neighbor::Wall => {}
                    }
                }
                *out = acc / count;
            }
            smooth.insert(key, vals);
        }
        self.fill_smooth = smooth;
        Ok(raw)
    }

    /// Capillary reference density before any imposed external gas load:
    /// `1 + σκ/cs²` (2-D port; σ = 0 short-circuits to exactly 1).
    fn reference_density(&self, key: u64, lane: usize) -> f64 {
        let sigma = self
            .local_sigma
            .as_ref()
            .map_or(self.sigma, |field| field[&(key, lane)]);
        if sigma == 0.0 {
            return 1.0;
        }
        let kappa = self.curvature(key, lane);
        sigma.mul_add(kappa / CS2_3, 1.0)
    }

    /// Sum of principal curvatures from raw VOF height functions where a
    /// complete single-interface stencil exists. Walls and underresolved
    /// geometry retain `div(n̂)`, `n̂ = −∇φ/|∇φ|` of the smoothed fill,
    /// so the contact-angle ghost remains the boundary-condition owner.
    fn curvature(&self, key: u64, lane: usize) -> f64 {
        let (cx, cy, cz) = Self::global_of(key, lane);
        let phi = |dx: i64, dy: i64, dz: i64| -> f64 {
            self.phi_or_ghost(cx + dx, cy + dy, cz + dz, (key, lane))
        };
        // Preserve the original ghost's two-cell support. The height stencil
        // includes its diagonal samples but spans only one transverse cell.
        let wall_free = (0..3).all(|axis| {
            [-2, 2].into_iter().all(|distance| {
                let mut p = [cx, cy, cz];
                p[axis] += distance;
                self.local_geometric_fill(p).is_some()
            })
        });
        if wall_free {
            // Pressure and tangential traction must select the same raw-volume
            // graph, including alternate axes and sparse interior gas support.
            // Otherwise a force-frame rebind can change the pressure geometry
            // even though the tracked interface has not moved.
            if let Some(geometry) = self.local_height_geometry([cx, cy, cz]) {
                return geometry
                    .curvature
                    .clamp(-Self::CURVATURE_LIMIT, Self::CURVATURE_LIMIT);
            }
        }
        let nhat = |dx: i64, dy: i64, dz: i64| -> [f64; 3] {
            let gx = (phi(dx + 1, dy, dz) - phi(dx - 1, dy, dz)) / 2.0;
            let gy = (phi(dx, dy + 1, dz) - phi(dx, dy - 1, dz)) / 2.0;
            let gz = (phi(dx, dy, dz + 1) - phi(dx, dy, dz - 1)) / 2.0;
            let m = (gx * gx + gy * gy + gz * gz).sqrt().max(1e-9);
            [-gx / m, -gy / m, -gz / m]
        };
        let div = (nhat(1, 0, 0)[0] - nhat(-1, 0, 0)[0]) / 2.0
            + (nhat(0, 1, 0)[1] - nhat(0, -1, 0)[1]) / 2.0
            + (nhat(0, 0, 1)[2] - nhat(0, 0, -1)[2]) / 2.0;
        div.clamp(-Self::CURVATURE_LIMIT, Self::CURVATURE_LIMIT)
    }

    /// One free-surface step (2-D `step` port): refresh fill, collide wet
    /// cells, pairwise-antisymmetric mass exchange + pull-streaming with
    /// gas reconstruction, commit, conversion cascade with conservative
    /// redistribution. Tracks the per-step ledger violation.
    ///
    /// # Errors
    /// [`FreeSurfaceError3::Collision`] fail-closed on the first refusing
    /// wet cell in canonical order (state unchanged in that case).
    /// Nonpositive/nonfinite streamed density or an unresolved capillary wave
    /// returns [`FreeSurfaceError3::Transport`] before physical-state publication.
    pub fn step(&mut self) -> Result<(), FreeSurfaceError3> {
        self.step_with_gate(&CancelGate::new_clock_free())
    }

    /// The same step with cancellation polls between active tiles and before
    /// publication. Cancellation preserves populations, tracked mass and all
    /// conversion counters. Once publication begins its conversion cascade
    /// finishes; a later cancellation request is observed by the next step.
    /// The default conservative momentum mode, its angular variant and explicit
    /// body acceleration evaluate the entire step on a private candidate; any
    /// later refusal also preserves populations, force history and the accepted
    /// receipt. Explicit historical mass-only policies retain their older
    /// post-publication conversion semantics.
    pub fn step_with_gate(&mut self, gate: &CancelGate) -> Result<(), FreeSurfaceError3> {
        if self.redistribution.preserves_momentum()
            || self.body_acceleration.is_some()
            || self.split_material_gravity
        {
            check_cancel(gate)?;
            let mut candidate = self.clone();
            candidate.step_inner(gate, None, None, None)?;
            check_cancel(gate)?;
            *self = candidate;
            return Ok(());
        }
        self.step_inner(gate, None, None, None)
    }

    fn step_inner(
        &mut self,
        gate: &CancelGate,
        transport: Option<&mut MassTransport3>,
        local_tau: Option<&BTreeMap<(u64, usize), f64>>,
        gas_pressure: Option<&pressure::GasPressure3<'_>>,
    ) -> Result<(), FreeSurfaceError3> {
        self.step_inner_with_wall(gate, transport, local_tau, gas_pressure, None)
    }

    fn step_inner_with_wall(
        &mut self,
        gate: &CancelGate,
        transport: Option<&mut MassTransport3>,
        local_tau: Option<&BTreeMap<(u64, usize), f64>>,
        gas_pressure: Option<&pressure::GasPressure3<'_>>,
        moving_wall: Option<&mut motion::PlanarWallStep3>,
    ) -> Result<(), FreeSurfaceError3> {
        self.step_inner_with_boundaries(
            gate,
            transport,
            local_tau,
            gas_pressure,
            moving_wall.map(core::slice::from_mut),
            None,
        )
    }

    fn step_inner_with_boundaries(
        &mut self,
        gate: &CancelGate,
        mut transport: Option<&mut MassTransport3>,
        local_tau: Option<&BTreeMap<(u64, usize), f64>>,
        gas_pressure: Option<&pressure::GasPressure3<'_>>,
        mut moving_walls: Option<&mut [motion::PlanarWallStep3]>,
        mut solid_loads: Option<&mut solid_loads::SolidLoadStep3<'_>>,
    ) -> Result<(), FreeSurfaceError3> {
        check_cancel(gate)?;
        self.admit_body_acceleration_mode()?;
        if let Some(field) = &self.local_sigma {
            self.admit_surface_tensions(field, gate)?;
        }
        let ledger_before = self.ledger_mass();
        let fills = self.refresh_fill(gate)?;
        let (model, _) = self.grid.collision();

        // Collide wet lanes into a post map (canonical order). Gas lanes
        // keep their raw populations (never read back, kept defined).
        let keys: Vec<u64> = self.tiles.keys().copied().collect();
        let mut post: BTreeMap<u64, Vec<[f64; Q3]>> = BTreeMap::new();
        let collide = super::collision_kernel3();
        for &key in &keys {
            check_cancel(gate)?;
            let slot = self.grid.slot_of(key).expect("active");
            let mut tile_post = vec![[0.0; Q3]; TILE_CELLS];
            for (lane, out) in tile_post.iter_mut().enumerate() {
                let populations = self.grid.populations(slot, lane);
                *out = match self.tiles[&key].cells[lane] {
                    Cell3::Gas => populations,
                    Cell3::Fluid | Cell3::Interface => {
                        let cell_model = match local_tau {
                            None => model,
                            Some(values) => {
                                let tau = *values.get(&(key, lane)).ok_or(
                                    FreeSurfaceError3::Transport(
                                        "missing source viscosity at a wet cell",
                                    ),
                                )?;
                                D3q19::with_shear_relaxation(model, tau).map_err(|source| {
                                    FreeSurfaceError3::Collision {
                                        tile_key: key,
                                        lane,
                                        source,
                                    }
                                })?
                            },
                        };
                        let cell_model = self.collision_with_bulk(key, lane, cell_model)?;
                        collide(populations, cell_model, self.force_at_lane(key, lane)).map_err(
                            |source| FreeSurfaceError3::Collision {
                                tile_key: key,
                                lane,
                                source,
                            },
                        )?
                    }
                };
            }
            post.insert(key, tile_post);
        }

        // Exchange + stream (canonical order), committing per wet lane.
        let mut new_populations: Vec<(u64, usize, [f64; Q3])> = Vec::new();
        let mut mass_delta: Vec<(u64, usize, f64)> = Vec::new();
        for &key in &keys {
            check_cancel(gate)?;
            let slot = self.grid.slot_of(key).expect("active");
            for lane in 0..TILE_CELLS {
                let flag = self.tiles[&key].cells[lane];
                if flag == Cell3::Gas {
                    continue;
                }
                // The optional companion records these SAME pair exchanges.
                // Fluid Σf tracks its mass through streaming, not another update.
                if flag == Cell3::Interface || transport.is_some() {
                    let mut dm = 0.0f64;
                    for q in 1..Q3 {
                        if let Neighbor::Active(nb_key, nb_lane, nb_cell) =
                            self.neighbor_state(key, lane, q)
                        {
                            let w = match (flag, nb_cell) {
                                (_, Cell3::Gas) => 0.0,
                                (Cell3::Interface, Cell3::Interface) => {
                                    f64::midpoint(fills[&key][lane], fills[&nb_key][nb_lane])
                                }
                                _ => 1.0,
                            };
                            if w > 0.0 {
                                let incoming =
                                    w * (post[&nb_key][nb_lane][OPP3[q]] - post[&key][lane][q]);
                                dm += incoming;
                                if (key, lane) < (nb_key, nb_lane)
                                    && let Some(trace) = transport.as_deref_mut()
                                {
                                    trace.exchange(
                                        MassLocation3::Cell(nb_key, nb_lane),
                                        MassLocation3::Cell(key, lane),
                                        incoming,
                                    )?;
                                }
                            }
                        }
                    }
                    if flag == Cell3::Interface {
                        mass_delta.push((key, lane, dm));
                    }
                }
                // Pull-stream with gas reconstruction (2-D port).
                let populations = self.grid.populations(slot, lane);
                let rho_pre: f64 = populations.iter().sum();
                let sigma = self.local_sigma.as_ref()
                    .map_or(self.sigma, |field| field[&(key, lane)]);
                if !crate::admit_explicit_capillary_density(sigma, rho_pre) {
                    return Err(FreeSurfaceError3::Transport(
                        "surface tension exceeds conservative explicit capillary-wave bound at current density",
                    ));
                }
                let mut u_pre = [
                    populations
                        .iter()
                        .enumerate()
                        .map(|(q, f)| f * f64::from(E3[q].0))
                        .sum::<f64>()
                        / rho_pre,
                    populations
                        .iter()
                        .enumerate()
                        .map(|(q, f)| f * f64::from(E3[q].1))
                        .sum::<f64>()
                        / rho_pre,
                    populations
                        .iter()
                        .enumerate()
                        .map(|(q, f)| f * f64::from(E3[q].2))
                        .sum::<f64>()
                        / rho_pre,
                ];
                let local_force = self.force_at_lane(key, lane);
                let base_force = self.grid.collision().1;
                let perturbation = core::array::from_fn(|d| local_force[d] - base_force[d]);
                let physical_velocity =
                    core::array::from_fn(|d| u_pre[d] + 0.5 * local_force[d] / rho_pre);
                let endpoint_acceleration = self.stream_acceleration(key, lane)?;
                let (pressure_force, correct_pressure_source) = if self.split_material_gravity {
                    u_pre = physical_velocity;
                    let held = self.held_material_force(rho_pre, local_force)?;
                    (held, held != [0.0; 3])
                } else if self.redistribution == ConversionRedistribution3::LegacyGlobal {
                    if self.local_force.is_some() {
                        for axis in 0..3 {
                            u_pre[axis] += 0.5 * perturbation[axis] / rho_pre;
                        }
                    }
                    (perturbation, self.local_force.is_some())
                } else {
                    // Pressure is a physical even moment. Stored Guo
                    // populations carry -S/2, so their reconstructed pair
                    // must sum to feq_i(rho_b,u) + feq_opp(rho_b,u)
                    // - (S_i(u,F) + S_opp(u,F))/2. Using raw momentum/rho
                    // in feq instead adds a force-squared pressure/stress;
                    // correcting only a local perturbation makes the
                    // result depend on the arbitrary reference-force split.
                    u_pre = physical_velocity;
                    (
                        local_force,
                        endpoint_acceleration.is_none() && local_force != [0.0; 3],
                    )
                };
                let mut new_f = [0.0f64; Q3];
                // Density-aware pressure uses the endpoint force rho_next*a.
                // Its even source is linear in that unknown density; retain
                // only the actual missing gas links for one scalar closure.
                let mut body_pressure_source: Option<[f64; Q3]> = None;
                // One geometry and boundary velocity serve every missing gas
                // population. Interior cells never compute capillary curvature.
                let mut gas_equilibrium = pressure::GasEquilibrium3::default();
                let (cx, cy, cz) = Self::global_of(key, lane);
                for (q, out) in new_f.iter_mut().enumerate() {
                    // Pull source lies opposite the direction of travel.
                    let sx = cx - i64::from(E3[q].0);
                    let sy = cy - i64::from(E3[q].1);
                    let sz = cz - i64::from(E3[q].2);
                    *out = if self.planar_piston_contains([sx, sy, sz]) {
                        // Covered piston cells remain wall geometry even when
                        // their sparse tile stays active for later retreat.
                        post[&key][lane][OPP3[q]]
                    } else {
                        match self.grid.resolve_source(sx, sy, sz) {
                        None => {
                            let outgoing = post[&key][lane][OPP3[q]];
                            let mut incoming = outgoing;
                            if let Some(walls) = moving_walls.as_deref_mut() {
                                // The pair owner admits opposite planes, so at
                                // most ONE original reflection owns this link.
                                // A single wall retains its original arithmetic.
                                for wall in walls {
                                    incoming = wall.reflect([sx, sy, sz], q, rho_pre, incoming)?;
                                }
                            }
                            if let Some(loads) = solid_loads.as_deref_mut() {
                                loads.record([cx, cy, cz], [sx, sy, sz], q, incoming, outgoing)?;
                            }
                            incoming
                        },
                        Some((src_slot, src_lane)) => {
                            let src_key = self.grid.active_keys()[src_slot];
                            match self.tiles[&src_key].cells[src_lane] {
                                Cell3::Gas => {
                                    let eq = gas_equilibrium.at_link(
                                        || self.reference_density(key, lane),
                                        u_pre,
                                        gas_pressure,
                                        GasPressureLink3 {
                                            liquid_cell: [cx as usize, cy as usize, cz as usize],
                                            gas_cell: [sx, sy, sz],
                                            incoming_direction: q,
                                        },
                                    )?;
                                    let value = eq[q] + eq[OPP3[q]] - post[&key][lane][OPP3[q]];
                                    let even_source = |force| {
                                        0.5 * (forcing::source(q, physical_velocity, force)
                                            + forcing::source(OPP3[q], physical_velocity, force))
                                    };
                                    if let Some(acceleration) = endpoint_acceleration {
                                        body_pressure_source.get_or_insert([0.0; Q3])[q] =
                                            even_source(acceleration);
                                    }
                                    if correct_pressure_source {
                                        value - even_source(pressure_force)
                                    } else {
                                        value
                                    }
                                }
                                Cell3::Fluid | Cell3::Interface => post[&src_key][src_lane][q],
                            }
                        }
                    }
                    };
                }
                if let Some(coefficients) = body_pressure_source {
                    forcing::close_body_pressure(&mut new_f, coefficients)?;
                }
                // A newly dry interface still needs a positive carrier
                // density for fill and velocity, including without capillarity.
                if !crate::admit_explicit_capillary_density(sigma, new_f.iter().sum()) {
                    return Err(FreeSurfaceError3::Transport(
                        "nonpositive or nonfinite streamed density, or explicit capillary-wave bound exceeded",
                    ));
                }
                new_populations.push((key, lane, new_f));
            }
        }
        check_cancel(gate)?;
        for (key, lane, f) in new_populations {
            let slot = self.grid.slot_of(key).expect("active");
            if let Some(acceleration) = self.stream_acceleration(key, lane)? {
                if f.iter().any(|value| !value.is_finite() || *value <= 0.0) {
                    return Err(FreeSurfaceError3::Transport(
                        "body acceleration needs positive finite endpoint populations",
                    ));
                }
                // Natural density evolution changes the endpoint source. Do
                // NOT reframe f here: j_phys = sum(f e) + F_next/2 must retain
                // the physical half impulse from F_next-F_previous.
                let mut force = forcing::body_force(f.iter().sum(), acceleration)?;
                if self.split_material_gravity {
                    let rho_pre = self.grid.populations(slot, lane).iter().sum();
                    let held = self.held_material_force(rho_pre, self.force_at_lane(key, lane))?;
                    for d in 0..3 {
                        force[d] += held[d];
                    }
                    if !force.iter().all(|f| f.is_finite()) {
                        return Err(FreeSurfaceError3::Transport("material force overflow"));
                    }
                }
                *self
                    .local_force
                    .as_mut()
                    .expect("acceleration force history")
                    .get_mut(&(key, lane))
                    .expect("accepted wet force") = force;
            }
            self.grid.set_populations(slot, lane, f);
        }
        for (key, lane, dm) in mass_delta {
            self.tiles.get_mut(&key).expect("active").mass[lane] += dm;
        }

        self.apply_conversions(transport)?;
        self.admit_body_acceleration_state(gate)?;

        let ledger_after = self.ledger_mass();
        let violation = relative_mass_violation(ledger_before, ledger_after);
        if violation > self.worst_step_violation {
            self.worst_step_violation = violation;
        }
        self.grid.finish_sweep();
        Ok(())
    }

    /// Conversion cascade with conservative neighbor-local redistribution,
    /// activating inactive in-domain tiles when fluid advances into them.
    fn apply_conversions(
        &mut self,
        transport: Option<&mut MassTransport3>,
    ) -> Result<(), FreeSurfaceError3> {
        self.apply_conversions_with_tolerance(transport, EPS)
    }

    // Explicit mass-only replay retains its original hysteresis. Conservative
    // momentum conversion finishes signed bounds at zero tolerance, as does
    // resolved surface geometry on its private material candidate.
    fn apply_conversions_with_tolerance(
        &mut self,
        mut transport: Option<&mut MassTransport3>,
        tolerance: f64,
    ) -> Result<(), FreeSurfaceError3> {
        self.admit_body_acceleration_mode()?;
        let mut momentum = if self.redistribution.preserves_momentum() {
            Some(conversion_momentum::ConversionMomentum3::new(self)?)
        } else { None };
        // Capacity routing needs physical recipient inventories. Momentum
        // conversion finishes ALL signed over/undershoots in this same cascade.
        let tolerance = if momentum.is_some() { 0.0 } else { tolerance };
        let mut excess = Vec::new();
        let keys: Vec<u64> = self.tiles.keys().copied().collect();
        let mut to_fluid: Vec<(u64, usize)> = Vec::new();
        let mut to_gas: Vec<(u64, usize)> = Vec::new();
        for &key in &keys {
            let slot = self.grid.slot_of(key).expect("active");
            for lane in 0..TILE_CELLS {
                if self.tiles[&key].cells[lane] != Cell3::Interface {
                    continue;
                }
                let rho: f64 = self.grid.populations(slot, lane).iter().sum();
                let mass = self.tiles[&key].mass[lane];
                if let Some(momentum) = &mut momentum
                    && crate::freesurface::full_cell_roundoff::<Q3>(mass, rho)
                {
                    // Keep the interface and all its gas links. Account for
                    // the measured remainder at this source, with no route.
                    momentum.record_full_cell_roundoff(
                        self,
                        key,
                        lane,
                        mass - rho,
                        transport.as_deref_mut(),
                    )?;
                    self.tiles.get_mut(&key).expect("active").mass[lane] = rho;
                } else if mass > (1.0 + tolerance) * rho {
                    to_fluid.push((key, lane));
                } else if mass < -tolerance * rho {
                    to_gas.push((key, lane));
                }
            }
        }

        // Interface → fluid; gas neighbors become interface (activating
        // their tile first when fluid advances into inactive space).
        for &(key, lane) in &to_fluid {
            let slot = self.grid.slot_of(key).expect("active");
            let rho: f64 = self.grid.populations(slot, lane).iter().sum();
            if let Some(momentum) = &mut momentum {
                momentum.capture_source(self, key, lane, self.tiles[&key].mass[lane] - rho)?;
            }
            {
                let tile = self.tiles.get_mut(&key).expect("active");
                excess.push((key, lane, tile.mass[lane] - rho));
                tile.cells[lane] = Cell3::Fluid;
                tile.mass[lane] = rho;
            }
            self.conversions.to_fluid += 1;
            for q in 1..Q3 {
                let (cx, cy, cz) = Self::global_of(key, lane);
                let (gx, gy, gz) = (
                    cx + i64::from(E3[q].0),
                    cy + i64::from(E3[q].1),
                    cz + i64::from(E3[q].2),
                );
                self.ensure_active_for_advance(gx, gy, gz)?;
                if self.planar_piston_contains([gx, gy, gz]) {
                    continue;
                }
                let Some((nb_slot, nb_lane)) = self.grid.resolve_source(gx, gy, gz) else {
                    continue; // out of domain: wall
                };
                let nb_key = self.grid.active_keys()[nb_slot];
                if self.tiles[&nb_key].cells[nb_lane] != Cell3::Gas {
                    continue;
                }
                // Interpolate physical velocity, not raw momentum/rho: the
                // half-force correction differs across unequal densities even
                // with a uniform force. Reapply the new cell's source once.
                let mut rho_avg = 0.0;
                let mut u_avg = [0.0f64; 3];
                let mut force_avg = [0.0f64; 3];
                let mut cnt = 0.0;
                let base_force = self.grid.collision().1;
                let legacy = self.redistribution == ConversionRedistribution3::LegacyGlobal;
                for q2 in 1..Q3 {
                    if let Neighbor::Active(nn_key, nn_lane, nn_cell) =
                        self.neighbor_state(nb_key, nb_lane, q2)
                        && matches!(nn_cell, Cell3::Fluid | Cell3::Interface)
                    {
                        let nn_slot = self.grid.slot_of(nn_key).expect("active");
                        let f = self.grid.populations(nn_slot, nn_lane);
                        let r: f64 = f.iter().sum();
                        rho_avg += r;
                        for (q3, fq) in f.iter().enumerate() {
                            u_avg[0] += fq * f64::from(E3[q3].0) / r;
                            u_avg[1] += fq * f64::from(E3[q3].1) / r;
                            u_avg[2] += fq * f64::from(E3[q3].2) / r;
                        }
                        let force = self.force_at_lane(nn_key, nn_lane);
                        for axis in 0..3 {
                            let correction = if legacy {
                                force[axis] - base_force[axis]
                            } else {
                                force[axis]
                            };
                            u_avg[axis] += 0.5 * correction / r;
                            force_avg[axis] += force[axis];
                        }
                        cnt += 1.0;
                    }
                }
                if cnt > 0.0 {
                    rho_avg /= cnt;
                    u_avg = [u_avg[0] / cnt, u_avg[1] / cnt, u_avg[2] / cnt];
                } else {
                    rho_avg = 1.0;
                }
                let mut initial = equilibrium3(rho_avg, u_avg);
                let force = if let Some(acceleration) = self.acceleration_at_lane(nb_key, nb_lane)? {
                    // A birth is initialization, not an elapsed force update.
                    // Its own canonical density sets its half-source frame.
                    forcing::preserve_density(&mut initial, rho_avg)?;
                    forcing::body_force(rho_avg, acceleration)?
                } else if self.local_force.is_some() {
                    if cnt > 0.0 {
                        for axis in 0..3 {
                            force_avg[axis] /= cnt;
                        }
                    } else {
                        return Err(FreeSurfaceError3::Transport(
                            "new forced interface needs a wet source neighbor",
                        ));
                    }
                    force_avg
                } else {
                    self.grid.collision().1
                };
                if !legacy {
                    initial = forcing::reframe(initial, u_avg, [0.0; 3], force)?;
                } else if self.local_force.is_some() {
                    let physical = core::array::from_fn(|d| u_avg[d] + 0.5 * base_force[d] / rho_avg);
                    initial = forcing::reframe(initial, physical, base_force, force)?;
                }
                if let Some(forces) = &mut self.local_force {
                    forces.insert((nb_key, nb_lane), force);
                }
                let nb_slot = self.grid.slot_of(nb_key).expect("active");
                self.grid.set_populations(nb_slot, nb_lane, initial);
                let nb_tile = self.tiles.get_mut(&nb_key).expect("active");
                nb_tile.cells[nb_lane] = Cell3::Interface;
                nb_tile.mass[nb_lane] = 0.0;
                self.conversions.gas_to_interface += 1;
                // INVARIANT: every interface cell has a fully active
                // neighborhood. Without this, an interface reaching the
                // activation frontier is backed by artificial wall,
                // behaves like fluid-against-wall, never crosses the
                // to-fluid threshold, and the front pins at the frontier
                // forever (observed: extent stuck at the margin edge).
                self.ensure_interface_neighborhood(nb_key, nb_lane)?;
            }
        }

        // Interface → gas; fluid neighbors become interface (Σf IS their
        // mass — ledger unchanged), 2-D port.
        for &(key, lane) in &to_gas {
            if self.tiles[&key].cells[lane] != Cell3::Interface {
                continue; // re-flagged by the cascade
            }
            if let Some(momentum) = &mut momentum {
                momentum.capture_source(self, key, lane, self.tiles[&key].mass[lane])?;
            }
            {
                let tile = self.tiles.get_mut(&key).expect("active");
                excess.push((key, lane, tile.mass[lane]));
                tile.cells[lane] = Cell3::Gas;
                tile.mass[lane] = 0.0;
            }
            self.conversions.to_gas += 1;
            if let Some(forces) = &mut self.local_force {
                forces.remove(&(key, lane));
            }
            for q in 1..Q3 {
                if let Neighbor::Active(nb_key, nb_lane, Cell3::Fluid) =
                    self.neighbor_state(key, lane, q)
                {
                    let nb_slot = self.grid.slot_of(nb_key).expect("active");
                    let rho: f64 = self.grid.populations(nb_slot, nb_lane).iter().sum();
                    let nb_tile = self.tiles.get_mut(&nb_key).expect("active");
                    nb_tile.cells[nb_lane] = Cell3::Interface;
                    nb_tile.mass[nb_lane] = rho;
                    self.conversions.fluid_to_interface += 1;
                    self.ensure_interface_neighborhood(nb_key, nb_lane)?;
                }
            }
        }

        if let Some(mut momentum) = momentum {
            for (key, lane, amount) in excess {
                momentum.redistribute(self, key, lane, amount, transport.as_deref_mut())?;
            }
            self.conversion_momentum = Some(momentum.finish(self)?);
            return Ok(());
        }

        if self.redistribution == ConversionRedistribution3::LegacyGlobal {
            // Keep the historical operation tree only for explicit version-1
            // replay. Its global pooling is intentionally absent by default.
            let mut pool = std::mem::take(&mut self.carry);
            for (key, lane, amount) in excess {
                if let Some(trace) = transport.as_deref_mut() {
                    trace.exchange(MassLocation3::Cell(key, lane), MassLocation3::Carry, amount)?;
                }
                pool += amount;
            }
            let count = self
                .tiles
                .values()
                .map(|tile| {
                    tile.cells
                        .iter()
                        .filter(|&&cell| cell == Cell3::Interface)
                        .count()
                })
                .sum::<usize>();
            if count == 0 {
                self.carry = pool;
            } else {
                let share = pool / count as f64;
                for (&key, tile) in &mut self.tiles {
                    for lane in 0..TILE_CELLS {
                        if tile.cells[lane] == Cell3::Interface {
                            if let Some(trace) = transport.as_deref_mut() {
                                trace.exchange(
                                    MassLocation3::Carry,
                                    MassLocation3::Cell(key, lane),
                                    share,
                                )?;
                            }
                            tile.mass[lane] += share;
                        }
                    }
                }
            }
            return Ok(());
        }

        // Finish the complete flag cascade before finding local recipients.
        // Direct routes preserve each drop's mass AND extensive companions;
        // a shared zero-storage Carry node would spuriously mix their heat.
        // Fixed-size neighbor storage avoids a whole-domain redistribution pass.
        for (key, lane, amount) in excess {
            if amount == 0.0 {
                continue;
            }
            let mut recipients = [(0, 0); Q3 - 1];
            let mut count = 0;
            for q in 1..Q3 {
                if let Neighbor::Active(nb_key, nb_lane, Cell3::Interface) =
                    self.neighbor_state(key, lane, q)
                {
                    recipients[count] = (nb_key, nb_lane);
                    count += 1;
                }
            }
            if count == 0 {
                // A scalar carry has no position. Keep orphan excess/debt
                // explicitly unresolved rather than injecting it elsewhere.
                if let Some(trace) = transport.as_deref_mut() {
                    trace.exchange(MassLocation3::Cell(key, lane), MassLocation3::Carry, amount)?;
                }
                self.carry += amount;
                continue;
            }
            let share = amount / count as f64;
            let mut remaining = amount;
            for (j, &(nb_key, nb_lane)) in recipients[..count].iter().enumerate() {
                let transfer = if j + 1 == count { remaining } else { share };
                if let Some(trace) = transport.as_deref_mut() {
                    trace.exchange(
                        MassLocation3::Cell(key, lane),
                        MassLocation3::Cell(nb_key, nb_lane),
                        transfer,
                    )?;
                }
                self.tiles.get_mut(&nb_key).expect("active recipient").mass[nb_lane] += transfer;
                remaining -= transfer;
            }
        }
        Ok(())
    }

    /// Activate every inactive in-domain tile touching the 18-neighborhood
    /// of a newly created interface cell, upholding the invariant that an
    /// interface cell never sees artificial wall where gas should be.
    fn ensure_interface_neighborhood(
        &mut self,
        key: u64,
        lane: usize,
    ) -> Result<(), FreeSurfaceError3> {
        let (cx, cy, cz) = Self::global_of(key, lane);
        for q in 1..Q3 {
            self.ensure_active_for_advance(
                cx + i64::from(E3[q].0),
                cy + i64::from(E3[q].1),
                cz + i64::from(E3[q].2),
            )?;
        }
        Ok(())
    }

    /// Activate the tile containing an in-domain global cell if inactive —
    /// fluid is advancing into it (equilibrium-initialized, all lanes gas,
    /// zero tracked mass). Out-of-domain coordinates are ignored (wall).
    fn ensure_active_for_advance(
        &mut self,
        gx: i64,
        gy: i64,
        gz: i64,
    ) -> Result<(), FreeSurfaceError3> {
        if gx < 0 || gy < 0 || gz < 0 {
            return Ok(());
        }
        let (ntx, nty, ntz) = self.grid.tile_dims();
        let (tx, ty, tz) = (gx as usize / TILE, gy as usize / TILE, gz as usize / TILE);
        if tx >= ntx || ty >= nty || tz >= ntz {
            return Ok(());
        }
        #[allow(clippy::cast_possible_truncation)]
        let (tx, ty, tz) = (tx as u32, ty as u32, tz as u32);
        let key = morton3(tx, ty, tz);
        if self.tiles.contains_key(&key) || self.solid.contains(&key) {
            return Ok(());
        }
        self.grid.activate_tiles(&[(tx, ty, tz)])?;
        self.tiles.insert(key, FsTile::all_gas());
        self.conversions.tiles_activated += 1;
        Ok(())
    }

    /// Retire tiles whose lanes are ALL gas (memory maintenance; the
    /// free-surface ledger is unchanged because gas lanes carry no ledger
    /// mass — the sparse-layer mass returned by retirement is stale gas
    /// population data, deliberately dropped). Returns retired tile count.
    ///
    /// # Errors
    /// [`FreeSurfaceError3::Grid`] if retirement refuses (not expected for
    /// keys taken from the active set).
    pub fn retire_gas_tiles(&mut self) -> Result<usize, FreeSurfaceError3> {
        let mut retire: Vec<(u32, u32, u32)> = Vec::new();
        let mut retire_keys: Vec<u64> = Vec::new();
        for (&key, tile) in &self.tiles {
            if tile.cells.iter().all(|c| *c == Cell3::Gas) {
                let (tx, ty, tz) = demorton3(key);
                retire.push((tx, ty, tz));
                retire_keys.push(key);
            }
        }
        if retire.is_empty() {
            return Ok(0);
        }
        self.grid.deactivate_tiles(&retire)?;
        for key in retire_keys {
            self.tiles.remove(&key);
            self.fill_smooth.remove(&key);
        }
        Ok(retire.len())
    }
}

fn check_cancel(gate: &CancelGate) -> Result<(), FreeSurfaceError3> {
    if gate.is_requested() {
        Err(FreeSurfaceError3::Cancelled)
    } else {
        Ok(())
    }
}

// A relative conservation diagnostic has no absolute mass scale. An empty
// system stays exactly empty; creation from zero or nonfinite inventory cannot
// disappear behind a floor (or a NaN comparison in the worst-step reduction).
fn relative_mass_violation(before: f64, after: f64) -> f64 {
    if !before.is_finite() || !after.is_finite() {
        f64::INFINITY
    } else if before == after {
        0.0
    } else {
        ((after - before) / before).abs()
    }
}

/// Neighbor resolution outcome.
enum Neighbor {
    /// Out-of-domain or inactive-tile space: wall by sparse convention.
    Wall,
    /// A cell in an active tile.
    Active(u64, usize, Cell3),
}

#[cfg(test)]
mod capillary_boundary_tests {
    use super::*;

    fn with_cx<T>(run: impl FnOnce(&fs_exec::Cx<'_>) -> T) -> T {
        let gate = CancelGate::new_clock_free();
        let arenas = fs_alloc::ArenaPool::new(fs_alloc::ArenaConfig::default());
        arenas.scope(|arena| run(&fs_exec::Cx::new(
            &gate,
            arena,
            fs_exec::StreamKey { seed: 0xD3_0019, kernel_id: 0, tile: 0, iteration: 0 },
            fs_exec::Budget::INFINITE,
            fs_exec::ExecMode::Deterministic,
        )))
    }

    #[test]
    fn g3_fill_volume_and_curvature_ignore_density_normalization() {
        with_cx(|cx| {
            let make = |scale: f64| {
                let mut initial = Vec::new();
                for z in 0..12 {
                    for y in 0..12 {
                        for x in 0..12 {
                            let radius =
                                (x as f64 - 5.5).hypot(y as f64 - 5.5).hypot(z as f64 - 5.5);
                            let fill_fraction = (4.5 - radius).clamp(0.0, 1.0);
                            if fill_fraction > 0.0 {
                                initial.push(FreeSurfaceInitialCell3 {
                                    coordinates: [x, y, z],
                                    fill_fraction,
                                    density: scale * (0.75 + 0.125 * ((x + 2 * y + z) % 5) as f64),
                                    velocity: [0.02, -0.01, 0.03],
                                });
                            }
                        }
                    }
                }
                let mut surface = FreeSurface3::from_cells(
                    [12; 3],
                    0.8,
                    [0.0; 3],
                    0.0,
                    ContactModel3::Neutral,
                    &[],
                    &initial,
                    cx,
                )
                .unwrap();
                surface.refresh_fill(&CancelGate::new_clock_free()).unwrap();
                (surface, initial)
            };
            let (reference, reference_initial) = make(1.0);
            let expected_volume: f64 = reference_initial
                .iter()
                .map(|cell| cell.fill_fraction)
                .sum();
            // These are equivalent geometry/mass units, not a claim that an
            // unscaled reference-one gas pressure yields the same trajectory.
            for scale in [2.0_f64.powi(-60), 2.0_f64.powi(-40), 2.0_f64.powi(40)] {
                let (surface, initial) = make(scale);
                assert_eq!(surface.fill_smooth, reference.fill_smooth);
                let mut volume = 0.0;
                let mut curved = 0;
                for cell in initial {
                    let [x, y, z] = cell.coordinates;
                    let sample = surface.sample_at(x, y, z).unwrap();
                    let expected = reference.sample_at(x, y, z).unwrap();
                    assert_eq!(sample.fill_fraction, expected.fill_fraction);
                    assert!((sample.fill_fraction - cell.fill_fraction).abs() < 2e-15);
                    volume += sample.fill_fraction;
                    if sample.cell == Cell3::Interface {
                        let (slot, lane) = surface
                            .grid
                            .resolve_source(x as i64, y as i64, z as i64)
                            .unwrap();
                        let key = surface.grid.active_keys()[slot];
                        let curvature = surface.curvature(key, lane);
                        assert_eq!(curvature, reference.curvature(key, lane));
                        curved += usize::from(curvature.abs() > 0.01);
                    }
                }
                assert!((volume - expected_volume).abs() < 2e-12);
                assert_eq!(surface.ledger_mass() / scale, reference.ledger_mass());
                assert!(curved > 0);
            }
        });
    }

    #[test]
    fn g0_zero_density_wet_initial_cell_is_refused_without_a_floor() {
        with_cx(|cx| {
            let initial = [FreeSurfaceInitialCell3 {
                coordinates: [3; 3],
                fill_fraction: 0.5,
                density: 0.0,
                velocity: [0.0; 3],
            }];
            assert!(matches!(
                FreeSurface3::from_cells(
                    [8; 3],
                    0.8,
                    [0.0; 3],
                    0.0,
                    ContactModel3::Neutral,
                    &[],
                    &initial,
                    cx,
                ),
                Err(FreeSurfaceError3::InvalidInitialState { .. })
            ));
        });
    }

    #[test]
    fn g0_zero_tension_stream_refuses_nonpositive_density_before_publication() {
        with_cx(|cx| {
            let initial = [FreeSurfaceInitialCell3 {
                coordinates: [3; 3],
                fill_fraction: 0.5,
                density: 6.0,
                velocity: [0.0; 3],
            }];
            let mut surface = FreeSurface3::from_cells(
                [8; 3],
                0.8,
                [0.0; 3],
                0.0,
                ContactModel3::Neutral,
                &[],
                &initial,
                cx,
            )
            .unwrap();
            let before = surface.clone();
            // With every moving link facing gas at rho=1, this rest
            // equilibrium would reconstruct rho_next=(4-rho)/3 < 0.
            assert!(matches!(
                surface.step(),
                Err(FreeSurfaceError3::Transport(_))
            ));
            assert_eq!(surface.grid.active_keys(), before.grid.active_keys());
            for &key in surface.grid.active_keys() {
                let slot = surface.grid.slot_of(key).unwrap();
                let old_slot = before.grid.slot_of(key).unwrap();
                for lane in 0..TILE_CELLS {
                    assert_eq!(
                        surface.grid.populations(slot, lane),
                        before.grid.populations(old_slot, lane)
                    );
                }
                assert_eq!(surface.tiles[&key].cells, before.tiles[&key].cells);
                assert_eq!(surface.tiles[&key].mass, before.tiles[&key].mass);
            }
            assert_eq!(surface.carry, before.carry);
            assert_eq!(surface.ledger_mass(), before.ledger_mass());
            assert_eq!(surface.worst_step_violation(), 0.0);
            assert_eq!(surface.conversions.to_fluid, 0);
            assert_eq!(surface.conversions.gas_to_interface, 0);
        });
    }

    #[test]
    fn g0_dry_interface_retains_positive_carrier_density() {
        with_cx(|cx| {
            let initial = [FreeSurfaceInitialCell3 {
                coordinates: [3; 3],
                fill_fraction: 0.5,
                density: 1.0,
                velocity: [0.0; 3],
            }];
            let mut surface = FreeSurface3::from_cells(
                [8; 3],
                0.8,
                [0.0; 3],
                0.0,
                ContactModel3::Neutral,
                &[],
                &initial,
                cx,
            )
            .unwrap();
            let (slot, lane) = surface.grid.resolve_source(3, 3, 3).unwrap();
            let key = surface.grid.active_keys()[slot];
            surface.tiles.get_mut(&key).unwrap().mass[lane] = 0.0;
            assert_eq!(surface.fill(key, lane), 0.0);
            surface.step().unwrap();
            let sample = surface.sample_at(3, 3, 3).unwrap();
            assert_eq!(sample.cell, Cell3::Interface);
            assert_eq!(sample.fill_fraction, 0.0);
            assert_eq!(surface.ledger_mass(), 0.0);
            assert_eq!(surface.worst_step_violation(), 0.0);
            assert!(sample.density.is_finite() && sample.density > 0.0);
            assert!(sample.velocity.iter().all(|v| v.is_finite()));
        });
    }

    #[test]
    fn g0_relative_mass_violation_retains_small_inventories_and_empty_limit() {
        for mass in [2.0_f64.powi(-60), 2.0_f64.powi(-40), 1.0, 2.0_f64.powi(40)] {
            assert_eq!(relative_mass_violation(mass, mass * 1.125), 0.125);
            assert_eq!(relative_mass_violation(mass, mass * 0.875), 0.125);
            assert_eq!(relative_mass_violation(mass, 0.0), 1.0);
        }
        assert_eq!(relative_mass_violation(0.0, 0.0), 0.0);
        assert_eq!(relative_mass_violation(0.0, 1e-30), f64::INFINITY);
        assert_eq!(relative_mass_violation(f64::NAN, 0.0), f64::INFINITY);
        assert_eq!(
            relative_mass_violation(f64::INFINITY, f64::INFINITY),
            f64::INFINITY
        );
    }

    fn assert_physical_equilibrium(surface: &FreeSurface3, p: [usize; 3], velocity: [f64; 3]) {
        let actual = surface.sample_at(p[0], p[1], p[2]).unwrap();
        let force = surface.force_density_at(p[0], p[1], p[2]).unwrap();
        let (slot, lane) = surface.grid.resolve_source(p[0] as i64, p[1] as i64, p[2] as i64).unwrap();
        let populations = surface.grid.populations(slot, lane);
        for a in 0..3 {
            assert!((actual.velocity[a] - velocity[a]).abs() < 2e-14);
            for b in 0..3 {
                let raw = populations.iter().zip(E3).map(|(f, e)| {
                    let e = [f64::from(e.0), f64::from(e.1), f64::from(e.2)];
                    f * e[a] * e[b]
                }).sum::<f64>();
                let physical = raw + 0.5 * (actual.velocity[a] * force[b] + actual.velocity[b] * force[a]);
                let expected = actual.density
                    * (velocity[a] * velocity[b] + if a == b { CS2_3 } else { 0.0 });
                assert!((physical - expected).abs() < 2e-14 * actual.density,
                    "cell {p:?}, tensor ({a},{b}): {physical} != {expected}");
            }
        }
    }

    #[test]
    fn g1_ingress_has_no_force_squared_pressure_at_nonunit_density() {
        with_cx(|cx| {
            let velocity = [0.02, -0.01, 0.03];
            let initial: Vec<_> = [0.4, 0.7, 1.3, 2.5].into_iter().enumerate().map(|(i, density)| {
                FreeSurfaceInitialCell3 {
                    coordinates: [i + 1, 3, 3],
                    fill_fraction: if i % 2 == 0 { 1.0 } else { 0.35 },
                    density,
                    velocity,
                }
            }).collect();
            let surface = FreeSurface3::from_cells(
                [8; 3], 0.8, [0.008, -0.006, 0.004], 0.0,
                ContactModel3::Neutral, &[], &initial, cx,
            ).unwrap();
            let expected_mass = initial.iter().map(|s| s.density * s.fill_fraction).sum::<f64>();
            assert!((surface.ledger_mass() - expected_mass).abs() < 2e-14);
            for state in initial {
                assert_physical_equilibrium(&surface, state.coordinates, velocity);
                let actual = surface.sample_at(state.coordinates[0], 3, 3).unwrap();
                assert!((actual.density - state.density).abs() < 2e-14);
                assert!((actual.fill_fraction - state.fill_fraction).abs() < 2e-14);
            }
        });
    }

    #[test]
    fn g1_conversion_interpolates_physical_velocity_across_density_and_force_fields() {
        with_cx(|cx| {
            for local in [false, true] {
                let velocity = [0.02, -0.01, 0.03];
                let mut initial = Vec::new();
                for z in 2..5 {
                    for y in 2..5 {
                        for x in 2..5 {
                            initial.push(FreeSurfaceInitialCell3 {
                                coordinates: [x, y, z], fill_fraction: 1.0,
                                density: 0.7 + 0.1 * ((x + 2 * y + z) % 7) as f64,
                                velocity,
                            });
                        }
                    }
                }
                let mut surface = FreeSurface3::from_cells(
                    [8; 3], 0.8, [0.008, -0.006, 0.004], 0.0,
                    ContactModel3::Neutral, &[], &initial, cx,
                ).unwrap();
                if local {
                    let mut forces = BTreeMap::new();
                    for state in &initial {
                        let [x, y, z] = state.coordinates;
                        let (slot, lane) = surface.grid.resolve_source(x as i64, y as i64, z as i64).unwrap();
                        let key = surface.grid.active_keys()[slot];
                        forces.insert((key, lane), [0.002 * x as f64, -0.003 * y as f64, 0.001 * z as f64]);
                    }
                    surface.rebind_force_field(forces, &CancelGate::new_clock_free()).unwrap();
                }
                let (slot, lane) = surface.grid.resolve_source(4, 3, 3).unwrap();
                let key = surface.grid.active_keys()[slot];
                assert_eq!(surface.tiles[&key].cells[lane], Cell3::Interface);
                surface.tiles.get_mut(&key).unwrap().mass[lane] =
                    1.2 * surface.grid.populations(slot, lane).iter().sum::<f64>();
                let mass = surface.ledger_mass();
                surface.apply_conversions(None).unwrap();
                assert!((surface.ledger_mass() - mass).abs() < 2e-12);
                let mut created = 0;
                for (&key, tile) in &surface.tiles {
                    for (lane, &cell) in tile.cells.iter().enumerate() {
                        if cell == Cell3::Gas { continue; }
                        let (x, y, z) = FreeSurface3::global_of(key, lane);
                        let p = [x as usize, y as usize, z as usize];
                        if initial.iter().any(|s| s.coordinates == p) { continue; }
                        created += 1;
                        assert_physical_equilibrium(&surface, p, velocity);
                    }
                }
                assert!(created > 0);
            }
        });
    }

    #[test]
    fn g1_planar_hydrostatic_pressure_remains_at_rest_in_all_six_directions() {
        with_cx(|cx| {
            for axis in 0..3 {
                for sign in [-1.0, 1.0] {
                    let mut force = [0.0; 3];
                    force[axis] = sign * 0.001;
                    let mut initial = Vec::new();
                    for z in 0..8 {
                        for y in 0..8 {
                            for x in 0..8 {
                                let coordinates = [x, y, z];
                                if (sign > 0.0 && coordinates[axis] >= 4)
                                    || (sign < 0.0 && coordinates[axis] < 4)
                                {
                                    // The flat free surface is halfway between
                                    // the last wet node and first gas node.
                                    // grad(p) = F and p = cs² rho, with rho=1
                                    // at that plane. No density-dependent force.
                                    let offset = coordinates[axis] as f64 + 0.5 - 4.0;
                                    initial.push(FreeSurfaceInitialCell3 {
                                        coordinates,
                                        fill_fraction: 1.0,
                                        density: 1.0 + offset * force[axis] / CS2_3,
                                        velocity: [0.0; 3],
                                    });
                                }
                            }
                        }
                    }
                    let mut surface = FreeSurface3::from_cells(
                        [8; 3],
                        0.8,
                        force,
                        0.0,
                        ContactModel3::Neutral,
                        &[],
                        &initial,
                        cx,
                    )
                    .unwrap()
                    // The test was written (b42b4fbeb4, 2026-11-02) for the historical mass-only conversion. Since 7392daaba3
                    // (2026-11-04) the default is `ConservativeLocal`, on which this column does not stay at rest; pinned to
                    // `Local` the same test passes (measured on ts2 on 2026-11-11).
                    .with_conversion_redistribution(ConversionRedistribution3::Local);
                    let mass = surface.ledger_mass();
                    for _ in 0..64 {
                        surface.step().unwrap();
                    }
                    for state in &initial {
                        let [x, y, z] = state.coordinates;
                        let sample = surface.sample_at(x, y, z).unwrap();
                        assert!(
                            sample.velocity.iter().all(|u| u.abs() < 2e-12),
                            "axis={axis}, sign={sign}, cell={:?}: {:?}",
                            state.coordinates,
                            sample.velocity
                        );
                        assert!((sample.density - state.density).abs() < 2e-12);
                        assert!((sample.fill_fraction - 1.0).abs() < 2e-12);
                    }
                    assert!((surface.ledger_mass() - mass).abs() < 2e-12 * mass);
                }
            }
        });
    }

    #[test]
    fn g1_gas_links_use_physical_pressure_independent_of_reference_force_split() {
        with_cx(|cx| {
            let force = [0.002, -0.003, 0.001];
            let velocity = [0.02, -0.01, 0.015];
            let density = 1.015;
            let mut initial = Vec::new();
            for z in 0..4 {
                for y in 0..8 {
                    for x in 0..8 {
                        initial.push(FreeSurfaceInitialCell3 {
                            coordinates: [x, y, z],
                            fill_fraction: if z == 3 { 0.5 } else { 1.0 },
                            density,
                            velocity,
                        });
                    }
                }
            }
            let make = |reference| {
                FreeSurface3::from_cells(
                    [8; 3],
                    0.8,
                    reference,
                    0.0,
                    ContactModel3::Neutral,
                    &[],
                    &initial,
                    cx,
                )
                .unwrap()
            };
            let mut uniform = make(force);
            let mut local = make([0.0; 3]);
            let mut forces = BTreeMap::new();
            for state in &initial {
                let [x, y, z] = state.coordinates;
                let (slot, lane) = local
                    .grid
                    .resolve_source(x as i64, y as i64, z as i64)
                    .unwrap();
                forces.insert((local.grid.active_keys()[slot], lane), force);
            }
            let gate = CancelGate::new_clock_free();
            local.rebind_force_field(forces, &gate).unwrap();

            let (slot, lane) = uniform.grid.resolve_source(4, 4, 3).unwrap();
            let key = uniform.grid.active_keys()[slot];
            let u = uniform.sample_at(4, 4, 3).unwrap().velocity;
            let post = crate::d3q19::collision_kernel3()(
                uniform.grid.populations(slot, lane),
                uniform.grid.collision().0,
                force,
            )
            .unwrap();
            let pressure = (density - 1.0) * CS2_3;
            uniform
                .step_with_gas_pressure(&gate, 0.05, |_| Ok(pressure))
                .unwrap();
            local
                .step_with_gas_pressure(&gate, 0.05, |_| Ok(pressure))
                .unwrap();
            let current_slot = uniform.grid.slot_of(key).unwrap();
            let populations = uniform.grid.populations(current_slot, lane);
            let u2: f64 = u.iter().map(|value| value * value).sum();
            let uf: f64 = u.iter().zip(force).map(|(u, f)| u * f).sum();
            for q in 1..Q3 {
                if E3[q].2 != -1 {
                    continue;
                }
                let e = [E3[q].0, E3[q].1, E3[q].2].map(f64::from);
                let eu: f64 = e.iter().zip(u).map(|(e, u)| e * u).sum();
                let ef: f64 = e.iter().zip(force).map(|(e, f)| e * f).sum();
                // Independent even Guo moment: (S_i+S_opp)/2 =
                // w_i[-3 u.F + 9 (e_i.u)(e_i.F)]. Adding this
                // to the stored pair must recover physical equilibrium.
                let physical_pair = populations[q]
                    + post[OPP3[q]]
                    + super::super::W3[q] * (-3.0 * uf + 9.0 * eu * ef);
                let equilibrium_pair =
                    2.0 * super::super::W3[q] * density * (1.0 + 4.5 * eu * eu - 1.5 * u2);
                assert!((physical_pair - equilibrium_pair).abs() < 2e-15);
            }
            // The same physical force and state cannot depend on whether F
            // is the uniform reference or a held local perturbation from zero.
            for _ in 0..3 {
                for state in &initial {
                    let [x, y, z] = state.coordinates;
                    let (a_slot, a_lane) = uniform
                        .grid
                        .resolve_source(x as i64, y as i64, z as i64)
                        .unwrap();
                    let (b_slot, b_lane) = local
                        .grid
                        .resolve_source(x as i64, y as i64, z as i64)
                        .unwrap();
                    for (a, b) in uniform
                        .grid
                        .populations(a_slot, a_lane)
                        .iter()
                        .zip(local.grid.populations(b_slot, b_lane))
                    {
                        assert!((a - b).abs() < 2e-13);
                    }
                }
                uniform
                    .step_with_gas_pressure(&gate, 0.05, |_| Ok(pressure))
                    .unwrap();
                local
                    .step_with_gas_pressure(&gate, 0.05, |_| Ok(pressure))
                    .unwrap();
            }
        });
    }

    fn separated_drops() -> FreeSurface3 {
        FreeSurface3::new(
            24,
            12,
            12,
            0.8,
            [0.0; 3],
            0.002,
            ContactModel3::Neutral,
            |x, y, z| {
                (2..7).contains(&y)
                    && (2..7).contains(&z)
                    && ((2..7).contains(&x) || (17..22).contains(&x))
            },
        )
        .unwrap()
    }

    #[test]
    fn free_surface_counts_only_completed_sweeps() {
        let mut surface = separated_drops();
        assert_eq!(surface.grid().steps(), 0);
        surface.step().unwrap();
        let before = surface.grid().state_bits();
        let stopped = CancelGate::new_clock_free();
        stopped.request();
        assert!(matches!(
            surface.step_with_gate(&stopped),
            Err(FreeSurfaceError3::Cancelled)
        ));
        assert_eq!(surface.grid().steps(), 1);
        assert_eq!(surface.grid().state_bits(), before);
        surface.step().unwrap();
        assert_eq!(surface.grid().steps(), 2);
    }

    fn assert_route_balance(trace: &MassTransport3) {
        let mut balance = trace.before.clone();
        for route in &trace.routes {
            *balance.entry(route.from).or_default() -= route.mass;
            *balance.entry(route.to).or_default() += route.mass;
        }
        for (&key, &mass) in &trace.after {
            *balance.entry(key).or_default() -= mass;
        }
        for (key, residual) in balance {
            assert!(residual.abs() < 2e-14, "{key:?}: {residual}");
        }
    }

    #[test]
    fn g0_conversion_excess_and_debt_use_local_mass_routes() {
        for amount in [0.25, -0.25] {
            let mut sim = separated_drops();
            let (slot, lane) = sim.grid.resolve_source(6, 4, 4).unwrap();
            let key = sim.grid.active_keys()[slot];
            assert_eq!(sim.tiles[&key].cells[lane], Cell3::Interface);
            let rho = sim.grid.populations(slot, lane).iter().sum::<f64>();
            sim.tiles.get_mut(&key).unwrap().mass[lane] =
                if amount > 0.0 { rho + amount } else { amount };
            let before = sim.mass_snapshot();
            let mass = sim.ledger_mass();
            let distant: Vec<_> = before
                .keys()
                .filter_map(|&location| {
                    let p = FreeSurface3::transport_coordinates(location)?;
                    (p[0] >= 14).then_some((location, before[&location].to_bits()))
                })
                .collect();
            let mut trace = MassTransport3::new(before, 1000);
            sim.apply_conversions(Some(&mut trace)).unwrap();
            trace.after = sim.mass_snapshot();
            assert_route_balance(&trace);
            assert!((sim.ledger_mass() - mass).abs() < 1e-11);
            assert_eq!(sim.carry, 0.0);
            assert!(!trace.routes.is_empty());
            for route in &trace.routes {
                let from = FreeSurface3::transport_coordinates(route.from).unwrap();
                let to = FreeSurface3::transport_coordinates(route.to).unwrap();
                assert!(from[0] < 14 && to[0] < 14);
                assert!((0..3).all(|d| from[d].abs_diff(to[d]) <= 1));
                assert_eq!(
                    if amount > 0.0 { route.from } else { route.to },
                    MassLocation3::Cell(key, lane)
                );
            }
            for (location, bits) in distant {
                assert_eq!(trace.after[&location].to_bits(), bits);
            }
        }
    }

    #[test]
    fn g0_orphan_conversion_debt_stays_in_carry_without_remote_injection() {
        let mut sim =
            separated_drops().with_conversion_redistribution(ConversionRedistribution3::Local);
        let (slot, lane) = sim.grid.resolve_source(11, 4, 4).unwrap();
        let key = sim.grid.active_keys()[slot];
        sim.tiles.get_mut(&key).unwrap().cells[lane] = Cell3::Interface;
        sim.tiles.get_mut(&key).unwrap().mass[lane] = -0.25;
        let mut trace = MassTransport3::new(sim.mass_snapshot(), 1000);
        sim.apply_conversions(Some(&mut trace)).unwrap();
        trace.after = sim.mass_snapshot();
        assert_route_balance(&trace);
        assert_eq!(trace.routes.len(), 1);
        assert_eq!(trace.routes[0].from, MassLocation3::Carry);
        assert_eq!(trace.routes[0].to, MassLocation3::Cell(key, lane));
        assert_eq!(sim.carry, -0.25);
        let retained = trace.after;
        sim.apply_conversions(None).unwrap();
        assert_eq!(sim.mass_snapshot(), retained);
    }

    #[test]
    fn g0_scalar_capillarity_refuses_nonphysical_boundary_densities() {
        for sigma in [-0.01, f64::NAN, f64::INFINITY, CS2_3, 1.0] {
            assert!(matches!(
                FreeSurface3::new(
                    8,
                    8,
                    8,
                    0.8,
                    [0.0; 3],
                    sigma,
                    ContactModel3::Neutral,
                    |_, _, _| panic!("invalid sigma must refuse before geometry"),
                ),
                Err(FreeSurfaceError3::InvalidInitialState { .. })
            ));
        }
    }

    #[test]
    fn g0_capillary_wave_admission_is_stricter_than_positive_boundary_pressure() {
        let limit = crate::EXPLICIT_CAPILLARY_LATTICE_LIMIT;
        let excessive = 1.01 * limit;
        assert!(excessive * FreeSurface3::CURVATURE_LIMIT / CS2_3 < 1.0);
        assert!(matches!(
            FreeSurface3::new(8, 8, 8, 0.8, [0.0; 3], excessive,
                ContactModel3::Neutral, |_, _, _| panic!("refuse before geometry")),
            Err(FreeSurfaceError3::InvalidInitialState { reason, .. })
                if reason.contains("capillary-wave")
        ));
        let mut surface = FreeSurface3::new(8, 8, 8, 0.8, [0.0; 3], limit,
            ContactModel3::Neutral, |_, _, z| z < 4).unwrap();
        let mass = surface.ledger_mass();
        surface.step().unwrap();
        assert!((surface.ledger_mass() - mass).abs() < 1e-12);
    }

    #[test]
    fn g1_resolved_vof_cap_drives_native_laplace_pressure_and_inward_motion() {
        let radius = 16.0_f64;
        let sigma = 0.001;
        let mut surface = FreeSurface3::new(
            16,
            16,
            16,
            0.8,
            [0.0; 3],
            sigma,
            ContactModel3::Neutral,
            |_, _, _| true,
        )
        .unwrap();
        // Independent cell-volume quadrature of a resolved spherical cap.
        // The populations begin at zero pressure jump, so the first response
        // should accelerate inward; this is not a static-equilibrium claim.
        let node = 0.5 / 3.0_f64.sqrt();
        for (&key, tile) in &mut surface.tiles {
            for lane in 0..TILE_CELLS {
                let (x, y, z) = FreeSurface3::global_of(key, lane);
                let mut fill = 0.0;
                for du in [-node, node] {
                    for dv in [-node, node] {
                        let u = x as f64 - 8.0 + du;
                        let v = y as f64 - 8.0 + dv;
                        let height = 7.2 + (radius * radius - u * u - v * v).sqrt() - radius;
                        fill += 0.25 * (height - z as f64 + 0.5).clamp(0.0, 1.0);
                    }
                }
                tile.cells[lane] = if fill == 0.0 {
                    Cell3::Gas
                } else if fill == 1.0 {
                    Cell3::Fluid
                } else {
                    Cell3::Interface
                };
                tile.mass[lane] = fill;
            }
        }
        // Full cells bordering gas still need the original interface closure.
        let mut promote = Vec::new();
        for (&key, tile) in &surface.tiles {
            for lane in 0..TILE_CELLS {
                if tile.cells[lane] == Cell3::Fluid
                    && (1..Q3).any(|q| {
                        matches!(
                            surface.neighbor_state(key, lane, q),
                            Neighbor::Active(_, _, Cell3::Gas)
                        )
                    })
                {
                    promote.push((key, lane));
                }
            }
        }
        for (key, lane) in promote {
            surface.tiles.get_mut(&key).unwrap().cells[lane] = Cell3::Interface;
        }
        surface.refresh_fill(&CancelGate::new_clock_free()).unwrap();
        let (slot, lane) = surface.grid.resolve_source(8, 8, 7).unwrap();
        let key = surface.grid.active_keys()[slot];
        let pressure = (surface.reference_density(key, lane) - 1.0) * CS2_3;
        assert!((pressure / (2.0 * sigma / radius) - 1.0).abs() < 0.01);
        let mass = surface.ledger_mass();
        surface.step().unwrap();
        assert!((surface.ledger_mass() - mass).abs() < 1e-10);
        assert!(surface.sample_at(8, 8, 7).unwrap().velocity[2] < 0.0);
    }

    #[test]
    fn g1_planar_wall_ghost_has_the_prescribed_angle_and_zero_planar_curvature() {
        for wall in [
            PlanarWall3::XMin,
            PlanarWall3::XMax,
            PlanarWall3::YMin,
            PlanarWall3::YMax,
            PlanarWall3::ZMin,
            PlanarWall3::ZMax,
        ] {
            for angle in [
                core::f64::consts::PI / 3.0,
                2.0 * core::f64::consts::PI / 3.0,
            ] {
                let mut surface = FreeSurface3::new(
                    8,
                    8,
                    8,
                    0.8,
                    [0.0; 3],
                    0.001,
                    ContactModel3::Neutral,
                    |_, _, _| true,
                )
                .unwrap();
                surface.set_planar_contact_angle(wall, angle).unwrap();
                let axis = wall.axis();
                let tangent = (axis + 1) % 3;
                // Independent analytical plane: its normal makes angle theta
                // with the inward wall normal. No liquid-motion solver is
                // involved in assigning this manufactured smoothed fill.
                for &key in surface.grid.active_keys() {
                    let values = core::array::from_fn(|lane| {
                        let (x, y, z) = FreeSurface3::global_of(key, lane);
                        let p = [x, y, z];
                        let inward = if wall.upper() { 7 - p[axis] } else { p[axis] };
                        0.5 - 0.03 * p[tangent] as f64
                            - 0.03 * (angle.cos() / angle.sin()) * inward as f64
                    });
                    surface.fill_smooth.insert(key, values);
                }
                let mut p = [3i64; 3];
                p[axis] = if wall.upper() { 7 } else { 0 };
                let (slot, lane) = surface.grid.resolve_source(p[0], p[1], p[2]).unwrap();
                let key = surface.grid.active_keys()[slot];
                let mut gradient = [0.0; 3];
                for component in 0..3 {
                    let mut plus = p;
                    let mut minus = p;
                    plus[component] += 1;
                    minus[component] -= 1;
                    gradient[component] =
                        (surface.phi_or_ghost(plus[0], plus[1], plus[2], (key, lane))
                            - surface.phi_or_ghost(minus[0], minus[1], minus[2], (key, lane)))
                            / 2.0;
                }
                let magnitude = gradient.iter().map(|x| x * x).sum::<f64>().sqrt();
                let inward_sign = if wall.upper() { -1.0 } else { 1.0 };
                let normal_dot_wall = -gradient[axis] * inward_sign / magnitude;
                assert!(
                    (normal_dot_wall - angle.cos()).abs() < 2e-12,
                    "{wall:?}, angle {angle}: normal dot wall {normal_dot_wall}"
                );
                assert!(surface.curvature(key, lane).abs() < 2e-12);
            }
        }
    }

    #[test]
    fn g1_spherical_laplace_pressure_refines_with_the_existing_curvature_operator() {
        let relative_error = |radius: usize| {
            let cells = 4 * radius;
            let center = (2 * radius) as f64;
            let mut surface = FreeSurface3::new(
                cells,
                cells,
                cells,
                0.8,
                [0.0; 3],
                0.001,
                ContactModel3::Neutral,
                |_, _, _| true,
            )
            .unwrap();
            for &key in surface.grid.active_keys() {
                let values = core::array::from_fn(|lane| {
                    let (x, y, z) = FreeSurface3::global_of(key, lane);
                    let d = [x as f64 - center, y as f64 - center, z as f64 - center];
                    let r = d.iter().map(|x| x * x).sum::<f64>().sqrt();
                    0.5 + 0.01 * (radius as f64 - r)
                });
                surface.fill_smooth.insert(key, values);
            }
            let (slot, lane) = surface
                .grid
                .resolve_source(
                    (3 * radius) as i64,
                    (2 * radius) as i64,
                    (2 * radius) as i64,
                )
                .unwrap();
            let key = surface.grid.active_keys()[slot];
            let curvature = surface.curvature(key, lane);
            let density = surface.reference_density(key, lane);
            assert!(((density - 1.0) * CS2_3 - 0.001 * curvature).abs() < 1e-16);
            (curvature * radius as f64 / 2.0 - 1.0).abs()
        };
        let coarse = relative_error(4);
        let fine = relative_error(8);
        assert!(coarse < 0.06);
        assert!(
            fine < 0.016 && fine < coarse / 3.0,
            "sphere curvature errors coarse={coarse}, fine={fine}"
        );
    }

    #[test]
    fn g1_neutral_wall_flat_surface_has_smooth_curvature_without_wall_cliff() {
        let gate = CancelGate::new_clock_free();
        let sample_curvatures = |fill_value: f64| {
            let mut surface = FreeSurface3::new(
                8,
                8,
                8,
                0.8,
                [0.0; 3],
                0.002,
                ContactModel3::Neutral,
                |_, _, z| z <= 3,
            )
            .unwrap();
            for (&key, tile) in &mut surface.tiles {
                let slot = surface.grid.slot_of(key).unwrap();
                for lane in 0..TILE_CELLS {
                    let (_, _, z) = FreeSurface3::global_of(key, lane);
                    if z == 3 {
                        let rho = surface.grid.populations(slot, lane).iter().sum::<f64>();
                        tile.mass[lane] = rho * fill_value;
                        tile.cells[lane] = Cell3::Interface;
                    }
                }
            }
            surface.refresh_fill(&gate).unwrap();
            let mut values = Vec::with_capacity(64);
            for y in 0..8 {
                for x in 0..8 {
                    let (slot, lane) = surface.grid.resolve_source(x, y, 3).unwrap();
                    let key = surface.grid.active_keys()[slot];
                    values.push(((x, y), surface.curvature(key, lane)));
                }
            }
            values
        };

        // At fill = 0.5, non-wall averaging is symmetric so kappa is identically 0.
        for ((x, y), kappa) in sample_curvatures(0.5) {
            assert!(
                kappa.abs() < 1e-12,
                "flat neutral surface fill=0.5 at ({x},{y},3): kappa={kappa}"
            );
        }
        // A 3e-5 perturbation around 0.5 previously triggered a +/-0.5..1.0 cliff
        // when `phi_or_ghost` returned raw `self.fill` instead of `self.fill_smooth`.
        let plus = sample_curvatures(0.50003);
        let minus = sample_curvatures(0.49997);
        for (((x, y), kp), (_, km)) in plus.iter().zip(minus.iter()) {
            assert!(
                kp.abs() < 1e-5,
                "flat neutral surface fill=0.50003 at ({x},{y},3): kappa={kp}"
            );
            assert!(
                (kp + km).abs() < 1e-12,
                "flat neutral surface antisymmetry at ({x},{y},3): kp={kp}, km={km}"
            );
        }
    }
}
