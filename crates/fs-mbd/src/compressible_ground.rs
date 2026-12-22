//! Confined compression and interface shear of compressible ground under a
//! rolling, optionally lugged, drum.
//!
//! The ground is a grid of vertical columns on a firm base. Each column holds
//! one loose layer that compresses along the logarithmic virgin line used for
//! refuse and soft soil, `strain = Cc' * log10(1 + stress / reference)`, and
//! rebounds along a stiffer recompression line, so what a drum presses down
//! stays down. The drum is a cylinder with rectangular lugs; the depth to which
//! its surface intrudes on a column sets that column's strain. Contact stress
//! acts along the drum's local normal. Interface shear follows the
//! Mohr-Coulomb limit mobilised with displacement (Janosi and Hanamoto),
//! integrated at the fixed ground column from the relative velocity of the
//! drum surface. Shear is dissipative. Reversing against the mobilised
//! direction starts a fresh slip path, with no elastic energy to give back.
//!
//! Sinkage, compaction resistance, traction, slip and density by pass are
//! therefore results. Nothing here names a pass count or a target density.
//!
//! This is a column (Winkler) law: neighbouring columns do not share load, and
//! material does not flow sideways. World `z` is up.

use core::fmt;
use fs_ga::{Se3, Twist, Vec3, Wrench};
use fs_math::det;

/// Standard atmosphere [Pa], the datum for the stress-dependent friction angle.
const ATMOSPHERE_PA: f64 = 101_325.0;
/// The steepest contact slope that still transmits load along the drum normal.
const MIN_NORMAL_Z: f64 = 0.25;
/// Contact stress never exceeds this multiple of the static stress while the
/// surface closes, whatever the closing speed.
const MAX_RATE_FACTOR: f64 = 2.0;

/// Material card of one compressible ground.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CompressibleGroundCard {
    /// Bulk density as placed, before any load [kg/m^3].
    pub loose_density_kg_m3: f64,
    /// Stress at which the placed density holds [Pa].
    pub reference_stress_pa: f64,
    /// Modified compression index `Cc'`: strain per decade of virgin stress.
    pub compression_ratio: f64,
    /// Modified recompression index `Cr'`: strain per decade on rebound.
    pub recompression_ratio: f64,
    /// Largest strain the solids admit, in `(0, 1)`.
    pub limiting_strain: f64,
    /// Interface cohesion [Pa].
    pub cohesion_pa: f64,
    /// Friction angle at one atmosphere of normal stress [rad].
    pub friction_angle_rad: f64,
    /// Loss of friction angle per decade of normal stress above one atmosphere [rad].
    pub friction_drop_per_decade_rad: f64,
    /// Janosi-Hanamoto shear displacement modulus `K` [m].
    pub shear_modulus_m: f64,
    /// Rate factor: stress grows by this fraction per m/s of closing speed [s/m].
    pub loss_s_per_m: f64,
}

/// Typed refusal of a ground card, grid or drum.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CompressibleGroundError {
    /// A material constant is outside its physical range.
    InvalidCard(&'static str),
    /// The grid is empty, too large, or has a non-positive cell.
    InvalidGrid(&'static str),
    /// The drum or a lug has no admissible shape.
    InvalidRoller(&'static str),
    /// A pose, velocity or duration is not finite.
    NonFinite(&'static str),
}

impl fmt::Display for CompressibleGroundError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidCard(what) => write!(f, "ground card refused: {what}"),
            Self::InvalidGrid(what) => write!(f, "ground grid refused: {what}"),
            Self::InvalidRoller(what) => write!(f, "drum refused: {what}"),
            Self::NonFinite(what) => write!(f, "{what} must be finite"),
        }
    }
}

impl std::error::Error for CompressibleGroundError {}

impl CompressibleGroundCard {
    /// Check every constant against its physical range.
    pub fn validate(&self) -> Result<(), CompressibleGroundError> {
        use CompressibleGroundError::InvalidCard;
        let positive = |value: f64| value.is_finite() && value > 0.0;
        if !positive(self.loose_density_kg_m3) {
            return Err(InvalidCard("loose density must be positive"));
        }
        if !positive(self.reference_stress_pa) {
            return Err(InvalidCard("reference stress must be positive"));
        }
        if !positive(self.compression_ratio) || self.compression_ratio >= 1.0 {
            return Err(InvalidCard("compression ratio must lie in (0, 1)"));
        }
        if !positive(self.recompression_ratio) || self.recompression_ratio >= self.compression_ratio
        {
            return Err(InvalidCard(
                "recompression ratio must lie below the compression ratio",
            ));
        }
        if !positive(self.limiting_strain) || self.limiting_strain >= 1.0 {
            return Err(InvalidCard("limiting strain must lie in (0, 1)"));
        }
        if !self.cohesion_pa.is_finite() || self.cohesion_pa < 0.0 {
            return Err(InvalidCard("cohesion must be non-negative"));
        }
        if !positive(self.friction_angle_rad) || self.friction_angle_rad >= 1.4 {
            return Err(InvalidCard("friction angle must lie in (0, 1.4) rad"));
        }
        if !self.friction_drop_per_decade_rad.is_finite() || self.friction_drop_per_decade_rad < 0.0
        {
            return Err(InvalidCard("friction drop must be non-negative"));
        }
        if !positive(self.shear_modulus_m) {
            return Err(InvalidCard("shear displacement modulus must be positive"));
        }
        if !self.loss_s_per_m.is_finite() || self.loss_s_per_m < 0.0 {
            return Err(InvalidCard("rate factor must be non-negative"));
        }
        Ok(())
    }

    /// Virgin stress at a strain [Pa].
    #[must_use]
    pub fn virgin_stress_pa(&self, strain: f64) -> f64 {
        if strain <= 0.0 {
            return 0.0;
        }
        let capped = strain.min(self.limiting_strain);
        let decades = capped / self.compression_ratio;
        let stress =
            self.reference_stress_pa * (det::exp(decades * core::f64::consts::LN_10) - 1.0);
        // The end slope provides a reversible reaction beyond the solids
        // limit. Only the compressible part can change the unloaded height.
        let slope =
            (stress + self.reference_stress_pa) * core::f64::consts::LN_10 / self.compression_ratio;
        stress + slope * (strain - capped)
    }

    /// Strain left after a column that once reached `peak` is fully unloaded.
    #[must_use]
    pub fn residual_strain(&self, peak: f64) -> f64 {
        if peak <= 0.0 {
            return 0.0;
        }
        let peak = peak.min(self.limiting_strain);
        let ratio = 1.0 + self.virgin_stress_pa(peak) / self.reference_stress_pa;
        peak - self.recompression_ratio * det::ln(ratio) / core::f64::consts::LN_10
    }

    /// Stress at `strain` in a column whose greatest strain so far is `peak` [Pa].
    #[must_use]
    pub fn stress_pa(&self, strain: f64, peak: f64) -> f64 {
        if strain >= peak.min(self.limiting_strain) {
            return self.virgin_stress_pa(strain);
        }
        let elastic = strain - self.residual_strain(peak);
        if elastic <= 0.0 {
            return 0.0;
        }
        self.reference_stress_pa
            * (det::exp(elastic / self.recompression_ratio * core::f64::consts::LN_10) - 1.0)
    }

    /// Limiting interface shear at a normal stress [Pa].
    ///
    /// The Mohr-Coulomb line is capped at the normal stress itself, so a
    /// barely touching surface cannot lean on cohesion it has not mobilised.
    #[must_use]
    pub fn shear_limit_pa(&self, normal_pa: f64) -> f64 {
        if normal_pa <= 0.0 {
            return 0.0;
        }
        let decades = (det::ln(normal_pa / ATMOSPHERE_PA) / core::f64::consts::LN_10).max(0.0);
        let angle =
            (self.friction_angle_rad - self.friction_drop_per_decade_rad * decades).max(0.05);
        (self.cohesion_pa + normal_pa * det::tan(angle)).min(normal_pa)
    }

    /// Bulk density at a strain [kg/m^3].
    #[must_use]
    pub fn density_kg_m3(&self, strain: f64) -> f64 {
        self.loose_density_kg_m3 / (1.0 - strain.clamp(0.0, self.limiting_strain))
    }
}

/// A rectangular lug on a drum, in the drum's own frame: `y` is the axle and
/// the angle turns from `-z` towards `+x`, the way a wheel rolling along `+x`
/// turns about `+y`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RollerLug {
    /// Angle of the lug's centre from the drum's `-z` direction [rad].
    pub angle_rad: f64,
    /// Position along the axle [m].
    pub lateral_m: f64,
    /// Distance from the axle to the lug's face [m].
    pub tip_radius_m: f64,
    /// Half its length round the drum [m].
    pub half_length_m: f64,
    /// Half its width along the axle [m].
    pub half_width_m: f64,
}

/// A drum with its lugs, turning about its own `y` axis.
#[derive(Debug, Clone, PartialEq)]
pub struct LuggedRoller {
    drum_radius_m: f64,
    half_width_m: f64,
    reach_m: f64,
    lugs: Vec<RollerLug>,
}

impl LuggedRoller {
    /// Describe a drum of a radius and width, and its lugs.
    pub fn new(
        drum_radius_m: f64,
        width_m: f64,
        lugs: Vec<RollerLug>,
    ) -> Result<Self, CompressibleGroundError> {
        use CompressibleGroundError::InvalidRoller;
        if !drum_radius_m.is_finite()
            || drum_radius_m <= 0.0
            || !width_m.is_finite()
            || width_m <= 0.0
        {
            return Err(InvalidRoller("radius and width must be positive"));
        }
        let mut reach_m = drum_radius_m;
        for lug in &lugs {
            let sizes = [lug.half_length_m, lug.half_width_m];
            if !lug.angle_rad.is_finite() || !lug.lateral_m.is_finite() {
                return Err(InvalidRoller("a lug's place must be finite"));
            }
            if sizes
                .iter()
                .any(|v| !v.is_finite() || *v <= 0.0 || *v > drum_radius_m)
            {
                return Err(InvalidRoller(
                    "a lug's footprint must be positive and smaller than the drum",
                ));
            }
            if !lug.tip_radius_m.is_finite()
                || lug.tip_radius_m <= drum_radius_m
                || lug.tip_radius_m > 2.0 * drum_radius_m
            {
                return Err(InvalidRoller("a lug's face must stand proud of the drum"));
            }
            if lug.lateral_m.abs() > 0.5 * width_m {
                return Err(InvalidRoller("a lug must sit on the drum"));
            }
            reach_m = reach_m.max(det::sqrt(
                lug.tip_radius_m * lug.tip_radius_m + lug.half_length_m * lug.half_length_m,
            ));
        }
        Ok(Self {
            drum_radius_m,
            half_width_m: 0.5 * width_m,
            reach_m,
            lugs,
        })
    }

    /// The lugs, in the order given.
    #[must_use]
    pub fn lugs(&self) -> &[RollerLug] {
        &self.lugs
    }

    /// Drum radius without lugs [m].
    #[must_use]
    pub fn drum_radius_m(&self) -> f64 {
        self.drum_radius_m
    }
}

/// A rectangular patch of ground, before any traffic.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GroundGrid {
    /// World position of the corner with the least `x` and `y` [m].
    pub origin_m: [f64; 2],
    /// Side of one square column [m].
    pub cell_m: f64,
    /// Columns along `x` and along `y`.
    pub cells: [usize; 2],
}

/// Largest number of columns one ground holds.
pub const MAX_COLUMNS: usize = 1 << 20;

#[derive(Debug, Clone, Copy, PartialEq)]
struct Column {
    base_m: f64,
    thickness_m: f64,
    peak_strain: f64,
    residual_strain: f64,
    /// Relative displacement of the drum surface since contact, forward and along the axle [m].
    shear_m: [f64; 2],
    /// The commit in which the column last carried load.
    stamp: u32,
}

/// What a drum receives from the ground at one instant.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RollerLoad {
    /// Force and moment about the drum's origin, in the drum's body frame.
    pub wrench_body: Wrench,
    /// The same force in world axes [N].
    pub force_world_n: Vec3,
    /// Vertical part of the contact stress resultant [N].
    pub support_n: f64,
    /// Interface shear resultant along the direction of travel: traction when positive [N].
    pub shear_n: f64,
    /// Horizontal area in contact [m^2].
    pub contact_area_m2: f64,
    /// Greatest normal stress on any column [Pa].
    pub peak_stress_pa: f64,
}

/// What one accepted step did to the ground.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct CompactionReceipt {
    /// Volume the ground lost for good [m^3].
    pub compacted_m3: f64,
    /// Work spent on that permanent volume change [J].
    pub compaction_work_j: f64,
    /// Work lost to sliding between drum and ground [J].
    pub shear_work_j: f64,
}

/// A grid of compressible columns that remembers what has rolled over it.
#[derive(Debug, Clone, PartialEq)]
pub struct CompressibleGround {
    card: CompressibleGroundCard,
    grid: GroundGrid,
    columns: Vec<Column>,
    commit: u32,
}

/// The drum's axes and motion in the world, with what a column needs from them.
struct Stance {
    centre: Vec3,
    axle: Vec3,
    down: Vec3,
    forward: Vec3,
    axle_flat: [f64; 2],
    axle_flat_len: f64,
    down_along: f64,
    velocity: Vec3,
    omega: Vec3,
    /// Angle of the drum's `-z` direction from straight down, in the rolling plane [rad].
    turn: f64,
}

/// One column in contact, at one instant.
struct Touch {
    strain: f64,
    stress_pa: f64,
    /// Upward unit normal of the drum's surface, pointing into the drum.
    normal: Vec3,
    tangent: Vec3,
    arm: Vec3,
    slip: [f64; 2],
}

fn unit(v: Vec3) -> Option<Vec3> {
    let length = det::sqrt(v.dot(v));
    (length > 1.0e-9).then(|| v.scale(1.0 / length))
}

impl CompressibleGround {
    /// Lay ground on a firm base. `base_m` and `thickness_m` give each column's
    /// base elevation and loose thickness at its centre.
    pub fn new(
        card: CompressibleGroundCard,
        grid: GroundGrid,
        mut base_m: impl FnMut(f64, f64) -> f64,
        mut thickness_m: impl FnMut(f64, f64) -> f64,
    ) -> Result<Self, CompressibleGroundError> {
        use CompressibleGroundError::InvalidGrid;
        card.validate()?;
        let [nx, ny] = grid.cells;
        if nx == 0 || ny == 0 || nx.checked_mul(ny).is_none_or(|n| n > MAX_COLUMNS) {
            return Err(InvalidGrid("the grid must hold between 1 and 2^20 columns"));
        }
        if !grid.cell_m.is_finite()
            || grid.cell_m <= 0.0
            || grid.origin_m.iter().any(|v| !v.is_finite())
        {
            return Err(InvalidGrid(
                "the cell must be positive and the origin finite",
            ));
        }
        let mut columns = Vec::with_capacity(nx * ny);
        for j in 0..ny {
            for i in 0..nx {
                let [x, y] = centre_of(&grid, i, j);
                let (base, thickness) = (base_m(x, y), thickness_m(x, y));
                if !base.is_finite() || !thickness.is_finite() || thickness <= 0.0 {
                    return Err(InvalidGrid(
                        "every column needs a finite base and a positive thickness",
                    ));
                }
                columns.push(Column {
                    base_m: base,
                    thickness_m: thickness,
                    peak_strain: 0.0,
                    residual_strain: 0.0,
                    shear_m: [0.0; 2],
                    stamp: 0,
                });
            }
        }
        Ok(Self {
            card,
            grid,
            columns,
            commit: 1,
        })
    }

    /// The material card.
    #[must_use]
    pub fn card(&self) -> &CompressibleGroundCard {
        &self.card
    }

    /// The grid.
    #[must_use]
    pub fn grid(&self) -> &GroundGrid {
        &self.grid
    }

    /// Elevation of the unloaded surface of a column [m].
    #[must_use]
    pub fn surface_m(&self, i: usize, j: usize) -> f64 {
        let c = &self.columns[j * self.grid.cells[0] + i];
        c.base_m + c.thickness_m * (1.0 - c.residual_strain)
    }

    /// Density of a column at rest [kg/m^3].
    #[must_use]
    pub fn density_kg_m3(&self, i: usize, j: usize) -> f64 {
        self.card
            .density_kg_m3(self.columns[j * self.grid.cells[0] + i].residual_strain)
    }

    /// Mass-weighted density of the columns whose centres lie in a rectangle
    /// `[x0, y0, x1, y1]` [kg/m^3]; `None` when it holds no column.
    #[must_use]
    pub fn mean_density_kg_m3(&self, window: [f64; 4]) -> Option<f64> {
        let (mut mass, mut volume) = (0.0, 0.0);
        for j in 0..self.grid.cells[1] {
            for i in 0..self.grid.cells[0] {
                let [x, y] = centre_of(&self.grid, i, j);
                if x < window[0] || y < window[1] || x > window[2] || y > window[3] {
                    continue;
                }
                let c = &self.columns[j * self.grid.cells[0] + i];
                mass += self.card.loose_density_kg_m3 * c.thickness_m;
                volume += c.thickness_m * (1.0 - c.residual_strain);
            }
        }
        (volume > 0.0).then(|| mass / volume)
    }

    /// Lay a fresh loose layer: what is there becomes the firm base of the next
    /// lift. `thickness_m` gives each column's new loose thickness.
    pub fn lay(
        &mut self,
        mut thickness_m: impl FnMut(f64, f64) -> f64,
    ) -> Result<(), CompressibleGroundError> {
        let [nx, ny] = self.grid.cells;
        let mut fresh = Vec::with_capacity(nx * ny);
        for j in 0..ny {
            for i in 0..nx {
                let [x, y] = centre_of(&self.grid, i, j);
                let t = thickness_m(x, y);
                if !t.is_finite() || t <= 0.0 {
                    return Err(CompressibleGroundError::InvalidGrid(
                        "a fresh layer needs a positive thickness everywhere",
                    ));
                }
                fresh.push(t);
            }
        }
        for (k, t) in fresh.into_iter().enumerate() {
            let c = &mut self.columns[k];
            c.base_m += c.thickness_m * (1.0 - c.residual_strain);
            c.thickness_m = t;
            c.peak_strain = 0.0;
            c.residual_strain = 0.0;
            c.shear_m = [0.0; 2];
            c.stamp = 0;
        }
        Ok(())
    }

    /// Force on a drum `elapsed_s` into the current step, without changing the ground.
    ///
    /// `world_from_roller` places the drum's frame, whose `y` axis is the axle;
    /// `twist_body` is its body-coordinate twist.
    pub fn load(
        &self,
        roller: &LuggedRoller,
        world_from_roller: &Se3,
        twist_body: &Twist,
        elapsed_s: f64,
    ) -> Result<RollerLoad, CompressibleGroundError> {
        let stance = stance(world_from_roller, twist_body, elapsed_s)?;
        let area = self.grid.cell_m * self.grid.cell_m;
        let (mut force, mut moment) = (Vec3::new(0.0, 0.0, 0.0), Vec3::new(0.0, 0.0, 0.0));
        let (mut support, mut shear, mut contact, mut peak) = (0.0, 0.0, 0.0, 0.0f64);
        self.touches(roller, &stance, |k, touch| {
            let column = &self.columns[k];
            let (_, [forward, lateral]) = self.shear_response(column, &touch, elapsed_s);
            // Stress acts on the drum's own surface, which is larger than the
            // column it stands over by the slope.
            let surface = area / touch.normal.z;
            let normal = touch.normal.scale(touch.stress_pa * surface);
            let drag = (touch.tangent.scale(forward) + stance.axle.scale(lateral)).scale(surface);
            support += normal.z;
            shear += drag.dot(stance.forward);
            let push = normal + drag;
            force = force + push;
            moment = moment + touch.arm.cross(push);
            contact += area;
            peak = peak.max(touch.stress_pa);
        });
        let body = world_from_roller.rotation().matrix().transpose();
        Ok(RollerLoad {
            wrench_body: Wrench::new(body.apply(moment), body.apply(force)),
            force_world_n: force,
            support_n: support,
            shear_n: shear,
            contact_area_m2: contact,
            peak_stress_pa: peak,
        })
    }

    /// Record an accepted step. Columns under the drum remember compression
    /// up to the solids limit and accumulate sliding. Call once per drum
    /// at the accepted end state, then [`Self::finish_step`].
    pub fn commit(
        &mut self,
        roller: &LuggedRoller,
        world_from_roller: &Se3,
        twist_body: &Twist,
        dt_s: f64,
    ) -> Result<CompactionReceipt, CompressibleGroundError> {
        let stance = stance(world_from_roller, twist_body, dt_s)?;
        let area = self.grid.cell_m * self.grid.cell_m;
        let mut changes: Vec<(usize, f64, [f64; 2])> = Vec::new();
        let mut receipt = CompactionReceipt::default();
        self.touches(roller, &stance, |k, touch| {
            let column = &self.columns[k];
            let (shear_m, drag) = self.shear_response(column, &touch, dt_s);
            // Only motion along the traction does work, even when steering.
            let power = -(drag[0] * touch.slip[0] + drag[1] * touch.slip[1]);
            receipt.shear_work_j += power.max(0.0) * dt_s * area / touch.normal.z;
            changes.push((k, touch.strain.min(self.card.limiting_strain), shear_m));
        });
        for (k, strain, shear_m) in changes {
            let column = &mut self.columns[k];
            column.shear_m = shear_m;
            column.stamp = self.commit.wrapping_add(1);
            if strain > column.peak_strain {
                let residual = self.card.residual_strain(strain);
                let volume = area * column.thickness_m;
                receipt.compacted_m3 += volume * (residual - column.residual_strain);
                receipt.compaction_work_j +=
                    volume * (stored(&self.card, strain) - stored(&self.card, column.peak_strain));
                column.peak_strain = strain;
                column.residual_strain = residual;
            }
        }
        Ok(receipt)
    }

    /// Close a step once every drum has been committed.
    pub fn finish_step(&mut self) {
        self.commit = self.commit.wrapping_add(1);
    }

    /// Slip [m] and signed tangential traction [Pa] in the same two axes.
    fn shear_response(
        &self,
        column: &Column,
        touch: &Touch,
        elapsed_s: f64,
    ) -> ([f64; 2], [f64; 2]) {
        let [u, v] = touch.slip;
        // Carry mobilisation only through continuous contact in a loading
        // direction. On reversal the old shear would accelerate the drum.
        let held = if column.stamp == self.commit
            && column.shear_m[0] * u + column.shear_m[1] * v >= 0.0
        {
            column.shear_m
        } else {
            [0.0; 2]
        };
        let j = [held[0] + u * elapsed_s, held[1] + v * elapsed_s];
        let length = det::sqrt(j[0] * j[0] + j[1] * j[1]);
        if length == 0.0 {
            return (j, [0.0; 2]);
        }
        let scale = self.card.shear_limit_pa(touch.stress_pa)
            * det::expm1(-length / self.card.shear_modulus_m)
            / length;
        (j, [scale * j[0], scale * j[1]])
    }

    /// Visit every column the drum presses on.
    fn touches(&self, roller: &LuggedRoller, s: &Stance, mut visit: impl FnMut(usize, Touch)) {
        let cell = self.grid.cell_m;
        let [nx, ny] = self.grid.cells;
        // The drum's shadow on the ground bounds the columns worth asking.
        let reach = |along: f64, across: f64| {
            roller.reach_m * along.abs()
                + (roller.half_width_m + roller.reach_m * s.down_along.abs()) * across.abs()
        };
        let span = [
            reach(s.forward.x, s.axle_flat[0]),
            reach(s.forward.y, s.axle_flat[1]),
        ];
        let first = |centre: f64, half: f64, origin: f64| {
            (((centre - half - origin) / cell).floor()).max(0.0) as usize
        };
        let last = |centre: f64, half: f64, origin: f64, n: usize| {
            let v = ((centre + half - origin) / cell).ceil();
            if v <= 0.0 { 0 } else { (v as usize).min(n) }
        };
        let (i0, i1) = (
            first(s.centre.x, span[0], self.grid.origin_m[0]),
            last(s.centre.x, span[0], self.grid.origin_m[0], nx),
        );
        let (j0, j1) = (
            first(s.centre.y, span[1], self.grid.origin_m[1]),
            last(s.centre.y, span[1], self.grid.origin_m[1], ny),
        );
        if i0 >= i1 || j0 >= j1 {
            return;
        }
        // Lugs that can reach below the drum, with their angle from straight down.
        let mut low: Vec<(RollerLug, f64, f64)> = Vec::with_capacity(16);
        for lug in &roller.lugs {
            let (sin, cos) = (
                det::sin(lug.angle_rad + s.turn),
                det::cos(lug.angle_rad + s.turn),
            );
            if cos > 0.35 {
                low.push((*lug, sin, cos));
            }
        }
        let r2 = roller.drum_radius_m * roller.drum_radius_m;
        for j in j0..j1 {
            for i in i0..i1 {
                let [x, y] = centre_of(&self.grid, i, j);
                let (dx, dy) = (x - s.centre.x, y - s.centre.y);
                let along = dx * s.forward.x + dy * s.forward.y;
                let across = dx * s.axle_flat[0] + dy * s.axle_flat[1];
                if along.abs() >= roller.reach_m {
                    continue;
                }
                // Depth below the axle, square to it, of the drum's surface over this column.
                let lateral = |h: f64| (across - h * s.down_along) / s.axle_flat_len;
                let mut depth = f64::NEG_INFINITY;
                let mut lug_normal = None;
                if along * along < r2 {
                    let h = det::sqrt(r2 - along * along);
                    if lateral(h).abs() <= roller.half_width_m {
                        depth = h;
                    }
                }
                for (lug, sin, cos) in &low {
                    let face = (lug.tip_radius_m - along * sin) / cos;
                    let across_lug = along * cos - face * sin;
                    // Retain the inward normal of the face that set the
                    // height. A flat lug can transmit torque about the axle.
                    let (h, normal) = if across_lug.abs() <= lug.half_length_m {
                        (face, [-sin, -cos])
                    } else {
                        // Past an edge of the face, the vertical line meets the lug's flank.
                        let side = if across_lug > 0.0 {
                            lug.half_length_m
                        } else {
                            -lug.half_length_m
                        };
                        if sin.abs() < 1.0e-6 {
                            continue;
                        }
                        let h = (along * cos - side) / sin;
                        let height = along * sin + h * cos;
                        if height < roller.drum_radius_m || height > lug.tip_radius_m {
                            continue;
                        }
                        (h, [-side.signum() * cos, side.signum() * sin])
                    };
                    if h > depth && (lateral(h) - lug.lateral_m).abs() <= lug.half_width_m {
                        depth = h;
                        lug_normal = Some(normal);
                    }
                }
                if !depth.is_finite() {
                    continue;
                }
                let y_local = lateral(depth);
                let bottom = s.centre.z + depth * s.down.z + y_local * s.axle.z;
                let k = j * nx + i;
                let column = &self.columns[k];
                let strain = 1.0 - (bottom - column.base_m) / column.thickness_m;
                if strain <= column.residual_strain {
                    continue;
                }
                let radial = s.down.scale(depth) + s.forward.scale(along);
                let arm = radial + s.axle.scale(y_local);
                let mut normal = match lug_normal {
                    Some([f, d]) => s.forward.scale(f) + s.down.scale(d),
                    None => {
                        let Some(outward) = unit(radial) else {
                            continue;
                        };
                        outward.scale(-1.0)
                    }
                };
                if normal.z < MIN_NORMAL_Z {
                    let lift = MIN_NORMAL_Z - normal.z;
                    normal.z += lift;
                    let Some(n) = unit(normal) else { continue };
                    normal = n;
                }
                let velocity = s.velocity + s.omega.cross(arm);
                let closing = -velocity.dot(normal);
                let rate = (1.0 + self.card.loss_s_per_m * closing).clamp(0.0, MAX_RATE_FACTOR);
                let stress_pa = self.card.stress_pa(strain, column.peak_strain) * rate;
                let Some(tangent) = unit(s.axle.cross(normal)) else {
                    continue;
                };
                let slip = [velocity.dot(tangent), velocity.dot(s.axle)];
                visit(
                    k,
                    Touch {
                        strain,
                        stress_pa,
                        normal,
                        tangent,
                        arm,
                        slip,
                    },
                );
            }
        }
    }
}

/// Energy per unit loose volume needed to bring a column to a strain for the
/// first time, less what it gives back on rebound [J/m^3].
fn stored(card: &CompressibleGroundCard, peak: f64) -> f64 {
    if peak <= 0.0 {
        return 0.0;
    }
    let ln10 = core::f64::consts::LN_10;
    let p0 = card.reference_stress_pa;
    let strain = peak.min(card.limiting_strain);
    let stress = card.virgin_stress_pa(strain);
    let line = |index: f64, span: f64| stress * index / ln10 - p0 * span;
    let in_work = line(card.compression_ratio, strain);
    let out_work = line(
        card.recompression_ratio,
        strain - card.residual_strain(strain),
    );
    // Work against the extra end slope returns on unloading.
    in_work - out_work
}

fn centre_of(grid: &GroundGrid, i: usize, j: usize) -> [f64; 2] {
    [
        grid.origin_m[0] + (i as f64 + 0.5) * grid.cell_m,
        grid.origin_m[1] + (j as f64 + 0.5) * grid.cell_m,
    ]
}

fn stance(pose: &Se3, twist: &Twist, seconds: f64) -> Result<Stance, CompressibleGroundError> {
    use CompressibleGroundError::NonFinite;
    if !seconds.is_finite() || seconds < 0.0 {
        return Err(NonFinite("the time into the step"));
    }
    let centre = pose.translation();
    let turned = pose.rotation().matrix();
    let axle = turned.apply(Vec3::new(0.0, 1.0, 0.0));
    let velocity = turned.apply(twist.linear);
    let omega = turned.apply(twist.angular);
    for v in [centre, axle, velocity, omega] {
        if !(v.x.is_finite() && v.y.is_finite() && v.z.is_finite()) {
            return Err(NonFinite("the drum's pose and motion"));
        }
    }
    let axle_flat_len = det::sqrt(axle.x * axle.x + axle.y * axle.y);
    let down = unit(Vec3::new(
        axle.z * axle.x,
        axle.z * axle.y,
        axle.z * axle.z - 1.0,
    ));
    let (Some(down), true) = (down, axle_flat_len > 0.2) else {
        return Err(NonFinite(
            "a drum standing on its end has no rolling direction; its axle",
        ));
    };
    // With the axle on +y and z up, rolling along +x turns the drum about +y.
    let forward = axle
        .cross(Vec3::new(0.0, 0.0, 1.0))
        .scale(1.0 / axle_flat_len);
    let axle_flat = [axle.x / axle_flat_len, axle.y / axle_flat_len];
    let spoke = turned.apply(Vec3::new(0.0, 0.0, -1.0));
    Ok(Stance {
        centre,
        axle,
        down,
        forward,
        axle_flat,
        axle_flat_len,
        down_along: down.x * axle_flat[0] + down.y * axle_flat[1],
        velocity,
        omega,
        turn: det::atan2(spoke.dot(forward), spoke.dot(down)),
    })
}
