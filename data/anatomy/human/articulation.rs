// Short motion about a prepared, curved grasp. Projected span (m),
// translating mass (kg) and activation time (s) are study estimates.
// Thumb motion is CMC/MCP/IP. The other digits use MCP/PIP/DIP.
impl Axis {
    pub const THUMB: Self = Self::new(0.062, 0.012, 0.032, 4);
    pub const INDEX: Self = Self::new(0.090, 0.008, 0.038, 0);
    pub const MIDDLE: Self = Self::new(0.094, 0.010, 0.040, 1);
    pub const RING: Self = Self::new(0.087, 0.009, 0.042, 2);
    pub const LITTLE: Self = Self::new(0.068, 0.006, 0.042, 3);
    pub const THUMB_ROLL: Self = Self::new(0.046, 0.004, 0.032, 4);
    pub const INDEX_ROLL: Self = Self::new(0.046, 0.004, 0.032, 0);
}

// Equivalent antagonist pair. Assumed stiffness in N/m at the fingertip,
// passive restoring moment per radian in N m, and excursions in metres.
const REFLECTED: f64 = 1050.;
const LIGAMENT: f64 = 0.084;
const PRELOAD: f64 = 0.35;
const MAX_PULL: [f64; 2] = [38., 32.];
const DELAY: f64 = 0.0025;
const DAMPING_RATIO: f64 = 0.84;
