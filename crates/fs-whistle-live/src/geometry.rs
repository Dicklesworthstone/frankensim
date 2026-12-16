//! Exact Davies, Pinho & English (2006) Clare D Tin Whistle geometry,
//! gas-state tables, 6-hole Irish fingering chart, and 3D CSG cross-section
//! queries matching `crates/fs-rep-frep/src/tin_whistle.rs`.

use std::f64::consts::PI;

/// Six drilled finger holes (`0` = hole-01 nearest open end .. `5` = hole-06 nearest window).
pub const HOLES: usize = 6;

/// One drilled brass tone hole.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Hole {
    /// Axial center distance from window center `[m]`.
    pub x: f64,
    /// Drilled hole radius `[m]`.
    pub radius: f64,
    /// Brass wall / chimney length `[m]` (`0.30 mm` measured).
    pub chimney: f64,
    /// Local bore radius `[m]`.
    pub bore: f64,
}

/// Thermodynamic & transport gas properties.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Gas {
    /// Density `[kg/m^3]`.
    pub density: f64,
    /// Adiabatic bulk modulus `gamma * P0` `[Pa]`.
    pub bulk: f64,
    /// Kinematic viscosity `[m^2/s]`.
    pub nu: f64,
    /// Prandtl number `[-]`.
    pub prandtl: f64,
    /// Ratio of specific heats `gamma` `[-]`.
    pub gamma: f64,
}

impl Gas {
    /// Dry room air at 20 deg C, 101.325 kPa.
    #[must_use]
    pub const fn room() -> Self {
        Self {
            density: 1.204,
            bulk: 141_855.0,
            nu: 1.511e-5,
            prandtl: 0.713,
            gamma: 1.400,
        }
    }

    /// Warm saturated exhaled human breath at the fipple mouth (34 deg C,
    /// ~3.5% CO2, ~5.2% H2O vapor; Coltman 1966 / Nederveen 1969).
    #[must_use]
    pub const fn breath_mouth() -> Self {
        Self {
            density: 1.132,
            bulk: 141_247.0,
            nu: 1.655e-5,
            prandtl: 0.720,
            gamma: 1.394,
        }
    }

    /// Warm breath cooled slightly near the open foot of a 267 mm brass tube (~27 deg C).
    #[must_use]
    pub const fn breath_foot() -> Self {
        Self {
            density: 1.162,
            bulk: 141_450.0,
            nu: 1.585e-5,
            prandtl: 0.717,
            gamma: 1.396,
        }
    }

    /// Linear interpolation along the bore (`frac = 0` at window, `1` at open foot).
    #[must_use]
    pub fn breath_at(frac: f64) -> Self {
        let t = frac.clamp(0.0, 1.0);
        let a = Self::breath_mouth();
        let b = Self::breath_foot();
        Self {
            density: a.density + t * (b.density - a.density),
            bulk: a.bulk + t * (b.bulk - a.bulk),
            nu: a.nu + t * (b.nu - a.nu),
            prandtl: a.prandtl + t * (b.prandtl - a.prandtl),
            gamma: a.gamma + t * (b.gamma - a.gamma),
        }
    }

    /// Speed of sound `sqrt(bulk / density)` `[m/s]`.
    #[must_use]
    pub fn c(self) -> f64 {
        (self.bulk / self.density).sqrt()
    }
}

/// Complete single-source geometric model of the Clare D Tin Whistle
/// (Davies, Pinho & English 2006, ISVR Southampton).
#[derive(Clone, Copy, Debug)]
pub struct WhistleGeometry {
    pub bore_radius: f64,
    pub brass_outer_radius: f64,
    pub wall_thickness: f64,
    pub brass_length: f64,
    pub brass_inserted: f64,
    pub mouthpiece_length: f64,
    pub length: f64,
    pub holes: [Hole; HOLES],
    pub flue_width: f64,
    pub flue_depth_entry: f64,
    pub flue_depth_exit: f64,
    pub flue_length: f64,
    pub window_length: f64,
    pub window_width: f64,
    pub window_wall: f64,
    pub wedge_width: f64,
    pub wedge_upper_length: f64,
    pub wedge_angle_rad: f64,
    pub pocket_length: f64,
    pub labium_offset: f64,
}

impl WhistleGeometry {
    /// Exact measured Davies (2006) Clare D Tin Whistle dimensions.
    ///
    /// When `exact_chimneys` is `false`, reproduces the erroneous `1.50 mm` chimney
    /// thickness used in the legacy offline cards (for Brenner A/B-1 ablation).
    #[must_use]
    pub fn clare_d(exact_chimneys: bool, labium_offset: f64) -> Self {
        let l = 0.2673;
        let r = 0.00610;
        let t = if exact_chimneys { 0.00030 } else { 0.00150 };
        Self {
            bore_radius: r,
            brass_outer_radius: 0.00640,
            wall_thickness: 0.00030,
            brass_length: 0.2590,
            brass_inserted: 0.0245,
            mouthpiece_length: 0.0590,
            length: l,
            holes: [
                Hole { x: l - 0.0377, radius: 0.5 * 0.00661, chimney: t, bore: r },
                Hole { x: l - 0.0627, radius: 0.5 * 0.00660, chimney: t, bore: r },
                Hole { x: l - 0.0812, radius: 0.5 * 0.00497, chimney: t, bore: r },
                Hole { x: l - 0.1042, radius: 0.5 * 0.00545, chimney: t, bore: r },
                Hole { x: l - 0.1273, radius: 0.5 * 0.00603, chimney: t, bore: r },
                Hole { x: l - 0.1470, radius: 0.5 * 0.00494, chimney: t, bore: r },
            ],
            flue_width: 0.0080,
            flue_depth_entry: 0.00200,
            flue_depth_exit: 0.00148,
            flue_length: 0.02455,
            window_length: 0.00530,
            window_width: 0.0080,
            window_wall: 0.00240,
            wedge_width: 0.0080,
            wedge_upper_length: 0.0110,
            wedge_angle_rad: 0.436_332_313,
            pocket_length: 0.0080,
            labium_offset,
        }
    }

    #[must_use]
    pub const fn x_flue_exit(&self) -> f64 { -0.5 * self.window_length }
    #[must_use]
    pub const fn x_labium(&self) -> f64 { 0.5 * self.window_length }
    #[must_use]
    pub const fn x_flue_entry(&self) -> f64 { self.x_flue_exit() - self.flue_length }
    #[must_use]
    pub const fn x_pocket_back(&self) -> f64 { self.x_flue_exit() - self.pocket_length }
    #[must_use]
    pub const fn x_brass_start(&self) -> f64 { self.length - self.brass_length }
    #[must_use]
    pub const fn x_collar_end(&self) -> f64 { self.x_brass_start() + self.brass_inserted }
    #[must_use]
    pub const fn fipple_outer_radius(&self) -> f64 { self.bore_radius + self.window_wall }
    #[must_use]
    pub fn y_labium(&self) -> f64 {
        self.fipple_outer_radius() - self.wedge_upper_length * self.wedge_angle_rad.sin()
    }
    #[must_use]
    pub fn y_jet_center(&self) -> f64 { self.y_labium() - self.labium_offset }
    #[must_use]
    pub fn x_wedge_end(&self) -> f64 {
        self.x_labium() + self.wedge_upper_length * self.wedge_angle_rad.cos()
    }
    #[must_use]
    pub const fn window_area(&self) -> f64 { self.window_length * self.window_width }
    #[must_use]
    pub const fn flue_exit_area(&self) -> f64 { self.flue_width * self.flue_depth_exit }

    /// Exact cross-sectional fluid area at axial station `x`, accounting for the
    /// smoothly tapered 8 mm upstream pocket and the flat-chord labium constriction.
    #[must_use]
    pub fn bore_area(&self, x: f64, include_chord: bool) -> f64 {
        let r = self.bore_radius;
        let full = PI * r * r;
        if x < self.x_pocket_back() || x > self.length {
            return 0.0;
        }
        let y_floor_flue = self.y_jet_center() - 0.5 * self.flue_depth_exit;
        let y_lab = self.y_labium();
        let y_ceil = if !include_chord {
            r
        } else if x <= self.x_flue_exit() {
            y_floor_flue.min(r)
        } else if x <= self.x_labium() {
            let t = (x - self.x_flue_exit()) / self.window_length;
            (y_floor_flue + t * (y_lab - y_floor_flue)).min(r)
        } else if x < self.x_brass_start() {
            y_lab
        } else {
            r
        };
        let y_floor = if x < self.x_flue_exit() {
            let u = ((self.x_flue_exit() - x) / self.pocket_length).clamp(0.0, 1.0);
            let s = u * u * (3.0 - 2.0 * u);
            -r + s * (y_floor_flue + r)
        } else {
            -r
        };
        circular_band_area(r, y_floor, y_ceil).min(full)
    }

    /// Equivalent circular radius `sqrt(A / pi)` at axial station `x`.
    #[must_use]
    pub fn equivalent_radius(&self, x: f64, include_chord: bool) -> f64 {
        (self.bore_area(x, include_chord) / PI).sqrt()
    }

    /// Gas state at axial station `x` along the bore (`room_air` vs warm breath).
    #[must_use]
    pub fn medium(&self, x: f64, room_air: bool) -> Gas {
        if room_air {
            Gas::room()
        } else {
            Gas::breath_at(x / self.length)
        }
    }
}

/// Area of the circular band `{ (y, z) : y^2 + z^2 <= r^2, y_lo <= y <= y_hi }`.
#[must_use]
pub fn circular_band_area(r: f64, y_lo: f64, y_hi: f64) -> f64 {
    let a = y_lo.clamp(-r, r);
    let b = y_hi.clamp(-r, r);
    if b <= a {
        return 0.0;
    }
    let antideriv = |y: f64| -> f64 {
        let s = (r * r - y * y).max(0.0).sqrt();
        y * s + r * r * (y / r).clamp(-1.0, 1.0).asin()
    };
    antideriv(b) - antideriv(a)
}

/// One playable Irish D tin whistle fingering entry.
///
/// Bit `i` in `open_mask` (`0..6`) = `1` means `hole-(i+1)` is OPEN (`0` = hole-01
/// nearest foot end, `5` = hole-06 nearest mouth). `nominal_pressure_pa` is a
/// suggested player blowing pressure for clicking a note; the solver NEVER uses
/// `nominal_hz` — every pitch emerges solely from the bore + jet + labium physics.
#[derive(Clone, Copy, Debug)]
pub struct Fingering {
    pub name: &'static str,
    pub register: u8,
    pub open_mask: u32,
    pub nominal_pressure_pa: f64,
    pub nominal_hz: f64,
}

/// Standard 2-octave Clare D Tin Whistle fingering table (15 notes: D5–C#6 in
/// register 1 including cross-fingered C6, and D6–B6 in register 2 including
/// overblown D6c and clean vented D6).
pub const FINGERINGS: [Fingering; 15] = [
    // Register 1 (First Octave: D5 .. C#6)
    Fingering { name: "D5",  register: 1, open_mask: 0b00_0000, nominal_pressure_pa:  92.0, nominal_hz:  587.33 },
    Fingering { name: "E5",  register: 1, open_mask: 0b00_0001, nominal_pressure_pa: 105.0, nominal_hz:  659.26 },
    Fingering { name: "F♯5", register: 1, open_mask: 0b00_0011, nominal_pressure_pa: 118.0, nominal_hz:  739.99 },
    Fingering { name: "G5",  register: 1, open_mask: 0b00_0111, nominal_pressure_pa: 132.0, nominal_hz:  783.99 },
    Fingering { name: "A5",  register: 1, open_mask: 0b00_1111, nominal_pressure_pa: 150.0, nominal_hz:  880.00 },
    Fingering { name: "B5",  register: 1, open_mask: 0b01_1111, nominal_pressure_pa: 172.0, nominal_hz:  987.77 },
    Fingering { name: "C6",  register: 1, open_mask: 0b10_0111, nominal_pressure_pa: 185.0, nominal_hz: 1046.50 }, // cross-fingered OXXOOO
    Fingering { name: "C♯6", register: 1, open_mask: 0b11_1111, nominal_pressure_pa: 200.0, nominal_hz: 1108.73 },
    // Register 2 (Second Octave: D6 .. B6 — emerged purely by overblowing / venting!)
    Fingering { name: "D6",  register: 2, open_mask: 0b10_0000, nominal_pressure_pa: 320.0, nominal_hz: 1174.66 }, // Davies 2006 clean D6 (hole 6 open)
    Fingering { name: "D6c", register: 2, open_mask: 0b00_0000, nominal_pressure_pa: 440.0, nominal_hz: 1174.66 }, // All-closed overblown D6
    Fingering { name: "E6",  register: 2, open_mask: 0b00_0001, nominal_pressure_pa: 540.0, nominal_hz: 1318.51 },
    Fingering { name: "F♯6", register: 2, open_mask: 0b00_0011, nominal_pressure_pa: 680.0, nominal_hz: 1479.98 },
    Fingering { name: "G6",  register: 2, open_mask: 0b00_0111, nominal_pressure_pa: 820.0, nominal_hz: 1567.98 },
    Fingering { name: "A6",  register: 2, open_mask: 0b00_1111, nominal_pressure_pa: 1020.0, nominal_hz: 1760.00 },
    Fingering { name: "B6",  register: 2, open_mask: 0b01_1111, nominal_pressure_pa: 1260.0, nominal_hz: 1975.53 },
];

#[must_use]
pub fn fingering(index: usize) -> Option<Fingering> {
    FINGERINGS.get(index).copied()
}
