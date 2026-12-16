//! Exact 3D CSG (`Frep`) geometry of the Clare D Tin Whistle measured by
//! Davies, Pinho & English (2006), ISVR Southampton
//! (`data/instruments/geometry/tinwhistle-clare-d-davies2006/`).
//!
//! Coordinate convention (matching `frames.tsv`):
//! - Origin `(0, 0, 0)`: centre of the rectangular window on the bore axis.
//! - `+x`: along the bore axis toward the open foot end (`+267.3 mm`).
//! - `+y`: upward toward the top tone holes, window, and `25°` beveled labium.
//! - `+z`: lateral across the `8.0 mm` window and windway width.
//!
//! Every part — brass tube (`0.30 mm` wall), 6 drilled tone holes, molded
//! plastic fipple body, `24.55 mm` tapered rectangular windway (`2.00 → 1.48 mm`),
//! `5.30 × 8.00 mm` window, `11.0 mm` `25°` beveled labium wedge with flat-chord
//! bore constriction, and `8.0 mm` smoothly tapered upstream pocket — is built
//! from exact `FrepBuilder` primitives so the solid geometry, fluid air cavity,
//! cross-sectional area profile `A(x)`, and cutaway visualizations share one
//! geometric source of truth.

use crate::{BoolOp, BoolStyle, Frep, FrepBuilder, FrepError, NodeId};
use fs_geom::{Point3, Vec3};
use fs_math::det;
use std::f64::consts::FRAC_PI_2;

/// Number of drilled finger holes on a standard 6-hole Irish tin whistle.
pub const TIN_WHISTLE_HOLES: usize = 6;

/// One drilled circular tone hole in the brass tube wall.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ToneHoleSpec {
    /// 1-based Davies 2006 hole number (`1` nearest open end .. `6` nearest mouth).
    pub index: u8,
    /// Axial center from window center `[m]`.
    pub x_from_window_m: f64,
    /// Measured average diameter `[m]`.
    pub diameter_m: f64,
}

/// Complete measured geometric specification of a Clare D Tin Whistle (all SI `[m]` / `[rad]`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ClareDTinWhistleSpec {
    /// Bore inner radius (`12.2 mm / 2 = 6.10 mm`).
    pub bore_radius_m: f64,
    /// Brass tube outer radius (`12.8 mm / 2 = 6.40 mm`).
    pub brass_outer_radius_m: f64,
    /// Brass wall thickness (`0.30 mm`, also the exact tone-hole chimney length).
    pub wall_thickness_m: f64,
    /// Brass tube physical length (`259.0 mm`).
    pub brass_length_m: f64,
    /// Length of brass tube inserted into the plastic mouthpiece collar (`24.5 mm`).
    pub brass_inserted_length_m: f64,
    /// Molded plastic mouthpiece body length (`59.0 mm`).
    pub mouthpiece_length_m: f64,
    /// Acoustic resonator length from window center to open foot end (`267.3 mm`).
    pub resonator_length_m: f64,
    /// Six drilled tone holes ordered from open end (`hole-01`) to mouth (`hole-06`).
    pub holes: [ToneHoleSpec; TIN_WHISTLE_HOLES],
    /// Rectangular flue (windway) lateral width (`8.0 mm`).
    pub flue_width_m: f64,
    /// Rectangular flue depth at the beak entry (`2.00 mm`).
    pub flue_depth_entry_m: f64,
    /// Rectangular flue depth at the window exit (`1.48 mm`).
    pub flue_depth_exit_m: f64,
    /// Flue channel axial length (`24.55 mm`).
    pub flue_length_m: f64,
    /// Rectangular window axial length / cut-up `W` (`5.30 mm`).
    pub window_length_m: f64,
    /// Rectangular window lateral width `H` (`8.0 mm`).
    pub window_width_m: f64,
    /// Local plastic wall thickness at the window (`2.40 mm`).
    pub window_wall_thickness_m: f64,
    /// Labium wedge lateral width (`8.0 mm`).
    pub wedge_width_m: f64,
    /// Labium wedge upper beveled surface length (`11.0 mm`).
    pub wedge_upper_length_m: f64,
    /// Labium wedge bevel angle to bore axis (`25° = 0.436332313 rad`).
    pub wedge_angle_rad: f64,
    /// Upstream dead-end pocket length beyond the flue exit (`8.0 mm`).
    pub pocket_length_m: f64,
    /// Labium vertical offset `y0` relative to the jet centerline `[m]`.
    /// Near-zero (`0.02 mm`) reflects the molded fipple symmetry; positive shifts
    /// the labium tip upward toward the outside of the window.
    pub labium_offset_m: f64,
}

impl ClareDTinWhistleSpec {
    /// Exact measured Clare D Tin Whistle from Davies, Pinho & English (2006),
    /// ISVR Southampton (`data/instruments/geometry/tinwhistle-clare-d-davies2006/dimensions.tsv`).
    #[must_use]
    pub const fn davies_2006() -> Self {
        let l = 0.2673;
        Self {
            bore_radius_m: 0.00610,
            brass_outer_radius_m: 0.00640,
            wall_thickness_m: 0.00030,
            brass_length_m: 0.2590,
            brass_inserted_length_m: 0.0245,
            mouthpiece_length_m: 0.0590,
            resonator_length_m: l,
            holes: [
                ToneHoleSpec {
                    index: 1,
                    x_from_window_m: l - 0.0377,
                    diameter_m: 0.00661,
                },
                ToneHoleSpec {
                    index: 2,
                    x_from_window_m: l - 0.0627,
                    diameter_m: 0.00660,
                },
                ToneHoleSpec {
                    index: 3,
                    x_from_window_m: l - 0.0812,
                    diameter_m: 0.00497,
                },
                ToneHoleSpec {
                    index: 4,
                    x_from_window_m: l - 0.1042,
                    diameter_m: 0.00545,
                },
                ToneHoleSpec {
                    index: 5,
                    x_from_window_m: l - 0.1273,
                    diameter_m: 0.00603,
                },
                ToneHoleSpec {
                    index: 6,
                    x_from_window_m: l - 0.1470,
                    diameter_m: 0.00494,
                },
            ],
            flue_width_m: 0.0080,
            flue_depth_entry_m: 0.00200,
            flue_depth_exit_m: 0.00148,
            flue_length_m: 0.02455,
            window_length_m: 0.00530,
            window_width_m: 0.0080,
            window_wall_thickness_m: 0.00240,
            wedge_width_m: 0.0080,
            wedge_upper_length_m: 0.0110,
            wedge_angle_rad: 0.436_332_313,
            pocket_length_m: 0.0080,
            labium_offset_m: 0.000_02,
        }
    }

    /// Axial coordinate of the flue exit (`-W/2 = -2.65 mm`).
    #[must_use]
    pub const fn x_flue_exit(&self) -> f64 {
        -0.5 * self.window_length_m
    }

    /// Axial coordinate of the sharp labium tip (`+W/2 = +2.65 mm`).
    #[must_use]
    pub const fn x_labium(&self) -> f64 {
        0.5 * self.window_length_m
    }

    /// Axial coordinate of the flue beak entry (`-27.20 mm`).
    #[must_use]
    pub const fn x_flue_entry(&self) -> f64 {
        self.x_flue_exit() - self.flue_length_m
    }

    /// Axial coordinate of the closed back of the upstream pocket (`-10.65 mm`).
    #[must_use]
    pub const fn x_pocket_back(&self) -> f64 {
        self.x_flue_exit() - self.pocket_length_m
    }

    /// Axial coordinate where the brass tube begins inside the plastic socket (`+8.30 mm`).
    #[must_use]
    pub const fn x_brass_start(&self) -> f64 {
        self.resonator_length_m - self.brass_length_m
    }

    /// Axial coordinate where the plastic mouthpiece collar terminates over the brass (`+32.80 mm`).
    #[must_use]
    pub const fn x_collar_end(&self) -> f64 {
        self.x_brass_start() + self.brass_inserted_length_m
    }

    /// Outer radius of the molded plastic fipple over the window (`8.50 mm`).
    #[must_use]
    pub const fn fipple_outer_radius_m(&self) -> f64 {
        self.bore_radius_m + self.window_wall_thickness_m
    }

    /// Vertical height of the sharp labium edge derived from the `11.0 mm` `25°`
    /// bevel meeting the outer plastic top (`y = r_in + t_win - L_wedge sin(theta)`).
    #[must_use]
    pub fn y_labium(&self) -> f64 {
        self.fipple_outer_radius_m() - self.wedge_upper_length_m * det::sin(self.wedge_angle_rad)
    }

    /// Vertical centerline of the jet exiting the windway (`y_labium - labium_offset`).
    #[must_use]
    pub fn y_jet_center(&self) -> f64 {
        self.y_labium() - self.labium_offset_m
    }

    /// Axial end of the beveled labium ramp on the mouthpiece exterior.
    #[must_use]
    pub fn x_wedge_end(&self) -> f64 {
        self.x_labium() + self.wedge_upper_length_m * det::cos(self.wedge_angle_rad)
    }

    /// Windway vertical height at axial coordinate `x ∈ [x_flue_entry, x_flue_exit]`.
    #[must_use]
    pub fn flue_height_at(&self, x: f64) -> f64 {
        let t = ((x - self.x_flue_entry()) / self.flue_length_m).clamp(0.0, 1.0);
        self.flue_depth_entry_m + t * (self.flue_depth_exit_m - self.flue_depth_entry_m)
    }

    /// Analytical bore cross-sectional area at axial station `x` accounting for:
    /// - the smoothly tapered `8 mm` upstream pocket (`x ∈ [x_pocket_back, x_flue_exit]`),
    /// - the flat-chord labium bore constriction (`x ∈ [x_flue_exit, x_brass_start]`),
    /// - the circular `12.2 mm` brass bore (`x ∈ [x_brass_start, resonator_length]`).
    #[must_use]
    pub fn analytical_bore_area(&self, x: f64) -> f64 {
        let r = self.bore_radius_m;
        let full = std::f64::consts::PI * r * r;
        if x < self.x_pocket_back() || x > self.resonator_length_m {
            return 0.0;
        }
        let y_ceiling = self.bore_ceiling_at(x);
        let y_floor = self.bore_floor_at(x);
        circular_band_area(r, y_floor, y_ceiling).min(full)
    }

    /// Upper chord ceiling `y(x)` of the internal air column.
    #[must_use]
    pub fn bore_ceiling_at(&self, x: f64) -> f64 {
        let r = self.bore_radius_m;
        let y_floor_flue = self.y_jet_center() - 0.5 * self.flue_depth_exit_m;
        let y_lab = self.y_labium();
        if x <= self.x_flue_exit() {
            y_floor_flue.min(r)
        } else if x <= self.x_labium() {
            let t = (x - self.x_flue_exit()) / self.window_length_m;
            (y_floor_flue + t * (y_lab - y_floor_flue)).min(r)
        } else if x < self.x_brass_start() {
            y_lab
        } else {
            r
        }
    }

    /// Lower floor `y(x)` of the internal air column (ramping up across the `8 mm` pocket).
    #[must_use]
    pub fn bore_floor_at(&self, x: f64) -> f64 {
        let r = self.bore_radius_m;
        let y_top_pocket = self.y_jet_center() - 0.5 * self.flue_depth_exit_m;
        if x < self.x_flue_exit() {
            let u = ((self.x_flue_exit() - x) / self.pocket_length_m).clamp(0.0, 1.0);
            // Smooth C1 Hermite closure across the 8 mm upstream pocket.
            let s = u * u * (3.0 - 2.0 * u);
            -r + s * (y_top_pocket + r)
        } else {
            -r
        }
    }
}

/// Area of the region `{ (y, z) : y^2 + z^2 <= r^2, y_lo <= y <= y_hi }`.
#[must_use]
pub fn circular_band_area(r: f64, y_lo: f64, y_hi: f64) -> f64 {
    let a = y_lo.clamp(-r, r);
    let b = y_hi.clamp(-r, r);
    if b <= a {
        return 0.0;
    }
    let antideriv = |y: f64| -> f64 {
        let s = (r * r - y * y).max(0.0).sqrt();
        y * s + r * r * det::asin((y / r).clamp(-1.0, 1.0))
    };
    antideriv(b) - antideriv(a)
}

/// One axial slice sampled directly from the 3D `Frep` air-cavity field.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AxialCrossSectionSample {
    /// Axial coordinate `[m]`.
    pub x_m: f64,
    /// Cross-sectional area `[m^2]` measured by evaluating `air_cavity.value(p) < 0`.
    pub frep_area_m2: f64,
    /// Equivalent circular radius `sqrt(A / pi)` `[m]`.
    pub equivalent_radius_m: f64,
}

/// Complete multi-part FrankenSim `Frep` CSG model of the Clare D Tin Whistle.
#[derive(Debug, Clone)]
pub struct ClareDTinWhistleFrep {
    /// Source specification.
    pub spec: ClareDTinWhistleSpec,
    /// Brass cylindrical tube (`0.30 mm` wall) with all 6 drilled finger holes.
    pub brass_tube: Frep,
    /// Molded plastic fipple mouthpiece with tapered windway, window, `25°` bevel,
    /// chordal bore passage, brass socket, and `8 mm` upstream pocket.
    pub fipple_mouthpiece: Frep,
    /// Union of solid brass tube and plastic fipple mouthpiece.
    pub complete_solid: Frep,
    /// Internal bore acoustic passage (8 mm tapered pocket + flat-chord labium
    /// constriction + circular 12.2 mm brass bore, excluding exterior bevel air).
    pub bore_passage: Frep,
    /// Continuous 3D internal air cavity (pocket + main bore + chordal constriction
    /// + windway + window + 6 tone-hole chimneys).
    pub air_cavity: Frep,
}

/// Build an x-aligned cylinder segment of radius `r` spanning `x ∈ [x0, x1]`.
fn x_cylinder_segment(
    b: &mut FrepBuilder,
    x0: f64,
    x1: f64,
    radius: f64,
) -> Result<NodeId, FrepError> {
    let cyl_z = b.cylinder(Point3::new(0.0, 0.0, 0.0), radius)?;
    let cyl_x = b.rotate(cyl_z, Vec3::new(0.0, 1.0, 0.0), FRAC_PI_2)?;
    let left = b.half_space(Vec3::new(-1.0, 0.0, 0.0), -x0)?;
    let right = b.half_space(Vec3::new(1.0, 0.0, 0.0), x1)?;
    let slab = b.boolean(BoolOp::Intersect, BoolStyle::Hard, left, right)?;
    b.boolean(BoolOp::Intersect, BoolStyle::Hard, cyl_x, slab)
}

/// Half-space whose interior (`f < 0`) is the region below the line through `(xa, ya)`
/// with slope `dy/dx = slope` (`y < ya + slope * (x - xa)`).
fn below_line_xy(
    b: &mut FrepBuilder,
    xa: f64,
    ya: f64,
    slope: f64,
) -> Result<NodeId, FrepError> {
    let norm = slope.hypot(1.0);
    let normal = Vec3::new(-slope / norm, 1.0 / norm, 0.0);
    let offset = (ya - slope * xa) / norm;
    b.half_space(normal, offset)
}

/// Half-space whose interior (`f < 0`) is the region above the line through `(xa, ya)`
/// with slope `dy/dx = slope` (`y > ya + slope * (x - xa)`).
fn above_line_xy(
    b: &mut FrepBuilder,
    xa: f64,
    ya: f64,
    slope: f64,
) -> Result<NodeId, FrepError> {
    let norm = slope.hypot(1.0);
    let normal = Vec3::new(slope / norm, -1.0 / norm, 0.0);
    let offset = -(ya - slope * xa) / norm;
    b.half_space(normal, offset)
}

/// Vertical drill cylinder along `+y` at `(x_center, y >= 0, z = 0)`.
fn top_tone_hole_drill(
    b: &mut FrepBuilder,
    x_center: f64,
    radius: f64,
    y_min: f64,
    y_max: f64,
) -> Result<NodeId, FrepError> {
    let cyl_z = b.cylinder(Point3::new(0.0, 0.0, 0.0), radius)?;
    let cyl_y = b.rotate(cyl_z, Vec3::new(1.0, 0.0, 0.0), -FRAC_PI_2)?;
    let moved = b.translate(cyl_y, Vec3::new(x_center, 0.0, 0.0))?;
    let low = b.half_space(Vec3::new(0.0, -1.0, 0.0), -y_min)?;
    let high = b.half_space(Vec3::new(0.0, 1.0, 0.0), y_max)?;
    let slab = b.boolean(BoolOp::Intersect, BoolStyle::Hard, low, high)?;
    b.boolean(BoolOp::Intersect, BoolStyle::Hard, moved, slab)
}

/// Build the tapered rectangular windway cavity (`24.55 mm × 8.0 mm`, `2.00 → 1.48 mm`).
fn build_windway_cavity(b: &mut FrepBuilder, s: &ClareDTinWhistleSpec) -> Result<NodeId, FrepError> {
    let x0 = s.x_flue_entry();
    let x1 = s.x_flue_exit();
    let yj = s.y_jet_center();
    let h0 = 0.5 * s.flue_depth_entry_m;
    let h1 = 0.5 * s.flue_depth_exit_m;
    let slope_top = (h1 - h0) / s.flue_length_m;
    let slope_bot = -slope_top;

    let roof = below_line_xy(b, x1, yj + h1, slope_top)?;
    let floor = above_line_xy(b, x1, yj - h1, slope_bot)?;
    let vert = b.boolean(BoolOp::Intersect, BoolStyle::Hard, roof, floor)?;

    let bounds = b.box_prim(
        Point3::new(0.5 * (x0 + x1), yj, 0.0),
        Vec3::new(0.5 * s.flue_length_m, h0 + 0.001, 0.5 * s.flue_width_m),
    )?;
    b.boolean(BoolOp::Intersect, BoolStyle::Hard, vert, bounds)
}

/// Build the rectangular window opening + `25°` beveled `11.0 mm` labium cutout.
fn build_window_and_bevel_cutout(
    b: &mut FrepBuilder,
    s: &ClareDTinWhistleSpec,
) -> Result<NodeId, FrepError> {
    let r_out = s.fipple_outer_radius_m();
    let y_lab = s.y_labium();
    let x_exit = s.x_flue_exit();
    let x_lab = s.x_labium();
    let x_end = s.x_wedge_end();

    // Rectangular mouth shaft from the bore ceiling up past the mouthpiece roof.
    let win_y0 = y_lab - 0.0015;
    let win_y1 = r_out + 0.002;
    let window_box = b.box_prim(
        Point3::new(0.0, 0.5 * (win_y0 + win_y1), 0.0),
        Vec3::new(
            0.5 * s.window_length_m,
            0.5 * (win_y1 - win_y0),
            0.5 * s.window_width_m,
        ),
    )?;

    // 25° beveled labium wedge cutout extending 11.0 mm along the upper surface.
    let slope = det::tan(s.wedge_angle_rad);
    let above_bevel = above_line_xy(b, x_lab, y_lab, slope)?;
    let bevel_box = b.box_prim(
        Point3::new(0.5 * (x_lab + x_end + 0.001), 0.5 * (y_lab + win_y1), 0.0),
        Vec3::new(
            0.5 * (x_end - x_lab + 0.001),
            0.5 * (win_y1 - y_lab) + 0.001,
            0.5 * s.wedge_width_m,
        ),
    )?;
    let bevel = b.boolean(BoolOp::Intersect, BoolStyle::Hard, above_bevel, bevel_box)?;

    // Ensure the windway exit meets the window without a solid septum.
    let exit_bridge = b.box_prim(
        Point3::new(x_exit + 0.0005, s.y_jet_center(), 0.0),
        Vec3::new(0.0006, 0.5 * s.flue_depth_exit_m, 0.5 * s.flue_width_m),
    )?;
    let wb = b.boolean(BoolOp::Union, BoolStyle::Hard, window_box, bevel)?;
    b.boolean(BoolOp::Union, BoolStyle::Hard, wb, exit_bridge)
}

/// Build the internal bore cavity including the `8 mm` tapered upstream pocket
/// and flat-chord labium constriction.
fn build_bore_and_pocket_cavity(
    b: &mut FrepBuilder,
    s: &ClareDTinWhistleSpec,
) -> Result<NodeId, FrepError> {
    let r = s.bore_radius_m;
    let x_back = s.x_pocket_back();
    let x_exit = s.x_flue_exit();
    let x_brass = s.x_brass_start();
    let y_floor_flue = s.y_jet_center() - 0.5 * s.flue_depth_exit_m;
    let y_lab = s.y_labium();

    // Main circular brass bore from x_brass_start to open foot.
    let main_bore = x_cylinder_segment(b, x_brass, s.resonator_length_m, r)?;

    // Mouthpiece bore under the window and labium, clipped at the top by the
    // flat chord of the molded labium underside (`y <= y_labium`) all the way
    // to the brass socket start so the 25° plastic wedge stays solid throughout.
    let head_cyl = x_cylinder_segment(b, x_exit, x_brass + 0.0005, r)?;
    let chord_ceil = b.half_space(Vec3::new(0.0, 1.0, 0.0), y_lab)?;
    let head_bore = b.boolean(BoolOp::Intersect, BoolStyle::Hard, head_cyl, chord_ceil)?;

    // Upstream 8.0 mm tapered pocket beneath the flue channel.
    let pocket_cyl = x_cylinder_segment(b, x_back, x_exit + 0.0002, r)?;
    let pocket_ceil = b.half_space(Vec3::new(0.0, 1.0, 0.0), y_floor_flue)?;
    let pocket_slope = (-r - y_floor_flue) / s.pocket_length_m;
    let pocket_ramp = above_line_xy(b, x_back, y_floor_flue, pocket_slope)?;
    let pocket_a = b.boolean(BoolOp::Intersect, BoolStyle::Hard, pocket_cyl, pocket_ceil)?;
    let pocket = b.boolean(BoolOp::Intersect, BoolStyle::Hard, pocket_a, pocket_ramp)?;

    let body = b.boolean(BoolOp::Union, BoolStyle::Hard, main_bore, head_bore)?;
    b.boolean(BoolOp::Union, BoolStyle::Hard, body, pocket)
}

/// Build the outer solid profile of the molded plastic fipple mouthpiece
/// (collar + sculpted beak taper).
fn build_fipple_outer_solid(
    b: &mut FrepBuilder,
    s: &ClareDTinWhistleSpec,
) -> Result<NodeId, FrepError> {
    let r_out = s.fipple_outer_radius_m();
    let x_entry = s.x_flue_entry();
    let x_exit = s.x_flue_exit();
    let x_collar = s.x_collar_end();

    // Cylindrical body over the collar, labium, window, and back to the beak tip.
    let body = x_cylinder_segment(b, x_entry, x_collar, r_out)?;

    // Sculpted upper beak bevel tapering cleanly toward the player's lips.
    let beak_top_slope = (r_out - (s.y_jet_center() + 0.5 * s.flue_depth_entry_m + 0.0014))
        / (x_exit - x_entry);
    let top_cut = below_line_xy(b, x_exit, r_out, beak_top_slope)?;

    // Sculpted lower chin curve tapering toward the beak tip for comfortable embouchure.
    let chin_tip_y = s.y_jet_center() - 0.5 * s.flue_depth_entry_m - 0.0022;
    let chin_slope = (-r_out - chin_tip_y) / (x_exit - x_entry);
    let bot_cut = above_line_xy(b, x_exit, -r_out, chin_slope)?;

    // Smoothly blend the upper beak plane with the cylindrical collar (C1 fillet).
    let shaped_top = b.boolean(
        BoolOp::Intersect,
        BoolStyle::Blend { radius: 0.0015 },
        body,
        top_cut,
    )?;
    b.boolean(
        BoolOp::Intersect,
        BoolStyle::Blend { radius: 0.0015 },
        shaped_top,
        bot_cut,
    )
}

/// Build the hollow brass tube minus all 6 measured tone holes.
fn build_brass_tube_node(
    b: &mut FrepBuilder,
    s: &ClareDTinWhistleSpec,
) -> Result<NodeId, FrepError> {
    let outer = x_cylinder_segment(
        b,
        s.x_brass_start(),
        s.resonator_length_m,
        s.brass_outer_radius_m,
    )?;
    let inner = x_cylinder_segment(
        b,
        s.x_brass_start() - 0.001,
        s.resonator_length_m + 0.001,
        s.bore_radius_m,
    )?;
    let mut tube = b.boolean(BoolOp::Difference, BoolStyle::Hard, outer, inner)?;
    for hole in &s.holes {
        let drill = top_tone_hole_drill(
            b,
            hole.x_from_window_m,
            0.5 * hole.diameter_m,
            0.0,
            s.brass_outer_radius_m + 0.002,
        )?;
        tube = b.boolean(BoolOp::Difference, BoolStyle::Hard, tube, drill)?;
    }
    Ok(tube)
}

/// Build the molded plastic fipple mouthpiece solid with every internal cavity subtracted.
fn build_fipple_node(
    b: &mut FrepBuilder,
    s: &ClareDTinWhistleSpec,
) -> Result<NodeId, FrepError> {
    let outer = build_fipple_outer_solid(b, s)?;
    let brass_socket = x_cylinder_segment(
        b,
        s.x_brass_start(),
        s.x_collar_end() + 0.001,
        s.brass_outer_radius_m,
    )?;
    let bore_pocket = build_bore_and_pocket_cavity(b, s)?;
    let windway = build_windway_cavity(b, s)?;
    let window_bevel = build_window_and_bevel_cutout(b, s)?;

    let c1 = b.boolean(BoolOp::Union, BoolStyle::Hard, brass_socket, bore_pocket)?;
    let c2 = b.boolean(BoolOp::Union, BoolStyle::Hard, c1, windway)?;
    let cutouts = b.boolean(BoolOp::Union, BoolStyle::Hard, c2, window_bevel)?;
    b.boolean(BoolOp::Difference, BoolStyle::Hard, outer, cutouts)
}

impl ClareDTinWhistleFrep {
    /// Construct all FrankenSim `Frep` CSG DAGs for the given tin whistle specification.
    ///
    /// # Errors
    /// Propagates [`FrepError`] if any dimension is non-finite or non-positive.
    pub fn build(spec: ClareDTinWhistleSpec) -> Result<Self, FrepError> {
        let brass_tube = {
            let mut b = FrepBuilder::new();
            let root = build_brass_tube_node(&mut b, &spec)?;
            b.finish(root)?
        };
        let fipple_mouthpiece = {
            let mut b = FrepBuilder::new();
            let root = build_fipple_node(&mut b, &spec)?;
            b.finish(root)?
        };
        let complete_solid = {
            let mut b = FrepBuilder::new();
            let tube = build_brass_tube_node(&mut b, &spec)?;
            let fipple = build_fipple_node(&mut b, &spec)?;
            let root = b.boolean(BoolOp::Union, BoolStyle::Hard, tube, fipple)?;
            b.finish(root)?
        };
        let bore_passage = {
            let mut b = FrepBuilder::new();
            let root = build_bore_and_pocket_cavity(&mut b, &spec)?;
            b.finish(root)?
        };
        let air_cavity = {
            let mut b = FrepBuilder::new();
            let bore_pocket = build_bore_and_pocket_cavity(&mut b, &spec)?;
            let windway = build_windway_cavity(&mut b, &spec)?;
            let window = build_window_and_bevel_cutout(&mut b, &spec)?;
            let mut fluid = b.boolean(BoolOp::Union, BoolStyle::Hard, bore_pocket, windway)?;
            fluid = b.boolean(BoolOp::Union, BoolStyle::Hard, fluid, window)?;
            for hole in &spec.holes {
                let chimney = top_tone_hole_drill(
                    &mut b,
                    hole.x_from_window_m,
                    0.5 * hole.diameter_m,
                    spec.bore_radius_m - 0.001,
                    spec.brass_outer_radius_m,
                )?;
                fluid = b.boolean(BoolOp::Union, BoolStyle::Hard, fluid, chimney)?;
            }
            b.finish(fluid)?
        };
        Ok(Self {
            spec,
            brass_tube,
            fipple_mouthpiece,
            complete_solid,
            bore_passage,
            air_cavity,
        })
    }

    /// Construct the default Davies, Pinho & English (2006) Clare D Tin Whistle.
    ///
    /// # Errors
    /// Propagates [`FrepError`] on any unexpected construction failure.
    pub fn davies_2006() -> Result<Self, FrepError> {
        Self::build(ClareDTinWhistleSpec::davies_2006())
    }

    /// Integrate the internal bore cross-sectional area at axial station `x` directly by
    /// sampling the 3D `bore_passage` CSG field over a `grid × grid` box covering
    /// the bore diameter.
    #[must_use]
    pub fn sample_bore_cross_section(&self, x_m: f64, grid: usize) -> AxialCrossSectionSample {
        let n = grid.max(8);
        let r = self.spec.bore_radius_m;
        let span = 2.0 * r;
        let step = span / n as f64;
        let cell_area = step * step;
        let mut inside = 0usize;
        for iy in 0..n {
            let y = -r + (iy as f64 + 0.5) * step;
            for iz in 0..n {
                let z = -r + (iz as f64 + 0.5) * step;
                if self.bore_passage.value(Point3::new(x_m, y, z)) < 0.0 {
                    inside += 1;
                }
            }
        }
        let frep_area_m2 = inside as f64 * cell_area;
        let equivalent_radius_m = (frep_area_m2 / std::f64::consts::PI).sqrt();
        AxialCrossSectionSample {
            x_m,
            frep_area_m2,
            equivalent_radius_m,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn davies_2006_frep_builds_and_verifies_all_parts() {
        let whistle = ClareDTinWhistleFrep::davies_2006().expect("Clare D Frep should build");
        let s = whistle.spec;

        // 1. Labium tip geometry matches 11 mm 25 deg bevel meeting 8.50 mm top surface.
        let y_lab = s.y_labium();
        assert!((y_lab - 0.003_851_2).abs() < 1e-4, "y_labium={y_lab}");
        assert!((s.x_wedge_end() - 0.012_619_4).abs() < 1e-4);

        // 2. Point inside the cylindrical brass tube wall (away from holes) is solid brass, not air.
        let p_brass = Point3::new(0.080, 0.00625, 0.0);
        assert!(
            whistle.brass_tube.value(p_brass) < 0.0,
            "expected solid brass wall at {p_brass:?}"
        );
        assert!(
            whistle.air_cavity.value(p_brass) > 0.0,
            "solid brass wall must be outside air cavity"
        );

        // 3. Bore center is inside air cavity and outside both solids.
        let p_bore = Point3::new(0.100, 0.0, 0.0);
        assert!(whistle.air_cavity.value(p_bore) < 0.0);
        assert!(whistle.complete_solid.value(p_bore) > 0.0);

        // 4. Every one of the 6 drilled tone holes punches cleanly through the top brass wall
        //    and leaves the bottom wall intact.
        for hole in &s.holes {
            let p_top_hole = Point3::new(hole.x_from_window_m, 0.00625, 0.0);
            let p_bottom_wall = Point3::new(hole.x_from_window_m, -0.00625, 0.0);
            assert!(
                whistle.brass_tube.value(p_top_hole) > 0.0,
                "hole {} top center must be drilled open",
                hole.index
            );
            assert!(
                whistle.air_cavity.value(p_top_hole) < 0.0,
                "hole {} chimney must be part of air cavity",
                hole.index
            );
            assert!(
                whistle.brass_tube.value(p_bottom_wall) < 0.0,
                "hole {} must NOT drill through the bottom brass wall",
                hole.index
            );
        }

        // 5. Tapered windway is open air at both entry (2.00 mm) and exit (1.48 mm),
        //    and plastic fipple surrounds it above and below.
        let p_flue_in = Point3::new(s.x_flue_entry() + 0.002, s.y_jet_center(), 0.0);
        let p_flue_out = Point3::new(s.x_flue_exit() - 0.001, s.y_jet_center(), 0.0);
        let p_fipple_roof = Point3::new(s.x_flue_exit() - 0.002, s.y_jet_center() + 0.0016, 0.0);
        assert!(whistle.air_cavity.value(p_flue_in) < 0.0);
        assert!(whistle.fipple_mouthpiece.value(p_flue_in) > 0.0);
        assert!(whistle.air_cavity.value(p_flue_out) < 0.0);
        assert!(whistle.fipple_mouthpiece.value(p_flue_out) > 0.0);
        assert!(whistle.fipple_mouthpiece.value(p_fipple_roof) < 0.0);

        // 6. Rectangular window is open air at x = 0, y = 6.0 mm, z = 0; plastic cheek walls sit at |z| = 5.0 mm.
        let p_win = Point3::new(0.0, 0.0060, 0.0);
        let p_cheek = Point3::new(0.0, 0.0050, 0.0055);
        assert!(whistle.air_cavity.value(p_win) < 0.0);
        assert!(whistle.fipple_mouthpiece.value(p_win) > 0.0);
        assert!(whistle.fipple_mouthpiece.value(p_cheek) < 0.0);

        // 7. 25 deg beveled labium: point just below the ramp is solid plastic; point just above is air.
        let x_mid_ramp = s.x_labium() + 0.005;
        let y_ramp = y_lab + 0.005 * s.wedge_angle_rad.tan();
        assert!(
            whistle
                .fipple_mouthpiece
                .value(Point3::new(x_mid_ramp, y_ramp - 0.0005, 0.0))
                < 0.0
        );
        assert!(
            whistle
                .fipple_mouthpiece
                .value(Point3::new(x_mid_ramp, y_ramp + 0.0005, 0.0))
                > 0.0
        );

        // 8. Upstream 8 mm pocket is open air at x = -5 mm, y = 0 and solid plastic behind -10.65 mm.
        assert!(whistle.air_cavity.value(Point3::new(-0.005, 0.0, 0.0)) < 0.0);
        assert!(whistle.fipple_mouthpiece.value(Point3::new(-0.015, 0.0, 0.0)) < 0.0);

        // 9. Cross-section integration of the 3D Frep air cavity agrees with the circular bore area
        //    AND proves the flat-chord labium constriction reduces bore area under the wedge.
        let main_slice = whistle.sample_bore_cross_section(0.100, 48);
        let labium_slice = whistle.sample_bore_cross_section(s.x_labium() + 0.0005, 48);
        let exact_main = std::f64::consts::PI * s.bore_radius_m * s.bore_radius_m;
        assert!(
            (main_slice.frep_area_m2 - exact_main).abs() / exact_main < 0.02,
            "Frep main bore area {} vs exact {}",
            main_slice.frep_area_m2,
            exact_main
        );
        assert!(
            labium_slice.frep_area_m2 < 0.92 * main_slice.frep_area_m2,
            "chordal labium constriction must reduce bore area: {} vs {}",
            labium_slice.frep_area_m2,
            main_slice.frep_area_m2
        );
    }
}
