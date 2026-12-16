//! Exact 3D CSG F-rep DAG of the Clare D Tin Whistle inside `fs-whistle-live`,
//! mirroring `fs-rep-frep::tin_whistle` bit-for-bit in structure so the live
//! WASM engine, native tests, and Three.js cutaway share the exact same CSG
//! solid & fluid-cavity representation (zero external crate dependencies).

use crate::geometry::WhistleGeometry;
use std::f64::consts::FRAC_PI_2;

#[derive(Clone, Copy, Debug)]
pub struct Point3 {
    pub x: f64,
    pub y: f64,
    pub z: f64,
}

#[derive(Clone, Copy, Debug)]
pub struct Vec3 {
    pub x: f64,
    pub y: f64,
    pub z: f64,
}

impl Point3 {
    #[must_use]
    pub const fn new(x: f64, y: f64, z: f64) -> Self {
        Self { x, y, z }
    }
    #[must_use]
    fn delta_from(self, other: Self) -> Vec3 {
        Vec3::new(self.x - other.x, self.y - other.y, self.z - other.z)
    }
}

impl Vec3 {
    #[must_use]
    pub const fn new(x: f64, y: f64, z: f64) -> Self {
        Self { x, y, z }
    }
    #[must_use]
    fn dot(self, other: Self) -> f64 {
        self.x * other.x + self.y * other.y + self.z * other.z
    }
    #[must_use]
    fn norm(self) -> f64 {
        (self.x * self.x + self.y * self.y + self.z * self.z).sqrt()
    }
    #[must_use]
    fn unit(self) -> Self {
        let n = self.norm();
        Self::new(self.x / n, self.y / n, self.z / n)
    }
}

#[derive(Clone, Copy, Debug)]
struct NodeId(u32);

#[derive(Clone, Copy, Debug)]
enum BoolOp {
    Union,
    Intersect,
    Difference,
}

#[derive(Clone, Copy, Debug)]
enum BoolStyle {
    Hard,
    Blend { radius: f64 },
}

#[derive(Clone, Copy, Debug)]
enum Node {
    HalfSpace { normal: Vec3, offset: f64 },
    BoxPrim { center: Point3, half: Vec3 },
    Cylinder { center: Point3, radius: f64 },
    Translate { child: NodeId, offset: Vec3 },
    Rotate { child: NodeId, axis: Vec3, angle: f64 },
    Bool { op: BoolOp, style: BoolStyle, a: NodeId, b: NodeId },
}

#[derive(Clone, Debug)]
pub struct FrepDag {
    nodes: Vec<Node>,
    root: NodeId,
}

fn rotate_vec(v: Vec3, axis: Vec3, angle: f64) -> Vec3 {
    let (s, c) = angle.sin_cos();
    let kv = Vec3::new(
        axis.y * v.z - axis.z * v.y,
        axis.z * v.x - axis.x * v.z,
        axis.x * v.y - axis.y * v.x,
    );
    let kd = axis.dot(v);
    Vec3::new(
        v.x * c + kv.x * s + axis.x * kd * (1.0 - c),
        v.y * c + kv.y * s + axis.y * kd * (1.0 - c),
        v.z * c + kv.z * s + axis.z * kd * (1.0 - c),
    )
}

#[inline]
fn smin(a: f64, b: f64, r: f64) -> f64 {
    let h = (r - (a - b).abs()).max(0.0) / r;
    a.min(b) - r * h * h * 0.25
}

impl FrepDag {
    #[must_use]
    pub fn value(&self, p: Point3) -> f64 {
        self.value_at(self.root, p)
    }

    fn value_at(&self, id: NodeId, p: Point3) -> f64 {
        match self.nodes[id.0 as usize] {
            Node::HalfSpace { normal, offset } => {
                normal.dot(Vec3::new(p.x, p.y, p.z)) - offset
            }
            Node::BoxPrim { center, half } => {
                let d = p.delta_from(center);
                let q = Vec3::new(d.x.abs() - half.x, d.y.abs() - half.y, d.z.abs() - half.z);
                let outside = Vec3::new(q.x.max(0.0), q.y.max(0.0), q.z.max(0.0));
                outside.norm() + q.x.max(q.y).max(q.z).min(0.0)
            }
            Node::Cylinder { center, radius } => {
                let d = p.delta_from(center);
                d.x.hypot(d.y) - radius
            }
            Node::Translate { child, offset } => self.value_at(
                child,
                Point3::new(p.x - offset.x, p.y - offset.y, p.z - offset.z),
            ),
            Node::Rotate { child, axis, angle } => {
                let v = rotate_vec(Vec3::new(p.x, p.y, p.z), axis, -angle);
                self.value_at(child, Point3::new(v.x, v.y, v.z))
            }
            Node::Bool { op, style, a, b } => {
                let (sa, sb, sr) = match op {
                    BoolOp::Union => (1.0, 1.0, 1.0),
                    BoolOp::Intersect => (-1.0, -1.0, -1.0),
                    BoolOp::Difference => (-1.0, 1.0, -1.0),
                };
                let (fa, fb) = (sa * self.value_at(a, p), sb * self.value_at(b, p));
                match style {
                    BoolStyle::Hard => sr * fa.min(fb),
                    BoolStyle::Blend { radius } => sr * smin(fa, fb, radius),
                }
            }
        }
    }
}

struct DagBuilder {
    nodes: Vec<Node>,
}

impl DagBuilder {
    fn new() -> Self {
        Self { nodes: Vec::new() }
    }
    fn push(&mut self, n: Node) -> NodeId {
        self.nodes.push(n);
        NodeId((self.nodes.len() - 1) as u32)
    }
    fn half_space(&mut self, normal: Vec3, offset: f64) -> NodeId {
        self.push(Node::HalfSpace { normal: normal.unit(), offset })
    }
    fn box_prim(&mut self, center: Point3, half: Vec3) -> NodeId {
        self.push(Node::BoxPrim { center, half })
    }
    fn cylinder(&mut self, center: Point3, radius: f64) -> NodeId {
        self.push(Node::Cylinder { center, radius })
    }
    fn translate(&mut self, child: NodeId, offset: Vec3) -> NodeId {
        self.push(Node::Translate { child, offset })
    }
    fn rotate(&mut self, child: NodeId, axis: Vec3, angle: f64) -> NodeId {
        self.push(Node::Rotate { child, axis: axis.unit(), angle })
    }
    fn boolean(&mut self, op: BoolOp, style: BoolStyle, a: NodeId, b: NodeId) -> NodeId {
        self.push(Node::Bool { op, style, a, b })
    }
    fn finish(self, root: NodeId) -> FrepDag {
        FrepDag { nodes: self.nodes, root }
    }
}

fn x_cylinder_segment(b: &mut DagBuilder, x0: f64, x1: f64, radius: f64) -> NodeId {
    let cyl_z = b.cylinder(Point3::new(0.0, 0.0, 0.0), radius);
    let cyl_x = b.rotate(cyl_z, Vec3::new(0.0, 1.0, 0.0), FRAC_PI_2);
    let left = b.half_space(Vec3::new(-1.0, 0.0, 0.0), -x0);
    let right = b.half_space(Vec3::new(1.0, 0.0, 0.0), x1);
    let slab = b.boolean(BoolOp::Intersect, BoolStyle::Hard, left, right);
    b.boolean(BoolOp::Intersect, BoolStyle::Hard, cyl_x, slab)
}

fn below_line_xy(b: &mut DagBuilder, xa: f64, ya: f64, slope: f64) -> NodeId {
    let norm = slope.hypot(1.0);
    b.half_space(Vec3::new(-slope / norm, 1.0 / norm, 0.0), (ya - slope * xa) / norm)
}

fn above_line_xy(b: &mut DagBuilder, xa: f64, ya: f64, slope: f64) -> NodeId {
    let norm = slope.hypot(1.0);
    b.half_space(Vec3::new(slope / norm, -1.0 / norm, 0.0), -(ya - slope * xa) / norm)
}

fn top_tone_hole_drill(b: &mut DagBuilder, x_c: f64, radius: f64, y_min: f64, y_max: f64) -> NodeId {
    let cyl_z = b.cylinder(Point3::new(0.0, 0.0, 0.0), radius);
    let cyl_y = b.rotate(cyl_z, Vec3::new(1.0, 0.0, 0.0), -FRAC_PI_2);
    let moved = b.translate(cyl_y, Vec3::new(x_c, 0.0, 0.0));
    let low = b.half_space(Vec3::new(0.0, -1.0, 0.0), -y_min);
    let high = b.half_space(Vec3::new(0.0, 1.0, 0.0), y_max);
    let slab = b.boolean(BoolOp::Intersect, BoolStyle::Hard, low, high);
    b.boolean(BoolOp::Intersect, BoolStyle::Hard, moved, slab)
}

fn build_windway(b: &mut DagBuilder, g: &WhistleGeometry) -> NodeId {
    let x0 = g.x_flue_entry();
    let x1 = g.x_flue_exit();
    let yj = g.y_jet_center();
    let h0 = 0.5 * g.flue_depth_entry;
    let h1 = 0.5 * g.flue_depth_exit;
    let slope_top = (h1 - h0) / g.flue_length;
    let roof = below_line_xy(b, x1, yj + h1, slope_top);
    let floor = above_line_xy(b, x1, yj - h1, -slope_top);
    let vert = b.boolean(BoolOp::Intersect, BoolStyle::Hard, roof, floor);
    let bounds = b.box_prim(
        Point3::new(0.5 * (x0 + x1), yj, 0.0),
        Vec3::new(0.5 * g.flue_length, h0 + 0.001, 0.5 * g.flue_width),
    );
    b.boolean(BoolOp::Intersect, BoolStyle::Hard, vert, bounds)
}

fn build_window_bevel(b: &mut DagBuilder, g: &WhistleGeometry) -> NodeId {
    let r_out = g.fipple_outer_radius();
    let y_lab = g.y_labium();
    let x_exit = g.x_flue_exit();
    let x_lab = g.x_labium();
    let x_end = g.x_wedge_end();
    let win_y0 = y_lab - 0.0015;
    let win_y1 = r_out + 0.002;
    let window_box = b.box_prim(
        Point3::new(0.0, 0.5 * (win_y0 + win_y1), 0.0),
        Vec3::new(0.5 * g.window_length, 0.5 * (win_y1 - win_y0), 0.5 * g.window_width),
    );
    let slope = g.wedge_angle_rad.tan();
    let above_bevel = above_line_xy(b, x_lab, y_lab, slope);
    let bevel_box = b.box_prim(
        Point3::new(0.5 * (x_lab + x_end + 0.001), 0.5 * (y_lab + win_y1), 0.0),
        Vec3::new(0.5 * (x_end - x_lab + 0.001), 0.5 * (win_y1 - y_lab) + 0.001, 0.5 * g.wedge_width),
    );
    let bevel = b.boolean(BoolOp::Intersect, BoolStyle::Hard, above_bevel, bevel_box);
    let exit_bridge = b.box_prim(
        Point3::new(x_exit + 0.0005, g.y_jet_center(), 0.0),
        Vec3::new(0.0006, 0.5 * g.flue_depth_exit, 0.5 * g.flue_width),
    );
    let wb = b.boolean(BoolOp::Union, BoolStyle::Hard, window_box, bevel);
    b.boolean(BoolOp::Union, BoolStyle::Hard, wb, exit_bridge)
}

fn build_bore_pocket(b: &mut DagBuilder, g: &WhistleGeometry) -> NodeId {
    let r = g.bore_radius;
    let x_back = g.x_pocket_back();
    let x_exit = g.x_flue_exit();
    let x_brass = g.x_brass_start();
    let y_floor_flue = g.y_jet_center() - 0.5 * g.flue_depth_exit;
    let y_lab = g.y_labium();

    let main_bore = x_cylinder_segment(b, x_brass, g.length, r);
    // Flat chordal underside of the molded labium wedge stays flat at y <= y_labium
    // from the flue exit to x_brass_start (Davies 2006: "reduced locally by the chord
    // of the flat wedge surface"), guaranteeing a solid 25° wedge above the bore.
    let head_cyl = x_cylinder_segment(b, x_exit, x_brass + 0.0005, r);
    let chord_ceil = b.half_space(Vec3::new(0.0, 1.0, 0.0), y_lab);
    let head_bore = b.boolean(BoolOp::Intersect, BoolStyle::Hard, head_cyl, chord_ceil);

    let pocket_cyl = x_cylinder_segment(b, x_back, x_exit + 0.0002, r);
    let pocket_ceil = b.half_space(Vec3::new(0.0, 1.0, 0.0), y_floor_flue);
    let pocket_slope = (-r - y_floor_flue) / g.pocket_length;
    let pocket_ramp = above_line_xy(b, x_back, y_floor_flue, pocket_slope);
    let pocket_a = b.boolean(BoolOp::Intersect, BoolStyle::Hard, pocket_cyl, pocket_ceil);
    let pocket = b.boolean(BoolOp::Intersect, BoolStyle::Hard, pocket_a, pocket_ramp);

    let body = b.boolean(BoolOp::Union, BoolStyle::Hard, main_bore, head_bore);
    b.boolean(BoolOp::Union, BoolStyle::Hard, body, pocket)
}

fn build_fipple_outer(b: &mut DagBuilder, g: &WhistleGeometry) -> NodeId {
    let r_out = g.fipple_outer_radius();
    let x_entry = g.x_flue_entry();
    let x_exit = g.x_flue_exit();
    let x_collar = g.x_collar_end();
    let body = x_cylinder_segment(b, x_entry, x_collar, r_out);
    let beak_top_slope =
        (r_out - (g.y_jet_center() + 0.5 * g.flue_depth_entry + 0.0014)) / (x_exit - x_entry);
    let top_cut = below_line_xy(b, x_exit, r_out, beak_top_slope);
    let chin_tip_y = g.y_jet_center() - 0.5 * g.flue_depth_entry - 0.0022;
    let chin_slope = (-r_out - chin_tip_y) / (x_exit - x_entry);
    let bot_cut = above_line_xy(b, x_exit, -r_out, chin_slope);
    let shaped_top = b.boolean(BoolOp::Intersect, BoolStyle::Blend { radius: 0.0015 }, body, top_cut);
    b.boolean(BoolOp::Intersect, BoolStyle::Blend { radius: 0.0015 }, shaped_top, bot_cut)
}

/// Complete 3D CSG solid & fluid cavity representation of the Clare D Tin Whistle.
pub struct WhistleCsg {
    pub brass_tube: FrepDag,
    pub fipple: FrepDag,
    pub air_cavity: FrepDag,
}

impl WhistleCsg {
    #[must_use]
    pub fn build(g: &WhistleGeometry) -> Self {
        let brass_tube = {
            let mut b = DagBuilder::new();
            let outer = x_cylinder_segment(&mut b, g.x_brass_start(), g.length, g.brass_outer_radius);
            let inner = x_cylinder_segment(&mut b, g.x_brass_start() - 0.001, g.length + 0.001, g.bore_radius);
            let mut tube = b.boolean(BoolOp::Difference, BoolStyle::Hard, outer, inner);
            for h in &g.holes {
                let drill = top_tone_hole_drill(&mut b, h.x, h.radius, 0.0, g.brass_outer_radius + 0.002);
                tube = b.boolean(BoolOp::Difference, BoolStyle::Hard, tube, drill);
            }
            b.finish(tube)
        };
        let fipple = {
            let mut b = DagBuilder::new();
            let outer = build_fipple_outer(&mut b, g);
            let socket = x_cylinder_segment(&mut b, g.x_brass_start(), g.x_collar_end() + 0.001, g.brass_outer_radius);
            let bore_p = build_bore_pocket(&mut b, g);
            let wind = build_windway(&mut b, g);
            let win_b = build_window_bevel(&mut b, g);
            let c1 = b.boolean(BoolOp::Union, BoolStyle::Hard, socket, bore_p);
            let c2 = b.boolean(BoolOp::Union, BoolStyle::Hard, c1, wind);
            let cutouts = b.boolean(BoolOp::Union, BoolStyle::Hard, c2, win_b);
            let root = b.boolean(BoolOp::Difference, BoolStyle::Hard, outer, cutouts);
            b.finish(root)
        };
        let air_cavity = {
            let mut b = DagBuilder::new();
            let bore_p = build_bore_pocket(&mut b, g);
            let wind = build_windway(&mut b, g);
            let win_b = build_window_bevel(&mut b, g);
            let mut fluid = b.boolean(BoolOp::Union, BoolStyle::Hard, bore_p, wind);
            fluid = b.boolean(BoolOp::Union, BoolStyle::Hard, fluid, win_b);
            for h in &g.holes {
                let chimney = top_tone_hole_drill(&mut b, h.x, h.radius, g.bore_radius - 0.001, g.brass_outer_radius);
                fluid = b.boolean(BoolOp::Union, BoolStyle::Hard, fluid, chimney);
            }
            b.finish(fluid)
        };
        Self { brass_tube, fipple, air_cavity }
    }

    /// Classify a 3D point against the CSG assembly:
    /// `1` = solid plastic fipple, `2` = solid brass tube, `0` = internal air cavity, `-1` = exterior air.
    #[must_use]
    pub fn classify(&self, p: Point3) -> i32 {
        if self.fipple.value(p) < 0.0 {
            1
        } else if self.brass_tube.value(p) < 0.0 {
            2
        } else if self.air_cavity.value(p) < 0.0 {
            0
        } else {
            -1
        }
    }
}
