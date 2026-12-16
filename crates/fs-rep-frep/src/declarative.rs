//! Generic declarative S-expression CSG loader and geometric slice/area
//! extractors over [`Frep`] and [`FrepBuilder`].
//!
//! This module contains zero device-specific or domain-specific assumptions:
//! any 3D solid or fluid cavity (duct shells, nozzles, manifolds, housings,
//! cavities) is described as an S-expression over standard CSG primitives,
//! rigid transforms, and hard/blended Booleans, then compiled into an [`Frep`]
//! DAG and queried generically for cross-sectional areas and planar slices.

use crate::{BoolOp, BoolStyle, Frep, FrepBuilder, FrepError, NodeId};
use fs_geom::{Point3, Vec3};
use fs_math::det;
use std::f64::consts::{FRAC_PI_2, PI};

/// Generic S-expression tree node used for parsing declarative CSG programs.
#[derive(Debug, Clone, PartialEq)]
pub enum SExpr {
    /// Atom token (symbol, keyword, string without quotes, or number text).
    Atom(String),
    /// Parenthesized list of child expressions.
    List(Vec<SExpr>),
}

/// Parse failure for declarative CSG expressions.
#[derive(Debug, Clone, PartialEq)]
pub enum DeclarativeCsgError {
    /// Lexical or syntactic error in S-expression input.
    Syntax(String),
    /// Semantic error in a CSG node or argument list.
    InvalidExpr(String),
    /// Underlying [`FrepBuilder`] validation error.
    Frep(FrepError),
}

impl core::fmt::Display for DeclarativeCsgError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Syntax(msg) => write!(f, "CSG syntax error: {msg}"),
            Self::InvalidExpr(msg) => write!(f, "CSG expression error: {msg}"),
            Self::Frep(err) => write!(f, "Frep error: {err}"),
        }
    }
}

impl std::error::Error for DeclarativeCsgError {}

impl From<FrepError> for DeclarativeCsgError {
    fn from(value: FrepError) -> Self {
        Self::Frep(value)
    }
}

/// Tokenize and parse a single S-expression (comments start with `;` to EOL).
///
/// # Errors
/// Returns [`DeclarativeCsgError::Syntax`] on malformed delimiters, unterminated
/// strings, or trailing tokens.
pub fn parse_sexpr(src: &str) -> Result<SExpr, DeclarativeCsgError> {
    let tokens = tokenize(src)?;
    let mut pos = 0usize;
    let expr = parse_one(&tokens, &mut pos, 0)?;
    if pos != tokens.len() {
        return Err(DeclarativeCsgError::Syntax(format!(
            "unexpected trailing token `{}`",
            tokens[pos]
        )));
    }
    Ok(expr)
}

/// Tokenize and parse a sequence of top-level S-expressions.
///
/// # Errors
/// Returns [`DeclarativeCsgError::Syntax`] on malformed input.
pub fn parse_sexpr_many(src: &str) -> Result<Vec<SExpr>, DeclarativeCsgError> {
    let tokens = tokenize(src)?;
    let mut pos = 0usize;
    let mut out = Vec::new();
    while pos < tokens.len() {
        out.push(parse_one(&tokens, &mut pos, 0)?);
    }
    Ok(out)
}

fn tokenize(src: &str) -> Result<Vec<String>, DeclarativeCsgError> {
    let bytes = src.as_bytes();
    let mut i = 0usize;
    let mut out = Vec::new();
    while i < bytes.len() {
        match bytes[i] {
            b' ' | b'\t' | b'\r' | b'\n' => i += 1,
            b';' => {
                while i < bytes.len() && bytes[i] != b'\n' {
                    i += 1;
                }
            }
            b'(' => {
                out.push("(".to_string());
                i += 1;
            }
            b')' => {
                out.push(")".to_string());
                i += 1;
            }
            b'"' => {
                i += 1;
                let mut s = String::new();
                let mut closed = false;
                while i < bytes.len() {
                    let b = bytes[i];
                    if b == b'"' {
                        i += 1;
                        closed = true;
                        break;
                    }
                    if b == b'\\' && i + 1 < bytes.len() {
                        i += 1;
                        match bytes[i] {
                            b'n' => s.push('\n'),
                            b't' => s.push('\t'),
                            other => s.push(other as char),
                        }
                        i += 1;
                    } else {
                        // Preserve UTF-8 characters inside quoted strings.
                        let ch = src[i..].chars().next().ok_or_else(|| {
                            DeclarativeCsgError::Syntax("invalid UTF-8 in string".into())
                        })?;
                        s.push(ch);
                        i += ch.len_utf8();
                    }
                }
                if !closed {
                    return Err(DeclarativeCsgError::Syntax("unterminated string literal".into()));
                }
                out.push(format!("\"{s}\""));
            }
            _ => {
                let start = i;
                while i < bytes.len()
                    && !matches!(bytes[i], b' ' | b'\t' | b'\r' | b'\n' | b'(' | b')' | b';')
                {
                    i += 1;
                }
                out.push(src[start..i].to_string());
            }
        }
    }
    Ok(out)
}

fn parse_one(tokens: &[String], pos: &mut usize, depth: usize) -> Result<SExpr, DeclarativeCsgError> {
    if depth > 128 {
        return Err(DeclarativeCsgError::Syntax("S-expression nesting exceeds 128".into()));
    }
    let tok = tokens
        .get(*pos)
        .ok_or_else(|| DeclarativeCsgError::Syntax("unexpected end of input".into()))?;
    *pos += 1;
    if tok == "(" {
        let mut items = Vec::new();
        while let Some(next) = tokens.get(*pos) {
            if next == ")" {
                *pos += 1;
                return Ok(SExpr::List(items));
            }
            items.push(parse_one(tokens, pos, depth + 1)?);
        }
        Err(DeclarativeCsgError::Syntax("unclosed `(`".into()))
    } else if tok == ")" {
        Err(DeclarativeCsgError::Syntax("unexpected `)`".into()))
    } else {
        Ok(SExpr::Atom(tok.clone()))
    }
}

/// Strip surrounding quotes from a string atom, or return the raw symbol text.
#[must_use]
pub fn unquote(atom: &str) -> &str {
    if atom.len() >= 2 && atom.starts_with('"') && atom.ends_with('"') {
        &atom[1..atom.len() - 1]
    } else {
        atom
    }
}

/// Parse an SI numeric quantity atom supporting `m`, `mm`, `cm`, `um`, `deg`, `rad`, `Pa`, `kPa`, `Hz`, `kHz`, `s`, `ms`, or bare floats.
///
/// # Errors
/// Returns [`DeclarativeCsgError::InvalidExpr`] if the atom is not a valid finite quantity.
pub fn parse_quantity(atom: &str) -> Result<f64, DeclarativeCsgError> {
    let s = unquote(atom).trim();
    let (num_str, scale) = if let Some(v) = s.strip_suffix("mm") {
        (v, 1.0e-3)
    } else if let Some(v) = s.strip_suffix("cm") {
        (v, 1.0e-2)
    } else if let Some(v) = s.strip_suffix("um") {
        (v, 1.0e-6)
    } else if let Some(v) = s.strip_suffix("kPa") {
        (v, 1.0e3)
    } else if let Some(v) = s.strip_suffix("Pa") {
        (v, 1.0)
    } else if let Some(v) = s.strip_suffix("kHz") {
        (v, 1.0e3)
    } else if let Some(v) = s.strip_suffix("Hz") {
        (v, 1.0)
    } else if let Some(v) = s.strip_suffix("ms") {
        (v, 1.0e-3)
    } else if let Some(v) = s.strip_suffix("deg") {
        (v, PI / 180.0)
    } else if let Some(v) = s.strip_suffix("rad") {
        (v, 1.0)
    } else if let Some(v) = s.strip_suffix('m') {
        (v, 1.0)
    } else if let Some(v) = s.strip_suffix('s') {
        (v, 1.0)
    } else {
        (s, 1.0)
    };
    let val: f64 = num_str.parse().map_err(|_| {
        DeclarativeCsgError::InvalidExpr(format!("invalid numeric quantity `{atom}`"))
    })?;
    let scaled = val * scale;
    if !scaled.is_finite() {
        return Err(DeclarativeCsgError::InvalidExpr(format!(
            "non-finite quantity `{atom}`"
        )));
    }
    Ok(scaled)
}

fn atom_f64(expr: &SExpr) -> Result<f64, DeclarativeCsgError> {
    match expr {
        SExpr::Atom(a) => parse_quantity(a),
        SExpr::List(_) => Err(DeclarativeCsgError::InvalidExpr(
            "expected numeric atom, found list".into(),
        )),
    }
}

/// Compile a declarative CSG [`SExpr`] into a finished [`Frep`] DAG.
///
/// Supported forms:
/// - `(sphere cx cy cz r)`
/// - `(box cx cy cz hx hy hz)`
/// - `(cylinder cx cy cz r)` (infinite along +z)
/// - `(torus cx cy cz major minor)`
/// - `(half-space nx ny nz offset)`
/// - `(x-cylinder x0 x1 r)` (capped cylinder along +x)
/// - `(y-cylinder xc y0 y1 r)` (capped vertical cylinder along +y through `(xc, y, 0)`)
/// - `(below-line xa ya slope)` (`y < ya + slope * (x - xa)`)
/// - `(above-line xa ya slope)` (`y > ya + slope * (x - xa)`)
/// - `(translate dx dy dz <child>)`
/// - `(rotate ax ay az angle <child>)`
/// - `(scale factor <child>)`
/// - `(offset dist <child>)`
/// - `(union <a1> <a2> ...)` / `(intersect <a1> <a2> ...)` / `(difference <a> <b1> <b2> ...)`
/// - `(blend-union r <a> <b>)` / `(blend-intersect r <a> <b>)` / `(blend-difference r <a> <b>)`
///
/// # Errors
/// Returns [`DeclarativeCsgError`] on unknown operators, wrong arity, or invalid primitives.
pub fn compile_frep(expr: &SExpr) -> Result<Frep, DeclarativeCsgError> {
    let mut builder = FrepBuilder::new();
    let root = build_node(&mut builder, expr)?;
    Ok(builder.finish(root)?)
}

fn build_node(b: &mut FrepBuilder, expr: &SExpr) -> Result<NodeId, DeclarativeCsgError> {
    let SExpr::List(items) = expr else {
        return Err(DeclarativeCsgError::InvalidExpr(
            "CSG expression must be a parenthesized list".into(),
        ));
    };
    let Some(SExpr::Atom(op)) = items.first() else {
        return Err(DeclarativeCsgError::InvalidExpr(
            "CSG expression missing operator atom".into(),
        ));
    };
    let args = &items[1..];
    match op.as_str() {
        "sphere" => {
            expect_arity(op, args, 4)?;
            Ok(b.sphere(
                Point3::new(atom_f64(&args[0])?, atom_f64(&args[1])?, atom_f64(&args[2])?),
                atom_f64(&args[3])?,
            )?)
        }
        "box" => {
            expect_arity(op, args, 6)?;
            Ok(b.box_prim(
                Point3::new(atom_f64(&args[0])?, atom_f64(&args[1])?, atom_f64(&args[2])?),
                Vec3::new(atom_f64(&args[3])?, atom_f64(&args[4])?, atom_f64(&args[5])?),
            )?)
        }
        "cylinder" => {
            expect_arity(op, args, 4)?;
            Ok(b.cylinder(
                Point3::new(atom_f64(&args[0])?, atom_f64(&args[1])?, atom_f64(&args[2])?),
                atom_f64(&args[3])?,
            )?)
        }
        "torus" => {
            expect_arity(op, args, 5)?;
            Ok(b.torus(
                Point3::new(atom_f64(&args[0])?, atom_f64(&args[1])?, atom_f64(&args[2])?),
                atom_f64(&args[3])?,
                atom_f64(&args[4])?,
            )?)
        }
        "half-space" => {
            expect_arity(op, args, 4)?;
            Ok(b.half_space(
                Vec3::new(atom_f64(&args[0])?, atom_f64(&args[1])?, atom_f64(&args[2])?),
                atom_f64(&args[3])?,
            )?)
        }
        "x-cylinder" => {
            expect_arity(op, args, 3)?;
            let x0 = atom_f64(&args[0])?;
            let x1 = atom_f64(&args[1])?;
            let r = atom_f64(&args[2])?;
            let cyl_z = b.cylinder(Point3::new(0.0, 0.0, 0.0), r)?;
            let cyl_x = b.rotate(cyl_z, Vec3::new(0.0, 1.0, 0.0), FRAC_PI_2)?;
            let left = b.half_space(Vec3::new(-1.0, 0.0, 0.0), -x0)?;
            let right = b.half_space(Vec3::new(1.0, 0.0, 0.0), x1)?;
            let slab = b.boolean(BoolOp::Intersect, BoolStyle::Hard, left, right)?;
            Ok(b.boolean(BoolOp::Intersect, BoolStyle::Hard, cyl_x, slab)?)
        }
        "y-cylinder" => {
            expect_arity(op, args, 4)?;
            let xc = atom_f64(&args[0])?;
            let y0 = atom_f64(&args[1])?;
            let y1 = atom_f64(&args[2])?;
            let r = atom_f64(&args[3])?;
            let cyl_z = b.cylinder(Point3::new(0.0, 0.0, 0.0), r)?;
            let cyl_y = b.rotate(cyl_z, Vec3::new(1.0, 0.0, 0.0), -FRAC_PI_2)?;
            let moved = b.translate(cyl_y, Vec3::new(xc, 0.0, 0.0))?;
            let low = b.half_space(Vec3::new(0.0, -1.0, 0.0), -y0)?;
            let high = b.half_space(Vec3::new(0.0, 1.0, 0.0), y1)?;
            let slab = b.boolean(BoolOp::Intersect, BoolStyle::Hard, low, high)?;
            Ok(b.boolean(BoolOp::Intersect, BoolStyle::Hard, moved, slab)?)
        }
        "below-line" => {
            expect_arity(op, args, 3)?;
            let xa = atom_f64(&args[0])?;
            let ya = atom_f64(&args[1])?;
            let slope = atom_f64(&args[2])?;
            let norm = slope.hypot(1.0);
            Ok(b.half_space(
                Vec3::new(-slope / norm, 1.0 / norm, 0.0),
                (ya - slope * xa) / norm,
            )?)
        }
        "above-line" => {
            expect_arity(op, args, 3)?;
            let xa = atom_f64(&args[0])?;
            let ya = atom_f64(&args[1])?;
            let slope = atom_f64(&args[2])?;
            let norm = slope.hypot(1.0);
            Ok(b.half_space(
                Vec3::new(slope / norm, -1.0 / norm, 0.0),
                -(ya - slope * xa) / norm,
            )?)
        }
        "above-angle" => {
            // Convenience primitive: half-space above a ray at `(xa, ya)` with angle `rad|deg`.
            expect_arity(op, args, 3)?;
            let xa = atom_f64(&args[0])?;
            let ya = atom_f64(&args[1])?;
            let slope = det::tan(atom_f64(&args[2])?);
            let norm = slope.hypot(1.0);
            Ok(b.half_space(
                Vec3::new(slope / norm, -1.0 / norm, 0.0),
                -(ya - slope * xa) / norm,
            )?)
        }
        "translate" => {
            expect_arity(op, args, 4)?;
            let child = build_node(b, &args[3])?;
            Ok(b.translate(
                child,
                Vec3::new(atom_f64(&args[0])?, atom_f64(&args[1])?, atom_f64(&args[2])?),
            )?)
        }
        "rotate" => {
            expect_arity(op, args, 5)?;
            let child = build_node(b, &args[4])?;
            Ok(b.rotate(
                child,
                Vec3::new(atom_f64(&args[0])?, atom_f64(&args[1])?, atom_f64(&args[2])?),
                atom_f64(&args[3])?,
            )?)
        }
        "scale" => {
            expect_arity(op, args, 2)?;
            let child = build_node(b, &args[1])?;
            Ok(b.scale(child, atom_f64(&args[0])?)?)
        }
        "offset" => {
            expect_arity(op, args, 2)?;
            let child = build_node(b, &args[1])?;
            Ok(b.offset(child, atom_f64(&args[0])?)?)
        }
        "union" | "intersect" | "difference" => {
            if args.len() < 2 {
                return Err(DeclarativeCsgError::InvalidExpr(format!(
                    "`{op}` requires at least 2 operands"
                )));
            }
            let bool_op = match op.as_str() {
                "union" => BoolOp::Union,
                "intersect" => BoolOp::Intersect,
                _ => BoolOp::Difference,
            };
            let mut acc = build_node(b, &args[0])?;
            for rhs in &args[1..] {
                let r_node = build_node(b, rhs)?;
                acc = b.boolean(bool_op, BoolStyle::Hard, acc, r_node)?;
            }
            Ok(acc)
        }
        "blend-union" | "blend-intersect" | "blend-difference" => {
            expect_arity(op, args, 3)?;
            let radius = atom_f64(&args[0])?;
            let bool_op = match op.as_str() {
                "blend-union" => BoolOp::Union,
                "blend-intersect" => BoolOp::Intersect,
                _ => BoolOp::Difference,
            };
            let lhs = build_node(b, &args[1])?;
            let rhs = build_node(b, &args[2])?;
            Ok(b.boolean(bool_op, BoolStyle::Blend { radius }, lhs, rhs)?)
        }
        other => Err(DeclarativeCsgError::InvalidExpr(format!(
            "unknown CSG operator `{other}`"
        ))),
    }
}

fn expect_arity(op: &str, args: &[SExpr], expected: usize) -> Result<(), DeclarativeCsgError> {
    if args.len() == expected {
        Ok(())
    } else {
        Err(DeclarativeCsgError::InvalidExpr(format!(
            "`{op}` expects {expected} arguments, got {}",
            args.len()
        )))
    }
}

/// Cross-sectional area sampled directly from a 3D [`Frep`] field at axial coordinate `x`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CrossSectionSample {
    /// Axial coordinate `[m]`.
    pub x_m: f64,
    /// Integrated cross-sectional area `{ (y, z) : f(x, y, z) < 0 }` `[m^2]`.
    pub area_m2: f64,
    /// Equivalent circular radius `sqrt(area / pi)` `[m]`.
    pub equivalent_radius_m: f64,
}

/// Integrate the cross-sectional area of any [`Frep`] at axial plane `x = x_m`
/// over the square `y, z ∈ [-half_extent, +half_extent]`.
#[must_use]
pub fn sample_cross_section_x(
    frep: &Frep,
    x_m: f64,
    half_extent_m: f64,
    grid: usize,
) -> CrossSectionSample {
    let n = grid.max(8);
    let step = (2.0 * half_extent_m) / n as f64;
    let cell_area = step * step;
    let mut inside = 0usize;
    for iy in 0..n {
        let y = -half_extent_m + (iy as f64 + 0.5) * step;
        for iz in 0..n {
            let z = -half_extent_m + (iz as f64 + 0.5) * step;
            if frep.value(Point3::new(x_m, y, z)) < 0.0 {
                inside += 1;
            }
        }
    }
    let area_m2 = inside as f64 * cell_area;
    CrossSectionSample {
        x_m,
        area_m2,
        equivalent_radius_m: (area_m2 / PI).sqrt(),
    }
}

/// Named CSG region with an integer material/domain class ID (`1` = primary solid,
/// `2` = secondary solid, `3` = internal fluid passage, etc.).
#[derive(Debug, Clone)]
pub struct NamedCsgRegion {
    /// Declarative region name from the device description file.
    pub name: String,
    /// Domain/material code returned by [`CsgRegionSet::classify`].
    pub code: u8,
    /// Compiled [`Frep`] signed-distance DAG.
    pub frep: Frep,
}

/// Collection of named [`Frep`] regions compiled from a generic device description.
#[derive(Debug, Clone, Default)]
pub struct CsgRegionSet {
    /// Ordered regions (first matching region wins in [`Self::classify`]).
    pub regions: Vec<NamedCsgRegion>,
}

impl CsgRegionSet {
    /// Look up a compiled region by declarative name.
    #[must_use]
    pub fn by_name(&self, name: &str) -> Option<&Frep> {
        self.regions
            .iter()
            .find(|r| r.name == name)
            .map(|r| &r.frep)
    }

    /// Classify a 3D point against the ordered region list (`0` = outside all regions).
    #[must_use]
    pub fn classify(&self, p: Point3) -> u8 {
        for r in &self.regions {
            if r.frep.value(p) < 0.0 {
                return r.code;
            }
        }
        0
    }

    /// Rasterize a 2D planar slice `(x, y, z_m)` into `nx * ny` domain codes.
    #[must_use]
    pub fn sample_slice_xy(
        &self,
        x0: f64,
        x1: f64,
        y0: f64,
        y1: f64,
        z_m: f64,
        nx: usize,
        ny: usize,
    ) -> Vec<u8> {
        let mut out = vec![0u8; nx * ny];
        for iy in 0..ny {
            let y = y0 + (iy as f64 + 0.5) / ny as f64 * (y1 - y0);
            for ix in 0..nx {
                let x = x0 + (ix as f64 + 0.5) / nx as f64 * (x1 - x0);
                out[iy * nx + ix] = self.classify(Point3::new(x, y, z_m));
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generic_declarative_csg_builds_drilled_tube_and_measures_area() {
        // Pure generic test geometry: a hollow cylindrical pipe with one drilled side port.
        let src = r#"
        (difference
          (x-cylinder 0mm 100mm 10mm)
          (x-cylinder -1mm 101mm 8mm)
          (y-cylinder 50mm 0mm 12mm 3mm))
        "#;
        let expr = parse_sexpr(src).expect("valid S-expr");
        let pipe = compile_frep(&expr).expect("valid Frep DAG");

        // Solid wall away from port
        assert!(pipe.value(Point3::new(0.020, 0.009, 0.0)) < 0.0);
        // Hollow interior bore
        assert!(pipe.value(Point3::new(0.020, 0.0, 0.0)) > 0.0);
        // Drilled top port open; bottom wall intact
        assert!(pipe.value(Point3::new(0.050, 0.009, 0.0)) > 0.0);
        assert!(pipe.value(Point3::new(0.050, -0.009, 0.0)) < 0.0);

        // Measure solid annular cross-sectional area at x = 20 mm: pi*(10^2 - 8^2) mm^2 = 113.1 mm^2
        let slice = sample_cross_section_x(&pipe, 0.020, 0.011, 64);
        let expected = PI * (0.010 * 0.010 - 0.008 * 0.008);
        assert!(
            (slice.area_m2 - expected).abs() / expected < 0.03,
            "sampled area {} vs expected {}",
            slice.area_m2,
            expected
        );
    }
}
