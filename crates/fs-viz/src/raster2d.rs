//! Generic 2D scalar-field RGBA colormap rasterizer and benchmark landscape registry.
//!
//! Rasterizes any 2D scalar field `f(x, y)` over a rectangular domain
//! `[xmin, xmax] × [ymin, ymax]` (row 0 at `ymax`, matching canvas coordinates)
//! through an explicit normalization transform and linear RGB ramp into a
//! deterministic packed RGBA8 buffer.
//!
//! Consolidated from the legacy single-site `fs-heatmap-wasm` crate into
//! FrankenSim's universal `fs-viz` scientific visualization layer.

use core::fmt::Write as _;

/// Kernel identifier for deterministic provenance envelopes.
pub const KERNEL_VERSION: &str = "fs-viz::raster2d 0.1.0";

/// Maximum admitted width or height in pixels.
pub const MAX_DIM: u32 = 4096;
/// Maximum admitted total pixel count per rasterization call.
pub const MAX_PIXELS: u64 = 4_194_304;

/// Typed refusal returned when a 2D rasterization request violates domain bounds.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RasterRefusal {
    /// Stable machine-readable refusal code.
    pub code: &'static str,
    /// Human-readable diagnostic message.
    pub message: String,
    /// Ordered remediation hints.
    pub ranked_repairs: Vec<&'static str>,
}

fn escape_json_string(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out
}

impl RasterRefusal {
    /// Render the refusal as a canonical JSON envelope.
    #[must_use]
    pub fn to_json(&self) -> String {
        let repairs: Vec<String> = self
            .ranked_repairs
            .iter()
            .map(|r| format!("\"{}\"", escape_json_string(r)))
            .collect();
        format!(
            "{{\"refusal\":{{\"code\":\"{}\",\"message\":\"{}\",\"ranked_repairs\":[{}]}}}}",
            self.code,
            escape_json_string(&self.message),
            repairs.join(",")
        )
    }
}

const TAU: f64 = core::f64::consts::TAU;

fn rastrigin(x: f64, y: f64) -> f64 {
    20.0 + x * x + y * y - 10.0 * ((TAU * x).cos() + (TAU * y).cos())
}

fn ackley(x: f64, y: f64) -> f64 {
    let radius = (0.5 * (x * x + y * y)).sqrt();
    let ripple = 0.5 * ((TAU * x).cos() + (TAU * y).cos());
    -20.0 * (-0.2 * radius).exp() - ripple.exp() + 20.0 + core::f64::consts::E
}

fn box_quad(x: f64, y: f64) -> f64 {
    (x - 1.35) * (x - 1.35) + 2.5 * (y - 1.35) * (y - 1.35) + 0.1 * (6.0 * x).sin()
}

fn reflect01(v: f64) -> f64 {
    if (0.0..=1.0).contains(&v) {
        return v;
    }
    let m = v.abs() % 2.0;
    if m > 1.0 { 2.0 - m } else { m }
}

fn logit_sig(v: f64) -> f64 {
    1.0 / (1.0 + (-v * 3.0).exp())
}

/// Resolve a canonical 2D benchmark scalar-field identifier to its evaluator.
#[must_use]
pub fn scalar_field_fn(id: &str) -> Option<fn(f64, f64) -> f64> {
    Some(match id {
        "rosenbrock100" => |x, y| 100.0 * (y - x * x) * (y - x * x) + (1.0 - x) * (1.0 - x),
        "rastrigin" => rastrigin,
        "ackley" => ackley,
        "cigar-y1000" => |x, y| x * x + 1000.0 * y * y,
        "himmelblau" => |x, y| {
            let a = x * x + y - 11.0;
            let b = x + y * y - 7.0;
            a * a + b * b
        },
        "step-ridge" => |x, y| (x * x + y * y).floor() + 0.5 * (x - y).abs(),
        "rosenbrock10" => |x, y| 10.0 * (y - x * x) * (y - x * x) + (1.0 - x) * (1.0 - x),
        "rot-cigar80" => |x, y| {
            let rot = 0.61_f64;
            let u = x * rot.cos() + y * rot.sin();
            let v = -x * rot.sin() + y * rot.cos();
            u * u + 80.0 * v * v
        },
        "cigar-x100" => |x, y| 100.0 * x * x + y * y,
        "sphere" => |x, y| x * x + y * y,
        "banana-canyon" => |x, y| {
            let c = y - 0.4 * x * x;
            let s = (4.0 * x).sin();
            80.0 * c * c + (x - 1.2) * (x - 1.2) + 5.0 * s * s
        },
        "bowl-ripple" => |x, y| x * x + y * y + 0.3 * (4.0 * x).cos() + 0.3 * (4.0 * y).sin(),
        "box-quad-clamp" => |x, y| box_quad(x.clamp(0.0, 1.0), y.clamp(0.0, 1.0)),
        "box-quad-reflect" => |x, y| box_quad(reflect01(x), reflect01(y)),
        "box-quad-logit" => |x, y| box_quad(logit_sig(x - 0.5), logit_sig(y - 0.5)),
        _ => return None,
    })
}

fn apply_norm(mode: &str, v: f64, k: f64) -> Option<f64> {
    Some(match mode {
        "log10p1" => ((1.0 + v).log10() / k).clamp(0.0, 1.0),
        "tanh" => (v / k).tanh(),
        "linear" => (v / k).clamp(0.0, 1.0),
        "sqrt" => (v.sqrt() / k).clamp(0.0, 1.0),
        "log10eps" => ((v + 1e-4).max(1e-4).log10() / k).clamp(0.0, 1.0),
        _ => return None,
    })
}

/// Linear RGB colormap coefficients applied to normalized scalar `n`:
/// `r = trunc(r0 + rk * n)`, `g = trunc(g0 + gk * (1 - n))`, `b = trunc(b0 + bk * (1 - n))`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RampSpec {
    /// Red channel base offset.
    pub r0: f64,
    /// Red channel linear slope in `n`.
    pub rk: f64,
    /// Green channel base offset.
    pub g0: f64,
    /// Green channel linear slope in `(1 - n)`.
    pub gk: f64,
    /// Blue channel base offset.
    pub b0: f64,
    /// Blue channel linear slope in `(1 - n)`.
    pub bk: f64,
}

/// Rectangular 2D domain and normalization parameters for scalar-field rasterization.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RasterRequest<'a> {
    /// Output width in pixels (`8..=4096`).
    pub width: u32,
    /// Output height in pixels (`8..=4096`).
    pub height: u32,
    /// Left domain bound (`xmax > xmin`).
    pub xmin: f64,
    /// Right domain bound.
    pub xmax: f64,
    /// Bottom domain bound (`ymax > ymin`).
    pub ymin: f64,
    /// Top domain bound (row 0).
    pub ymax: f64,
    /// Normalization mode (`"log10p1"`, `"tanh"`, `"linear"`, `"sqrt"`, `"log10eps"`).
    pub norm_mode: &'a str,
    /// Nonzero normalization divisor.
    pub norm_k: f64,
    /// Linear RGB ramp specification.
    pub ramp: RampSpec,
}

/// Rasterize an arbitrary 2D scalar function into `rgba_out` (`4 * width * height` bytes).
///
/// # Errors
/// Returns [`RasterRefusal`] on non-finite parameters, degenerate domains, unknown
/// normalization modes, zero scale, or out-of-range dimensions.
pub fn rasterize_scalar_field_into<F>(
    field: F,
    req: &RasterRequest<'_>,
    rgba_out: &mut Vec<u8>,
) -> Result<(), RasterRefusal>
where
    F: Fn(f64, f64) -> f64,
{
    let ramp = &req.ramp;
    for (name, v) in [
        ("xmin", req.xmin),
        ("xmax", req.xmax),
        ("ymin", req.ymin),
        ("ymax", req.ymax),
        ("norm_k", req.norm_k),
        ("r0", ramp.r0),
        ("rk", ramp.rk),
        ("g0", ramp.g0),
        ("gk", ramp.gk),
        ("b0", ramp.b0),
        ("bk", ramp.bk),
    ] {
        if !v.is_finite() {
            return Err(RasterRefusal {
                code: "input-non-finite",
                message: format!("{name} must be finite, got {v}"),
                ranked_repairs: vec!["pass a finite number"],
            });
        }
    }
    if req.width < 8
        || req.height < 8
        || req.width > MAX_DIM
        || req.height > MAX_DIM
        || u64::from(req.width) * u64::from(req.height) > MAX_PIXELS
    {
        return Err(RasterRefusal {
            code: "size-out-of-range",
            message: format!(
                "width/height must lie in 8..={MAX_DIM} with at most {MAX_PIXELS} pixels, got {}x{}",
                req.width, req.height
            ),
            ranked_repairs: vec!["use a bounded canvas resolution within 8..=4096"],
        });
    }
    if !(req.xmax > req.xmin) || !(req.ymax > req.ymin) {
        return Err(RasterRefusal {
            code: "domain-degenerate",
            message: format!(
                "domain must satisfy xmax > xmin and ymax > ymin, got [{},{}]x[{},{}]",
                req.xmin, req.xmax, req.ymin, req.ymax
            ),
            ranked_repairs: vec!["swap or widen the bounds"],
        });
    }
    if apply_norm(req.norm_mode, 0.0, 1.0).is_none() {
        return Err(RasterRefusal {
            code: "norm-unknown",
            message: format!("no normalization mode named {:?}", req.norm_mode),
            ranked_repairs: vec!["use log10p1, tanh, linear, sqrt, or log10eps"],
        });
    }
    if req.norm_k == 0.0 {
        return Err(RasterRefusal {
            code: "norm-scale-zero",
            message: "norm_k must be nonzero".to_string(),
            ranked_repairs: vec!["pass a nonzero normalization divisor"],
        });
    }

    let w = req.width as usize;
    let h = req.height as usize;
    rgba_out.clear();
    rgba_out.resize(w * h * 4, 0);
    let x_scale = (req.xmax - req.xmin) / f64::from(req.width);
    let y_scale = (req.ymax - req.ymin) / f64::from(req.height);
    for py in 0..h {
        let y = req.ymax - py as f64 * y_scale;
        let row = py * w * 4;
        for px in 0..w {
            let x = req.xmin + px as f64 * x_scale;
            let v = field(x, y);
            let n = apply_norm(req.norm_mode, v, req.norm_k).unwrap_or(0.0);
            let n = if n.is_finite() { n } else { 0.0 };
            let o = row + px * 4;
            rgba_out[o] = (ramp.r0 + ramp.rk * n) as u8;
            rgba_out[o + 1] = (ramp.g0 + ramp.gk * (1.0 - n)) as u8;
            rgba_out[o + 2] = (ramp.b0 + ramp.bk * (1.0 - n)) as u8;
            rgba_out[o + 3] = 255;
        }
    }
    Ok(())
}

/// Rasterize one named benchmark scalar field into `rgba_out`.
///
/// # Errors
/// Returns [`RasterRefusal`] if `field_id` is unknown or any parameter is invalid.
pub fn rasterize_named_field_into(
    field_id: &str,
    req: &RasterRequest<'_>,
    rgba_out: &mut Vec<u8>,
) -> Result<(), RasterRefusal> {
    // Validate finite bounds & dimensions before checking field registry for consistent ordering.
    for (name, v) in [
        ("xmin", req.xmin),
        ("xmax", req.xmax),
        ("ymin", req.ymin),
        ("ymax", req.ymax),
        ("norm_k", req.norm_k),
        ("r0", req.ramp.r0),
        ("rk", req.ramp.rk),
        ("g0", req.ramp.g0),
        ("gk", req.ramp.gk),
        ("b0", req.ramp.b0),
        ("bk", req.ramp.bk),
    ] {
        if !v.is_finite() {
            return Err(RasterRefusal {
                code: "input-non-finite",
                message: format!("{name} must be finite, got {v}"),
                ranked_repairs: vec!["pass a finite number"],
            });
        }
    }
    if req.width < 8
        || req.height < 8
        || req.width > MAX_DIM
        || req.height > MAX_DIM
        || u64::from(req.width) * u64::from(req.height) > MAX_PIXELS
    {
        return Err(RasterRefusal {
            code: "size-out-of-range",
            message: format!(
                "width/height must lie in 8..={MAX_DIM} with at most {MAX_PIXELS} pixels, got {}x{}",
                req.width, req.height
            ),
            ranked_repairs: vec!["use a bounded canvas resolution within 8..=4096"],
        });
    }
    if !(req.xmax > req.xmin) || !(req.ymax > req.ymin) {
        return Err(RasterRefusal {
            code: "domain-degenerate",
            message: format!(
                "domain must satisfy xmax > xmin and ymax > ymin, got [{},{}]x[{},{}]",
                req.xmin, req.xmax, req.ymin, req.ymax
            ),
            ranked_repairs: vec!["swap or widen the bounds"],
        });
    }
    let Some(f) = scalar_field_fn(field_id) else {
        return Err(RasterRefusal {
            code: "field-unknown",
            message: format!("no field named {field_id:?} in the registry"),
            ranked_repairs: vec!["see scalar_field_fn in fs-viz::raster2d for supported ids"],
        });
    };
    rasterize_scalar_field_into(f, req, rgba_out)
}

#[cfg(test)]
mod tests {
    use super::*;

    const RAMP: RampSpec = RampSpec {
        r0: 10.0,
        rk: 20.0,
        g0: 20.0,
        gk: 75.0,
        b0: 40.0,
        bk: 115.0,
    };

    fn render_small(field: &str, norm: &str, k: f64) -> Vec<u8> {
        let mut buf = Vec::new();
        let req = RasterRequest {
            width: 16,
            height: 16,
            xmin: -2.5,
            xmax: 2.5,
            ymin: -2.5,
            ymax: 2.5,
            norm_mode: norm,
            norm_k: k,
            ramp: RAMP,
        };
        rasterize_named_field_into(field, &req, &mut buf).unwrap();
        buf
    }

    #[test]
    fn registry_covers_all_standard_fields() {
        for id in [
            "rosenbrock100",
            "rastrigin",
            "ackley",
            "cigar-y1000",
            "himmelblau",
            "step-ridge",
            "rosenbrock10",
            "rot-cigar80",
            "cigar-x100",
            "sphere",
            "banana-canyon",
            "bowl-ripple",
            "box-quad-clamp",
            "box-quad-reflect",
            "box-quad-logit",
        ] {
            let f = scalar_field_fn(id).expect(id);
            assert!(f(0.3, -0.7).is_finite(), "{id} non-finite at probe point");
        }
        assert!(scalar_field_fn("nope").is_none());
    }

    #[test]
    fn template_pixel_matches_hand_computation() {
        let buf = render_small("sphere", "linear", 8.0);
        let x: f64 = -2.5 + 3.0 * (5.0 / 16.0);
        let y: f64 = 2.5 - 5.0 * (5.0 / 16.0);
        let n = ((x * x + y * y) / 8.0).clamp(0.0, 1.0);
        let o = (5 * 16 + 3) * 4;
        assert_eq!(buf[o], (10.0 + 20.0 * n) as u8);
        assert_eq!(buf[o + 1], (20.0 + 75.0 * (1.0 - n)) as u8);
        assert_eq!(buf[o + 2], (40.0 + 115.0 * (1.0 - n)) as u8);
        assert_eq!(buf[o + 3], 255);
    }

    #[test]
    fn orientation_top_row_uses_ymax() {
        let ramp = RampSpec {
            r0: 0.0,
            rk: 200.0,
            g0: 0.0,
            gk: 0.0,
            b0: 0.0,
            bk: 0.0,
        };
        let mut buf = Vec::new();
        let req = RasterRequest {
            width: 16,
            height: 16,
            xmin: 0.0,
            xmax: 1.0,
            ymin: 0.0,
            ymax: 4.0,
            norm_mode: "linear",
            norm_k: 20.0,
            ramp,
        };
        rasterize_named_field_into("bowl-ripple", &req, &mut buf).unwrap();
        let top_r = buf[8 * 4];
        let bottom_r = buf[(15 * 16 + 8) * 4];
        assert!(top_r > bottom_r, "top {top_r} vs bottom {bottom_r}");
    }

    #[test]
    fn refusals_are_typed() {
        let bad = |f: &str, w: u32, xmax: f64, norm: &str, k: f64| {
            let mut buf = Vec::new();
            let req = RasterRequest {
                width: w,
                height: 16,
                xmin: -1.0,
                xmax,
                ymin: -1.0,
                ymax: 1.0,
                norm_mode: norm,
                norm_k: k,
                ramp: RAMP,
            };
            rasterize_named_field_into(f, &req, &mut buf)
                .unwrap_err()
                .code
        };
        assert_eq!(bad("nope", 16, 1.0, "linear", 8.0), "field-unknown");
        assert_eq!(bad("sphere", 4, 1.0, "linear", 8.0), "size-out-of-range");
        assert_eq!(bad("sphere", 16, -1.0, "linear", 8.0), "domain-degenerate");
        assert_eq!(bad("sphere", 16, 1.0, "nope", 8.0), "norm-unknown");
        assert_eq!(bad("sphere", 16, 1.0, "linear", 0.0), "norm-scale-zero");
        let mut buf = Vec::new();
        let nan_req = RasterRequest {
            width: 16,
            height: 16,
            xmin: f64::NAN,
            xmax: 1.0,
            ymin: -1.0,
            ymax: 1.0,
            norm_mode: "linear",
            norm_k: 8.0,
            ramp: RAMP,
        };
        assert_eq!(
            rasterize_named_field_into("sphere", &nan_req, &mut buf)
                .unwrap_err()
                .code,
            "input-non-finite"
        );
    }

    #[test]
    fn deterministic_replay_and_custom_closure() {
        let a = render_small("rastrigin", "linear", 50.0);
        let b = render_small("rastrigin", "linear", 50.0);
        assert_eq!(a, b);

        let mut custom = Vec::new();
        let req = RasterRequest {
            width: 16,
            height: 16,
            xmin: -1.0,
            xmax: 1.0,
            ymin: -1.0,
            ymax: 1.0,
            norm_mode: "linear",
            norm_k: 2.0,
            ramp: RAMP,
        };
        rasterize_scalar_field_into(|x, y| x * x + y * y, &req, &mut custom).unwrap();
        assert_eq!(custom.len(), 16 * 16 * 4);
    }

    #[test]
    fn constraint_fields_are_flat_inside_reachable_image() {
        let f_clamp = scalar_field_fn("box-quad-clamp").unwrap();
        assert_eq!(f_clamp(1.7, 1.7), f_clamp(1.0, 1.0));
        let f_reflect = scalar_field_fn("box-quad-reflect").unwrap();
        assert!((f_reflect(1.25, 0.5) - f_reflect(0.75, 0.5)).abs() < 1e-15);
        let f_logit = scalar_field_fn("box-quad-logit").unwrap();
        assert!((f_logit(0.5, 0.5) - box_quad(0.5, 0.5)).abs() < 1e-12);
    }
}
