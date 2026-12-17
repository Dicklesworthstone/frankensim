//! Browser (WASM) surface over generic visualization, 2D FFT toroidal field,
//! and analytic screening kernels owned by `fs-viz`, `fs-fft`, `fs-flux`, and
//! `fs-solid`.
//!
//! Consolidates the legacy single-demo `fs-heatmap-wasm`, `fs-lenia-wasm`, and
//! `fs-demo-physics-wasm` crates into FrankenSim's single generic `fs-wasm`
//! browser boundary.

use core::cell::RefCell;

use fs_fft::toroidal_conv2d::{self, ToroidalConvRefusal, ToroidalFieldSession};
use fs_flux::wing_analytic::{self, WingAnalyticInput, WingAnalyticOutput, WingAnalyticRefusal};
use fs_solid::suspension_span::{
    self, SuspensionSpanInput, SuspensionSpanOutput, SuspensionSpanRefusal,
};
use fs_viz::raster2d::{self, RampSpec, RasterRefusal, RasterRequest};

#[cfg(target_arch = "wasm32")]
use wasm_bindgen::prelude::wasm_bindgen;

/// Honest model classification for the closed-form analytic wing/span evaluators.
pub const ANALYTIC_DEMO_CLASSIFICATION: &str = "closed-form illustration";

thread_local! {
    static HEATMAP_RGBA: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
    static TOROIDAL_SESSION: RefCell<Option<ToroidalFieldSession>> = const { RefCell::new(None) };
}

// ---------------------------------------------------------------------------
// 2D scalar-field RGBA rasterization (backed by fs-viz::raster2d)
// ---------------------------------------------------------------------------

/// Rasterize a named benchmark scalar field into the thread-local RGBA8 buffer.
///
/// # Errors
/// Propagates [`RasterRefusal`] from [`fs_viz::raster2d::rasterize_named_field_into`].
#[allow(clippy::too_many_arguments)]
pub fn heatmap_render_core(
    field: &str,
    width: u32,
    height: u32,
    xmin: f64,
    xmax: f64,
    ymin: f64,
    ymax: f64,
    norm_mode: &str,
    norm_k: f64,
    ramp: &RampSpec,
) -> Result<(), RasterRefusal> {
    let req = RasterRequest {
        width,
        height,
        xmin,
        xmax,
        ymin,
        ymax,
        norm_mode,
        norm_k,
        ramp: *ramp,
    };
    HEATMAP_RGBA.with(|slot| raster2d::rasterize_named_field_into(field, &req, &mut slot.borrow_mut()))
}

/// Snapshot copy of the current RGBA8 heatmap buffer for native callers and tests.
#[must_use]
pub fn heatmap_rgba_snapshot() -> Vec<u8> {
    HEATMAP_RGBA.with(|slot| slot.borrow().clone())
}

// ---------------------------------------------------------------------------
// 2D FFT toroidal reaction-diffusion / Lenia session (backed by fs-fft::toroidal_conv2d)
// ---------------------------------------------------------------------------

fn with_toroidal<T>(
    f: impl FnOnce(&mut ToroidalFieldSession) -> T,
) -> Result<T, ToroidalConvRefusal> {
    TOROIDAL_SESSION.with(|slot| {
        let mut guard = slot.borrow_mut();
        guard.as_mut().map(f).ok_or(ToroidalConvRefusal {
            code: "sim-not-initialized",
            message: "call lenia_init before stepping".to_string(),
            ranked_repairs: vec!["call lenia_init(size, eval_size, rel_radius)"],
        })
    })
}

fn require_finite_conv(name: &'static str, v: f64) -> Result<(), ToroidalConvRefusal> {
    if v.is_finite() {
        Ok(())
    } else {
        Err(ToroidalConvRefusal {
            code: "input-non-finite",
            message: format!("{name} must be finite, got {v}"),
            ranked_repairs: vec!["pass a finite number"],
        })
    }
}

/// Initialize the thread-local toroidal field session.
///
/// # Errors
/// Propagates [`ToroidalConvRefusal`] from [`ToroidalFieldSession::new`].
pub fn lenia_init_core(
    size: u32,
    eval_size: u32,
    rel_radius: f64,
) -> Result<(usize, f64), ToroidalConvRefusal> {
    let sim = ToroidalFieldSession::new(size, eval_size, rel_radius)?;
    let n = sim.display.n;
    let radius = sim.display.radius;
    TOROIDAL_SESSION.with(|slot| *slot.borrow_mut() = Some(sim));
    Ok((n, radius))
}

/// Advance the active display field `steps` times and return `(interface_fraction, mean_mass)`.
///
/// # Errors
/// Returns [`ToroidalConvRefusal`] on non-finite parameters or uninitialized session.
pub fn lenia_step_core(
    mu: f64,
    sigma: f64,
    dt: f64,
    steps: u32,
) -> Result<(f64, f64), ToroidalConvRefusal> {
    require_finite_conv("mu", mu)?;
    require_finite_conv("sigma", sigma)?;
    require_finite_conv("dt", dt)?;
    with_toroidal(|sim| {
        let mut metrics = (0.0, 0.0);
        for _ in 0..steps.max(1) {
            metrics = sim.display.step(mu, sigma, dt);
        }
        metrics
    })
}

/// Score a `(mu, sigma, dt)` rollout from the frozen evaluation snapshot.
///
/// # Errors
/// Returns [`ToroidalConvRefusal`] on non-finite parameters or uninitialized session.
pub fn lenia_eval_core(
    mu: f64,
    sigma: f64,
    dt: f64,
    steps: u32,
) -> Result<f64, ToroidalConvRefusal> {
    require_finite_conv("mu", mu)?;
    require_finite_conv("sigma", sigma)?;
    require_finite_conv("dt", dt)?;
    with_toroidal(|sim| sim.eval_score(mu, sigma, dt, steps.max(1) as usize))
}

// ---------------------------------------------------------------------------
// Analytic wing & suspension-span JSON envelopes (fs-flux + fs-solid)
// ---------------------------------------------------------------------------

/// Evaluate the analytic transonic wing model (`fs-flux::wing_analytic`).
///
/// # Errors
/// Propagates [`WingAnalyticRefusal`].
#[allow(clippy::too_many_arguments)]
pub fn wing_eval_core(
    aspect_ratio: f64,
    sweep_deg: f64,
    thickness_ratio: f64,
    max_camber: f64,
    camber_position: f64,
    taper_ratio: f64,
    family_id: u32,
    rib_count: f64,
    cruise_mach: f64,
) -> Result<WingAnalyticOutput, WingAnalyticRefusal> {
    wing_analytic::evaluate_wing_analytic(WingAnalyticInput {
        aspect_ratio,
        sweep_deg,
        thickness_ratio,
        max_camber,
        camber_position,
        taper_ratio,
        family_id,
        rib_count,
        cruise_mach,
    })
}

/// Evaluate the analytic transonic wing model and format a canonical JSON envelope.
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn wing_eval_json(
    aspect_ratio: f64,
    sweep_deg: f64,
    thickness_ratio: f64,
    max_camber: f64,
    camber_position: f64,
    taper_ratio: f64,
    family_id: u32,
    rib_count: f64,
    cruise_mach: f64,
) -> String {
    match wing_eval_core(
        aspect_ratio,
        sweep_deg,
        thickness_ratio,
        max_camber,
        camber_position,
        taper_ratio,
        family_id,
        rib_count,
        cruise_mach,
    ) {
        Ok(o) => format!(
            "{{\"ok\":{{\"kernel\":\"{}\",\"liftCoeffCL\":{},\"dragCoeffCD\":{},\"inducedDragCDi\":{},\"profileDragCD0\":{},\"waveDragCDw\":{},\"liftToDragRatio\":{},\"rootBendingMomentKNm\":{},\"wingMassKg\":{},\"criticalMach\":{},\"costScore\":{}}}}}",
            wing_analytic::KERNEL_VERSION,
            o.lift_coeff_cl,
            o.drag_coeff_cd,
            o.induced_drag_cdi,
            o.profile_drag_cd0,
            o.wave_drag_cdw,
            o.lift_to_drag_ratio,
            o.root_bending_moment_knm,
            o.wing_mass_kg,
            o.critical_mach,
            o.cost_score,
        ),
        Err(r) => r.to_json(),
    }
}

/// Evaluate the analytic suspension-span model (`fs-solid::suspension_span`).
///
/// # Errors
/// Propagates [`SuspensionSpanRefusal`].
#[allow(clippy::too_many_arguments)]
pub fn bridge_eval_core(
    span_m: f64,
    sag_m: f64,
    deck_stiffness: f64,
    topology_id: u32,
    material_id: u32,
    suspender_count: f64,
    tower_aspect: f64,
    damping: f64,
    truck_pos_m: f64,
) -> Result<SuspensionSpanOutput, SuspensionSpanRefusal> {
    suspension_span::evaluate_suspension_span(SuspensionSpanInput {
        span_m,
        sag_m,
        deck_stiffness,
        topology_id,
        material_id,
        suspender_count,
        tower_aspect,
        damping,
        point_load_offset_m: truck_pos_m,
    })
}

/// Evaluate the analytic suspension-span model and format a canonical JSON envelope.
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn bridge_eval_json(
    span_m: f64,
    sag_m: f64,
    deck_stiffness: f64,
    topology_id: u32,
    material_id: u32,
    suspender_count: f64,
    tower_aspect: f64,
    damping: f64,
    truck_pos_m: f64,
) -> String {
    match bridge_eval_core(
        span_m,
        sag_m,
        deck_stiffness,
        topology_id,
        material_id,
        suspender_count,
        tower_aspect,
        damping,
        truck_pos_m,
    ) {
        Ok(o) => format!(
            "{{\"ok\":{{\"kernel\":\"{}\",\"totalMassTons\":{},\"maxVonMisesStressMPa\":{},\"maxDeflectionMm\":{},\"cableTensionKN\":{},\"flutterCriticalSpeedKmh\":{},\"yieldLimitMPa\":{},\"isCompliant\":{},\"costScore\":{}}}}}",
            suspension_span::KERNEL_VERSION,
            o.total_mass_tons,
            o.max_von_mises_stress_mpa,
            o.max_deflection_mm,
            o.cable_tension_kn,
            o.flutter_critical_speed_kmh,
            o.yield_limit_mpa,
            o.is_compliant,
            o.cost_score,
        ),
        Err(r) => r.to_json(),
    }
}

// ---------------------------------------------------------------------------
// wasm32-only JS exports (back-compatible with consolidated site bindings)
// ---------------------------------------------------------------------------

#[cfg(target_arch = "wasm32")]
mod js {
    use super::*;

    /// Rasterize a named 2D scalar field into the internal RGBA8 buffer.
    #[wasm_bindgen]
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn heatmap_render(
        field: String,
        width: u32,
        height: u32,
        xmin: f64,
        xmax: f64,
        ymin: f64,
        ymax: f64,
        norm_mode: String,
        norm_k: f64,
        r0: f64,
        rk: f64,
        g0: f64,
        gk: f64,
        b0: f64,
        bk: f64,
    ) -> String {
        let ramp = RampSpec {
            r0,
            rk,
            g0,
            gk,
            b0,
            bk,
        };
        match heatmap_render_core(
            &field, width, height, xmin, xmax, ymin, ymax, &norm_mode, norm_k, &ramp,
        ) {
            Ok(()) => format!(
                "{{\"ok\":{{\"kernel\":\"{}\",\"width\":{width},\"height\":{height}}}}}",
                raster2d::KERNEL_VERSION
            ),
            Err(r) => r.to_json(),
        }
    }

    /// Pointer to the RGBA8 heatmap buffer inside WASM linear memory.
    #[wasm_bindgen]
    #[must_use]
    pub fn heatmap_rgba_ptr() -> u32 {
        HEATMAP_RGBA.with(|slot| slot.borrow().as_ptr() as u32)
    }

    /// Byte length of the RGBA8 heatmap buffer.
    #[wasm_bindgen]
    #[must_use]
    pub fn heatmap_rgba_len() -> u32 {
        HEATMAP_RGBA.with(|slot| slot.borrow().len() as u32)
    }

    /// Heatmap kernel version string.
    #[wasm_bindgen]
    #[must_use]
    pub fn heatmap_version() -> String {
        raster2d::KERNEL_VERSION.to_string()
    }

    /// Initialize the toroidal 2D FFT field session.
    #[wasm_bindgen]
    #[must_use]
    pub fn lenia_init(size: u32, eval_size: u32, rel_radius: f64) -> String {
        match lenia_init_core(size, eval_size, rel_radius) {
            Ok((n, radius)) => format!(
                "{{\"ok\":{{\"kernel\":\"{}\",\"size\":{n},\"kernelRadius\":{radius}}}}}",
                toroidal_conv2d::KERNEL_VERSION
            ),
            Err(r) => r.to_json(),
        }
    }

    /// Zero the display field.
    #[wasm_bindgen]
    pub fn lenia_clear() {
        let _ = with_toroidal(|sim| sim.display.clear());
    }

    /// Additively seed a hollow Gaussian ring at `(cx, cy)`.
    #[wasm_bindgen]
    pub fn lenia_seed_ring(
        cx: f64,
        cy: f64,
        radius: f64,
        ring_frac: f64,
        width: f64,
        intensity: f64,
    ) {
        if ![cx, cy, radius, ring_frac, width, intensity]
            .iter()
            .all(|v| v.is_finite())
        {
            return;
        }
        let _ = with_toroidal(|sim| {
            sim.display
                .seed_ring(cx, cy, radius, ring_frac, width, intensity);
        });
    }

    /// Advance the display field `steps` times.
    #[wasm_bindgen]
    #[must_use]
    pub fn lenia_step(mu: f64, sigma: f64, dt: f64, steps: u32) -> String {
        match lenia_step_core(mu, sigma, dt, steps) {
            Ok((interface, mass)) => {
                format!("{{\"ok\":{{\"interface\":{interface},\"mass\":{mass}}}}}")
            }
            Err(r) => r.to_json(),
        }
    }

    /// Colormap the display field into the RGBA8 buffer.
    #[wasm_bindgen]
    pub fn lenia_render() {
        let _ = with_toroidal(|sim| sim.render_rgba());
    }

    /// Pointer to the toroidal RGBA8 buffer inside WASM linear memory.
    #[wasm_bindgen]
    #[must_use]
    pub fn lenia_rgba_ptr() -> u32 {
        TOROIDAL_SESSION.with(|slot| {
            slot.borrow()
                .as_ref()
                .map_or(0, |sim| sim.rgba_bytes().as_ptr() as u32)
        })
    }

    /// Byte length of the toroidal RGBA8 buffer.
    #[wasm_bindgen]
    #[must_use]
    pub fn lenia_rgba_len() -> u32 {
        TOROIDAL_SESSION.with(|slot| {
            slot.borrow()
                .as_ref()
                .map_or(0, |sim| sim.rgba_bytes().len() as u32)
        })
    }

    /// Downsample and freeze the current display field as the evaluation rollout seed.
    #[wasm_bindgen]
    pub fn lenia_snapshot_eval() {
        let _ = with_toroidal(|sim| sim.snapshot_eval_seed());
    }

    /// Evaluate a parameter triple from the frozen snapshot.
    #[wasm_bindgen]
    #[must_use]
    pub fn lenia_eval(mu: f64, sigma: f64, dt: f64, steps: u32) -> String {
        match lenia_eval_core(mu, sigma, dt, steps) {
            Ok(score) => format!("{{\"ok\":{{\"score\":{score}}}}}"),
            Err(r) => r.to_json(),
        }
    }

    /// Toroidal convolution kernel version string.
    #[wasm_bindgen]
    #[must_use]
    pub fn lenia_version() -> String {
        toroidal_conv2d::KERNEL_VERSION.to_string()
    }

    /// Evaluate the analytic transonic wing screening model.
    #[wasm_bindgen]
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn wing_eval(
        aspect_ratio: f64,
        sweep_deg: f64,
        thickness_ratio: f64,
        max_camber: f64,
        camber_position: f64,
        taper_ratio: f64,
        family_id: u32,
        rib_count: f64,
        cruise_mach: f64,
    ) -> String {
        wing_eval_json(
            aspect_ratio,
            sweep_deg,
            thickness_ratio,
            max_camber,
            camber_position,
            taper_ratio,
            family_id,
            rib_count,
            cruise_mach,
        )
    }

    /// Evaluate the analytic suspension-span screening model.
    #[wasm_bindgen]
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn bridge_eval(
        span_m: f64,
        sag_m: f64,
        deck_stiffness: f64,
        topology_id: u32,
        material_id: u32,
        suspender_count: f64,
        tower_aspect: f64,
        damping: f64,
        truck_pos_m: f64,
    ) -> String {
        bridge_eval_json(
            span_m,
            sag_m,
            deck_stiffness,
            topology_id,
            material_id,
            suspender_count,
            tower_aspect,
            damping,
            truck_pos_m,
        )
    }

    /// Analytic wing/span screening kernel version string.
    #[wasm_bindgen]
    #[must_use]
    pub fn demo_physics_kernel_version() -> String {
        wing_analytic::KERNEL_VERSION.to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unified_viz_and_analytic_wrappers_roundtrip() {
        let ramp = RampSpec {
            r0: 10.0,
            rk: 20.0,
            g0: 20.0,
            gk: 75.0,
            b0: 40.0,
            bk: 115.0,
        };
        heatmap_render_core("sphere", 16, 16, -2.5, 2.5, -2.5, 2.5, "linear", 8.0, &ramp).unwrap();
        assert_eq!(heatmap_rgba_snapshot().len(), 16 * 16 * 4);

        let (n, _) = lenia_init_core(64, 32, 0.052).unwrap();
        assert_eq!(n, 64);
        let (iface, mass) = lenia_step_core(0.15, 0.04, 0.2, 2).unwrap();
        assert!((0.0..=1.0).contains(&iface) && (0.0..=1.0).contains(&mass));

        let wing_s = wing_eval_json(10.5, 25.0, 0.12, 0.035, 0.4, 0.55, 2, 22.0, 0.78);
        assert!(wing_s.starts_with("{\"ok\":{") && wing_s.contains("\"liftToDragRatio\":"));
        let bridge_s = bridge_eval_json(180.0, 22.0, 0.45, 0, 0, 20.0, 0.35, 0.15, 0.0);
        assert!(bridge_s.starts_with("{\"ok\":{") && bridge_s.contains("\"isCompliant\":true"));
    }
}
