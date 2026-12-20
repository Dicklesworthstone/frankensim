//! Generic, 100% safe-Rust browser/WASM surface for declarative `.fsim`
//! aeroacoustic devices (`#![forbid(unsafe_code)]`).
//!
//! Zero instrument names, dimensions, or presets exist here: callers supply
//! any declarative `.fsim` device text at runtime (`load_fsim`), query its
//! compiled 3D `Frep` CSG slices (`csg_slice`), and step audio + telemetry
//! blocks (`step_block`).

#![forbid(unsafe_code)]

use fs_couple::aeroacoustic_device::{
    AeroacousticDevice, AeroacousticDeviceSpec, DEVICE_JET_NODES, DEVICE_SAMPLE_RATE,
    MAX_SIDE_PORTS,
};
use std::cell::RefCell;

/// Audio frames generated per real-time callback block.
pub const BLOCK_FRAMES: usize = 128;
/// Telemetry downsampling stride (16 snapshots per 128-frame block = 6 kHz).
pub const TELEMETRY_STRIDE: usize = 8;
const SCALARS: usize = 16;
const JET_POINTS: usize = DEVICE_JET_NODES + 1;
// The live editor keeps 4096 probe rows, with a 64 MiB history budget.
const MAX_PROBES: usize = 4096;

struct ActiveDevice {
    device: AeroacousticDevice,
    header: Vec<f32>,
    block: Vec<f32>,
    probes_per_snap: usize,
    bore_nodes: usize,
    port_count: usize,
}

thread_local! {
    static ACTIVE: RefCell<Option<ActiveDevice>> = const { RefCell::new(None) };
}

/// Parse any declarative `.fsim` device description and return its packed
/// generic geometry header (`28 + 4 * port_count` floats).
///
/// # Errors
/// Returns a refusal string if `.fsim` syntax or physical parameters are invalid.
pub fn load_fsim(src: &str, flags: u32) -> Result<Vec<f32>, String> {
    let spec = AeroacousticDeviceSpec::parse_fsim(src)?;
    let port_count = spec.side_ports.len().min(MAX_SIDE_PORTS);
    // Bound the mesh before allocating any arrays. A maximal u32 cell
    // count would wrap cells + 1 on wasm32.
    if spec.duct_cells > MAX_PROBES - (SCALARS + 1 + JET_POINTS + 2 * port_count + 2) {
        return Err("Duct mesh exceeds the 4096-column telemetry budget".into());
    }
    let device = AeroacousticDevice::from_spec(spec, flags)?;
    let s = &device.spec;
    let bore_nodes = device.duct_node_count();
    let probes = SCALARS + bore_nodes + JET_POINTS + 2 * port_count + 2;

    let mut header = vec![
        2.0,
        DEVICE_SAMPLE_RATE as f32,
        BLOCK_FRAMES as f32,
        TELEMETRY_STRIDE as f32,
        probes as f32,
        (bore_nodes - 1) as f32,
        DEVICE_JET_NODES as f32,
        port_count as f32,
        s.duct_length_m as f32,
        s.bore_radius_m as f32,
        s.outer_radius_m as f32,
        s.wall_thickness_m as f32,
        (s.duct_length_m - s.tube_start_m) as f32,
        (s.collar_end_m - s.tube_start_m) as f32,
        (s.collar_end_m + s.jet_edge.channel_length_m + 0.5 * s.jet_edge.cutup_length_m) as f32,
        s.jet_edge.channel_width_m as f32,
        s.jet_edge.channel_height_in_m as f32,
        s.jet_edge.channel_height_out_m as f32,
        s.jet_edge.channel_length_m as f32,
        s.jet_edge.cutup_length_m as f32,
        s.jet_edge.aperture_width_m as f32,
        s.jet_edge.aperture_wall_m as f32,
        s.wedge_length_m as f32,
        s.wedge_angle_rad as f32,
        s.stub_length_m as f32,
        s.edge_y_m() as f32,
        s.jet_edge.edge_offset_m as f32,
        s.tube_start_m as f32,
    ];
    for p in s.side_ports.iter().take(port_count) {
        header.extend([p.x_m, p.radius_m, p.chimney_m, p.main_radius_m].map(|v| v as f32));
    }

    let out = header.clone();
    let block = vec![0.0; BLOCK_FRAMES + (BLOCK_FRAMES / TELEMETRY_STRIDE) * probes];
    ACTIVE.with(|slot| {
        *slot.borrow_mut() = Some(ActiveDevice {
            device,
            header,
            block,
            probes_per_snap: probes,
            bore_nodes,
            port_count,
        });
    });
    Ok(out)
}

/// Copy of the currently loaded device's geometry header.
#[must_use]
pub fn current_header() -> Vec<f32> {
    ACTIVE.with(|slot| {
        slot.borrow()
            .as_ref()
            .map_or_else(Vec::new, |e| e.header.clone())
    })
}

/// Number of presets declared in the loaded `.fsim` file.
#[must_use]
pub fn preset_count() -> u32 {
    ACTIVE.with(|slot| {
        slot.borrow()
            .as_ref()
            .map_or(0, |e| e.device.spec.presets.len() as u32)
    })
}

/// Side-port bitmask of preset `index` in the loaded `.fsim` file.
#[must_use]
pub fn preset_mask(index: u32) -> u32 {
    ACTIVE.with(|slot| {
        slot.borrow()
            .as_ref()
            .and_then(|e| e.device.spec.presets.get(index as usize))
            .map_or(u32::MAX, |p| p.open_mask)
    })
}

/// Nominal drive pressure `[Pa]` of preset `index` in the loaded `.fsim` file.
#[must_use]
pub fn preset_drive(index: u32) -> f64 {
    ACTIVE.with(|slot| {
        slot.borrow()
            .as_ref()
            .and_then(|e| e.device.spec.presets.get(index as usize))
            .map_or(0.0, |p| p.drive_pa)
    })
}

/// Rasterize the active device's compiled 3D `Frep` CSG regions over a sagittal `(x, y, z=0)` grid.
#[must_use]
pub fn csg_slice(x0: f64, x1: f64, y0: f64, y1: f64, nx: usize, ny: usize) -> Vec<u8> {
    if nx == 0 || ny == 0 || nx > 131_072 / ny || ![x0, x1, y0, y1].into_iter().all(f64::is_finite)
    {
        return Vec::new();
    }
    ACTIVE.with(|slot| {
        slot.borrow().as_ref().map_or_else(Vec::new, |e| {
            e.device
                .spec
                .csg
                .sample_slice_xy(x0, x1, y0, y1, 0.0, nx, ny)
        })
    })
}

/// Step the loaded device by 128 audio frames (`48 kHz`) and copy `[audio(128), telemetry]` into `dst`.
///
/// # Errors
/// Returns a refusal message if no device is loaded, controls are out of range, or output is non-finite.
pub fn step_block_into(
    open_mask: u32,
    drive_pa: f64,
    edge_offset_m: f64,
    articulation: f64,
    vibrato_depth: f64,
    turbulence_gain: f64,
    dst: &mut Vec<f32>,
) -> Result<(), String> {
    ACTIVE.with(|slot| {
        let mut binding = slot.borrow_mut();
        let Some(engine) = binding.as_mut() else {
            return Err("no .fsim device loaded".into());
        };
        engine.device.set_control(
            open_mask,
            drive_pa,
            edge_offset_m,
            articulation,
            vibrato_depth,
            turbulence_gain,
        )?;
        let probes = engine.probes_per_snap;
        let bore_nodes = engine.bore_nodes;
        let port_count = engine.port_count;
        let (audio, trace) = engine.block.split_at_mut(BLOCK_FRAMES);
        for (i, sample_out) in audio.iter_mut().enumerate() {
            let s = engine.device.sample();
            *sample_out = s.microphone_pa as f32;
            if !sample_out.is_finite() {
                return Err("non-finite acoustic sample".into());
            }
            if i % TELEMETRY_STRIDE == 0 {
                let j = s.jet;
                let base = (i / TELEMETRY_STRIDE) * probes;
                let t = &mut trace[base..base + probes];
                t[0..16].copy_from_slice(
                    &[
                        s.drive_pressure_pa,
                        s.inlet_duct_pressure_pa,
                        j.jet_speed,
                        j.core_speed,
                        j.reynolds,
                        j.jet_flow,
                        j.aperture_flow,
                        j.tip_displacement,
                        j.force_drive,
                        j.force_duct,
                        j.force_jet_dipole,
                        j.force_vortex,
                        j.force_turbulence,
                        j.force_radiation,
                        j.force_net,
                        s.end_flow_m3_s,
                    ]
                    .map(|v| v as f32),
                );
                let mut cursor = SCALARS;
                for idx in 0..bore_nodes {
                    t[cursor + idx] = engine.device.duct_pressure(idx) as f32;
                }
                cursor += bore_nodes;
                let jet_prof = engine.device.jet_profile();
                for idx in 0..JET_POINTS {
                    t[cursor + idx] = jet_prof[idx] as f32;
                }
                cursor += JET_POINTS;
                let opens = engine.device.openings();
                for p in 0..port_count {
                    t[cursor + p] = opens.get(p).copied().unwrap_or(0.0) as f32;
                    t[cursor + port_count + p] = engine.device.port_flow(p) as f32;
                }
                cursor += 2 * port_count;
                t[cursor] = s.microphone_pa as f32;
                t[cursor + 1] = j.edge_half_width as f32;
            }
        }
        dst.clear();
        dst.extend_from_slice(&engine.block);
        Ok(())
    })
}
