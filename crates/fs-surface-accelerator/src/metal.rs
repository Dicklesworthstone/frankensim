//! The Metal backend (Apple silicon): uploads a `Plan` and a batch of `SimState`s and runs
//! `kernel.metal` as one persistent compute dispatch, many steps per launch.
//!
//! Apple GPUs have no hardware FP64, so `kernel.metal` supports both:
//! - difference-form FP32 bulk (`state_f32 = true`, storing `d = w_n - w_{n-1}` in FP32 and keeping
//!   `w` as a compensated `(hi, lo)` double-float pair with bilinearly expanded Airy RHS), and
//! - full 48-bit double-float (`state_f32 = false`, error-free transformations with fast-math off).
//!
//! All threadgroups stay resident (capped at the GPU core count read from `ioreg`) and meet at a
//! two-level atomic grid barrier; mutable state buffers are `coherent(device)` in shared (unified)
//! memory. If Metal leaves a threadgroup unscheduled on a rare launch, `SPIN_LIMIT` trips
//! `BAR_ABORT`, every threadgroup exits, and the host replays the stretch from its saved snapshot.

use crate::plan::{SimState, TPB, from_df, to_df, to_df_slice};
use metal::{CompileOptions, ComputePipelineState, Device, MTLCommandBufferStatus, MTLResourceOptions, MTLSize};

const KERNEL_SRC: &str = include_str!("kernel.metal");

/// Two-level grid barrier storage: root counter, 32 group counters, generation word, abort word.
const BAR_WORDS: usize = 34 * 64;
const BAR_ABORT: usize = 33 * 64;
/// Retries per launch stretch when Metal leaves a threadgroup unscheduled.
const ATTEMPTS: usize = 4;

/// Precision mode for the Metal GPU kernel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MetalStateMode {
    /// Difference-form FP32 `D`/`Dn` + pure FP32 stencils on `W.hi` + compensated `(W.hi, W.lo)`.
    DiffF32,
    /// Difference-form FP32 `D`/`Dn` + compensated `df` stencils on `(W.hi, W.lo)`.
    DiffF32CompStencils,
    /// Full 48-bit double-float state and stencils (with FP32 or `df` Airy per `airy_f32`).
    DoubleFloat,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
#[allow(non_snake_case)]
struct MetalParams {
    B: i32, NT: i32, NB: i32, NC: i32, NI: i32, NCI: i32, NMD: i32, NM: i32, NCON: i32, NCB: i32,
    NFR: i32, NFB: i32, NCAV: i32, NRAD: i32, NLINK: i32, NDRV: i32, NVK: i32, RINGTOT: i32,
    NROWS: i32, NCN: i32, NSEG: i32, KL: i32, KS: i32, KG: i32,
    steps: i32, n0: i32, gstep0: i32, _pad0: i32,
    k: [f32; 2], rate: [f32; 2], gas_density: [f32; 2], gas_bulk_modulus: [f32; 2],

    // Offsets into const device df* cr
    o_bias: i32, o_ia: i32, o_cw: i32, o_cwp: i32, o_cself: i32, o_cs1: i32, o_ms0: i32, o_mass: i32, o_z0: i32,
    o_lapE_val: i32, o_stfE_val: i32, o_visc_val: i32, o_vroot_val: i32,
    o_bh: i32, o_bih2: i32, o_bs1: i32, o_bten: i32, o_bber: i32, o_bairm: i32, o_barea: i32, o_beh: i32,
    o_crest: i32, o_q_weight: i32, o_wg_weight: i32,
    o_cav_vol: i32, o_port_area: i32, o_port_len: i32, o_port_res: i32, o_rad_res: i32,
    o_lk_k: i32, o_lk_c: i32, o_dv_t: i32, o_dv_v: i32,
    o_ct_w: i32, o_ct_gap: i32, o_ct_kk: i32, o_ct_alpha: i32, o_ct_mu: i32, o_ct_comp: i32,
    o_fr_w: i32, o_fr_mu: i32, o_fr_cxx: i32, o_fr_cyy: i32, o_fr_cxy: i32,
    o_st_time: i32, o_st_speed: i32, o_st_clear: i32,
    o_md_w: i32, o_pt_lo: i32, o_pt_hi: i32, o_mic_tau: i32,
    o_airy_df: i32,

    // Offsets into const device float* cf
    of_bias: i32, of_ia: i32, of_cwp: i32, of_cself: i32, of_cs1: i32, of_mass: i32, of_z0: i32,
    of_lapE_val: i32, of_stfE_val: i32, of_visc_val: i32,
    of_bh: i32, of_bih2: i32, of_bs1: i32, of_bten: i32, of_beh: i32,
    of_crest: i32, of_q_weight: i32, of_wg_weight: i32,
    of_airy32: i32,

    // Offsets into const device int* ci
    oi_node_body: i32,
    oi_lapE_col: i32, oi_stfE_col: i32, oi_gtE_core: i32, oi_gtE_slot: i32,
    oi_visc_ptr: i32, oi_visc_col: i32, oi_vroot_ptr: i32, oi_vroot_col: i32, oi_bviscous: i32, oi_bstiff: i32,
    oi_bvk: i32, oi_bcoff: i32, oi_bnc: i32, oi_bitem0: i32, oi_bitem1: i32, oi_bcitem0: i32, oi_bcitem1: i32, oi_bcav: i32, oi_brad: i32,
    oi_cnb: i32, oi_vk_body: i32, oi_bweak: i32, oi_q_ptr: i32, oi_q_a: i32, oi_q_b: i32, oi_wg_ptr: i32, oi_wg_core: i32, oi_wg_other: i32,
    oi_item_body: i32, oi_item_start: i32, oi_item_len: i32, oi_citem_body: i32, oi_citem_start: i32, oi_citem_len: i32,
    oi_cav_hptr: i32, oi_cav_head: i32, oi_cav_port: i32, oi_rad_ptr: i32, oi_rad_body: i32,
    oi_lk_a: i32, oi_lk_b: i32, oi_lnk_ptr: i32, oi_lnk_idx: i32, oi_dv_ptr: i32, oi_drv_ptr: i32, oi_drv_idx: i32,
    oi_cnode: i32, oi_cn_node: i32, oi_cn_body: i32,
    oi_ct_a0: i32, oi_ct_b0: i32, oi_ct_end: i32, oi_ct_node: i32, oi_ct_fx: i32, oi_cb_ptr: i32, oi_cb_idx: i32, oi_ct_has_friction: i32, oi_bc_ptr: i32, oi_bc_idx: i32,
    oi_fr_x0: i32, oi_fr_y0: i32, oi_fr_end: i32, oi_fr_node: i32, oi_fr_contact: i32, oi_fb_ptr: i32, oi_fb_idx: i32,
    oi_st_ptr: i32, oi_st_body: i32, oi_st_contact: i32,
    oi_seg_q0: i32, oi_md_seg: i32, oi_md_node: i32, oi_md_mic: i32, oi_md_delay: i32, oi_mic_roff: i32, oi_mic_rmask: i32,
    oi_pt_ptr: i32, oi_pt_cav: i32, oi_pt_delay: i32,

    // Offsets into coherent(device) device df* sr
    os_W: i32, os_D0: i32, os_D1: i32, os_LW: i32, os_F: i32, os_G: i32, os_TMP: i32,
    os_Q: i32, os_CXX: i32, os_CYY: i32, os_CXY: i32, os_AF: i32,
    os_psiA: i32, os_rprevA: i32, os_budgetA: i32, os_psi1: i32, os_rprev1: i32, os_savf: i32, os_viscous_dissipated: i32,
    os_p1: i32, os_p3: i32, os_pc3: i32, os_p4: i32, os_p7: i32,
    os_port_x: i32, os_port_u: i32, os_port_du: i32, os_LF: i32,
    os_ct_force: i32, os_ct_dnow: i32, os_ct_peak: i32, os_fr_force: i32,
    os_wmat: i32, os_ct_cg: i32, os_ct_cu: i32,
    os_seg_part: i32, os_ring: i32, os_mic_hp: i32,

    // Offsets into coherent(device) device float* sf
    osf_D0: i32, osf_D1: i32, osf_QF: i32, osf_AF: i32,

    // Offsets into coherent(device) device int* si
    osi_ct_active: i32, osi_st_cursor: i32,
}

struct Pack<T> {
    buf: Vec<T>,
}

impl<T: Copy + Default> Pack<T> {
    fn new() -> Self {
        Self { buf: Vec::new() }
    }
    fn push(&mut self, data: &[T]) -> Result<i32, String> {
        let off = i32::try_from(self.buf.len()).map_err(|_| "Metal packed buffer exceeds i32 index limit")?;
        if data.is_empty() {
            self.buf.push(T::default());
        } else {
            self.buf.extend_from_slice(data);
        }
        Ok(off)
    }
    fn alloc(&mut self, n: usize) -> Result<i32, String> {
        let off = i32::try_from(self.buf.len()).map_err(|_| "Metal packed buffer exceeds i32 index limit")?;
        self.buf.resize(self.buf.len() + n.max(1), T::default());
        Ok(off)
    }
}

fn f32s(v: &[f64]) -> Vec<f32> {
    v.iter().map(|&x| x as f32).collect()
}

fn gb(airy_f32: bool) -> usize {
    if airy_f32 { 16 } else { 4 }
}

/// Probe the default Metal device name, if present.
pub fn probe() -> Option<String> {
    Device::system_default().map(|d| d.name().to_owned())
}

/// Maximum resident threadgroups for a persistent grid-barrier kernel on Apple silicon:
/// one per GPU core (`ioreg -rc AGXAccelerator`), overridable via `RENDER_GPU_BLOCKS`.
fn co_resident_blocks() -> Result<u32, String> {
    if let Some(b) = std::env::var("RENDER_GPU_BLOCKS")
        .ok()
        .and_then(|s| s.parse::<u32>().ok())
        .filter(|&b| (1..=256).contains(&b))
    {
        return Ok(b);
    }
    let out = std::process::Command::new("/usr/sbin/ioreg")
        .args(["-rc", "AGXAccelerator"])
        .output()
        .map_err(|e| format!("cannot read GPU core count: {e}"))?;
    let text = String::from_utf8_lossy(&out.stdout);
    text.lines()
        .find_map(|l| {
            l.split_once("\"gpu-core-count\" = ")
                .and_then(|(_, v)| v.trim().parse::<u32>().ok())
        })
        .filter(|&c| (4..=256).contains(&c))
        .ok_or_else(|| "cannot read gpu-core-count from ioreg; set RENDER_GPU_BLOCKS".into())
}

fn new_buffer<T: Copy>(device: &Device, data: &[T]) -> metal::Buffer {
    let bytes = std::mem::size_of_val(data).max(16);
    let b = device.new_buffer(bytes as u64, MTLResourceOptions::StorageModeShared);
    if !data.is_empty() {
        unsafe {
            std::ptr::copy_nonoverlapping(
                data.as_ptr().cast::<u8>(),
                b.contents().cast::<u8>(),
                std::mem::size_of_val(data),
            );
        }
    }
    b
}

fn write_buf<T: Copy>(b: &metal::Buffer, data: &[T]) {
    let bytes = std::mem::size_of_val(data);
    assert!(bytes <= b.length() as usize);
    if bytes > 0 {
        unsafe {
            std::ptr::copy_nonoverlapping(data.as_ptr().cast::<u8>(), b.contents().cast::<u8>(), bytes);
        }
    }
}

fn read_buf<T: Copy>(b: &metal::Buffer, len: usize) -> &[T] {
    assert!(len <= b.length() as usize / std::mem::size_of::<T>());
    unsafe { std::slice::from_raw_parts(b.contents().cast::<T>(), len) }
}

fn source(airy_f32: bool, state_mode: MetalStateMode) -> String {
    let (state_f32, stencil_f32) = match state_mode {
        MetalStateMode::DiffF32 => (1, 1),
        MetalStateMode::DiffF32CompStencils => (1, 0),
        MetalStateMode::DoubleFloat => (0, 0),
    };
    let sloppy = if std::env::var("RENDER_GPU_DF_ADD").as_deref() == Ok("ieee") {
        ""
    } else {
        "#define SLOPPY_ADD\n"
    };
    format!(
        "#define GB {}\n#define AIRY_F32 {}\n#define STATE_F32 {}\n#define STENCIL_F32 {}\n#define BENDING_ROOT_ROWS_PER_NODE {}\n{sloppy}{KERNEL_SRC}",
        gb(airy_f32),
        airy_f32 as i32,
        state_f32,
        stencil_f32,
        fs_vkplate::BENDING_ROOT_ROWS_PER_NODE
    )
}

pub struct Run {
    pub device_name: String,
    pub blocks: u32,
    pub compile_ms: f64,
    pub step_s: f64,
    pub aborts: usize,
    pub bending_loss_j: Vec<f64>,
}

/// Step the batch on Metal. Each callback receives the first step index
/// and pressures in Pa, ordered by step, state, then receiver.
pub fn run(
    batch: &crate::Batch,
    total: usize,
    airy_f32: bool,
    state_mode: MetalStateMode,
    steps_per_launch: usize,
    mut on_block: impl FnMut(usize, &[f64]),
) -> Result<Run, String> {
    if total == 0 || steps_per_launch == 0 {
        return Err("the step count and launch size must be positive".into());
    }
    if i32::try_from(total).is_err() {
        return Err("the trajectory exceeds the Metal step index range".into());
    }
    let plan = batch.plan();
    let sims = batch.states();
    if plan.nb > 64 {
        return Err(format!("Metal kernel supports at most 64 bodies per instrument (got {})", plan.nb));
    }
    let b = sims.len();
    if b == 0 {
        return Err("Metal batch cannot be empty".into());
    }
    let device = Device::system_default().ok_or("no Metal GPU device present")?;
    let t0 = std::time::Instant::now();
    let options = CompileOptions::new();
    // Critical: keep IEEE error-free two_sum / fma intact.
    options.set_fast_math_enabled(false);
    let src = source(airy_f32, state_mode);
    let library = device
        .new_library_with_source(&src, &options)
        .map_err(|e| format!("Metal shader compile failed: {e}"))?;
    let func = library
        .get_function("vk_step", None)
        .map_err(|e| format!("Metal kernel lookup failed: {e}"))?;
    let pipeline: ComputePipelineState = device
        .new_compute_pipeline_state_with_function(&func)
        .map_err(|e| format!("Metal pipeline creation failed: {e}"))?;
    if (pipeline.max_total_threads_per_threadgroup() as usize) < TPB {
        return Err(format!(
            "Metal kernel allows {} threads/group, needs {TPB}",
            pipeline.max_total_threads_per_threadgroup()
        ));
    }
    let compile_ms = t0.elapsed().as_secs_f64() * 1e3;

    let max_blocks = co_resident_blocks()?;
    let (nt, nc, nb, ni, nci) = (plan.nt, plan.nc, plan.nb, plan.item_body.len(), plan.citem_body.len());
    let ncon = plan.ct_gap.len();
    let nrows: usize = plan.bnc.iter().map(|&n| n as usize).sum();
    let work_blocks = (b * ni).max(nrows.div_ceil(8)).max(b).max(1) as u32;
    let blocks = work_blocks.min(max_blocks).max(1);

    let mut cr = Pack::<[f32; 2]>::new();
    let mut cf = Pack::<f32>::new();
    let mut ci = Pack::<i32>::new();
    let mut sr = Pack::<[f32; 2]>::new();
    let mut sf = Pack::<f32>::new();
    let mut si = Pack::<i32>::new();

    let mut p = MetalParams {
        B: i32::try_from(b).map_err(|_| "B overflow")?,
        NT: i32::try_from(nt).map_err(|_| "NT overflow")?,
        NB: i32::try_from(nb).map_err(|_| "NB overflow")?,
        NC: i32::try_from(nc).map_err(|_| "NC overflow")?,
        NI: i32::try_from(ni).map_err(|_| "NI overflow")?,
        NCI: i32::try_from(nci).map_err(|_| "NCI overflow")?,
        NMD: i32::try_from(plan.md_mic.len()).map_err(|_| "NMD overflow")?,
        NM: i32::try_from(plan.nm).map_err(|_| "NM overflow")?,
        NCON: i32::try_from(ncon).map_err(|_| "NCON overflow")?,
        NCB: i32::try_from(plan.cb_ptr.len().max(1) - 1).map_err(|_| "NCB overflow")?,
        NFR: i32::try_from(plan.fr_mu.len()).map_err(|_| "NFR overflow")?,
        NFB: i32::try_from(plan.fb_ptr.len().max(1) - 1).map_err(|_| "NFB overflow")?,
        NCAV: i32::try_from(plan.cav_vol.len()).map_err(|_| "NCAV overflow")?,
        NRAD: i32::try_from(plan.rad_res.len()).map_err(|_| "NRAD overflow")?,
        NLINK: i32::try_from(plan.lk_k.len()).map_err(|_| "NLINK overflow")?,
        NDRV: i32::try_from(plan.dv_node.len()).map_err(|_| "NDRV overflow")?,
        NVK: i32::try_from(plan.vk_body.len()).map_err(|_| "NVK overflow")?,
        RINGTOT: i32::try_from(plan.ringtot).map_err(|_| "RINGTOT overflow")?,
        NROWS: i32::try_from(nrows).map_err(|_| "NROWS overflow")?,
        NCN: i32::try_from(plan.cn_node.len()).map_err(|_| "NCN overflow")?,
        NSEG: i32::try_from(plan.seg_q0.len().max(1) - 1).map_err(|_| "NSEG overflow")?,
        KL: i32::try_from(plan.kl).map_err(|_| "KL overflow")?,
        KS: i32::try_from(plan.ks).map_err(|_| "KS overflow")?,
        KG: i32::try_from(plan.kg).map_err(|_| "KG overflow")?,
        k: to_df(plan.k),
        rate: to_df(plan.rate),
        gas_density: to_df(plan.gas_density),
        gas_bulk_modulus: to_df(plan.gas_bulk_modulus),
        ..Default::default()
    };

    let bih2: Vec<f64> = plan.bh.iter().map(|&h| 1.0 / (h * h)).collect();
    let mut st_ptr = vec![0i32];
    let (mut st_body, mut st_contact, mut st_time, mut st_speed, mut st_clear) = (vec![], vec![], vec![], vec![], vec![]);
    for s in sims {
        for &(t, body, c, v, clear) in &s.strikes {
            st_time.push(t);
            st_body.push(body);
            st_contact.push(c);
            st_speed.push(v);
            st_clear.push(clear);
        }
        st_ptr.push(st_time.len() as i32);
    }
    let st_cursor: Vec<i32> = st_ptr[..b].to_vec();

    // Pack const df arrays
    p.o_bias = cr.push(&to_df_slice(&plan.bias))?;
    p.o_ia = cr.push(&to_df_slice(&plan.ia))?;
    p.o_cw = cr.push(&to_df_slice(&plan.cw))?;
    p.o_cwp = cr.push(&to_df_slice(&plan.cwp))?;
    p.o_cself = cr.push(&to_df_slice(&plan.cself))?;
    p.o_cs1 = cr.push(&to_df_slice(&plan.cs1))?;
    p.o_ms0 = cr.push(&to_df_slice(&plan.ms0))?;
    p.o_mass = cr.push(&to_df_slice(&plan.mass))?;
    p.o_z0 = cr.push(&to_df_slice(&plan.z0))?;
    p.o_lapE_val = cr.push(&to_df_slice(&plan.lap_eval))?;
    p.o_stfE_val = cr.push(&to_df_slice(&plan.stf_eval))?;
    p.o_visc_val = cr.push(&to_df_slice(&plan.visc_val))?;
    p.o_vroot_val = cr.push(&to_df_slice(&plan.vroot_val))?;
    p.o_bh = cr.push(&to_df_slice(&plan.bh))?;
    p.o_bih2 = cr.push(&to_df_slice(&bih2))?;
    p.o_bs1 = cr.push(&to_df_slice(&plan.bs1))?;
    p.o_bten = cr.push(&to_df_slice(&plan.bten))?;
    p.o_bber = cr.push(&to_df_slice(&plan.bber))?;
    p.o_bairm = cr.push(&to_df_slice(&plan.bairm))?;
    p.o_barea = cr.push(&to_df_slice(&plan.barea))?;
    p.o_beh = cr.push(&to_df_slice(&plan.beh))?;
    p.o_crest = cr.push(&to_df_slice(&plan.crest))?;
    p.o_q_weight = cr.push(&to_df_slice(&plan.q_weight))?;
    p.o_wg_weight = cr.push(&to_df_slice(&plan.wg_weight))?;
    p.o_cav_vol = cr.push(&to_df_slice(&plan.cav_vol))?;
    p.o_port_area = cr.push(&to_df_slice(&plan.port_area))?;
    p.o_port_len = cr.push(&to_df_slice(&plan.port_len))?;
    p.o_port_res = cr.push(&to_df_slice(&plan.port_res))?;
    p.o_rad_res = cr.push(&to_df_slice(&plan.rad_res))?;
    p.o_lk_k = cr.push(&to_df_slice(&plan.lk_k))?;
    p.o_lk_c = cr.push(&to_df_slice(&plan.lk_c))?;
    p.o_dv_t = cr.push(&to_df_slice(&plan.dv_t))?;
    p.o_dv_v = cr.push(&to_df_slice(&plan.dv_v))?;
    p.o_ct_w = cr.push(&to_df_slice(&plan.ct_w))?;
    p.o_ct_gap = cr.push(&to_df_slice(&plan.ct_gap))?;
    p.o_ct_kk = cr.push(&to_df_slice(&plan.ct_kk))?;
    p.o_ct_alpha = cr.push(&to_df_slice(&plan.ct_alpha))?;
    p.o_ct_mu = cr.push(&to_df_slice(&plan.ct_mu))?;
    p.o_ct_comp = cr.push(&to_df_slice(&plan.ct_comp))?;
    p.o_fr_w = cr.push(&to_df_slice(&plan.fr_w))?;
    p.o_fr_mu = cr.push(&to_df_slice(&plan.fr_mu))?;
    p.o_fr_cxx = cr.push(&to_df_slice(&plan.fr_cxx))?;
    p.o_fr_cyy = cr.push(&to_df_slice(&plan.fr_cyy))?;
    p.o_fr_cxy = cr.push(&to_df_slice(&plan.fr_cxy))?;
    p.o_st_time = cr.push(&to_df_slice(&st_time))?;
    p.o_st_speed = cr.push(&to_df_slice(&st_speed))?;
    p.o_st_clear = cr.push(&to_df_slice(&st_clear))?;
    p.o_md_w = cr.push(&to_df_slice(&plan.md_w))?;
    p.o_pt_lo = cr.push(&to_df_slice(&plan.pt_lo))?;
    p.o_pt_hi = cr.push(&to_df_slice(&plan.pt_hi))?;
    p.o_mic_tau = cr.push(&to_df_slice(&plan.mic_tau))?;
    p.o_airy_df = if airy_f32 { cr.alloc(1)? } else { cr.push(&to_df_slice(&plan.airy))? };

    // Pack const float arrays (fast FP32 bulk stencils + airy32)
    p.of_bias = cf.push(&f32s(&plan.bias))?;
    p.of_ia = cf.push(&f32s(&plan.ia))?;
    p.of_cwp = cf.push(&f32s(&plan.cwp))?;
    p.of_cself = cf.push(&f32s(&plan.cself))?;
    p.of_cs1 = cf.push(&f32s(&plan.cs1))?;
    p.of_mass = cf.push(&f32s(&plan.mass))?;
    p.of_z0 = cf.push(&f32s(&plan.z0))?;
    p.of_lapE_val = cf.push(&f32s(&plan.lap_eval))?;
    p.of_stfE_val = cf.push(&f32s(&plan.stf_eval))?;
    p.of_visc_val = cf.push(&f32s(&plan.visc_val))?;
    p.of_bh = cf.push(&f32s(&plan.bh))?;
    p.of_bih2 = cf.push(&f32s(&bih2))?;
    p.of_bs1 = cf.push(&f32s(&plan.bs1))?;
    p.of_bten = cf.push(&f32s(&plan.bten))?;
    p.of_beh = cf.push(&f32s(&plan.beh))?;
    p.of_crest = cf.push(&f32s(&plan.crest))?;
    p.of_q_weight = cf.push(&f32s(&plan.q_weight))?;
    p.of_wg_weight = cf.push(&f32s(&plan.wg_weight))?;
    p.of_airy32 = if airy_f32 { cf.push(&f32s(&plan.airy))? } else { cf.alloc(1)? };

    // Pack const int arrays
    let mut has_friction = vec![0i32; ncon];
    for (&contact, &mu) in plan.fr_contact.iter().zip(&plan.fr_mu) {
        let flag = has_friction.get_mut(contact as usize).ok_or("friction contact out of bounds")?;
        if mu > 0.0 || mu.is_nan() {
            *flag = 1;
        }
    }
    p.oi_node_body = ci.push(&plan.node_body)?;
    p.oi_lapE_col = ci.push(&plan.lap_ecol)?;
    p.oi_stfE_col = ci.push(&plan.stf_ecol)?;
    p.oi_gtE_core = ci.push(&plan.gt_ecore)?;
    p.oi_gtE_slot = ci.push(&plan.gt_eslot)?;
    p.oi_visc_ptr = ci.push(&plan.visc_ptr)?;
    p.oi_visc_col = ci.push(&plan.visc_col)?;
    p.oi_vroot_ptr = ci.push(&plan.vroot_ptr)?;
    p.oi_vroot_col = ci.push(&plan.vroot_col)?;
    p.oi_bviscous = ci.push(&plan.bviscous)?;
    p.oi_bstiff = ci.push(&plan.bstiff)?;
    p.oi_bvk = ci.push(&plan.bvk)?;
    p.oi_bcoff = ci.push(&plan.bcoff)?;
    p.oi_bnc = ci.push(&plan.bnc)?;
    p.oi_bitem0 = ci.push(&plan.bitem0)?;
    p.oi_bitem1 = ci.push(&plan.bitem1)?;
    p.oi_bcitem0 = ci.push(&plan.bcitem0)?;
    p.oi_bcitem1 = ci.push(&plan.bcitem1)?;
    p.oi_bcav = ci.push(&plan.bcav)?;
    p.oi_brad = ci.push(&plan.brad)?;
    p.oi_cnb = ci.push(&plan.cnb)?;
    p.oi_vk_body = ci.push(&plan.vk_body)?;
    p.oi_bweak = ci.push(&plan.bweak)?;
    p.oi_q_ptr = ci.push(&plan.q_ptr)?;
    p.oi_q_a = ci.push(&plan.q_a)?;
    p.oi_q_b = ci.push(&plan.q_b)?;
    p.oi_wg_ptr = ci.push(&plan.wg_ptr)?;
    p.oi_wg_core = ci.push(&plan.wg_core)?;
    p.oi_wg_other = ci.push(&plan.wg_other)?;
    p.oi_item_body = ci.push(&plan.item_body)?;
    p.oi_item_start = ci.push(&plan.item_start)?;
    p.oi_item_len = ci.push(&plan.item_len)?;
    p.oi_citem_body = ci.push(&plan.citem_body)?;
    p.oi_citem_start = ci.push(&plan.citem_start)?;
    p.oi_citem_len = ci.push(&plan.citem_len)?;
    p.oi_cav_hptr = ci.push(&plan.cav_hptr)?;
    p.oi_cav_head = ci.push(&plan.cav_head)?;
    p.oi_cav_port = ci.push(&plan.cav_port)?;
    p.oi_rad_ptr = ci.push(&plan.rad_ptr)?;
    p.oi_rad_body = ci.push(&plan.rad_body)?;
    p.oi_lk_a = ci.push(&plan.lk_a)?;
    p.oi_lk_b = ci.push(&plan.lk_b)?;
    p.oi_lnk_ptr = ci.push(&plan.lnk_ptr)?;
    p.oi_lnk_idx = ci.push(&plan.lnk_idx)?;
    p.oi_dv_ptr = ci.push(&plan.dv_ptr)?;
    p.oi_drv_ptr = ci.push(&plan.drv_ptr)?;
    p.oi_drv_idx = ci.push(&plan.drv_idx)?;
    p.oi_cnode = ci.push(&plan.cnode)?;
    p.oi_cn_node = ci.push(&plan.cn_node)?;
    p.oi_cn_body = ci.push(&plan.cn_body)?;
    p.oi_ct_a0 = ci.push(&plan.ct_a0)?;
    p.oi_ct_b0 = ci.push(&plan.ct_b0)?;
    p.oi_ct_end = ci.push(&plan.ct_end)?;
    p.oi_ct_node = ci.push(&plan.ct_node)?;
    p.oi_ct_fx = ci.push(&plan.ct_fx)?;
    p.oi_cb_ptr = ci.push(&plan.cb_ptr)?;
    p.oi_cb_idx = ci.push(&plan.cb_idx)?;
    p.oi_ct_has_friction = ci.push(&has_friction)?;
    p.oi_bc_ptr = ci.push(&plan.bc_ptr)?;
    p.oi_bc_idx = ci.push(&plan.bc_idx)?;
    p.oi_fr_x0 = ci.push(&plan.fr_x0)?;
    p.oi_fr_y0 = ci.push(&plan.fr_y0)?;
    p.oi_fr_end = ci.push(&plan.fr_end)?;
    p.oi_fr_node = ci.push(&plan.fr_node)?;
    p.oi_fr_contact = ci.push(&plan.fr_contact)?;
    p.oi_fb_ptr = ci.push(&plan.fb_ptr)?;
    p.oi_fb_idx = ci.push(&plan.fb_idx)?;
    p.oi_st_ptr = ci.push(&st_ptr)?;
    p.oi_st_body = ci.push(&st_body)?;
    p.oi_st_contact = ci.push(&st_contact)?;
    p.oi_seg_q0 = ci.push(&plan.seg_q0)?;
    p.oi_md_seg = ci.push(&plan.md_seg)?;
    p.oi_md_node = ci.push(&plan.md_node)?;
    p.oi_md_mic = ci.push(&plan.md_mic)?;
    p.oi_md_delay = ci.push(&plan.md_delay)?;
    p.oi_mic_roff = ci.push(&plan.mic_roff)?;
    p.oi_mic_rmask = ci.push(&plan.mic_rmask)?;
    p.oi_pt_ptr = ci.push(&plan.pt_ptr)?;
    p.oi_pt_cav = ci.push(&plan.pt_cav)?;
    p.oi_pt_delay = ci.push(&plan.pt_delay)?;

    // Pack mutable state: W = s.w (compensated df), D0 = s.w - s.wp
    let cat = |f: &dyn Fn(&SimState) -> &Vec<f64>| sims.iter().flat_map(|s| f(s).iter().copied()).collect::<Vec<f64>>();
    let cati = |f: &dyn Fn(&SimState) -> &Vec<i32>| sims.iter().flat_map(|s| f(s).iter().copied()).collect::<Vec<i32>>();
    let w_init = cat(&|s| &s.w);
    let d0_init: Vec<f64> = sims
        .iter()
        .flat_map(|s| s.w.iter().zip(&s.wp).map(|(&w, &wp)| w - wp))
        .collect();
    let bp = b.next_multiple_of(gb(airy_f32));
    let twice = |v: Vec<f64>| v.iter().copied().chain(v.iter().copied()).collect::<Vec<f64>>();

    p.os_W = sr.push(&to_df_slice(&w_init))?;
    p.os_D0 = sr.push(&to_df_slice(&d0_init))?;
    p.os_D1 = sr.alloc(b * nt)?;
    p.os_LW = sr.alloc(b * nt)?;
    p.os_F = sr.alloc(b * nt)?;
    p.os_G = sr.alloc(b * nt)?;
    p.os_TMP = sr.alloc(b * nt)?;
    p.os_Q = sr.alloc(bp * nc)?;
    p.os_CXX = sr.alloc(b * nc)?;
    p.os_CYY = sr.alloc(b * nc)?;
    p.os_CXY = sr.alloc(b * nc)?;
    p.os_AF = sr.alloc(bp * nc)?;
    p.os_psiA = sr.push(&to_df_slice(&cat(&|s| &s.psi)))?;
    p.os_rprevA = sr.push(&to_df_slice(&cat(&|s| &s.rprev)))?;
    p.os_budgetA = sr.push(&to_df_slice(&cat(&|s| &s.budget)))?;
    p.os_psi1 = sr.alloc(b * nb)?;
    p.os_rprev1 = sr.alloc(b * nb)?;
    p.os_savf = sr.alloc(b * nb)?;
    p.os_viscous_dissipated = sr.push(&to_df_slice(&cat(&|s| &s.viscous_dissipated)))?;
    p.os_p1 = sr.alloc(b * ni * 4)?;
    p.os_p3 = sr.alloc(b * ni)?;
    p.os_pc3 = sr.alloc(b * nci)?;
    p.os_p4 = sr.alloc(b * ni * 5)?;
    p.os_p7 = sr.alloc(b * ni * 4)?;
    p.os_port_x = sr.push(&to_df_slice(&twice(cat(&|s| &s.port_x))))?;
    p.os_port_u = sr.push(&to_df_slice(&twice(cat(&|s| &s.port_u))))?;
    p.os_port_du = sr.push(&to_df_slice(&twice(cat(&|s| &s.port_du))))?;
    p.os_LF = sr.alloc(b * plan.lk_k.len())?;
    p.os_ct_force = sr.push(&to_df_slice(&cat(&|s| &s.ct_force)))?;
    p.os_ct_dnow = sr.push(&to_df_slice(&cat(&|s| &s.ct_dnow)))?;
    p.os_ct_peak = sr.push(&to_df_slice(&cat(&|s| &s.ct_peak)))?;
    p.os_fr_force = sr.alloc(b * plan.fr_mu.len())?;
    p.os_wmat = sr.alloc(b * nb * 3)?;
    p.os_ct_cg = sr.alloc(b * nb)?;
    p.os_ct_cu = sr.alloc(b * nb)?;
    p.os_seg_part = sr.alloc(b * plan.seg_q0.len().saturating_sub(1))?;
    p.os_ring = sr.alloc(b * plan.ringtot)?;
    p.os_mic_hp = sr.push(&to_df_slice(&cat(&|s| &s.mic_hp)))?;

    p.osf_D0 = sf.push(&f32s(&d0_init))?;
    p.osf_D1 = sf.alloc(b * nt)?;
    p.osf_QF = sf.alloc(bp * nc)?;
    p.osf_AF = sf.alloc(bp * nc)?;

    p.osi_ct_active = si.push(&cati(&|s| &s.ct_active))?;
    p.osi_st_cursor = si.push(&st_cursor)?;

    // Keep each Metal command buffer short enough to stay well below macOS GPU watchdog limits
    // while keeping launch overhead negligible.
    let spl = steps_per_launch.min(total).min(24_000);
    let out_len = spl.checked_mul(b).and_then(|n| n.checked_mul(plan.nm))
        .filter(|&n| i32::try_from(n).is_ok())
        .ok_or("the launch exceeds the Metal pressure index range")?;

    let b_params = new_buffer(&device, &[p]);
    let b_cr = new_buffer(&device, &cr.buf);
    let b_cf = new_buffer(&device, &cf.buf);
    let b_ci = new_buffer(&device, &ci.buf);
    let b_cl = new_buffer(&device, &plan.airy_off);
    let b_sr = new_buffer(&device, &sr.buf);
    let b_sf = new_buffer(&device, &sf.buf);
    let b_si = new_buffer(&device, &si.buf);
    let b_af = new_buffer(&device, &[0i32; 4]);
    let b_out = new_buffer(&device, &vec![[0.0f32; 2]; out_len]);
    let b_bar = new_buffer(&device, &[0u32; BAR_WORDS]);

    let queue = device.new_command_queue();
    let sr_len = sr.buf.len();
    let sf_len = sf.buf.len();
    let si_len = si.buf.len();
    let mut snap_sr = vec![[0.0f32; 2]; sr_len];
    let mut snap_sf = vec![0.0f32; sf_len];
    let mut snap_si = vec![0i32; si_len];
    let mut host_out = vec![0.0f64; out_len];

    let mut done = 0usize;
    let mut aborts = 0usize;
    let t_step = std::time::Instant::now();
    while done < total {
        let steps = spl.min(total - done);
        p.steps = steps as i32;
        p.n0 = done as i32;
        p.gstep0 = done as i32;
        write_buf(&b_params, &[p]);
        // Snapshot mutable state before the launch so an unscheduled-threadgroup abort can replay cleanly.
        snap_sr.copy_from_slice(read_buf::<[f32; 2]>(&b_sr, sr_len));
        snap_sf.copy_from_slice(read_buf::<f32>(&b_sf, sf_len));
        snap_si.copy_from_slice(read_buf::<i32>(&b_si, si_len));

        let mut attempt = 0usize;
        loop {
            attempt += 1;
            write_buf(&b_bar, &[0u32; BAR_WORDS]);
            let cb = queue.new_command_buffer();
            let enc = cb.new_compute_command_encoder();
            enc.set_compute_pipeline_state(&pipeline);
            for (idx, buf) in [
                &b_params, &b_cr, &b_cf, &b_ci, &b_cl, &b_sr, &b_sf, &b_si, &b_af, &b_out, &b_bar,
            ]
            .into_iter()
            .enumerate()
            {
                enc.set_buffer(idx as u64, Some(buf), 0);
            }
            enc.dispatch_thread_groups(
                MTLSize::new(blocks as u64, 1, 1),
                MTLSize::new(TPB as u64, 1, 1),
            );
            enc.end_encoding();
            cb.commit();
            cb.wait_until_completed();
            if cb.status() != MTLCommandBufferStatus::Completed {
                return Err(format!("Metal command buffer ended {:?}", cb.status()));
            }
            if read_buf::<u32>(&b_bar, BAR_WORDS)[BAR_ABORT] == 0 {
                break;
            }
            aborts += 1;
            if attempt >= ATTEMPTS {
                return Err(format!(
                    "Metal launch aborted {attempt} times (a threadgroup was not scheduled; try RENDER_GPU_BLOCKS={})",
                    (blocks / 2).max(1)
                ));
            }
            write_buf(&b_sr, &snap_sr);
            write_buf(&b_sf, &snap_sf);
            write_buf(&b_si, &snap_si);
        }
        let raw_df = read_buf::<[f32; 2]>(&b_out, steps * b * plan.nm);
        for (dst, &src_val) in host_out[..steps * b * plan.nm].iter_mut().zip(raw_df) {
            *dst = from_df(src_val);
        }
        on_block(done, &host_out[..steps * b * plan.nm]);
        done += steps;
    }

    let step_s = t_step.elapsed().as_secs_f64();
    let sr_final = read_buf::<[f32; 2]>(&b_sr, sr_len);
    let visc_off = p.os_viscous_dissipated as usize;
    let bending_loss_j = (0..b * nb).map(|idx| from_df(sr_final[visc_off + idx])).collect();
    let mode_tag = match state_mode {
        MetalStateMode::DiffF32 => "f32-diff",
        MetalStateMode::DiffF32CompStencils => "f32-diff+df-stencil",
        MetalStateMode::DoubleFloat => "double-float",
    };
    let device_name = format!(
        "{} (Metal, {mode_tag}, airy {}, {blocks} TGs x {TPB})",
        device.name(),
        if airy_f32 { "f32" } else { "df" }
    );
    Ok(Run {
        device_name,
        blocks,
        compile_ms,
        step_s,
        aborts,
        bending_loss_j,
    })
}
