//! render-gpu: the fs-vkplate drum kit rendered on a GPU when one is present (Metal on Apple silicon,
//! CUDA on NVIDIA), on the CPU otherwise.
//!
//!   render-gpu PIECE HITS.csv OUT.wav SECONDS [--backend auto|cpu|cuda|metal] [--state auto|f32|f32-comp|df|f64] [--airy f64|f32] [--device N|all]
//!   render-gpu --batch PIECE SECONDS OUT_PREFIX HITS1.csv [HITS2.csv ...]   (one simulation per list, in lockstep)
//!   render-gpu --check PIECE SECONDS [--backend auto|cuda|metal] [--state auto|f32|f32-comp|df|f64] [--airy f64|f32]
//!   --exact-friction-order: frictions in the CPU's list order (slow; --check always uses it)
//!   --preset-heads: render a drum's recording-fitted preset heads; without it, drum pieces refuse (.370)
//!   render-gpu PIECE HITS.csv OUT.wav SECONDS --chunks N [--preroll S]       (N overlapping chunks at once)
//!
//! PIECE and HITS.csv are those of fs-vkplate's `perform` example. The CPU path IS `fs_vkplate::kit::render`;
//! the GPU path steps the same exported instrument (fs_vkplate::Instrument::image) in one persistent kernel.

#[cfg(any(all(feature = "cuda", not(target_os = "macos")), all(feature = "metal", target_os = "macos")))]
use fs_surface_accelerator::Batch;
#[cfg(all(feature = "cuda", not(target_os = "macos")))]
use fs_surface_accelerator::cuda;
#[cfg(all(feature = "metal", target_os = "macos"))]
use fs_surface_accelerator::metal;

use fs_vkplate::kit::{self, Piece};
use std::time::Instant;

/// The default refuses drums: their only card-free heads are the presets, whose T60 was fitted to
/// recordings (bead .370, DONE-WHEN 1). The sourced heads carry a head-radiation load this GPU path does
/// not have, so render them natively (fs-vkplate's examples). `--preset-heads` renders the fitted heads
/// on purpose, and says so in the notes.
pub const PRESET_HEADS_REFUSAL: &str = "drum heads: the default refuses the card-free preset heads, whose T60 was fitted to recordings (.370); render the sourced heads natively (fs-vkplate examples), or pass --preset-heads to render the fitted heads on purpose";
pub const PRESET_HEADS_RECEIPT: &str = "heads: PRESET, recording-fitted T60 (opt-in --preset-heads); not a sourced head loss";

fn piece(name: &str, hits: &[(f64, f64)], preset_heads: bool, grid_scale: f64) -> Result<Piece, String> {
    // Bound this diagnostic knob before allocating/factoring a mesh. In
    // particular, tiny finite scales can overflow the grid's integer extent.
    if !grid_scale.is_finite() || !(0.5..=8.0).contains(&grid_scale) {
        return Err("--grid-scale must be within 0.5..=8 (mesh resource bound)".into());
    }
    let cym = |r: f64, tip: f64| hits.iter().map(|&(t, v)| (t, v, r, tip)).collect::<Vec<_>>();
    let grid = |mut spec: kit::CymbalSpec| { spec.grid *= grid_scale; spec };
    let drum = |spec: kit::DrumSpec| {
        if grid_scale != 1.0 {
            return Err("--grid-scale currently supports hi-hat, splash, crash and ride only".into());
        }
        if !preset_heads {
            return Err(PRESET_HEADS_REFUSAL.to_string());
        }
        let mut p = kit::drum(&spec, hits)?;
        p.notes.push(PRESET_HEADS_RECEIPT.into());
        Ok(p)
    };
    match name {
        "kick" => drum(kit::kick()),
        "snare" => drum(kit::snare()),
        "snare-off" => drum(kit::snare_wires_off()),
        "tom-12" => drum(kit::tom(12.0)),
        "tom-14" => drum(kit::tom(14.0)),
        "hihat-closed" => kit::hihat_scaled(0.0, 80.0, hits, grid_scale),
        "hihat-open" => kit::hihat_scaled(0.002, 0.0, hits, grid_scale),
        "splash" => kit::cymbal(&grid(kit::splash()), &cym(0.78, 0.005)),
        "crash" => kit::cymbal(&grid(kit::crash()), &cym(0.95, 0.008)),
        "ride" => kit::cymbal(&grid(kit::ride()), &cym(0.6, 0.004)),
        other => Err(format!("unknown piece {other}")),
    }
}

fn read_hits(path: &str, seconds: f64) -> Vec<(f64, f64)> {
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| die(&format!("{path}: {e}")));
    kit::parse_score(&text, seconds).unwrap_or_else(|e| die(&format!("{path}: {e}")))
}

fn die(msg: &str) -> ! {
    eprintln!("render-gpu: {msg}");
    std::process::exit(1)
}

#[derive(Clone, Copy, PartialEq)]
enum Backend {
    Auto,
    Cpu,
    Cuda,
    Metal,
}

#[derive(Clone, Copy, PartialEq)]
enum StatePrecision {
    Auto,
    F32,
    F32Comp,
    Df,
    F64,
}

#[derive(Clone, Copy)]
struct Opts {
    backend: Backend,
    state: StatePrecision,
    airy_f32: Option<bool>,
    device: usize,
    all_devices: bool,
    launch_s: f64,
    chunks: usize,
    preroll: f64,
    exact_friction: bool,
    preset_heads: bool,
    grid_scale: f64,
}

fn threads() -> usize {
    std::thread::available_parallelism().map_or(1, |n| n.get().min(2))
}

/// Whether to step on the GPU: `cuda`/`metal` insists, `auto` falls back to the CPU (and says so).
fn use_gpu(o: &Opts) -> bool {
    match o.backend {
        Backend::Cpu => false,
        Backend::Metal => {
            #[cfg(all(feature = "metal", target_os = "macos"))]
            {
                match metal::probe() {
                    Some(name) => {
                        eprintln!("GPU: {name} (Metal)");
                        return true;
                    }
                    None => die("no Metal GPU device present"),
                }
            }
            #[cfg(not(all(feature = "metal", target_os = "macos")))]
            {
                die("no Metal support in this build (requires macOS with the `metal` feature)")
            }
        }
        Backend::Cuda => {
            #[cfg(all(feature = "cuda", not(target_os = "macos")))]
            {
                match cuda::probe(o.device) {
                    Some(name) => {
                        eprintln!("GPU: {name} (CUDA device {})", o.device);
                        return true;
                    }
                    None => die("no CUDA driver or device"),
                }
            }
            #[cfg(not(all(feature = "cuda", not(target_os = "macos"))))]
            {
                die("no CUDA support in this build (built without the `cuda` feature, or for macOS)")
            }
        }
        Backend::Auto => {
            #[cfg(all(feature = "metal", target_os = "macos"))]
            {
                match metal::probe() {
                    Some(name) => {
                        eprintln!("GPU: {name} (Metal)");
                        return true;
                    }
                    None => {
                        eprintln!("no Metal device: rendering on the CPU");
                        return false;
                    }
                }
            }
            #[cfg(all(feature = "cuda", not(target_os = "macos")))]
            {
                match cuda::probe(o.device) {
                    Some(name) => {
                        eprintln!("GPU: {name} (CUDA device {})", o.device);
                        return true;
                    }
                    None => {
                        eprintln!("no CUDA device: rendering on the CPU");
                        return false;
                    }
                }
            }
            #[cfg(not(any(all(feature = "cuda", not(target_os = "macos")), all(feature = "metal", target_os = "macos"))))]
            {
                eprintln!("built without GPU support: rendering on the CPU");
                false
            }
        }
    }
}

#[cfg(any(all(feature = "cuda", not(target_os = "macos")), all(feature = "metal", target_os = "macos")))]
fn prepare_grid(pieces: &mut [Piece], o: &Opts, devices: usize, blocks: usize) -> Result<Batch, String> {
    let mut models: Vec<_> = pieces.iter_mut().map(|p| &mut p.instrument).collect();
    let nodes: usize = models.first().ok_or("empty batch")?.bodies.iter().map(|b| b.n).sum();
    let item = (nodes * models.len().div_ceil(devices)).div_ceil(blocks).next_multiple_of(32).clamp(64, 256);
    Batch::prepare(&mut models, threads(), item, o.exact_friction)
}

/// Raw microphone samples of every simulation (internal rate, settle included) stepped on CUDA.
#[cfg(all(feature = "cuda", not(target_os = "macos")))]
fn gpu_raw(pieces: &mut [Piece], total: usize, o: &Opts) -> Result<Vec<Vec<Vec<f64>>>, String> {
    let state_f32 = match o.state {
        StatePrecision::Auto | StatePrecision::F32 | StatePrecision::F32Comp | StatePrecision::Df => true,
        StatePrecision::F64 => false,
    };
    let airy_f32 = o.airy_f32.unwrap_or(state_f32);
    let t = Instant::now();
    let gpus = if o.all_devices { cuda::device_count() } else { 1 };
    if gpus == 0 { return Err("no CUDA devices".into()); }
    let batch = prepare_grid(pieces, o, gpus, 128)?;
    let (pl, sims) = (batch.plan(), batch.states());
    let nvk = pl.vk_body.len();
    eprintln!(
        "plan: {} nodes, {} plate core nodes in {nvk} Airy inverse(s) ({:.0} MB as {}), state {}, {} contacts in {} batches, {} frictions in {} batches, {:.1} s",
        pl.nt,
        pl.nc,
        pl.airy.len() as f64 * if airy_f32 { 4.0 } else { 8.0 } / 1e6,
        if airy_f32 { "f32" } else { "f64" },
        if state_f32 { "f32-diff" } else { "f64" },
        pl.ct_gap.len(),
        pl.cb_ptr.len().saturating_sub(1),
        pl.fr_mu.len(),
        pl.fb_ptr.len().saturating_sub(1),
        t.elapsed().as_secs_f64()
    );
    // the batch split over the GPUs in use, one host thread per GPU
    let devices: Vec<usize> = if o.all_devices { (0..gpus).collect() } else { vec![o.device] };
    let nm = pl.nm;
    let groups: Vec<std::ops::Range<usize>> = (0..devices.len())
        .map(|g| sims.len() * g / devices.len()..sims.len() * (g + 1) / devices.len())
        .filter(|r| !r.is_empty())
        .collect();
    let spl = ((o.launch_s * pl.rate) as usize).max(1);
    let first_dev = devices[0];
    let t = Instant::now();
    let results: Vec<(Vec<Vec<Vec<f64>>>, cuda::Run)> = std::thread::scope(|sc| {
        let handles: Vec<_> = groups
            .iter()
            .zip(&devices)
            .map(|(r, &dev)| {
                let batch = &batch;
                sc.spawn(move || {
                    let b = r.len();
                    let mut raw = vec![vec![Vec::with_capacity(total); nm]; b];
                    let mut last = Instant::now();
                    let run = cuda::run(batch, r.clone(), total, airy_f32, state_f32, dev, spl, |first, s| {
                        let steps = s.len() / (b * nm);
                        for i in 0..steps {
                            for sim in 0..b {
                                for m in 0..nm {
                                    raw[sim][m].push(s[(i * b + sim) * nm + m]);
                                }
                            }
                        }
                        if dev == first_dev && last.elapsed().as_secs_f64() > 2.0 {
                            last = Instant::now();
                            eprint!("\r{:5.1} %", 100.0 * (first + steps) as f64 / total as f64);
                        }
                    })
                    .unwrap_or_else(|e| die(&format!("device {dev}: {e}")));
                    (raw, run)
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap_or_else(|_| die("a GPU thread panicked"))).collect()
    });
    let elapsed = t.elapsed().as_secs_f64();
    let audio = total as f64 / pl.rate;
    let mut raw = vec![];
    for (r, run) in results {
        eprintln!(
            "\r{} on {} blocks: {} x {:.2} s simulated in {:.2} s ({:.1} us/step, {:.2}x real time per simulation, {:.2}x for its batch; kernel compilation {:.0} ms)",
            run.device_name,
            run.blocks,
            r.len(),
            audio,
            run.step_s,
            run.step_s / total as f64 * 1e6,
            audio / run.step_s,
            audio * r.len() as f64 / run.step_s,
            run.compile_ms
        );
        raw.extend(r);
    }
    eprintln!("{} simulation(s) on {} GPU(s) in {elapsed:.1} s ({:.2}x real time for the set)", raw.len(), groups.len(), audio * raw.len() as f64 / elapsed);
    Ok(raw)
}

/// Raw microphone samples of every simulation (internal rate, settle included) stepped on Metal.
#[cfg(all(feature = "metal", target_os = "macos"))]
fn gpu_raw(pieces: &mut [Piece], total: usize, o: &Opts) -> Result<Vec<Vec<Vec<f64>>>, String> {
    let state_mode = match o.state {
        StatePrecision::Auto | StatePrecision::Df | StatePrecision::F64 => metal::MetalStateMode::DoubleFloat,
        StatePrecision::F32Comp => metal::MetalStateMode::DiffF32CompStencils,
        StatePrecision::F32 => metal::MetalStateMode::DiffF32,
    };
    let airy_f32 = o.airy_f32.unwrap_or(true);
    let t = Instant::now();
    let batch = prepare_grid(pieces, o, 1, 80)?;
    let (pl, sims) = (batch.plan(), batch.states());
    let nvk = pl.vk_body.len();
    eprintln!(
        "plan: {} nodes, {} plate core nodes in {nvk} Airy inverse(s) ({:.0} MB as {}), {} contacts in {} batches, {} frictions in {} batches, {:.1} s",
        pl.nt,
        pl.nc,
        pl.airy.len() as f64 * if airy_f32 { 4.0 } else { 8.0 } / 1e6,
        if airy_f32 { "f32" } else { "df" },
        pl.ct_gap.len(),
        pl.cb_ptr.len().saturating_sub(1),
        pl.fr_mu.len(),
        pl.fb_ptr.len().saturating_sub(1),
        t.elapsed().as_secs_f64()
    );
    let nm = pl.nm;
    let b = sims.len();
    let spl = ((o.launch_s * pl.rate) as usize).max(1);
    let mut raw = vec![vec![Vec::with_capacity(total); nm]; b];
    let mut last = Instant::now();
    let run = metal::run(&batch, total, airy_f32, state_mode, spl, |first, s| {
        let steps = s.len() / (b * nm);
        for i in 0..steps {
            for sim in 0..b {
                for m in 0..nm {
                    raw[sim][m].push(s[(i * b + sim) * nm + m]);
                }
            }
        }
        if last.elapsed().as_secs_f64() > 2.0 {
            last = Instant::now();
            eprint!("\r{:5.1} %", 100.0 * (first + steps) as f64 / total as f64);
        }
    })
    .unwrap_or_else(|e| die(&format!("Metal: {e}")));
    let audio = total as f64 / pl.rate;
    let total_bending_loss_j: f64 = run.bending_loss_j.iter().sum();
    eprintln!(
        "\r{} on {} blocks: {} x {:.2} s simulated in {:.2} s ({:.1} us/step, {:.2}x real time per simulation, {:.2}x for its batch; compile {:.0} ms, aborts {}, bending loss {:.3e} J)",
        run.device_name,
        run.blocks,
        b,
        audio,
        run.step_s,
        run.step_s / total as f64 * 1e6,
        audio / run.step_s,
        audio * b as f64 / run.step_s,
        run.compile_ms,
        run.aborts,
        total_bending_loss_j
    );
    Ok(raw)
}

#[cfg(not(any(all(feature = "cuda", not(target_os = "macos")), all(feature = "metal", target_os = "macos"))))]
fn gpu_raw(_: &mut [Piece], _: usize, _: &Opts) -> Result<Vec<Vec<Vec<f64>>>, String> {
    unreachable!("use_gpu is false without a GPU backend feature")
}

fn cpu_raw(p: &mut Piece, total: usize) -> Vec<Vec<f64>> {
    fs_surface_accelerator::pressure_history(&mut p.instrument, total).unwrap_or_else(|e| die(&e))
}

/// Raw microphone samples of every piece, stepped `total` times: one lockstep batch on the GPU, or one
/// thread per piece on the CPU (at most as many at once as there are cores).
fn raws(pieces: &mut [Piece], total: usize, o: &Opts) -> Vec<Vec<Vec<f64>>> {
    if use_gpu(o) {
        match gpu_raw(pieces, total, o) {
            Ok(output) => return output,
            Err(e) if o.backend == Backend::Auto => eprintln!("{e}; using the CPU"),
            Err(e) => die(&e),
        }
    }
    let t = Instant::now();
    let mut out: Vec<Vec<Vec<f64>>> = vec![vec![]; pieces.len()];
    let lanes = threads().min(pieces.len()).max(1);
    for group in pieces.chunks_mut(lanes).zip(out.chunks_mut(lanes)) {
        std::thread::scope(|sc| {
            for (p, r) in group.0.iter_mut().zip(group.1.iter_mut()) {
                sc.spawn(move || *r = cpu_raw(p, total));
            }
        });
    }
    let audio = total as f64 / pieces[0].instrument.rate;
    let wall = t.elapsed().as_secs_f64();
    eprintln!(
        "CPU: {} x {audio:.2} s simulated in {wall:.1} s on {lanes} threads ({:.2}x real time for the set)",
        pieces.len(),
        audio * pieces.len() as f64 / wall
    );
    out
}

/// Half-width of the raised-cosine crossfade at each chunk boundary.
const XF: f64 = 0.002;

fn chunk_cuts(hits: &[(f64, f64)], secs: f64, n: usize) -> Result<Vec<f64>, &'static str> {
    if !secs.is_finite() || secs <= 0.0 {
        return Err("chunk duration must be finite and positive");
    }
    if n == 0 || 4.0 * XF * n.saturating_sub(1) as f64 >= secs {
        return Err("too many chunks for this duration, reduce --chunks");
    }
    let mut cuts = vec![0.0];
    for c in 1..n {
        let (lo, hi) = (secs * c as f64 / n as f64, secs * (c + 1) as f64 / n as f64);
        let next = hits.iter().map(|h| h.0).filter(|&t| t >= lo).fold(f64::INFINITY, f64::min);
        let cut = if next < hi { next - 0.010 } else { lo };
        cuts.push(cut.max(cuts[c - 1] + 4.0 * XF));
    }
    cuts.push(secs);
    if cuts.windows(2).any(|p| p[1] <= p[0]) {
        return Err("stroke-aligned cuts leave no final chunk, reduce --chunks");
    }
    Ok(cuts)
}

/// First frame and exclusive end time. Even zero pre-roll needs the full fade
/// and both sides of the centered filter. Keep the final fractional frame.
fn chunk_window(cuts: &[f64], c: usize, preroll: f64) -> (usize, f64) {
    let sr = kit::OUT_RATE;
    let margin = (XF * sr).round() as usize + fs_vkplate::DECIMATION_RADIUS_FRAMES;
    let join = (cuts[c] * sr).round() as usize;
    let requested = ((cuts[c] - preroll).max(0.0) * sr).floor() as usize;
    let start = requested.min(join.saturating_sub(margin));
    let end = ((cuts[c + 1] * sr).round() + margin as f64) / sr;
    (start, end.min(cuts[cuts.len() - 1]))
}

/// The chunks replay the strokes leading into their windows and meet in a 4 ms
/// raised-cosine crossfade. A restart omits motion preceding the pre-roll, so
/// waveform and spectrum agreement depend on the assembly and retained history.
fn render_chunked(name: &str, hits: &[(f64, f64)], secs: f64, o: &Opts) -> Vec<Vec<f64>> {
    let n = o.chunks;
    let sr = kit::OUT_RATE;
    let cuts = chunk_cuts(hits, secs, n).unwrap_or_else(|e| die(e));
    let mut pieces = vec![];
    let mut windows = vec![];
    let mut longest = 0.0f64;
    let mut lists = vec![];
    for c in 0..n {
        let (start, end) = chunk_window(&cuts, c, o.preroll);
        let s = start as f64 / sr;
        // Strokes in the overlap must sound in both simulations.
        lists.push(hits.iter().filter(|&&(t, _)| t >= s && t < end).map(|&(t, v)| (t - s, v)).collect::<Vec<_>>());
        windows.push((start, end));
        longest = longest.max(end - s);
    }
    // every chunk gets the same number of strokes (a hi-hat adds a stick contact per stroke, and the batch
    // shares one contact list): the missing ones land after the end, where a not-yet-fired stroke is
    // exactly what a later real stroke is to the CPU model
    let most = lists.iter().map(|l| l.len()).max().unwrap_or(0);
    for l in lists.iter_mut() {
        l.resize(most, (longest + o.preroll + 10.0, 1.0));
    }
    // Factor at most as many instruments at once as we step on the CPU.
    for group in lists.chunks(threads()) {
        std::thread::scope(|sc| {
            let hs: Vec<_> = group.iter().map(|l| sc.spawn(move || piece(name, l, o.preset_heads, o.grid_scale).unwrap_or_else(|e| die(&e)))).collect();
            pieces.extend(hs.into_iter().map(|h| h.join().unwrap_or_else(|_| die("a build panicked"))));
        });
    }
    let rate = pieces[0].instrument.rate;
    let settle = pieces[0].settle;
    let factor = pieces[0].oversample;
    let skip = (settle * rate).round() as usize;
    // Round on the mechanical clock exactly as kit::render does, then remove
    // the whole-frame offset. Batch padding must not enter the trailing FIR.
    let steps: Vec<_> = windows.iter().map(|&(start, end)| {
        ((end + settle) * rate).round() as usize - start * factor
    }).collect();
    let total = *steps.iter().max().unwrap();
    eprintln!("{n} chunks of at most {longest:.2} s (pre-roll {:.2} s) for {secs} s", o.preroll);
    let raw = raws(&mut pieces, total, o);
    let nm = raw[0].len();
    let len = (((secs + settle) * rate).round() as usize - skip) / factor;
    let mut y = vec![vec![0.0; len]; nm];
    // joins on whole output samples: chunk c owns [join_c - h, join_{c+1} + h), fading in over the first 2h
    // samples and out over the last 2h; the ramps are sampled at half-sample offsets so the two that meet
    // at a join sum to exactly one
    let h = (XF * sr).round() as usize;
    let join: Vec<usize> = cuts.iter().map(|&c| ((c * sr).round() as usize).min(len)).collect();
    let ramp: Vec<f64> = (0..2 * h).map(|i| 0.5 - 0.5 * (std::f64::consts::PI * (i as f64 + 0.5) / (2 * h) as f64).cos()).collect();
    for c in 0..n {
        let i0 = if c > 0 { join[c].saturating_sub(h) } else { 0 };
        let i1 = if c + 1 < n { (join[c + 1] + h).min(len) } else { len };
        let start = windows[c].0;
        for m in 0..nm {
            let x = fs_vkplate::decimate_from(&raw[c][m][..steps[c]], factor, skip);
            for (g, yi) in y[m].iter_mut().enumerate().take(i1).skip(i0) {
                let mut w = 1.0;
                if c > 0 && g < join[c] + h {
                    w *= ramp[g + h - join[c]];
                }
                if c + 1 < n && g + h >= join[c + 1] {
                    w *= ramp[2 * h - 1 - (g + h - join[c + 1])];
                }
                *yi += x[g - start] * w;
            }
        }
    }
    y
}

fn encode_audio(channels: &[Vec<f64>]) -> Result<(Vec<u8>, f64), String> {
    let peak = kit::validate_pcm(channels)?;
    Ok((fs_vkplate::wav_f32(channels, kit::OUT_RATE as u32), peak))
}

fn write_audio(channels: &[Vec<f64>], out: &str) -> f64 {
    let (bytes, peak) = encode_audio(channels).unwrap_or_else(|e| die(&e));
    std::fs::write(out, bytes).unwrap_or_else(|e| die(&format!("{out}: {e}")));
    peak
}

fn finish(p: &Piece, raw: &[Vec<f64>], skip: usize, out: &str) {
    let ch: Vec<Vec<f64>> = raw.iter().map(|c| fs_vkplate::decimate_from(c, p.oversample, skip)).collect();
    let peak = write_audio(&ch, out);
    eprintln!("{out}: peak {peak:.3} Pa");
}

#[cfg(test)]
mod audio_output_tests {
    use super::*;

    #[test]
    fn g0_chunk_windows_cover_both_fades_and_filter_support() {
        let sr = kit::OUT_RATE;
        let cuts = chunk_cuts(&[(0.025003, 2.0)], 0.05, 2).unwrap();
        assert!((cuts[1] - 0.015003).abs() < 1e-15);
        let join = (cuts[1] * sr).round() as usize;
        let margin = (XF * sr).round() as usize + fs_vkplate::DECIMATION_RADIUS_FRAMES;
        let (first, end) = chunk_window(&cuts, 0, 0.0);
        assert_eq!(first, 0);
        assert!(end * sr >= (join + margin) as f64 - 1e-12);
        for preroll in [0.0, 0.001, 0.007131, 0.1] {
            let (start, end) = chunk_window(&cuts, 1, preroll);
            assert!(start + margin <= join);
            assert!(start as f64 <= (cuts[1] - preroll).max(0.0) * sr);
            assert_eq!(end, 0.05);
        }
        for (secs, n) in [(0.005, 2), (0.05, 0), (0.05, usize::MAX), (f64::NAN, 2)] {
            assert!(chunk_cuts(&[], secs, n).is_err());
        }
    }

    // G3: a strike lands exactly on the 16 ms cut. With full history, a
    // continuous run in this binary is an oracle even across dense joins.
    #[test]
    fn full_history_chunks_match_continuous_audio() {
        let hits = [(0.001, 3.0), (0.0126, 2.0), (0.016, 4.0), (0.01805, 2.0),
                    (0.02501, 2.0), (0.03751, 3.0)];
        let opts = Opts {
            backend: Backend::Cpu, state: StatePrecision::Auto, airy_f32: None,
            device: 0, all_devices: false, launch_s: 0.25, chunks: 4,
            preroll: 0.1, exact_friction: false, preset_heads: false, grid_scale: 8.0,
        };
        let seconds = 0.05 + 0.7 / kit::OUT_RATE;
        let mut p = piece("hihat-open", &hits, opts.preset_heads, opts.grid_scale).unwrap();
        let continuous = kit::render(&mut p, seconds, |_| {});
        let chunked = render_chunked("hihat-open", &hits, seconds, &opts);
        assert_eq!(chunked.len(), continuous.len());
        assert!(!continuous.is_empty());
        for (a, b) in chunked.iter().zip(&continuous) {
            assert_eq!(a.len(), b.len());
            let scale = b.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
            assert!(scale.is_finite() && scale > 0.0);
            for (i, (&x, &y)) in a.iter().zip(b).enumerate() {
                assert!((x - y).abs() <= 1e-12 * scale, "frame {i}: {x} != {y}");
            }
        }
    }

    // G0: reject invalid output in any channel before WAV conversion can
    // hide a NaN in the peak reduction or overflow a finite f64 sample.
    #[test]
    fn refuses_nonfinite_and_float32_overflow_in_later_channels() {
        for invalid in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY,
                        2.0 * f64::from(f32::MAX), -2.0 * f64::from(f32::MAX)] {
            let channels = [vec![0.0, 0.5, 0.0], vec![0.25, invalid, 0.0]];
            assert_eq!(encode_audio(&channels).unwrap_err(),
                "invalid float32 output at channel 1, frame 1");
        }
        assert!(encode_audio(&[vec![f64::NAN; 3]]).is_err());
    }

    #[test]
    fn preserves_valid_samples_and_interleaving_without_clipping_pressure() {
        let channels = [vec![-0.0, 2.5, -0.25], vec![0.125, -3.0, 0.5]];
        let (bytes, peak) = encode_audio(&channels).unwrap();
        assert_eq!(peak, 3.0);
        assert_eq!(&bytes[..4], b"RIFF");
        assert_eq!(&bytes[8..16], b"WAVEfmt ");
        assert_eq!(u16::from_le_bytes(bytes[20..22].try_into().unwrap()), 3);
        assert_eq!(u16::from_le_bytes(bytes[22..24].try_into().unwrap()), 2);
        assert_eq!(u32::from_le_bytes(bytes[24..28].try_into().unwrap()), 48000);
        assert_eq!(&bytes[36..40], b"data");
        assert_eq!(u32::from_le_bytes(bytes[40..44].try_into().unwrap()), 24);
        let expected = [-0.0_f32, 0.125, 2.5, -3.0, -0.25, 0.5];
        assert_eq!(bytes.len(), 44 + 4 * expected.len());
        for (encoded, sample) in bytes[44..].chunks_exact(4).zip(expected) {
            assert_eq!(u32::from_le_bytes(encoded.try_into().unwrap()), sample.to_bits());
        }
    }
}

fn fft(re: &mut [f64], im: &mut [f64]) {
    let n = re.len();
    let mut j = 0;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j |= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }
    let mut len = 2;
    while len <= n {
        let a = -2.0 * std::f64::consts::PI / len as f64;
        for s in (0..n).step_by(len) {
            for t in 0..len / 2 {
                let (c, sn) = ((a * t as f64).cos(), (a * t as f64).sin());
                let (u, v) = (s + t, s + t + len / 2);
                let (xr, xi) = (re[v] * c - im[v] * sn, re[v] * sn + im[v] * c);
                re[v] = re[u] - xr;
                im[v] = im[u] - xi;
                re[u] += xr;
                im[u] += xi;
            }
        }
        len <<= 1;
    }
}

/// Energy per octave band (63 Hz .. 16 kHz centres) of a signal at `rate`, in dB.
fn octaves(x: &[f64], rate: f64) -> Vec<(f64, f64)> {
    let n = x.len().next_power_of_two();
    let (mut re, mut im) = (vec![0.0; n], vec![0.0; n]);
    re[..x.len()].copy_from_slice(x);
    fft(&mut re, &mut im);
    let mut out = vec![];
    let mut fc = 62.5;
    while fc <= 16000.0 {
        let (lo, hi) = (fc / 2f64.sqrt(), fc * 2f64.sqrt());
        let (a, b) = ((lo / rate * n as f64) as usize, ((hi / rate * n as f64) as usize).min(n / 2));
        let e: f64 = (a..b).map(|i| re[i] * re[i] + im[i] * im[i]).sum();
        out.push((fc, 10.0 * e.max(1e-300).log10()));
        fc *= 2.0;
    }
    out
}

/// Validate the complete trajectories before accepting the existing 2-ms,
/// 1e-3 relative-RMS comparison. Zip alone would hide a missing GPU tail,
/// and a comparison with NaN never satisfies `d > threshold`.
#[cfg(test)]
fn compare_raw(c: &[Vec<f64>], g: &[Vec<f64>], total: usize, rate: f64, skip: usize) -> Result<(), String> {
    compare_raw_with_limits(c, g, total, rate, skip, Some(1e-3), None)
}

fn compare_raw_with_limits(
    c: &[Vec<f64>],
    g: &[Vec<f64>],
    total: usize,
    rate: f64,
    skip: usize,
    rel_rms_limit: Option<f64>,
    max_db_limit: Option<f64>,
) -> Result<(), String> {
    if !rate.is_finite() || rate <= 0.0 || total == 0 || skip >= total {
        return Err("--check needs a finite positive rate and a nonempty post-settle trajectory".into());
    }
    if c.is_empty() || c.len() != g.len() {
        return Err("--check CPU/GPU microphone counts differ or are empty".into());
    }
    for (m, (cpu, gpu)) in c.iter().zip(g).enumerate() {
        if cpu.len() != total || gpu.len() != total {
            return Err(format!("--check mic {m}: expected {total} samples, got CPU {} and GPU {}", cpu.len(), gpu.len()));
        }
        if cpu.iter().chain(gpu).any(|x| !x.is_finite()) {
            return Err(format!("--check mic {m}: nonfinite trajectory"));
        }
    }
    let win = ((0.002 * rate) as usize).max(1);
    let mut failed_rms = false;
    let mut failed_db = false;
    let mut audible = false;
    for m in 0..c.len() {
        let rms = (c[m].iter().map(|x| x * x).sum::<f64>() / c[m].len() as f64).sqrt();
        if !rms.is_finite() {
            return Err(format!("--check mic {m}: nonfinite reference energy"));
        }
        audible |= rms > 0.0;
        println!("mic {m}: rms {rms:.3e} Pa; relative difference |gpu - cpu| / rms over time:");
        let mut first_big = None;
        let mut max_d = 0.0_f64;
        let mut line = String::new();
        for (wi, (a, b)) in c[m].chunks(win).zip(g[m].chunks(win)).enumerate() {
            let d = (a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum::<f64>() / a.len() as f64).sqrt() / rms.max(1e-300);
            if !d.is_finite() {
                return Err(format!("--check mic {m}: nonfinite difference in window {wi}"));
            }
            max_d = max_d.max(d);
            if wi < 8 || wi % (c[m].len() / win / 12).max(1) == 0 {
                line += &format!(" {:.0}ms:{d:.1e}", wi as f64 * 2.0);
            }
            if let Some(lim) = rel_rms_limit && first_big.is_none() && d > lim {
                first_big = Some(wi as f64 * 2.0);
            }
        }
        println!("  {line}");
        match (rel_rms_limit, first_big) {
            (Some(lim), Some(ms)) => {
                println!("  max 2-ms rel-RMS: {max_d:.3e}; first window above {lim:.0e}: {ms:.0} ms");
                failed_rms = true;
            }
            (Some(lim), None) => println!("  max 2-ms rel-RMS: {max_d:.3e} (never above {lim:.0e})"),
            (None, _) => println!("  max 2-ms rel-RMS: {max_d:.3e} (octave-band gated)"),
        }
        let (oc, og) = (octaves(&c[m][skip..], rate), octaves(&g[m][skip..], rate));
        let max_db = oc.iter().zip(&og).map(|(a, b)| (b.1 - a.1).abs()).fold(0.0_f64, f64::max);
        let row: Vec<String> = oc.iter().zip(&og).map(|(a, b)| format!("{:.0}:{:+.2}", a.0, b.1 - a.1)).collect();
        println!("  octave bands, GPU - CPU dB (max |delta| {max_db:.3} dB): {}", row.join(" "));
        if let Some(db_lim) = max_db_limit && max_db > db_lim {
            failed_db = true;
        }
    }
    if failed_rms {
        return Err(format!("CPU/GPU comparison exceeded the {:.0e} relative-RMS threshold", rel_rms_limit.unwrap_or(1e-3)));
    }
    if failed_db {
        return Err(format!("CPU/GPU comparison exceeded the {:.2} dB per-octave-band threshold", max_db_limit.unwrap_or(0.3)));
    }
    if !audible { return Err("--check reference is entirely silent; parity is unqualified".into()); }
    Ok(())
}

/// Independent trajectories from one constructed initial state. Constructing the
/// same mesh twice repeats factorization and the shell stability estimate;
/// cloning preserves their results without sharing mutable simulation state.
fn comparison_pieces(name: &str, hits: &[(f64, f64)], preset_heads: bool, grid_scale: f64) -> Result<(Piece, Piece), String> {
    let cpu = piece(name, hits, preset_heads, grid_scale)?;
    let gpu = Piece {
        instrument: cpu.instrument.clone(),
        oversample: cpu.oversample,
        settle: cpu.settle,
        notes: cpu.notes.clone(),
    };
    Ok((cpu, gpu))
}

fn check(name: &str, secs: f64, o: &Opts) {
    // the CPU's own friction order, so any difference is the arithmetic's.
    // Single-cymbal kits allocate one contact per hit on the same SAV shell,
    // which triggers fs-vkplate's static multi-contact export guard on 2 hits;
    // use one strike for these cymbals in `--check`.
    let o = &Opts { exact_friction: true, ..*o };
    let hits: Vec<(f64, f64)> = match name {
        "splash" | "crash" | "ride" => vec![(0.002, 3.0)],
        _ => vec![(0.002, 3.0), (secs * 0.5, 2.0)],
    };
    let started = Instant::now();
    let (mut cpu, gpu) = comparison_pieces(name, &hits, o.preset_heads, o.grid_scale).unwrap_or_else(|e| die(&e));
    eprintln!("comparison initial state: {:.2} s (one construction, two independent trajectories)", started.elapsed().as_secs_f64());
    let mut gpu = vec![gpu];
    let rate = cpu.instrument.rate;
    let total = ((secs + cpu.settle) * rate).round() as usize;
    if !use_gpu(o) {
        die("--check needs a GPU");
    }
    let tg = Instant::now();
    let g = gpu_raw(&mut gpu, total, o).unwrap_or_else(|e| die(&e)).remove(0);
    let wg = tg.elapsed().as_secs_f64();
    let tc = Instant::now();
    let c = cpu_raw(&mut cpu, total);
    let wc = tc.elapsed().as_secs_f64();
    println!("{name}: {total} steps at {rate:.0} Hz; CPU {wc:.2} s, GPU {wg:.2} s (incl. setup) -> {:.1}x", wc / wg);
    let is_cymbal = matches!(name, "splash" | "crash" | "ride" | "hihat-open" | "hihat-closed");
    let airy_f32 = o.airy_f32.unwrap_or(true);
    let (rel_rms_limit, max_db_limit) = if is_cymbal {
        if airy_f32 { (None, Some(0.3)) } else { (Some(1e-3), Some(0.3)) }
    } else {
        match o.state {
            StatePrecision::Auto | StatePrecision::Df | StatePrecision::F64 => (Some(1e-6), Some(0.3)),
            StatePrecision::F32Comp | StatePrecision::F32 => (Some(1e-3), Some(0.3)),
        }
    };
    compare_raw_with_limits(&c, &g, total, rate, (cpu.settle * rate) as usize, rel_rms_limit, max_db_limit)
        .unwrap_or_else(|e| die(&e));
}

#[cfg(test)]
mod trajectory_check_tests {
    use super::{compare_raw, compare_raw_with_limits, comparison_pieces, cpu_raw, piece};

    #[test]
    fn copied_initial_state_matches_independent_build_without_sharing_trajectory() {
        for name in ["hihat-open", "crash"] {
            let hits = [(0.002, 3.0), (0.006, 2.0)];
            let (mut original, mut copied) = comparison_pieces(name, &hits, false, 6.0).unwrap();
            let mut fresh = piece(name, &hits, false, 6.0).unwrap();
            assert_eq!(original.oversample, copied.oversample);
            assert_eq!(original.settle.to_bits(), copied.settle.to_bits());
            assert_eq!(original.notes, copied.notes);
            assert_eq!(original.instrument.rate.to_bits(), copied.instrument.rate.to_bits());
            let total = (0.012 * original.instrument.rate).round() as usize;
            let expected = cpu_raw(&mut original, total);
            assert_eq!(copied.instrument.step_index, 0);
            assert!(expected.iter().flatten().any(|&v| v != 0.0));
            for actual in [cpu_raw(&mut fresh, total), cpu_raw(&mut copied, total)] {
                assert_eq!(actual.len(), expected.len());
                for (a, e) in actual.iter().zip(&expected) {
                    assert_eq!(a.len(), e.len());
                    for (&a, &e) in a.iter().zip(e) {
                        assert!(a.is_finite() && e.is_finite());
                        assert_eq!(a.to_bits(), e.to_bits(), "{name}");
                    }
                }
            }
            assert_eq!(copied.instrument.step_index, original.instrument.step_index);
        }
    }

    #[test]
    fn full_matching_trajectory_passes_and_partial_last_window_is_checked() {
        let cpu = vec![vec![1.0; 193]]; // 96 samples/window, including a final singleton.
        assert!(compare_raw(&cpu, &cpu, 193, 48000.0, 0).is_ok());
        let mut gpu = cpu.clone();
        gpu[0][192] += 0.002;
        assert!(compare_raw(&cpu, &gpu, 193, 48000.0, 0).unwrap_err().contains("threshold"));
        gpu[0][192] = 1.0005;
        assert!(compare_raw(&cpu, &gpu, 193, 48000.0, 0).is_ok());
    }

    #[test]
    fn missing_samples_mics_nonfinite_and_silent_evidence_refuse() {
        let cpu = vec![vec![1.0; 193]];
        let short = vec![vec![1.0; 192]];
        assert!(compare_raw(&cpu, &short, 193, 48000.0, 0).is_err());
        assert!(compare_raw(&short, &cpu, 193, 48000.0, 0).is_err());
        assert!(compare_raw(&cpu, &[], 193, 48000.0, 0).is_err());
        assert!(compare_raw(&[], &[], 193, 48000.0, 0).is_err());
        for invalid in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut bad = cpu.clone(); bad[0][192] = invalid;
            assert!(compare_raw(&cpu, &bad, 193, 48000.0, 0).is_err());
            assert!(compare_raw(&bad, &cpu, 193, 48000.0, 0).is_err());
        }
        let silent = vec![vec![0.0; 193]];
        assert!(compare_raw(&silent, &silent, 193, 48000.0, 0).is_err());
        assert!(compare_raw(&cpu, &cpu, 193, f64::NAN, 0).is_err());
        assert!(compare_raw(&cpu, &cpu, 193, 48000.0, 193).is_err());
    }

    #[test]
    fn drum_1e6_and_cymbal_octave_db_gates_enforce_exact_thresholds() {
        let n = 4096;
        let rate = 48_000.0;
        let cpu: Vec<f64> = (0..n).map(|i| (2.0 * std::f64::consts::PI * 500.0 * i as f64 / rate).sin()).collect();
        let tiny_err: Vec<f64> = cpu.iter().map(|&x| x + 1e-7).collect();
        let big_err: Vec<f64> = cpu.iter().map(|&x| x + 5e-6).collect();
        assert!(compare_raw_with_limits(&[cpu.clone()], &[tiny_err], n, rate, 0, Some(1e-6), Some(0.3)).is_ok());
        assert!(compare_raw_with_limits(&[cpu.clone()], &[big_err], n, rate, 0, Some(1e-6), Some(0.3)).is_err());
        // +0.5 dB gain fails the 0.3 dB cymbal octave-band gate; +0.1 dB passes.
        let gain_fail: Vec<f64> = cpu.iter().map(|&x| x * 10.0_f64.powf(0.5 / 20.0)).collect();
        let gain_ok: Vec<f64> = cpu.iter().map(|&x| x * 10.0_f64.powf(0.1 / 20.0)).collect();
        assert!(compare_raw_with_limits(&[cpu.clone()], &[gain_ok], n, rate, 0, None, Some(0.3)).is_ok());
        assert!(compare_raw_with_limits(&[cpu], &[gain_fail], n, rate, 0, None, Some(0.3)).is_err());
    }
}

fn main() {
    let mut pos = vec![];
    let mut o = Opts { backend: Backend::Auto, state: StatePrecision::Auto, airy_f32: None, device: 0, all_devices: false, launch_s: 0.25, chunks: 1, preroll: 1.0, exact_friction: false, preset_heads: false, grid_scale: 1.0 };
    let (mut batch, mut chk) = (false, false);
    let mut a = std::env::args().skip(1);
    while let Some(x) = a.next() {
        match x.as_str() {
            "--backend" => {
                o.backend = match a.next().as_deref() {
                    Some("auto") => Backend::Auto,
                    Some("cpu") => Backend::Cpu,
                    Some("cuda") => Backend::Cuda,
                    Some("metal") => Backend::Metal,
                    other => die(&format!("--backend {other:?}: auto, cpu, cuda or metal")),
                }
            }
            "--state" => {
                o.state = match a.next().as_deref() {
                    Some("auto") => StatePrecision::Auto,
                    Some("f32") => StatePrecision::F32,
                    Some("f32-comp") => StatePrecision::F32Comp,
                    Some("df") => StatePrecision::Df,
                    Some("f64") => StatePrecision::F64,
                    other => die(&format!("--state {other:?}: auto, f32, f32-comp, df or f64")),
                }
            }
            "--airy" => {
                o.airy_f32 = match a.next().as_deref() {
                    Some("f64") => Some(false),
                    Some("f32") => Some(true),
                    other => die(&format!("--airy {other:?}: f64 or f32")),
                }
            }
            "--device" => match a.next().as_deref() {
                Some("all") => o.all_devices = true,
                v => o.device = v.and_then(|s| s.parse().ok()).unwrap_or_else(|| die("--device N|all")),
            },
            "--launch-seconds" => o.launch_s = a.next().and_then(|s| s.parse().ok()).unwrap_or_else(|| die("--launch-seconds S")),
            "--chunks" => o.chunks = a.next().and_then(|s| s.parse().ok()).filter(|&n| n >= 1).unwrap_or_else(|| die("--chunks N")),
            "--preroll" => o.preroll = a.next().and_then(|s| s.parse::<f64>().ok())
                .filter(|s| s.is_finite() && *s >= 0.0)
                .unwrap_or_else(|| die("--preroll requires finite nonnegative seconds")),
            #[cfg(all(feature = "cuda", not(target_os = "macos")))]
            "--precompile" => {
                let arch = a.next().unwrap_or_else(|| die("--precompile sm_XY"));
                cuda::precompile(&arch).unwrap_or_else(|e| die(&e));
                return;
            }
            "--exact-friction-order" => o.exact_friction = true,
            "--preset-heads" => o.preset_heads = true,
            "--grid-scale" => o.grid_scale = a.next().and_then(|s| s.parse::<f64>().ok())
                .filter(|s| s.is_finite() && (0.5..=8.0).contains(s))
                .unwrap_or_else(|| die("--grid-scale must be within 0.5..=8 (mesh resource bound)")),
            "--batch" => batch = true,
            "--check" => chk = true,
            _ => pos.push(x),
        }
    }
    let usage = "usage: render-gpu PIECE HITS.csv OUT.wav SECONDS | --batch PIECE SECONDS OUT_PREFIX HITS.csv... | --check PIECE SECONDS";
    if chk {
        if pos.len() != 2 {
            die(usage);
        }
        let secs = kit::parse_duration(&pos[1]).unwrap_or_else(|e| die(&e));
        check(&pos[0], secs, &o);
        return;
    }
    if batch {
        if pos.len() < 4 {
            die(usage);
        }
        let secs = kit::parse_duration(&pos[1]).unwrap_or_else(|e| die(&e));
        let mut lists: Vec<Vec<(f64, f64)>> = pos[3..].iter().map(|h| read_hits(h, secs)).collect();
        let most = lists.iter().map(|l| l.len()).max().unwrap_or(0);
        for l in lists.iter_mut() {
            l.resize(most, (secs + 10.0, 1.0)); // same stroke count for every member (see render_chunked)
        }
        let mut pieces: Vec<Piece> = lists.iter().map(|l| piece(&pos[0], l, o.preset_heads, o.grid_scale).unwrap_or_else(|e| die(&e))).collect();
        let rate = pieces[0].instrument.rate;
        let total = ((secs + pieces[0].settle) * rate).round() as usize;
        let skip = (pieces[0].settle * rate).round() as usize;
        let all = raws(&mut pieces, total, &o);
        for (i, raw) in all.iter().enumerate() {
            finish(&pieces[i], raw, skip, &format!("{}{i:03}.wav", pos[2]));
        }
        return;
    }
    if pos.len() != 4 {
        die(usage);
    }
    let secs = kit::parse_duration(&pos[3]).unwrap_or_else(|e| die(&e));
    let hits = read_hits(&pos[1], secs);
    let mut p = piece(&pos[0], &hits, o.preset_heads, o.grid_scale).unwrap_or_else(|e| die(&e));
    for n in &p.notes {
        eprintln!("{n}");
    }
    let (ratio, who) = p.instrument.stability();
    if ratio >= 0.95 {
        die(&format!("leapfrog would be unstable ({ratio:.3}, {who})"));
    }
    let rate = p.instrument.rate;
    let total = ((secs + p.settle) * rate).round() as usize;
    let skip = (p.settle * rate).round() as usize;
    eprintln!("{} strokes over {secs} s", hits.len());
    if o.chunks > 1 {
        let t = Instant::now();
        let y = render_chunked(&pos[0], &hits, secs, &o);
        let peak = write_audio(&y, &pos[2]);
        eprintln!("{}: peak {peak:.3} Pa; {secs} s in {:.1} s overall", pos[2], t.elapsed().as_secs_f64());
        return;
    }
    if use_gpu(&o) {
        let raw = match gpu_raw(std::slice::from_mut(&mut p), total, &o) {
            Ok(mut output) => output.remove(0),
            Err(e) if o.backend == Backend::Auto => {
                eprintln!("{e}; using the CPU");
                cpu_raw(&mut p, total)
            }
            Err(e) => die(&e),
        };
        finish(&p, &raw, skip, &pos[2]);
    } else {
        let t = Instant::now();
        let out = kit::render(&mut p, secs, |f| eprint!("\r{:5.1} %", 100.0 * f));
        let wall = t.elapsed().as_secs_f64();
        eprintln!("\r{secs} s rendered on the CPU in {wall:.1} s ({:.1}x real time)", secs / wall);
        write_audio(&out, &pos[2]);
    }
}
