//! Coupled-workload performance benchmark harness (bead
//! `frankensim-rc-1109-root-3gc12.15.4`).
//!
//! Executes five fixed workloads from the assembly gallery and shipping lanes
//! and emits one structured JSON line per workload carrying wall time,
//! per-step / per-audio-second throughput, heap allocations per step, peak
//! live heap bytes, process RSS, thread count, content-addressed plan hash,
//! and opt-in per-block wall-time fractions.
//!
//! Run in release mode via:
//!   `cargo bench --locked --offline -p fs-cli --bench coupled_workloads -- --json`

use std::alloc::{GlobalAlloc, Layout, System as SysAlloc};
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicI64, AtomicU64, Ordering};
use std::time::Instant;

use fs_alloc::{ArenaConfig, ArenaPool};
use fs_blake3::hash_bytes;
use fs_cli::{CardPackKind, CardPackSet, RawCardPack};
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_fsim::{PackCatalog, PackEntry, admit_assembly_source};
use fs_scenario::assembly::draft::{ProbeKind, StepPolicy};
use fs_system::LoweringRegistry;
use fs_system::acoustic::AcousticMicrophone;

#[allow(unsafe_code)]
mod alloc_counter {
    use super::{AtomicI64, AtomicU64, GlobalAlloc, Layout, Ordering, SysAlloc};

    /// Thin counting wrapper around `std::alloc::System` for benchmark-only
    /// heap allocation measurement (never compiled into library/CLI crates).
    pub struct CountingAlloc;

    static ALLOC_COUNT: AtomicU64 = AtomicU64::new(0);
    static ALLOC_BYTES: AtomicU64 = AtomicU64::new(0);
    static LIVE_BYTES: AtomicI64 = AtomicI64::new(0);
    static PEAK_LIVE_BYTES: AtomicI64 = AtomicI64::new(0);

    fn record_alloc(size: usize) {
        let size_u64 = size as u64;
        let size_i64 = size as i64;
        ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        ALLOC_BYTES.fetch_add(size_u64, Ordering::Relaxed);
        let live = LIVE_BYTES.fetch_add(size_i64, Ordering::Relaxed) + size_i64;
        let mut peak = PEAK_LIVE_BYTES.load(Ordering::Relaxed);
        while live > peak {
            match PEAK_LIVE_BYTES.compare_exchange_weak(
                peak,
                live,
                Ordering::Relaxed,
                Ordering::Relaxed,
            ) {
                Ok(_) => break,
                Err(cur) => peak = cur,
            }
        }
    }

    fn record_dealloc(size: usize) {
        LIVE_BYTES.fetch_sub(size as i64, Ordering::Relaxed);
    }

    // SAFETY: delegates all allocation, deallocation, and reallocation directly
    // to `std::alloc::System` while updating lock-free atomic counters.
    unsafe impl GlobalAlloc for CountingAlloc {
        unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
            let ptr = unsafe { SysAlloc.alloc(layout) };
            if !ptr.is_null() {
                record_alloc(layout.size());
            }
            ptr
        }

        unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
            record_dealloc(layout.size());
            unsafe { SysAlloc.dealloc(ptr, layout) };
        }

        unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
            let ptr = unsafe { SysAlloc.alloc_zeroed(layout) };
            if !ptr.is_null() {
                record_alloc(layout.size());
            }
            ptr
        }

        unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
            let new_ptr = unsafe { SysAlloc.realloc(ptr, layout, new_size) };
            if !new_ptr.is_null() {
                record_dealloc(layout.size());
                record_alloc(new_size);
            }
            new_ptr
        }
    }

    /// Snapshot of heap allocation metrics over one timed window.
    #[derive(Debug, Clone, Copy)]
    pub struct AllocSnapshot {
        pub allocs: u64,
        pub alloc_bytes: u64,
        pub peak_live_bytes: u64,
    }

    pub fn reset() {
        ALLOC_COUNT.store(0, Ordering::SeqCst);
        ALLOC_BYTES.store(0, Ordering::SeqCst);
        let live = LIVE_BYTES.load(Ordering::SeqCst).max(0);
        PEAK_LIVE_BYTES.store(live, Ordering::SeqCst);
    }

    pub fn snapshot() -> AllocSnapshot {
        AllocSnapshot {
            allocs: ALLOC_COUNT.load(Ordering::SeqCst),
            alloc_bytes: ALLOC_BYTES.load(Ordering::SeqCst),
            peak_live_bytes: PEAK_LIVE_BYTES.load(Ordering::SeqCst).max(0) as u64,
        }
    }
}

#[global_allocator]
static GLOBAL_ALLOC: alloc_counter::CountingAlloc = alloc_counter::CountingAlloc;

struct BenchConfig {
    root: PathBuf,
    workload: String,
    warmup: usize,
    reps: usize,
    music_render: Option<PathBuf>,
    json: bool,
}

#[derive(Debug, Clone)]
struct BlockFraction {
    block: usize,
    mode: String,
    wall_ns: u64,
    fraction: f64,
}

#[derive(Debug, Clone)]
struct WorkloadResult {
    workload: &'static str,
    category: &'static str,
    source_file: &'static str,
    steps: u64,
    step_unit: &'static str,
    audio_s: Option<f64>,
    wall_s: f64,
    wall_s_samples: Vec<f64>,
    wall_iqr_ratio: f64,
    us_per_step: f64,
    wall_s_per_audio_s: Option<f64>,
    allocs_per_step: Option<f64>,
    bytes_alloc_per_step: Option<f64>,
    peak_live_bytes: Option<u64>,
    peak_rss_bytes: u64,
    threads: u32,
    plan_hash: String,
    block_fractions: Vec<BlockFraction>,
    notes: &'static str,
}

fn json_escape(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for ch in input.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c.is_control() => {
                let _ = write!(out, "\\u{:04x}", u32::from(c));
            }
            c => out.push(c),
        }
    }
    out
}

fn median_and_iqr_ratio(samples: &[f64]) -> (f64, f64) {
    let mut sorted = samples.to_vec();
    sorted.sort_by(f64::total_cmp);
    let n = sorted.len();
    let med = if n % 2 == 1 {
        sorted[n / 2]
    } else {
        0.5 * (sorted[n / 2 - 1] + sorted[n / 2])
    };
    let q1 = sorted[n / 4];
    let q3 = sorted[(3 * n) / 4];
    let iqr_ratio = if med > 0.0 { (q3 - q1) / med } else { 0.0 };
    (med, iqr_ratio)
}

fn current_rss_bytes() -> u64 {
    let pid = std::process::id().to_string();
    let Ok(out) = Command::new("ps").args(["-o", "rss=", "-p", &pid]).output() else {
        return 0;
    };
    if !out.status.success() {
        return 0;
    }
    let text = String::from_utf8_lossy(&out.stdout);
    text.trim().parse::<u64>().unwrap_or(0).saturating_mul(1024)
}

fn load_packs(root: &Path, specs: &[(CardPackKind, &str)]) -> Result<CardPackSet, String> {
    let mut raw_packs = Vec::with_capacity(specs.len());
    for &(kind, rel) in specs {
        let path = root.join(rel);
        let bytes = std::fs::read(&path)
            .map_err(|e| format!("cannot read pack {}: {e}", path.display()))?;
        raw_packs.push(RawCardPack {
            kind,
            source: rel.to_string(),
            bytes,
            expect: None,
        });
    }
    CardPackSet::admit(raw_packs).map_err(|e| format!("cannot admit card packs: {e:?}"))
}

fn build_catalog(packs: &CardPackSet) -> PackCatalog {
    let to_entry = |p: &fs_cli::AdmittedCardPack| PackEntry {
        card: p.card(),
        identity: p.identity().to_owned(),
        bytes: p.bytes().to_vec(),
    };
    PackCatalog::from_parts(
        packs.materials().iter().map(to_entry).collect(),
        packs.interfaces().iter().map(to_entry).collect(),
    )
}

fn lowering_registry() -> LoweringRegistry {
    let mut registry = LoweringRegistry::with_kernel_defaults();
    fs_system::lowering::owners::register_owner_defaults(&mut registry);
    registry
}

struct AssemblySpec {
    workload: &'static str,
    category: &'static str,
    fsim_rel: &'static str,
    source_patch: Option<(&'static str, &'static str)>,
    packs: &'static [(CardPackKind, &'static str)],
    audio_s: Option<f64>,
    notes: &'static str,
}

fn run_assembly_once(
    root: &Path,
    spec: &AssemblySpec,
) -> Result<
    (
        f64,
        u64,
        alloc_counter::AllocSnapshot,
        String,
        Vec<BlockFraction>,
    ),
    String,
> {
    let mut src = std::fs::read_to_string(root.join(spec.fsim_rel))
        .map_err(|e| format!("read {}: {e}", spec.fsim_rel))?;
    if let Some((from, to)) = spec.source_patch {
        if !src.contains(from) {
            return Err(format!(
                "patch target {from:?} missing in {}",
                spec.fsim_rel
            ));
        }
        src = src.replace(from, to);
    }
    let packs = load_packs(root, spec.packs)?;
    let catalog = build_catalog(&packs);
    let admitted = admit_assembly_source(src.as_bytes(), &catalog)
        .map_err(|e| format!("admit {} failed: {}: {}", spec.fsim_rel, e.code, e.what))?;
    let mut lowered = lowering_registry()
        .lower(&admitted.draft, &admitted.card_store)
        .map_err(|e| format!("lower {} failed: {e}", spec.fsim_rel))?;
    let plan_hash = lowered.plan.plan_hash_hex();
    let block_modes: Vec<String> = lowered
        .plan
        .blocks
        .iter()
        .map(|b| b.solve_mode.as_str().to_string())
        .collect();
    let tp = &admitted.draft.input().time_plan;
    let StepPolicy::Fixed { dt } = tp.step_policy else {
        return Err(format!("{}: expected fixed step policy", spec.fsim_rel));
    };
    let dt_s = dt.value;
    let end_s = lowered.system.time_s() + tp.horizon.value;

    let mut mics: Vec<AcousticMicrophone> = Vec::new();
    for probe in &admitted.draft.input().probes {
        if matches!(probe.kind, ProbeKind::Microphone { .. }) {
            let mic =
                AcousticMicrophone::from_draft_and_lowered(probe, &admitted.draft, &lowered, dt_s)
                    .map_err(|why| format!("microphone init failed: {why}"))?;
            mics.push(mic);
        }
    }

    lowered.system.set_block_timing_enabled(true);
    lowered.system.reset_block_timings();
    let gate = CancelGate::new();
    let mut steps = 0_u64;
    let mut mic_sum = 0.0_f64;

    alloc_counter::reset();
    let t0 = Instant::now();
    ArenaPool::new(ArenaConfig::default()).scope(|arena| -> Result<(), String> {
        let cx = Cx::new(
            &gate,
            arena,
            StreamKey {
                seed: admitted.seed,
                kernel_id: 154,
                tile: 0,
                iteration: 0,
            },
            Budget::INFINITE,
            ExecMode::Deterministic,
        );
        while lowered.system.time_s() < end_s {
            lowered
                .system
                .step_toward(end_s, dt_s, &cx)
                .map_err(|e| format!("step failed: {e}"))?;
            steps = steps.saturating_add(1);
            for mic in &mut mics {
                if let Some(pa) = mic
                    .advance(&lowered.system)
                    .map_err(|why| format!("mic advance failed: {why}"))?
                {
                    mic_sum += pa.abs();
                }
            }
        }
        Ok(())
    })?;
    let wall_s = t0.elapsed().as_secs_f64();
    let alloc_snap = alloc_counter::snapshot();
    std::hint::black_box(mic_sum);

    let timings = lowered.system.block_timings_ns();
    let total_ns: u64 = timings.iter().copied().sum();
    let block_fractions: Vec<BlockFraction> = timings
        .iter()
        .enumerate()
        .map(|(idx, &ns)| BlockFraction {
            block: idx,
            mode: block_modes
                .get(idx)
                .cloned()
                .unwrap_or_else(|| "unknown".to_string()),
            wall_ns: ns,
            fraction: if total_ns > 0 {
                ns as f64 / total_ns as f64
            } else {
                0.0
            },
        })
        .collect();

    Ok((wall_s, steps, alloc_snap, plan_hash, block_fractions))
}

fn bench_assembly(cfg: &BenchConfig, spec: &AssemblySpec) -> Result<WorkloadResult, String> {
    for _ in 0..cfg.warmup {
        let _ = run_assembly_once(&cfg.root, spec)?;
    }
    let mut samples = Vec::with_capacity(cfg.reps);
    let mut reps_data = Vec::with_capacity(cfg.reps);
    for _ in 0..cfg.reps {
        let (wall_s, steps, alloc_snap, plan_hash, blocks) = run_assembly_once(&cfg.root, spec)?;
        samples.push(wall_s);
        reps_data.push((wall_s, steps, alloc_snap, plan_hash, blocks));
    }
    let (wall_s, wall_iqr_ratio) = median_and_iqr_ratio(&samples);
    let median_idx = reps_data
        .iter()
        .enumerate()
        .min_by(|(_, a), (_, b)| (a.0 - wall_s).abs().total_cmp(&(b.0 - wall_s).abs()))
        .map_or(0, |(idx, _)| idx);
    let (_, last_steps, last_alloc, last_hash, last_blocks) = reps_data.swap_remove(median_idx);
    let steps_f = last_steps.max(1) as f64;
    Ok(WorkloadResult {
        workload: spec.workload,
        category: spec.category,
        source_file: spec.fsim_rel,
        steps: last_steps,
        step_unit: "step",
        audio_s: spec.audio_s,
        wall_s,
        wall_s_samples: samples,
        wall_iqr_ratio,
        us_per_step: (wall_s * 1.0e6) / steps_f,
        wall_s_per_audio_s: spec.audio_s.map(|a| wall_s / a),
        allocs_per_step: Some(last_alloc.allocs as f64 / steps_f),
        bytes_alloc_per_step: Some(last_alloc.alloc_bytes as f64 / steps_f),
        peak_live_bytes: Some(last_alloc.peak_live_bytes),
        peak_rss_bytes: current_rss_bytes(),
        threads: 1,
        plan_hash: last_hash,
        block_fractions: last_blocks,
        notes: spec.notes,
    })
}

fn discover_music_render(cfg: &BenchConfig) -> Result<PathBuf, String> {
    if let Some(path) = &cfg.music_render {
        if path.is_file() {
            return Ok(path.clone());
        }
        return Err(format!("--music-render not found: {}", path.display()));
    }
    if let Ok(exe) = std::env::current_exe()
        && let Some(deps_dir) = exe.parent()
        && let Some(profile_dir) = deps_dir.parent()
    {
        let sibling = profile_dir.join("music_render");
        if sibling.is_file() {
            return Ok(sibling);
        }
    }
    if let Ok(target) = std::env::var("CARGO_TARGET_DIR") {
        for profile in ["release", "debug"] {
            let cand = PathBuf::from(&target).join(profile).join("music_render");
            if cand.is_file() {
                return Ok(cand);
            }
        }
    }
    for profile in ["release", "debug"] {
        let cand = cfg.root.join("target").join(profile).join("music_render");
        if cand.is_file() {
            return Ok(cand);
        }
    }
    Err("music_render binary not found; pass --music-render <PATH>".to_string())
}

fn extract_json_hex_field(text: &str, key: &str) -> Option<String> {
    let needle = format!("\"{key}\":\"");
    let start = text.find(&needle)? + needle.len();
    let tail = &text[start..];
    let end = tail.find('"')?;
    Some(tail[..end].to_string())
}

fn parse_macos_time_rss(stderr: &str) -> u64 {
    for line in stderr.lines() {
        let trimmed = line.trim();
        if trimmed.ends_with("maximum resident set size")
            && let Some(first) = trimmed.split_whitespace().next()
            && let Ok(bytes) = first.parse::<u64>()
        {
            return bytes;
        }
        if let Some(rest) = trimmed.strip_prefix("Maximum resident set size (kbytes):")
            && let Ok(kb) = rest.trim().parse::<u64>()
        {
            return kb.saturating_mul(1024);
        }
    }
    0
}

fn bench_instrument_note(cfg: &BenchConfig) -> Result<WorkloadResult, String> {
    let bin = discover_music_render(cfg)?;
    let audio_s = 0.25_f64;
    let samples_count = 12_000_u64;
    let nonce = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let tmp_root =
        std::env::temp_dir().join(format!("fsim-bench-reed-{}-{nonce}", std::process::id()));
    std::fs::create_dir_all(&tmp_root).map_err(|e| format!("mkdir tmp: {e}"))?;

    // music_render refuses to overwrite a rendered file, so every run renders to its own.
    let runs = std::cell::Cell::new(0_u32);
    let run_once = || -> Result<(f64, u64, String), String> {
        runs.set(runs.get() + 1);
        let wav = tmp_root.join(format!("reed-{}.wav", runs.get()));
        let sidecar = wav.with_extension("provenance.json");
        let t0 = Instant::now();
        let output = if cfg!(target_os = "macos") {
            Command::new("/usr/bin/time")
                .arg("-l")
                .arg(&bin)
                .args(["reed", "--seconds", "0.25"])
                .arg(&wav)
                .current_dir(&cfg.root)
                .output()
        } else {
            Command::new(&bin)
                .args(["reed", "--seconds", "0.25"])
                .arg(&wav)
                .current_dir(&cfg.root)
                .output()
        }
        .map_err(|e| format!("failed to run {}: {e}", bin.display()))?;
        let wall_s = t0.elapsed().as_secs_f64();
        if !output.status.success() {
            return Err(format!(
                "music_render reed failed ({}): {}",
                output.status,
                String::from_utf8_lossy(&output.stderr)
            ));
        }
        let rss = parse_macos_time_rss(&String::from_utf8_lossy(&output.stderr));
        let sidecar_text = std::fs::read_to_string(&sidecar)
            .map_err(|e| format!("cannot read sidecar {}: {e}", sidecar.display()))?;
        let wav_hash = extract_json_hex_field(&sidecar_text, "wav_blake3")
            .ok_or_else(|| "missing wav_blake3 in music_render provenance sidecar".to_string())?;
        Ok((wall_s, rss, wav_hash))
    };

    for _ in 0..cfg.warmup {
        let _ = run_once()?;
    }
    let mut wall_samples = Vec::with_capacity(cfg.reps);
    let mut max_rss = 0_u64;
    let mut wav_hash = String::new();
    for _ in 0..cfg.reps {
        let (wall_s, rss, hash) = run_once()?;
        wall_samples.push(wall_s);
        max_rss = max_rss.max(rss);
        wav_hash = hash;
    }
    let (wall_s, wall_iqr_ratio) = median_and_iqr_ratio(&wall_samples);
    let wall_ns = (wall_s * 1.0e9) as u64;
    Ok(WorkloadResult {
        workload: "instrument_note_reed",
        category: "instrument-note-e2e",
        source_file: "crates/fs-couple/src/bin/music_render.rs",
        steps: samples_count,
        step_unit: "audio_sample",
        audio_s: Some(audio_s),
        wall_s,
        wall_s_samples: wall_samples,
        wall_iqr_ratio,
        us_per_step: (wall_s * 1.0e6) / (samples_count as f64),
        wall_s_per_audio_s: Some(wall_s / audio_s),
        allocs_per_step: None,
        bytes_alloc_per_step: None,
        peak_live_bytes: None,
        peak_rss_bytes: if max_rss > 0 {
            max_rss
        } else {
            current_rss_bytes()
        },
        threads: 1,
        plan_hash: wav_hash,
        block_fractions: vec![BlockFraction {
            block: 0,
            mode: "music_render_reed_stream".to_string(),
            wall_ns,
            fraction: 1.0,
        }],
        notes: "Subprocess end-to-end 0.25 s 48 kHz reed note render (WAV + provenance sidecar); per-step heap allocations are null because measurement crosses process boundary.",
    })
}

fn bench_cooling_cht(cfg: &BenchConfig) -> Result<WorkloadResult, String> {
    let scene_rel = "examples/cooling-cht/heatsink-duct.json";
    let scene_path = cfg.root.join(scene_rel);
    let scene_bytes = std::fs::read(&scene_path)
        .map_err(|e| format!("cannot read {}: {e}", scene_path.display()))?;
    let plan_hash = hash_bytes(&scene_bytes).to_hex();
    let scene_str = scene_path.to_string_lossy().into_owned();
    let cells = 60_u64 * 20 * 14;

    let run_once = || -> Result<(f64, alloc_counter::AllocSnapshot), String> {
        alloc_counter::reset();
        let t0 = Instant::now();
        let out = fs_cli::run([
            "--json".to_string(),
            "cooling-cht".to_string(),
            scene_str.clone(),
        ]);
        let wall_s = t0.elapsed().as_secs_f64();
        let alloc_snap = alloc_counter::snapshot();
        if out.exit_code != 0 {
            return Err(format!(
                "cooling-cht failed (exit {}): {}",
                out.exit_code, out.stderr
            ));
        }
        std::hint::black_box(out.stdout.len());
        Ok((wall_s, alloc_snap))
    };

    for _ in 0..cfg.warmup {
        let _ = run_once()?;
    }
    let mut wall_samples = Vec::with_capacity(cfg.reps);
    let mut last_alloc = alloc_counter::AllocSnapshot {
        allocs: 0,
        alloc_bytes: 0,
        peak_live_bytes: 0,
    };
    for _ in 0..cfg.reps {
        let (wall_s, alloc_snap) = run_once()?;
        wall_samples.push(wall_s);
        last_alloc = alloc_snap;
    }
    let (wall_s, wall_iqr_ratio) = median_and_iqr_ratio(&wall_samples);
    let cells_f = cells as f64;
    let wall_ns = (wall_s * 1.0e9) as u64;
    Ok(WorkloadResult {
        workload: "cooling_cht_voxel",
        category: "voxel-conjugate-heat-transfer",
        source_file: scene_rel,
        steps: cells,
        step_unit: "voxel_cell",
        audio_s: None,
        wall_s,
        wall_s_samples: wall_samples,
        wall_iqr_ratio,
        us_per_step: (wall_s * 1.0e6) / cells_f,
        wall_s_per_audio_s: None,
        allocs_per_step: Some(last_alloc.allocs as f64 / cells_f),
        bytes_alloc_per_step: Some(last_alloc.alloc_bytes as f64 / cells_f),
        peak_live_bytes: Some(last_alloc.peak_live_bytes),
        peak_rss_bytes: current_rss_bytes(),
        threads: 1,
        plan_hash,
        block_fractions: vec![BlockFraction {
            block: 0,
            mode: "simplec_and_conjugate_energy".to_string(),
            wall_ns,
            fraction: 1.0,
        }],
        notes: "Steady 60x20x14 (16,800-cell) plate-fin heatsink duct via in-process fs-cli cooling-cht (SIMPLEC flow + conjugate energy).",
    })
}

fn format_opt_f64(val: Option<f64>) -> String {
    match val {
        Some(v) if v.is_finite() => format!("{v:.6}"),
        _ => "null".to_string(),
    }
}

fn format_opt_u64(val: Option<u64>) -> String {
    match val {
        Some(v) => v.to_string(),
        None => "null".to_string(),
    }
}

fn result_to_json(r: &WorkloadResult) -> String {
    let profile = if cfg!(debug_assertions) {
        "debug"
    } else {
        "release"
    };
    let samples: Vec<String> = r.wall_s_samples.iter().map(|s| format!("{s:.6}")).collect();
    let blocks: Vec<String> = r
        .block_fractions
        .iter()
        .map(|b| {
            format!(
                "{{\"block\":{},\"mode\":\"{}\",\"wall_ns\":{},\"fraction\":{:.6}}}",
                b.block,
                json_escape(&b.mode),
                b.wall_ns,
                b.fraction
            )
        })
        .collect();
    format!(
        "{{\"schema\":\"frankensim.coupled-bench-sample.v1\",\"workload\":\"{}\",\"category\":\"{}\",\"source_file\":\"{}\",\"build_profile\":\"{}\",\"steps\":{},\"step_unit\":\"{}\",\"audio_s\":{},\"wall_s\":{:.6},\"wall_s_samples\":[{}],\"wall_iqr_ratio\":{:.6},\"us_per_step\":{:.6},\"wall_s_per_audio_s\":{},\"allocs_per_step\":{},\"bytes_alloc_per_step\":{},\"peak_live_bytes\":{},\"peak_rss_bytes\":{},\"threads\":{},\"plan_hash\":\"{}\",\"block_fractions\":[{}],\"notes\":\"{}\"}}",
        json_escape(r.workload),
        json_escape(r.category),
        json_escape(r.source_file),
        profile,
        r.steps,
        json_escape(r.step_unit),
        format_opt_f64(r.audio_s),
        r.wall_s,
        samples.join(","),
        r.wall_iqr_ratio,
        r.us_per_step,
        format_opt_f64(r.wall_s_per_audio_s),
        format_opt_f64(r.allocs_per_step),
        format_opt_f64(r.bytes_alloc_per_step),
        format_opt_u64(r.peak_live_bytes),
        r.peak_rss_bytes,
        r.threads,
        json_escape(&r.plan_hash),
        blocks.join(","),
        json_escape(r.notes),
    )
}

fn parse_args() -> Result<BenchConfig, String> {
    let default_root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .unwrap_or_else(|| Path::new("."))
        .to_path_buf();
    let mut cfg = BenchConfig {
        root: default_root,
        workload: "all".to_string(),
        warmup: 1,
        reps: 3,
        music_render: None,
        json: false,
    };
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--bench" => i += 1,
            "--json" => {
                cfg.json = true;
                i += 1;
            }
            "--workload" => {
                i += 1;
                cfg.workload = args
                    .get(i)
                    .cloned()
                    .ok_or_else(|| "--workload requires a value".to_string())?;
                i += 1;
            }
            "--warmup" => {
                i += 1;
                cfg.warmup = args
                    .get(i)
                    .ok_or_else(|| "--warmup requires an integer".to_string())?
                    .parse::<usize>()
                    .map_err(|_| "--warmup must be a non-negative integer".to_string())?;
                i += 1;
            }
            "--reps" => {
                i += 1;
                cfg.reps = args
                    .get(i)
                    .ok_or_else(|| "--reps requires an integer".to_string())?
                    .parse::<usize>()
                    .ok()
                    .filter(|&v| v >= 1)
                    .ok_or_else(|| "--reps must be >= 1".to_string())?;
                i += 1;
            }
            "--music-render" => {
                i += 1;
                cfg.music_render =
                    Some(PathBuf::from(args.get(i).ok_or_else(|| {
                        "--music-render requires a path".to_string()
                    })?));
                i += 1;
            }
            "--root" => {
                i += 1;
                cfg.root = PathBuf::from(
                    args.get(i)
                        .ok_or_else(|| "--root requires a path".to_string())?,
                );
                i += 1;
            }
            other => return Err(format!("unknown argument: {other}")),
        }
    }
    Ok(cfg)
}

const GAS_PISTON: AssemblySpec = AssemblySpec {
    workload: "gas_piston_lumped",
    category: "lumped-coupled",
    fsim_rel: "examples/assemblies/gas_piston.fsim",
    source_patch: Some(("-6361.725123519331N", "-6861.725123519331N")),
    packs: &[
        (
            CardPackKind::Material,
            "examples/assemblies/packs/steel-music-wire-heptonstall-ligo-p1400229.fsmcdpk",
        ),
        (
            CardPackKind::Material,
            "examples/assemblies/packs/nitrogen-n2-mcbride2002-lemmon2004.fsmcdpk",
        ),
    ],
    audio_s: None,
    notes: "Lumped N2 GasCavity + steel piston under +500 N compression step (40 steps @ 0.5 ms).",
};

const FE_THERMAL: AssemblySpec = AssemblySpec {
    workload: "fe_thermal_contact_field",
    category: "field-coupled-fe",
    fsim_rel: "examples/assemblies/nonmatching_thermal_pair.fsim",
    source_patch: None,
    packs: &[
        (
            CardPackKind::Material,
            "examples/assemblies/packs/aluminum-pure-thermal-nbs-c447.fsmcdpk",
        ),
        (
            CardPackKind::Interface,
            "examples/system/atkins1964/al6061t6-lathe-0p30um-vacuum.fsintpk",
        ),
    ],
    audio_s: None,
    notes: "Two 3-D P1 FE aluminum slabs on non-matching grids joined by mapped Atkins 1964 contact (54 steps @ 50 ms); frictional heating directly into FE thermal bodies is not yet lowered in owners::conduction.",
};

const DRUM_STRIKE: AssemblySpec = AssemblySpec {
    workload: "drum_strike_audio",
    category: "audio-rate-coupled",
    fsim_rel: "examples/assemblies/drum_strike.fsim",
    source_patch: None,
    packs: &[
        (
            CardPackKind::Material,
            "crates/fs-vkplate/packs/head-film-pet-mylar-dupont-matsuzawa1959.fsmatpk",
        ),
        (
            CardPackKind::Material,
            "crates/fs-vkplate/packs/stick-hickory-shagbark-fpl-gtr282.fsmatpk",
        ),
        (
            CardPackKind::Material,
            "examples/assemblies/packs/nitrogen-n2-mcbride2002-lemmon2004.fsmcdpk",
        ),
    ],
    audio_s: Some(0.005),
    notes: "Audio-rate 48 kHz (240 steps = 5 ms) two-head Mylar drum + N2 cavity + hickory Hertz impact + two baffled microphones.",
};

fn main() -> std::process::ExitCode {
    let cfg = match parse_args() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("coupled_workloads: {e}");
            return std::process::ExitCode::from(2);
        }
    };

    let selected: Vec<&str> = if cfg.workload == "all" {
        vec![
            "gas_piston_lumped",
            "fe_thermal_contact_field",
            "drum_strike_audio",
            "instrument_note_reed",
            "cooling_cht_voxel",
        ]
    } else {
        vec![cfg.workload.as_str()]
    };

    for name in selected {
        let res = match name {
            "gas_piston_lumped" => bench_assembly(&cfg, &GAS_PISTON),
            "fe_thermal_contact_field" => bench_assembly(&cfg, &FE_THERMAL),
            "drum_strike_audio" => bench_assembly(&cfg, &DRUM_STRIKE),
            "instrument_note_reed" => bench_instrument_note(&cfg),
            "cooling_cht_voxel" => bench_cooling_cht(&cfg),
            other => Err(format!("unknown workload: {other}")),
        };
        match res {
            Ok(row) => {
                if cfg.json {
                    println!("{}", result_to_json(&row));
                } else {
                    println!(
                        "{}: wall={:.4}s steps={} us/step={:.2} allocs/step={} peak_rss={}MiB plan={}",
                        row.workload,
                        row.wall_s,
                        row.steps,
                        row.us_per_step,
                        format_opt_f64(row.allocs_per_step),
                        row.peak_rss_bytes / (1024 * 1024),
                        &row.plan_hash[..12.min(row.plan_hash.len())]
                    );
                }
            }
            Err(err) => {
                eprintln!("coupled_workloads ({name}): {err}");
                return std::process::ExitCode::FAILURE;
            }
        }
    }
    std::process::ExitCode::SUCCESS
}
