//! Wasm32 `wasm-bindgen` surface over [`fs_runtime::AssemblyRuntime`].

#![forbid(unsafe_code)]
#![warn(missing_docs)]

use core::fmt::Write as _;

use fs_runtime::{
    AssemblyRuntime, BlockPrecision, FidelitySelectionPolicy, MAX_PACKS, RuntimeCheckpoint,
    RuntimeConfig, RuntimeRefusal,
};

#[cfg(target_arch = "wasm32")]
use wasm_bindgen::prelude::*;

/// Fixed-support, two-register instrument on the shared composition kernel.
/// The opt-in offline renderer uses the worklet's SI construction packet.
#[cfg(feature = "performance")]
#[cfg_attr(target_arch = "wasm32", wasm_bindgen)]
pub struct WasmPluckedBank {
    inner: fs_runtime::PluckedBank,
}

#[cfg(feature = "performance")]
#[cfg_attr(target_arch = "wasm32", wasm_bindgen)]
impl WasmPluckedBank {
    /// Supply 112 rows of 13 SI geometry values and the matching fixed table.
    pub fn load(geometry: &[f64], ports: &[f32], seed: u64) -> Result<Self, String> {
        fs_runtime::PluckedBank::load(geometry, ports, seed)
            .map(|inner| Self { inner })
            .map_err(|r| r.to_json())
    }

    /// A velocity of zero releases a key. Key zero releases the whole bank.
    pub fn key(&self, midi: usize, velocity: f64, ranks: u32) -> Result<(), String> {
        self.inner
            .key(midi, velocity, ranks)
            .map_err(|r| r.to_json())
    }

    /// Fill 0–128 stereo frames at 48 kHz, 3 Pa per full scale.
    pub fn render(&mut self, left: &mut [f32], right: &mut [f32]) -> Result<(), String> {
        self.inner.render(left, right).map_err(|r| r.to_json())
    }

    /// Number of accepted 48 kHz steps.
    #[must_use]
    pub fn steps(&self) -> u64 {
        self.inner.steps()
    }

    /// Wire and board energy, wire and board work, heat, discarded energy,
    /// and kernel energy imbalance in joules. Query outside audio callbacks.
    #[must_use]
    pub fn energies_j(&self) -> Vec<f64> {
        self.inner.energies_j().to_vec()
    }
}

/// Browser / Node `wasm-bindgen` robotics simulation surface (`WasmRoboticsScene`,
/// `WasmRoboticsCheckpoint`; opt-in feature `robotics`).
#[cfg(feature = "robotics")]
pub mod robotics;

#[cfg(feature = "robotics")]
pub use robotics::{
    WasmAssetStore, WasmF32Buffer, WasmF64Buffer, WasmRoboticsCheckpoint, WasmRoboticsScene,
    WasmRoboticsSceneBatch,
};

/// Browser / Node `wasm-bindgen` coupled rigid + deformable `<flexcomp>` robotics
/// surface (`WasmFlexRoboticsScene`, `WasmFlexRoboticsCheckpoint`; opt-in feature
/// `robotics-flex`).
#[cfg(feature = "robotics-flex")]
pub mod robotics_flex;

#[cfg(feature = "robotics-flex")]
pub use robotics_flex::{WasmFlexRoboticsCheckpoint, WasmFlexRoboticsScene};

/// Compile-time cryptographic build attestation for browser/Node schema and
/// freshness verification (`frankensim.wasm-build-attestation.v1`, Artifact M6).
#[cfg_attr(target_arch = "wasm32", wasm_bindgen)]
#[must_use]
pub fn build_attestation() -> String {
    format!(
        "{{\"schema\":\"frankensim.wasm-build-attestation.v1\",\"crate_name\":\"{}\",\"feature_set\":\"{}\",\"git_head\":\"{}\",\"cargo_lock_blake3\":\"{}\",\"matdb_pack_schema_version\":1,\"built_at_utc\":\"{}\"}}",
        env!("CARGO_PKG_NAME"),
        env!("FRANKENSIM_BUILD_FEATURE_SET"),
        env!("FRANKENSIM_BUILD_GIT_HEAD"),
        env!("FRANKENSIM_BUILD_LOCK_BLAKE3"),
        env!("FRANKENSIM_BUILD_AT_UTC"),
    )
}

/// Browser / Node / AudioWorklet wrapper around [`AssemblyRuntime`].
#[cfg_attr(target_arch = "wasm32", wasm_bindgen)]
pub struct WasmRuntime {
    inner: AssemblyRuntime,
}

/// Reusable in-memory save of one [`WasmRuntime`], including inputs and sensors.
///
/// A checkpoint belongs to its originating runtime. It is not a serialized
/// browser-storage format; call `free()` from JavaScript when no longer needed.
#[cfg_attr(target_arch = "wasm32", wasm_bindgen)]
pub struct WasmCheckpoint {
    inner: RuntimeCheckpoint,
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen)]
impl WasmCheckpoint {
    /// Captured simulation time [s].
    #[must_use]
    pub fn time_s(&self) -> f64 {
        self.inner.time_s()
    }

    /// Captured accepted kernel steps.
    #[must_use]
    pub fn steps(&self) -> u64 {
        self.inner.steps()
    }

    /// Whether the runtime was halted when captured.
    #[must_use]
    pub fn is_halted(&self) -> bool {
        self.inner.is_halted()
    }
}

fn framing_err(msg: impl Into<String>) -> String {
    RuntimeRefusal::new("invalid-pack-framing", "load", msg).to_json()
}

fn slice_packs<'a>(pack_bytes: &'a [u8], pack_lengths: &[u32]) -> Result<Vec<&'a [u8]>, String> {
    if pack_lengths.len() > MAX_PACKS {
        return Err(framing_err(format!(
            "too many packs: {} exceeds limit {MAX_PACKS}",
            pack_lengths.len()
        )));
    }
    let mut packs = Vec::with_capacity(pack_lengths.len());
    let mut pos = 0usize;
    for (i, &len_u32) in pack_lengths.iter().enumerate() {
        let len = usize::try_from(len_u32)
            .map_err(|_| framing_err(format!("pack {i} length exceeds address space")))?;
        let end = pos
            .checked_add(len)
            .ok_or_else(|| framing_err("pack length overflow"))?;
        let slice = pack_bytes.get(pos..end).ok_or_else(|| {
            framing_err(format!(
                "pack {i} range {pos}..{end} exceeds {} bytes",
                pack_bytes.len()
            ))
        })?;
        packs.push(slice);
        pos = end;
    }
    if pos != pack_bytes.len() {
        return Err(framing_err(format!(
            "trailing pack bytes: consumed {pos} of {}",
            pack_bytes.len()
        )));
    }
    Ok(packs)
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen)]
impl WasmRuntime {
    /// Load a `.fsim` assembly and concatenated `FSMCDPK\0`/`FSINTPK\0` packs.
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = load))]
    pub fn load(
        fsim_bytes: &[u8],
        pack_bytes: &[u8],
        pack_lengths: &[u32],
        seed_override: Option<u64>,
    ) -> Result<Self, String> {
        let packs = slice_packs(pack_bytes, pack_lengths)?;
        let inner =
            AssemblyRuntime::load(fsim_bytes, &packs, seed_override).map_err(|r| r.to_json())?;
        Ok(Self { inner })
    }

    /// Load a `.fsim` assembly and concatenated `FSMCDPK\0`/`FSINTPK\0` packs
    /// under an explicit precision (`"f64"`, `"f32"`, or `"mixed"`) and
    /// optional fidelity-ladder rung index (`None` = first registered rung).
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = loadWithConfig))]
    pub fn load_with_config(
        fsim_bytes: &[u8],
        pack_bytes: &[u8],
        pack_lengths: &[u32],
        seed_override: Option<u64>,
        precision: &str,
        rung_index: Option<usize>,
    ) -> Result<Self, String> {
        let prec = BlockPrecision::parse(precision).ok_or_else(|| {
            RuntimeRefusal::new(
                "invalid-precision",
                "load",
                format!("unsupported precision `{precision}`; expected f64, f32, or mixed"),
            )
            .to_json()
        })?;
        let fidelity_policy = match rung_index {
            Some(idx) => FidelitySelectionPolicy::LadderIndex(idx),
            None => FidelitySelectionPolicy::FirstRegistered,
        };
        let packs = slice_packs(pack_bytes, pack_lengths)?;
        let inner = AssemblyRuntime::load_with_config(
            fsim_bytes,
            &packs,
            seed_override,
            RuntimeConfig {
                precision: prec,
                fidelity_policy,
            },
        )
        .map_err(|r| r.to_json())?;
        Ok(Self { inner })
    }

    /// Declared block arithmetic precision (`"f64"`, `"f32"`, or `"mixed"`).
    #[must_use]
    pub fn precision(&self) -> String {
        self.inner.precision().as_str().to_owned()
    }

    /// Canonical JSON array of `{"part":...,"rung":...}` pairs chosen during lowering.
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(js_name = chosenRungs))]
    #[must_use]
    pub fn chosen_rungs(&self) -> String {
        let mut out = String::from("[");
        for (i, (part, rung)) in self.inner.chosen_rungs().iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            out.push_str("{\"part\":");
            push_json_str(&mut out, part);
            out.push_str(",\"rung\":");
            push_json_str(&mut out, rung);
            out.push('}');
        }
        out.push(']');
        out
    }

    /// Canonical JSON array of interactive input descriptors.
    #[must_use]
    pub fn inputs(&self) -> String {
        self.inner.inputs_json()
    }

    /// Set one interactive input by index.
    pub fn set_input(&self, index: usize, value: f64) -> Result<(), String> {
        self.inner.set_input(index, value).map_err(|r| r.to_json())
    }

    /// Set one interactive input by declared name.
    pub fn set_input_by_name(&self, name: &str, value: f64) -> Result<(), String> {
        self.inner
            .set_input_by_name(name, value)
            .map_err(|r| r.to_json())
    }

    /// Canonical JSON snapshot descriptor (`SnapshotDescriptor`).
    #[must_use]
    pub fn probes(&self) -> String {
        self.inner.probes_json()
    }

    /// Mechanical step [s] and steps per pressure frame as JSON for a
    /// microphone, absent for other probes. Query once at load time.
    #[must_use]
    pub fn microphone_clock(&self, probe_index: usize) -> Option<String> {
        self.inner
            .microphone_clock(probe_index)
            .map(|(dt, ratio)| format!(r#"{{"dtS":{dt},"substeps":{ratio}}}"#))
    }

    /// Required `Float64Array` length for [`Self::read_probes`].
    #[must_use]
    pub fn snapshot_len(&self) -> usize {
        self.inner.snapshot_len()
    }

    /// Save physics, inputs, sensors and refusal state for later rewind.
    ///
    /// Allocates; call outside an AudioWorklet render callback.
    pub fn checkpoint(&self) -> Result<WasmCheckpoint, String> {
        self.inner
            .checkpoint()
            .map(|inner| WasmCheckpoint { inner })
            .map_err(|r| r.to_json())
    }

    /// Restore a reusable checkpoint from this runtime, including halt state.
    ///
    /// A foreign checkpoint refuses without changing the runtime. Allocates;
    /// call outside an AudioWorklet render callback.
    pub fn restore(&mut self, checkpoint: &WasmCheckpoint) -> Result<(), String> {
        self.inner
            .restore(&checkpoint.inner)
            .map_err(|r| r.to_json())
    }

    /// Advance by `dt_s` seconds and return total accepted steps.
    pub fn step(&mut self, dt_s: f64) -> Result<u64, String> {
        self.inner
            .step(dt_s)
            .map(|_| self.inner.steps())
            .map_err(|r| r.to_json())
    }

    /// Fill `out[..snapshot_len()]` with current flat probe values.
    pub fn read_probes(&self, out: &mut [f64]) -> Result<usize, String> {
        self.inner.read_probes(out).map_err(|r| r.to_json())
    }

    /// AudioWorklet block render into `out` (`Float32Array`), halting with silence on refusal.
    pub fn render_f32(
        &mut self,
        probe_index: usize,
        dt_s: f64,
        substeps: usize,
        out: &mut [f32],
    ) -> usize {
        self.inner.render_f32(probe_index, dt_s, substeps, out)
    }

    /// Canonical JSON export of the kernel window ledger.
    #[must_use]
    pub fn ledger(&self) -> String {
        self.inner.ledger_json()
    }

    /// Poll and clear the refusal that halted the runtime, reported at most once.
    pub fn take_refusal(&mut self) -> Option<String> {
        self.inner.take_refusal().map(|r| r.to_json())
    }

    /// Whether the runtime has halted after a refusal.
    #[must_use]
    pub fn is_halted(&self) -> bool {
        self.inner.is_halted()
    }

    /// Current accepted simulation time [s].
    #[must_use]
    pub fn time_s(&self) -> f64 {
        self.inner.time_s()
    }

    /// Total accepted kernel steps.
    #[must_use]
    pub fn steps(&self) -> u64 {
        self.inner.steps()
    }
}

fn push_json_str(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn microphone_stride_comes_from_the_lowered_receiver() {
        let film = include_bytes!(
            "../../fs-vkplate/packs/head-film-pet-mylar-dupont-matsuzawa1959.fsmatpk"
        );
        let assembly = include_bytes!("../../../examples/assemblies/diaphragm_pressure_step.fsim");
        let mut rt = WasmRuntime::load(assembly, film, &[film.len() as u32], None).unwrap();
        let dt = 1.0 / 192_000.0;
        assert_eq!(
            rt.microphone_clock(1),
            Some(format!(r#"{{"dtS":{dt},"substeps":4}}"#))
        );
        assert_eq!(rt.microphone_clock(2), None);
        let mut out = [1.0; 4];
        assert_eq!(rt.render_f32(1, dt, 2, &mut out), 0);
        assert_eq!((rt.steps(), out), (0, [0.0; 4]));
        assert!(
            rt.take_refusal()
                .unwrap()
                .contains("microphone-substeps-mismatch")
        );
    }

    #[test]
    fn checkpoint_replays_inputs_and_recovers_a_halted_wrapper() {
        let fsim = include_bytes!("../../../examples/assemblies/forced_oscillator.fsim");
        let steel: &[u8] = include_bytes!(
            "../../../examples/assemblies/packs/steel-music-wire-heptonstall-ligo-p1400229.fsmcdpk"
        );
        let lengths = [u32::try_from(steel.len()).unwrap()];
        let mut runtime = WasmRuntime::load(fsim, steel, &lengths, None).unwrap();
        runtime.step(0.001).unwrap();
        runtime.set_input_by_name("load", -5.0).unwrap();
        let saved = runtime.checkpoint().unwrap();
        assert_eq!(saved.time_s(), runtime.time_s());
        assert_eq!(saved.steps(), runtime.steps());
        assert!(!saved.is_halted());
        let mut expected = [0.0; 16];
        assert_eq!(
            runtime.render_f32(0, 0.001, 1, &mut expected),
            expected.len()
        );
        let ledger = runtime.ledger();
        assert!(runtime.step(-1.0).is_err());
        runtime.restore(&saved).unwrap();
        assert!(!runtime.is_halted());
        assert!(runtime.take_refusal().is_none());
        let mut actual = [0.0; 16];
        assert_eq!(runtime.render_f32(0, 0.001, 1, &mut actual), actual.len());
        assert_eq!(actual.map(f32::to_bits), expected.map(f32::to_bits));
        assert_eq!(runtime.ledger(), ledger);
        let mut other = WasmRuntime::load(fsim, steel, &lengths, None).unwrap();
        assert!(
            other
                .restore(&saved)
                .unwrap_err()
                .contains("checkpoint-restore-refused")
        );
        assert_eq!(other.time_s(), 0.0);
    }

    #[test]
    fn forced_oscillator_native_matches_wasm_parity_bits() {
        let fsim = include_bytes!("../../../examples/assemblies/forced_oscillator.fsim");
        let steel: &[u8] = include_bytes!(
            "../../../examples/assemblies/packs/steel-music-wire-heptonstall-ligo-p1400229.fsmcdpk"
        );
        let len = u32::try_from(steel.len()).unwrap();
        let mut rt = WasmRuntime::load(fsim, steel, &[len], None).unwrap();
        assert_eq!(rt.snapshot_len(), 2);
        assert!(rt.inputs().contains("\"name\":\"load\""));
        assert!(rt.probes().contains("\"name\":\"mass_pos\""));
        for _ in 0..50 {
            rt.step(1.0e-3).unwrap();
        }
        let mut snap = [0.0_f64; 2];
        rt.read_probes(&mut snap).unwrap();
        rt.set_input(0, -5.0).unwrap();
        for _ in 0..25 {
            rt.step(1.0e-3).unwrap();
        }
        let mut snap2 = [0.0_f64; 2];
        rt.read_probes(&mut snap2).unwrap();
        let mut block = [0.0_f32; 8];
        assert_eq!(rt.render_f32(0, 1.0e-3, 1, &mut block), 8);
        assert_eq!(snap[0].to_bits(), 0x3f78_d8c3_5603_6c4c);
        // The same five pins as runtime.test.mjs and fs-runtime's native
        // forced_oscillator_native_bits_match_wasm_pins (both set in 0c255017be).
        assert_eq!(snap[1].to_bits(), 0x3fcd_e0a2_9744_0182);
        assert_eq!(snap2[0].to_bits(), 0x3f85_f471_fa9d_6702);
        assert_eq!(snap2[1].to_bits(), 0x3fc1_a15b_df0f_7a34);
        assert_eq!(block[7].to_bits(), 0x3c3f_9dbb);
        let bad = WasmRuntime::load(fsim, steel, &[len - 1], None);
        assert!(bad.err().unwrap().contains("invalid-pack-framing"));
        let too_many = vec![0u32; MAX_PACKS + 1];
        let over = WasmRuntime::load(fsim, &[], &too_many, None);
        assert!(over.err().unwrap().contains("too many packs"));
    }

    #[test]
    fn load_with_config_runs_stated_precision_and_rung_and_refuses_bad_precision() {
        let fsim = include_bytes!("../../../examples/assemblies/forced_oscillator.fsim");
        let steel: &[u8] = include_bytes!(
            "../../../examples/assemblies/packs/steel-music-wire-heptonstall-ligo-p1400229.fsmcdpk"
        );
        let len = u32::try_from(steel.len()).unwrap();
        let mut wasm_rt =
            WasmRuntime::load_with_config(fsim, steel, &[len], None, "mixed", Some(0)).unwrap();
        assert_eq!(wasm_rt.precision(), "mixed");
        assert!(wasm_rt.chosen_rungs().contains("\"rung\":\"lumped\""));

        let mut nat_rt = AssemblyRuntime::load_with_config(
            fsim,
            &[steel],
            None,
            RuntimeConfig {
                precision: BlockPrecision::Mixed,
                fidelity_policy: FidelitySelectionPolicy::LadderIndex(0),
            },
        )
        .unwrap();
        for _ in 0..20 {
            wasm_rt.step(1.0e-3).unwrap();
            nat_rt.step(1.0e-3).unwrap();
        }
        let (mut ws, mut ns) = ([0.0_f64; 2], [0.0_f64; 2]);
        wasm_rt.read_probes(&mut ws).unwrap();
        nat_rt.read_probes(&mut ns).unwrap();
        assert_eq!(ws[0].to_bits(), ns[0].to_bits());
        assert_eq!(ws[1].to_bits(), ns[1].to_bits());

        let bad = WasmRuntime::load_with_config(fsim, steel, &[len], None, "f16", None);
        assert!(bad.err().unwrap().contains("invalid-precision"));
    }

    #[test]
    fn build_attestation_emits_canonical_non_empty_provenance() {
        let json = build_attestation();
        for key in [
            "\"schema\":\"frankensim.wasm-build-attestation.v1\"",
            "\"crate_name\":\"fs-runtime-wasm\"",
            "\"feature_set\":",
            "\"git_head\":",
            "\"cargo_lock_blake3\":",
            "\"matdb_pack_schema_version\":1",
            "\"built_at_utc\":",
        ] {
            assert!(json.contains(key), "missing {key} in {json}");
        }
        assert!(!json.contains("\"git_head\":\"\""), "empty git_head in {json}");
        assert!(!json.contains("\"built_at_utc\":\"\""), "empty built_at_utc in {json}");
    }
}
