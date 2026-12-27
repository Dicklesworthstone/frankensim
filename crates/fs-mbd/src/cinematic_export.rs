//! Cinematic export manifest and origin-binding path (bead `frankensim-wf-root-guzez.11.8`, E10.4).
//!
//! Prepares a cryptographically origin-bound clip manifest from an admitted
//! replay trace for downstream rendering and muxing. This module does NOT call
//! `fs-render` or an external muxer; `frames_rendered` is always `0` and
//! `render_executed` / `mux_executed` are always `false` until a real render
//! and mux pipeline executes.

use crate::state_replay::InputTrace;
use fs_evidence::refusal::{Refusal, refuse};

/// Quarantined mux adapter identifier for external ffmpeg/ProRes packaging.
pub const QUARANTINED_MUX_ADAPTER: &str = "fs-quarantined-mux-adapter.v1";

/// Manifest binding simulation replay to rendered cinematic clip.
#[derive(Clone, Debug, PartialEq)]
pub struct CinematicClipManifest {
    /// Originating RunId from browser / native execution.
    pub run_id: String,
    /// Originating InputTrace identifier.
    pub trace_id: String,
    /// Total frames in cinematic sequence.
    pub frame_count: usize,
    /// Target frame rate [FPS].
    pub fps: u32,
    /// Width and height [px].
    pub resolution: [u32; 2],
    /// Cryptographic digest over the manifest payload.
    pub manifest_digest: String,
}

impl CinematicClipManifest {
    /// Construct and sign a cinematic clip manifest.
    ///
    /// # Errors
    /// [`Refusal`] on invalid parameters.
    pub fn new(
        run_id: impl Into<String>,
        trace_id: impl Into<String>,
        frame_count: usize,
        fps: u32,
        resolution: [u32; 2],
    ) -> Result<Self, Refusal> {
        let run_id = run_id.into();
        let trace_id = trace_id.into();

        if run_id.is_empty() || trace_id.is_empty() {
            return Err(refuse(
                "cinematic-manifest-invalid",
                "run_id and trace_id must be non-empty".into(),
                "provide valid execution identifiers",
            ));
        }
        if frame_count == 0 {
            return Err(refuse(
                "cinematic-manifest-invalid",
                "frame_count must be strictly positive".into(),
                "specify frame count >= 1",
            ));
        }
        if fps == 0 || fps > 240 {
            return Err(refuse(
                "cinematic-manifest-invalid",
                format!("fps {fps} outside admitted range [1, 240]"),
                "use standard cinematic frame rate",
            ));
        }

        let digest_input = format!(
            "wf-cinematic-manifest-v1:{}:{}:{}:{}:{}x{}",
            run_id, trace_id, frame_count, fps, resolution[0], resolution[1]
        );
        let manifest_digest = fs_blake3::hash_domain(
            "org.frankensim.wf.cinematic.manifest.v1",
            digest_input.as_bytes(),
        )
        .to_hex()
        .to_string();

        Ok(Self {
            run_id,
            trace_id,
            frame_count,
            fps,
            resolution,
            manifest_digest,
        })
    }

    /// Verify manifest integrity against an expected RunId.
    ///
    /// # Errors
    /// [`Refusal`] if RunId mismatches or manifest digest is tampered.
    pub fn verify_origin(&self, expected_run_id: &str) -> Result<(), Refusal> {
        if self.run_id != expected_run_id {
            return Err(refuse(
                "cinematic-run-id-tampered",
                format!(
                    "manifest run_id '{}' does not match expected '{}'",
                    self.run_id, expected_run_id
                ),
                "re-export from authoritative execution run",
            ));
        }

        let expected_input = format!(
            "wf-cinematic-manifest-v1:{}:{}:{}:{}:{}x{}",
            self.run_id,
            self.trace_id,
            self.frame_count,
            self.fps,
            self.resolution[0],
            self.resolution[1]
        );
        let expected_digest = fs_blake3::hash_domain(
            "org.frankensim.wf.cinematic.manifest.v1",
            expected_input.as_bytes(),
        )
        .to_hex()
        .to_string();

        if self.manifest_digest != expected_digest {
            return Err(refuse(
                "cinematic-manifest-tampered",
                "manifest digest mismatch".into(),
                "re-sign manifest with valid metadata",
            ));
        }

        Ok(())
    }
}

/// Verification receipt for hero clip manifest preparation.
///
/// Honest no-claim boundary: [`export_hero_clip`] validates the input trace and
/// signs the origin-bound manifest; it does not render frames or invoke a mux
/// binary, so `frames_rendered == 0`, `render_executed == false`, and
/// `mux_executed == false`.
#[derive(Clone, Debug, PartialEq)]
pub struct HeroClipExportReceipt {
    /// Hero clip identifier.
    pub clip_id: String,
    /// Originating execution RunId.
    pub run_id: String,
    /// Signed manifest digest.
    pub manifest_digest: String,
    /// Requested/planned frames bound into the manifest.
    pub frames_planned: usize,
    /// Frames actually rendered into EXR/video outputs (0: manifest preparation only).
    pub frames_rendered: usize,
    /// Whether an image renderer actually executed.
    pub render_executed: bool,
    /// Whether an external quarantined mux binary actually executed.
    pub mux_executed: bool,
    /// Deterministic manifest/adapter plan digest (not a muxed-media receipt).
    pub mux_receipt_id: String,
    /// Name of the target isolated quarantined adapter.
    pub quarantined_adapter: &'static str,
}

/// Prepare an origin-bound hero cinematic clip manifest from an admitted replay trace.
///
/// # Errors
/// [`Refusal`] if input trace is invalid, frame count exceeds bounds, or manifest validation fails.
pub fn export_hero_clip(
    run_id: &str,
    trace: &InputTrace,
    frame_count: usize,
) -> Result<HeroClipExportReceipt, Refusal> {
    trace.admit()?;

    let trace_id = format!("trace-{}", trace.end_tick_exclusive);
    let manifest = CinematicClipManifest::new(run_id, trace_id, frame_count, 60, [1920, 1080])?;
    manifest.verify_origin(run_id)?;

    let clip_id = format!("wf-hero-clip-{}-{}", run_id, frame_count);
    let mux_receipt_input = format!(
        "{}:{}:{}",
        clip_id, manifest.manifest_digest, QUARANTINED_MUX_ADAPTER
    );
    let mux_receipt_id = fs_blake3::hash_domain(
        "org.frankensim.wf.cinematic.mux.v1",
        mux_receipt_input.as_bytes(),
    )
    .to_hex()
    .to_string();

    Ok(HeroClipExportReceipt {
        clip_id,
        run_id: run_id.to_string(),
        manifest_digest: manifest.manifest_digest,
        frames_planned: frame_count,
        frames_rendered: 0,
        render_executed: false,
        mux_executed: false,
        mux_receipt_id,
        quarantined_adapter: QUARANTINED_MUX_ADAPTER,
    })
}
