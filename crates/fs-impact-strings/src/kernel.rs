//! Reduced real-time impact on a bank of spans sharing a flexible support.
//!
//! SAME equations and SAME time discretization as the offline reference bank
//! (`impact_strings/linear.rs`) and engine (`impact_strings/engine.rs`):
//!
//! * every string is a stiff-string modal bank whose partials come from
//!   (T, EI, mu, L); with y(x) = sum(phi_n q_n) + x/L * b the completed-square
//!   coordinate z_n = q_n + beta_n b has unit mass and couples RECIPROCALLY to
//!   the bridge through the potential sum(w_n^2 (z_n - beta_n b)^2)/2;
//! * every diagonal oscillator (string partial, loaded board mode) advances
//!   with fs-couple's exact zero-order-hold map, the cross potential uses
//!   average-displacement forces and a small board Schur solve closes its
//!   work exactly; intrinsic string loss and board loss are the reference's
//!   symmetric velocity flows around that conservative step;
//! * the hammer is the reference's geometry-derived shank with the per-key
//!   WoolFelt card and Prony creep, solved implicitly against the string/board
//!   contact compliance.
//!
//! What is REDUCED (and declared, never hidden):
//!
//! * by default only the SOUNDING keys' strings are dynamic. Every other string
//!   stays attached to the bridge quasi-statically (its chord
//!   mass mu L/3 and tension stiffness T/L load the board), the reference's
//!   own image of a string with no retained partials. A key becomes dynamic
//!   at note-on with zero relative motion (energy-continuous) and returns to
//!   the static image once its relative energy is below a declared threshold;
//!   the energy discarded there is reported in the ledger. The optional silent
//!   bank retains every in-band partial of unplayed strings in the same coupled
//!   solve; sounding voices borrow those retained states without resetting them.
//! * string partials are capped per key (mode budget) and by a partial band;
//! * one mechanical step per audio sample (the reference default is four);
//! * dampers are a K-point viscous pad (the reference uses a finer quadrature
//!   of the same supplied or explicitly estimated pad);
//! * the soundboard keeps the complete FE modal slice below `board_band_hz`.
//!
//! All dense eigen-solves, exact-ZOH coefficient probes and projections are
//! cold (construction, note-on of a new key, voice retirement). The per-sample
//! path allocates nothing.
#![allow(clippy::too_many_lines, clippy::needless_range_loop)]

use crate::refmods::{
    board_geometry, felt,
    geometry::{self, Course},
    hammer_felt,
    linear::{Bank, BoardMode, dampers, string_stretching::{Material, Specification, WaveMaterial}},
    relaxation, shank, steinway_d, steinway_scale,
};
use crate::stretch::Stretch;
use crate::guided_stop::{Follower, Guide};
use fs_couple::modal_acoustic_time::{
    ModalAcousticMode, ModalAcousticTimeBudget, ModalAcousticTimeModel,
};
use fs_couple::pcm_wav::baffled::{BaffledPressure, MAX_RAYLEIGH_INPUTS, RayleighMedium, SurfaceSample};
use fs_couple::pcm_wav::baffled::gas::{GasPropagation, GasPropagationReport};
use fs_material::{Uniaxial, WoolFelt};
use fs_math::{c64::C64, det};
use std::f64::consts::{PI, TAU};

use fs_modal::bank_flow::{ModalFlow, MovingSupportDrag};
use fs_modal::shared_pad::PadPoint;

#[cfg(not(target_arch = "wasm32"))]
pub mod continuation;

/// Idealized backcheck/rest gap, as in the reference engine.
const CATCH_DISTANCE: f64 = 0.020;
/// Reference launch clearance below the string (engine.rs `arm`).
const LAUNCH_CLEARANCE: f64 = 0.002;
/// The scale dumped by the offline reference binary (`grand_piano --preset
/// steinway-d --dump-scale`): RT-0425 Appendix A wrapped-string model, 84
/// published courses plus four estimated extensions, tensions adjusted to
/// A4 = 440 Hz first-partial equal temperament.
pub const SCALE_CSV: &str = include_str!("../../../apps/instrument-lab/engine-piano/data/model-d-scale-et.csv");

/// Declared reductions of the live model. Every field is reported by `info`.
#[derive(Clone, Debug)]
pub struct Config {
    /// Audio rate and mechanical rate (one mechanical step per sample).
    pub sample_rate: u32,
    /// Complete FE soundboard modal slice (0, band] Hz is retained.
    pub board_band_hz: f64,
    /// String partials above this frequency are not retained.
    pub partial_band_hz: f64,
    /// Table ceiling of partials per string segment.
    pub max_partials: usize,
    /// Dynamic string modes granted to one sounding key (all unison strings
    /// and duplex segments together).
    pub course_mode_budget: usize,
    /// Sounding keys simulated at once. Beyond it the quietest is retired.
    pub max_courses: usize,
    /// Dynamic string modes simulated at once (the CPU budget). Beyond it the
    /// quietest key is retired; the event is counted.
    pub max_dynamic_modes: usize,
    /// Quadrature points of each admitted viscous damper pad.
    pub damper_points: usize,
    /// The reference's complete `frankensim-piano-dampers-v1` specification:
    /// one physical `pad` or explicit `free` row for every course. Both active
    /// and silent strings use it. `None` selects the shared owner's estimates.
    pub damper_specification: Option<String>,
    /// Opt-in guided returns. The sustain input is then the fractional
    /// travel of the lifting rail after lost motion. None keeps the original
    /// instantaneous pads and their normalized unloading control.
    pub damper_guide: Option<Guide>,
    /// Simulate the duplex (aliquot) segments of sounding keys.
    pub duplex: bool,
    /// Keep every non-sounding string attached quasi-statically.
    pub static_attachment: bool,
    /// Rayleigh half-space receiver position [m] in the board frame.
    pub microphone_m: [f64; 3],
    /// Cold observer optimization: use the same physical FIR through a bounded
    /// FFT partition when travel delay permits it. Rounding can differ. Kept
    /// opt-in until the current material-aware full piano is qualified.
    pub partitioned_receiver: bool,
    /// Copy immutable string coefficients into active traversal order after a
    /// successful basis rebuild. Opt-in while the restored path is qualified.
    pub active_coefficients: bool,
    /// Optional source-gas absorption/dispersion on every original surface
    /// path. None retains the lossless reference observer; prepared browser
    /// atmospheres select the shared classical transport law explicitly.
    pub atmospheric_propagation: Option<GasPropagation>,
    /// Fixed pressure full scale of the float output [Pa].
    pub full_scale_pa: f64,
    /// A sounding, undamped key returns to the static image below this
    /// relative string energy [J].
    pub retire_ringing_j: f64,
    /// Same threshold for a key whose dampers are engaged [J].
    pub retire_damped_j: f64,
    /// Intrinsic string loss law. `false` is the reference's default: an
    /// estimated common rate plus an authored viscoelastic bending spectrum.
    /// `true` is RT-0425's published per-key R_u and eta_u (the reference's
    /// `--rt0425-string-damping`). Against 52 recordings (FrankenPiano corpus,
    /// fp-realism-v1) the authored law decays the bass's upper partials about
    /// 5x too fast; the published one cuts brightness error 16.4 -> 11.4 dB.
    pub rt0425_string_damping: bool,
    /// Loss factor `1/Q` of the wire's own motion, the same at every
    /// frequency: every partial loses this part of its energy per radian,
    /// beside the gas drag and the bending loss of its material (moving
    /// dislocations, friction at the terminations). `0.0` (default) leaves it
    /// out. An identified number, not a material constant: name its source.
    /// RT-0425's law was fitted to whole notes and already holds it, so the
    /// two are refused together.
    pub string_loss_factor: f64,
    /// Hammer felt stiffness. `false` is the reference preset's default card,
    /// whose legacy conversion divides RT-0425's K_H across the unison (each
    /// string too soft, by the reference's own comment). `true` applies K_H to
    /// each unison string as published (the reference's `--rt0425-hammer-stiffness`);
    /// both keep the estimated crush and Prony relaxation.
    pub rt0425_hammer_stiffness: bool,
    /// Hammer felt loss. `true` replaces the estimated crush and Prony terms with
    /// RT-0425's published R_H rate term (the reference's `--rt0425-hammer-dissipation`).
    /// Requires `rt0425_hammer_stiffness`, as the reference does.
    pub rt0425_hammer_dissipation: bool,
    /// Hammers from the felt pack (`hammer_felt.rs`): Stulov's 88 measured Abel
    /// hammers, each the whole hammer's K u^p + R d(u^p)/dt shared by its unison,
    /// with the hammer mass from the same pack. It takes precedence over the
    /// RT-0425 and legacy felt cards.
    pub felt_pack_hammers: bool,
    /// Whole-face force coupons at stations of the scale. This choice is
    /// exclusive of the RT-0425 and hereditary pack overrides. Each
    /// independent throw starts with a recovered facing.
    pub compression_series: Option<crate::compression::CompressionSeries>,
    /// Optional beam stock for the whole action, in SI. The head
    /// mass still comes from the prepared scale or selected felt pack.
    pub hammer_shank: Option<shank::Geometry>,
    /// Silent strings. Every partial up to this frequency of every string that is not
    /// sounding moves, as a bank of damped modes driven by the bridge (0: the rigid-chord
    /// image alone). Every retained partial participates in the same reciprocal
    /// bridge solve as the sounding strings. Material/gas losses and physical pad
    /// stations act on the same retained state, including their bridge reactions.
    pub silent_bank_hz: f64,
    /// Second transverse polarization, driven only by support motion.
    /// Retain its partials through this band on *every* span. Zero omits it.
    pub lateral_bank_hz: f64,
    /// Tangential / normal viscous resistance of the same pad. A ratio
    /// of one assumes an isotropic pad, zero a freely sliding face.
    pub lateral_drag_ratio: f64,
    /// Geometric string extension: the reference's complete `--string-stretching` file
    /// (`linear`, `stretch` or `waves` per key of the scale; see `crate::stretch`). It acts
    /// on each physical string's retained active/bank union through symmetric exact
    /// extension half-flows. Splitting work stays in `Ledger::coupling_j`; axial
    /// motion survives ownership changes.
    /// `None` keeps the linear strings bit for bit.
    pub string_stretching: Option<String>,
    /// Amplitude gate (`dT / T` tension-shift ratio) for `string_stretching`
    /// segments. When positive (e.g. `1e-6` in the browser engine), quiet and
    /// sympathetic segments below this ratio stay dormant: straight between
    /// their supports, they keep their axial stiffness, inertia and loss and
    /// leave out the geometric strain. They wake when `dT / T >= gate`, without
    /// a jump of the support force, and sleep again below `0.25 * gate`,
    /// transverse kinetic energy included.
    /// Sleep and wake energies are booked in `Ledger::retired_j` / `coupling_j`.
    /// `0.0` (default) disables dormancy.
    pub stretch_dormancy_ratio: f64,
}

/// Constants of a retained bank partial. Its completed-square displacement and
/// absolute modal velocity live in the same q/v tables as sounding strings;
/// changing ownership never replaces or copies that physical state.
#[derive(Clone, Debug)]
struct BankMode {
    k: usize,
    w2: f64,
    beta: f64,
    flow: ModalFlow,
}

/// The bank partials of one string segment, bank[start..end], lowest first. While
/// the segment sounds, the dynamic set owns its first taken of them (handed over
/// with their state); the bank keeps the rest.
#[derive(Clone, Debug)]
struct BankSeg {
    seg: usize,
    start: usize,
    end: usize,
    taken: usize,
    /// Physical stations over the bank's complete retained prefix. If an active
    /// prefix leaves a bank tail, these stations act on both owners together.
    pad: Vec<PadPoint>,
}

/// The untaken bank partials of one course, their cold Schur weights and
/// allocation-free scratch for the same pre/finish/post flows as active strings.
#[derive(Clone, Debug)]
struct BankCourse {
    ci: usize,
    /// Row of the reciprocal support map. Only primary rows (port == ci)
    /// can hand their coordinates over to a directly driven voice.
    port: usize,
    segs: Vec<BankSeg>,
    gl_norm2: f64,
    hsd: Vec<f64>,
    modes: usize,
    w_schur: f64,
    loss_w: f64,
    sum_c4: f64,
    endpoint_drag: f64,
    b0: f64,
    bm: f64,
    src: f64,
}

impl Config {
    pub fn live(sample_rate: u32) -> Self {
        Self {
            sample_rate,
            board_band_hz: 800.0,
            partial_band_hz: 0.45 * f64::from(sample_rate),
            max_partials: 256,
            course_mode_budget: 200,
            max_courses: 24,
            max_dynamic_modes: 2400,
            damper_points: 4,
            damper_specification: None,
            damper_guide: None,
            duplex: true,
            static_attachment: true,
            microphone_m: [0.675, 1.0, 1.0],
            partitioned_receiver: false,
            active_coefficients: false,
            atmospheric_propagation: None,
            full_scale_pa: 10.0,
            retire_ringing_j: 1.0e-10,
            retire_damped_j: 1.0e-8,
            rt0425_string_damping: false,
            string_loss_factor: 0.0,
            rt0425_hammer_stiffness: false,
            rt0425_hammer_dissipation: false,
            felt_pack_hammers: false,
            compression_series: None,
            hammer_shank: None,
            silent_bank_hz: 0.0,
            lateral_bank_hz: 0.0,
            lateral_drag_ratio: 1.0,
            string_stretching: None,
            stretch_dormancy_ratio: 0.0,
        }
    }
}

/// The instrument description: real scale, real board, real surface.
pub struct Description {
    pub courses: Vec<Course>,
    pub board: Vec<BoardMode>,
    /// Geometry-derived axial termination rows in the SAME bare-board basis,
    /// keyed by MIDI note. A missing row means the geometry is unavailable;
    /// an explicitly present zero row means there is no axial bridge motion.
    pub bridge_axial_rows: std::collections::BTreeMap<u8, Vec<f64>>,
    /// Projection along axis cross strike direction in that same basis.
    pub bridge_lateral_rows: std::collections::BTreeMap<u8, Vec<f64>>,
    /// Full viscous matrix [1/s] in the board coordinates (row-major), when the
    /// board is a bridge-informed reduction; `None` = per-mode damping ratios.
    pub damping: Option<Vec<f64>>,
    pub surface: Vec<board_geometry::SurfaceSample>,
    pub board_provenance: String,
    pub board_mass_kg: f64,
    pub board_area_m2: f64,
    /// Leading coordinates that are exact FE eigenmodes (all of them for an
    /// unreduced board; the protected prefix of a bridge-informed reduction).
    pub exact_low_modes: usize,
}

/// The soundboard shipped with the live engine, generated NATIVELY by
/// `examples/gen_board.rs` with `steinway_d::build_resolved_with_total_loss(16, 0.03, ...)`
/// and `board_geometry::prepare_reduced_with_ports` (`pod,32,16,16,8000` on the
/// certified (0, 2400] Hz FE slice): 16 exact low modes plus the 16 leading POD
/// directions of every key's transverse and longitudinal bridge responses up to
/// 8 kHz, per-key geometry-derived axial termination rows (`FSLPBRD2`), and the
/// full projected total-damping matrix `C = V^T diag(c_mat + c_rad + c_support) V`
/// (wood-loss packs + two-sided baffled Rayleigh radiation in the humid air record +
/// stated-unknown rim/support lower bound, `frankensim-gi0p1`, zero authored `0.015`).
/// Surface mode shapes are stored in single precision. Solving that 2400 Hz slice
/// inside the browser would take far too long at start-up; nothing else about the
/// board is precomputed.
pub const BOARD_BIN: &[u8] = include_bytes!("../../../apps/instrument-lab/engine-piano/data/model-d-board-2400-r32.bin");
const BOARD_MAGIC: &[u8; 8] = b"FSLPBRD1";
const BOARD_AXIAL_MAGIC: &[u8; 8] = b"FSLPBRD2";
const BOARD_FRAME_MAGIC: &[u8; 8] = b"FSLPBRD3";

struct Reader<'a> {
    bytes: &'a [u8],
    at: usize,
}
impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        let end = self.at.checked_add(n).filter(|e| *e <= self.bytes.len()).ok_or("board data is truncated")?;
        let slice = &self.bytes[self.at..end];
        self.at = end;
        Ok(slice)
    }
    fn u32(&mut self) -> Result<usize, String> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as usize)
    }
    fn f64(&mut self) -> Result<f64, String> {
        let b = self.take(8)?;
        let value = f64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]);
        if value.is_finite() { Ok(value) } else { Err("board data contains a nonfinite value".into()) }
    }
    fn f32(&mut self) -> Result<f64, String> {
        let b = self.take(4)?;
        let value = f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
        if value.is_finite() { Ok(f64::from(value)) } else { Err("board data contains a nonfinite value".into()) }
    }
    fn text(&mut self) -> Result<String, String> {
        let n = self.u32()?;
        String::from_utf8(self.take(n)?.to_vec()).map_err(|_| "board provenance is not UTF-8".into())
    }
}

impl Description {
    /// The embedded scale and the embedded 32-coordinate board.
    pub fn embedded() -> Result<Self, String> {
        let courses = geometry::read_scale(SCALE_CSV)?;
        if courses.len() != 88 {
            return Err("embedded Model D scale must contain 88 courses".into());
        }
        Self::from_board_bytes(courses, BOARD_BIN)
    }

    /// The embedded scale on a board file written by `board_bytes` (a larger
    /// bridge-informed reduction shipped beside the engine and fetched).
    pub fn from_board(bytes: &[u8]) -> Result<Self, String> {
        let courses = geometry::read_scale(SCALE_CSV)?;
        if courses.len() != 88 {
            return Err("embedded Model D scale must contain 88 courses".into());
        }
        Self::from_board_bytes(courses, bytes)
    }

    /// Serialize the board of this description (`examples/gen_board.rs`).
    /// Layout (little-endian): magic, r, keys, surface points, exact low
    /// modes, mass, area, provenance; per coordinate frequency, damping ratio,
    /// volume; bridge rows [key][coordinate] for MIDI 21..108; damping matrix
    /// (zeros when the board is unreduced); per surface point x, y, area (f64)
    /// then its r mode shapes (f32). Version 2 appends the number of axial
    /// termination rows, then each MIDI key (u32) and its r coefficients (f64).
    /// Version 3 follows the axial table with its lateral counterpart.
    /// Earlier boards keep their bytes and cannot admit lateral motion.
    pub fn board_bytes(&self) -> Vec<u8> {
        let r = self.board.len();
        let mut out = Vec::new();
        let magic = if !self.bridge_lateral_rows.is_empty() { BOARD_FRAME_MAGIC }
            else if !self.bridge_axial_rows.is_empty() { BOARD_AXIAL_MAGIC } else { BOARD_MAGIC };
        out.extend_from_slice(magic);
        for value in [r, 88, self.surface.len(), self.exact_low_modes, usize::from(self.damping.is_some())] {
            out.extend_from_slice(&(value as u32).to_le_bytes());
        }
        out.extend_from_slice(&self.board_mass_kg.to_le_bytes());
        out.extend_from_slice(&self.board_area_m2.to_le_bytes());
        out.extend_from_slice(&(self.board_provenance.len() as u32).to_le_bytes());
        out.extend_from_slice(self.board_provenance.as_bytes());
        for b in &self.board {
            for value in [b.frequency_hz, b.damping_ratio, b.volume] {
                out.extend_from_slice(&value.to_le_bytes());
            }
        }
        for key in 0..88 {
            for b in &self.board {
                out.extend_from_slice(&b.bridge[key].to_le_bytes());
            }
        }
        if let Some(c) = &self.damping {
            for value in c {
                out.extend_from_slice(&value.to_le_bytes());
            }
        }
        for p in &self.surface {
            for value in [p.position_m[0], p.position_m[1], p.area_m2] {
                out.extend_from_slice(&value.to_le_bytes());
            }
            for value in &p.mode_shape {
                out.extend_from_slice(&(*value as f32).to_le_bytes());
            }
        }
        for rows in [&self.bridge_axial_rows, &self.bridge_lateral_rows] {
            if rows.is_empty() && magic != BOARD_FRAME_MAGIC { continue; }
            out.extend_from_slice(&(rows.len() as u32).to_le_bytes());
            for (&key, row) in rows {
                out.extend_from_slice(&u32::from(key).to_le_bytes());
                for value in row {
                    out.extend_from_slice(&value.to_le_bytes());
                }
            }
        }
        out
    }

    /// Read a board written by `board_bytes`. Strict: no value is repaired.
    pub fn from_board_bytes(courses: Vec<Course>, bytes: &[u8]) -> Result<Self, String> {
        Self::decode_board(courses, bytes, 128)
    }

    /// The native concert renderer can compare a reduced support against a
    /// full finite-element slice. Keep that larger allocation out of every
    /// streaming, embedded and browser admission path.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn from_offline_board(courses: Vec<Course>, bytes: &[u8]) -> Result<Self, String> {
        Self::decode_board(courses, bytes, OFFLINE_BOARD_MODES)
    }

    fn decode_board(courses: Vec<Course>, bytes: &[u8], limit: usize) -> Result<Self, String> {
        let mut input = Reader { bytes, at: 0 };
        let magic = input.take(8)?;
        if magic != BOARD_MAGIC && magic != BOARD_AXIAL_MAGIC && magic != BOARD_FRAME_MAGIC {
            return Err("not a live-piano board file".into());
        }
        let (r, keys, points, exact, has_damping) = (input.u32()?, input.u32()?, input.u32()?, input.u32()?, input.u32()?);
        if !(1..=limit).contains(&r) || keys != 88 || points == 0 || points > 120_000
            || points * r > 32 * 1024 * 1024 || exact > r || has_damping > 1
        {
            return Err("board file header is out of range".into());
        }
        let (mass, area) = (input.f64()?, input.f64()?);
        let provenance = input.text()?;
        let mut board = Vec::with_capacity(r);
        for _ in 0..r {
            let (frequency_hz, damping_ratio, volume) = (input.f64()?, input.f64()?, input.f64()?);
            board.push(BoardMode { frequency_hz, damping_ratio, bridge: [0.0; 88], volume });
        }
        for key in 0..88 {
            for b in board.iter_mut() {
                b.bridge[key] = input.f64()?;
            }
        }
        let damping = if has_damping == 1 {
            let mut c = Vec::with_capacity(r * r);
            for _ in 0..r * r {
                c.push(input.f64()?);
            }
            Some(c)
        } else {
            None
        };
        let mut surface = Vec::with_capacity(points);
        for _ in 0..points {
            let (x, y, area_m2) = (input.f64()?, input.f64()?, input.f64()?);
            let mut mode_shape = Vec::with_capacity(r);
            for _ in 0..r {
                mode_shape.push(input.f32()?);
            }
            surface.push(board_geometry::SurfaceSample { position_m: [x, y, 0.0], area_m2, mode_shape });
        }
        let mut bridge_axial_rows = std::collections::BTreeMap::new();
        let mut bridge_lateral_rows = std::collections::BTreeMap::new();
        for (lateral, rows) in [(false, &mut bridge_axial_rows), (true, &mut bridge_lateral_rows)] {
            if magic == BOARD_MAGIC || (lateral && magic != BOARD_FRAME_MAGIC) { break; }
            let count = input.u32()?;
            if count > 88 || (count == 0 && (lateral || magic == BOARD_AXIAL_MAGIC)) {
                return Err("board port row count is out of range".into());
            }
            for _ in 0..count {
                let key = input.u32()?;
                if !(21..=108).contains(&key) {
                    return Err("board port row MIDI key is out of range".into());
                }
                let mut row = Vec::with_capacity(r);
                for _ in 0..r {
                    row.push(input.f64()?);
                }
                if rows.insert(key as u8, row).is_some() {
                    return Err("board contains duplicate port rows".into());
                }
            }
        }
        if input.at != bytes.len() {
            return Err("board file has trailing bytes".into());
        }
        Ok(Self { courses, board, bridge_axial_rows, bridge_lateral_rows, damping, surface, board_provenance: provenance, board_mass_kg: mass, board_area_m2: area, exact_low_modes: exact })
    }

    /// Keep only the first `count` coordinates. Legal only inside the exact
    /// low-mode prefix: the result is then the complete FE slice below the
    /// next mode, with the per-mode damping of those exact modes.
    pub fn truncated(mut self, count: usize) -> Result<Self, String> {
        let r = self.board.len();
        if count == 0 || count > self.exact_low_modes {
            return Err(format!("only the {} exact low modes may be kept on their own", self.exact_low_modes));
        }
        self.board.truncate(count);
        for row in self.bridge_axial_rows.values_mut().chain(self.bridge_lateral_rows.values_mut()) {
            row.truncate(count);
        }
        for p in &mut self.surface {
            p.mode_shape.truncate(count);
        }
        if let Some(c) = self.damping.take() {
            let mut kept = Vec::with_capacity(count * count);
            for i in 0..count {
                kept.extend_from_slice(&c[i * r..i * r + count]);
            }
            self.damping = Some(kept);
        }
        self.exact_low_modes = count;
        self.board_provenance.push_str(&format!("; truncated to its {count} exact low modes"));
        Ok(self)
    }

    /// The default Model D soundboard for the live engine: its dumped 88-key
    /// scale and the Model D board assembled with data-derived total loss
    /// (`material + radiation + support`, `frankensim-gi0p1`, no authored 0.015).
    pub fn model_d(board_band_hz: f64) -> Result<Self, String> {
        let courses = geometry::read_scale(SCALE_CSV)?;
        if courses.len() != 88 {
            return Err("embedded Model D scale must contain 88 courses".into());
        }
        Self::with_courses(courses, board_band_hz)
    }
    /// The default total-loss Model D board with an explicit (possibly sparse) scale.
    pub fn with_courses(courses: Vec<Course>, board_band_hz: f64) -> Result<Self, String> {
        let preset = Self::default_total_loss_preset(8)?;
        Self::with_courses_on(&preset, courses, board_band_hz)
    }
    /// Any supplied board preset with an explicit (possibly sparse) scale.
    pub fn with_courses_on(
        preset: &steinway_d::Preset,
        courses: Vec<Course>,
        board_band_hz: f64,
    ) -> Result<Self, String> {
        let keys: Vec<u8> = courses.iter().map(|c| c.midi).collect();
        let geometry = board_geometry::BoardGeometry::read(&preset.geometry)?;
        let prepared = geometry.prepare_with_motion(&keys, board_band_hz)?;
        let bridge_axial_rows = Self::axial_rows(&geometry, &prepared, &keys)?;
        let bridge_lateral_rows = Self::lateral_rows(&geometry, &prepared, &keys)?;
        Ok(Self {
            courses,
            board: prepared.modes,
            bridge_axial_rows,
            bridge_lateral_rows,
            damping: prepared.physical_damping,
            surface: prepared.surface,
            board_provenance: prepared.provenance,
            board_mass_kg: prepared.mass_kg,
            board_area_m2: prepared.area_m2,
            exact_low_modes: usize::MAX,
        }.with_exact_count())
    }
    fn default_total_loss_preset(divisions: usize) -> Result<steinway_d::Preset, String> {
        let materials = steinway_d::reference_materials()?;
        let policy = steinway_d::TotalLossPolicy::model_d_reference();
        steinway_d::build_with_total_loss(divisions, true, &materials, &policy)
    }
    fn with_exact_count(mut self) -> Self {
        self.exact_low_modes = self.exact_low_modes.min(self.board.len());
        self
    }
    fn axial_rows(geometry: &board_geometry::BoardGeometry,
        prepared: &board_geometry::PreparedBoard, keys: &[u8])
        -> Result<std::collections::BTreeMap<u8, Vec<f64>>, String> {
        let motion = prepared.motion.as_ref().ok_or("axial bridge rows require the retained board motion")?;
        geometry.bridge_attachments(keys)?.into_iter()
            .map(|attachment| Ok((attachment.midi, attachment.axial_row(motion)?))).collect()
    }
    fn lateral_rows(geometry: &board_geometry::BoardGeometry,
        prepared: &board_geometry::PreparedBoard, keys: &[u8])
        -> Result<std::collections::BTreeMap<u8, Vec<f64>>, String> {
        let motion = prepared.motion.as_ref().ok_or("lateral bridge rows require retained motion")?;
        geometry.bridge_attachments(keys)?.into_iter().map(|a| {
            let side = [a.axis_out[1], -a.axis_out[0], 0.0];
            let (row, _) = motion.project_at(a.triangle, a.weights, a.arm_m, side)?;
            Ok((a.midi, row))
        }).collect()
    }
    /// The same total-loss Model D board through the reference's explicit
    /// bridge-informed reduction (`--board-reduction max,keep_low,Hz,...` or
    /// `pod,max,keep_low,count,top_hz`): a certified FE slice below
    /// `source_band_hz` is projected onto `max` coordinates with its full
    /// total-damping matrix (material + radiation + support).
    pub fn with_reduction(courses: Vec<Course>, source_band_hz: f64, spec: &str) -> Result<Self, String> {
        let preset = Self::default_total_loss_preset(8)?;
        Self::with_axial_reduction_on(&preset, courses, source_band_hz, spec)
    }
    /// `with_reduction` of a given board, e.g. `steinway_d::build_resolved_with_total_loss(16, 0.03, ...)`.
    pub fn with_reduction_on(preset: &steinway_d::Preset, courses: Vec<Course>, source_band_hz: f64, spec: &str) -> Result<Self, String> {
        Self::prepare_reduction_on(preset, courses, source_band_hz, spec, false, 0).map(|(desc, _)| desc)
    }
    /// Prepare the same reduced board with geometric axial termination rows.
    /// The attachment's complete force frame participates in the source-mode
    /// snapshots before reduction, so axial-only motion can be retained.
    /// Unlike the linear constructor, this requires every requested key to
    /// have a resolvable bridge attachment in the supplied geometry.
    pub fn with_axial_reduction_on(preset: &steinway_d::Preset, courses: Vec<Course>, source_band_hz: f64, spec: &str) -> Result<Self, String> {
        Self::prepare_reduction_on(preset, courses, source_band_hz, spec, true, 0).map(|(desc, _)| desc)
    }
    /// `with_axial_reduction_on`, also returning the loss receipt of a
    /// `damping,material` or `damping,total` board from the same single solve.
    pub fn with_axial_reduction_on_and_receipt(
        preset: &steinway_d::Preset,
        courses: Vec<Course>,
        source_band_hz: f64,
        spec: &str,
    ) -> Result<(Self, Option<board_geometry::loss::MaterialLossReceipt>), String> {
        Self::prepare_reduction_on(preset, courses, source_band_hz, spec, true, 0)
    }
    /// Select acoustic subdivision for both the radiation resistance and
    /// the receiver on the same mesh. The mechanical FE slice is unchanged.
    pub fn prepare_reduction_on(preset: &steinway_d::Preset, courses: Vec<Course>, source_band_hz: f64,
        spec: &str, retain_axial: bool, acoustic_levels: impl Into<board_geometry::AcousticRefinement>) -> Result<(Self, Option<board_geometry::loss::MaterialLossReceipt>), String> {
        let options = board_geometry::ritz::RitzOptions::parse(spec)?;
        let keys: Vec<u8> = courses.iter().map(|c| c.midi).collect();
        let geometry = board_geometry::BoardGeometry::read(&preset.geometry)?
            .with_acoustic_refinement(acoustic_levels)?;
        let frames = if retain_axial {
            use crate::refmods::board_geometry::motion::{SourceBridgeFrame, SourceBridgePort};
            Some(geometry.bridge_attachments(&keys)?.into_iter().map(|attachment| {
                // BoardGeometry is flat: the original bridge force is vertical.
                // Its own attachment supplies the arm and signed horizontal
                // string axis; the other transverse direction is axis cross z.
                let primary = SourceBridgePort { triangle: attachment.triangle,
                    weights: attachment.weights, arm_m: attachment.arm_m,
                    direction: [0.0, 0.0, 1.0] };
                SourceBridgeFrame { midi: attachment.midi, primary,
                    secondary: SourceBridgePort {
                        direction: [attachment.axis_out[1], -attachment.axis_out[0], 0.0], ..primary },
                    axial: Some(SourceBridgePort { direction: attachment.axis_out, ..primary }) }
            }).collect::<Vec<_>>())
        } else { None };
        let (prepared, receipt) = geometry.prepare_reduced_with_ports_and_loss_receipt(
            &keys,
            source_band_hz,
            retain_axial,
            false,
            false,
            false,
            &options,
            frames.as_deref(),
        )?;
        let bridge_axial_rows = if retain_axial { Self::axial_rows(&geometry, &prepared, &keys)? }
            else { Default::default() };
        let bridge_lateral_rows = if retain_axial { Self::lateral_rows(&geometry, &prepared, &keys)? }
            else { Default::default() };
        if prepared.physical_damping.is_none() {
            return Err("reduced soundboard requires its full projected damping".into());
        }
        let exact = prepared.reduction.as_ref().map_or(0, |report| report.protected_low_modes);
        // build_resolved states its mesh in a leading comment; the unrefined preset has none.
        let mesh = preset.geometry.lines().find_map(|l| l.strip_prefix("# mechanical mesh: "))
            .and_then(|m| m.split(';').next()).map_or(String::new(), |m| format!("; {m}"));
        Ok((
            Self {
                exact_low_modes: exact,
                courses,
                board: prepared.modes,
                bridge_axial_rows,
                bridge_lateral_rows,
                damping: prepared.physical_damping,
                surface: prepared.surface,
                board_provenance: format!("{}{mesh}; bridge-informed reduction {spec} of the (0,{source_band_hz}] Hz FE slice", prepared.provenance),
                board_mass_kg: prepared.mass_kg,
                board_area_m2: prepared.area_m2,
            },
            receipt,
        ))
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct Zoh {
    qq: f64,
    qv: f64,
    vq: f64,
    vv: f64,
    bq: f64,
    bv: f64,
}

/// Cold lowering of fs-couple's public exact-ZOH oscillator to a linear map,
/// exactly as the reference bank does (`linear.rs::transition_chunk`).
fn zoh_probe(rate: u32, omega: &[f64]) -> Result<Vec<Zoh>, String> {
    let mut out = Vec::with_capacity(omega.len());
    for chunk in omega.chunks(4096) {
        let modes: Vec<ModalAcousticMode> = chunk
            .iter()
            .map(|&w| ModalAcousticMode {
                angular_frequency_rad_s: w,
                damping_ratio: 0.0,
                pressure_per_modal_velocity: C64::new(0.0, 0.0),
            })
            .collect();
        let model = ModalAcousticTimeModel::try_new(rate, modes, ModalAcousticTimeBudget::audible_reference())
            .map_err(|e| e.to_string())?;
        for i in 0..chunk.len() {
            let (qq, qv, vq, vv, bq, bv) = model.probe_linear_map(i);
            if !bq.is_finite() || bq <= 0.0 {
                return Err("nonpositive ZOH displacement compliance".into());
            }
            out.push(Zoh { qq, qv, vq, vv, bq, bv });
        }
    }
    Ok(out)
}

fn identity(n: usize) -> Vec<f64> {
    let mut a = vec![0.0; n * n];
    for i in 0..n {
        a[i * n + i] = 1.0;
    }
    a
}

/// Four-lane dot product: lanes `s[0..4]` accumulate the whole 4-blocks, are
/// combined as `(s0 + s1) + (s2 + s3)`, then the tails (`len % 4`) are added in
/// order. Both loop shapes below produce the same blocks, tails and operation
/// order, so the sum is bit-identical on every target; the shape is per target
/// because LLVM vectorizes them differently (measured, optimisation pass 1):
/// - wasm32: `as_chunks` + a single-exit zip (~5% less CPU for the whole engine
///   in V8 than the two-exit loop, pass 1), lanes 0/1 and 2/3 as two explicit
///   f64x2 sums (pass 28; LLVM's own vectorization paired 0/2 and 1/3 and paid
///   shuffles for it).
/// - elsewhere: the two-exit `(&mut ca).zip(&mut cb)` loop. Do NOT "fix" it to a
///   single-exit (trusted-random-access) loop: AArch64's loop vectorizer then
///   applies an ordered FP reduction (lane extracts, serial scalar adds, spills),
///   measured 1.5-1.65x slower per dot on Apple silicon. The `split_at_checked`
///   frame a profiler attributes to this loop is sampling skid from the four
///   add-latency chains, which bound the loop (the sum order fixes them).
#[cfg(target_arch = "wasm32")]
#[inline]
fn dot(a: &[f64], b: &[f64]) -> f64 {
    use core::arch::wasm32::{f64x2, f64x2_add, f64x2_extract_lane, f64x2_mul, f64x2_splat};
    let (ca, ra) = a.as_chunks::<4>();
    let (cb, rb) = b.as_chunks::<4>();
    let (mut lo, mut hi) = (f64x2_splat(0.0), f64x2_splat(0.0));
    for (x, y) in ca.iter().zip(cb) {
        lo = f64x2_add(lo, f64x2_mul(f64x2(x[0], x[1]), f64x2(y[0], y[1])));
        hi = f64x2_add(hi, f64x2_mul(f64x2(x[2], x[3]), f64x2(y[2], y[3])));
    }
    let mut t = (f64x2_extract_lane::<0>(lo) + f64x2_extract_lane::<1>(lo))
        + (f64x2_extract_lane::<0>(hi) + f64x2_extract_lane::<1>(hi));
    for (x, y) in ra.iter().zip(rb) {
        t += x * y;
    }
    t
}

/// See the wasm32 `dot` above: same sum, two-exit loop shape for native targets.
///
/// `inline(always)`, not `inline` (optimisation pass 6): with plain `inline`
/// LLVM simplifies `dot` on its own first and inlines it afterwards. At call
/// sites where both slices provably have the same length (`matvec` rows
/// against `x`, `gl . mid`, `cross . v` over one segment) it then folds the
/// two exits into one, and the loop vectorizer emits the slow ordered
/// reduction anyway (ld4.2d, lane extracts, serial scalar adds). Inlined
/// before simplification, the loop keeps the two-exit fadd.2d/fmul.2d form.
/// Same operations in the same order, so the sums are bit-identical.
#[cfg(not(target_arch = "wasm32"))]
#[inline(always)]
fn dot(a: &[f64], b: &[f64]) -> f64 {
    let mut s = [0.0_f64; 4];
    let (ca, ra) = a.as_chunks::<4>();
    let (cb, rb) = b.as_chunks::<4>();
    for (x, y) in ca.iter().zip(cb) {
        s[0] += x[0] * y[0];
        s[1] += x[1] * y[1];
        s[2] += x[2] * y[2];
        s[3] += x[3] * y[3];
    }
    let mut t = (s[0] + s[1]) + (s[2] + s[3]);
    for (x, y) in ra.iter().zip(rb) {
        t += x * y;
    }
    t
}

/// Pad shapes of one segment packed for the fused damper passes (1 to 4
/// pads; otherwise empty and `damp` runs the sequential flows): for each
/// 4-mode block `c`, `g_0[4c..4c+4], ..., g_{np-1}[4c..4c+4]`, then each
/// pad's tail modes (`n % 4`) pad-major. Also the Gram matrix `g_t . g_j`.
fn pack_pads(pad: &[PadPoint], n: usize) -> (Vec<f64>, Vec<f64>) {
    let np = pad.len();
    if !(1..=4).contains(&np) {
        return (Vec::new(), Vec::new());
    }
    let blocks = n / 4;
    let mut pack = Vec::with_capacity(n * np);
    for c in 0..blocks {
        for p in pad {
            pack.extend_from_slice(&p.shape[4 * c..4 * c + 4]);
        }
    }
    for p in pad {
        pack.extend_from_slice(&p.shape[4 * blocks..n]);
    }
    let mut gram = vec![0.0; np * np];
    for t in 0..np {
        for j in 0..np {
            gram[t * np + j] = dot(&pad[t].shape, &pad[j].shape);
        }
    }
    (pack, gram)
}

/// `[g_t . v; N]` for the `N` packed pad shapes in ONE pass over `v`; each
/// sum has `dot`'s four-lane order. Loop shape per target as in `dot`.
#[cfg(target_arch = "wasm32")]
#[inline]
fn pad_dots<const N: usize>(pack: &[f64], v: &[f64]) -> [f64; N] {
    use core::arch::wasm32::{f64x2, f64x2_add, f64x2_extract_lane, f64x2_mul, f64x2_splat};
    // Explicit f64x2 lanes 0/1 and 2/3 per pad (pass 28), the same sums.
    let mut lo = [f64x2_splat(0.0); N];
    let mut hi = [f64x2_splat(0.0); N];
    let (cv, rv) = v.as_chunks::<4>();
    let (cg, _) = pack.as_chunks::<4>();
    for (x, g) in cv.iter().zip(cg.as_chunks::<N>().0) {
        let xl = f64x2(x[0], x[1]);
        let xh = f64x2(x[2], x[3]);
        for t in 0..N {
            lo[t] = f64x2_add(lo[t], f64x2_mul(f64x2(g[t][0], g[t][1]), xl));
            hi[t] = f64x2_add(hi[t], f64x2_mul(f64x2(g[t][2], g[t][3]), xh));
        }
    }
    let mut s = [[0.0_f64; 4]; N];
    for t in 0..N {
        s[t] = [f64x2_extract_lane::<0>(lo[t]), f64x2_extract_lane::<1>(lo[t]),
            f64x2_extract_lane::<0>(hi[t]), f64x2_extract_lane::<1>(hi[t])];
    }
    pad_dots_finish(&s, &pack[cv.len() * 4 * N..], rv)
}

#[cfg(not(target_arch = "wasm32"))]
#[inline]
fn pad_dots<const N: usize>(pack: &[f64], v: &[f64]) -> [f64; N] {
    let mut s = [[0.0_f64; 4]; N];
    let (cv, rv) = v.as_chunks::<4>();
    let (cg, _) = pack.as_chunks::<4>();
    for (x, g) in cv.iter().zip(cg.as_chunks::<N>().0) {
        for t in 0..N {
            s[t][0] += g[t][0] * x[0];
            s[t][1] += g[t][1] * x[1];
            s[t][2] += g[t][2] * x[2];
            s[t][3] += g[t][3] * x[3];
        }
    }
    pad_dots_finish(&s, &pack[cv.len() * 4 * N..], rv)
}

#[inline]
fn pad_dots_finish<const N: usize>(s: &[[f64; 4]; N], tail: &[f64], rv: &[f64]) -> [f64; N] {
    let rem = rv.len();
    let mut d = [0.0; N];
    for t in 0..N {
        let mut acc = (s[t][0] + s[t][1]) + (s[t][2] + s[t][3]);
        for (g, x) in tail[t * rem..(t + 1) * rem].iter().zip(rv) {
            acc += g * x;
        }
        d[t] = acc;
    }
    d
}

/// `v += sum_t g_t * c[t]` for the `N` packed pad shapes in ONE pass (each
/// element adds the pads in pack order).
#[inline]
fn pad_axpy<const N: usize>(pack: &[f64], v: &mut [f64], c: &[f64; N]) {
    let (head, rv) = v.as_chunks_mut::<4>();
    let body = head.len() * 4;
    let (cg, _) = pack.as_chunks::<4>();
    for (x, g) in head.iter_mut().zip(cg.as_chunks::<N>().0) {
        for t in 0..N {
            x[0] += g[t][0] * c[t];
            x[1] += g[t][1] * c[t];
            x[2] += g[t][2] * c[t];
            x[3] += g[t][3] * c[t];
        }
    }
    let rem = rv.len();
    let tail = &pack[body * N..];
    for t in 0..N {
        for (x, g) in rv.iter_mut().zip(&tail[t * rem..(t + 1) * rem]) {
            *x += g * c[t];
        }
    }
}

/// The `N` sequential exact rank-one pad flows of one segment (`damp`), fused:
/// with `v0` the entry velocities, pad `t` (in processing order) sees
/// `g_t . v = g_t . v0 + sum_{j before t} (g_t . g_j) c_j` and the bridge
/// speed `beta = gl . bvel`, which each flow moves by `|gl|^2 lift_t c_t`.
/// One multi-dot pass, an N x N recurrence, one multi-axpy pass. `beta` and
/// `push` (= sum lift_t c_t, the bridge velocity change still owed to
/// `bvel` along `gl`) carry across the course's segments. Returns the loss.
///
/// The post half (`reverse`) of step n and the pre half of step n+1 are
/// adjacent flows on the same string velocities (between them only the
/// receiver, which reads `bvel`), so the post half's string update is owed
/// instead of applied: `owe = c` and the pad speeds it leaves behind,
/// `dn = d + Gram c` (exact). The next pre half starts from `dn` instead of a
/// multi-dot and applies `owe + c` in its one multi-axpy: one pass of each per
/// sample instead of two. Anything else that needs `v` settles first
/// (`settle_owed`) or reads it through `LivePiano::seg_velocity`.
#[inline]
fn damp_fused<const N: usize>(s: &mut ASeg, v: &mut [f64], gl_norm2: f64, beta: &mut f64, push: &mut f64, reverse: bool) -> f64 {
    let owed = !reverse && s.owed;
    let d: [f64; N] = if owed {
        let mut d = [0.0_f64; N];
        d.copy_from_slice(&s.dn[..N]);
        d
    } else {
        pad_dots::<N>(&s.pad_pack, v)
    };
    let mut c = [0.0_f64; N];
    let mut loss = 0.0;
    let mut moved = false;
    for k in 0..N {
        let t = if reverse { N - 1 - k } else { k };
        let p = &s.pad[t];
        if p.coef == 0.0 {
            continue;
        }
        let row = &s.pad_gram[t * N..t * N + N];
        let mut string_speed = d[t];
        for kk in 0..k {
            let j = if reverse { N - 1 - kk } else { kk };
            string_speed += row[j] * c[j];
        }
        let speed = string_speed + p.lift * *beta;
        let change = p.coef * speed;
        c[t] = change;
        let lc = p.lift * change;
        *beta += gl_norm2 * lc;
        *push += lc;
        loss += -change * speed - 0.5 * change * change * p.norm;
        moved = true;
    }
    if reverse {
        if moved {
            for t in 0..N {
                let row = &s.pad_gram[t * N..t * N + N];
                let mut next = d[t];
                for j in 0..N {
                    next += row[j] * c[j];
                }
                s.dn[t] = next;
                s.owe[t] = c[t];
            }
            s.owed = true;
        }
    } else if owed {
        let mut total = [0.0_f64; N];
        for t in 0..N {
            total[t] = s.owe[t] + c[t];
        }
        pad_axpy::<N>(&s.pad_pack, v, &total);
        s.owed = false;
    } else if moved {
        pad_axpy::<N>(&s.pad_pack, v, &c);
    }
    loss
}

/// Apply a segment's owed post-half damper flow (`damp_fused`) to `v`
/// exactly as the unfused post half would have.
#[inline]
fn settle_owed_n<const N: usize>(s: &ASeg, v: &mut [f64]) {
    let mut c = [0.0_f64; N];
    c.copy_from_slice(&s.owe[..N]);
    pad_axpy::<N>(&s.pad_pack, v, &c);
}

fn settle_owed(s: &ASeg, v: &mut [f64]) {
    match s.pad.len() {
        1 => settle_owed_n::<1>(s, v),
        2 => settle_owed_n::<2>(s, v),
        3 => settle_owed_n::<3>(s, v),
        4 => settle_owed_n::<4>(s, v),
        _ => {}
    }
}

/// `out = row^T * a` for a row-major `r x r` matrix `a`.
fn matvec_into_row(row: &[f64], a: &[f64], r: usize, out: &mut [f64]) {
    debug_assert_eq!(out.len(), r);
    out.fill(0.0);
    crate::dense::weighted_rows(row, a, out);
}

/// Most board coordinates of a native offline solve. The time per sample
/// grows with the square, the set-up at each onset with the cube.
const OFFLINE_BOARD_MODES: usize = 1024;

/// From this many board coordinates on, a full matrix (512 KiB and more) is
/// read from outside a core's near cache at every sample, and half of a
/// symmetric one is worth reading instead. Smaller boards keep `matvec`.
const HALF_STORAGE_FROM: usize = 256;

/// `y = a x` for a symmetric `a`.
fn symmetric_matvec(a: &[f64], x: &[f64], y: &mut [f64]) {
    if x.len() < HALF_STORAGE_FROM {
        matvec(a, x, y);
    } else {
        crate::dense::symmetric_product(a, x, y);
    }
}

/// Single-precision copies of the matrices of a large board whose rounding
/// cannot enter the coupled motion: the part that half a step of board damping
/// takes away (its rounding shifts a damping rate by a ten-millionth, and the
/// energy books take the loss that really happened) and the two changes of
/// basis on the way to the receiver and the recorded velocities. Empty, and
/// not used, below `HALF_STORAGE_FROM` coordinates.
#[derive(Clone, Debug, Default)]
struct Single {
    taken: Vec<f32>,
    phi: Vec<f32>,
    phi_s: Vec<f32>,
    x: Vec<f32>,
    y: Vec<f32>,
}

impl Single {
    fn store(&mut self, r: usize, flow: &[f64], phi: &[f64], phi_s: &[f64]) {
        if r < HALF_STORAGE_FROM {
            return;
        }
        self.taken.clear();
        self.taken.extend(flow.iter().enumerate().map(|(at, v)| {
            (f64::from(u8::from(at / r == at % r)) - v) as f32
        }));
        for (copy, matrix) in [(&mut self.phi, phi), (&mut self.phi_s, phi_s)] {
            copy.clear();
            copy.extend(matrix.iter().map(|v| *v as f32));
        }
    }

    /// The vector in single precision. False without a large board.
    fn load(&mut self, x: &[f64]) -> bool {
        if self.taken.is_empty() {
            return false;
        }
        self.x.clear();
        self.x.extend(x.iter().map(|v| *v as f32));
        true
    }

    /// `out = x - (1 - exp(-C dt/2)) x`. False without a large board.
    fn decay(&mut self, x: &[f64], out: &mut [f64]) -> bool {
        if !self.load(x) {
            return false;
        }
        self.y.resize(x.len(), 0.0);
        crate::dense::symmetric_product_single(&self.taken, &self.x, &mut self.y);
        for ((o, v), d) in out.iter_mut().zip(x).zip(&self.y) {
            *o = v - f64::from(*d);
        }
        true
    }

    /// Rows of static coordinates from rows in the current basis.
    fn observe(&mut self, r: usize, x: &[f64], out: &mut [f64]) -> bool {
        if !self.load(x) {
            return false;
        }
        self.y.resize(x.len(), 0.0);
        crate::dense::product_single(&self.phi, r, &self.x, &mut self.y);
        for (o, v) in out.iter_mut().zip(&self.y) {
            *o = f64::from(*v);
        }
        true
    }

    /// Rows in the original board basis from rows of static coordinates.
    fn display(&mut self, r: usize, x: &[f64], out: &mut [f32]) -> bool {
        if !self.load(x) {
            return false;
        }
        crate::dense::product_single(&self.phi_s, r, &self.x, out);
        true
    }
}

/// What the observers of the board received, one row per step.
#[derive(Clone, Debug, Default)]
pub struct Observed {
    /// Pressure at the receiver and at its partner [Pa].
    pub pressure_pa: Vec<[f64; 2]>,
    /// Board velocity in static coordinates: the receivers' input.
    pub motion: Vec<f64>,
    /// The same velocity in the original board basis (`board_velocities`).
    pub velocity: Vec<f32>,
}

/// Native: `y[i] = dot(row_i, x)` bit for bit, four rows per sweep of `x`
/// (pass 16). Each row takes two groups of four columns per step, one after
/// the other into the same four lane sums: with a single group AArch64's
/// vectorizer de-interleaves the rows and adds in scalar order, twice as slow.
#[cfg(not(target_arch = "wasm32"))]
#[inline]
fn matvec(a: &[f64], x: &[f64], y: &mut [f64]) {
    let r = x.len();
    let n = a.chunks_exact(r).len().min(y.len());
    let quads = n / 4;
    let (pairs, rest) = x.as_chunks::<8>();
    for (block, out) in a[..quads * 4 * r].chunks_exact(4 * r).zip(y.as_chunks_mut::<4>().0) {
        let rows: [&[[f64; 8]]; 4] =
            std::array::from_fn(|q| &block[q * r..(q + 1) * r].as_chunks::<8>().0[..pairs.len()]);
        let mut s = [[0.0_f64; 4]; 4];
        for (i, v) in pairs.iter().enumerate() {
            for (sum, row) in s.iter_mut().zip(&rows) {
                let c = &row[i];
                let mut t = *sum;
                for l in 0..4 {
                    t[l] += c[l] * v[l];
                }
                for l in 0..4 {
                    t[l] += c[4 + l] * v[4 + l];
                }
                *sum = t;
            }
        }
        let (lanes, tail) = rest.as_chunks::<4>();
        for ((sum, row), o) in s.iter_mut().zip(block.chunks_exact(r)).zip(out) {
            let (c, c_tail) = row[8 * pairs.len()..].as_chunks::<4>();
            for (p, v) in c.iter().zip(lanes) {
                for l in 0..4 {
                    sum[l] += p[l] * v[l];
                }
            }
            let mut t = (sum[0] + sum[1]) + (sum[2] + sum[3]);
            for (p, q) in c_tail.iter().zip(tail) {
                t += p * q;
            }
            *o = t;
        }
    }
    for (row, out) in a.chunks_exact(r).zip(y.iter_mut()).skip(quads * 4) {
        *out = dot(row, x);
    }
}

/// wasm32: `y[i] = dot(row_i, x)` bit for bit, four rows per sweep of `x`
/// (optimisation pass 16). Per row the same four lane sums as the wasm32
/// `dot` (lanes 0/1 and 2/3 in two f64x2 accumulators; LLVM's own
/// vectorization of `dot` pairs lanes 0/2 and 1/3 and pays two shuffles per
/// chunk for it), then `(s0 + s1) + (s2 + s3)` and the tail columns in order.
/// Four rows give eight independent add chains and load `x` once per four
/// rows. Leftover rows (`rows % 4`) use `dot`.
#[cfg(target_arch = "wasm32")]
#[inline]
fn matvec(a: &[f64], x: &[f64], y: &mut [f64]) {
    use core::arch::wasm32::{f64x2, f64x2_add, f64x2_extract_lane, f64x2_mul, f64x2_splat, v128};
    let r = x.len();
    let rows = a.chunks_exact(r);
    let n = rows.len().min(y.len());
    let (cx, rx) = x.as_chunks::<4>();
    let body = 4 * cx.len();
    let finish = |lo: v128, hi: v128, row: &[f64]| -> f64 {
        let mut t = (f64x2_extract_lane::<0>(lo) + f64x2_extract_lane::<1>(lo))
            + (f64x2_extract_lane::<0>(hi) + f64x2_extract_lane::<1>(hi));
        for (p, q) in row[body..].iter().zip(rx) {
            t += p * q;
        }
        t
    };
    let quads = n / 4;
    for (block, out) in a[..quads * 4 * r].chunks_exact(4 * r).zip(y.as_chunks_mut::<4>().0) {
        let (r0, rest) = block.split_at(r);
        let (r1, rest) = rest.split_at(r);
        let (r2, r3) = rest.split_at(r);
        let zero = f64x2_splat(0.0);
        let mut acc = [zero; 8];
        let it = cx.iter()
            .zip(r0.as_chunks::<4>().0)
            .zip(r1.as_chunks::<4>().0)
            .zip(r2.as_chunks::<4>().0)
            .zip(r3.as_chunks::<4>().0);
        for ((((v, c0), c1), c2), c3) in it {
            let xl = f64x2(v[0], v[1]);
            let xh = f64x2(v[2], v[3]);
            acc[0] = f64x2_add(acc[0], f64x2_mul(f64x2(c0[0], c0[1]), xl));
            acc[1] = f64x2_add(acc[1], f64x2_mul(f64x2(c0[2], c0[3]), xh));
            acc[2] = f64x2_add(acc[2], f64x2_mul(f64x2(c1[0], c1[1]), xl));
            acc[3] = f64x2_add(acc[3], f64x2_mul(f64x2(c1[2], c1[3]), xh));
            acc[4] = f64x2_add(acc[4], f64x2_mul(f64x2(c2[0], c2[1]), xl));
            acc[5] = f64x2_add(acc[5], f64x2_mul(f64x2(c2[2], c2[3]), xh));
            acc[6] = f64x2_add(acc[6], f64x2_mul(f64x2(c3[0], c3[1]), xl));
            acc[7] = f64x2_add(acc[7], f64x2_mul(f64x2(c3[2], c3[3]), xh));
        }
        out[0] = finish(acc[0], acc[1], r0);
        out[1] = finish(acc[2], acc[3], r1);
        out[2] = finish(acc[4], acc[5], r2);
        out[3] = finish(acc[6], acc[7], r3);
    }
    for (row, out) in a.chunks_exact(r).zip(y.iter_mut()).skip(quads * 4) {
        *out = dot(row, x);
    }
}

/// One string segment of the scale (speaking unison member or its duplex).
#[derive(Clone, Debug)]
struct Seg {
    course: usize,
    member: usize,
    duplex: bool,
    off: usize,
    n_max: usize,
    /// Prefix retained by the silent bank, independent of active voice grants.
    bank_n: usize,
    /// First record of this segment in `Modes::pre`/`fin`/`hit` (wasm32
    /// pair records, see `PreRec`).
    #[cfg(target_arch = "wasm32")]
    pair: usize,
    /// Chord (static) endpoint mass mu*L/3 [kg].
    endpoint_mass: f64,
    /// Chord stiffness T/L [N/m].
    t_over_l: f64,
    /// Installed tension T [N] (this member's detune included).
    tension_n: f64,
    /// Distributed velocity-loss rate 2R [1/s] of this segment's partials.
    mass_rate: f64,
    /// Strain-rate loss time 2 eta_u [s] (RT-0425 law; 0 for the authored one).
    /// With T/L it drags the chord endpoint, as `linear.rs` books it.
    strain_time: f64,
    length_m: f64,
    modal_mass_kg: f64,
    strike_fraction: f64,
}

impl Seg {
    /// The flat support's axial row points out of the driven span. A shift
    /// along that row lengthens this span and shortens its continuation.
    /// The transpose maps the axial force back with the very same sign.
    #[inline]
    fn orient_axial(&self, value: f64) -> f64 {
        if self.duplex { -value } else { value }
    }
}

/// Everything the pre half-flow loop of `step` reads per mode, packed into one
/// 64-byte record (one cache line, one prefetch stream) instead of eight
/// separate arrays. Values are copies of the `Modes` constants of the same
/// name; the ZOH free-motion map `fq = qq*q + qv*v`, `fv = vq*q + vv*v` has no
/// other reader, so it lives only here.
#[derive(Clone, Copy)]
#[repr(C, align(64))]
struct PreFlow {
    c1: f64,
    c2: f64,
    c3: f64,
    qq: f64,
    qv: f64,
    vq: f64,
    vv: f64,
    ha: f64,
}

/// What the finish loop of `step` reads per mode besides the state: the board
/// drive `bqa = bq*a`, `bva = bv*a`, the reaction weight `ha` and the loss
/// cross term `cross`, in one 32-byte record (one stream instead of four).
/// `ha` and `cross` are copies of the `Modes` arrays of the same name (other
/// readers keep those); `bqa`/`bva` live only here.
#[derive(Clone, Copy)]
#[repr(C, align(32))]
struct FinFlow {
    bqa: f64,
    bva: f64,
    ha: f64,
    cross: f64,
}

/// The felt-force drive `bqhs = bq*hs`, `bvhs = bv*hs` the finish loop adds
/// while a segment carries a contact force (16 bytes; read only there).
#[derive(Clone, Copy)]
#[repr(C, align(16))]
struct HitFlow {
    bqhs: f64,
    bvhs: f64,
}

/// Per-mode records in each target's layout (pass 28). wasm32: two adjacent
/// modes of one segment per record, field-major (`PreFlow2` ...), read by the
/// two-lane kernels below. Elsewhere one mode per record, read by the scalar
/// loops (two lanes measured 1-4 % slower natively on Apple silicon).
#[cfg(target_arch = "wasm32")]
type PreRec = PreFlow2;
#[cfg(target_arch = "wasm32")]
type FinRec = FinFlow2;
#[cfg(target_arch = "wasm32")]
type HitRec = HitFlow2;
#[cfg(not(target_arch = "wasm32"))]
type PreRec = PreFlow;
#[cfg(not(target_arch = "wasm32"))]
type FinRec = FinFlow;
#[cfg(not(target_arch = "wasm32"))]
type HitRec = HitFlow;

/// The records of segment `s` (see `PreRec`).
#[cfg(target_arch = "wasm32")]
#[inline(always)]
fn recs(s: &ASeg) -> std::ops::Range<usize> {
    s.pair..s.pair + s.n.div_ceil(2)
}
#[cfg(not(target_arch = "wasm32"))]
#[inline(always)]
fn recs(s: &ASeg) -> std::ops::Range<usize> {
    s.off..s.off + s.n
}

/// Two adjacent modes of one segment, field-major (wasm32, pass 28): lane `l`
/// of every field belongs to mode `off + 2j + l` of the segment, so each
/// field is one `v128.load`. Same values as `PreFlow`; an odd last mode's
/// record holds zeros in lane 1, which no kernel reads.
#[cfg(target_arch = "wasm32")]
#[derive(Clone, Copy, Default)]
#[repr(C, align(16))]
struct PreFlow2 {
    c1: [f64; 2],
    c2: [f64; 2],
    c3: [f64; 2],
    qq: [f64; 2],
    qv: [f64; 2],
    vq: [f64; 2],
    vv: [f64; 2],
    ha: [f64; 2],
}

/// `FinFlow` for two adjacent modes, field-major (as `PreFlow2`).
#[cfg(target_arch = "wasm32")]
#[derive(Clone, Copy, Default)]
#[repr(C, align(16))]
struct FinFlow2 {
    bqa: [f64; 2],
    bva: [f64; 2],
    ha: [f64; 2],
    cross: [f64; 2],
}

/// `HitFlow` for two adjacent modes, field-major.
#[cfg(target_arch = "wasm32")]
#[derive(Clone, Copy, Default)]
#[repr(C, align(16))]
struct HitFlow2 {
    bqhs: [f64; 2],
    bvhs: [f64; 2],
}

/// Regroup per-mode records two modes at a time from each segment's first
/// mode (wasm32); returns the records and each segment's first record.
#[cfg(target_arch = "wasm32")]
fn pair_records(segs: &[Seg], pre: &[PreFlow], fin: &[FinFlow], hit: &[HitFlow]) -> (Vec<PreFlow2>, Vec<FinFlow2>, Vec<HitFlow2>, Vec<usize>) {
    let (mut p2, mut f2, mut h2, mut first) = (Vec::new(), Vec::new(), Vec::new(), Vec::with_capacity(segs.len()));
    for seg in segs {
        first.push(p2.len());
        for j in 0..seg.n_max.div_ceil(2) {
            let (mut p, mut f, mut h) = (PreFlow2::default(), FinFlow2::default(), HitFlow2::default());
            for l in 0..2 {
                if 2 * j + l >= seg.n_max {
                    break;
                }
                let k = seg.off + 2 * j + l;
                let (a, b, c) = (pre[k], fin[k], hit[k]);
                (p.c1[l], p.c2[l], p.c3[l], p.qq[l], p.qv[l], p.vq[l], p.vv[l], p.ha[l]) = (a.c1, a.c2, a.c3, a.qq, a.qv, a.vq, a.vv, a.ha);
                (f.bqa[l], f.bva[l], f.ha[l], f.cross[l]) = (b.bqa, b.bva, b.ha, b.cross);
                (h.bqhs[l], h.bvhs[l]) = (c.bqhs, c.bvhs);
            }
            p2.push(p);
            f2.push(f);
            h2.push(h);
        }
    }
    (p2, f2, h2, first)
}

/// Two f64 lanes as one wasm simd128 `f64x2` (pass 28). Lane-wise
/// `mul`/`add`/`sub` are exactly the scalar operations (wasm has no fused
/// multiply-add here), so each mode's values are bit for bit the scalar ones.
#[cfg(target_arch = "wasm32")]
#[derive(Clone, Copy)]
struct F2(core::arch::wasm32::v128);
#[cfg(target_arch = "wasm32")]
impl F2 {
    #[inline(always)]
    fn ld(a: &[f64; 2]) -> Self { F2(core::arch::wasm32::f64x2(a[0], a[1])) }
    #[inline(always)]
    fn splat(x: f64) -> Self { F2(core::arch::wasm32::f64x2_splat(x)) }
    #[inline(always)]
    fn st(self, a: &mut [f64; 2]) {
        a[0] = core::arch::wasm32::f64x2_extract_lane::<0>(self.0);
        a[1] = core::arch::wasm32::f64x2_extract_lane::<1>(self.0);
    }
    #[inline(always)]
    fn add(self, b: Self) -> Self { F2(core::arch::wasm32::f64x2_add(self.0, b.0)) }
    #[inline(always)]
    fn sub(self, b: Self) -> Self { F2(core::arch::wasm32::f64x2_sub(self.0, b.0)) }
    #[inline(always)]
    fn mul(self, b: Self) -> Self { F2(core::arch::wasm32::f64x2_mul(self.0, b.0)) }
    /// `lane0 + lane1`.
    #[inline(always)]
    fn hsum(self) -> f64 {
        core::arch::wasm32::f64x2_extract_lane::<0>(self.0) + core::arch::wasm32::f64x2_extract_lane::<1>(self.0)
    }
}

/// Pre string-loss half-flow and exact-ZOH free motion of one segment
/// (`step`). Returns `[loss, c3 . v, reaction]`.
///
/// wasm32 (pass 28): two modes per iteration. Per mode exactly the scalar
/// operations; the three sums run in two lanes (even / odd modes of the
/// segment), then `lane0 + lane1`, then an odd last mode. That reassociation
/// is the only change from the scalar loop: rms diff / rms <= 1e-10 on the
/// captured scores with every engine counter identical (wasm, pass 28); run
/// natively, every printed energy term agrees to 9 digits and only the
/// ~3e-13 J round-off residual moves.
#[cfg(target_arch = "wasm32")]
#[inline(always)]
fn pre_seg(q: &[f64], v: &[f64], fq: &mut [f64], fv: &mut [f64], rec: &[PreRec], bm: f64) -> [f64; 3] {
    let n = q.len();
    let (cq, _) = q.as_chunks::<2>();
    let (cv, _) = v.as_chunks::<2>();
    let (cfq, _) = fq.as_chunks_mut::<2>();
    let (cfv, _) = fv.as_chunks_mut::<2>();
    let b = F2::splat(bm);
    let zero = F2::splat(0.0);
    let (mut loss, mut acc3, mut reac) = (zero, zero, zero);
    for ((((q2, v2), fq2), fv2), p) in cq.iter().zip(cv).zip(cfq.iter_mut()).zip(cfv.iter_mut()).zip(rec) {
        let q = F2::ld(q2);
        let old = F2::ld(v2);
        let dv = F2::ld(&p.c1).mul(old).add(F2::ld(&p.c2).mul(b));
        loss = loss.add(old.sub(dv).mul(old.add(dv)));
        acc3 = acc3.add(F2::ld(&p.c3).mul(old));
        let x = F2::ld(&p.qq).mul(q).add(F2::ld(&p.qv).mul(dv));
        x.st(fq2);
        F2::ld(&p.vq).mul(q).add(F2::ld(&p.vv).mul(dv)).st(fv2);
        reac = reac.add(F2::ld(&p.ha).mul(q.add(x)));
    }
    let mut out = [loss.hsum(), acc3.hsum(), reac.hsum()];
    if n % 2 == 1 {
        let k = n - 1;
        let p = &rec[n / 2];
        let (q, old) = (q[k], v[k]);
        let dv = p.c1[0] * old + p.c2[0] * bm;
        out[0] += (old - dv) * (old + dv);
        out[1] += p.c3[0] * old;
        let x = p.qq[0] * q + p.qv[0] * dv;
        fq[k] = x;
        fv[k] = p.vq[0] * q + p.vv[0] * dv;
        out[2] += p.ha[0] * (q + x);
    }
    out
}

/// See the wasm32 `pre_seg`: the scalar loop, one mode at a time.
#[cfg(not(target_arch = "wasm32"))]
#[inline(always)]
fn pre_seg(q: &[f64], v: &[f64], fq: &mut [f64], fv: &mut [f64], rec: &[PreRec], bm: f64) -> [f64; 3] {
    let (mut loss, mut acc3, mut reac) = (0.0, 0.0, 0.0);
    let it = q.iter().zip(v.iter()).zip(fq.iter_mut()).zip(fv.iter_mut()).zip(rec.iter());
    for ((((q, v), fq), fv), p) in it {
        let old = *v;
        let dv = p.c1 * old + p.c2 * bm;
        loss += (old - dv) * (old + dv);
        acc3 += p.c3 * old;
        let x = p.qq * q + p.qv * dv;
        *fq = x;
        *fv = p.vq * q + p.vv * dv;
        reac += p.ha * (q + x);
    }
    [loss, acc3, reac]
}

/// The finish loop of one segment (`step`) with the held contact force
/// `force` (`hit` is read only when `force != 0`). Returns `[reaction, src]`;
/// the caller adds the hammer's own reaction. wasm32: two modes per
/// iteration, sums as in `pre_seg`.
#[cfg(target_arch = "wasm32")]
#[inline(always)]
fn finish_seg(q: &mut [f64], v: &mut [f64], fq: &[f64], fv: &[f64], records: (&[FinRec], &[HitRec]), bbar: f64, force: f64) -> [f64; 2] {
    let (rec, hit) = records;
    let n = q.len();
    let b = F2::splat(bbar);
    let zero = F2::splat(0.0);
    let (mut reac, mut src) = (zero, zero);
    {
        let (cq, _) = q.as_chunks_mut::<2>();
        let (cv, _) = v.as_chunks_mut::<2>();
        let (cfq, _) = fq.as_chunks::<2>();
        let (cfv, _) = fv.as_chunks::<2>();
        if force == 0.0 {
            for ((((q2, v2), fq2), fv2), p) in cq.iter_mut().zip(cv.iter_mut()).zip(cfq).zip(cfv).zip(rec) {
                let nq = F2::ld(fq2).add(F2::ld(&p.bqa).mul(b));
                let nv = F2::ld(fv2).add(F2::ld(&p.bva).mul(b));
                reac = reac.add(F2::ld(&p.ha).mul(F2::ld(q2).add(nq)));
                src = src.add(F2::ld(&p.cross).mul(nv));
                nq.st(q2);
                nv.st(v2);
            }
        } else {
            let f = F2::splat(force);
            for (((((q2, v2), fq2), fv2), p), h) in cq.iter_mut().zip(cv.iter_mut()).zip(cfq).zip(cfv).zip(rec).zip(hit) {
                let nq = F2::ld(fq2).add(F2::ld(&p.bqa).mul(b)).add(F2::ld(&h.bqhs).mul(f));
                let nv = F2::ld(fv2).add(F2::ld(&p.bva).mul(b)).add(F2::ld(&h.bvhs).mul(f));
                reac = reac.add(F2::ld(&p.ha).mul(F2::ld(q2).add(nq)));
                src = src.add(F2::ld(&p.cross).mul(nv));
                nq.st(q2);
                nv.st(v2);
            }
        }
    }
    let mut out = [reac.hsum(), src.hsum()];
    if n % 2 == 1 {
        let k = n - 1;
        let p = &rec[n / 2];
        let (mut nq, mut nv) = (fq[k] + p.bqa[0] * bbar, fv[k] + p.bva[0] * bbar);
        if force != 0.0 {
            nq += hit[n / 2].bqhs[0] * force;
            nv += hit[n / 2].bvhs[0] * force;
        }
        out[0] += p.ha[0] * (q[k] + nq);
        out[1] += p.cross[0] * nv;
        q[k] = nq;
        v[k] = nv;
    }
    out
}

/// See the wasm32 `finish_seg`: the scalar loops, one mode at a time.
#[cfg(not(target_arch = "wasm32"))]
#[inline(always)]
fn finish_seg(q: &mut [f64], v: &mut [f64], fq: &[f64], fv: &[f64], records: (&[FinRec], &[HitRec]), bbar: f64, force: f64) -> [f64; 2] {
    let (rec, hit) = records;
    let (mut reac, mut src) = (0.0, 0.0);
    if force == 0.0 {
        let it = q.iter_mut().zip(v.iter_mut()).zip(fq.iter()).zip(fv.iter()).zip(rec.iter());
        for ((((q, v), fq), fv), p) in it {
            let nq = fq + p.bqa * bbar;
            let nv = fv + p.bva * bbar;
            reac += p.ha * (*q + nq);
            src += p.cross * nv;
            *q = nq;
            *v = nv;
        }
    } else {
        let it = q.iter_mut().zip(v.iter_mut()).zip(fq.iter()).zip(fv.iter()).zip(rec.iter()).zip(hit.iter());
        for (((((q, v), fq), fv), p), h) in it {
            let nq = fq + p.bqa * bbar + h.bqhs * force;
            let nv = fv + p.bva * bbar + h.bvhs * force;
            reac += p.ha * (*q + nq);
            src += p.cross * nv;
            *q = nq;
            *v = nv;
        }
    }
    [reac, src]
}

/// The post string-loss half-flow of one segment (`step`; `c1`/`c2`/`c3` are
/// the segment's slices of the plain arrays). Returns `[loss, c3 . v]`.
/// wasm32: two modes per iteration, sums as in `pre_seg`.
#[cfg(target_arch = "wasm32")]
#[inline(always)]
fn post_seg(v: &mut [f64], c1: &[f64], c2: &[f64], c3: &[f64], bm: f64) -> [f64; 2] {
    let n = v.len();
    let b = F2::splat(bm);
    let zero = F2::splat(0.0);
    let (mut loss, mut acc3) = (zero, zero);
    {
        let (cv, _) = v.as_chunks_mut::<2>();
        let (a1, _) = c1.as_chunks::<2>();
        let (a2, _) = c2.as_chunks::<2>();
        let (a3, _) = c3.as_chunks::<2>();
        for (((v2, k1), k2), k3) in cv.iter_mut().zip(a1).zip(a2).zip(a3) {
            let old = F2::ld(v2);
            let dv = F2::ld(k1).mul(old).add(F2::ld(k2).mul(b));
            loss = loss.add(old.sub(dv).mul(old.add(dv)));
            acc3 = acc3.add(F2::ld(k3).mul(old));
            dv.st(v2);
        }
    }
    let mut out = [loss.hsum(), acc3.hsum()];
    if n % 2 == 1 {
        let k = n - 1;
        let old = v[k];
        let dv = c1[k] * old + c2[k] * bm;
        out[0] += (old - dv) * (old + dv);
        out[1] += c3[k] * old;
        v[k] = dv;
    }
    out
}

/// See the wasm32 `post_seg`: the scalar loop, one mode at a time.
#[cfg(not(target_arch = "wasm32"))]
#[inline(always)]
fn post_seg(v: &mut [f64], c1: &[f64], c2: &[f64], c3: &[f64], bm: f64) -> [f64; 2] {
    let (mut loss, mut acc3) = (0.0, 0.0);
    for (((v, c1), c2), c3) in v.iter_mut().zip(c1.iter()).zip(c2.iter()).zip(c3.iter()) {
        let old = *v;
        let dv = c1 * old + c2 * bm;
        loss += (old - dv) * (old + dv);
        acc3 += c3 * old;
        *v = dv;
    }
    [loss, acc3]
}

/// Per-mode constants (structure of arrays, bank order).
#[derive(Clone, Default)]
struct Modes {
    omega: Vec<f64>,
    w2: Vec<f64>,
    beta: Vec<f64>,
    hs: Vec<f64>,
    /// Pre half-flow records (see `PreFlow`, `PreRec`).
    pre: Vec<PreRec>,
    bq: Vec<f64>,
    /// 0.5*a, 0.5*bq*a with a = w^2*beta.
    ha: Vec<f64>,
    hba: Vec<f64>,
    /// Finish-loop records (see `FinFlow`, `HitFlow`, `PreRec`).
    fin: Vec<FinRec>,
    hit: Vec<HitRec>,
    /// String-loss half-flow: v' = c1*v + c2*b_mid, bridge reaction -c3*v.
    /// (The post half-flow reads these 3 of the 8 `PreFlow` fields alone, so
    /// it keeps the plain arrays.)
    c1: Vec<f64>,
    c2: Vec<f64>,
    c3: Vec<f64>,
    c4: Vec<f64>,
    cross: Vec<f64>,
    /// Loss Schur weight term of the mode.
    lw: Vec<f64>,
}

/// Immutable coefficients in active traversal order. Publish only after every
/// fallible rebuild step succeeds; failed rebuilds retain the previous cache.
#[derive(Clone, Default)]
struct ActiveCoefficients {
    pre: Vec<PreRec>,
    fin: Vec<FinRec>,
    hit: Vec<HitRec>,
    c1: Vec<f64>,
    c2: Vec<f64>,
    c3: Vec<f64>,
    cross: Vec<f64>,
}

impl ActiveCoefficients {
    fn with_capacity(modes: usize) -> Self {
        Self {
            pre: Vec::with_capacity(modes),
            fin: Vec::with_capacity(modes),
            hit: Vec::with_capacity(modes),
            c1: Vec::with_capacity(modes),
            c2: Vec::with_capacity(modes),
            c3: Vec::with_capacity(modes),
            cross: Vec::with_capacity(modes),
        }
    }
}

#[derive(Clone)]
struct CourseDamper {
    fractions: Vec<f64>,
    drag_ns_m: f64,
}

#[derive(Clone)]
struct ASeg {
    seg: usize,
    off: usize,
    n: usize,
    coeff: usize,
    coeff_mode: usize,
    /// `Seg::pair` of this segment.
    #[cfg(target_arch = "wasm32")]
    pair: usize,
    duplex: bool,
    member: usize,
    beta2: f64,
    mek: f64,
    w_schur: f64,
    loss_w: f64,
    sum_c4: f64,
    endpoint_drag: f64,
    hammer_lift: f64,
    lift_total: f64,
    cdiag: f64,
    pad: Vec<PadPoint>,
    /// Pad shapes packed for the fused damper passes (`pack_pads`); empty
    /// unless `1 <= pad.len() <= 4`.
    pad_pack: Vec<f64>,
    /// Pad Gram matrix `g_t . g_j`, row-major `pad.len()` squared (same rule).
    pad_gram: Vec<f64>,
    /// A bank tail shares this string's physical pad; its combined station
    /// flow replaces the active-only pad flow until the tail is taken back.
    shared_bank_pad: bool,
    /// A post-half damper flow not yet applied to `v` (`damp_fused`): its pad
    /// coefficients `owe` and the pad speeds `g_t . v` it leaves behind `dn`.
    owed: bool,
    owe: [f64; 4],
    dn: [f64; 4],
    /// Held contact force of this step [N] (speaking strings only).
    force: f64,
    src: f64,
}

#[derive(Clone)]
struct ACourse {
    ci: usize,
    segs: Vec<ASeg>,
    /// Bridge row in the current loaded board basis and S^-1 times it.
    gl: Vec<f64>,
    /// Independent axial termination row in the same loaded board basis.
    al: Vec<f64>,
    resp: Vec<f64>,
    /// Sd^-1 times the bridge row: the string-loss Schur solve is only ever
    /// read through `gl . Sd^-1 x = hsd . x` (Sd symmetric), so no r x r product.
    hsd: Vec<f64>,
    /// D^-1 gl with D = diag(1/bz.bq): the low-rank (Woodbury) bridge Schur solve.
    wy: Vec<f64>,
    /// `gl . Sd^-1 rhs` of the current half-flow.
    bm: f64,
    gl_norm2: f64,
    modes: usize,
    b0: f64,
    damped_now: bool,
    /// Samples since activation (diagnostic).
    age: u64,
    /// Partial count and mode offset of the first speaking string for display
    /// (`0` for duplex-only keys).
    shape_n: usize,
    shape_off: usize,
}

#[derive(Clone, Debug)]
struct Contact {
    /// Undeformed surface behind the reference crown, along the drive [m].
    recession_m: f64,
    state: felt::State,
    memory: relaxation::Memory,
    overlap: f64,
    force: f64,
    /// Recoverable felt energy at the committed overlap [J].
    stored_j: f64,
    /// Whether the hammer meets this string at all (una corda shifts it off the last
    /// one, engine.rs `arm`). A missed string carries no force and no felt state; its
    /// overlap is still tracked, as the reference does, for the catch.
    enabled: bool,
}

/// The velocity and lateral hammer position at the note-on that requested a strike.
#[derive(Clone, Copy)]
struct Strike {
    velocity_m_s: f64,
    una_corda: bool,
}

#[derive(Clone)]
struct Key {
    midi: u8,
    held: bool,
    follower: Follower,
    /// Prescribed position of the underlever, or a descending support
    /// inferred from the speed of a release, both measured at the head.
    driver_m: Option<f64>,
    finger: Option<crate::touch::LeverMotion>,
    return_m_s: f64,
    engagement: f64,
    pad_changed: bool,
    /// Caught by the sostenuto rod: its dampers stay lifted until the pedal rises.
    latched: bool,
    /// Pressed without a strike (engine.rs `silent_key_down`): its strings stay dynamic,
    /// so they can ring along, while its dampers are up: held, caught by the sostenuto
    /// or under the full sustain pedal. A strike clears it.
    silent: bool,
    slot: Option<usize>,
    model: shank::Prepared,
    rest: shank::State,
    rest_energy: f64,
    motion: shank::State,
    active: bool,
    /// Creep memory still relaxing after the hammer was caught.
    relaxing: bool,
    pending_strike: Option<Strike>,
    /// Unforced shank step of the current sample (state, bending loss).
    predicted: Option<(shank::State, f64)>,
    refused: bool,
    law: WoolFelt,
    creep: relaxation::Prepared,
    area: f64,
    /// RT-0425's R_H on each contact [N s/m^p] (0 without `rt0425_hammer_dissipation`).
    rate_n_s_m_p: f64,
    thickness: f64,
    contacts: Vec<Contact>,
    damper: Option<CourseDamper>,
    /// Bank string indices of this course: (speaking, duplex) per member.
    segs: Vec<usize>,
    last_force: f64,
}

/// One post-step read of the moving hammer and the speaking strings it
/// meets. The three member arrays are in physical string order. Only the
/// first `members` entries are present. The crown and wire ordinates share
/// the undeflected string plane as zero.
#[derive(Clone, Copy, Debug, Default)]
pub struct StrikeProbe {
    pub members: usize,
    pub flying: bool,
    pub crown_m: f64,
    pub speed_m_s: f64,
    pub jack_m: f64,
    pub force_n: [f64; 3],
    pub wire_m: [f64; 3],
    pub elastic_m: [f64; 3],
    pub bridge_m: f64,
    pub bridge_m_s: f64,
    /// Negative gradient of the active segments' transverse elastic
    /// potential with respect to bridge displacement, at fixed completed
    /// coordinates. Excludes inertia, drag, pads and axial coupling.
    pub spring_n: f64,
}

/// Energy ledger [J]. `residual` is what the books do not explain.
#[derive(Clone, Copy, Debug, Default)]
pub struct Ledger {
    pub input_j: f64,
    pub stored_j: f64,
    pub string_loss_j: f64,
    pub board_loss_j: f64,
    pub damper_loss_j: f64,
    pub felt_loss_j: f64,
    pub shank_loss_j: f64,
    pub catch_loss_j: f64,
    /// Physical string energy removed when a retained prefix is reduced,
    /// including its change of nonlinear storage. Retained axial and sympathetic
    /// motion stay in stored_j; a nonlinear projection's energy increase is
    /// representation work in coupling_j, never retirement or physical heat.
    pub retired_j: f64,
    /// Signed numerical work of the symmetric nonlinear string-extension split.
    /// Also includes extension energy introduced by adding previously absent modes.
    /// Reciprocal linear string/bank/board exchange adds no source to this account.
    pub coupling_j: f64,
    pub residual_j: f64,
}
impl Ledger {
    pub fn dissipated_j(&self) -> f64 {
        self.string_loss_j + self.board_loss_j + self.damper_loss_j + self.felt_loss_j + self.shank_loss_j + self.catch_loss_j
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Counters {
    pub samples: u64,
    pub note_ons: u64,
    pub refused_note_ons: u64,
    pub rebuilds: u64,
    pub retirements: u64,
    pub forced_retirements: u64,
    pub contact_failures: u64,
    pub clipped_samples: u64,
    pub peak_pa: f64,
    /// Physical-string half-flows that left the file's slope or strain domain
    /// (the reference refuses those; the live kernel counts them).
    pub stretch_out_of_domain: u64,
}

/// Modal count and each damper station's (shape, bridge lift, squared norm).
type CoursePadCache = (usize, Vec<(Vec<f64>, f64, f64)>);

pub struct ImpactAssembly {
    cfg: Config,
    /// Exact admitted gas shared by source-material string drag and the receiver.
    acoustic_gas: fs_material::gas::GasState,
    /// Exact gas and original per-distance material-filter receipts.
    atmospheric_propagation: Option<std::sync::Arc<GasPropagationReport>>,
    /// Full immutable source packs and the section integrals actually installed.
    string_materials: Option<std::sync::Arc<crate::preparation::materials::StringMaterials>>,
    /// Retained-mode cylinder resistance divided by the ORIGINAL solid line mass.
    /// Empty on the effective-scale path, whose radius/loss split is unspecified.
    string_gas_drag_rates: Vec<f64>,
    r: usize,
    dt: f64,
    courses: Vec<Course>,
    segs: Vec<Seg>,
    m: Modes,
    active_coefficients: ActiveCoefficients,
    /// One state per physical retained partial, whether active or in the bank.
    q: Vec<f64>,
    v: Vec<f64>,
    fq: Vec<f64>,
    fv: Vec<f64>,
    keys: Vec<Key>,
    /// Bridge rows in the STATIC basis (every string attached as a chord),
    /// course-major. In that basis the static pencil is (diag(lam_s), I).
    g_st: Vec<f64>,
    /// Axial termination rows in the static basis, course-major.
    a_st: Vec<f64>,
    lam_s: Vec<f64>,
    /// Physical board damping matrix in the static basis, row-major.
    c_st: Vec<f64>,
    /// Bare FE modal coordinates = phi_s * static coordinates (display only).
    phi_s: Vec<f64>,
    // Current loaded basis (cold products).
    phi: Vec<f64>,
    k_phys: Vec<f64>,
    flow: Vec<f64>,
    bz: Vec<Zoh>,
    s_inv: Vec<f64>,
    sd_inv: Vec<f64>,
    single: Single,
    /// Steps per block of observation; 1 = every step is observed at once.
    block: usize,
    /// Board velocities in the current basis that no observer has seen yet.
    unobserved: Vec<f64>,
    observed: Observed,
    /// Every course that couples to the board now, one contiguous row each:
    /// the active courses in order, then the silent ones that hold partials.
    /// `port_gl` holds the bridge shapes, `port_hsd` those shapes through
    /// `sd_inv`. The rows repeat `gl` and `hsd` of the courses, so that one
    /// time step passes over all of them in blocks and not one at a time.
    port_gl: Vec<f64>,
    port_hsd: Vec<f64>,
    /// One number per port, twice (scratch of one time step).
    port_x: Vec<f64>,
    port_y: Vec<f64>,
    /// Woodbury core of the bridge Schur solve, K x K for K sounding keys:
    /// S^-1 x = D^-1 x + Y M Y^T x, Y = [wy_k], M = W^1/2 (I - W^1/2 Y^T G W^1/2)^-1 W^1/2.
    wmk: Vec<f64>,
    wu: Vec<f64>,
    /// gl_a . resp_b for every pair of active slots, K x K: the board part of the
    /// hammer contact compliance (`solve_contacts`), constant between rebuilds
    /// (a failed rebuild restores it with the rest of the set).
    contact_gl_resp: Vec<f64>,
    // Board state in loaded coordinates and scratch.
    bq: Vec<f64>,
    bvel: Vec<f64>,
    bfq: Vec<f64>,
    bfv: Vec<f64>,
    rhs: Vec<f64>,
    end: Vec<f64>,
    force_b: Vec<f64>,
    tmp: Vec<f64>,
    st_v: Vec<f64>,
    active: Vec<ACourse>,
    /// Keys whose hammer is in flight/contact or whose creep still relaxes.
    busy: Vec<usize>,
    /// Courses waiting for the next sample. A silent key activation has no strike.
    pending_on: Vec<(usize, Option<Strike>)>,
    sustain: f64,
    sostenuto: bool,
    una_corda: bool,
    engagement_cached: f64,
    guides_moving: bool,
    mic: BaffledPressure,
    // Two observers of the same velocity field. Independent propagation
    // histories, one mechanical clock. The usual mono path owns no pair.
    partner: Option<Box<BaffledPressure>>,
    partner_m: Option<[f64; 3]>,
    partner_pa: f64,
    field: Option<Box<crate::field::FieldPair>>,
    extra_apertures: Vec<BaffledPressure>,
    pub ledger: Ledger,
    pub counters: Counters,
    retire_clock: u32,
    // No external mechanical drive exists before the first launch.
    // Never infer rest from mutable telemetry, quiet energy or key count.
    unexcited: bool,
    board_freq_hz: Vec<f64>,
    board_provenance: String,
    exact_low_modes: usize,
    surface_xy: Vec<f32>,
    surface_shapes: Vec<f32>,
    // contact scratch (bounded by 3 contacts per busy hammer)
    c_key: Vec<usize>,
    c_member: Vec<usize>,
    c_gap: Vec<f64>,
    c_force: Vec<f64>,
    c_h: Vec<f64>,
    c_lift: Vec<f64>,
    c_site: Vec<crate::fastfelt::Site>,
    c_start: Vec<f64>,
    /// Cold caches per course: damper pad projections and display table.
    pad_cache: Vec<Option<CoursePadCache>>,
    shape_cache: Vec<Option<(usize, Vec<f32>)>>,
    last_error: Option<String>,
    /// Test hook (`fail_next_rebuild`): the next rebuild fails after changing the set.
    rebuild_failure_armed: bool,
    /// The silent-string bank (`Config::silent_bank_hz`), its courses and their bridge
    /// rows in the current loaded basis (course-major).
    bank: Vec<BankMode>,
    bank_courses: Vec<BankCourse>,
    bank_gl: Vec<f64>,
    /// Per course, its `Config::string_stretching` material (and waves), if it stretches.
    stretch_spec: Vec<Option<(Material, Option<WaveMaterial>)>>,
    /// One nonlinear owner per physical segment, independent of active/bank ownership.
    stretches: Vec<Option<Box<Stretch>>>,
    /// Courses with a retained nonlinear segment, and their physical termination
    /// rows projected once into the current loaded board basis: for each such
    /// course the transverse row, then the axial one. No per-sample projection.
    stretch_courses: Vec<usize>,
    stretch_rows: Vec<f64>,
    /// Board displacement along each of those rows at the last extension flow,
    /// and the impulse that flow gives back through each.
    stretch_at: Vec<f64>,
    stretch_push: Vec<f64>,
    stretching: bool,
    stretch_waves_keys: usize,
    stretch_geometry_valid: bool,
}

/// A copy steps bit for bit as the original would from the same point: every
/// state, constant, cache and counter is copied (the receiver keeps its
/// transposed tap ring, see fs-couple's `BaffledPressure` clone). The scratch
/// buffers the per-sample path fills keep the original's capacity, so a copy
/// allocates on the hot path no more than the original does. The browser
/// takes a copy of a freshly built engine before timing it, and plays the copy.
impl Clone for ImpactAssembly {
    fn clone(&self) -> Self {
        fn spare<T: Clone>(v: &Vec<T>) -> Vec<T> {
            let mut copy = Vec::with_capacity(v.capacity());
            copy.extend_from_slice(v);
            copy
        }
        Self {
            cfg: self.cfg.clone(),
            acoustic_gas: self.acoustic_gas,
            atmospheric_propagation: self.atmospheric_propagation.clone(),
            string_materials: self.string_materials.clone(),
            string_gas_drag_rates: self.string_gas_drag_rates.clone(),
            r: self.r,
            dt: self.dt,
            courses: self.courses.clone(),
            segs: self.segs.clone(),
            m: self.m.clone(),
            active_coefficients: ActiveCoefficients {
                pre: spare(&self.active_coefficients.pre),
                fin: spare(&self.active_coefficients.fin),
                hit: spare(&self.active_coefficients.hit),
                c1: spare(&self.active_coefficients.c1),
                c2: spare(&self.active_coefficients.c2),
                c3: spare(&self.active_coefficients.c3),
                cross: spare(&self.active_coefficients.cross),
            },
            q: self.q.clone(),
            v: self.v.clone(),
            fq: self.fq.clone(),
            fv: self.fv.clone(),
            keys: self.keys.clone(),
            g_st: self.g_st.clone(),
            a_st: self.a_st.clone(),
            lam_s: self.lam_s.clone(),
            c_st: self.c_st.clone(),
            phi_s: self.phi_s.clone(),
            phi: self.phi.clone(),
            k_phys: self.k_phys.clone(),
            flow: self.flow.clone(),
            bz: self.bz.clone(),
            s_inv: self.s_inv.clone(),
            sd_inv: self.sd_inv.clone(),
            single: self.single.clone(),
            block: self.block,
            unobserved: self.unobserved.clone(),
            observed: self.observed.clone(),
            port_gl: spare(&self.port_gl),
            port_hsd: spare(&self.port_hsd),
            port_x: spare(&self.port_x),
            port_y: spare(&self.port_y),
            wmk: spare(&self.wmk),
            wu: spare(&self.wu),
            contact_gl_resp: spare(&self.contact_gl_resp),
            bq: self.bq.clone(),
            bvel: self.bvel.clone(),
            bfq: self.bfq.clone(),
            bfv: self.bfv.clone(),
            rhs: self.rhs.clone(),
            end: self.end.clone(),
            force_b: self.force_b.clone(),
            tmp: self.tmp.clone(),
            st_v: self.st_v.clone(),
            active: spare(&self.active),
            busy: spare(&self.busy),
            pending_on: spare(&self.pending_on),
            sustain: self.sustain,
            sostenuto: self.sostenuto,
            una_corda: self.una_corda,
            engagement_cached: self.engagement_cached,
            guides_moving: self.guides_moving,
            mic: self.mic.clone(),
            partner: self.partner.clone(),
            partner_m: self.partner_m,
            partner_pa: self.partner_pa,
            field: self.field.clone(),
            extra_apertures: self.extra_apertures.clone(),
            ledger: self.ledger,
            counters: self.counters,
            retire_clock: self.retire_clock,
            unexcited: self.unexcited,
            board_freq_hz: self.board_freq_hz.clone(),
            board_provenance: self.board_provenance.clone(),
            exact_low_modes: self.exact_low_modes,
            surface_xy: self.surface_xy.clone(),
            surface_shapes: self.surface_shapes.clone(),
            c_key: spare(&self.c_key),
            c_member: spare(&self.c_member),
            c_gap: spare(&self.c_gap),
            c_force: spare(&self.c_force),
            c_h: spare(&self.c_h),
            c_lift: spare(&self.c_lift),
            c_site: spare(&self.c_site),
            c_start: spare(&self.c_start),
            pad_cache: self.pad_cache.clone(),
            shape_cache: self.shape_cache.clone(),
            last_error: self.last_error.clone(),
            rebuild_failure_armed: self.rebuild_failure_armed,
            bank: self.bank.clone(),
            bank_courses: self.bank_courses.clone(),
            bank_gl: self.bank_gl.clone(),
            stretch_spec: self.stretch_spec.clone(),
            stretches: self.stretches.clone(),
            stretch_courses: self.stretch_courses.clone(),
            stretch_rows: self.stretch_rows.clone(),
            stretch_at: self.stretch_at.clone(),
            stretch_push: self.stretch_push.clone(),
            stretching: self.stretching,
            stretch_waves_keys: self.stretch_waves_keys,
            stretch_geometry_valid: self.stretch_geometry_valid,
        }
    }
}

const SHAPE_STATIONS: usize = 48;

fn validate_acoustic_gas(gas: &fs_material::gas::GasState) -> Result<(), String> {
    gas.validate_coherence().map_err(|e| format!("live piano acoustic gas: {e}"))
}

impl ImpactAssembly {
    /// Construct from a completely prepared source-bound scale. The same
    /// reference Bank owns string frequencies, losses, bridge inertia and
    /// hammer projections. Source viscosity replaces the per-key loss preset.
    /// The same gas as the receiver supplies the existing small-amplitude
    /// cylinder resistance at each actual modal frequency and outer radius.
    /// This frozen modal drag omits added mass, viscous memory and the unresolved
    /// chord's fluid load; a mismatched or partial material description refuses.
    pub fn new_with_materials(desc: &Description, cfg: Config,
        gas: fs_material::gas::GasState,
        materials: std::sync::Arc<crate::preparation::materials::StringMaterials>)
        -> Result<Self, String> {
        materials.verify_courses(&desc.courses)?;
        if cfg.rt0425_string_damping {
            return Err("source-bound string sections require their own material damping".into());
        }
        Self::build(desc, cfg, gas, Some(materials), None)
    }

    /// Original normalized material and resolved-state owners retained by the
    /// actual running engine, including performance and worker-timing clones.
    pub fn string_materials(&self) -> Option<&crate::preparation::materials::StringMaterials> {
        self.string_materials.as_deref()
    }

    /// Build in the built-in instruments' committed environment record
    /// (`steinway_d::ENVIRONMENT_RECORD`, 20 C, 101325 Pa, 65 % RH): the same
    /// gas the embedded board's wood moisture was prepared in.
    pub fn new(desc: &Description, cfg: Config) -> Result<Self, String> {
        Self::build(desc, cfg, Self::reference_gas()?, None, None)
    }

    /// Spaced free-field receivers on a shared clock. The first position
    /// is Config::microphone_m. Both positions are in the FE frame [m].
    pub fn listening_pair(desc: &Description, cfg: Config, second_m: [f64; 3]) -> Result<Self, String> {
        if desc.board.len() > MAX_RAYLEIGH_INPUTS || cfg.atmospheric_propagation.is_some() {
            return Err("paired receivers need one aperture and a lossless medium".into());
        }
        Self::build(desc, cfg, Self::reference_gas()?, None, Some(second_m))
    }

    fn reference_gas() -> Result<fs_material::gas::GasState, String> {
        let mut words = steinway_d::ENVIRONMENT_RECORD.split_ascii_whitespace();
        let gas = fs_material::gas_species::input::read_gas_record(&mut words, None, None)
            .map_err(|e| format!("environment record: {e}"))?;
        if words.next().is_some() {
            return Err("environment record has trailing fields".into());
        }
        Ok(*gas.state())
    }

    /// Build the identical mechanical piano with an explicitly supplied gas.
    ///
    /// The gas supplies the shared Rayleigh half-space receiver's pressure gain
    /// and travel delay. `Config::atmospheric_propagation` also binds its transport
    /// and any explicitly supplied molecular law to every geometric path.
    /// Effective-scale string/board/hammer mechanics remain unchanged.
    /// This is the data-only ingress for source-resolved or mixed gases; no
    /// chemistry name or dry-air preset is inferred on this path.
    pub fn new_with_gas(
        desc: &Description,
        cfg: Config,
        gas: fs_material::gas::GasState,
    ) -> Result<Self, String> {
        Self::build(desc, cfg, gas, None, None)
    }

    fn build(desc: &Description, cfg: Config, gas: fs_material::gas::GasState,
        string_materials: Option<std::sync::Arc<crate::preparation::materials::StringMaterials>>,
        partner_m: Option<[f64; 3]>)
        -> Result<Self, String> {
        validate_acoustic_gas(&gas)?;
        let rate = cfg.sample_rate;
        if !(8_000..=192_000).contains(&rate) {
            return Err("sample rate must lie in 8..192 kHz".into());
        }
        if !(1..=512).contains(&cfg.max_partials) || cfg.damper_points == 0 || cfg.damper_points > 16
            || cfg.max_courses == 0 || cfg.course_mode_budget == 0
            || !cfg.partial_band_hz.is_finite() || cfg.partial_band_hz <= 0.0
            || cfg.partial_band_hz > 0.45 * f64::from(rate)
            || !cfg.full_scale_pa.is_finite() || cfg.full_scale_pa <= 0.0 {
            return Err("invalid live piano configuration".into());
        }
        let courses = desc.courses.clone();
        // One physical input owner for both live string paths. Resolve every
        // course and quadrature station before any note can be accepted.
        let damper_spec = match cfg.damper_specification.as_deref() {
            Some(text) => dampers::Specification::read(text, &courses)?,
            None => dampers::Specification::estimated(&courses)?,
        };
        let mut course_dampers = Vec::with_capacity(courses.len());
        for c in &courses {
            course_dampers.push(match damper_spec.pad(c.midi)? {
                Some(pad) => Some(CourseDamper {
                    fractions: pad.midpoint_fractions(c.length_m, cfg.damper_points)
                        .map_err(|e| format!("key {}: {e}", c.midi))?,
                    drag_ns_m: pad.drag_ns_m(),
                }),
                None => None,
            });
        }
        let board = &desc.board;
        let r = board.len();
        let span_limit = crate::refmods::linear::MAX_BOARD_MODES;
        if r == 0 || r > if cfg!(target_arch = "wasm32") { span_limit } else { OFFLINE_BOARD_MODES }
            || desc.surface.len().saturating_mul(r) > 32 * 1024 * 1024
            || desc.surface.iter().any(|p| p.mode_shape.len() != r)
        {
            return Err("invalid support or surface dimensions".into());
        }
        let dt = 1.0 / f64::from(rate);
        if desc.bridge_axial_rows.iter().any(|(&key, row)|
            !(21..=108).contains(&key) || row.len() != r || row.iter().any(|x| !x.is_finite())) {
            return Err("axial bridge rows require a valid key and one finite coefficient per board coordinate".into());
        }
        // The reference bank is the single source of every per-partial constant
        // (frequency, bridge cross inertia, strike projection, intrinsic loss).
        // Those are properties of the spans alone. Discard the reference
        // bank's support basis, which is limited to a small board. Validate
        // every additional mode here. The actual loaded pencil below includes
        // ALL r columns, including every mode outside the reference prefix.
        let (prefix, tail) = board.split_at(r.min(span_limit));
        if tail.iter().any(|b| !b.frequency_hz.is_finite() || b.frequency_hz <= 0.0
            || !b.damping_ratio.is_finite() || b.damping_ratio < 0.0
            || !b.volume.is_finite() || b.bridge.iter().any(|x| !x.is_finite()))
        {
            return Err("invalid mass-normalized soundboard mode".into());
        }
        let bank = Bank::new_with_string_damping(&courses, prefix, rate, 0.45 * f64::from(rate),
            cfg.max_partials, true, None, cfg.rt0425_string_damping)?;
        let (material_losses, _) = crate::refmods::bank_string_losses(&bank);
        let mut losses = material_losses.to_vec();
        let mut n_total = bank.modes.len();
        let mut string_gas_drag_rates = Vec::new();
        if let Some(materials) = &string_materials {
            string_gas_drag_rates.resize(n_total, 0.0);
            for string in &bank.strings {
                let course = &courses[string.course];
                // A wound string meets the gas at its outermost wrap.
                let radius = materials.outer_radius_m(course.midi)
                    .ok_or("string gas loading requires its original material section")?;
                for k in string.modes.clone() {
                    let resistance = fs_couple::air_path::oscillating_cylinder_air_resistance_per_length(
                        radius, bank.modes[k].omega, &gas).map_err(|e| e.to_string())?;
                    let rate = resistance / course.linear_density_kg_m;
                    // Original completed-square coordinates represent the
                    // retained ABSOLUTE-velocity sine projection. The residual
                    // chord is outside this frozen modal fluid approximation.
                    let combined = material_losses[k].mass_rate + rate;
                    if !rate.is_finite() || rate <= 0.0 || !combined.is_finite() {
                        return Err("string gas resistance is not representable at its actual mode".into());
                    }
                    string_gas_drag_rates[k] = rate;
                    losses[k].mass_rate = combined;
                }
            }
        }
        if !(0.0..0.1).contains(&cfg.string_loss_factor) {
            return Err("string loss factor must lie in [0, 0.1)".into());
        }
        if cfg.string_loss_factor > 0.0 {
            if cfg.rt0425_string_damping {
                return Err("RT-0425's fitted string loss already holds the wire's own loss factor".into());
            }
            // Relative to the chord between the supports, like bending: a
            // string carried along by its bridge loses nothing in itself.
            for (loss, mode) in losses.iter_mut().zip(&bank.modes) {
                loss.strain_rate += cfg.string_loss_factor * mode.omega;
            }
        }
        let omega: Vec<f64> = bank.modes.iter().map(|m| m.omega).collect();
        let zoh = zoh_probe(rate, &omega)?;
        let dur = 0.5 * dt; // each loss half-flow spans half a step
        let mut m = Modes::default();
        let (mut pre, mut fin, mut hit) = (Vec::with_capacity(n_total), Vec::with_capacity(n_total), Vec::with_capacity(n_total));
        for (k, mode) in bank.modes.iter().enumerate() {
            let z = zoh[k];
            let a = mode.a;
            let (mr, sr) = (losses[k].mass_rate, losses[k].strain_rate);
            let drag = MovingSupportDrag::prepare(mr, sr, mode.beta, dur)?;
            let cross = drag.cross;
            m.omega.push(mode.omega);
            m.w2.push(mode.omega * mode.omega);
            m.beta.push(mode.beta);
            m.hs.push(mode.hammer_shape);
            let ha = 0.5 * a;
            let c1 = drag.free_velocity;
            let c2 = drag.driven_velocity;
            let c3 = drag.reaction_velocity;
            pre.push(PreFlow { c1, c2, c3, qq: z.qq, qv: z.qv, vq: z.vq, vv: z.vv, ha });
            m.bq.push(z.bq);
            m.ha.push(ha);
            m.hba.push(0.5 * z.bq * a);
            fin.push(FinFlow { bqa: z.bq * a, bva: z.bv * a, ha, cross });
            hit.push(HitFlow { bqhs: z.bq * mode.hammer_shape, bvhs: z.bv * mode.hammer_shape });
            m.c1.push(c1);
            m.c2.push(c2);
            m.c3.push(c3);
            m.c4.push(drag.reaction_support);
            m.cross.push(cross);
            m.lw.push(drag.schur_weight);
        }
        let mut segs = Vec::with_capacity(bank.strings.len());
        let mut key_segs: Vec<Vec<usize>> = vec![Vec::new(); courses.len()];
        for (si, s) in bank.strings.iter().enumerate() {
            let c = &courses[s.course];
            let tension = c.string(s.member)?.tension_n;
            let length = if s.duplex { c.duplex_length_m } else { c.length_m };
            // A frequency-dependent modal gas rate must never be extrapolated
            // into an invented frequency-independent drag on the residual chord.
            let mass_rate = s.modes.clone().next().map_or(0.0, |k| material_losses[k].mass_rate);
            let strain_time = if cfg.rt0425_string_damping { 2.0 * steinway_scale::string_damping_rt0425(c.midi)?.1 } else { 0.0 };
            segs.push(Seg {
                course: s.course,
                member: s.member,
                duplex: s.duplex,
                off: s.modes.start,
                n_max: s.modes.len(),
                bank_n: 0,
                #[cfg(target_arch = "wasm32")]
                pair: 0,
                endpoint_mass: c.linear_density_kg_m * length / 3.0,
                t_over_l: tension / length,
                tension_n: tension,
                mass_rate,
                strain_time,
                length_m: length,
                modal_mass_kg: 0.5 * c.linear_density_kg_m * length,
                strike_fraction: c.strike_fraction,
            });
            key_segs[s.course].push(si);
        }
        if !cfg.stretch_dormancy_ratio.is_finite() || cfg.stretch_dormancy_ratio < 0.0 {
            return Err("string stretching dormancy ratio must be finite and nonnegative".into());
        }
        // Geometric string extension: the reference's own file format and admission, then every
        // stretching segment prepared once at its full partial count (a grant retains fewer), so
        // a later strike cannot be refused for it.
        let mut stretch_spec: Vec<Option<(Material, Option<WaveMaterial>)>> = vec![None; courses.len()];
        let mut stretch_waves_keys = 0usize;
        if let Some(text) = &cfg.string_stretching {
            let spec = Specification::read(text, &courses)?;
            for key in spec.waves.keys() {
                if !desc.bridge_axial_rows.contains_key(key) {
                    return Err(format!("key {key}: longitudinal waves require a geometry-derived axial bridge row; regenerate the board with gen_board"));
                }
            }
            stretch_waves_keys = spec.waves.len();
            for (slot, c) in stretch_spec.iter_mut().zip(&courses) {
                if let Some(Some(material)) = spec.courses.get(&c.midi) {
                    *slot = Some((*material, spec.waves.get(&c.midi).copied()));
                }
            }
            for seg in &segs {
                if let Some((material, waves)) = stretch_spec[seg.course] {
                    let c = &courses[seg.course];
                    Stretch::new(material, waves, seg.length_m, c.linear_density_kg_m, seg.tension_n, seg.n_max, rate)
                        .map_err(|e| format!("key {}: {e}", c.midi))?;
                }
            }
        }
        // The silent-string bank: every partial up to silent_bank_hz of every string,
        // with the dynamic set's intrinsic loss law. A physical pad couples the complete
        // retained prefix, including any modes subsequently owned by the dynamic set.
        if !cfg.silent_bank_hz.is_finite() || cfg.silent_bank_hz < 0.0 || cfg.silent_bank_hz > cfg.partial_band_hz {
            return Err("silent bank band must lie in [0, partial band]".into());
        }
        let lateral = cfg.lateral_bank_hz > 0.0;
        if !cfg.lateral_bank_hz.is_finite() || cfg.lateral_bank_hz < 0.0 || cfg.lateral_bank_hz > cfg.partial_band_hz
            || !cfg.lateral_drag_ratio.is_finite() || cfg.lateral_drag_ratio < 0.0 {
            return Err("lateral bank requires a band in [0, partial band] and finite nonnegative pad drag ratio".into());
        }
        if lateral {
            for c in &courses {
                if !desc.bridge_lateral_rows.get(&c.midi).is_some_and(|row| row.len() == r && row.iter().all(|v| v.is_finite())) {
                    return Err(format!("key {}: lateral motion requires a finite lateral bridge row; regenerate the board with gen_board", c.midi));
                }
            }
        }
        let mut bank_modes: Vec<BankMode> = Vec::new();
        let mut bank_courses: Vec<BankCourse> = Vec::new();
        for (plane, band) in [cfg.silent_bank_hz, cfg.lateral_bank_hz].into_iter().enumerate() {
            if band == 0.0 { continue; }
            let top = TAU * band;
            for (ci, c) in courses.iter().enumerate() {
                let mut course_segs = Vec::new();
                for &si in &key_segs[ci] {
                    let seg = &segs[si];
                    let first = bank_modes.len();
                    let pad = if seg.duplex { None } else { course_dampers[ci].as_ref() };
                    let root = det::sqrt(seg.modal_mass_kg);
                    for k in seg.off..seg.off + seg.n_max {
                        if m.omega[k] > top {
                            break;
                        }
                        // The same reciprocal midpoint resistance as active
                        // strings admits critical and overdamped material loss.
                        // No underdamped transition is used by the bank.
                        let (mr, sr) = (losses[k].mass_rate, losses[k].strain_rate);
                        if [mr, sr, mr + sr].iter().any(|x| !x.is_finite() || *x < 0.0) {
                            return Err(format!("key {}: silent-bank intrinsic loss must be finite and nonnegative", c.midi));
                        }
                        let p = pre[k];
                        let f = fin[k];
                        if [p.c1, p.c2, p.c3, p.qq, p.qv, p.vq, p.vv, p.ha,
                            f.bqa, f.bva, f.cross, m.c4[k], m.lw[k]].iter().any(|x| !x.is_finite()) {
                            return Err(format!("key {}: silent-bank modal flow is not representable", c.midi));
                        }
                        let flow = ModalFlow { c1: p.c1, c2: p.c2, c3: p.c3,
                            qq: p.qq, qv: p.qv, vq: p.vq, vv: p.vv, ha: p.ha,
                            bqa: f.bqa, bva: f.bva, cross: f.cross };
                        // Same circular wire, independent generalized coordinates.
                        // Only the normal component transfers to a striker.
                        let state = if plane == 0 { k } else { n_total += 1; n_total - 1 };
                        bank_modes.push(BankMode { k: state, w2: m.w2[k], beta: m.beta[k], flow });
                    }
                    if bank_modes.len() > first {
                        let n = bank_modes.len() - first;
                        let points = pad.map_or_else(Vec::new, |pad| pad.fractions.iter().map(|&fraction| {
                            let shape: Vec<f64> = (1..=n).map(|p| det::sin(p as f64 * PI * fraction) / root).collect();
                            let lift = fraction - shape.iter().zip(&m.beta[seg.off..seg.off + n])
                                .map(|(g, b)| g * b).sum::<f64>();
                            let norm_string = shape.iter().map(|g| g * g).sum::<f64>();
                            PadPoint { shape, lift, norm_string, coef: 0.0, norm: 0.0 }
                        }).collect());
                        course_segs.push(BankSeg { seg: si, start: first, end: bank_modes.len(), taken: 0, pad: points });
                        if plane == 0 { segs[si].bank_n = n; }
                    }
                }
                if !course_segs.is_empty() {
                    bank_courses.push(BankCourse { ci, port: ci + plane * courses.len(), segs: course_segs, gl_norm2: 0.0, hsd: vec![0.0; r],
                        modes: 0, w_schur: 0.0, loss_w: 0.0, sum_c4: 0.0, endpoint_drag: 0.0,
                        b0: 0.0, bm: 0.0, src: 0.0 });
                }
            }
        }
        drop(bank);
        #[cfg(not(target_arch = "wasm32"))]
        {
            (m.pre, m.fin, m.hit) = (pre, fin, hit);
        }
        #[cfg(target_arch = "wasm32")]
        {
            let (p2, f2, h2, first) = pair_records(&segs, &pre, &fin, &hit);
            (m.pre, m.fin, m.hit) = (p2, f2, h2);
            for (seg, f) in segs.iter_mut().zip(first) {
                seg.pair = f;
            }
        }
        // Bare board (mass-normalized FE modes) with EVERY string of the scale
        // attached as a chord: mass mu*L/3 and stiffness T/L on its bridge row.
        // Its eigenbasis (the fs-modal facility, once, cold) is the fixed
        // "static" basis of the live model: pencil (diag(lam_s), I).
        let mut g_bare = vec![0.0; courses.len() * r];
        for (ci, c) in courses.iter().enumerate() {
            for (j, b) in board.iter().enumerate() {
                g_bare[ci * r + j] = b.bridge[usize::from(c.midi - 21)];
            }
        }
        if lateral {
            for c in &courses {
                g_bare.extend_from_slice(&desc.bridge_lateral_rows[&c.midi]);
            }
        }
        let mut m_stat = identity(r);
        let mut k_stat = vec![0.0; r * r];
        for (i, b) in board.iter().enumerate() {
            k_stat[i * r + i] = (TAU * b.frequency_hz).powi(2);
        }
        for plane in 0..=usize::from(lateral) {
            for seg in &segs {
                let start = (plane * courses.len() + seg.course) * r;
                let g = &g_bare[start..start + r];
                for i in 0..r {
                    for j in 0..r {
                        m_stat[i * r + j] += seg.endpoint_mass * g[i] * g[j];
                        k_stat[i * r + j] += seg.t_over_l * g[i] * g[j];
                    }
                }
            }
        }
        let static_modes = fs_modal::eigh_gen_dense(&k_stat, &m_stat, r).map_err(|e| e.to_string())?;
        let mut phi_s = vec![0.0; r * r];
        let mut lam_s = vec![0.0; r];
        for (j, e) in static_modes.iter().enumerate() {
            if !e.lambda.is_finite() || e.lambda <= 0.0 || e.residual > 1e-7 * e.lambda {
                return Err("statically loaded soundboard mode is unresolved".into());
            }
            lam_s[j] = e.lambda;
            for i in 0..r {
                phi_s[i * r + j] = e.phi[i];
            }
        }
        let mut g_st = vec![0.0; g_bare.len()];
        let mut a_st = vec![0.0; courses.len() * r];
        for ci in 0..g_bare.len() / r {
            for j in 0..r {
                g_st[ci * r + j] = (0..r).map(|i| g_bare[ci * r + i] * phi_s[i * r + j]).sum();
                if ci < courses.len() && let Some(row) = desc.bridge_axial_rows.get(&courses[ci].midi) {
                    a_st[ci * r + j] = (0..r).map(|i| row[i] * phi_s[i * r + j]).sum();
                }
            }
        }
        // Physical board damping: the supplied full matrix of a reduced board,
        // otherwise diag(2*zeta*omega) of the FE modes; projected once.
        let mut c_bare = vec![0.0; r * r];
        match &desc.damping {
            Some(c) => {
                if c.len() != r * r || c.iter().any(|x| !x.is_finite()) {
                    return Err("board damping must be a complete finite r x r matrix".into());
                }
                c_bare.copy_from_slice(c);
            }
            None => {
                for (a, b) in board.iter().enumerate() {
                    c_bare[a * r + a] = 2.0 * b.damping_ratio * TAU * b.frequency_hz;
                }
            }
        }
        let mut c_phi = vec![0.0; r * r];
        for a in 0..r {
            matvec_into_row(&c_bare[a * r..(a + 1) * r], &phi_s, r, &mut c_phi[a * r..(a + 1) * r]);
        }
        let mut c_st = vec![0.0; r * r];
        for i in 0..r {
            for j in i..r {
                let value: f64 = (0..r).map(|a| phi_s[a * r + i] * c_phi[a * r + j]).sum();
                c_st[i * r + j] = value;
                c_st[j * r + i] = value;
            }
        }
        // Hammers: the reference preset's shank geometry and per-key felt cards.
        let geometry = cfg.hammer_shank.unwrap_or_else(steinway_scale::link_geometry);
        if cfg.compression_series.is_some() && (cfg.felt_pack_hammers || cfg.rt0425_hammer_stiffness) {
            return Err("compression series cannot be combined with another felt card".into());
        }
        if cfg.rt0425_hammer_dissipation && !cfg.rt0425_hammer_stiffness {
            return Err("hammer dissipation R_H requires RT-0425's per-string stiffness K_H".into());
        }
        let felt_pack = if cfg.felt_pack_hammers { Some(hammer_felt::stulov_abel()?) } else { None };
        let mut keys = Vec::with_capacity(courses.len());
        for (ci, c) in courses.iter().enumerate() {
            let pack_hammer = felt_pack.as_ref().map(|card| card.hammer(c.midi)).transpose()?;
            let (law, prony) = if let Some(series) = cfg.compression_series {
                series.material(c.midi, c.felt_thickness_m, c.felt_area_m2)
            } else if let Some(h) = &pack_hammer { h.material(c) }
                else if cfg.rt0425_hammer_dissipation { steinway_scale::hammer_material_rt0425_damped(c) }
                else if cfg.rt0425_hammer_stiffness { steinway_scale::hammer_material_rt0425(c) }
                else { steinway_scale::hammer_material(c) }?;
            let area = c.felt_area_m2 / c.unison as f64;
            // engine.rs `configure_source_hammer_dissipation`: the per-string R_H on this site's area.
            let rate_n_s_m_p = if let Some(h) = &pack_hammer { h.rate_per_string(c) }
                else if cfg.rt0425_hammer_dissipation {
                steinway_scale::hammer_relaxation_rt0425(c.midi)? * area * c.unison as f64 / c.felt_area_m2
            } else { 0.0 };
            let thickness = c.felt_thickness_m;
            let creep = relaxation::Spectrum::from_prony(&prony)?.prepare(area, thickness, dt)?;
            let hammer_mass_kg = pack_hammer.map_or(c.hammer_mass_kg, |h| h.mass_kg);
            let model = shank::Prepared::from_geometry(geometry, hammer_mass_kg, rate)?;
            let rest = model.rest(CATCH_DISTANCE);
            let rest_energy = model.energy(&rest, CATCH_DISTANCE);
            let contacts = (0..c.unison)
                .map(|_| Contact { recession_m: 0., state: law.initial_state(), memory: relaxation::Memory::default(), overlap: -CATCH_DISTANCE, force: 0.0, stored_j: 0.0, enabled: true })
                .collect();
            keys.push(Key {
                midi: c.midi,
                held: false,
                follower: Follower::default(),
                driver_m: None,
                finger: None,
                return_m_s: 0.0,
                engagement: 1.0,
                pad_changed: false,
                latched: false,
                silent: false,
                slot: None,
                model,
                rest,
                rest_energy,
                motion: rest,
                active: false,
                relaxing: false,
                pending_strike: None,
                predicted: None,
                refused: false,
                law,
                creep,
                area,
                rate_n_s_m_p,
                thickness,
                contacts,
                damper: course_dampers[ci].clone(),
                segs: key_segs[ci].clone(),
                last_force: 0.0,
            });
        }
        // The library's time-domain Rayleigh half-space receiver, fed with the
        // static-basis board velocities; the FE surface shapes are projected
        // into that same basis once, here. The acoustic medium is caller-owned
        // on new_with_gas and never reconstructed from a material name.
        // Rayleigh pressure is linear in velocity. Partition only its input
        // columns, never the mechanical system or the physical aperture.
        let receiver = |first: usize, position_m| -> Result<_, String> {
            let n = (r - first).min(MAX_RAYLEIGH_INPUTS);
            let surface: Vec<SurfaceSample> = desc.surface.iter().map(|p| {
                let mut mode_shape = vec![0.0; n];
                for (&q, row) in p.mode_shape.iter().zip(phi_s.chunks_exact(r)) {
                    for (m, &v) in mode_shape.iter_mut().zip(&row[first..first + n]) {
                        *m += q * v;
                    }
                }
                SurfaceSample { position_m: p.position_m, area_m2: p.area_m2, mode_shape }
            }).collect();
            let (mut mic, report) = match &cfg.atmospheric_propagation {
                Some(propagation) => {
                    let (mic, report) = BaffledPressure::new_multirate_gas_differentiating(
                        &surface, n, rate, rate, position_m, &gas, propagation, &mut || false)?;
                    (mic, Some(std::sync::Arc::new(report)))
                }
                None => (BaffledPressure::new_multirate_differentiating(&surface, n, rate, rate,
                    position_m, RayleighMedium::from(&gas))?, None),
            };
            mic.differentiate_pressure()?;
            if cfg.partitioned_receiver { mic.enable_partitioned_fft_fitting(128); }
            Ok((mic, report))
        };
        let (mic, atmospheric_propagation) = receiver(0, cfg.microphone_m)?;
        let partner = if let Some(point) = partner_m {
            Some(Box::new(receiver(0, point)?.0))
        } else { None };
        let mut extra_apertures = Vec::new();
        for first in (MAX_RAYLEIGH_INPUTS..r).step_by(MAX_RAYLEIGH_INPUTS) {
            extra_apertures.push(receiver(first, cfg.microphone_m)?.0);
        }
        let surface_xy = desc.surface.iter().flat_map(|p| [p.position_m[0] as f32, p.position_m[1] as f32]).collect();
        let surface_shapes: Vec<f32> = desc.surface.iter().flat_map(|p| p.mode_shape.iter().map(|x| *x as f32)).collect();
        let n_courses = courses.len();
        let n_segments = segs.len();
        let mut piano = Self {
            acoustic_gas: gas,
            atmospheric_propagation,
            string_materials,
            string_gas_drag_rates,
            r,
            dt,
            courses,
            segs,
            q: vec![0.0; n_total],
            v: vec![0.0; n_total],
            fq: vec![0.0; n_total],
            fv: vec![0.0; n_total],
            m,
            active_coefficients: ActiveCoefficients::with_capacity(
                if cfg.active_coefficients { cfg.max_dynamic_modes.min(n_total) } else { 0 }),
            keys,
            g_st,
            a_st,
            lam_s,
            c_st,
            phi_s,
            phi: identity(r),
            k_phys: vec![0.0; r * r],
            flow: identity(r),
            bz: vec![Zoh::default(); r],
            s_inv: identity(r),
            sd_inv: identity(r),
            single: Single::default(),
            block: 1,
            unobserved: Vec::new(),
            observed: Observed::default(),
            port_gl: Vec::new(),
            port_hsd: Vec::new(),
            port_x: Vec::new(),
            port_y: Vec::new(),
            wmk: Vec::with_capacity(32 * 32),
            wu: Vec::with_capacity(32),
            contact_gl_resp: Vec::with_capacity(32 * 32),
            bq: vec![0.0; r],
            bvel: vec![0.0; r],
            bfq: vec![0.0; r],
            bfv: vec![0.0; r],
            rhs: vec![0.0; r],
            end: vec![0.0; r],
            force_b: vec![0.0; r],
            tmp: vec![0.0; r],
            st_v: vec![0.0; r],
            active: Vec::with_capacity(cfg.max_courses + 1),
            busy: Vec::with_capacity(32),
            pending_on: Vec::with_capacity(32),
            sustain: 0.0,
            sostenuto: false,
            una_corda: false,
            engagement_cached: f64::NAN,
            guides_moving: false,
            mic,
            partner,
            partner_m,
            partner_pa: 0.,
            field: None,
            extra_apertures,
            ledger: Ledger::default(),
            counters: Counters::default(),
            retire_clock: 0,
            unexcited: true,
            board_freq_hz: board.iter().map(|b| b.frequency_hz).collect(),
            board_provenance: desc.board_provenance.clone(),
            exact_low_modes: desc.exact_low_modes.min(r),
            surface_xy,
            surface_shapes,
            c_key: Vec::with_capacity(96),
            c_member: Vec::with_capacity(96),
            c_gap: Vec::with_capacity(96),
            c_force: Vec::with_capacity(96),
            c_h: Vec::with_capacity(96 * 96),
            c_lift: Vec::with_capacity(96),
            c_site: Vec::with_capacity(96),
            c_start: Vec::with_capacity(96),
            pad_cache: vec![None; n_courses],
            shape_cache: vec![None; n_courses],
            last_error: None,
            rebuild_failure_armed: false,
            bank_gl: vec![0.0; bank_courses.len() * r],
            bank: bank_modes,
            bank_courses,
            stretching: stretch_spec.iter().any(Option::is_some),
            stretch_waves_keys,
            stretch_geometry_valid: false,
            stretch_spec,
            stretches: vec![None; n_segments],
            stretch_courses: Vec::new(),
            stretch_rows: Vec::new(),
            stretch_at: Vec::new(),
            stretch_push: Vec::new(),
            cfg,
        };
        piano.rebuild(&[], &[])?;
        Ok(piano)
    }

    pub fn config(&self) -> &Config { &self.cfg }

    /// Set the initial clearances between a common striker and the individual
    /// spans it meets. SI metres along the direction of impact. One face
    /// must be flush with the crown. Recessions move the entire compliant
    /// column and leave its thickness, force law and lever arm unchanged.
    /// Only allowed before the first blow or step, never under load.
    pub fn seat_contacts(&mut self, midi: u8, recessions_m: &[f64]) -> Result<(), String> {
        let ci = self.key_index(midi).ok_or("contact key outside assembly")?;
        let key = &mut self.keys[ci];
        if self.counters.samples != 0 || self.counters.note_ons != 0 || !self.pending_on.is_empty()
            || key.active || key.pending_strike.is_some() {
            return Err("contact seating requires an unplayed assembly".into());
        }
        if recessions_m.len() != key.contacts.len() || !recessions_m.contains(&0.)
            || recessions_m.iter().any(|&x| !(0.0..key.thickness).contains(&x)) {
            return Err("supply one gap per member below column thickness and a flush face".into());
        }
        for (site, &gap) in key.contacts.iter_mut().zip(recessions_m) {
            site.recession_m = gap;
            site.overlap = -CATCH_DISTANCE - gap;
        }
        Ok(())
    }

    pub(crate) fn contact_seating(&self) -> impl Iterator<Item = (u8, Vec<f64>)> + '_ {
        self.keys.iter().filter(|k| k.contacts.iter().any(|c| c.recession_m != 0.))
            .map(|k| (k.midi, k.contacts.iter().map(|c| c.recession_m).collect()))
    }

    /// The actual receiver path; close-microphone configurations can refuse
    /// the requested FFT partition and retain direct convolution.
    pub fn uses_partitioned_receiver(&self) -> bool {
        self.field.is_some() || self.mic.uses_partitioned_fft()
    }
    pub fn board_modes(&self) -> usize { self.r }
    pub fn board_frequencies_hz(&self) -> &[f64] { &self.board_freq_hz }
    pub fn board_provenance(&self) -> &str { &self.board_provenance }
    /// Leading board coordinates that are exact FE eigenmodes.
    pub fn board_exact_low_modes(&self) -> usize { self.exact_low_modes }
    pub fn surface_shapes(&self) -> &[f32] {
        &self.surface_shapes
    }
    pub fn surface_xy(&self) -> &[f32] { &self.surface_xy }
    pub fn courses(&self) -> &[Course] { &self.courses }
    pub fn sounding_keys(&self) -> usize { self.active.len() }
    pub fn dynamic_modes(&self) -> usize { self.active.iter().map(|a| a.modes).sum() }
    /// Silent-string partials the bank carries now (those of sounding segments excluded).
    pub fn bank_modes(&self) -> usize {
        self.bank_courses.iter().flat_map(|c| c.segs.iter()).map(|s| s.end - s.start - s.taken).sum()
    }
    pub fn dynamic_strings(&self) -> usize { self.active.iter().map(|a| a.segs.iter().filter(|s| !s.duplex).count()).sum() }
    pub fn take_error(&mut self) -> Option<String> { self.last_error.take() }
    /// Test hook (frankensim-ahffu): the next rebuild fails just before its
    /// eigensolve, after it has changed the set, as a real failure there would.
    #[doc(hidden)]
    pub fn fail_next_rebuild(&mut self) { self.rebuild_failure_armed = true; }
    pub fn microphone_delay_samples(&self) -> (usize, f64) {
        // A material response has its own FIR support, distinct from travel.
        // Report physical arrival and common numerical latency separately so
        // the filter's dispersion/padding is never counted twice by the host.
        let travel = self.atmospheric_propagation.as_ref().map_or(self.mic.delay_samples.0, |report| {
            report.filters.iter().map(|filter| filter.range_m / report.gas.sound_speed
                * f64::from(self.cfg.sample_rate)).fold(f64::INFINITY, f64::min).floor() as usize
        });
        let first = self.partner.as_ref().map_or(travel, |r| travel.min(r.delay_samples.0));
        (first, self.field.as_ref().map_or_else(|| self.mic.filter_delay_samples(),
            |f| f.filter_delay()))
    }
    pub fn microphone_multiplies(&self) -> usize {
        if let Some(f) = &self.field { return f.products(); }
        self.mic.multiply_adds_per_sample()
            + self.partner.as_ref().map_or(0, |r| r.multiply_adds_per_sample())
            + self.extra_apertures.iter().map(BaffledPressure::multiply_adds_per_sample).sum::<usize>()
    }
    pub fn total_strings(&self) -> usize { self.segs.iter().filter(|s| !s.duplex).count() }
    pub fn table_modes(&self) -> usize { self.q.len() }

    fn key_index(&self, midi: u8) -> Option<usize> { self.courses.iter().position(|c| c.midi == midi) }

    /// Change quality limits. Applies to keys that start sounding afterwards.
    pub fn set_quality(&mut self, course_mode_budget: usize, partial_band_hz: f64, max_dynamic_modes: usize) -> Result<(), String> {
        if course_mode_budget == 0 || max_dynamic_modes == 0 || !partial_band_hz.is_finite() || partial_band_hz <= 0.0
            || partial_band_hz > 0.45 * f64::from(self.cfg.sample_rate) {
            return Err("invalid quality limits".into());
        }
        self.cfg.course_mode_budget = course_mode_budget;
        self.cfg.partial_band_hz = partial_band_hz;
        self.cfg.max_dynamic_modes = max_dynamic_modes;
        Ok(())
    }

    pub fn set_sustain(&mut self, value: f64) -> Result<(), String> {
        if !value.is_finite() || !(0.0..=1.0).contains(&value) {
            return Err("sustain must lie in [0,1]".into());
        }
        self.sustain = value;
        Ok(())
    }
    pub fn sustain(&self) -> f64 { self.sustain }

    /// Sostenuto pedal (engine.rs `set_sostenuto`). Pressing it latches the dampers of
    /// every key held down at that moment, and of every key while the sustain pedal is
    /// fully down (the rod catches dampers raised by either); keys pressed later are not
    /// caught. A free key has no damper for the rod to catch. Releasing it lets every
    /// latched damper fall.
    pub fn set_sostenuto(&mut self, on: bool) {
        if on && !self.sostenuto {
            let raised = self.sustain >= 1.0;
            for key in &mut self.keys {
                key.latched = key.damper.is_some() && (key.held || raised);
            }
        }
        if !on {
            for key in &mut self.keys {
                key.latched = false;
            }
        }
        self.sostenuto = on;
        self.guides_moving = true;
    }
    pub fn sostenuto(&self) -> bool { self.sostenuto }
    /// With una corda down, subsequent note-ons strike max(unison - 1, 1) strings.
    /// A queued or in-flight strike keeps the hammer position it started with.
    pub fn set_una_corda(&mut self, on: bool) { self.una_corda = on; }
    pub fn una_corda(&self) -> bool { self.una_corda }

    /// Partial counts (speaking, duplex) granted to a course by the budget.
    /// Both follow the partial band. When the budget (or the table ceiling)
    /// cuts the speaking strings short, the duplex segments stop at the same
    /// frequency, so a key never keeps aliquot partials above its own top.
    fn grant(&self, ci: usize) -> (usize, usize) {
        let key = &self.keys[ci];
        let speaking: Vec<&Seg> = key.segs.iter().map(|&s| &self.segs[s]).filter(|s| !s.duplex).collect();
        let duplex: Vec<&Seg> = key.segs.iter().map(|&s| &self.segs[s]).filter(|s| s.duplex).collect();
        let band = TAU * self.cfg.partial_band_hz;
        let s0 = speaking[0];
        let in_band = |seg: &Seg, limit: f64| self.m.omega[seg.off..seg.off + seg.n_max].iter().take_while(|w| **w <= limit).count();
        let n_band = speaking.iter().map(|s| in_band(s, band)).min().unwrap_or(1).max(1);
        // The table itself is band-limited unless it hit the partial ceiling.
        let table_capped = speaking.iter().any(|s| s.n_max >= self.cfg.max_partials);
        let mut n = n_band;
        loop {
            let cut = n < n_band || (table_capped && n == s0.n_max);
            let limit = if cut { self.m.omega[s0.off + n - 1].min(band) } else { band };
            let d = if self.cfg.duplex { duplex.iter().map(|s| in_band(s, limit)).min().unwrap_or(0) } else { 0 };
            let total = speaking.len() * n + duplex.len() * d;
            if total <= self.cfg.course_mode_budget || n == 1 {
                return (n, d);
            }
            n -= 1;
        }
    }

    fn make_aseg(&mut self, si: usize, n: usize) -> ASeg {
        let seg = &self.segs[si];
        let off = seg.off;
        let m = &self.m;
        let (mut beta2, mut mek, mut w_schur, mut loss_w, mut sum_c4) = (0.0, 0.0, 0.0, 0.0, 0.0);
        let (mut hammer_lift, mut lift_bq, mut cdiag) = (seg.strike_fraction, 0.0, 0.0);
        for k in off..off + n {
            let a = 2.0 * m.ha[k];
            beta2 += m.beta[k] * m.beta[k];
            mek += m.w2[k] * m.beta[k] * m.beta[k];
            w_schur += 0.25 * a * a * m.bq[k];
            loss_w += m.lw[k];
            sum_c4 += m.c4[k];
            hammer_lift -= m.hs[k] * m.beta[k];
            lift_bq += 0.5 * a * m.bq[k] * m.hs[k];
            cdiag += m.bq[k] * m.hs[k] * m.hs[k];
        }
        // A bank tail is already represented by modal mass. The residual
        // chord belongs to the retained union, even under a small active grant.
        let tail_beta2: f64 = if seg.bank_n > n {
            m.beta[off + n..off + seg.bank_n].iter().map(|b| b * b).sum()
        } else { 0.0 };
        let residual_mass = seg.endpoint_mass - beta2 - tail_beta2;
        let endpoint_drag = seg.mass_rate * residual_mass + seg.strain_time * seg.t_over_l;
        let half = 0.25 * self.dt;
        loss_w += half * endpoint_drag;
        let mut pad = Vec::new();
        if let Some(damper) = self.keys[seg.course].damper.as_ref().filter(|_| !seg.duplex) {
            let ci = seg.course;
            if self.pad_cache[ci].as_ref().is_none_or(|(count, _)| *count != n) {
                // Shared physical stations: y = phi*z + (x/L - sum(phi*beta))*b.
                let count = damper.fractions.len();
                let root = det::sqrt(seg.modal_mass_kg);
                let mut points = Vec::with_capacity(count);
                for &fraction in &damper.fractions {
                    let shape: Vec<f64> = (1..=n).map(|p| det::sin(p as f64 * PI * fraction) / root).collect();
                    let lift = fraction - shape.iter().zip(&m.beta[off..off + n]).map(|(g, b)| g * b).sum::<f64>();
                    let norm_string = shape.iter().map(|g| g * g).sum::<f64>();
                    points.push((shape, lift, norm_string));
                }
                self.pad_cache[ci] = Some((n, points));
            }
            if let Some((_, points)) = &self.pad_cache[ci] {
                pad = points.iter().map(|(shape, lift, norm_string)| PadPoint {
                    shape: shape.clone(), lift: *lift, norm_string: *norm_string, coef: 0.0, norm: 0.0,
                }).collect();
            }
        }
        let (pad_pack, pad_gram) = pack_pads(&pad, n);
        ASeg {
            coeff: 0,
            coeff_mode: 0,
            #[cfg(target_arch = "wasm32")]
            pair: self.segs[si].pair,
            seg: si, off, n, duplex: self.segs[si].duplex, member: self.segs[si].member, beta2, mek, w_schur, loss_w, sum_c4,
            endpoint_drag, hammer_lift, lift_total: hammer_lift + lift_bq, cdiag, pad, pad_pack, pad_gram, shared_bank_pad: false,
            owed: false, owe: [0.0; 4], dn: [0.0; 4], force: 0.0, src: 0.0,
        }
    }

    /// Cold change of the dynamic string set: retire `(slot, segment)` pairs
    /// (`usize::MAX` = the whole key), give `activate` keys their missing
    /// strings, re-diagonalize the loaded board and carry the physical board
    /// motion across. Energy-continuous for activation; the relative energy of
    /// retired strings goes to `ledger.retired_j`.
    ///
    /// All or nothing (frankensim-ahffu): the fallible steps (eigensolve, band
    /// check, flows, Schur inverses) run after the set, the slots and the string
    /// state have changed, so a failure restores every state the change touched.
    /// The engine keeps stepping the old set and the caller refuses the strikes.
    fn rebuild(&mut self, activate: &[usize], retire: &[(usize, usize)]) -> Result<(), String> {
        // Owed damper flows settle first either way: the same motion, kept on failure.
        self.settle_damp();
        // The waiting rows are in the basis that ends here.
        self.observe_pending();
        // Named fields, so a restore cannot swap two same-typed states.
        struct Saved {
            active: Vec<ACourse>, slots: Vec<Option<usize>>, q: Vec<f64>, v: Vec<f64>, bq: Vec<f64>, bvel: Vec<f64>,
            phi: Vec<f64>, k_phys: Vec<f64>, flow: Vec<f64>, bz: Vec<Zoh>, s_inv: Vec<f64>, sd_inv: Vec<f64>,
            wmk: Vec<f64>, wu: Vec<f64>, contact_gl_resp: Vec<f64>, ledger: Ledger, counters: Counters,
            bank: Vec<BankMode>, bank_courses: Vec<BankCourse>, bank_gl: Vec<f64>,
            stretches: Vec<Option<Box<Stretch>>>, stretch_courses: Vec<usize>,
            stretch_rows: Vec<f64>, stretch_at: Vec<f64>, stretch_geometry_valid: bool,
        }
        let saved = Saved {
            active: self.active.clone(), slots: self.keys.iter().map(|key| key.slot).collect(),
            q: self.q.clone(), v: self.v.clone(), bq: self.bq.clone(), bvel: self.bvel.clone(),
            phi: self.phi.clone(), k_phys: self.k_phys.clone(), flow: self.flow.clone(), bz: self.bz.clone(),
            s_inv: self.s_inv.clone(), sd_inv: self.sd_inv.clone(), wmk: self.wmk.clone(), wu: self.wu.clone(),
            contact_gl_resp: self.contact_gl_resp.clone(), ledger: self.ledger, counters: self.counters,
            bank: self.bank.clone(), bank_courses: self.bank_courses.clone(), bank_gl: self.bank_gl.clone(),
            stretches: self.stretches.clone(), stretch_courses: self.stretch_courses.clone(),
            stretch_rows: self.stretch_rows.clone(), stretch_at: self.stretch_at.clone(),
            stretch_geometry_valid: self.stretch_geometry_valid,
        };
        let result = self.rebuild_in_place(activate, retire);
        if result.is_err() {
            let Saved {
                active, slots, q, v, bq, bvel, phi, k_phys, flow, bz, s_inv, sd_inv, wmk, wu, contact_gl_resp, ledger, counters,
                bank, bank_courses, bank_gl, stretches, stretch_courses, stretch_rows, stretch_at, stretch_geometry_valid,
            } = saved;
            self.bank = bank;
            self.bank_courses = bank_courses;
            self.bank_gl = bank_gl;
            self.stretches = stretches;
            self.stretch_courses = stretch_courses;
            self.stretch_push.resize(stretch_at.len(), 0.0);
            self.stretch_rows = stretch_rows;
            self.stretch_at = stretch_at;
            self.stretch_geometry_valid = stretch_geometry_valid;
            for (key, slot) in self.keys.iter_mut().zip(slots) {
                key.slot = slot;
            }
            self.active = active;
            self.q = q;
            self.v = v;
            self.bq = bq;
            self.bvel = bvel;
            self.phi = phi;
            self.k_phys = k_phys;
            self.flow = flow;
            self.bz = bz;
            self.s_inv = s_inv;
            self.sd_inv = sd_inv;
            self.wmk = wmk;
            self.wu = wu;
            self.contact_gl_resp = contact_gl_resp;
            self.ledger = ledger;
            self.counters = counters;
        }
        self.single.store(self.r, &self.flow, &self.phi, &self.phi_s);
        result
    }

    /// Board velocities after half a step of the board's own damping, in `tmp`.
    fn damp_board(&mut self) {
        if !self.single.decay(&self.bvel, &mut self.tmp) {
            symmetric_matvec(&self.flow, &self.bvel, &mut self.tmp);
        }
    }

    fn rebuild_in_place(&mut self, activate: &[usize], retire: &[(usize, usize)]) -> Result<(), String> {
        self.contact_gl_resp.clear();
        let r = self.r;
        // Physical board motion (static coordinates) before the basis changes.
        let mut qs = vec![0.0; r];
        let mut vs = vec![0.0; r];
        matvec(&self.phi, &self.bq, &mut qs);
        matvec(&self.phi, &self.bvel, &mut vs);
        // Retiring a prefix may remove transverse coordinates before its nonlinear
        // owner is projected. Save that owner's physical energy before clearing them.
        // Unchanged unions do not rebuild or touch their axial/drive histories.
        let mut projected_extension: Vec<Option<(f64, f64)>> = if self.stretching {
            vec![None; self.segs.len()]
        } else { Vec::new() };
        // Where each segment's partials sit in the silent-string bank, if anywhere.
        let mut bank_of: Vec<Option<(usize, usize)>> = vec![None; self.segs.len()];
        for (bi, course) in self.bank_courses.iter().enumerate() {
            if course.port != course.ci { continue; }
            for (j, seg) in course.segs.iter().enumerate() {
                bank_of[seg.seg] = Some((bi, j));
            }
        }
        for &(slot, which) in retire {
            let ci = self.active[slot].ci;
            let g = &self.g_st[ci * r..(ci + 1) * r];
            let b = dot(g, &qs);
            let bdot = dot(g, &vs);
            let axial_bridge = dot(&self.a_st[ci * r..(ci + 1) * r], &qs);
            let ac = &mut self.active[slot];
            let mut kept = Vec::with_capacity(ac.segs.len());
            for s in ac.segs.drain(..) {
                if which != usize::MAX && s.seg != which {
                    kept.push(s);
                    continue;
                }
                // Bank partials keep the same q/v entries; only their owner changes.
                let (mut handed, mut handed_beta2) = (0, 0.0);
                if let Some((bi, j)) = bank_of[s.seg] {
                    let course = &mut self.bank_courses[bi];
                    let seg = &mut course.segs[j];
                    for m in &self.bank[seg.start..seg.start + seg.taken] {
                        handed_beta2 += m.beta * m.beta;
                    }
                    handed = seg.taken;
                    seg.taken = 0;
                }
                let range = s.off..s.off + s.n;
                let mut e = 0.0;
                for k in range.clone().skip(handed) {
                    let x = self.q[k] - self.m.beta[k] * b;
                    e += 0.5 * self.v[k] * self.v[k] + 0.5 * self.m.w2[k] * x * x;
                }
                // Its chord keeps following the bridge: that kinetic energy stays.
                let linear_removed = e - 0.5 * (s.beta2 - handed_beta2) * bdot * bdot;
                if let Some(st) = self.stretches[s.seg].as_deref()
                    && self.segs[s.seg].bank_n != st.transverse_modes() {
                    let retained = s.off..s.off + st.transverse_modes();
                    projected_extension[s.seg] = Some((st.stored(&self.q[retained.clone()],
                        &self.m.beta[retained], b, self.segs[s.seg].orient_axial(axial_bridge)), linear_removed));
                } else {
                    self.ledger.retired_j += linear_removed;
                }
                self.q[s.off + handed..range.end].fill(0.0);
                self.v[s.off + handed..range.end].fill(0.0);
                self.counters.retirements += 1;
            }
            ac.segs = kept;
        }
        if self.active.iter().any(|ac| ac.segs.is_empty()) {
            for ac in &self.active {
                self.keys[ac.ci].slot = None;
            }
            self.active.retain(|ac| !ac.segs.is_empty());
            for (slot, ac) in self.active.iter().enumerate() {
                self.keys[ac.ci].slot = Some(slot);
            }
        }
        for &ci in activate {
            let (n, d) = self.grant(ci);
            let (b, bdot) = {
                let g = &self.g_st[ci * r..(ci + 1) * r];
                (dot(g, &qs), dot(g, &vs))
            };
            let present: Vec<usize> = match self.keys[ci].slot {
                Some(slot) => self.active[slot].segs.iter().map(|s| s.seg).collect(),
                None => Vec::new(),
            };
            let wanted: Vec<(usize, usize)> = self.keys[ci].segs.iter()
                .map(|&si| (si, if self.segs[si].duplex { d } else { n }))
                .filter(|(si, count)| *count > 0 && !present.contains(si))
                .collect();
            let mut fresh = Vec::with_capacity(wanted.len());
            for (si, count) in wanted {
                fresh.push(self.make_aseg(si, count));
            }
            // A string joins at rest RELATIVE to its chord: q_n = 0, so
            // z_n = beta_n*b. Kinetic and potential energy are continuous.
            // Partials the silent-string bank carried join with their own state.
            for s in &fresh {
                let mut handed = 0;
                if let Some((bi, j)) = bank_of[s.seg] {
                    let seg = &mut self.bank_courses[bi].segs[j];
                    seg.taken = (seg.end - seg.start).min(s.n);
                    handed = seg.taken;
                }
                for k in s.off + handed..s.off + s.n {
                    self.q[k] = self.m.beta[k] * b;
                    self.v[k] = self.m.beta[k] * bdot;
                }
            }
            match self.keys[ci].slot {
                Some(slot) => {
                    let ac = &mut self.active[slot];
                    ac.segs.extend(fresh);
                    ac.segs.sort_by_key(|s| s.seg);
                }
                None => {
                    self.keys[ci].slot = Some(self.active.len());
                    self.active.push(ACourse {
                        ci, segs: fresh, gl: vec![0.0; r], al: vec![0.0; r], resp: vec![0.0; r], hsd: vec![0.0; r], wy: vec![0.0; r], bm: 0.0, gl_norm2: 0.0, modes: 0, b0: 0.0,
                        damped_now: false, age: 0, shape_n: 0, shape_off: 0,
                    });
                }
            }
        }
        // Nonlinear motion belongs to the physical retained union. A smaller
        // active grant can leave a bank tail, and retirement can leave axial
        // resonance in an entirely sympathetic string. A string that retains no
        // transverse partial still holds its supports lengthwise, so its owner
        // stays: dropping it would switch that spring off at retirement and on
        // again at the next strike.
        if self.stretching {
            let mut retained: Vec<usize> = self.segs.iter().map(|s| s.bank_n).collect();
            for ac in &self.active {
                for s in &ac.segs {
                    retained[s.seg] = retained[s.seg].max(s.n);
                }
            }
            for (si, n) in retained.into_iter().enumerate() {
                let seg = &self.segs[si];
                let Some((material, waves)) = self.stretch_spec[seg.course] else { continue; };
                let old = self.stretches[si].as_deref();
                let old_n = old.map_or(0, Stretch::transverse_modes);
                if old.is_some() && n == old_n && projected_extension[si].is_none() {
                    continue;
                }
                let b = dot(&self.g_st[seg.course * r..(seg.course + 1) * r], &qs);
                let axial = seg.orient_axial(dot(&self.a_st[seg.course * r..(seg.course + 1) * r], &qs));
                let before = projected_extension[si].map(|(energy, _)| energy).unwrap_or_else(|| old.map_or(0.0, |st| {
                    let range = seg.off..seg.off + old_n;
                    st.stored(&self.q[range.clone()], &self.m.beta[range], b, axial)
                }));
                let density = self.courses[seg.course].linear_density_kg_m;
                let mut replacement = Stretch::new(material, waves, seg.length_m, density,
                    seg.tension_n, n, self.cfg.sample_rate)?;
                let range = seg.off..seg.off + n;
                let start_dormant = old.is_none()
                    && self.cfg.stretch_dormancy_ratio > 0.0
                    && replacement.strain_ratio(&self.q[range.clone()], &self.m.beta[range.clone()], b)
                        < self.cfg.stretch_dormancy_ratio;
                if start_dormant {
                    replacement.set_dormant(axial);
                } else {
                    replacement.reproject_from(old, &self.q[range.clone()], &self.m.beta[range.clone()], b, axial)?;
                }
                let after = replacement.stored(&self.q[range.clone()], &self.m.beta[range], b, axial);
                if !before.is_finite() || !after.is_finite() {
                    return Err(format!("key {}: string extension projection energy is unresolved", self.courses[seg.course].midi));
                }
                if projected_extension[si].is_some() || n < old_n {
                    // Cross terms can make the extension energy increase when a
                    // transverse component is removed. Classify the TOTAL physical
                    // storage change, including the removed linear mode/chord part.
                    let removed = projected_extension[si].map_or(0.0, |(_, linear)| linear)
                        + before - after;
                    if !removed.is_finite() {
                        return Err("string projection energy change is not representable".into());
                    }
                    if removed >= 0.0 {
                        self.ledger.retired_j += removed;
                    } else {
                        self.ledger.coupling_j -= removed;
                    }
                } else {
                    // Adding zero-relative-motion transverse modes normally leaves
                    // storage unchanged. Any newly introduced extension storage is
                    // numerical reduction work, never physical damping or a strike.
                    self.ledger.coupling_j += after - before;
                }
                self.stretches[si] = Some(Box::new(replacement));
            }
            self.stretch_courses = self.keys.iter().enumerate().filter_map(|(ci, key)|
                key.segs.iter().any(|&si| self.stretches[si].is_some()).then_some(ci)).collect();
            self.stretch_geometry_valid = false;
        }
        // Per-key bookkeeping (display shape table is populated lazily in snapshot()).
        for slot in 0..self.active.len() {
            let ac = &mut self.active[slot];
            for s in &mut ac.segs {
                s.shared_bank_pad = bank_of[s.seg].is_some_and(|(bi, j)| {
                    let seg = &self.bank_courses[bi].segs[j];
                    seg.taken < seg.end - seg.start
                });
            }
            ac.modes = ac.segs.iter().map(|s| s.n).sum();
            match ac.segs.iter().find(|s| !s.duplex).map(|s| (s.n, s.off)) {
                Some((n, off)) => {
                    ac.shape_n = n;
                    ac.shape_off = off;
                }
                None => {
                    ac.shape_n = 0;
                    ac.shape_off = 0;
                }
            }
        }
        // Loaded board pencil of the CURRENT dynamic set, in the static basis:
        // a sounding string trades its chord mass for modal mass (-beta^2) and
        // adds its modal endpoint stiffness sum(w^2 beta^2).
        let mut mass = identity(r);
        let mut k_loaded = vec![0.0; r * r];
        for i in 0..r {
            k_loaded[i * r + i] = self.lam_s[i];
        }
        for ac in &self.active {
            let g = &self.g_st[ac.ci * r..(ac.ci + 1) * r];
            let beta2: f64 = ac.segs.iter().map(|s| s.beta2).sum();
            let mek: f64 = ac.segs.iter().map(|s| s.mek).sum();
            for i in 0..r {
                for j in 0..r {
                    mass[i * r + j] -= beta2 * g[i] * g[j];
                    k_loaded[i * r + j] += mek * g[i] * g[j];
                }
            }
        }
        // Bank tails load the same pencil. Their conservative and loss Schur
        // contributions use precisely these retained modes, once each.
        for course in &mut self.bank_courses {
            let (mut beta2, mut mek) = (0.0, 0.0);
            course.modes = 0;
            course.w_schur = 0.0;
            course.loss_w = 0.0;
            course.sum_c4 = 0.0;
            course.endpoint_drag = 0.0;
            for seg in &course.segs {
                for (j, m) in self.bank[seg.start..seg.end].iter().enumerate().skip(seg.taken) {
                    beta2 += m.beta * m.beta;
                    mek += m.w2 * m.beta * m.beta;
                    let k = self.segs[seg.seg].off + j;
                    let a = 2.0 * self.m.ha[k];
                    course.w_schur += 0.25 * a * a * self.m.bq[k];
                    course.loss_w += self.m.lw[k];
                    course.sum_c4 += self.m.c4[k];
                    course.modes += 1;
                }
                if seg.taken == 0 {
                    // A sounding prefix already owns its union's residual chord
                    // in make_aseg. A bank-only string carries it here instead.
                    let source = &self.segs[seg.seg];
                    let retained_mass: f64 = self.bank[seg.start..seg.end].iter()
                        .map(|m| m.beta * m.beta).sum();
                    course.endpoint_drag += source.mass_rate * (source.endpoint_mass - retained_mass)
                        + source.strain_time * source.t_over_l;
                }
            }
            course.loss_w += 0.25 * self.dt * course.endpoint_drag;
            if beta2 == 0.0 {
                continue;
            }
            let g = &self.g_st[course.port * r..(course.port + 1) * r];
            for i in 0..r {
                for j in 0..r {
                    mass[i * r + j] -= beta2 * g[i] * g[j];
                    k_loaded[i * r + j] += mek * g[i] * g[j];
                }
            }
        }
        if std::mem::take(&mut self.rebuild_failure_armed) {
            return Err("injected rebuild failure".into());
        }
        let (lambda, phi) = crate::dense::eigh_gen(&k_loaded, &mass, r)?;
        let band = 0.45 * f64::from(self.cfg.sample_rate);
        if lambda.iter().any(|l| !l.is_finite() || *l <= 0.0 || l.sqrt() / TAU > band) {
            return Err("loaded soundboard mode unresolved or above output band".into());
        }
        self.phi = phi;
        let ports = 2 * self.stretch_courses.len();
        self.stretch_rows.resize(ports * r, 0.0);
        self.stretch_at.resize(ports, 0.0);
        self.stretch_push.resize(ports, 0.0);
        for (&ci, rows) in self.stretch_courses.iter().zip(self.stretch_rows.chunks_exact_mut(2 * r)) {
            let (transverse, axial) = rows.split_at_mut(r);
            matvec_into_row(&self.g_st[ci * r..(ci + 1) * r], &self.phi, r, transverse);
            matvec_into_row(&self.a_st[ci * r..(ci + 1) * r], &self.phi, r, axial);
        }
        for (bi, course) in self.bank_courses.iter_mut().enumerate() {
            let g = &self.g_st[course.port * r..(course.port + 1) * r];
            matvec_into_row(g, &self.phi, r, &mut self.bank_gl[bi * r..(bi + 1) * r]);
            let gl = &self.bank_gl[bi * r..(bi + 1) * r];
            course.gl_norm2 = dot(gl, gl);
        }
        // New loaded coordinates of the same physical motion: Phi^T M x.
        let mut mq = vec![0.0; r];
        let mut mv = vec![0.0; r];
        matvec(&mass, &qs, &mut mq);
        matvec(&mass, &vs, &mut mv);
        matvec_into_row(&mq, &self.phi, r, &mut self.bq);
        matvec_into_row(&mv, &self.phi, r, &mut self.bvel);
        // Phi^T K_end Phi for the energy books (K_end = diag(lam_s) excludes the
        // modal endpoint stiffness, which lives in the string potential), and
        // Phi^T C Phi, the physical board damping in the loaded basis.
        let mut weighted = self.phi.clone();
        for (row, l) in weighted.chunks_exact_mut(r).zip(&self.lam_s) {
            for x in row {
                *x *= l;
            }
        }
        self.k_phys = crate::dense::symmetric_congruence(&self.phi, &weighted, r);
        let mut c = crate::dense::symmetric_congruence(&self.phi, &crate::dense::product(&self.c_st, &self.phi, r), r);
        for x in &mut c {
            *x *= 0.5 * self.dt;
        }
        // Exact half-step flow exp(-C dt/2) of that damping.
        self.flow = crate::dense::exp_neg_small(&c, r)?;
        let board_omega: Vec<f64> = lambda.iter().map(|l| l.sqrt()).collect();
        self.bz = zoh_probe(self.cfg.sample_rate, &board_omega)?;
        // Bridge rows in the loaded basis, coupling Schur and loss Schur.
        let mut schur = vec![0.0; r * r];
        for i in 0..r {
            schur[i * r + i] = 1.0 / self.bz[i].bq;
        }
        let mut loss_schur = identity(r);
        for (bi, course) in self.bank_courses.iter().enumerate() {
            let gl = &self.bank_gl[bi * r..(bi + 1) * r];
            for i in 0..r {
                for j in 0..r {
                    schur[i * r + j] -= course.w_schur * gl[i] * gl[j];
                    loss_schur[i * r + j] += course.loss_w * gl[i] * gl[j];
                }
            }
        }
        for ac in &mut self.active {
            let g = &self.g_st[ac.ci * r..(ac.ci + 1) * r];
            let a = &self.a_st[ac.ci * r..(ac.ci + 1) * r];
            matvec_into_row(g, &self.phi, r, &mut ac.gl);
            matvec_into_row(a, &self.phi, r, &mut ac.al);
            ac.gl_norm2 = dot(&ac.gl, &ac.gl);
            let w: f64 = ac.segs.iter().map(|s| s.w_schur).sum();
            let lw: f64 = ac.segs.iter().map(|s| s.loss_w).sum();
            for i in 0..r {
                for j in 0..r {
                    schur[i * r + j] -= w * ac.gl[i] * ac.gl[j];
                    loss_schur[i * r + j] += lw * ac.gl[i] * ac.gl[j];
                }
            }
        }
        self.s_inv = crate::dense::spd_inverse(&schur, r, "bridge Schur complement")?;
        self.sd_inv = crate::dense::spd_inverse(&loss_schur, r, "string-loss Schur complement")?;
        for (bi, course) in self.bank_courses.iter_mut().enumerate() {
            matvec(&self.sd_inv, &self.bank_gl[bi * r..(bi + 1) * r], &mut course.hsd);
        }
        for ac in &mut self.active {
            matvec(&self.s_inv, &ac.gl, &mut ac.resp);
            matvec(&self.sd_inv, &ac.gl, &mut ac.hsd);
            for ((y, g), z) in ac.wy.iter_mut().zip(&ac.gl).zip(&self.bz) {
                *y = z.bq * g;
            }
        }
        // With the bank disabled, retain the existing active-only Woodbury
        // application, S = D - G W G^T. The full bank uses the same prepared
        // board-sized S^-1 directly; no dense all-partial operator is formed.
        // The capacitance I - W^1/2 G^T D^-1 G W^1/2 is SPD exactly when S is.
        let k = self.active.len();
        let ws: Vec<f64> = self.active.iter().map(|ac| ac.segs.iter().map(|s| s.w_schur).sum::<f64>().sqrt()).collect();
        let mut cap = identity(k);
        for a in 0..k {
            for b in 0..k {
                cap[a * k + b] -= ws[a] * dot(&self.active[a].gl, &self.active[b].wy) * ws[b];
            }
        }
        let cap_inv = if k > 0 { crate::dense::spd_inverse(&cap, k, "bridge Schur capacitance")? } else { Vec::new() };
        self.wmk.clear();
        for a in 0..k {
            for b in 0..k {
                self.wmk.push(ws[a] * cap_inv[a * k + b] * ws[b]);
            }
        }
        self.wu.clear();
        self.wu.resize(k, 0.0);
        // The same dots solve_contacts formed every contact step, formed once.
        for a in 0..k {
            for b in 0..k {
                self.contact_gl_resp.push(dot(&self.active[a].gl, &self.active[b].resp));
            }
        }
        self.port_gl.clear();
        self.port_hsd.clear();
        for ac in &self.active {
            self.port_gl.extend_from_slice(&ac.gl);
            self.port_hsd.extend_from_slice(&ac.hsd);
        }
        for (bi, course) in self.bank_courses.iter().enumerate().filter(|(_, course)| course.modes != 0) {
            self.port_gl.extend_from_slice(&self.bank_gl[bi * r..(bi + 1) * r]);
            self.port_hsd.extend_from_slice(&course.hsd);
        }
        let ports = self.port_gl.len() / r;
        self.port_x.clear();
        self.port_x.resize(ports, 0.0);
        self.port_y.clear();
        self.port_y.resize(ports, 0.0);
        self.engagement_cached = f64::NAN; // pad coefficients depend on gl
        if self.cfg.active_coefficients {
            let cache = &mut self.active_coefficients;
            cache.pre.clear(); cache.fin.clear(); cache.hit.clear();
            cache.c1.clear(); cache.c2.clear(); cache.c3.clear();
            cache.cross.clear();
            for course in &mut self.active {
                for segment in &mut course.segs {
                    let records = recs(segment);
                    let modes = segment.off..segment.off + segment.n;
                    segment.coeff = cache.pre.len();
                    segment.coeff_mode = cache.c1.len();
                    cache.pre.extend_from_slice(&self.m.pre[records.clone()]);
                    cache.fin.extend_from_slice(&self.m.fin[records.clone()]);
                    cache.hit.extend_from_slice(&self.m.hit[records]);
                    cache.c1.extend_from_slice(&self.m.c1[modes.clone()]);
                    cache.c2.extend_from_slice(&self.m.c2[modes.clone()]);
                    cache.cross.extend_from_slice(&self.m.cross[modes.clone()]);
                    cache.c3.extend_from_slice(&self.m.c3[modes]);
                }
            }
        }
        self.counters.rebuilds += 1;
        Ok(())
    }

    /// Apply every owed post-half damper flow to `v` (before a cold change of
    /// the dynamic set reads or rewrites it).
    fn settle_damp(&mut self) {
        for ac in &mut self.active {
            for s in &mut ac.segs {
                if s.owed {
                    settle_owed(s, &mut self.v[s.off..s.off + s.n]);
                    s.owed = false;
                }
            }
        }
    }

    /// A segment's string velocities as the mechanics define them: `v` plus
    /// any owed post-half damper flow, applied as `settle_owed` would (for
    /// readers that must not change the state, e.g. the display snapshot).
    fn seg_velocity(&self, s: &ASeg) -> std::borrow::Cow<'_, [f64]> {
        let v = &self.v[s.off..s.off + s.n];
        if !s.owed {
            return std::borrow::Cow::Borrowed(v);
        }
        let mut w = v.to_vec();
        settle_owed(s, &mut w);
        std::borrow::Cow::Owned(w)
    }

    /// Relative (chord-following removed) energy of one dynamic string [J].
    fn segment_energy(&self, s: &ASeg, b: f64, bdot: f64) -> f64 {
        let mut e = 0.0;
        let vel = self.seg_velocity(s);
        for (k, v) in (s.off..s.off + s.n).zip(vel.iter()) {
            let x = self.q[k] - self.m.beta[k] * b;
            let u = v - self.m.beta[k] * bdot;
            e += 0.5 * u * u + 0.5 * self.m.w2[k] * x * x;
        }
        // Axial motion is not counted: its owner outlives retirement, also where
        // no sympathetic partial of the string is retained.
        e
    }
    /// Relative energy of all dynamic strings of a sounding key [J].
    fn relative_energy(&self, ac: &ACourse) -> f64 {
        let b = dot(&ac.gl, &self.bq);
        let bdot = dot(&ac.gl, &self.bvel);
        ac.segs.iter().map(|s| self.segment_energy(s, b, bdot)).sum()
    }

    fn is_damped(&self, ac: &ACourse) -> bool {
        self.keys[ac.ci].damper.is_some() && !self.lifted(ac.ci)
    }

    /// The key or a pedal holds this course's dampers up (whether or not it has any).
    fn lifted(&self, ci: usize) -> bool {
        let key = &self.keys[ci];
        if self.cfg.damper_guide.is_some() && key.damper.is_some() {
            return key.engagement == 0.0;
        }
        key.held || key.latched || self.sustain >= 1.0
    }

    /// A live contraction. Keep the lever and fingertip state after let-off
    /// so that an early release can intercept the descending key.
    pub fn press_key(&mut self, midi: u8, digit: usize, effort: f64) -> Result<crate::touch::Throw, String> {
        self.articulate(midi, digit, crate::touch::Intent::Effort(effort), crate::touch::Approach::Natural)
    }

    /// Start at the key surface with the chosen fingertip momentum.
    /// Actual key-up remains independent and can interrupt this motion.
    pub fn articulate(&mut self, midi: u8, digit: usize, intent: crate::touch::Intent, approach: crate::touch::Approach)
        -> Result<crate::touch::Throw, String> {
        self.cfg.damper_guide.ok_or("a physical press needs guided returns")?;
        let ci = self.key_index(midi).ok_or("key is not present in the scale")?;
        let key = &self.keys[ci];
        // A second owner can press a held key without a release packet.
        // Only a released finger supplies a physical return to intercept.
        let returning = if key.held { None } else { key.finger.as_ref() };
        let (blow, motion) = crate::touch::LeverMotion::down(
            midi, digit, intent, self.courses[ci].hammer_mass_kg, approach, returning)?;
        self.note_on(midi, blow.hammer_m_s)?;
        self.keys[ci].finger = Some(motion);
        Ok(blow)
    }

    /// Reference-point travel of an interactive lever. A raw hammer
    /// command or silent hold specifies only the two limiting positions.
    pub fn key_dip_m(&self, midi: u8) -> Option<f64> {
        let k = &self.keys[self.key_index(midi)?];
        Some(k.finger.as_ref().map_or(if k.held { 0.010 } else { 0. }, |f| f.dip()))
    }

    /// Actual accepted contact steps up to and including jack escape.
    /// This is the attack that launched the current hammer, not a replay
    /// computed from the velocity of a subsequently arriving MIDI event.
    pub fn finger_attack(&self, midi: u8) -> Option<&[crate::touch::TouchSample]> {
        Some(&self.keys[self.key_index(midi)?].finger.as_ref()?.attack)
    }

    /// The same moving key that drives the damper, including withdrawal.
    /// Raw velocity inputs and silent key commands have no digit to report.
    pub fn finger_contact(&self, midi: u8) -> Option<crate::touch::TouchSample> {
        Some(self.keys[self.key_index(midi)?].finger.as_ref()?.contact())
    }

    /// Post-escapement hammer velocity [m/s].
    pub fn note_on(&mut self, midi: u8, hammer_velocity_m_s: f64) -> Result<(), String> {
        if !hammer_velocity_m_s.is_finite() || hammer_velocity_m_s <= 0.0 || hammer_velocity_m_s > 8.0 {
            self.counters.refused_note_ons += 1;
            return Err("hammer velocity must lie in (0, 8] m/s".into());
        }
        let Some(ci) = self.key_index(midi) else {
            self.counters.refused_note_ons += 1;
            return Err("key is not present in the scale".into());
        };
        self.keys[ci].held = true;
        self.lift_support(ci);
        self.keys[ci].silent = false;
        // Strikes received between two samples start together: one cold
        // voice-set change serves the whole chord (see `apply_pending_notes`).
        self.pending_on.retain(|(key, _)| *key != ci);
        let strike = Strike { velocity_m_s: hammer_velocity_m_s, una_corda: self.una_corda };
        self.pending_on.push((ci, Some(strike)));
        self.counters.note_ons += 1;
        Ok(())
    }

    /// Depress a key without a strike (engine.rs `silent_key_down`): its dampers lift
    /// and its strings join the dynamic set from rest (energy-continuous, through the
    /// same budget as a strike), so the board can drive them. They stay dynamic while
    /// its dampers are up (held, caught by the sostenuto, or under the full sustain
    /// pedal), and return to the static image as any key does once damped and quiet.
    /// A strike already queued is kept.
    pub fn silent_key_down(&mut self, midi: u8) -> Result<(), String> {
        let Some(ci) = self.key_index(midi) else {
            self.counters.refused_note_ons += 1;
            return Err("key is not present in the scale".into());
        };
        self.lift_support(ci);
        let key = &mut self.keys[ci];
        key.held = true;
        if !self.pending_on.iter().any(|(k, _)| *k == ci) {
            key.silent = true;
            self.pending_on.push((ci, None));
        }
        Ok(())
    }

    /// Start every strike queued by `note_on` (called at the next sample;
    /// public so offline callers can inspect the voice set immediately).
    pub fn apply_pending_notes(&mut self) {
        if self.pending_on.is_empty() {
            return;
        }
        let pending = std::mem::take(&mut self.pending_on);
        // Which keys need strings that are not dynamic yet, and how many modes?
        let mut activate: Vec<usize> = Vec::new();
        let mut modes = self.dynamic_modes();
        let mut keys = self.active.len();
        for &(ci, _) in &pending {
            let slot = self.keys[ci].slot;
            let speaking = self.keys[ci].segs.iter().filter(|&&s| !self.segs[s].duplex).count();
            let complete = slot.is_some_and(|slot| self.active[slot].segs.iter().filter(|s| !s.duplex).count() == speaking);
            if complete {
                continue;
            }
            let (n, d) = self.grant(ci);
            let present: Vec<usize> = slot.map_or(Vec::new(), |slot| self.active[slot].segs.iter().map(|s| s.seg).collect());
            modes += self.keys[ci].segs.iter().filter(|si| !present.contains(si))
                .map(|&si| if self.segs[si].duplex { d } else { n }).sum::<usize>();
            keys += usize::from(slot.is_none());
            activate.push(ci);
        }
        if !activate.is_empty() {
            // Make room first: the quietest key that is not being struck yields
            // (keys held down or caught by the sostenuto are the last to go). The event is counted.
            let mut retire: Vec<(usize, usize)> = Vec::new();
            if modes > self.cfg.max_dynamic_modes || keys > self.cfg.max_courses {
                let mut victims: Vec<(f64, usize, usize)> = self.active.iter().enumerate()
                    .filter(|(_, ac)| !pending.iter().any(|(ci, _)| *ci == ac.ci)
                        && !self.keys[ac.ci].active && self.keys[ac.ci].pending_strike.is_none())
                    .map(|(slot, ac)| {
                        let key = &self.keys[ac.ci];
                        // A silent key with its dampers up has almost no energy of its own; it goes last.
                        let weight = if key.silent && self.lifted(ac.ci) { f64::INFINITY }
                            else if key.held || key.latched { 1.0e6 * self.relative_energy(ac) }
                            else { self.relative_energy(ac) };
                        (weight, slot, ac.modes)
                    })
                    .collect();
                victims.sort_by(|a, b| a.0.total_cmp(&b.0));
                for (_, victim, victim_modes) in victims {
                    if modes <= self.cfg.max_dynamic_modes && keys <= self.cfg.max_courses {
                        break;
                    }
                    retire.push((victim, usize::MAX));
                    modes -= victim_modes;
                    keys -= 1;
                    self.counters.forced_retirements += 1;
                }
                // Still no room: the last strikes of this batch are refused.
                while (modes > self.cfg.max_dynamic_modes || keys > self.cfg.max_courses) && !activate.is_empty() {
                    let ci = activate.pop().unwrap_or(0);
                    let (n, d) = self.grant(ci);
                    let slot = self.keys[ci].slot;
                    let present: Vec<usize> = slot.map_or(Vec::new(), |slot| self.active[slot].segs.iter().map(|s| s.seg).collect());
                    modes -= self.keys[ci].segs.iter().filter(|si| !present.contains(si))
                        .map(|&si| if self.segs[si].duplex { d } else { n }).sum::<usize>();
                    keys -= usize::from(slot.is_none());
                    self.keys[ci].held = false;
                    self.keys[ci].finger = None;
                    self.keys[ci].silent = false;
                    self.keys[ci].refused = true;
                    self.counters.refused_note_ons += 1;
                    self.last_error = Some(format!("key {}: no room in the dynamic mode budget; strike refused", self.keys[ci].midi));
                }
            }
            // Retiring whole keys shifts slots: do it first, then activate. A failed
            // retirement leaves the set as it was, so there is no room: the batch is
            // refused rather than admitted over the mode and key budgets.
            let mut room = true;
            if !retire.is_empty() && let Err(e) = self.rebuild(&[], &retire) {
                self.last_error = Some(e);
                room = false;
            }
            if room && !activate.is_empty() && let Err(e) = self.rebuild(&activate, &[]) {
                self.last_error = Some(e);
            }
        }
        for (ci, strike) in pending {
            if std::mem::take(&mut self.keys[ci].refused) {
                continue;
            }
            let speaking = self.keys[ci].segs.iter().filter(|&&s| !self.segs[s].duplex).count();
            let ready = self.keys[ci].slot.is_some_and(|slot| self.active[slot].segs.iter().filter(|s| !s.duplex).count() == speaking);
            if !ready {
                self.counters.refused_note_ons += 1;
                continue;
            }
            let Some(strike) = strike else { continue; };
            if self.keys[ci].active {
                // The hammer has not come back yet: relaunch as soon as it is clear.
                self.keys[ci].pending_strike = Some(strike);
            } else {
                self.launch(ci, strike);
            }
        }
    }

    fn contact_position(&self, ac: &ACourse, s: &ASeg) -> f64 {
        self.contact_position_at(s, dot(&ac.gl, &self.bq))
    }

    /// `contact_position` given the course's bridge coordinate `b = gl . bq`,
    /// which is the same for every string of the course.
    fn contact_position_at(&self, s: &ASeg, b: f64) -> f64 {
        dot(&self.m.hs[s.off..s.off + s.n], &self.q[s.off..s.off + s.n]) + s.hammer_lift * b
    }

    fn launch(&mut self, ci: usize, strike: Strike) {
        let Some(slot) = self.keys[ci].slot else { return; };
        self.unexcited = false;
        if self.cfg.compression_series.is_some() {
            // A new throw can start only after separation. The assumed
            // recovered face has zero stored work, just like the released
            // face. Keep its history across *all* rebounds within a blow.
            let key = &mut self.keys[ci];
            for c in &mut key.contacts {
                debug_assert_eq!(c.stored_j, 0.0);
                c.state = key.law.initial_state();
            }
        }
        let ac = &self.active[slot];
        // engine.rs `arm`: keep 2 mm clearance below the lowest felt face it will meet.
        // Una corda selects physical strings: the shifted hammer misses the last one.
        let unison = self.courses[ci].unison;
        let count = if strike.una_corda { unison.saturating_sub(1).max(1) } else { unison };
        let mut launch = -LAUNCH_CLEARANCE;
        let mut positions = [0.0_f64; 3];
        for s in ac.segs.iter().filter(|s| !s.duplex) {
            let x = self.contact_position(ac, s);
            positions[s.member] = x;
            if s.member >= count {
                continue;
            }
            let key = &self.keys[ci];
            let c = &key.contacts[s.member];
            let free = key.law.eps_residual(&c.state) * key.thickness + key.creep.deformation(&c.memory);
            launch = launch.min(x + c.recession_m + free - LAUNCH_CLEARANCE);
        }
        let key = &mut self.keys[ci];
        for (member, c) in key.contacts.iter_mut().enumerate() {
            c.enabled = member < count;
        }
        let before = key.model.energy(&key.motion, CATCH_DISTANCE);
        key.motion = key.model.launch(launch, strike.velocity_m_s);
        key.active = true;
        key.relaxing = false;
        let y = key.model.position(&key.motion);
        for (member, c) in key.contacts.iter_mut().enumerate() {
            c.overlap = y - positions[member] - c.recession_m;
            c.force = 0.0;
            c.stored_j = 0.0;
        }
        self.ledger.input_j += key.model.energy(&key.motion, CATCH_DISTANCE) - before;
        if !self.busy.contains(&ci) {
            self.busy.push(ci);
        }
    }

    pub fn note_off(&mut self, midi: u8) {
        if let Some(ci) = self.key_index(midi) {
            if self.keys[ci].finger.is_some() && let Some(guide) = self.cfg.damper_guide {
                if let Err(e) = self.release_key(midi, guide.stroke_m() / 0.0355) {
                    self.last_error = Some(e);
                }
                return;
            }
            self.keys[ci].held = false;
            self.guides_moving = true;
        }
    }

    fn lift_support(&mut self, ci: usize) {
        let key = &mut self.keys[ci];
        key.finger = None;
        if key.return_m_s > 0.0 {
            key.driver_m = None;
            key.return_m_s = 0.0;
        }
        self.guides_moving = true;
    }

    /// Lower the key support at the given speed referred to the sliding
    /// head. The support cannot pull the head down through a gap. Releasing
    /// a key which has already risen cannot start a second return.
    pub fn release_key(&mut self, midi: u8, speed_m_s: f64) -> Result<(), String> {
        let guide = self.cfg.damper_guide.ok_or("release speed requires a guided pad")?;
        let ci = self.key_index(midi).ok_or("key is not present in the scale")?;
        if !speed_m_s.is_finite() || speed_m_s <= 0.0 {
            return Err("expected a positive finite return speed".into());
        }
        let key = &mut self.keys[ci];
        if key.held {
            if let Some(finger) = &mut key.finger {
                // At neutral controller release, 24 ms contraction withdrawal
                // gave a 35.5 ms median descent to spoon release over 4848
                // full action solves. The resulting speed is an observation.
                let return_time = guide.stroke_m() / speed_m_s;
                finger.withdraw((0.024 * return_time / 0.0355).clamp(0.012, 0.096))?;
                key.held = false;
                self.guides_moving = true;
                return Ok(());
            }
            key.held = false;
            key.driver_m = Some(key.driver_m.unwrap_or(guide.stroke_m()));
            key.return_m_s = speed_m_s;
            self.guides_moving = true;
        }
        Ok(())
    }

    /// Prescribe a sampled key-tail trajectory independently of note events.
    /// This replaces velocity inference until the driver is disconnected.
    pub fn set_key_support(&mut self, midi: u8, height_m: Option<f64>) -> Result<(), String> {
        let guide = self.cfg.damper_guide.ok_or("support travel requires a guided pad")?;
        let ci = self.key_index(midi).ok_or("key is not present in the scale")?;
        if height_m.is_some_and(|h| !(0.0..=guide.stroke_m()).contains(&h)) {
            return Err("key support outside guide".into());
        }
        self.keys[ci].driver_m = height_m;
        self.keys[ci].finger = None;
        self.keys[ci].return_m_s = 0.0;
        self.guides_moving = true;
        Ok(())
    }

    /// Signed by convention upward, zero when seated. Free strings and
    /// unguided configurations have no resolved stop displacement.
    pub fn damper_height_m(&self, midi: u8) -> Option<f64> {
        self.cfg.damper_guide?;
        let key = &self.keys[self.key_index(midi)?];
        key.damper.as_ref().map(|_| key.follower.height_m())
    }

    pub fn all_notes_off(&mut self) {
        self.pending_on.clear();
        for key in &mut self.keys {
            key.held = false;
            key.driver_m = None;
            key.finger = None;
            key.return_m_s = 0.0;
            key.silent = false;
            key.pending_strike = None;
        }
        self.sustain = 0.0;
        self.set_sostenuto(false);
        self.una_corda = false;
    }

    // Move even inaudible pads. A later strike, half catch or bank
    // activation has to see the actual position reached in the meantime.
    fn step_guides(&mut self, guide: Guide) -> bool {
        let rail = guide.stroke_m() * self.sustain;
        self.guides_moving = false;
        let mut changed = false;
        for key in &mut self.keys {
            // Even the bare treble keys must finish travelling.
            let lever = key.finger.as_mut().map(|finger| {
                let (fraction, moving) = finger.advance(self.dt);
                self.guides_moving |= moving;
                fraction * guide.stroke_m()
            });
            if key.damper.is_none() { continue; }
            if key.return_m_s > 0.0 {
                let next = key.driver_m.unwrap_or_default() - self.dt * key.return_m_s;
                if next > 0.0 {
                    key.driver_m = Some(next);
                    self.guides_moving = true;
                } else {
                    key.driver_m = None;
                    key.return_m_s = 0.0;
                }
            }
            let tail = lever.or(key.driver_m).unwrap_or(if key.held { guide.stroke_m() } else { 0.0 });
            let support = if key.latched { guide.stroke_m() } else { rail.max(tail) };
            key.follower.advance(guide, support, self.dt);
            self.guides_moving |= key.follower.is_moving();
            let load = key.follower.engagement(guide);
            key.pad_changed = key.engagement != load;
            changed |= key.pad_changed;
            key.engagement = load;
        }
        changed
    }

    fn refresh_pads(&mut self) {
        let engagement = (1.0 - self.sustain).powi(2);
        let guided = self.cfg.damper_guide;
        // Rebuilding the Schur complement changes every normalized
        // contact vector. Otherwise a single returning follower should
        // only refresh the stations it actually loads.
        let all = guided.is_none() || self.engagement_cached.is_nan();
        if let Some(guide) = guided {
            if !self.guides_moving && self.engagement_cached == self.sustain { return; }
            self.engagement_cached = self.sustain;
            if !self.step_guides(guide) && !all { return; }
        } else if engagement == self.engagement_cached {
            return;
        } else {
            self.engagement_cached = engagement;
        }
        let half_dt = 0.5 * self.dt;
        for ac in &mut self.active {
            if !all && !self.keys[ac.ci].pad_changed { continue; }
            let engagement = if guided.is_some() { self.keys[ac.ci].engagement } else { engagement };
            let drag_ns_m = self.keys[ac.ci].damper.as_ref().map_or(0.0, |pad| pad.drag_ns_m);
            for s in &mut ac.segs {
                let count = s.pad.len() as f64;
                for p in &mut s.pad {
                    p.norm = p.norm_string + p.lift * p.lift * ac.gl_norm2;
                    let drag = drag_ns_m * engagement / count;
                    p.coef = if p.norm == 0.0 || drag == 0.0 { 0.0 } else { det::expm1(-drag * p.norm * half_dt) / p.norm };
                }
            }
        }
        for course in &mut self.bank_courses {
            if !all && !self.keys[course.ci].pad_changed { continue; }
            let engagement = if guided.is_some() { self.keys[course.ci].engagement } else { engagement };
            let ratio = if course.port == course.ci { 1.0 } else { self.cfg.lateral_drag_ratio };
            let drag_ns_m = self.keys[course.ci].damper.as_ref().map_or(0.0, |pad| pad.drag_ns_m) * ratio;
            for seg in &mut course.segs {
                if seg.taken == seg.end - seg.start || seg.pad.is_empty() {
                    continue;
                }
                let drag = drag_ns_m * engagement / seg.pad.len() as f64;
                for p in &mut seg.pad {
                    p.prepare(drag, course.gl_norm2, half_dt);
                }
            }
        }
    }

    /// Exact rank-one viscous flows of every engaged pad point for half a
    /// step (`dampers.rs::rank_one`); the post half reverses the order.
    /// The flows stay sequential in exact arithmetic; per segment they are
    /// fused (`damp_fused`), and the bridge velocity change of a whole course
    /// is applied to `bvel` once (it enters later flows of that course only
    /// through the scalar `gl . bvel`, tracked exactly).
    ///
    /// The post half's string update is owed to the next pre half (see
    /// `damp_fused`); a pre half that does not run a segment's flows settles it.
    fn damp(&mut self, reverse: bool) -> f64 {
        if self.sustain >= 1.0 {
            if !reverse {
                self.settle_damp();
            }
            return 0.0;
        }
        let mut loss = 0.0;
        let count = self.active.len();
        for index in 0..count {
            let slot = if reverse { count - 1 - index } else { index };
            let ac = &mut self.active[slot];
            if !ac.damped_now || ac.segs.iter().all(|s| s.pad.is_empty()) {
                if !reverse {
                    for s in &mut ac.segs {
                        if s.owed {
                            settle_owed(s, &mut self.v[s.off..s.off + s.n]);
                            s.owed = false;
                        }
                    }
                }
                continue;
            }
            let mut beta = dot(&ac.gl, &self.bvel);
            let mut push = 0.0;
            let nseg = ac.segs.len();
            for sindex in 0..nseg {
                let s = &mut ac.segs[if reverse { nseg - 1 - sindex } else { sindex }];
                let np = s.pad.len();
                let v = &mut self.v[s.off..s.off + s.n];
                if s.shared_bank_pad {
                    if s.owed {
                        settle_owed(s, v);
                        s.owed = false;
                    }
                    continue;
                }
                let g2 = ac.gl_norm2;
                loss += match np {
                    0 => 0.0,
                    1 => damp_fused::<1>(s, v, g2, &mut beta, &mut push, reverse),
                    2 => damp_fused::<2>(s, v, g2, &mut beta, &mut push, reverse),
                    3 => damp_fused::<3>(s, v, g2, &mut beta, &mut push, reverse),
                    4 => damp_fused::<4>(s, v, g2, &mut beta, &mut push, reverse),
                    _ => {
                        // More than four pad points: the plain sequential flows.
                        for (x, g) in self.bvel.iter_mut().zip(&ac.gl) {
                            *x += g * push;
                        }
                        push = 0.0;
                        let mut seg_loss = 0.0;
                        for pindex in 0..np {
                            let p = &s.pad[if reverse { np - 1 - pindex } else { pindex }];
                            if p.coef == 0.0 {
                                continue;
                            }
                            let speed = dot(&p.shape, v) + p.lift * dot(&ac.gl, &self.bvel);
                            let change = p.coef * speed;
                            for (x, g) in v.iter_mut().zip(&p.shape) {
                                *x += g * change;
                            }
                            let lc = p.lift * change;
                            for (x, g) in self.bvel.iter_mut().zip(&ac.gl) {
                                *x += g * lc;
                            }
                            seg_loss += -change * speed - 0.5 * change * change * p.norm;
                        }
                        beta = dot(&ac.gl, &self.bvel);
                        seg_loss
                    }
                };
            }
            if push != 0.0 {
                for (x, g) in self.bvel.iter_mut().zip(&ac.gl) {
                    *x += g * push;
                }
            }
        }
        loss
    }

    /// Physical finite-pad half-flow for every segment with a bank tail. The
    /// active prefix and the untaken bank partials form one contact velocity;
    /// the same station impulse acts on both and on the moving bridge. Station,
    /// segment and course order all reverse in the post half. Only the final
    /// bridge update costs O(board modes) per course, as in damp.
    fn damp_bank(&mut self, reverse: bool) -> f64 {
        if self.sustain >= 1.0 {
            return 0.0;
        }
        let mut loss = 0.0;
        let count = self.bank_courses.len();
        for index in 0..count {
            let ci = if reverse { count - 1 - index } else { index };
            let course = &self.bank_courses[ci];
            if self.lifted(course.ci) {
                continue;
            }
            let gl = &self.bank_gl[ci * self.r..(ci + 1) * self.r];
            let mut bridge_speed = dot(gl, &self.bvel);
            let mut push = 0.0;
            let nseg = course.segs.len();
            for sindex in 0..nseg {
                let seg = &course.segs[if reverse { nseg - 1 - sindex } else { sindex }];
                if seg.taken == seg.end - seg.start || seg.pad.is_empty() {
                    continue;
                }
                let off = self.bank[seg.start].k;
                // Active and bank coordinates now share one contiguous table.
                // This is the same complete retained station as before.
                let velocity = &mut self.v[off..off + seg.end - seg.start];
                let np = seg.pad.len();
                for pindex in 0..np {
                    let p = &seg.pad[if reverse { np - 1 - pindex } else { pindex }];
                    let (impulse, heat) = p.apply::<f64>(velocity, &mut [], bridge_speed);
                    bridge_speed += course.gl_norm2 * impulse;
                    push += impulse;
                    loss += heat;
                }
            }
            if push != 0.0 {
                for (v, g) in self.bvel.iter_mut().zip(gl) {
                    *v += g * push;
                }
            }
        }
        loss
    }

    /// One mechanical step = one audio sample. Returns pressure [Pa].
    pub fn step(&mut self) -> f64 {
        if !self.pending_on.is_empty() {
            self.apply_pending_notes();
        }
        // A guide changes load, but cannot do work on a quiescent
        // transverse span. Keep both its clock and the observer's exact
        // convolution phase. Even a silent key needs its normal age and
        // retirement bookkeeping. Never truncate a decaying instrument.
        if self.unexcited && self.active.is_empty() && !self.stretching {
            self.refresh_pads();
            return self.complete_step();
        }
        let r = self.r;
        let dur = 0.5 * self.dt;
        // Exact frozen-geometry extension flows surround the existing coupled
        // linear/contact step. Both reciprocal bridge impulses use this half-clock.
        let mut string_loss = if self.stretching {
            let reuse = self.stretch_geometry_valid;
            self.stretch_geometry_valid = false;
            self.step_stretch(reuse, false)
        } else {
            0.0
        };
        self.refresh_pads();
        for slot in 0..self.active.len() {
            let damped = self.is_damped(&self.active[slot]);
            self.active[slot].damped_now = damped;
            self.active[slot].age += 1;
        }
        let mut damper_loss = self.damp(false);
        damper_loss += self.damp_bank(false);
        let coupled_bank = self.bank_courses.iter().any(|c| c.modes != 0);
        let mut board_loss = 0.0;

        // ---- intrinsic string loss, pre half-flow (implicit midpoint) ----
        // The sums over all ports below run in the order active, then silent.
        let silent = self.active.len();
        if !self.active.is_empty() || coupled_bank {
            for (sum, ac) in self.port_x.iter_mut().zip(&self.active) {
                let mut source = 0.0;
                for s in &ac.segs {
                    let cross = if self.cfg.active_coefficients {
                        &self.active_coefficients.cross[s.coeff_mode..s.coeff_mode + s.n]
                    } else { &self.m.cross[s.off..s.off + s.n] };
                    source += dot(cross, &self.v[s.off..s.off + s.n]);
                }
                *sum = source;
            }
            for (sum, course) in self.port_x[silent..].iter_mut().zip(self.bank_courses.iter().filter(|c| c.modes != 0)) {
                let mut source = 0.0;
                for seg in &course.segs {
                    for m in &self.bank[seg.start + seg.taken..seg.end] {
                        source += m.flow.cross * self.v[m.k];
                    }
                }
                *sum = source;
            }
            self.rhs.copy_from_slice(&self.bvel);
            crate::dense::weighted_rows(&self.port_x, &self.port_gl, &mut self.rhs);
            // Midpoint bridge velocity and present bridge position of each port;
            // the same places then take its loss force and its reaction.
            matvec(&self.port_hsd, &self.rhs, &mut self.port_x);
            matvec(&self.port_gl, &self.bq, &mut self.port_y);
            for (ac, (loss_force, coupling)) in self.active.iter_mut().zip(self.port_x.iter_mut().zip(&mut self.port_y)) {
                let bm = *loss_force;
                let b0 = *coupling;
                ac.bm = bm;
                ac.b0 = b0;
                let mut reaction_loss = 0.0;
                let mut reaction = 0.0;
                for s in &mut ac.segs {
                    let range = s.off..s.off + s.n;
                    let pre = if self.cfg.active_coefficients {
                        &self.active_coefficients.pre[s.coeff..s.coeff + recs(s).len()]
                    } else { &self.m.pre[recs(s)] };
                    let [loss, acc3, reac] = pre_seg(&self.q[range.clone()], &self.v[range.clone()],
                        &mut self.fq[range.clone()], &mut self.fv[range.clone()],
                        pre, bm);
                    string_loss += 0.5 * loss;
                    reaction_loss += s.endpoint_drag * bm - acc3 - bm * s.sum_c4;
                    reaction += reac + b0 * s.w_schur;
                }
                *loss_force = reaction_loss;
                *coupling = reaction;
            }
            for (course, (loss_force, coupling)) in self.bank_courses.iter_mut().filter(|c| c.modes != 0)
                .zip(self.port_x[silent..].iter_mut().zip(&mut self.port_y[silent..]))
            {
                course.bm = *loss_force;
                course.b0 = *coupling;
                let (mut acc3, mut reaction) = (0.0, course.b0 * course.w_schur);
                for seg in &course.segs {
                    for m in &self.bank[seg.start + seg.taken..seg.end] {
                        let (free, [loss, drag, force]) = m.flow.predict(self.q[m.k], self.v[m.k], course.bm);
                        self.fq[m.k] = free[0];
                        self.fv[m.k] = free[1];
                        string_loss += 0.5 * loss;
                        acc3 += drag;
                        reaction += force;
                    }
                }
                *loss_force = course.endpoint_drag * course.bm - acc3 - course.bm * course.sum_c4;
                *coupling = reaction;
            }
            self.force_b.fill(0.0);
            crate::dense::weighted_rows(&self.port_x, &self.port_gl, &mut self.force_b);
            self.rhs.fill(0.0); // the coupling right-hand side from here on
            crate::dense::weighted_rows(&self.port_y, &self.port_gl, &mut self.rhs);
            for (v, f) in self.bvel.iter_mut().zip(&self.force_b) {
                let old = *v;
                *v = old - dur * f;
                string_loss += 0.5 * (old - *v) * (old + *v);
            }
        } else {
            self.rhs.fill(0.0);
        }
        // ---- board loss, pre half-flow (exact matrix exponential) ----
        self.damp_board();
        board_loss += 0.5 * self.bvel.iter().zip(&self.tmp).map(|(a, b)| a * a - b * b).sum::<f64>();
        // ---- exact-ZOH free motion and the coupled unforced end position ----
        for j in 0..r {
            let z = self.bz[j];
            let dv = self.tmp[j];
            self.bfq[j] = z.qq * self.bq[j] + z.qv * dv;
            self.bfv[j] = z.vq * self.bq[j] + z.vv * dv;
            self.rhs[j] += self.bfq[j] / z.bq;
        }
        // Every retained mode contributes to this same reciprocal solve.
        // Preserve the active-only Woodbury path when there is no bank tail.
        if coupled_bank {
            symmetric_matvec(&self.s_inv, &self.rhs, &mut self.end);
        } else {
            for ((e, x), z) in self.end.iter_mut().zip(&self.rhs).zip(&self.bz) {
                *e = z.bq * x;
            }
            let k = self.active.len();
            for (u, ac) in self.wu.iter_mut().zip(&self.active) {
                *u = dot(&ac.wy, &self.rhs);
            }
            for (a, ac) in self.active.iter().enumerate() {
                let c = dot(&self.wmk[a * k..(a + 1) * k], &self.wu);
                for (e, y) in self.end.iter_mut().zip(&ac.wy) {
                    *e += y * c;
                }
            }
        }

        // ---- hammers: free flight, implicit felt contact ----
        let mut felt_loss = 0.0;
        let mut shank_loss = 0.0;
        let mut catch_loss = 0.0;
        let any_hammer = self.busy.iter().any(|&ci| self.keys[ci].active);
        if any_hammer {
            self.solve_contacts();
        } else {
            for ac in &mut self.active {
                for s in &mut ac.segs {
                    s.force = 0.0;
                }
            }
        }

        // ---- finish with held contact forces ----
        // Board end position: unforced Schur solution plus contact responses.
        self.tmp.copy_from_slice(&self.end);
        if any_hammer {
            for ac in &self.active {
                let push: f64 = ac.segs.iter().map(|s| s.lift_total * s.force).sum();
                if push != 0.0 {
                    for (x, g) in self.tmp.iter_mut().zip(&ac.resp) {
                        *x += g * push;
                    }
                }
            }
        }
        matvec(&self.port_gl, &self.tmp, &mut self.port_y);
        for (ac, port) in self.active.iter_mut().zip(&mut self.port_y) {
            let bbar = 0.5 * (ac.b0 + *port);
            let mut reaction = 0.0;
            for s in &mut ac.segs {
                let range = s.off..s.off + s.n;
                let m = &self.m;
                let (fin, hit) = if self.cfg.active_coefficients {
                    let records = s.coeff..s.coeff + recs(s).len();
                    (&self.active_coefficients.fin[records.clone()], &self.active_coefficients.hit[records])
                } else { (&m.fin[recs(s)], &m.hit[recs(s)]) };
                let [mut reac, src] = finish_seg(&mut self.q[range.clone()], &mut self.v[range.clone()],
                    &self.fq[range.clone()], &self.fv[range.clone()], (fin, hit), bbar, s.force);
                if s.force != 0.0 {
                    reac += s.hammer_lift * s.force;
                }
                reaction += reac;
                s.src = src;
            }
            *port = reaction;
        }
        for (course, port) in self.bank_courses.iter_mut().filter(|c| c.modes != 0).zip(&mut self.port_y[silent..]) {
            let bbar = 0.5 * (course.b0 + *port);
            let (mut reaction, mut source) = (0.0, 0.0);
            for seg in &course.segs {
                for m in &self.bank[seg.start + seg.taken..seg.end] {
                    let (next, [force, src]) = m.flow.finish(self.q[m.k], self.fq[m.k], self.fv[m.k], bbar);
                    self.q[m.k] = next[0];
                    self.v[m.k] = next[1];
                    reaction += force;
                    source += src;
                }
            }
            course.src = source;
            *port = reaction;
        }
        self.rhs.fill(0.0);
        crate::dense::weighted_rows(&self.port_y, &self.port_gl, &mut self.rhs);
        for j in 0..r {
            self.bq[j] = self.tmp[j];
            self.bvel[j] = self.bfv[j] + self.bz[j].bv * self.rhs[j];
        }
        // ---- hammer/felt/creep commit against the accepted string motion ----
        if !self.busy.is_empty() {
            let (f, s, c) = self.advance_hammers();
            felt_loss += f;
            shank_loss += s;
            catch_loss += c;
        }
        // ---- board loss, post half-flow ----
        self.damp_board();
        board_loss += 0.5 * self.bvel.iter().zip(&self.tmp).map(|(a, b)| a * a - b * b).sum::<f64>();
        self.bvel.copy_from_slice(&self.tmp);
        // ---- intrinsic string loss, post half-flow ----
        if !self.active.is_empty() || coupled_bank {
            for (sum, ac) in self.port_x.iter_mut().zip(&self.active) {
                *sum = ac.segs.iter().map(|s| s.src).sum();
            }
            for (sum, course) in self.port_x[silent..].iter_mut().zip(self.bank_courses.iter().filter(|c| c.modes != 0)) {
                *sum = course.src;
            }
            self.rhs.copy_from_slice(&self.bvel);
            crate::dense::weighted_rows(&self.port_x, &self.port_gl, &mut self.rhs);
            matvec(&self.port_hsd, &self.rhs, &mut self.port_x);
            for (ac, port) in self.active.iter().zip(&mut self.port_x) {
                let bm = *port;
                let mut reaction_loss = 0.0;
                for s in &ac.segs {
                    let range = s.off..s.off + s.n;
                    let m = &self.m;
                    let (c1, c2, c3) = if self.cfg.active_coefficients {
                        let modes = s.coeff_mode..s.coeff_mode + s.n;
                        let cache = &self.active_coefficients;
                        (&cache.c1[modes.clone()], &cache.c2[modes.clone()], &cache.c3[modes])
                    } else { (&m.c1[range.clone()], &m.c2[range.clone()], &m.c3[range.clone()]) };
                    let [loss, acc3] = post_seg(&mut self.v[range.clone()], c1, c2, c3, bm);
                    string_loss += 0.5 * loss;
                    reaction_loss += s.endpoint_drag * bm - acc3 - bm * s.sum_c4;
                }
                *port = reaction_loss;
            }
            for (course, port) in self.bank_courses.iter().filter(|c| c.modes != 0).zip(&mut self.port_x[silent..]) {
                let bm = *port;
                let mut acc3 = 0.0;
                for seg in &course.segs {
                    for m in &self.bank[seg.start + seg.taken..seg.end] {
                        let [velocity, loss, drag] = m.flow.loss(self.v[m.k], bm);
                        self.v[m.k] = velocity;
                        string_loss += 0.5 * loss;
                        acc3 += drag;
                    }
                }
                *port = course.endpoint_drag * bm - acc3 - bm * course.sum_c4;
            }
            self.force_b.fill(0.0);
            crate::dense::weighted_rows(&self.port_x, &self.port_gl, &mut self.force_b);
            for (v, f) in self.bvel.iter_mut().zip(&self.force_b) {
                let old = *v;
                *v = old - dur * f;
                string_loss += 0.5 * (old - *v) * (old + *v);
            }
        }
        damper_loss += self.damp_bank(true);
        damper_loss += self.damp(true);
        if self.stretching {
            string_loss += self.step_stretch(false, true);
            self.stretch_geometry_valid = true;
        }

        self.ledger.string_loss_j += string_loss;
        self.ledger.board_loss_j += board_loss;
        self.ledger.damper_loss_j += damper_loss;
        self.ledger.felt_loss_j += felt_loss;
        self.ledger.shank_loss_j += shank_loss;
        self.ledger.catch_loss_j += catch_loss;

        // ---- Rayleigh receiver on the physical (bare) board velocity ----
        if self.block <= 1 && !self.single.observe(self.r, &self.bvel, &mut self.st_v) {
            matvec(&self.phi, &self.bvel, &mut self.st_v);
        }
        self.complete_step()
    }

    fn observe_pressure(mic: &mut BaffledPressure, extra: &mut [BaffledPressure], v: &[f64])
        -> Result<f64, String>
    {
        let (first, rest) = v.split_at(v.len().min(MAX_RAYLEIGH_INPUTS));
        let mut pressure = mic.step_trace(first)?;
        for (group, velocities) in extra.iter_mut().zip(rest.chunks(MAX_RAYLEIGH_INPUTS)) {
            pressure += group.step_trace(velocities)?;
        }
        Ok(pressure)
    }

    /// Hand the board's motion to its observers in blocks of `steps`: nothing
    /// they receive acts back on it, and the changes of basis on the way to
    /// them then load their large matrices once a block. `step` returns 0 and
    /// `take_observed` delivers the readings. A block ends early where the
    /// board's basis changes. 1 goes back to one reading for each step.
    pub fn observe_in_blocks(&mut self, steps: usize) {
        self.observe_pending();
        self.block = steps.max(1);
    }

    /// The readings completed since the last call, in the order of the steps.
    pub fn take_observed(&mut self, out: &mut Observed) {
        out.pressure_pa.clear();
        out.motion.clear();
        out.velocity.clear();
        std::mem::swap(out, &mut self.observed);
    }

    /// Show the waiting rows to the observers.
    fn observe_pending(&mut self) {
        if self.unobserved.is_empty() {
            return;
        }
        let r = self.r;
        let mut rows = std::mem::take(&mut self.unobserved);
        let mut done = std::mem::take(&mut self.observed);
        let from = done.motion.len();
        done.motion.resize(from + rows.len(), 0.0);
        done.velocity.resize(from + rows.len(), 0.0);
        let (motion, velocity) = (&mut done.motion[from..], &mut done.velocity[from..]);
        if !self.single.observe(r, &rows, motion) {
            for (x, y) in rows.chunks_exact(r).zip(motion.chunks_exact_mut(r)) {
                matvec(&self.phi, x, y);
            }
        }
        if !self.single.display(r, motion, velocity) {
            let mut wide = vec![0.0; r];
            for (x, y) in motion.chunks_exact(r).zip(velocity.chunks_exact_mut(r)) {
                matvec(&self.phi_s, x, &mut wide);
                for (y, v) in y.iter_mut().zip(&wide) {
                    *y = *v as f32;
                }
            }
        }
        for row in motion.chunks_exact(r) {
            self.st_v.copy_from_slice(row);
            let pressure = self.receive_pressure();
            done.pressure_pa.push([pressure, self.partner_pa]);
        }
        rows.clear();
        self.unobserved = rows;
        self.observed = done;
    }

    /// Count the step, observe it now or with its block, retire what is quiet.
    fn complete_step(&mut self) -> f64 {
        self.counters.samples += 1;
        let pressure = if self.block > 1 {
            self.unobserved.extend_from_slice(&self.bvel);
            if self.counters.samples.is_multiple_of(self.block as u64) {
                self.observe_pending();
            }
            0.0
        } else {
            self.receive_pressure()
        };
        self.retire_clock += 1;
        if self.retire_clock >= 512 {
            self.retire_clock = 0;
            self.retire_quiet();
        }
        pressure
    }

    fn receive_pressure(&mut self) -> f64 {
        // A mono read also advances the second receiver. Both observe
        // the identical board state before the next mechanical step.
        let reading = if let Some(field) = &mut self.field {
            field.step(&self.st_v).map(|[l, r]| { self.partner_pa = r; l })
                .map_err(String::from)
        } else {
            let mut direct = Self::observe_pressure(&mut self.mic, &mut self.extra_apertures, &self.st_v);
            if let Some(second) = &mut self.partner {
                match second.step_trace(&self.st_v) {
                    Ok(p) => self.partner_pa = p,
                    Err(e) => direct = Err(e),
                }
            }
            direct
        };
        let pressure = match reading {
            Ok(p) => p,
            Err(e) => {
                self.last_error = Some(e);
                self.partner_pa = 0.;
                0.0
            }
        };
        let magnitude = pressure.abs().max(self.partner_pa.abs());
        if magnitude > self.counters.peak_pa {
            self.counters.peak_pa = magnitude;
        }
        if magnitude >= self.cfg.full_scale_pa {
            self.counters.clipped_samples += 1;
        }
        pressure
    }

    /// Predict the free hammer positions and solve the felt forces of every
    /// flying hammer against the reciprocal string/board/shank compliance
    /// (`string_engine.rs::solve_contacts_for_trial` + `scalar_contact`).
    fn solve_contacts(&mut self) {
        self.c_key.clear();
        self.c_member.clear();
        self.c_gap.clear();
        self.c_force.clear();
        self.c_lift.clear();
        for ac in &mut self.active {
            for s in &mut ac.segs {
                s.force = 0.0;
            }
        }
        // Free hammer flight for the step, then the string-side free position.
        let busy = std::mem::take(&mut self.busy);
        for &ci in &busy {
            let key = &mut self.keys[ci];
            if !key.active {
                continue;
            }
            let Some(slot) = key.slot else { continue; };
            // The unforced step of the shank is kept: if no felt force arises
            // it IS the accepted step (same call, same arguments).
            key.predicted = None;
            let free = match key.model.advance(&key.motion, 0.0, 0.0) {
                Ok((state, loss)) => {
                    key.predicted = Some((state, loss));
                    key.model.position(&state)
                }
                Err(e) => {
                    self.last_error = Some(e.into());
                    key.model.position(&key.motion)
                }
            };
            let ac = &self.active[slot];
            let b1 = dot(&ac.gl, &self.end);
            for s in ac.segs.iter().filter(|s| !s.duplex) {
                // sum(hs*(fq + hba*(b0+b1))) + hammer_lift*b1
                let lift_bq = s.lift_total - s.hammer_lift;
                let p_free = dot(&self.m.hs[s.off..s.off + s.n], &self.fq[s.off..s.off + s.n]);
                let position = p_free + (ac.b0 + b1) * lift_bq + s.hammer_lift * b1;
                let old = &key.contacts[s.member];
                if !old.enabled {
                    continue;
                }
                // Felt that starts and ends this step clear of its crushed
                // face carries exactly zero force: the scalar solve would
                // return 0 at its first residual. Such sites need no solve.
                let face = key.law.eps_residual(&old.state) * key.thickness;
                let start = old.overlap - key.creep.deformation(&old.memory);
                let gap = free - position - old.recession_m;
                let end = gap - key.creep.free_deformation(&old.memory);
                if old.force == 0.0 && start <= face && end <= face && start <= 0.0 && end <= 0.0 {
                    continue;
                }
                self.c_key.push(ci);
                self.c_member.push(s.member);
                self.c_gap.push(gap);
                self.c_force.push(old.force);
                self.c_lift.push(s.lift_total);
            }
        }
        self.busy = busy;
        let nc = self.c_key.len();
        if nc == 0 {
            return;
        }
        // Reciprocal contact compliance among the active contacts.
        self.c_h.clear();
        self.c_h.resize(nc * nc, 0.0);
        let k = self.active.len();
        // The table matches the active set (a failed rebuild restores both). Should
        // it ever not, form the dots directly, as before the table existed.
        let cached = self.contact_gl_resp.len() == k * k;
        for i in 0..nc {
            let (ki, mi) = (self.c_key[i], self.c_member[i]);
            let si = self.keys[ki].slot.unwrap_or(0);
            let ai = &self.active[si];
            for j in i..nc {
                let kj = self.c_key[j];
                let sj = self.keys[kj].slot.unwrap_or(0);
                let gl_resp = if cached { self.contact_gl_resp[si * k + sj] } else { dot(&ai.gl, &self.active[sj].resp) };
                let mut h = self.c_lift[i] * self.c_lift[j] * gl_resp;
                if ki == kj {
                    h += self.keys[ki].model.compliance();
                    if mi == self.c_member[j] {
                        let s = ai.segs.iter().find(|s| !s.duplex && s.member == mi);
                        h += s.map_or(0.0, |s| s.cdiag);
                    }
                }
                self.c_h[i * nc + j] = h;
                self.c_h[j * nc + i] = h;
            }
        }
        for i in 0..nc {
            for j in 0..nc {
                self.c_gap[i] -= self.c_h[i * nc + j] * self.c_force[j];
            }
        }
        // Prepare each site once: law, committed crush branch, start overlap.
        self.c_site.clear();
        self.c_start.clear();
        for i in 0..nc {
            let key = &self.keys[self.c_key[i]];
            let old = &key.contacts[self.c_member[i]];
            let start = old.overlap - key.creep.deformation(&old.memory);
            self.c_start.push(key.creep.free_deformation(&old.memory));
            self.c_site.push(crate::fastfelt::Site::new(&key.law, &old.state, start, key.thickness, key.area)
                .with_rate(key.rate_n_s_m_p, self.dt));
        }
        let mut converged = false;
        let mut failed: Option<usize> = None;
        'sweeps: for _ in 0..32 {
            for i in 0..nc {
                let key = &self.keys[self.c_key[i]];
                let diagonal = self.c_h[i * nc + i];
                let free = self.c_gap[i] + diagonal * self.c_force[i] - self.c_start[i];
                match self.c_site[i].solve(free, diagonal + key.creep.compliance(), self.c_force[i]) {
                    Ok(next) => {
                        let change = next - self.c_force[i];
                        self.c_force[i] = next;
                        if change != 0.0 {
                            for j in 0..nc {
                                self.c_gap[j] -= self.c_h[j * nc + i] * change;
                            }
                        }
                    }
                    Err(e) => {
                        self.last_error = Some(format!("key {}: {e}", key.midi));
                        failed = Some(self.c_key[i]);
                        break 'sweeps;
                    }
                }
            }
            converged = true;
            for i in 0..nc {
                let key = &self.keys[self.c_key[i]];
                let end = self.c_gap[i] - self.c_start[i] - key.creep.compliance() * self.c_force[i];
                let (expected, slope) = self.c_site[i].force(end);
                // The reference's scalar-site gate (string_engine.rs): 1e-9 N, or the force that
                // the felt root's rounding floor moves through the felt's tangent. A 1e-5 N gate
                // is a large share of a light strike's force and left the unison keys 1e-6 off.
                let diagonal = self.c_h[i * nc + i];
                let free = self.c_gap[i] + diagonal * self.c_force[i] - self.c_start[i];
                let floor = 16.0 * f64::EPSILON
                    * (end.abs() + ((diagonal + key.creep.compliance()) * self.c_force[i]).abs() + free.abs());
                let tolerance = 1e-9 + 1e-11 * expected.abs() + floor * slope.abs();
                if !expected.is_finite() || (self.c_force[i] - expected).abs() > tolerance {
                    converged = false;
                }
            }
            if converged {
                break;
            }
        }
        if failed.is_none() && !converged {
            self.last_error = Some("coupled contact solve exhausted 32 sweeps".into());
            failed = Some(self.c_key[0]);
        }
        if let Some(ci) = failed {
            // The strike cannot be resolved at this clock: withdraw that hammer
            // (its energy goes to the catch books) rather than invent a force.
            self.counters.contact_failures += 1;
            for i in 0..nc {
                if self.c_key[i] == ci || !converged {
                    self.c_force[i] = 0.0;
                }
            }
            let key = &mut self.keys[ci];
            let felt_stored: f64 = key.contacts.iter().map(|c| c.stored_j + key.creep.stored(&c.memory)).sum();
            self.ledger.catch_loss_j += key.model.energy(&key.motion, CATCH_DISTANCE) - key.rest_energy + felt_stored;
            key.motion = key.rest;
            key.active = false;
            key.relaxing = false;
            key.pending_strike = None;
            for c in &mut key.contacts {
                c.memory = relaxation::Memory::default();
                c.overlap = -CATCH_DISTANCE - c.recession_m;
                c.force = 0.0;
                c.stored_j = 0.0;
            }
        }
        for i in 0..nc {
            let (ci, member) = (self.c_key[i], self.c_member[i]);
            if let Some(slot) = self.keys[ci].slot
                && let Some(s) = self.active[slot].segs.iter_mut().find(|s| !s.duplex && s.member == member) {
                s.force = self.c_force[i];
            }
        }
    }

    /// Advance flying hammers with the accepted forces, commit felt crush and
    /// Prony memory, catch landed hammers (engine.rs `mechanics_step`).
    fn advance_hammers(&mut self) -> (f64, f64, f64) {
        let (mut felt_loss, mut shank_loss, mut catch_loss) = (0.0, 0.0, 0.0);
        let mut busy = std::mem::take(&mut self.busy);
        let mut relaunch: Vec<(usize, Strike)> = Vec::new();
        for &ci in &busy {
            let slot = self.keys[ci].slot;
            // String-side contact positions after the accepted step. Only a
            // flying hammer reads them (and the forces). A caught one stays
            // busy while its felt memory relaxes under zero force, for several
            // times as long as its flight.
            let mut positions = [0.0_f64; 3];
            let mut forces = [0.0_f64; 3];
            if let Some(slot) = slot.filter(|_| self.keys[ci].active) {
                let ac = &self.active[slot];
                let b = dot(&ac.gl, &self.bq);
                for s in ac.segs.iter().filter(|s| !s.duplex) {
                    positions[s.member] = self.contact_position_at(s, b);
                    forces[s.member] = s.force;
                }
            }
            let key = &mut self.keys[ci];
            if key.active {
                let total: f64 = forces.iter().sum();
                key.last_force = total;
                let advanced = match key.predicted.take() {
                    Some(step) if total == 0.0 => Ok(step),
                    _ => key.model.advance(&key.motion, -total, 0.0),
                };
                match advanced {
                    Ok((motion, loss)) => {
                        key.motion = motion;
                        shank_loss += loss;
                    }
                    Err(e) => self.last_error = Some(e.into()),
                }
            } else {
                key.last_force = 0.0;
            }
            let y = key.model.position(&key.motion);
            let mut memory_left = 0.0_f64;
            for (member, old) in key.contacts.iter_mut().enumerate() {
                let force = if key.active { forces[member] } else { 0.0 };
                let (memory, viscous) = key.creep.advance(&old.memory, force);
                felt_loss += viscous;
                if key.active {
                    let end = y - positions[member] - old.recession_m;
                    if old.enabled {
                        let start_elastic = old.overlap - key.creep.deformation(&old.memory);
                        let end_elastic = end - key.creep.deformation(&memory);
                        // fs-material commits the crush history; the recoverable
                        // energy at the committed point is carried from step to step.
                        let state = key.law.update_state(end_elastic / key.thickness, &old.state);
                        let stored = key.area * key.thickness
                            * crate::fastfelt::stored(&key.law, end_elastic / key.thickness, &state);
                        felt_loss += force * (end_elastic - start_elastic) - (stored - old.stored_j);
                        old.stored_j = stored;
                        old.state = state;
                    }
                    old.overlap = end;
                }
                old.memory = memory;
                old.force = force;
                memory_left = memory_left.max(key.creep.deformation(&old.memory).abs());
            }
            if key.active {
                let clear = key.contacts.iter().all(|c| c.overlap <= 0.0);
                let landed = y < -CATCH_DISTANCE - 1e-10 && key.model.velocity(&key.motion) < 0.0;
                if clear && (landed || key.pending_strike.is_some()) {
                    catch_loss += key.model.energy(&key.motion, CATCH_DISTANCE) - key.rest_energy;
                    key.motion = key.rest;
                    key.active = false;
                    key.relaxing = true;
                    key.last_force = 0.0;
                    for c in &mut key.contacts {
                        c.overlap = -CATCH_DISTANCE - c.recession_m;
                        c.force = 0.0;
                        c.stored_j = 0.0;
                    }
                    if let Some(strike) = key.pending_strike.take() {
                        relaunch.push((ci, strike));
                    }
                }
            }
            if !key.active && key.relaxing && memory_left < 1.0e-12 {
                // Residual creep energy is below resolution: book it as felt loss.
                for c in &mut key.contacts {
                    felt_loss += key.creep.stored(&c.memory);
                    c.memory = relaxation::Memory::default();
                }
                key.relaxing = false;
            }
        }
        busy.retain(|&ci| self.keys[ci].active || self.keys[ci].relaxing);
        self.busy = busy;
        for (ci, strike) in relaunch {
            if self.keys[ci].slot.is_some() {
                self.launch(ci, strike);
            }
        }
        (felt_loss, shank_loss, catch_loss)
    }

    /// Return quiet strings to the static image (cold, at most one rebuild).
    /// Damped speaking strings and the never-damped duplex segments of one
    /// key retire independently.
    fn retire_quiet(&mut self) {
        if self.active.is_empty() || !self.cfg.static_attachment {
            return;
        }
        let mut retire = Vec::new();
        for (slot, ac) in self.active.iter().enumerate().rev() {
            let key = &self.keys[ac.ci];
            // A silent key with its dampers up is attached for what the board drives into it.
            if key.active || key.pending_strike.is_some() || ac.age < 2048 || (key.silent && self.lifted(ac.ci)) {
                continue;
            }
            let damped = self.is_damped(ac);
            let b = dot(&ac.gl, &self.bq);
            let bdot = dot(&ac.gl, &self.bvel);
            for s in &ac.segs {
                let threshold = if damped && !s.duplex { self.cfg.retire_damped_j } else { self.cfg.retire_ringing_j };
                if self.segment_energy(s, b, bdot) < threshold {
                    retire.push((slot, s.seg));
                }
            }
        }
        if !retire.is_empty() && let Err(e) = self.rebuild(&[], &retire) {
            self.last_error = Some(e);
        }
    }

    /// One exact extension half-flow per physical retained string, before or
    /// after its shared linear active/bank motion. Owed damper flows settle
    /// before reading those velocities. The returned mean forces apply their
    /// integrated impulses through both conjugate board participation rows.
    /// Physical axial loss is separate from the split's numerical work.
    fn step_stretch(&mut self, reuse_geometry: bool, allow_sleep: bool) -> f64 {
        if self.stretch_courses.is_empty() { return 0.0; }
        let dt = 0.5 * self.dt;
        let gate = self.cfg.stretch_dormancy_ratio;
        let sleep_ratio = if allow_sleep && gate > 0.0 { 0.25 * gate } else { 0.0 };
        let mut work = 0.0;
        let mut loss = 0.0;
        // The board does not move during these flows, nor between the two that
        // meet at a sample: the second finds it where the first read it.
        if !reuse_geometry {
            matvec(&self.stretch_rows, &self.bq, &mut self.stretch_at);
        }
        for ((&ci, at), push) in self.stretch_courses.iter()
            .zip(self.stretch_at.as_chunks::<2>().0)
            .zip(self.stretch_push.as_chunks_mut::<2>().0)
        {
            let [b, axial_bridge] = *at;
            let mut reaction = 0.0;
            let mut axial_reaction = 0.0;
            let active_slot = self.keys[ci].slot;
            for &si in &self.keys[ci].segs {
                let Some(st) = self.stretches[si].as_deref_mut() else { continue; };
                if st.is_dormant() {
                    if reuse_geometry {
                        // The support has not moved since the preceding half-flow.
                        let support = st.held_support();
                        let held = st.hold(support);
                        axial_reaction += self.segs[si].orient_axial(held.axial_reaction);
                        work += held.work;
                        loss += held.loss;
                        continue;
                    }
                    let off = self.segs[si].off;
                    let range = off..off + st.transverse_modes();
                    if st.strain_ratio(&self.q[range.clone()], &self.m.beta[range.clone()], b) < gate {
                        let held = st.hold(self.segs[si].orient_axial(axial_bridge));
                        axial_reaction += self.segs[si].orient_axial(held.axial_reaction);
                        work += held.work;
                        loss += held.loss;
                        continue;
                    }
                    match st.wake(&self.q[range.clone()], &self.m.beta[range.clone()], b, self.segs[si].orient_axial(axial_bridge)) {
                        Ok(wake_energy) => {
                            self.ledger.coupling_j += wake_energy;
                        }
                        Err(error) => {
                            self.last_error = Some(format!("key {}: {error}", self.keys[ci].midi));
                            continue;
                        }
                    }
                }
                if let Some(slot) = active_slot {
                    if let Some(s) = self.active[slot].segs.iter_mut().find(|s| s.seg == si)
                        && s.owed
                    {
                        settle_owed(s, &mut self.v[s.off..s.off + s.n]);
                        s.owed = false;
                    }
                }
                let off = self.segs[si].off;
                let range = off..off + st.transverse_modes();
                let kick = match st.step_gated(
                    &self.q[range.clone()],
                    &self.m.beta[range.clone()],
                    b,
                    self.segs[si].orient_axial(axial_bridge),
                    dt,
                    &mut self.v[range],
                    reuse_geometry,
                    sleep_ratio,
                ) {
                    Ok(kick) => kick,
                    Err(error) => {
                        self.last_error = Some(format!("key {}: {error}", self.keys[ci].midi));
                        continue;
                    }
                };
                reaction += kick.reaction;
                axial_reaction += self.segs[si].orient_axial(kick.axial_reaction);
                work += kick.work;
                loss += kick.loss;
                if kick.retired != 0.0 {
                    if kick.retired >= 0.0 {
                        self.ledger.retired_j += kick.retired;
                    } else {
                        self.ledger.coupling_j -= kick.retired;
                    }
                }
                if kick.out_of_domain {
                    self.counters.stretch_out_of_domain += 1;
                }
            }
            *push = [-dt * reaction, -dt * axial_reaction];
        }
        if self.stretch_push.iter().any(|&push| push != 0.0) {
            let before = dot(&self.bvel, &self.bvel);
            crate::dense::weighted_rows(&self.stretch_push, &self.stretch_rows, &mut self.bvel);
            work += 0.5 * (dot(&self.bvel, &self.bvel) - before);
        }
        self.ledger.coupling_j += work;
        loss
    }

    /// Number of keys configured with longitudinal string waves (`waves` rows).
    pub fn stretch_waves_keys(&self) -> usize {
        self.stretch_waves_keys
    }

    /// Number of currently dormant stretching segments under `stretch_dormancy_ratio`.
    pub fn stretch_dormant_segments(&self) -> usize {
        self.stretches.iter().flatten().filter(|st| st.is_dormant()).count()
    }

    /// Number of currently active (non-dormant) stretching segments.
    pub fn stretch_active_segments(&self) -> usize {
        self.stretches.iter().flatten().filter(|st| !st.is_dormant()).count()
    }

    /// Nonlinear extension storage and axial kinetic energy of one course [J],
    /// including its currently sympathetic segments. Unknown keys return None.
    pub fn string_extension_energy_j(&self, midi: u8) -> Option<f64> {
        let ci = self.key_index(midi)?;
        Some(self.extension_energy(ci))
    }

    fn extension_energy(&self, ci: usize) -> f64 {
        let Ok(at) = self.stretch_courses.binary_search(&ci) else { return 0.0 };
        let (transverse, along) = self.stretch_rows[2 * at * self.r..2 * (at + 1) * self.r].split_at(self.r);
        let (b, axial) = (dot(transverse, &self.bq), dot(along, &self.bq));
        self.keys[ci].segs.iter().filter_map(|&si| {
            self.stretches[si].as_deref().map(|st| {
                let off = self.segs[si].off;
                let range = off..off + st.transverse_modes();
                st.stored(&self.q[range.clone()], &self.m.beta[range], b, self.segs[si].orient_axial(axial))
            })
        }).sum()
    }

    /// Mechanical energy now stored in all retained strings, board, hammers and felt [J].
    pub fn stored_energy_j(&self) -> f64 {
        let r = self.r;
        let mut e = 0.5 * self.bvel.iter().map(|x| x * x).sum::<f64>();
        for (bi, course) in self.bank_courses.iter().enumerate() {
            let b = dot(&self.bank_gl[bi * r..(bi + 1) * r], &self.bq);
            for seg in &course.segs {
                for m in &self.bank[seg.start + seg.taken..seg.end] {
                    let y = self.q[m.k] - m.beta * b;
                    e += 0.5 * (self.v[m.k] * self.v[m.k] + m.w2 * y * y);
                }
            }
        }
        for i in 0..r {
            e += 0.5 * self.bq[i] * dot(&self.k_phys[i * r..(i + 1) * r], &self.bq);
        }
        for ac in &self.active {
            let b = dot(&ac.gl, &self.bq);
            for s in &ac.segs {
                let vel = self.seg_velocity(s);
                for (k, v) in (s.off..s.off + s.n).zip(vel.iter()) {
                    let x = self.q[k] - self.m.beta[k] * b;
                    e += 0.5 * v * v + 0.5 * self.m.w2[k] * x * x;
                }
            }
        }
        for &ci in &self.stretch_courses {
            e += self.extension_energy(ci);
        }
        for &ci in &self.busy {
            let key = &self.keys[ci];
            e += key.model.energy(&key.motion, CATCH_DISTANCE) - key.rest_energy;
            for c in &key.contacts {
                e += key.creep.stored(&c.memory);
                if key.active {
                    e += c.stored_j;
                }
            }
        }
        e
    }

    /// Refresh `stored_j` and `residual_j` (input - stored - dissipated - retired).
    pub fn close_ledger(&mut self) -> Ledger {
        self.ledger.stored_j = self.stored_energy_j();
        self.ledger.residual_j = self.ledger.input_j + self.ledger.coupling_j - self.ledger.stored_j
            - self.ledger.dissipated_j() - self.ledger.retired_j;
        self.ledger
    }

    /// Render `out.len()` samples of pressure divided by the fixed full scale.
    pub fn render(&mut self, out: &mut [f32]) {
        let scale = 1.0 / self.cfg.full_scale_pa;
        for x in out.iter_mut() {
            *x = (self.step() * scale) as f32;
        }
    }

    /// Second point receiver, if present, in the common baffle frame [m].
    pub fn partner_m(&self) -> Option<[f64; 3]> { self.partner_m }

    /// Replace both free-space integrals before the first step. Require
    /// identical clock, medium, receiver positions and ordered basis
    /// frequencies. The producer must use the same signed surface rows.
    /// The new integral includes the direct rays exactly once.
    pub fn enclose(&mut self, metadata: &[f64], weights: &[f32]) -> Result<(), &'static str> {
        let other = self.partner_m.ok_or("the field requires a receiver pair")?;
        if self.counters.samples != 0 || self.field.is_some() || self.atmospheric_propagation.is_some() {
            return Err("need a cold pair without a prior field or propagation model");
        }
        let gas = self.acoustic_gas;
        let rates = [self.cfg.sample_rate as f64, gas.density, gas.sound_speed];
        if metadata.len() != 9 + self.r || metadata[..3] != rates
            || metadata[3..6] != self.cfg.microphone_m || metadata[6..9] != other
            || metadata[9..] != self.board_freq_hz
        {
            return Err("field clock, gas, geometry or modal basis does not match");
        }
        self.field = Some(Box::new(crate::field::FieldPair::new(
            self.cfg.sample_rate, self.r, weights)?));
        Ok(())
    }

    /// Spatial support in mechanical frames, zero for a free-space receiver.
    pub fn field_support(&self) -> usize {
        self.field.as_ref().map_or(0, |f| f.support())
    }

    /// Consecutive left and right planes, both pressure divided by the
    /// same fixed scale. Refuse a malformed request before advancing.
    pub fn render_pair(&mut self, out: &mut [f32]) -> Result<(), &'static str> {
        if self.partner.is_none() || !out.len().is_multiple_of(2) {
            return Err("need a second receiver and equal channel lengths");
        }
        let scale = 1. / self.cfg.full_scale_pa;
        let (left, right) = out.split_at_mut(out.len()/2);
        for (l, r) in left.iter_mut().zip(right) {
            *l = (self.step()*scale) as f32;
            *r = (self.partner_pa*scale) as f32;
        }
        Ok(())
    }

    // ------------------------------------------------------------------
    // Observation (display only; never feeds back into the mechanics).
    // ------------------------------------------------------------------

    /// Exact gas used by the receiver and, with source-material sections, the
    /// retained transverse modes' cylinder resistance.
    #[must_use]
    pub const fn acoustic_gas(&self) -> fs_material::gas::GasState {
        self.acoustic_gas
    }

    /// Per-path propagation laws and original filter/delay receipts used by
    /// the actual pressure convolution; absent on the lossless reference path.
    pub fn atmospheric_propagation(&self) -> Option<&GasPropagationReport> {
        self.atmospheric_propagation.as_deref()
    }

    /// Gas-only velocity-loss rates [1/s] of the first speaking unison member,
    /// in the same granted partial order as `partials_hz`. These are the coefficients
    /// used in both the dynamic and silent-string flow, before mode retirement.
    /// None means an effective scale without a resolved radius/loss separation.
    pub fn string_gas_drag_rates_per_s(&self, midi: u8) -> Option<&[f64]> {
        if self.string_gas_drag_rates.is_empty() { return None; }
        let ci = self.key_index(midi)?;
        let (n, _) = self.grant(ci);
        let seg = self.segs.iter().find(|s| s.course == ci && !s.duplex)?;
        Some(&self.string_gas_drag_rates[seg.off..seg.off + n])
    }

    /// Physical bare-board (FE) modal displacements, mass-normalized.
    pub fn board_coordinates(&self, out: &mut [f64]) {
        let mut st = vec![0.0; self.r];
        matvec(&self.phi, &self.bq, &mut st);
        matvec(&self.phi_s, &st, out);
    }
    /// The last velocity sent to the receiver, expressed in the original
    /// board basis. This is the time derivative of `board_coordinates`
    /// before time sampling. No finite differences of the display trace.
    pub fn board_velocities(&mut self, out: &mut [f64]) -> Result<(), &'static str> {
        if out.len() != self.r {
            return Err("supply one velocity per soundboard coordinate");
        }
        self.observe_pending();
        matvec(&self.phi_s, &self.st_v, out);
        Ok(())
    }
    /// Strike and elastic bridge load of a dynamically admitted course.
    /// Observing never commits, replays or relaxes a contact.
    pub fn strike_probe(&self, midi: u8) -> Option<StrikeProbe> {
        let ci = self.key_index(midi)?;
        let key = &self.keys[ci];
        let ac = &self.active[key.slot?];
        let b = dot(&ac.gl, &self.bq);
        let mut probe = StrikeProbe {
            members: key.contacts.len(),
            flying: key.active,
            crown_m: key.model.position(&key.motion),
            speed_m_s: key.model.velocity(&key.motion),
            jack_m: key.model.jack_position(&key.motion),
            bridge_m: b,
            bridge_m_s: if self.unobserved.is_empty() { self.bridge_velocity(midi)? } else { dot(&ac.gl, &self.bvel) },
            ..StrikeProbe::default()
        };
        for s in &ac.segs {
            // V = (T/L)b²/2 + sum w²(z - beta b)²/2
            probe.spring_n -= self.segs[s.seg].t_over_l * b;
            for k in s.off..s.off + s.n {
                probe.spring_n += self.m.w2[k] * self.m.beta[k] * (self.q[k] - self.m.beta[k] * b);
            }
            if !s.duplex {
                let i = s.member;
                probe.wire_m[i] = self.contact_position_at(s, b);
                let face = &key.contacts[i];
                if key.active && face.enabled {
                    probe.force_n[i] = face.force;
                    probe.elastic_m[i] = (face.overlap - key.creep.deformation(&face.memory)).max(0.0);
                }
            }
        }
        Some(probe)
    }
    /// Physical bridge velocity under a key [m/s] (sounding or not).
    pub fn bridge_velocity(&self, midi: u8) -> Option<f64> {
        let ci = self.key_index(midi)?;
        let g = &self.g_st[ci * self.r..(ci + 1) * self.r];
        if self.unobserved.is_empty() {
            return Some(dot(g, &self.st_v));
        }
        let mut now = vec![0.0; self.r];
        matvec(&self.phi, &self.bvel, &mut now);
        Some(dot(g, &now))
    }
    /// Total felt force of a key's hammer during the last step [N].
    pub fn hammer_force(&self, midi: u8) -> Option<f64> {
        self.key_index(midi).map(|ci| self.keys[ci].last_force)
    }
    /// Hammer crown position [m] relative to the undeflected string plane.
    pub fn hammer_position(&self, midi: u8) -> Option<f64> {
        self.key_index(midi).map(|ci| self.keys[ci].model.position(&self.keys[ci].motion))
    }
    pub fn stations() -> usize { SHAPE_STATIONS }

    /// Flat snapshot for drawing. Layout (f32):
    /// `[n_keys, stations, board_modes, sustain, ledger x10, counters x4, coupling_j,`
    /// ` board coordinates (bare, m sqrt(kg)) x board_modes,`
    /// ` per key: midi, held, damped, hammer_y_m, hammer_force_n, relative_energy_j,`
    /// `          partials, strings, bridge_m, y(x_j) x stations ]`.
    pub fn snapshot(&mut self, out: &mut Vec<f32>) {
        out.clear();
        let ledger = self.close_ledger();
        out.extend_from_slice(&[self.active.len() as f32, SHAPE_STATIONS as f32, self.r as f32, self.sustain as f32]);
        out.extend_from_slice(&[
            ledger.input_j as f32, ledger.stored_j as f32, ledger.dissipated_j() as f32, ledger.residual_j as f32,
            ledger.string_loss_j as f32, ledger.board_loss_j as f32, ledger.damper_loss_j as f32,
            (ledger.felt_loss_j + ledger.shank_loss_j) as f32, ledger.catch_loss_j as f32, ledger.retired_j as f32,
        ]);
        out.extend_from_slice(&[
            self.dynamic_modes() as f32, self.dynamic_strings() as f32, self.counters.peak_pa as f32,
            self.counters.forced_retirements as f32, ledger.coupling_j as f32,
        ]);
        let mut bare = vec![0.0; self.r];
        self.board_coordinates(&mut bare);
        out.extend(bare.iter().map(|x| *x as f32));
        for slot in 0..self.active.len() {
            let (ci, n) = (self.active[slot].ci, self.active[slot].shape_n);
            if n > 0 && self.shape_cache[ci].as_ref().is_none_or(|(count, _)| *count != n) {
                let c = &self.courses[ci];
                let root = (0.5 * c.linear_density_kg_m * c.length_m).sqrt();
                let mut shape = Vec::with_capacity(SHAPE_STATIONS * n);
                for j in 0..SHAPE_STATIONS {
                    let x = (j as f64 + 0.5) / SHAPE_STATIONS as f64;
                    for p in 1..=n {
                        shape.push(((p as f64 * PI * x).sin() / root) as f32);
                    }
                }
                self.shape_cache[ci] = Some((n, shape));
            }
        }
        for ac in &self.active {
            let key = &self.keys[ac.ci];
            let b = dot(&ac.gl, &self.bq);
            out.push(f32::from(key.midi));
            out.push(if key.held { 1.0 } else { 0.0 });
            out.push(if self.is_damped(ac) { 1.0 } else { 0.0 });
            out.push(key.model.position(&key.motion) as f32);
            out.push(key.last_force as f32);
            out.push(self.relative_energy(ac) as f32);
            out.push(ac.shape_n as f32);
            out.push(ac.segs.iter().filter(|s| !s.duplex).count() as f32);
            out.push(b as f32);
            let n = ac.shape_n;
            let shape = if n > 0 {
                self.shape_cache[ac.ci].as_ref().map(|(_, s)| s.as_slice())
            } else {
                None
            };
            for j in 0..SHAPE_STATIONS {
                let x = (j as f64 + 0.5) / SHAPE_STATIONS as f64;
                let mut y = x * b;
                if let Some(table) = shape {
                    let row = &table[j * n..(j + 1) * n];
                    for (p, g) in row.iter().enumerate() {
                        let k = ac.shape_off + p;
                        y += f64::from(*g) * (self.q[k] - self.m.beta[k] * b);
                    }
                }
                out.push(y as f32);
            }
        }
    }

    /// Partial frequencies [Hz] the model would retain for a key (member 0).
    pub fn partials_hz(&self, midi: u8) -> Vec<f64> {
        let Some(ci) = self.key_index(midi) else { return Vec::new(); };
        let (n, _) = self.grant(ci);
        let seg = &self.segs[self.keys[ci].segs[0]];
        self.m.omega[seg.off..seg.off + n].iter().map(|w| w / TAU).collect()
    }
    /// (speaking partials, duplex partials, dynamic modes) granted to a key.
    pub fn grant_for(&self, midi: u8) -> Option<(usize, usize, usize)> {
        let ci = self.key_index(midi)?;
        let (n, d) = self.grant(ci);
        let key = &self.keys[ci];
        let speaking = key.segs.iter().filter(|&&s| !self.segs[s].duplex).count();
        let duplex = key.segs.len() - speaking;
        Some((n, d, speaking * n + if self.cfg.duplex { duplex * d } else { 0 }))
    }
}
