//! Multimodal characteristic-line runtime (music bead
//! `frankensim-music-v8-root-3ez8g.4.2`): the PLAY image for brass —
//! per-valve-combination exact-FIR reflectance lines realized from the
//! fs-duct MULTIMODAL TMM authority, terminated into an analytic or full-band
//! tabulated mouth load. An explicitly requested diagnostic splice retains its
//! disclosed analytic fallback. Lines switch at block boundaries with a D17 state
//! lift that carries the in-flight outgoing-wave history.
//!
//! REALIZATION DOCTRINE (the §6.2 bake-off this module documents): at a
//! brass input plane the higher m = 0 modes are DEEPLY evanescent (an
//! 8 mm throat puts mode 1's local cutoff near 26 kHz), so the
//! MM-derived plane-source reflectance — which already
//! contains every interior mode-conversion round trip — is what a
//! plane-driven source sees when higher inlet flows vanish. The DOMINANT
//! realization is therefore one exact-FIR line with that closure; the FULL-MATRIX realization
//! ([`MatrixFirLine`], N^2 FIRs) exists as the bake-off arm and for
//! sources that genuinely inject higher modes, subject to complete-operator
//! convergence and finite-grid power admission. A passive plane entry cannot
//! qualify a higher-mode FIR. Test ml-002 keeps a successful one-mode runtime
//! comparison and witnesses the refused active higher-mode realization.
//! Both consumers retain the authority's native reflected waves through inlet
//! impedance poles and convert them directly to their constant real references.
//!
//! CONJUGATION DISCIPLINE (the pinned ~50%-error-floor trap): fs-duct
//! is `e^{-i omega t}`; the DFT that makes a CAUSAL impulse response is
//! `e^{+i omega t}`. Every reflectance sample is conjugated into the
//! DFT grid exactly as `fs_couple::driving_point` does; the causality
//! gate (ml-006) is the executable witness.

use fs_duct::modal::{ModalReflectionResponse, PreparedModalDuct};
#[cfg(test)]
use fs_duct::modal::{mm_input_impedance, mm_input_impedance_load, mm_input_impedance_tabulated};
use fs_duct::{Duct, DuctError, LossModel, MouthLoad, Segment, TabulatedLoad, Termination};
use fs_fft::{C64 as FftC64, Fft};
use fs_material::gas::GasState;
use fs_math::c64::C64;
use fs_vfit::discretize::{DelayedFilter, DiscretizeError};
#[cfg(test)]
use fs_vfit::discretize::reflectance;
use fs_vfit::scattering::ScatteringResponse;

mod matrix_admission;

/// Full-state smooth-profile modal reflection on the shared exact-ZOH owner.
pub mod continuous;

/// Qualified passive causal realization of independently matched, lossless
/// evanescent ports, including an explicit uniform-cylinder runtime.
pub mod evanescent;

/// Typed refusals from the multimodal line runtime.
#[derive(Debug)]
pub enum MmLineError {
    /// A configuration or geometry parameter is unusable.
    Invalid {
        /// Diagnosis.
        what: &'static str,
    },
    /// The underlying duct authority refused.
    Duct(DuctError),
    /// The realized line refused.
    Discrete(DiscretizeError),
    /// The shared line ladder reached `max_taps` before every combo converged.
    LadderUnconverged {
        /// Ceiling reached [taps].
        max_taps: usize,
        /// Worst combo's fourth-quarter tail energy at the ceiling.
        tail_energy: f64,
        /// Worst combo's first-three-peak shift [cents] at the ceiling.
        peak_shift_cents: f64,
    },
    /// The complete matrix's causal prefix still changes at the FIR ceiling.
    MatrixPrefixUnconverged {
        /// Ceiling reached [taps].
        max_taps: usize,
        /// Squared relative Frobenius change over the common causal prefix.
        prefix_change_energy: f64,
        /// The shared ladder's energy tolerance.
        tolerance: f64,
    },
}

impl core::fmt::Display for MmLineError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            MmLineError::Invalid { what } => write!(f, "FS-COUPLE-MMLINE: {what}"),
            MmLineError::Duct(e) => write!(f, "FS-COUPLE-MMLINE duct: {e}"),
            MmLineError::Discrete(e) => write!(f, "FS-COUPLE-MMLINE line: {e:?}"),
            MmLineError::LadderUnconverged {
                max_taps,
                tail_energy,
                peak_shift_cents,
            } => write!(
                f,
                "FS-COUPLE-MMLINE: line ladder reached {max_taps} taps before convergence \
                 (worst tail_energy {tail_energy:.3e}, worst peak shift {peak_shift_cents:.3} c)"
            ),
            MmLineError::MatrixPrefixUnconverged {
                max_taps,
                prefix_change_energy,
                tolerance,
            } => write!(
                f,
                "FS-COUPLE-MMLINE: matrix causal prefix did not converge at {max_taps} taps \
                 (relative change energy {prefix_change_energy:.3e}, tolerance {tolerance:.3e})"
            ),
        }
    }
}

impl core::error::Error for MmLineError {}

impl From<DuctError> for MmLineError {
    fn from(e: DuctError) -> Self {
        MmLineError::Duct(e)
    }
}

impl From<DiscretizeError> for MmLineError {
    fn from(e: DiscretizeError) -> Self {
        MmLineError::Discrete(e)
    }
}

/// How the multimodal lines terminate at the mouth.
#[derive(Clone, Copy)]
pub enum MmLoad<'a> {
    /// A closed analytic termination (its own validity refusals apply
    /// at every DFT bin).
    Analytic(Termination),
    /// Complete flanged-aperture radiation matrix in the retained radial basis.
    /// The supplied exterior gas owns every mutual/higher-mode load; the bore
    /// keeps its own gas, with equal static pressure required. Every DFT bin and
    /// the near-DC limit use this physical matrix without a scalar fallback.
    /// The existing mode count, axial and FIR ladders retain their original
    /// meaning; the exterior ka ceiling must cover the complete Nyquist band.
    FlangedModal(&'a GasState),
    /// Strict full-band table with a matching mouth reference and explicit DC
    /// limit. Every positive DFT bin comes from this table; no fallback exists.
    Tabulated(&'a TabulatedLoad),
    /// Common selector retained for an explicit refusal: staircase time-domain
    /// lines currently require an analytic or referenced tabulated mouth.
    Matched,
    /// The tabulated bell load INSIDE its support, an analytic fallback
    /// outside it — the splice bins are counted and disclosed in the
    /// realization receipt, never silent.
    TabulatedWithFallback {
        /// The baked table (bead zolja).
        table: &'a TabulatedLoad,
        /// Fallback termination for DFT bins outside the support.
        fallback: Termination,
    },
}

impl<'a> From<MouthLoad<'a>> for MmLoad<'a> {
    fn from(load: MouthLoad<'a>) -> Self {
        match load {
            MouthLoad::Analytic(termination) => Self::Analytic(termination),
            MouthLoad::Tabulated(table) => Self::Tabulated(table),
            MouthLoad::Matched => Self::Matched,
        }
    }
}

impl<'a> From<&MmLoad<'a>> for MmLoad<'a> {
    fn from(load: &MmLoad<'a>) -> Self {
        *load
    }
}

impl MmLoad<'_> {
    fn is_strict(self) -> bool {
        matches!(self, Self::Tabulated(_) | Self::FlangedModal(_))
    }
}

/// Mouth loads for a bank of valve-combination ducts.
///
/// Each table's physical reference belongs to its own original duct. Changing
/// a valve path does not authorize moving or rebinding a table's mouth plane.
#[derive(Clone, Copy)]
pub enum MmBankLoad<'a> {
    /// One load shared by every duct; its reference must match every combo.
    Shared(MmLoad<'a>),
    /// One load per duct, in the same order as the ducts and labels.
    PerCombo(&'a [MmLoad<'a>]),
}

impl<'a> From<MmLoad<'a>> for MmBankLoad<'a> {
    fn from(load: MmLoad<'a>) -> Self {
        Self::Shared(load)
    }
}

impl<'a> From<&MmLoad<'a>> for MmBankLoad<'a> {
    fn from(load: &MmLoad<'a>) -> Self {
        Self::Shared(*load)
    }
}

impl<'a> From<MouthLoad<'a>> for MmBankLoad<'a> {
    fn from(load: MouthLoad<'a>) -> Self {
        Self::Shared(load.into())
    }
}

impl<'a> MmBankLoad<'a> {
    fn at(self, combo: usize) -> MmLoad<'a> {
        match self {
            Self::Shared(load) => load,
            Self::PerCombo(loads) => loads[combo],
        }
    }
}

/// Configuration for one bank realization.
#[derive(Debug, Clone, Copy)]
pub struct MmLineConfig {
    /// Audio sample rate [Hz].
    pub sample_rate_hz: u32,
    /// Retained mode count (>= 1; the plane mode is mode 0).
    pub n_modes: usize,
    /// Staircase density multiplier for the MM authority.
    pub extra_slices: usize,
    /// Loss model handed to the authority.
    pub loss: LossModel,
}

/// One realized combo's receipt.
#[derive(Debug, Clone)]
pub struct MmComboReceipt {
    /// Caller label (valve combination name).
    pub label: String,
    /// FIR length (= FFT size).
    pub n_fft: usize,
    /// Geometric round-trip delay [samples].
    pub round_trip_samples: f64,
    /// DFT bins served by the tabulated load.
    pub table_bins: usize,
    /// Positive DFT bins served analytically, including diagnostic fallback
    /// bins. This is zero for a strict tabulated load.
    pub fallback_bins: usize,
    /// Peak `|R|` over the 4x-oversampled realization grid (must satisfy `<= 1 + 1e-12` without clipping).
    pub peak_reflectance: f64,
    /// Number of [`crate::driving_point::LineLadder`] rungs evaluated to reach convergence.
    pub rungs_tried: usize,
    /// Relative energy in the fourth quarter `[3*n_fft/4 .. n_fft)` at convergence.
    pub tail_energy: f64,
    /// Worst shift in cents of the first three impedance peaks vs the preceding rung.
    pub peak_shift_cents: f64,
    /// Peak pairs compared, at most ten: the first `|Z|` peaks above 45 Hz of
    /// the stored taps and of the spectrum they were realized from, on the
    /// same `n_fft` bins.
    pub image_peaks: usize,
    /// Worst frequency difference of those pairs [cents], taps against the
    /// spectrum. Printed, not refused; `NaN` when no pair was found.
    pub image_worst_cents: f64,
    /// Worst level difference of those pairs [dB]; `NaN` when no pair was found.
    pub image_worst_db: f64,
}

/// A record of one valve switch's state lift.
#[derive(Debug, Clone)]
pub struct MmLiftRecord {
    /// Combo switched from.
    pub from: usize,
    /// Combo switched to.
    pub to: usize,
    /// History samples carried into the new line.
    pub carried: usize,
    /// The lift map's name.
    pub lift: &'static str,
}

/// The per-valve-combination multimodal line bank: exact-FIR
/// plane-mode reflectance lines sharing one sample clock, switched with
/// the carry-outgoing-history lift.
pub struct MmLineBank {
    lines: Vec<DelayedFilter>,
    taps: Vec<Vec<f64>>,
    receipts: Vec<MmComboReceipt>,
    active: usize,
    dt: f64,
    zc0: f64,
    lift_log: Vec<MmLiftRecord>,
    fade_old: Option<DelayedFilter>,
    fade_remaining: usize,
    fade_total: usize,
}

/// Evaluate native input reflection, falling back to `LossModel::Bessel` only when
/// `LossModel::WideTube` refuses a low-frequency DFT bin below `s = 10`.
fn mm_reflection_at(
    geometry: &PreparedModalDuct<'_>,
    gas: &GasState,
    omega: f64,
    loss: LossModel,
    termination: Termination,
) -> Result<ModalReflectionResponse, MmLineError> {
    with_bessel_fallback(loss, |loss| {
        geometry.input_reflection(gas, omega, loss, termination)
    })
}

/// Sample the plane-mode load for one DFT bin under the splice policy.
fn resolve_load(
    geometry: &PreparedModalDuct<'_>,
    gas: &GasState,
    omega: f64,
    loss: LossModel,
    load: &MmLoad<'_>,
) -> Result<(ModalReflectionResponse, bool), MmLineError> {
    match load {
        MmLoad::Analytic(t) => Ok((mm_reflection_at(geometry, gas, omega, loss, *t)?, false)),
        MmLoad::FlangedModal(exterior) => {
            let response = |loss| geometry.input_reflection_flanged(gas, exterior, omega, loss);
            Ok((with_bessel_fallback(loss, response)?, false))
        }
        MmLoad::Tabulated(table) => {
            let response = |loss| geometry.input_reflection_tabulated(gas, omega, loss, table);
            Ok((with_bessel_fallback(loss, response)?, true))
        }
        MmLoad::Matched => Err(matched_refusal()),
        MmLoad::TabulatedWithFallback { table, fallback } => {
            let (lo, hi) = table.support();
            if omega >= lo && omega <= hi {
                let resp = with_bessel_fallback(loss, |loss| {
                    geometry.input_reflection_tabulated(gas, omega, loss, table)
                })?;
                Ok((resp, true))
            } else {
                Ok((mm_reflection_at(geometry, gas, omega, loss, *fallback)?, false))
            }
        }
    }
}

fn with_bessel_fallback(
    loss: LossModel,
    mut response: impl FnMut(LossModel) -> Result<ModalReflectionResponse, DuctError>,
) -> Result<ModalReflectionResponse, MmLineError> {
    match response(loss) {
        Err(DuctError::TooNarrow { .. }) if matches!(loss, LossModel::WideTube) => {
            Ok(response(LossModel::Bessel)?)
        }
        result => Ok(result?),
    }
}

fn matched_refusal() -> MmLineError {
    MmLineError::Invalid {
        what: "matched continuation is not admitted by staircase lines; supply an analytic or referenced tabulated mouth",
    }
}

/// Preflight the entire requested ladder: its ceiling has the lowest positive
/// frequency. A later refinement must not change the source of a load bin.
fn validate_mouth_load(
    duct: &Duct,
    gas: &GasState,
    load: &MmLoad<'_>,
    sample_rate_hz: u32,
    max_taps: usize,
) -> Result<(), MmLineError> {
    if matches!(load, MmLoad::Matched) {
        return Err(matched_refusal());
    }
    if let MmLoad::FlangedModal(exterior) = load {
        if gas.pressure != exterior.pressure {
            return Err(DuctError::BadParameter {
                what: "duct and exterior need a common static pressure; mean flow is not modeled",
            }.into());
        }
        let radius = duct.segments.last().ok_or(DuctError::EmptyDuct)?.outlet_radius();
        // The physical radiation quadrature must cover every later DFT rung.
        // One mode suffices to admit gas, geometry and the shared ka ceiling.
        fs_duct::flanged::flanged_modal_impedance(
            exterior, radius, core::f64::consts::PI * f64::from(sample_rate_hz), 1,
        )?;
    }
    if let MmLoad::Tabulated(table) = load {
        let radius = duct
            .segments
            .last()
            .ok_or(DuctError::EmptyDuct)?
            .outlet_radius();
        table.validate_mouth(duct_axial_length(duct), radius, gas)?;
        let dt = 1.0 / f64::from(sample_rate_hz);
        for bin in [1, max_taps / 2] {
            table.z_at(core::f64::consts::TAU * bin as f64 / (max_taps as f64 * dt))?;
        }
    }
    Ok(())
}

fn dc_response(
    geometry: &PreparedModalDuct<'_>,
    gas: &GasState,
    loss: LossModel,
    load: &MmLoad<'_>,
) -> Result<ModalReflectionResponse, MmLineError> {
    if let MmLoad::Tabulated(table) = load {
        let mouth = table.mouth().ok_or(MmLineError::Invalid {
            what: "tabulated line requires a mouth reference and DC limit",
        })?;
        with_bessel_fallback(loss, |loss| {
            geometry.input_reflection_load(
                gas,
                1.0e-3,
                loss,
                C64::new(mouth.dc_impedance, 0.0),
            )
        })
    } else {
        resolve_load(geometry, gas, 1.0e-3, loss, load).map(|(response, _)| response)
    }
}

fn admit_plane_reflection(reflection: C64) -> Result<C64, MmLineError> {
    if !reflection.re.is_finite() || !reflection.im.is_finite() || reflection.abs() > 1.0 + 1.0e-12
    {
        return Err(MmLineError::Invalid {
            what: "strict multimodal mouth response is not finite and passive",
        });
    }
    Ok(reflection)
}

fn duct_axial_length(duct: &Duct) -> f64 {
    duct.segments
        .iter()
        .map(Segment::axial_length)
        .sum()
}

fn input_radius(duct: &Duct) -> Result<f64, MmLineError> {
    match duct.segments.first() {
        Some(&Segment::Cylinder { radius, .. }) => Ok(radius),
        Some(&Segment::Cone { inlet_radius, .. }) => Ok(inlet_radius),
        _ => Err(MmLineError::Invalid {
            what: "combo must start with a cylinder or cone",
        }),
    }
}

impl MmLineBank {
    /// Realize one exact-FIR plane-mode line per valve combination.
    ///
    /// All combos share the bank's FFT size, so the switch lift is a plain
    /// history copy. That size comes from the [`crate::driving_point::LineLadder`]
    /// convergence ladder over every combo jointly. Passivity
    /// (`max |R(e^{iωΔt})| <= 1`) is verified on the 4x-oversampled grid
    /// without `1/peak` clipping.
    /// [`MouthLoad::Tabulated`] requires a matching physical mouth reference and
    /// covers the whole ladder's positive-frequency band. Its declared DC load
    /// passes through the same multimodal bore; no analytic splice is inferred.
    /// Use [`MmBankLoad::PerCombo`] when each duct needs its own referenced load.
    /// All loads are admitted against their corresponding ducts before the
    /// shared FFT ladder starts; no reference plane is inferred or relocated.
    ///
    /// # Errors
    /// [`MmLineError`] on refusal: geometry, authority, non-passivity, or
    /// [`MmLineError::LadderUnconverged`] at the ladder ceiling.
    #[allow(clippy::too_many_lines)] // one realization pipeline
    pub fn new<'a>(
        ducts: &[Duct],
        labels: &[&str],
        gas: &GasState,
        load: impl Into<MmBankLoad<'a>>,
        config: &MmLineConfig,
    ) -> Result<MmLineBank, MmLineError> {
        let loads = load.into();
        if ducts.is_empty() || ducts.len() != labels.len() {
            return Err(MmLineError::Invalid {
                what: "combos and labels must be non-empty and match",
            });
        }
        if let MmBankLoad::PerCombo(per_combo) = loads {
            if per_combo.len() != ducts.len() {
                return Err(MmLineError::Invalid {
                    what: "per-combo loads must match the ducts and labels in count and order",
                });
            }
        }
        if config.sample_rate_hz == 0 {
            return Err(MmLineError::Invalid {
                what: "sample rate must be positive",
            });
        }
        let dt = 1.0 / f64::from(config.sample_rate_hz);
        let r_in = input_radius(&ducts[0])?;
        let zc0 = gas.density * gas.sound_speed / (core::f64::consts::PI * r_in * r_in);
        let ladder = crate::driving_point::LineLadder::default();

        let mut max_geo_delay = 0.0_f64;
        let mut delays = Vec::with_capacity(ducts.len());
        for (combo, duct) in ducts.iter().enumerate() {
            if (input_radius(duct)? - r_in).abs() > 1e-12 * r_in {
                return Err(MmLineError::Invalid {
                    what: "every combo must share the input radius (one zc)",
                });
            }
            let length = duct_axial_length(duct);
            if !(length > 0.0) {
                return Err(MmLineError::Invalid {
                    what: "combo needs positive axial length",
                });
            }
            let geo_delay = 2.0 * length / gas.sound_speed / dt;
            if geo_delay < 2.0 {
                return Err(MmLineError::Invalid {
                    what: "round-trip delay below two samples",
                });
            }
            if !(4.0 * geo_delay <= ladder.max_taps as f64) {
                return Err(MmLineError::Invalid {
                    what: "round trip does not fit the 65536-tap line ladder",
                });
            }
            max_geo_delay = max_geo_delay.max(geo_delay);
            delays.push(geo_delay);
            validate_mouth_load(
                duct,
                gas,
                &loads.at(combo),
                config.sample_rate_hz,
                ladder.max_taps,
            )?;
        }
        // Every frequency and ladder rung sees the same source geometry and
        // radial basis. Gas-dependent propagation and mouth loads stay live.
        let geometries: Vec<_> = ducts.iter()
            .map(|duct| PreparedModalDuct::new(duct, config.n_modes, config.extra_slices))
            .collect::<Result<_, _>>()?;

        // DC: each combo's own plane-reflectance limit (DC flow resistance
        // keeps a lossy bore off -1). A fixed -1 that disagrees with bin 1 is
        // a spectral jump, which leaves an N-independent tail in the IR.
        let r_dc: Vec<C64> = geometries
            .iter()
            .enumerate()
            .map(|(combo, geometry)| {
                let load = loads.at(combo);
                if load.is_strict() {
                    let response = dc_response(geometry, gas, config.loss, &load)?;
                    let r = admit_plane_reflection(response.plane_reflection(zc0)?)?;
                    return Ok(C64::new(r.re, 0.0));
                }
                Ok(resolve_load(geometry, gas, 1.0e-3, config.loss, &load)
                    .ok()
                    .and_then(|(resp, _)| resp.plane_reflection(zc0).ok())
                    .filter(|r| r.re.is_finite())
                    .map_or(C64::new(-1.0, 0.0), |r| {
                        C64::new(r.re.clamp(-1.0, 1.0), 0.0)
                    }))
            })
            .collect::<Result<_, MmLineError>>()?;

        // Shared convergence ladder (DEF-02, bead .82). One FFT size for
        // every combo keeps the switch lift a plain history copy. Start at
        // four round trips of the longest bore and double until EVERY combo
        // has tail energy < tail_tol and first-three-peak shift < peak_tol.
        struct Rung {
            r_pos: Vec<C64>,
            from_table: Vec<bool>,
            peaks: Vec<f64>,
            ir: Vec<f64>,
            peak: f64,
            tail_energy: f64,
            shift: f64,
        }
        let mut rungs: Vec<Rung> = ducts
            .iter()
            .map(|_| Rung {
                r_pos: Vec::new(),
                from_table: Vec::new(),
                peaks: Vec::new(),
                ir: Vec::new(),
                peak: 0.0,
                tail_energy: f64::INFINITY,
                shift: f64::INFINITY,
            })
            .collect();
        let mut n_fft = ((4.0 * max_geo_delay).ceil() as usize)
            .max(256)
            .next_power_of_two()
            .min(ladder.max_taps / 2)
            .max(256);
        let mut rungs_tried = 0usize;
        loop {
            rungs_tried += 1;
            let half = n_fft / 2;
            let mut all_converged = true;
            for (combo, geometry) in geometries.iter().enumerate() {
                let load = loads.at(combo);
                let rung = &mut rungs[combo];
                let mut r_pos = vec![C64::ZERO; half + 1];
                let mut from_table = vec![false; half + 1];
                r_pos[0] = r_dc[combo];
                let fresh: Vec<usize> = if rung.r_pos.is_empty() {
                    (1..=half).collect()
                } else {
                    // Reuse the even bins (bit-identical frequencies).
                    for (k_prev, (&v, &t)) in rung.r_pos.iter().zip(&rung.from_table).enumerate() {
                        r_pos[2 * k_prev] = v;
                        from_table[2 * k_prev] = t;
                    }
                    (1..half).step_by(2).collect()
                };
                for k in fresh {
                    let omega = core::f64::consts::TAU * k as f64 / (n_fft as f64 * dt);
                    let (response, table) = resolve_load(geometry, gas, omega, config.loss, &load)?;
                    from_table[k] = table;
                    r_pos[k] = response.plane_reflection(zc0)?;
                    if load.is_strict() {
                        admit_plane_reflection(r_pos[k])?;
                    }
                }
                let geo_delay = delays[combo];
                let ir = crate::driving_point::realize_reflectance_ir_from_positive_spectrum(
                    &r_pos, n_fft, geo_delay, true,
                );
                let total_energy: f64 = ir.iter().map(|&h| h * h).sum();
                let tail_sum: f64 = ir[3 * (n_fft / 4)..].iter().map(|&h| h * h).sum();
                let tail_energy = if total_energy > 0.0 {
                    tail_sum / total_energy
                } else {
                    0.0
                };
                let (peak, peaks) = crate::driving_point::analyze_reflectance_ir(&ir, dt, geo_delay);
                let shift = if rungs_tried == 1 {
                    f64::INFINITY
                } else {
                    peak_shift_cents(&rung.peaks, &peaks)
                };
                all_converged &= (n_fft as f64) > geo_delay + 2.0
                    && tail_energy < ladder.tail_tol
                    && shift < ladder.peak_tol_cents;
                *rung = Rung {
                    r_pos,
                    from_table,
                    peaks,
                    ir,
                    peak,
                    tail_energy,
                    shift,
                };
            }
            if all_converged {
                break;
            }
            if n_fft >= ladder.max_taps {
                return Err(MmLineError::LadderUnconverged {
                    max_taps: ladder.max_taps,
                    tail_energy: rungs.iter().map(|r| r.tail_energy).fold(0.0, f64::max),
                    peak_shift_cents: rungs.iter().map(|r| r.shift).fold(0.0, f64::max),
                });
            }
            n_fft *= 2;
        }

        let mut lines = Vec::with_capacity(ducts.len());
        let mut taps = Vec::with_capacity(ducts.len());
        let mut receipts = Vec::with_capacity(ducts.len());
        for (combo, (rung, &label)) in rungs.into_iter().zip(labels).enumerate() {
            if rung.peak > 1.0 + 1.0e-12 {
                return Err(MmLineError::Invalid {
                    what: "realized multimodal line violates 4x-oversampled passivity",
                });
            }
            let table_bins = rung.from_table[1..].iter().filter(|&&t| t).count();
            let (image_peaks, image_worst_cents, image_worst_db) =
                image_peak_error(&rung.r_pos, &rung.ir, dt);
            lines.push(DelayedFilter::from_impulse_response(dt, rung.ir.clone())?);
            taps.push(rung.ir);
            receipts.push(MmComboReceipt {
                label: label.to_string(),
                n_fft,
                round_trip_samples: delays[combo],
                table_bins,
                fallback_bins: n_fft / 2 - table_bins,
                peak_reflectance: rung.peak,
                rungs_tried,
                tail_energy: rung.tail_energy,
                peak_shift_cents: rung.shift,
                image_peaks,
                image_worst_cents,
                image_worst_db,
            });
        }

        Ok(MmLineBank {
            lines,
            taps,
            receipts,
            active: 0,
            dt,
            zc0,
            lift_log: Vec::new(),
            fade_old: None,
            fade_remaining: 0,
            fade_total: 0,
        })
    }

    /// Plane-mode characteristic impedance at the input plane
    /// [Pa s/m^3].
    #[must_use]
    pub fn zc0(&self) -> f64 {
        self.zc0
    }

    /// Realization receipts, one per combo.
    #[must_use]
    pub fn receipts(&self) -> &[MmComboReceipt] {
        &self.receipts
    }

    /// The (passivity-enforced) stored taps of one combo — the realized
    /// reflectance impulse response a switch rebuilds from.
    #[must_use]
    pub fn combo_taps(&self, combo: usize) -> &[f64] {
        &self.taps[combo]
    }

    /// The active combo index.
    #[must_use]
    pub fn active(&self) -> usize {
        self.active
    }

    /// The lift log (one record per switch).
    #[must_use]
    pub fn lift_log(&self) -> &[MmLiftRecord] {
        &self.lift_log
    }

    /// Push the outgoing wave, get the incoming wave. During a valve
    /// crossfade BOTH lines advance and the incoming waves blend on a
    /// linear ramp (an instantaneous reflectance swap is genuinely
    /// discontinuous physics; a real valve passes through ~10 ms of
    /// intermediate states).
    ///
    /// # Errors
    /// [`MmLineError::Discrete`] on a non-finite sample.
    pub fn push(&mut self, outgoing: f64) -> Result<f64, MmLineError> {
        let new_in = self.lines[self.active].push(outgoing)?;
        if let Some(old) = self.fade_old.as_mut() {
            let old_in = old.push(outgoing)?;
            self.fade_remaining -= 1;
            let w = 1.0 - self.fade_remaining as f64 / self.fade_total as f64;
            let mixed = (1.0 - w) * old_in + w * new_in;
            if self.fade_remaining == 0 {
                self.fade_old = None;
            }
            return Ok(mixed);
        }
        Ok(new_in)
    }

    /// Re-read the last incoming wave without advancing (blended while
    /// a crossfade is active).
    #[must_use]
    pub fn incoming(&self) -> f64 {
        let new_in = self.lines[self.active].incoming();
        if let Some(old) = self.fade_old.as_ref() {
            let w = 1.0 - self.fade_remaining as f64 / self.fade_total as f64;
            return (1.0 - w) * old.incoming() + w * new_in;
        }
        new_in
    }

    /// The reflection of the sample about to be accepted,
    /// `incoming = direct * outgoing + history`, without advancing. Unlike
    /// [`Self::incoming`], which re-reads the last completed sample, this is
    /// what a junction solves against before its one [`Self::push`]. During a
    /// crossfade both lines blend with the weight that push will commit.
    ///
    /// # Errors
    /// [`MmLineError::Discrete`] on a non-finite boundary.
    pub fn boundary_response(&self) -> Result<ScatteringResponse, MmLineError> {
        let new = self.lines[self.active].boundary_response()?;
        if let Some(old) = self.fade_old.as_ref() {
            let old = old.boundary_response()?;
            let w = 1.0 - (self.fade_remaining - 1) as f64 / self.fade_total as f64;
            return Ok(ScatteringResponse {
                direct: (1.0 - w) * old.direct + w * new.direct,
                history: (1.0 - w) * old.history + w * new.history,
            });
        }
        Ok(new)
    }

    /// Reset every line to silence (rebuild from the stored taps) and
    /// clear any crossfade — the cheap probe/battery seam; realization
    /// receipts and the lift log persist.
    ///
    /// # Errors
    /// [`MmLineError::Discrete`] if a stored tap set fails re-admission
    /// (cannot happen for taps this bank minted).
    pub fn reset(&mut self) -> Result<(), MmLineError> {
        for (line, taps) in self.lines.iter_mut().zip(&self.taps) {
            *line = DelayedFilter::from_impulse_response(self.dt, taps.clone())?;
        }
        self.fade_old = None;
        self.fade_remaining = 0;
        self.fade_total = 0;
        Ok(())
    }

    /// Switch valve combination AT A BLOCK BOUNDARY: the new line is
    /// rebuilt from its taps with the outgoing-wave history CARRIED
    /// (in-flight waves persist; the new reflectance governs future
    /// reflections) and the incoming waves CROSSFADE from the old line
    /// over `fade_samples` (0 = hard swap). The lift is logged.
    ///
    /// # Errors
    /// [`MmLineError::Invalid`] on an unknown combo.
    pub fn switch(&mut self, combo: usize, fade_samples: usize) -> Result<(), MmLineError> {
        if combo >= self.lines.len() {
            return Err(MmLineError::Invalid {
                what: "unknown valve combination",
            });
        }
        if combo == self.active {
            return Ok(());
        }
        let history = self.lines[self.active].history();
        let lifted = DelayedFilter::from_impulse_response_with_history(
            self.dt,
            self.taps[combo].clone(),
            &history,
        )?;
        self.lift_log.push(MmLiftRecord {
            from: self.active,
            to: combo,
            carried: history.len(),
            lift: if fade_samples > 0 {
                "carry-outgoing-history+crossfade/v1"
            } else {
                "carry-outgoing-history/v1"
            },
        });
        if fade_samples > 0 {
            // The old line keeps ringing during the fade.
            self.fade_old = Some(self.lines[self.active].clone());
            self.fade_remaining = fade_samples;
            self.fade_total = fade_samples;
        } else {
            self.fade_old = None;
            self.fade_remaining = 0;
            self.fade_total = 0;
        }
        self.lines[combo] = lifted;
        self.active = combo;
        Ok(())
    }
}

/// Peak `|DTFT|` of a tap vector over a frequency grid.
#[cfg(test)]
fn dtft_peak(taps: &[f64], dt: f64, omegas: &[f64]) -> f64 {
    let mut peak = 0.0f64;
    for &w in omegas {
        let mut re = 0.0f64;
        let mut im = 0.0f64;
        for (k, &h) in taps.iter().enumerate() {
            let ph = w * dt * k as f64;
            re += h * ph.cos();
            im -= h * ph.sin();
        }
        peak = peak.max((re * re + im * im).sqrt());
    }
    peak
}

/// The full-matrix realization arm: N x N exact FIRs over shared
/// per-mode outgoing histories, with per-mode incoming-energy logging.
/// This is the bake-off arm and the lane for sources that genuinely
/// inject higher modes at the input plane.
pub struct MatrixFirLine {
    n_modes: usize,
    n_fft: usize,
    taps: Vec<Vec<f64>>,
    history: Vec<Vec<f64>>,
    write: usize,
    incoming: Vec<f64>,
    energy: Vec<f64>,
    receipt: MatrixLineReceipt,
    zc0: f64,
}

/// Convergence receipt of one [`MatrixFirLine`] realization.
#[derive(Debug, Clone, PartialEq)]
pub struct MatrixLineReceipt {
    /// FIR length (= FFT size) of every entry.
    pub n_fft: usize,
    /// Number of [`crate::driving_point::LineLadder`] rungs evaluated.
    pub rungs_tried: usize,
    /// Fourth-quarter tail energy over total energy, summed over all N^2
    /// entries (the Frobenius form of the scalar line's criterion).
    pub tail_energy: f64,
    /// Each entry's fourth-quarter energy over the same matrix total, row-major.
    pub entry_tail_energy: Vec<f64>,
    /// Squared relative Frobenius change of every entry's common causal prefix
    /// vs the preceding rung, below the shared ladder's `tail_tol`.
    pub prefix_change_energy: f64,
    /// Worst shift in cents of the plane entry's first three impedance peaks
    /// vs the preceding rung.
    pub peak_shift_cents: f64,
    /// Plane-entry peak `|R|` over the 4x-oversampled realization grid.
    pub peak_reflectance: f64,
    /// Peak largest singular value of the COMPLETE realized reflection matrix
    /// on the 4x-oversampled grid. All modes share the same real `zc0`, so this
    /// bounds coherent modal power gain on that grid. No claim between bins.
    pub peak_operator_norm: f64,
}

/// Worst first-three-peak shift [cents] between successive rungs; `+inf`
/// when only one side found peaks.
fn peak_shift_cents(previous: &[f64], current: &[f64]) -> f64 {
    if previous.is_empty() && current.is_empty() {
        0.0
    } else if previous.is_empty() || current.is_empty() {
        f64::INFINITY
    } else {
        let take = previous.len().min(current.len()).min(3);
        previous[..take]
            .iter()
            .zip(&current[..take])
            .map(|(&a, &b)| (1200.0 * (b / a).log2()).abs())
            .fold(0.0_f64, f64::max)
    }
}

/// The bank's own error, read after the taps are final: the first ten `|Z|`
/// peaks above 45 Hz of the stored taps against those of `r_pos`, the spectrum
/// the taps were realized from. Both curves are read on the same `n_fft` bins
/// with a parabola through log magnitude, so no impedance is evaluated again.
/// Returns the pairs compared and their worst cents and dB. The card receipt
/// prints these; nothing refuses on them yet.
fn image_peak_error(r_pos: &[C64], taps: &[f64], dt: f64) -> (usize, f64, f64) {
    const PEAKS: usize = 10;
    let n_fft = taps.len();
    let half = n_fft / 2;
    debug_assert_eq!(r_pos.len(), half + 1);
    let mut buf: Vec<FftC64> = taps.iter().map(|&h| FftC64::new(h, 0.0)).collect();
    let mut scratch = vec![FftC64::new(0.0, 0.0); n_fft];
    Fft::new(n_fft).forward(&mut buf, &mut scratch);
    // |Z / zc0|^2 = |1 + R|^2 / |1 - R|^2 is the same for R and its conjugate,
    // so the taps' DFT sign convention does not enter.
    let norm_z_sq = |re: f64, im: f64| {
        ((1.0 + re) * (1.0 + re) + im * im) / ((1.0 - re) * (1.0 - re) + im * im).max(1.0e-30)
    };
    let df = 1.0 / (n_fft as f64 * dt);
    let peaks = |z: &[f64]| {
        let mut found: Vec<(f64, f64)> = Vec::with_capacity(PEAKS);
        for k in ((45.0 / df).ceil() as usize).max(1)..half {
            if found.len() == PEAKS {
                break;
            }
            if z[k] > z[k - 1] && z[k] >= z[k + 1] {
                let (la, lb, lc) = (z[k - 1].ln(), z[k].ln(), z[k + 1].ln());
                let offset = 0.5 * (la - lc) / (la - 2.0 * lb + lc);
                found.push((
                    (k as f64 + offset) * df,
                    10.0 * (lb - 0.25 * (la - lc) * offset) / core::f64::consts::LN_10,
                ));
            }
        }
        found
    };
    let taps_z: Vec<f64> = buf[..=half].iter().map(|c| norm_z_sq(c.re, c.im)).collect();
    let image_z: Vec<f64> = r_pos.iter().map(|r| norm_z_sq(r.re, r.im)).collect();
    let (taps_peaks, image_peaks) = (peaks(&taps_z), peaks(&image_z));
    let pairs = taps_peaks.len().min(image_peaks.len());
    if pairs == 0 {
        return (0, f64::NAN, f64::NAN);
    }
    let (mut cents, mut db) = (0.0_f64, 0.0_f64);
    for (realized, image) in taps_peaks.iter().zip(&image_peaks) {
        cents = cents.max((1200.0 * (realized.0 / image.0).log2()).abs());
        db = db.max((realized.1 - image.1).abs());
    }
    (pairs, cents, db)
}

/// Row-major `N x N` modal reflection matrix at the input plane, against the
/// constant plane reference `zc0 = rho c / S` for every mode.
///
/// The reference must be constant for a realizable line: the lossy modal
/// `Zc(omega)` has a `sqrt(omega)` boundary-layer cusp at DC, which leaves an
/// algebraic tail in the IR. It would also disagree with the `zc0` a junction
/// drives the line with. With wall-normalized modes, `Zc_n = Zc_0 k_0 / k_n`
/// tends to `zc0` above cutoff, so `zc0` is each mode's propagating limit
/// (the same reference as [`MmLineBank`]).
fn matrix_reflection_at(
    geometry: &PreparedModalDuct<'_>,
    gas: &GasState,
    omega: f64,
    loss: LossModel,
    load: &MmLoad<'_>,
    zc0: f64,
) -> Result<Vec<C64>, MmLineError> {
    let n = geometry.n_modes();
    let (response, _) = resolve_load(geometry, gas, omega, loss, load)?;
    Ok(response.at_references(&vec![zc0; n])?)
}

impl MatrixFirLine {
    /// Realize the full N x N reflection-matrix impulse responses from
    /// the MM authority (one sweep serves all entries) and the per-mode
    /// characteristic impedances at the input plane, sized by
    /// [`crate::driving_point::LineLadder::default`].
    ///
    /// # Errors
    /// [`MmLineError`] on refusal.
    pub fn new<'a>(
        duct: &Duct,
        gas: &GasState,
        load: impl Into<MmLoad<'a>>,
        config: &MmLineConfig,
    ) -> Result<MatrixFirLine, MmLineError> {
        Self::with_ladder(
            duct,
            gas,
            load,
            config,
            &crate::driving_point::LineLadder::default(),
        )
    }

    /// [`MatrixFirLine::new`] on an explicit convergence ladder (DEF-02, bead
    /// .82). The ladder starts at four round trips and doubles until the
    /// matrix tail and common-prefix change energies are below `tail_tol`
    /// and the plane entry's first three impedance peaks move less than
    /// `peak_tol_cents`. Every raw matrix and the complete realized operator
    /// on the 4x-oversampled grid must be contractive, without clipping.
    /// This finite-grid check does not certify unsampled frequencies.
    ///
    /// # Errors
    /// [`MmLineError`] on refusal, including a tail/peak or complete-prefix
    /// convergence refusal at the ladder ceiling.
    pub fn with_ladder<'a>(
        duct: &Duct,
        gas: &GasState,
        load: impl Into<MmLoad<'a>>,
        config: &MmLineConfig,
        ladder: &crate::driving_point::LineLadder,
    ) -> Result<MatrixFirLine, MmLineError> {
        Self::with_ladder_controlled(duct, gas, load, config, ladder, || false)
    }

    /// [`Self::with_ladder`] with cooperative cancellation at frequency bins,
    /// FFT-entry/tap tiles, and the shared singular-value solver's boundaries.
    ///
    /// # Errors
    /// The same physical/convergence refusals as [`Self::with_ladder`], or
    /// [`DuctError::Cancelled`] when cancellation is observed.
    #[allow(clippy::too_many_lines)] // one realization pipeline
    pub fn with_ladder_controlled<'a>(
        duct: &Duct,
        gas: &GasState,
        load: impl Into<MmLoad<'a>>,
        config: &MmLineConfig,
        ladder: &crate::driving_point::LineLadder,
        mut cancelled: impl FnMut() -> bool,
    ) -> Result<MatrixFirLine, MmLineError> {
        matrix_admission::poll(&mut cancelled)?;
        let load = load.into();
        let n = config.n_modes;
        if n == 0 || n > fs_duct::modal::MAX_MODES {
            return Err(MmLineError::Invalid {
                what: "matrix line mode count must be in 1..=MAX_MODES",
            });
        }
        if config.sample_rate_hz == 0 {
            return Err(MmLineError::Invalid {
                what: "sample rate must be positive",
            });
        }
        if !(ladder.tail_tol > 0.0
            && ladder.tail_tol.is_finite()
            && ladder.peak_tol_cents > 0.0
            && ladder.peak_tol_cents.is_finite()
            && (256..=65_536).contains(&ladder.max_taps)
            && ladder.max_taps.is_power_of_two())
        {
            return Err(MmLineError::Invalid {
                what: "matrix line ladder needs positive finite tolerances and a power-of-two ceiling in 256..=65536",
            });
        }
        let dt = 1.0 / f64::from(config.sample_rate_hz);
        let length = duct_axial_length(duct);
        if !(length > 0.0) {
            return Err(MmLineError::Invalid {
                what: "combo needs positive axial length",
            });
        }
        let geo_delay = 2.0 * length / gas.sound_speed / dt;
        if geo_delay < 2.0 {
            return Err(MmLineError::Invalid {
                what: "round-trip delay below two samples",
            });
        }
        if !(4.0 * geo_delay <= ladder.max_taps as f64) {
            return Err(MmLineError::Invalid {
                what: "round trip does not fit the 65536-tap line ladder",
            });
        }
        let r_in = input_radius(duct)?;
        let zc0 = gas.density * gas.sound_speed / (core::f64::consts::PI * r_in * r_in);
        if !(zc0.is_finite() && zc0 > 0.0) {
            return Err(MmLineError::Invalid {
                what: "matrix waves need a common positive finite real impedance",
            });
        }
        validate_mouth_load(duct, gas, &load, config.sample_rate_hz, ladder.max_taps)?;
        let geometry = PreparedModalDuct::new_controlled(
            duct, n, config.extra_slices, &mut cancelled,
        )?;
        // DC: the matrix's own low-frequency limit, kept real for a real IR.
        // The old fixed -1 (plane) / 0 (higher modes) disagreed with bin 1:
        // a spectral jump, which leaves an N-independent tail in the IR.
        matrix_admission::poll(&mut cancelled)?;
        let response = dc_response(&geometry, gas, config.loss, &load)?;
        let dc = response.at_references(&vec![zc0; n])?;
        matrix_admission::reflection_gain(&dc, n, &mut cancelled)?;
        // Taking the real part of a contractive matrix preserves its bound;
        // no entry, including the plane entry, is clipped into admission.
        let r_dc: Vec<_> = dc.into_iter().map(|r| C64::new(r.re, 0.0)).collect();
        // A changing FFT approximation to the phase taper must not masquerade
        // as physical prefix drift. Reuse one numerical transfer function on
        // every rung and every matrix entry, including the same even bins.
        matrix_admission::poll(&mut cancelled)?;
        let reference_rolloff = crate::driving_point::reflectance_rolloff(ladder.max_taps);
        matrix_admission::poll(&mut cancelled)?;

        let mut n_fft = ((4.0 * geo_delay).ceil() as usize)
            .max(256)
            .next_power_of_two()
            .min(ladder.max_taps / 2)
            .max(256);
        let mut spectra: Vec<Vec<C64>> = Vec::new();
        let mut previous_peaks: Option<Vec<f64>> = None;
        let mut previous_taps: Option<Vec<Vec<f64>>> = None;
        let mut rungs_tried = 0usize;
        loop {
            rungs_tried += 1;
            let half = n_fft / 2;
            // One positive-frequency spectrum buffer per matrix entry.
            let mut next = vec![vec![C64::ZERO; half + 1]; n * n];
            let fresh: Vec<usize> = if spectra.is_empty() {
                (1..=half).collect()
            } else {
                // Reuse the even bins (bit-identical frequencies).
                for (r_pos, previous) in next.iter_mut().zip(&spectra) {
                    for (k_prev, &v) in previous.iter().enumerate() {
                        r_pos[2 * k_prev] = v;
                    }
                }
                (1..half).step_by(2).collect()
            };
            for (r_pos, &dc) in next.iter_mut().zip(&r_dc) {
                r_pos[0] = dc;
            }
            for k in fresh {
                matrix_admission::poll(&mut cancelled)?;
                let omega = core::f64::consts::TAU * k as f64 / (n_fft as f64 * dt);
                let r = matrix_reflection_at(&geometry, gas, omega, config.loss, &load, zc0)?;
                matrix_admission::reflection_gain(&r, n, &mut cancelled)?;
                for (r_pos, &v) in next.iter_mut().zip(&r) {
                    r_pos[k] = v;
                }
            }
            let stride = ladder.max_taps / n_fft;
            let rolloff: Vec<_> = reference_rolloff.iter().step_by(stride).copied().collect();
            let mut taps = Vec::with_capacity(n * n);
            {
                matrix_admission::poll(&mut cancelled)?;
                let mut plan = fs_duct::reflectance::ReflectionPlan::new(&rolloff)?;
                for r_pos in &next {
                    matrix_admission::poll(&mut cancelled)?;
                    let mut ir = plan.impulse_response(r_pos)?;
                    crate::driving_point::fold_precursor_in_place(&mut ir);
                    taps.push(ir);
                }
            }
            let total_energy: f64 = taps.iter().flatten().map(|&h| h * h).sum();
            let entry_tail: Vec<f64> = taps
                .iter()
                .map(|ir| ir[3 * (n_fft / 4)..].iter().map(|&h| h * h).sum::<f64>())
                .collect();
            let scale = if total_energy > 0.0 {
                total_energy
            } else {
                1.0
            };
            let entry_tail_energy: Vec<f64> = entry_tail.iter().map(|&t| t / scale).collect();
            let tail_energy = entry_tail.iter().sum::<f64>() / scale;
            let (peak, peaks) =
                crate::driving_point::analyze_reflectance_ir(&taps[0], dt, geo_delay);
            let shift = previous_peaks
                .as_deref()
                .map_or(f64::INFINITY, |previous| peak_shift_cents(previous, &peaks));
            let prefix_change_energy = matrix_admission::prefix_change_energy(
                previous_taps.as_deref(),
                &taps,
                &mut cancelled,
            )?;
            let converged = (n_fft as f64) > geo_delay + 2.0
                && tail_energy < ladder.tail_tol
                && prefix_change_energy < ladder.tail_tol
                && shift < ladder.peak_tol_cents;
            if converged {
                let peak_operator_norm =
                    matrix_admission::realized_gain(&taps, n, &mut cancelled)?;
                return Ok(MatrixFirLine {
                    n_modes: n,
                    n_fft,
                    taps,
                    history: vec![vec![0.0; n_fft]; n],
                    write: 0,
                    incoming: vec![0.0; n],
                    energy: vec![0.0; n],
                    zc0,
                    receipt: MatrixLineReceipt {
                        n_fft,
                        rungs_tried,
                        tail_energy,
                        entry_tail_energy,
                        prefix_change_energy,
                        peak_shift_cents: shift,
                        peak_reflectance: peak,
                        peak_operator_norm,
                    },
                });
            }
            if n_fft >= ladder.max_taps {
                if tail_energy < ladder.tail_tol && shift < ladder.peak_tol_cents {
                    return Err(MmLineError::MatrixPrefixUnconverged {
                        max_taps: ladder.max_taps,
                        prefix_change_energy,
                        tolerance: ladder.tail_tol,
                    });
                }
                return Err(MmLineError::LadderUnconverged {
                    max_taps: ladder.max_taps,
                    tail_energy,
                    peak_shift_cents: shift,
                });
            }
            spectra = next;
            previous_peaks = Some(peaks);
            previous_taps = Some(taps);
            n_fft *= 2;
        }
    }

    /// The reflection of the sample about to be pushed, split as
    /// `b_m = sum_n direct[m * N + n] * a_n + history[m]`: `direct` is each
    /// entry's first tap (row-major) and `history` is what earlier pushes
    /// have already determined.
    #[must_use]
    pub fn boundary_response(&self) -> (Vec<f64>, Vec<f64>) {
        let n = self.n_modes;
        let len = self.n_fft;
        let direct = self.taps.iter().map(|taps| taps[0]).collect();
        let mut history = vec![0.0f64; n];
        for (m, slot) in history.iter_mut().enumerate() {
            for j in 0..n {
                let taps = &self.taps[m * n + j];
                let hist = &self.history[j];
                for k in 1..len {
                    *slot += taps[k] * hist[(self.write + len - k) % len];
                }
            }
        }
        (direct, history)
    }

    /// Push the per-mode outgoing waves; returns the per-mode incoming
    /// waves `b_m = sum_n R_mn * a_n`. Every mode's waves are pressure waves
    /// against the constant reference [`MatrixFirLine::zc0`].
    ///
    /// # Errors
    /// [`MmLineError::Invalid`] on a length mismatch or non-finite input.
    pub fn push(&mut self, outgoing: &[f64]) -> Result<&[f64], MmLineError> {
        let n = self.n_modes;
        if outgoing.len() != n {
            return Err(MmLineError::Invalid {
                what: "outgoing vector must have one entry per mode",
            });
        }
        for &a in outgoing {
            if !a.is_finite() {
                return Err(MmLineError::Invalid {
                    what: "outgoing wave left the finite set",
                });
            }
        }
        for (mode, &a) in outgoing.iter().enumerate() {
            self.history[mode][self.write] = a;
        }
        let len = self.n_fft;
        for m in 0..n {
            let mut acc = 0.0f64;
            for j in 0..n {
                let taps = &self.taps[m * n + j];
                let hist = &self.history[j];
                for k in 0..len {
                    acc += taps[k] * hist[(self.write + len - k) % len];
                }
            }
            self.incoming[m] = acc;
            self.energy[m] += acc * acc;
        }
        self.write = (self.write + 1) % len;
        Ok(&self.incoming)
    }

    /// Cumulative per-mode incoming energy (who carries the sound).
    #[must_use]
    pub fn mode_energy(&self) -> &[f64] {
        &self.energy
    }

    /// FIR length.
    #[must_use]
    pub fn n_fft(&self) -> usize {
        self.n_fft
    }

    /// Ladder convergence receipt.
    #[must_use]
    pub fn receipt(&self) -> &MatrixLineReceipt {
        &self.receipt
    }

    /// Wave reference impedance `rho c / S` at the input plane, shared by every mode.
    #[must_use]
    pub fn zc0(&self) -> f64 {
        self.zc0
    }
}

/// Mouthpiece-cup state for [`cup_junction_boundary`] (D18 lumped compliance).
#[derive(Debug, Clone, Copy, Default)]
pub struct CupState {
    /// Previous junction pressure [Pa].
    pub p_prev: f64,
    /// Previous cup volume velocity [m^3/s].
    pub u_prev: f64,
}

/// The cup junction seen from its source, as `p = u_source/a + k`, against the
/// same-sample reflection `p_minus = direct*p_plus + history`. Returns `(a, k)`.
#[must_use]
pub fn cup_port(
    boundary: ScatteringResponse,
    cup: &CupState,
    compliance: f64,
    zc0: f64,
    dt: f64,
) -> (f64, f64) {
    let g = 2.0 * compliance / dt;
    let scale = (1.0 + boundary.direct) * zc0;
    let a = (1.0 - boundary.direct) / scale + g;
    let k = (2.0 * boundary.history / scale + g * cup.p_prev + cup.u_prev) / a;
    (a, k)
}

/// One-sample mouthpiece-cup junction (D18 electrically-short lumped
/// compliance `C = V/(rho c^2)` shunting the input plane) against the
/// same-sample reflection: solve the LINEAR junction
/// `u_src = (p_plus - p_minus)/zc0 + u_cup` with the TRAPEZOIDAL (bilinear)
/// compliance `(u_cup + u_prev)/2 = C (p - p_prev)/dt`, `p = p_plus + p_minus`,
/// all at one instant. Second-order accurate, so the runtime matches the
/// analytic shunt `Z/(1 + i omega C Z)` to `O((omega dt)^2)`. Returns
/// `(p_plus, p_minus, p)` and updates the cup state.
#[must_use]
pub fn cup_junction_boundary(
    u_source: f64,
    boundary: ScatteringResponse,
    cup: &mut CupState,
    compliance: f64,
    zc0: f64,
    dt: f64,
) -> (f64, f64, f64) {
    let (a, k) = cup_port(boundary, cup, compliance, zc0, dt);
    let p = u_source / a + k;
    let p_plus = (p - boundary.history) / (1.0 + boundary.direct);
    let p_minus = boundary.direct * p_plus + boundary.history;
    let g = 2.0 * compliance / dt;
    let u_cup = g * (p - cup.p_prev) - cup.u_prev;
    cup.p_prev = p;
    cup.u_prev = u_cup;
    (p_plus, p_minus, p)
}

#[cfg(test)]
mod mm_line_tests {
    use super::*;
    use fs_duct::TabulatedMouth;
    use fs_material::gas::GasSpec;

    fn air20() -> GasState {
        GasState::try_new(&GasSpec::dry_air_ussa1976(), 293.15, 101_325.0).expect("air")
    }

    fn verdict(case: &str, pass: bool, detail: &str) {
        println!(
            "{{\"suite\":\"fs-couple\",\"case\":\"{case}\",\"verdict\":\"{}\",\"detail\":\"{detail}\"}}",
            if pass { "pass" } else { "fail" }
        );
        assert!(pass, "case {case}: {detail}");
    }

    /// Brass-like combo: leadpipe (+ optional crook) + taper + flare.
    fn brass_combo(crook_m: f64) -> Duct {
        let mut segments = vec![Segment::Cylinder {
            radius: 0.006,
            length: 0.30,
        }];
        if crook_m > 0.0 {
            segments.push(Segment::Cylinder {
                radius: 0.006,
                length: crook_m,
            });
        }
        segments.push(Segment::Cone {
            inlet_radius: 0.006,
            outlet_radius: 0.012,
            length: 0.25,
        });
        segments.push(Segment::Cone {
            inlet_radius: 0.012,
            outlet_radius: 0.035,
            length: 0.12,
        });
        Duct { segments }
    }

    // Exact Bessel losses (.76). WideTube refuses below shear number 10, and
    // mixing it with Bessel per DFT bin is a spectral kink the convergence
    // ladder rightly refuses.
    fn config() -> MmLineConfig {
        MmLineConfig {
            sample_rate_hz: 24_000,
            n_modes: 3,
            extra_slices: 1,
            loss: LossModel::Bessel,
        }
    }

    fn full_band_load(rate: u32) -> (Duct, GasState, TabulatedLoad, MmLineConfig) {
        let gas = air20();
        // An integer sixteen-sample round trip isolates loading from delay
        // interpolation. The first higher-mode cutoff stays above Nyquist at
        // both rates; cutoff refinement belongs to the modal authority's tests.
        // The constant resistance has an analytic plane reflection.
        let radius = 0.002_f64;
        let length = 8.0 * gas.sound_speed / f64::from(rate);
        let duct = Duct {
            segments: vec![Segment::Cylinder { radius, length }],
        };
        let zc = gas.density * gas.sound_speed / (core::f64::consts::PI * radius * radius);
        let dt = 1.0 / f64::from(rate);
        let ceiling = crate::driving_point::LineLadder::default().max_taps;
        let table = TabulatedLoad::try_new(
            vec![
                core::f64::consts::TAU / (ceiling as f64 * dt),
                core::f64::consts::PI / dt,
            ],
            vec![C64::new(0.7 * zc, 0.0); 2],
            "constant-resistance analytic control",
            0.0,
        )
        .unwrap()
        .with_mouth(TabulatedMouth {
            axial_position_m: length,
            radius_m: radius,
            gas,
            dc_impedance: 0.7 * zc,
        })
        .unwrap();
        let config = MmLineConfig {
            sample_rate_hz: rate,
            n_modes: 2,
            extra_slices: 1,
            loss: LossModel::Lossless,
        };
        (duct, gas, table, config)
    }

    #[test]
    fn modal_line_sampling_keeps_physical_reflection_at_resonant_bins() {
        let rate = 48_000;
        let (duct, gas, table, config) = full_band_load(rate);
        let mouth = *table.mouth().unwrap();
        let (lo, hi) = table.support();
        let pressure_release = TabulatedLoad::try_new(
            vec![lo, hi], vec![C64::ZERO; 2],
            "exact pressure-release control with declared static limit", 0.0,
        ).unwrap().with_mouth(TabulatedMouth { dc_impedance: 0.0, ..mouth }).unwrap();
        let radius = input_radius(&duct).unwrap();
        let reference = gas.density * gas.sound_speed / (core::f64::consts::PI * radius * radius);
        for n_modes in [1, 3] {
            let geometry = PreparedModalDuct::new(&duct, n_modes, config.extra_slices).unwrap();
            for (load, sign) in [
                (MmLoad::Analytic(Termination::Closed), 1.0),
                (MmLoad::Analytic(Termination::IdealOpen), -1.0),
                (MmLoad::Tabulated(&pressure_release), -1.0),
            ] {
                validate_mouth_load(&duct, &gas, &load, rate, 65_536).unwrap();
                // The native recurrence is used by both actual FIR samplers.
                // At bins 8 and 16 the sixteen-sample round trip lands on
                // pressure/flow nodes, where forming Z is unnecessary.
                for bin in [1, 8, 16, 32, 64, 128] {
                    let omega = core::f64::consts::TAU * bin as f64 * f64::from(rate) / 256.0;
                    let (response, from_table) = resolve_load(
                        &geometry, &gas, omega, LossModel::Lossless, &load,
                    ).unwrap();
                    assert_eq!(from_table, matches!(load, MmLoad::Tabulated(_)));
                    let phase = omega * 16.0 / f64::from(rate);
                    let expected = C64::new(phase.cos(), phase.sin()).scale(sign);
                    let plane = response.plane_reflection(reference).unwrap();
                    let matrix = matrix_reflection_at(
                        &geometry, &gas, omega, LossModel::Lossless, &load, reference,
                    ).unwrap();
                    assert!((plane - expected).abs() < 2.0e-12);
                    assert!((matrix[0] - expected).abs() < 2.0e-12);
                    assert!(matrix_admission::reflection_gain(&matrix, n_modes, &mut || false).is_ok());
                }
                let dc = dc_response(&geometry, &gas, LossModel::Lossless, &load).unwrap();
                let plane = dc.plane_reflection(reference).unwrap();
                let phase = 1.0e-3 * 16.0 / f64::from(rate);
                let expected = C64::new(phase.cos(), phase.sin()).scale(sign);
                assert!((plane - expected).abs() < 2.0e-12);
                assert!(dc.at_references(&vec![reference; n_modes]).is_ok());
            }
        }
    }

    fn check_resistive_dc(taps: &[f64]) {
        let reflection = (0.7 - 1.0) / (0.7 + 1.0);
        let actual: f64 = taps.iter().sum();
        assert!(
            (actual - reflection).abs() < 2.0e-11,
            "DC {actual} != {reflection}"
        );
        assert!(taps.iter().all(|x| x.is_finite()));
    }

    // A matched higher mode in a uniform duct has Z_in = Zc_n. This is an
    // independent physical witness for the exact fixture we refuse below:
    // the raw real-reference reflection is passive, but the current causal
    // precursor treatment can amplify that nearly lossless reactive port.
    fn assert_active_higher_mode_realization(
        gas: &GasState,
        radius: f64,
        rate: u32,
        loss: LossModel,
    ) -> f64 {
        const N: usize = 2048;
        const REFERENCE: usize = 65_536;
        let zc0 = gas.density * gas.sound_speed / (core::f64::consts::PI * radius * radius);
        let mut spectrum = Vec::with_capacity(N / 2 + 1);
        for bin in 0..=N / 2 {
            let omega = if bin == 0 {
                1.0e-3
            } else {
                core::f64::consts::TAU * bin as f64 * f64::from(rate) / N as f64
            };
            let impedances =
                fs_duct::modal::modal_characteristic_impedances(gas, radius, omega, loss, 2)
                    .unwrap();
            let r = reflectance(impedances[1], zc0);
            assert!(r.abs() <= 1.0 + crate::driving_point::PASSIVITY_TOL);
            spectrum.push(if bin == 0 { C64::new(r.re, 0.0) } else { r });
        }
        let reference = crate::driving_point::reflectance_rolloff(REFERENCE);
        let rolloff: Vec<_> = reference.iter().step_by(REFERENCE / N).copied().collect();
        let taps = crate::driving_point::realize_reflectance_ir_with_rolloff(
            &spectrum, &rolloff, N, true,
        );
        let peak = crate::driving_point::analyze_reflectance_ir(
            &taps, 1.0 / f64::from(rate), 2.0,
        ).0;
        assert!(peak > 1.01, "fixture must demonstrate actual higher-mode gain: {peak}");
        assert!(matches!(
            matrix_admission::realized_gain(
                &[vec![0.0; N], vec![0.0; N], vec![0.0; N], taps],
                2,
                &mut || false,
            ),
            Err(MmLineError::Invalid {
                what: "matrix reflection operator amplifies a coherent modal input",
            })
        ));
        peak
    }

    fn assert_operator_gain_refused(result: Result<MatrixFirLine, MmLineError>) {
        match result {
            Err(MmLineError::Invalid { what }) => assert_eq!(
                what,
                "matrix reflection operator amplifies a coherent modal input"
            ),
            Err(error) => panic!("expected demonstrated modal power gain, got {error}"),
            Ok(_) => panic!("an active higher-mode FIR was admitted"),
        }
    }

    #[test]
    fn full_band_tabulated_lines_match_analytic_reflection_and_keep_declared_dc() {
        for rate in [48_000, 96_000] {
            let (duct, gas, table, config) = full_band_load(rate);
            assert!(
                table.z_at(1.0e-3).is_err(),
                "DC cannot be read from this table"
            );
            let bank = MmLineBank::new(
                core::slice::from_ref(&duct),
                &["resistive"],
                &gas,
                MouthLoad::Tabulated(&table),
                &config,
            )
            .expect("strict multimodal bank");
            let receipt = &bank.receipts()[0];
            assert_eq!(receipt.table_bins, receipt.n_fft / 2);
            assert_eq!(receipt.fallback_bins, 0);
            assert!(receipt.peak_reflectance < 1.0);
            check_resistive_dc(bank.combo_taps(0));
            // The shared FIR owner intentionally applies a Nyquist rolloff and
            // folds a precursor skirt. Check the original physical response
            // before that treatment, including the floor and Nyquist bins.
            let geometry = PreparedModalDuct::new(&duct, config.n_modes, config.extra_slices)
                .expect("same bank geometry");
            for bin in [1, receipt.n_fft / 8, receipt.n_fft / 4, receipt.n_fft / 2] {
                let omega =
                    core::f64::consts::TAU * bin as f64 * f64::from(rate) / receipt.n_fft as f64;
                let (response, from_table) =
                    resolve_load(&geometry, &gas, omega, config.loss, &MmLoad::Tabulated(&table)).unwrap();
                assert!(from_table);
                let phase = omega * 16.0 / f64::from(rate);
                let expected = C64::new(phase.cos(), phase.sin()).scale((0.7 - 1.0) / (0.7 + 1.0));
                let actual = response.plane_reflection(bank.zc0()).unwrap();
                assert!(
                    (actual - expected).abs() < 2.0e-11,
                    "rate {rate}, bin {bin}"
                );
            }

            // A one-mode matrix realization preserves the admitted plane
            // control. The retained higher port is nearly lossless/reactive;
            // demonstrate its realized gain before requiring the exact refusal.
            let plane_config = MmLineConfig { n_modes: 1, ..config };
            let matrix = MatrixFirLine::new(&duct, &gas, MouthLoad::Tabulated(&table), &plane_config)
                .expect("strict one-mode matrix line");
            assert_eq!(matrix.taps.len(), 1);
            assert!(matrix.receipt().peak_operator_norm <= 1.0 + crate::driving_point::PASSIVITY_TOL);
            check_resistive_dc(&matrix.taps[0]);
            assert_active_higher_mode_realization(&gas, 0.002, rate, config.loss);
            assert_operator_gain_refused(MatrixFirLine::new(
                &duct, &gas, MouthLoad::Tabulated(&table), &config,
            ));
        }
    }

    #[test]
    fn full_band_load_refuses_missing_support_or_mouth_before_realization() {
        let (duct, gas, table, config) = full_band_load(48_000);
        let (lo, hi) = table.support();
        let mouth = *table.mouth().unwrap();
        let values = vec![C64::new(mouth.dc_impedance, 0.0); 2];
        let missing_reference =
            TabulatedLoad::try_new(vec![lo, hi], values.clone(), "missing mouth", 0.0).unwrap();
        let low_gap = TabulatedLoad::try_new(
            vec![2.0 * lo, hi],
            values.clone(),
            "missing ladder floor",
            0.0,
        )
        .unwrap()
        .with_mouth(mouth)
        .unwrap();
        let high_gap = TabulatedLoad::try_new(vec![lo, 0.99 * hi], values, "missing Nyquist", 0.0)
            .unwrap()
            .with_mouth(mouth)
            .unwrap();
        let wrong_plane = table
            .clone()
            .with_mouth(TabulatedMouth {
                axial_position_m: mouth.axial_position_m + 1.0e-6,
                ..mouth
            })
            .unwrap();
        let wrong_radius = table
            .clone()
            .with_mouth(TabulatedMouth {
                radius_m: mouth.radius_m + 1.0e-6,
                ..mouth
            })
            .unwrap();
        let wrong_gas = table
            .clone()
            .with_mouth(TabulatedMouth {
                gas: GasState::try_new(&GasSpec::dry_air_ussa1976(), 303.15, 101_325.0).unwrap(),
                ..mouth
            })
            .unwrap();
        let active = TabulatedLoad::try_new(
            vec![lo, hi],
            vec![C64::new(-1.0, 1.0e3); 2],
            "loose source import",
            1.0,
        )
        .unwrap()
        .with_mouth(mouth)
        .unwrap();
        for invalid in [
            &missing_reference,
            &low_gap,
            &high_gap,
            &wrong_plane,
            &wrong_radius,
            &wrong_gas,
            &active,
        ] {
            let bank = MmLineBank::new(
                core::slice::from_ref(&duct),
                &["refused"],
                &gas,
                MouthLoad::Tabulated(invalid),
                &config,
            );
            let matrix = MatrixFirLine::new(&duct, &gas, MouthLoad::Tabulated(invalid), &config);
            assert!(
                matches!(bank, Err(MmLineError::Duct(_))),
                "invalid load was not refused at admission"
            );
            assert!(
                matches!(matrix, Err(MmLineError::Duct(_))),
                "invalid matrix load was not refused at admission"
            );
        }
        for dc_impedance in [-1.0, f64::NAN, f64::INFINITY] {
            assert!(
                table
                    .clone()
                    .with_mouth(TabulatedMouth {
                        dc_impedance,
                        ..mouth
                    })
                    .is_err()
            );
        }
        assert!(matches!(
            MmLineBank::new(
                core::slice::from_ref(&duct),
                &["matched"],
                &gas,
                MouthLoad::Matched,
                &config,
            ),
            Err(MmLineError::Invalid { .. })
        ));
        assert!(matches!(
            MatrixFirLine::new(&duct, &gas, MouthLoad::Matched, &config,),
            Err(MmLineError::Invalid { .. })
        ));
    }

    /// G0: every original duct owns its load reference, including combinations
    /// that are inactive at startup. Counts are never silently truncated.
    #[test]
    fn per_combo_loads_require_exact_count_and_each_original_mouth() {
        let (duct, gas, table, config) = full_band_load(48_000);
        let mut longer = duct.clone();
        if let Segment::Cylinder { length, .. } = &mut longer.segments[0] {
            *length *= 1.5;
        }
        let ducts = [duct, longer];
        let labels = ["short", "long"];
        let three = [MmLoad::Tabulated(&table); 3];
        for count in [0, 1, 3] {
            assert!(matches!(
                MmLineBank::new(
                    &ducts,
                    &labels,
                    &gas,
                    MmBankLoad::PerCombo(&three[..count]),
                    &config,
                ),
                Err(MmLineError::Invalid { .. })
            ));
        }
        // The first table is valid for combo zero, but not for the longer
        // path. A per-combo selector cannot reinterpret that physical plane.
        for load in [
            MmBankLoad::Shared(three[0]),
            MmBankLoad::PerCombo(&three[..2]),
        ] {
            assert!(matches!(
                MmLineBank::new(&ducts, &labels, &gas, load, &config),
                Err(MmLineError::Duct(_))
            ));
        }
    }

    #[test]
    fn explicit_mouth_impedance_preserves_the_complete_multimodal_response() {
        let gas = air20();
        let duct = brass_combo(0.0);
        let config = config();
        let impedance = C64::new(4.0e5, -2.0e5);
        let table = TabulatedLoad::try_new(
            vec![1.0, 1.0e6],
            vec![impedance; 2],
            "explicit-load parity",
            0.0,
        )
        .unwrap();
        for frequency in [100.0, 1_000.0, 8_000.0] {
            let omega = core::f64::consts::TAU * frequency;
            let sampled = table.z_at(omega).unwrap();
            let expected = mm_input_impedance_tabulated(
                &duct,
                &gas,
                omega,
                config.loss,
                &table,
                config.n_modes,
                config.extra_slices,
            )
            .unwrap();
            let actual = mm_input_impedance_load(
                &duct,
                &gas,
                omega,
                config.loss,
                sampled,
                config.n_modes,
                config.extra_slices,
            )
            .unwrap();
            assert_eq!(actual.impedance_matrix, expected.impedance_matrix);
            assert_eq!(actual.plane_impedance, expected.plane_impedance);
        }
        for invalid in [
            C64::new(f64::NAN, 0.0),
            C64::new(1.0, f64::INFINITY),
            C64::new(-1.0, 0.0),
        ] {
            assert!(matches!(
                mm_input_impedance_load(
                    &duct,
                    &gas,
                    100.0,
                    config.loss,
                    invalid,
                    config.n_modes,
                    config.extra_slices,
                ),
                Err(DuctError::BadParameter { .. })
            ));
        }
    }

    /// Drive the bank with a volume-velocity impulse and return the
    /// junction pressure series (the runtime impedance's time image).
    fn impulse_response(bank: &mut MmLineBank, samples: usize) -> Vec<f64> {
        let zc0 = bank.zc0();
        let mut p = Vec::with_capacity(samples);
        let mut cup = CupState::default();
        for k in 0..samples {
            let u = if k == 0 { 1.0 } else { 0.0 };
            let boundary = bank.boundary_response().expect("boundary");
            let (p_plus, _, p_now) = cup_junction_boundary(u, boundary, &mut cup, 0.0, zc0, 1.0);
            let _ = bank.push(p_plus).expect("push");
            p.push(p_now);
        }
        p
    }

    /// |Z| peaks of a pressure impulse series via FFT + parabolic refine.
    fn runtime_peaks_hz(p: &[f64], sample_rate_hz: f64, lo_hz: f64, hi_hz: f64) -> Vec<f64> {
        let n = p.len().next_power_of_two();
        let fft = Fft::new(n);
        let mut buf: Vec<FftC64> = (0..n)
            .map(|k| FftC64::new(p.get(k).copied().unwrap_or(0.0), 0.0))
            .collect();
        let mut scratch = vec![FftC64::new(0.0, 0.0); n];
        fft.forward(&mut buf, &mut scratch);
        let df = sample_rate_hz / n as f64;
        let mags: Vec<f64> = buf[..n / 2]
            .iter()
            .map(|c| (c.re * c.re + c.im * c.im).sqrt())
            .collect();
        let mut peaks = Vec::new();
        let k_lo = (lo_hz / df).ceil() as usize;
        let k_hi = (hi_hz / df).floor() as usize;
        for k in k_lo.max(1)..k_hi.min(mags.len() - 1) {
            if mags[k] > mags[k - 1] && mags[k] > mags[k + 1] {
                let (ya, yb, yc) = (mags[k - 1].ln(), mags[k].ln(), mags[k + 1].ln());
                let shift = 0.5 * (ya - yc) / (ya - 2.0 * yb + yc);
                peaks.push((k as f64 + shift) * df);
            }
        }
        peaks
    }

    /// Authority peaks: sweep the MM TMM plane impedance and refine.
    fn authority_peaks_hz(
        duct: &Duct,
        gas: &GasState,
        cfg: &MmLineConfig,
        lo_hz: f64,
        hi_hz: f64,
        count: usize,
    ) -> Vec<f64> {
        let mut mags = Vec::with_capacity(count);
        for i in 0..count {
            let f = lo_hz + (hi_hz - lo_hz) * i as f64 / (count - 1) as f64;
            let omega = core::f64::consts::TAU * f;
            let z = mm_input_impedance(
                duct,
                gas,
                omega,
                cfg.loss,
                Termination::FlangedOpen,
                cfg.n_modes,
                cfg.extra_slices,
            )
            .expect("authority")
            .plane_impedance;
            mags.push((f, z.abs()));
        }
        let mut peaks = Vec::new();
        for i in 1..mags.len() - 1 {
            if mags[i].1 > mags[i - 1].1 && mags[i].1 > mags[i + 1].1 {
                let (ya, yb, yc) = (mags[i - 1].1.ln(), mags[i].1.ln(), mags[i + 1].1.ln());
                let shift = 0.5 * (ya - yc) / (ya - 2.0 * yb + yc);
                let df = mags[i].0 - mags[i - 1].0;
                peaks.push(mags[i].0 + shift * df);
            }
        }
        peaks
    }

    fn cents(a: f64, b: f64) -> f64 {
        1200.0 * (b / a).log2()
    }

    #[test]
    fn ml_001_held_fingering_matches_the_authority() {
        let gas = air20();
        let cfg = config();
        let combos = [brass_combo(0.0), brass_combo(0.08), brass_combo(0.15)];
        let labels = ["open", "crook-1", "crook-2"];
        let load = MmLoad::Analytic(Termination::FlangedOpen);
        let mut bank = MmLineBank::new(&combos, &labels, &gas, &load, &cfg).expect("bank realizes");
        let dt = 1.0 / 24_000.0;
        // LINE FIDELITY: |Z| from the realized taps' own DTFT,
        // Z = zc (1 + R)/(1 - R), peak-matched to the authority. This
        // isolates the realization from the junction loop, read below.
        let taps_peaks = |taps: &[f64], zc0: f64| -> Vec<f64> {
            let count = 391usize;
            let mut mags = Vec::with_capacity(count);
            for i in 0..count {
                let f = 120.0 + (900.0 - 120.0) * i as f64 / (count - 1) as f64;
                let w = core::f64::consts::TAU * f;
                let mut re = 0.0f64;
                let mut im = 0.0f64;
                for (k, &h) in taps.iter().enumerate() {
                    let ph = w * dt * k as f64;
                    re += h * ph.cos();
                    im -= h * ph.sin();
                }
                let r = C64::new(re, im);
                let z = (C64::ONE + r) * (C64::ONE - r).recip();
                mags.push((f, z.abs() * zc0));
            }
            let mut peaks = Vec::new();
            for i in 1..mags.len() - 1 {
                if mags[i].1 > mags[i - 1].1 && mags[i].1 > mags[i + 1].1 {
                    let (ya, yb, yc) = (mags[i - 1].1.ln(), mags[i].1.ln(), mags[i + 1].1.ln());
                    let shift = 0.5 * (ya - yc) / (ya - 2.0 * yb + yc);
                    let df = mags[i].0 - mags[i - 1].0;
                    peaks.push(mags[i].0 + shift * df);
                }
            }
            peaks
        };
        let mut worst_line = 0.0f64;
        let mut worst_loop = 0.0f64;
        let mut detail = String::new();
        for (idx, (duct, label)) in combos.iter().zip(&labels).enumerate() {
            bank.switch(idx, 0).expect("switch");
            let auth = authority_peaks_hz(duct, &gas, &cfg, 120.0, 900.0, 391);
            assert!(auth.len() >= 3, "{label}: auth {auth:?}");
            let line = taps_peaks(bank.combo_taps(idx), bank.zc0());
            let p = impulse_response(&mut bank, 8192);
            let looped = runtime_peaks_hz(&p, 24_000.0, 120.0, 900.0);
            let nearest = |list: &[f64], a: f64| -> f64 {
                list.iter()
                    .copied()
                    .min_by(|x, y| (x - a).abs().partial_cmp(&(y - a).abs()).expect("finite"))
                    .expect("nonempty")
            };
            for &a in auth.iter().take(4) {
                worst_line = worst_line.max(cents(a, nearest(&line, a)).abs());
                worst_loop = worst_loop.max(cents(a, nearest(&looped, a)).abs());
            }
            let _ = core::fmt::Write::write_fmt(
                &mut detail,
                format_args!("{label}: {} auth peaks; ", auth.len().min(4)),
            );
        }
        // AUTHORED bands: the realized LINE must track the authority
        // tightly. The LOOP closes the reflection at the junction's own
        // sample through `boundary_response`, so it carries no one-sample
        // skew. It reads 2.86 cents on this fixture, 1.14 under the bound.
        // With the reflection one sample late it read 25.53.
        let pass = worst_line < 5.0 && worst_loop < 4.0;
        verdict(
            "ml-001-held-fingering-cents",
            pass,
            &format!(
                "{detail}worst line-fidelity {worst_line:.2} cents; worst loop \
                 {worst_loop:.2} cents"
            ),
        );
    }

    /// Solve `(I - D) b = D e0 forcing + h`, the plane-driven junction with a
    /// rigid higher-mode closure, by elimination with partial pivoting.
    fn same_sample_incoming(direct: &[f64], history: &[f64], forcing: f64) -> Vec<f64> {
        let n = history.len();
        let mut rows: Vec<Vec<f64>> = (0..n)
            .map(|i| {
                let mut row: Vec<f64> = (0..n)
                    .map(|j| f64::from(u8::from(i == j)) - direct[i * n + j])
                    .collect();
                row.push(direct[i * n] * forcing + history[i]);
                row
            })
            .collect();
        for column in 0..n {
            let pivot = (column..n)
                .max_by(|&x, &y| {
                    rows[x][column]
                        .abs()
                        .partial_cmp(&rows[y][column].abs())
                        .expect("finite")
                })
                .expect("row");
            rows.swap(column, pivot);
            let chosen = rows[column].clone();
            for (r, row) in rows.iter_mut().enumerate() {
                if r != column {
                    let weight = row[column] / chosen[column];
                    for (entry, &value) in row.iter_mut().zip(&chosen) {
                        *entry -= weight * value;
                    }
                }
            }
        }
        (0..n).map(|i| rows[i][n] / rows[i][i]).collect()
    }

    #[test]
    fn ml_002_matrix_admission_keeps_passive_runtime_controls() {
        let gas = air20();
        let cfg = config();
        let duct = brass_combo(0.0);
        let load = MmLoad::Analytic(Termination::FlangedOpen);
        let mut bank = MmLineBank::new(core::slice::from_ref(&duct), &["open"], &gas, &load, &cfg)
            .expect("dominant multimodal plane response");
        let p_dom = impulse_response(&mut bank, 4096);
        let peaks_dom = runtime_peaks_hz(&p_dom, 24_000.0, 120.0, 1200.0);
        assert!(p_dom.iter().all(|sample| sample.is_finite()));
        assert!(peaks_dom.len() >= 5);

        // The long entrance makes the higher port equal to the local matched
        // Zc to exponentially small accuracy. The Nyquist bound is the least
        // evanescent point in this below-cutoff band.
        let root = fs_duct::modal::j1_roots(1).unwrap()[0];
        let wave = fs_duct::segment_wave(
            &gas, 0.006, core::f64::consts::PI * 24_000.0, cfg.loss,
        ).unwrap();
        let kn = (wave.wavenumber * wave.wavenumber
            - C64::from_re((root / 0.006).powi(2))).sqrt();
        assert!(fs_math::det::exp(-2.0 * kn.im * 0.30) < 1.0e-100);
        let higher_gain = assert_active_higher_mode_realization(&gas, 0.006, 24_000, cfg.loss);
        assert_operator_gain_refused(MatrixFirLine::new(&duct, &gas, &load, &cfg));

        // Keep an actual admitted matrix runtime integration control. Both
        // source owners describe the SAME one-mode resistively loaded duct;
        // no invalid higher-mode line is used to claim a successful bake-off.
        let (control, control_gas, table, mut control_cfg) = full_band_load(24_000);
        control_cfg.n_modes = 1;
        let mut scalar = MmLineBank::new(
            core::slice::from_ref(&control),
            &["resistive"],
            &control_gas,
            MouthLoad::Tabulated(&table),
            &control_cfg,
        ).unwrap();
        let mut matrix = MatrixFirLine::new(
            &control, &control_gas, MouthLoad::Tabulated(&table), &control_cfg,
        ).expect("passive one-mode matrix runtime");
        let scalar_pressure = impulse_response(&mut scalar, 4096);
        let zc0 = matrix.zc0();
        let mut matrix_pressure = Vec::with_capacity(4096);
        for sample in 0..4096 {
            let flow = if sample == 0 { 1.0 } else { 0.0 };
            // The scalar arm's loop: the reflection, the junction and the
            // rigid source closure all hold at this sample.
            let (direct, history) = matrix.boundary_response();
            let incoming = same_sample_incoming(&direct, &history, zc0 * flow)[0];
            let outgoing = incoming + zc0 * flow;
            let pushed = matrix.push(&[outgoing]).unwrap()[0];
            assert!(
                (incoming - pushed).abs() <= 1e-9 * pushed.abs().max(1.0),
                "sample {sample}: read {incoming} pushed {pushed}"
            );
            matrix_pressure.push(outgoing + incoming);
        }
        let scalar_peaks = runtime_peaks_hz(&scalar_pressure, 24_000.0, 200.0, 6000.0);
        let matrix_peaks = runtime_peaks_hz(&matrix_pressure, 24_000.0, 200.0, 6000.0);
        let count = scalar_peaks.len().min(matrix_peaks.len()).min(3);
        assert_eq!(count, 3);
        let worst = scalar_peaks[..count].iter().zip(&matrix_peaks[..count])
            .map(|(&a, &b)| cents(a, b).abs()).fold(0.0_f64, f64::max);
        assert!(worst < 1.0, "admitted one-mode runtime peak error: {worst} cents");
        assert!(matrix.receipt().prefix_change_energy < 1.0e-10);
        assert!(matrix.receipt().peak_operator_norm <= 1.0 + crate::driving_point::PASSIVITY_TOL);
        verdict(
            "ml-002-matrix-reflection-admission",
            true,
            &format!(
                "admitted one-mode runtime worst {worst:.3} cents; \
                 higher-mode realized gain {higher_gain:.6} refused without clipping"
            ),
        );
    }

    #[test]
    fn ml_003_valve_switch_carries_state_without_click() {
        let gas = air20();
        let cfg = config();
        let combos = [brass_combo(0.0), brass_combo(0.08)];
        let labels = ["open", "crook-1"];
        let load = MmLoad::Analytic(Termination::FlangedOpen);
        let run = |switch_at: Option<usize>, hard_cut: bool| -> (Vec<f64>, usize) {
            let mut bank = MmLineBank::new(&combos, &labels, &gas, &load, &cfg).expect("bank");
            let zc0 = bank.zc0();
            let mut p = Vec::with_capacity(1600);
            let mut carried = 0usize;
            for k in 0..1600usize {
                if Some(k) == switch_at {
                    if hard_cut {
                        // The falsifier arm: a FRESH bank (silent line)
                        // replaces the ringing one — the no-lift cut.
                        bank = MmLineBank::new(&combos, &labels, &gas, &load, &cfg).expect("bank");
                        bank.switch(1, 0).expect("switch");
                    } else {
                        bank.switch(1, 96).expect("switch");
                        carried = bank.lift_log().last().expect("lift").carried;
                    }
                }
                let u = if k == 0 { 1.0 } else { 0.0 };
                let boundary = bank.boundary_response().expect("boundary");
                let (p_plus, _, p_now) =
                    cup_junction_boundary(u, boundary, &mut CupState::default(), 0.0, zc0, 1.0);
                let _ = bank.push(p_plus).expect("push");
                p.push(p_now);
            }
            (p, carried)
        };
        let (control, _) = run(None, false);
        let (lifted, carried) = run(Some(700), false);
        let (cut, _) = run(Some(700), true);
        let jump = |p: &[f64]| -> f64 {
            (690..820)
                .map(|k| (p[k] - p[k - 1]).abs())
                .fold(0.0f64, f64::max)
        };
        let control_jump = jump(&control);
        let lifted_jump = jump(&lifted);
        let cut_jump = jump(&cut);
        // The lift must stay within a small factor of the undisturbed
        // signal's own local slew, and the no-lift cut must be visibly
        // worse — the executable proof the carried history matters.
        let pass = carried > 0 && lifted_jump < 3.0 * control_jump && cut_jump > 2.0 * lifted_jump;
        verdict(
            "ml-003-valve-switch-no-click",
            pass,
            &format!(
                "carried {carried} samples; boundary jump control {control_jump:.4e}, \
                 lifted {lifted_jump:.4e}, hard-cut {cut_jump:.4e}"
            ),
        );
    }

    #[test]
    fn ml_004_passivity_and_receipts() {
        let gas = air20();
        let cfg = config();
        let combos = [brass_combo(0.0)];
        let load = MmLoad::Analytic(Termination::FlangedOpen);
        let bank = MmLineBank::new(&combos, &["open"], &gas, &load, &cfg).expect("bank");
        let receipt = &bank.receipts()[0];
        // The STORED taps (what a switch rebuilds from) must satisfy
        // |R| <= 1 on the realization grid without 1/peak clipping.
        let dt = 1.0 / 24_000.0;
        let grid: Vec<f64> = (1..=receipt.n_fft / 2)
            .map(|k| core::f64::consts::TAU * k as f64 / (receipt.n_fft as f64 * dt))
            .collect();
        let peak_after = super::dtft_peak(&bank.taps[0], dt, &grid);
        let pass = peak_after <= 1.0 + 1e-12
            && receipt.peak_reflectance <= 1.0 + 1e-12
            && receipt.n_fft >= 1024
            && receipt.rungs_tried >= 1
            && receipt.tail_energy.is_finite();
        verdict(
            "ml-004-per-line-passivity",
            pass,
            &format!(
                "stored-tap |R| peak {peak_after:.6} (4x-oversampled {:.6}), n_fft {}, rungs_tried {}, tail_energy {:.3e}",
                receipt.peak_reflectance,
                receipt.n_fft,
                receipt.rungs_tried,
                receipt.tail_energy,
            ),
        );
    }

    #[test]
    fn ml_005_mouthpiece_cup_matches_the_analytic_shunt() {
        // The cup junction's runtime impedance must match the analytic
        // parallel-compliance transform Z' = Z/(1 + i omega C Z) of the
        // cup-free runtime impedance at the first peaks.
        let gas = air20();
        let cfg = config();
        let combos = [brass_combo(0.0)];
        let load = MmLoad::Analytic(Termination::FlangedOpen);
        let volume_m3 = 6.0e-6; // ~6 cc mouthpiece cup (authored)
        let compliance = volume_m3 / (gas.density * gas.sound_speed * gas.sound_speed);
        let dt = 1.0 / 24_000.0;
        let n = 32_768usize;
        let render = |with_cup: bool| -> Vec<f64> {
            let mut bank = MmLineBank::new(&combos, &["open"], &gas, &load, &cfg).expect("bank");
            let zc0 = bank.zc0();
            let mut cup = super::CupState::default();
            let mut p = Vec::with_capacity(n);
            for k in 0..n {
                let u = if k == 0 { 1.0 } else { 0.0 };
                let boundary = bank.boundary_response().expect("boundary");
                let c = if with_cup { compliance } else { 0.0 };
                let (p_plus, _, p_now) = cup_junction_boundary(u, boundary, &mut cup, c, zc0, dt);
                let _ = bank.push(p_plus).expect("push");
                p.push(p_now);
            }
            p
        };
        let p_free = render(false);
        let p_cup = render(true);
        let fft = Fft::new(n);
        let spectrum = |p: &[f64]| -> Vec<C64> {
            let mut buf: Vec<FftC64> = p.iter().map(|&x| FftC64::new(x, 0.0)).collect();
            let mut scratch = vec![FftC64::new(0.0, 0.0); n];
            fft.forward(&mut buf, &mut scratch);
            buf[..n / 2].iter().map(|c| C64::new(c.re, c.im)).collect()
        };
        let z_free = spectrum(&p_free);
        let z_cup = spectrum(&p_cup);
        let mut worst = 0.0f64;
        for k in 160..1600usize {
            // 117..1170 Hz at df = 24000/32768.
            let omega = core::f64::consts::TAU * 24_000.0 * k as f64 / n as f64;
            // Runtime spectra are e^{+iwt} (DFT); the analytic transform
            // must use the SAME convention: Y_cup = -i omega C there.
            let denom = C64::ONE + C64::new(0.0, omega * compliance) * z_free[k];
            let want = z_free[k] * denom.recip();
            let rel = (z_cup[k] - want).abs() / want.abs().max(1e-300);
            worst = worst.max(rel);
        }
        // Trapezoidal compliance. On this window the junction equals the
        // exact discrete shunt to six places, so what remains is the
        // trapezoid against the analytic i omega C: 0.0110. An 8192-sample
        // window cuts the response before it decays and reads 0.0436, near
        // an impedance minimum at 336.9 Hz. With the reflection one sample
        // late that cut cost 0.0177. Why it costs 2.5 times more on this
        // loop is not traced.
        let pass = worst < 0.05;
        verdict(
            "ml-005-cup-shunt-analytic",
            pass,
            &format!("worst rel dev vs Z/(1+i w C Z): {worst:.4}"),
        );
    }

    #[test]
    fn ml_006_causality_splice_and_refusals() {
        let gas = air20();
        let cfg = config();
        let combos = [brass_combo(0.0)];
        let load = MmLoad::Analytic(Termination::FlangedOpen);
        let bank = MmLineBank::new(&combos, &["open"], &gas, &load, &cfg).expect("bank");
        // CAUSALITY WITNESS for the conjugation discipline: the realized
        // reflectance IR must concentrate its energy in the first half
        // (the flipped-conjugation mutant time-reverses it).
        let taps = &bank.taps[0];
        let head: f64 = taps[..taps.len() / 2].iter().map(|t| t * t).sum();
        let tail: f64 = taps[taps.len() / 2..].iter().map(|t| t * t).sum();
        let causal = head > 10.0 * tail;
        // Splice disclosure with the committed zolja bell table.
        let text = std::fs::read_to_string("../../data/radiation/bell-fixture-zl.tsv")
            .expect("committed bell table");
        let mut omegas = Vec::new();
        let mut zs = Vec::new();
        for line in text.lines().filter(|l| !l.starts_with('#')) {
            let cols: Vec<&str> = line.split('\t').collect();
            omegas.push(cols[0].parse::<f64>().expect("omega"));
            zs.push(C64::new(
                cols[1].parse::<f64>().expect("re"),
                cols[2].parse::<f64>().expect("im"),
            ));
        }
        let table = TabulatedLoad::try_new(omegas, zs, "bell", 1.0e-6).expect("table");
        // The bell table and its analytic fallback disagree at the table's
        // band edges: a jump in R(ω). A jump leaves an N-independent tail in
        // the realized IR, so the converged ladder must REFUSE the splice by
        // name instead of realizing it silently. Until bakes are band-complete
        // (.100), a spliced load is not a convergent line.
        let spliced = MmLineBank::new(
            &combos,
            &["open"],
            &gas,
            &MmLoad::TabulatedWithFallback {
                table: &table,
                fallback: Termination::FlangedOpen,
            },
            &cfg,
        );
        let splice_refused = matches!(spliced, Err(MmLineError::LadderUnconverged { .. }));
        let splice_detail = match &spliced {
            Ok(b) => format!(
                "REALIZED table_bins={} fallback_bins={}",
                b.receipts()[0].table_bins,
                b.receipts()[0].fallback_bins
            ),
            Err(e) => format!("refused: {e}"),
        };
        // Refusals.
        let empty = MmLineBank::new(&[], &[], &gas, &load, &cfg).is_err();
        let mismatch = MmLineBank::new(&combos, &["a", "b"], &gas, &load, &cfg).is_err();
        let mut bank2 = MmLineBank::new(&combos, &["open"], &gas, &load, &cfg).expect("bank");
        let unknown = bank2.switch(5, 0).is_err();
        let (control, control_gas, table, mut control_cfg) = full_band_load(24_000);
        control_cfg.n_modes = 1;
        let mut matrix = MatrixFirLine::new(
            &control, &control_gas, MouthLoad::Tabulated(&table), &control_cfg,
        ).expect("passive one-mode matrix");
        let short_push = matrix.push(&[]).is_err();
        let pass = causal && splice_refused && empty && mismatch && unknown && short_push;
        verdict(
            "ml-006-causality-splice-refusals",
            pass,
            &format!(
                "causal head/tail {:.1}x; splice {splice_detail}; \
                 refusals {empty}/{mismatch}/{unknown}/{short_push}",
                (head / tail.max(1e-300)),
            ),
        );
    }

    /// Regression for bead frankensim-mxw6x and pexfp.82. The shared ladder
    /// must stop only at a CONVERGED rung (tail and peaks; the old
    /// grow-then-clamp silently truncated long bores), and must refuse
    /// typed-and-loud only past the authored 65536-tap ceiling.
    #[test]
    fn ml_007_fft_densifies_or_refuses_never_truncates() {
        let cfg = config();
        let gas = air20();
        let load = MmLoad::Analytic(Termination::FlangedOpen);
        // Round-trip delay g = 2L/c * fs = 700 samples. The ladder starts at
        // four round trips (4096) and must stop only once the tail and the
        // first three peaks converge, on more than one rung.
        let fs = f64::from(cfg.sample_rate_hz);
        let c = gas.sound_speed;
        let long_l = 700.0f64 * c / (2.0 * fs);
        let long = Duct {
            segments: vec![Segment::Cylinder {
                radius: 0.004,
                length: long_l,
            }],
        };
        let bank = MmLineBank::new(std::slice::from_ref(&long), &["open"], &gas, &load, &cfg)
            .expect("long bore densifies instead of truncating");
        let ladder = crate::driving_point::LineLadder::default();
        let receipt = &bank.receipts()[0];
        let dense_ok = receipt.n_fft >= 4096
            && receipt.rungs_tried >= 2
            && receipt.tail_energy < ladder.tail_tol
            && receipt.peak_shift_cents < ladder.peak_tol_cents;
        // Ceiling refusal: a bore demanding far beyond 65536 taps is
        // refused with the authored message rather than truncated.
        let absurd = Duct {
            segments: vec![Segment::Cylinder {
                radius: 0.002,
                length: 100_000.0,
            }],
        };
        let refused = matches!(
            MmLineBank::new(std::slice::from_ref(&absurd), &["open"], &gas, &load, &cfg),
            Err(MmLineError::Invalid { what })
                if what.contains("65536")
        );
        // The matrix path still densifies a valid one-mode long-bore control.
        // Its original matched higher ports are separately witnessed active
        // after realization and must receive the exact power-gain refusal.
        let plane_cfg = MmLineConfig { n_modes: 1, ..cfg };
        let matrix = MatrixFirLine::new(&long, &gas, &load, &plane_cfg);
        let matrix_detail = match &matrix {
            Ok(m) => format!("{:?}", m.receipt()),
            Err(e) => format!("refused: {e}"),
        };
        let matrix_long = matrix.as_ref().is_ok_and(|m| {
            let r = m.receipt();
            r.rungs_tried >= 2
                && r.n_fft == m.n_fft()
                && r.tail_energy < ladder.tail_tol
                && r.prefix_change_energy < ladder.tail_tol
                && r.peak_shift_cents < ladder.peak_tol_cents
                && r.peak_operator_norm <= 1.0 + crate::driving_point::PASSIVITY_TOL
        });
        assert_active_higher_mode_realization(&gas, 0.004, cfg.sample_rate_hz, cfg.loss);
        assert_operator_gain_refused(MatrixFirLine::new(&long, &gas, &load, &cfg));
        let matrix_refused = matches!(
            MatrixFirLine::new(&absurd, &gas, &load, &cfg),
            Err(MmLineError::Invalid { what }) if what.contains("65536")
        );
        let pass = dense_ok && refused && matrix_long && matrix_refused;
        verdict(
            "ml-007-fft-densify-or-refuse",
            pass,
            &format!(
                "converged n_fft={} after {} rungs (tail {:.3e} < {:e}, shift {:.4} c < {}); \
                 ceiling refusal={refused}; matrix {matrix_detail}, ceiling refusal={matrix_refused}",
                receipt.n_fft,
                receipt.rungs_tried,
                receipt.tail_energy,
                ladder.tail_tol,
                receipt.peak_shift_cents,
                ladder.peak_tol_cents
            ),
        );
    }

    /// The receipt's own read on a delayed reflection `R = -g e^{i w T}`: the
    /// taps realized from it read nothing against it, and the same taps one
    /// sample late read the cents that sample moves every peak by. At 32768
    /// bins and 32 kHz, the trumpet card's resolution, the parabola's bias on
    /// this curve is 0.007 c and 0.001 dB in a numpy replica of the read.
    #[test]
    fn image_peak_error_reads_a_planted_sample_of_delay() {
        let (n_fft, dt, delay, gain) = (32_768_usize, 1.0 / 32_000.0, 100.3, 0.9);
        let r_pos: Vec<C64> = (0..=n_fft / 2)
            .map(|k| {
                let phase = core::f64::consts::TAU * k as f64 * delay / n_fft as f64;
                C64::new(-gain * phase.cos(), -gain * phase.sin())
            })
            .collect();
        let taps = crate::driving_point::realize_reflectance_ir_from_positive_spectrum(
            &r_pos, n_fft, delay, false,
        );
        let (pairs, cents, db) = image_peak_error(&r_pos, &taps, dt);
        assert_eq!(pairs, 10);
        assert!(cents < 1e-6 && db < 1e-6, "on time: {cents} c, {db} dB");
        let mut late = taps;
        late.rotate_right(1);
        let (pairs, cents, db) = image_peak_error(&r_pos, &late, dt);
        let predicted = 1200.0 * ((delay + 1.0) / delay).log2();
        assert_eq!(pairs, 10);
        assert!(
            (cents - predicted).abs() < 0.05 && db < 0.01,
            "one sample late: {cents} c against {predicted} c, {db} dB"
        );
    }
}

#[cfg(test)]
mod flanged_tests;
