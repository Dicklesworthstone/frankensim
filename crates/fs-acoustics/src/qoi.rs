//! Semantic logarithmic acoustic QoIs, declared phasor conventions, IEC 61672-1
//! frequency weightings, and sesquilinear power vs transpose reciprocity.

use fs_math::c64::C64;
use fs_math::det;

use crate::{AcousticError, det_log10, det_pow10};

/// Declared time-harmonic phasor and amplitude convention.
///
/// Mixing peak vs RMS changes active power by a factor of 2; mixing `e^{-i omega t}`
/// vs `e^{+i omega t}` flips the sign of reactive impedance and radiation outgoing
/// wave direction. Every frequency-domain API in `fs-acoustics` binds this explicitly.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PhasorConvention {
    /// Peak phasor `p(t) = Re(P * e^{-i omega t})` (matches `fs-bem::helmholtz`).
    PeakExpMinusIwt,
    /// Peak phasor `p(t) = Re(P * e^{+i omega t})` (electrical engineering convention).
    PeakExpPlusIwt,
    /// RMS phasor `p(t) = Re(sqrt(2) * P_rms * e^{-i omega t})`.
    RmsExpMinusIwt,
    /// RMS phasor `p(t) = Re(sqrt(2) * P_rms * e^{+i omega t})`.
    RmsExpPlusIwt,
}

impl PhasorConvention {
    /// Multiplicative factor in time-averaged active power: `0.5` for Peak, `1.0` for RMS.
    #[must_use]
    pub const fn power_factor(self) -> f64 {
        match self {
            Self::PeakExpMinusIwt | Self::PeakExpPlusIwt => 0.5,
            Self::RmsExpMinusIwt | Self::RmsExpPlusIwt => 1.0,
        }
    }

    /// Factor `s_t` such that `d/dt` maps phasor `X` to `s_t * X`:
    /// `-i*omega` for `e^{-i omega t}`, `+i*omega` for `e^{+i omega t}`.
    #[must_use]
    pub const fn time_derivative_factor(self, omega_rad_s: f64) -> C64 {
        match self {
            Self::PeakExpMinusIwt | Self::RmsExpMinusIwt => C64::new(0.0, -omega_rad_s),
            Self::PeakExpPlusIwt | Self::RmsExpPlusIwt => C64::new(0.0, omega_rad_s),
        }
    }

    /// Convert phasor magnitude `|P|` to RMS magnitude `P_rms`.
    #[must_use]
    pub fn to_rms_amplitude(self, phasor_abs: f64) -> f64 {
        match self {
            Self::PeakExpMinusIwt | Self::PeakExpPlusIwt => {
                phasor_abs * core::f64::consts::FRAC_1_SQRT_2
            }
            Self::RmsExpMinusIwt | Self::RmsExpPlusIwt => phasor_abs,
        }
    }

    /// True if this convention uses `e^{-i omega t}` (workspace acoustic standard).
    #[must_use]
    pub const fn is_exp_minus_iwt(self) -> bool {
        matches!(self, Self::PeakExpMinusIwt | Self::RmsExpMinusIwt)
    }
}

/// Reference datum for logarithmic acoustic levels (never an unstated float).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum AcousticReference {
    /// Airborne sound pressure reference `p_ref = 20 µPa`.
    AirSoundPressure,
    /// Underwater sound pressure reference `p_ref = 1 µPa`.
    UnderwaterSoundPressure,
    /// Sound power reference `W_ref = 1 pW` (`1e-12 W`).
    SoundPower,
    /// Explicit custom positive physical reference value in SI units.
    Custom {
        /// Reference value (`> 0`).
        value: f64,
        /// Physical unit label (e.g. `"Pa"`, `"W"`).
        unit: &'static str,
    },
}

impl AcousticReference {
    /// Numeric reference value in SI units.
    pub fn value(self) -> Result<f64, AcousticError> {
        let v = match self {
            Self::AirSoundPressure => 20.0e-6,
            Self::UnderwaterSoundPressure => 1.0e-6,
            Self::SoundPower => 1.0e-12,
            Self::Custom { value, .. } => value,
        };
        if !v.is_finite() || v <= 0.0 {
            return Err(AcousticError::InvalidInput(
                "acoustic reference value must be finite and positive",
            ));
        }
        Ok(v)
    }
}

/// IEC 61672-1 standardized acoustic frequency weighting.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FrequencyWeighting {
    /// Unweighted (flat / zero weighting).
    Z,
    /// IEC 61672-1 A-weighting (human ear loudness at moderate levels, 0 dB at 1 kHz).
    A,
    /// IEC 61672-1 C-weighting (high-level flat response with low/high roll-off, 0 dB at 1 kHz).
    C,
}

impl FrequencyWeighting {
    /// Exact IEC 61672-1 weighting offset in decibels at frequency `freq_hz > 0`.
    pub fn offset_db(self, freq_hz: f64) -> Result<f64, AcousticError> {
        if !freq_hz.is_finite() || freq_hz <= 0.0 {
            return Err(AcousticError::InvalidInput(
                "frequency weighting requires positive finite frequency",
            ));
        }
        match self {
            Self::Z => Ok(0.0),
            Self::A => {
                let r_f = ra_transfer(freq_hz);
                let r_1k = ra_transfer(1000.0);
                Ok(20.0 * det_log10(r_f / r_1k))
            }
            Self::C => {
                let r_f = rc_transfer(freq_hz);
                let r_1k = rc_transfer(1000.0);
                Ok(20.0 * det_log10(r_f / r_1k))
            }
        }
    }
}

fn ra_transfer(f: f64) -> f64 {
    const F1: f64 = 20.598_997;
    const F2: f64 = 107.652_65;
    const F3: f64 = 737.862_23;
    const F4: f64 = 12_194.217;
    let f2 = f * f;
    let num = (F4 * F4) * (f2 * f2);
    let den = (f2 + F1 * F1)
        * det::sqrt((f2 + F2 * F2) * (f2 + F3 * F3))
        * (f2 + F4 * F4);
    num / den
}

fn rc_transfer(f: f64) -> f64 {
    const F1: f64 = 20.598_997;
    const F4: f64 = 12_194.217;
    let f2 = f * f;
    let num = (F4 * F4) * f2;
    let den = (f2 + F1 * F1) * (f2 + F4 * F4);
    num / den
}

/// Spectral aggregation bandwidth semantics.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum BandwidthKind {
    /// Single tonal or narrowband FFT bin with declared resolution `df_hz`.
    Narrowband {
        /// Frequency bin resolution [Hz].
        df_hz: f64,
    },
    /// ANSI/IEC one-third octave band.
    OneThirdOctave,
    /// ANSI/IEC full octave band.
    Octave,
    /// Integrated broadband level over a declared frequency range `[f_min_hz, f_max_hz]`.
    Broadband {
        /// Lower integration frequency [Hz].
        f_min_hz: f64,
        /// Upper integration frequency [Hz].
        f_max_hz: f64,
    },
}

/// Explicit observation geometry attached to an SPL/SWL quantity.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ObservationGeometry {
    /// Free-field point microphone at distance `radius_m` with directivity factor `Q >= 1`.
    FreeField {
        /// Observation radius [m].
        radius_m: f64,
        /// Directivity factor (`1.0` full sphere, `2.0` half-space over rigid plane).
        directivity_q: f64,
    },
    /// Interior duct cross-section of area `area_m2`.
    DuctCrossSection {
        /// Cross-sectional area [m^2].
        area_m2: f64,
    },
    /// Closed radiating surface integral of total area `area_m2`.
    ClosedSurface {
        /// Surface area [m^2].
        area_m2: f64,
    },
    /// Interior cavity probe point `[x, y, z]` [m].
    CavityPoint {
        /// Probe coordinates [m].
        coords_m: [f64; 3],
    },
}

/// Typed Sound Pressure Level (SPL) carrying full reference, weighting,
/// bandwidth, geometry, and phasor-convention provenance.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SoundPressureLevel {
    /// Unweighted (Z) SPL [dB re reference].
    pub spl_db: f64,
    /// Frequency-weighted SPL [dB(A/C/Z) re reference].
    pub weighted_spl_db: f64,
    /// Underlying RMS acoustic pressure [Pa].
    pub p_rms_pa: f64,
    /// Declared reference datum.
    pub reference: AcousticReference,
    /// Declared frequency weighting.
    pub weighting: FrequencyWeighting,
    /// Declared spectral bandwidth.
    pub bandwidth: BandwidthKind,
    /// Declared observation geometry.
    pub geometry: ObservationGeometry,
    /// Declared phasor convention.
    pub convention: PhasorConvention,
}

impl SoundPressureLevel {
    /// Construct a typed SPL from a complex pressure phasor at `freq_hz`.
    pub fn from_phasor(
        pressure: C64,
        freq_hz: f64,
        reference: AcousticReference,
        weighting: FrequencyWeighting,
        bandwidth: BandwidthKind,
        geometry: ObservationGeometry,
        convention: PhasorConvention,
    ) -> Result<Self, AcousticError> {
        if !pressure.re.is_finite() || !pressure.im.is_finite() {
            return Err(AcousticError::NonFinite("pressure phasor"));
        }
        let p_ref = reference.value()?;
        let p_rms_pa = convention.to_rms_amplitude(pressure.abs());
        if p_rms_pa <= 0.0 {
            return Err(AcousticError::InvalidInput(
                "SPL requires strictly positive acoustic pressure amplitude",
            ));
        }
        let spl_db = 20.0 * det_log10(p_rms_pa / p_ref);
        let offset = weighting.offset_db(freq_hz)?;
        Ok(Self {
            spl_db,
            weighted_spl_db: spl_db + offset,
            p_rms_pa,
            reference,
            weighting,
            bandwidth,
            geometry,
            convention,
        })
    }
}

/// Typed Sound Power Level (SWL) carrying reference, weighting, and convention.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SoundPowerLevel {
    /// Unweighted sound power level [dB re `W_ref`].
    pub swl_db: f64,
    /// Frequency-weighted sound power level [dB(A/C/Z)].
    pub weighted_swl_db: f64,
    /// Active acoustic power [W] (`> 0`).
    pub power_w: f64,
    /// Declared reference datum (typically `AcousticReference::SoundPower`).
    pub reference: AcousticReference,
    /// Declared frequency weighting.
    pub weighting: FrequencyWeighting,
    /// Declared phasor convention.
    pub convention: PhasorConvention,
}

impl SoundPowerLevel {
    /// Construct a typed SWL from strictly positive active radiated power `power_w > 0`.
    pub fn from_power_w(
        power_w: f64,
        freq_hz: f64,
        reference: AcousticReference,
        weighting: FrequencyWeighting,
        convention: PhasorConvention,
    ) -> Result<Self, AcousticError> {
        if !power_w.is_finite() || power_w <= 0.0 {
            return Err(AcousticError::InvalidInput(
                "SWL requires strictly positive finite acoustic power",
            ));
        }
        let w_ref = reference.value()?;
        let swl_db = 10.0 * det_log10(power_w / w_ref);
        let offset = weighting.offset_db(freq_hz)?;
        Ok(Self {
            swl_db,
            weighted_swl_db: swl_db + offset,
            power_w,
            reference,
            weighting,
            convention,
        })
    }

    /// Free-field point-source SPL at distance `radius_m` with directivity factor `Q >= 1`
    /// (`L_p = L_w + 10 log10(Q / (4 pi r^2))` for matched air reference `rho c ≈ 400 Pa·s/m`,
    /// exact impedance correction `10 log10(rho c / 400)` included!).
    pub fn free_field_spl(
        &self,
        radius_m: f64,
        directivity_q: f64,
        medium_specific_impedance: f64,
    ) -> Result<f64, AcousticError> {
        if !radius_m.is_finite()
            || radius_m <= 0.0
            || !directivity_q.is_finite()
            || directivity_q <= 0.0
            || !medium_specific_impedance.is_finite()
            || medium_specific_impedance <= 0.0
        {
            return Err(AcousticError::InvalidInput(
                "free-field SPL projection requires positive radius, directivity, and rho*c",
            ));
        }
        let intensity = self.power_w * directivity_q / (4.0 * core::f64::consts::PI * radius_m * radius_m);
        let p_rms = det::sqrt(intensity * medium_specific_impedance);
        let p_ref = AcousticReference::AirSoundPressure.value()?;
        Ok(20.0 * det_log10(p_rms / p_ref))
    }
}

/// Energetically sum incoherent decibel levels `10 log10(sum 10^{L_i / 10})`.
pub fn combine_incoherent_levels_db(levels_db: &[f64]) -> Result<f64, AcousticError> {
    if levels_db.is_empty() {
        return Err(AcousticError::InvalidInput(
            "cannot combine empty decibel list",
        ));
    }
    let mut max_l = f64::NEG_INFINITY;
    for &l in levels_db {
        if !l.is_finite() {
            return Err(AcousticError::NonFinite("decibel level"));
        }
        if l > max_l {
            max_l = l;
        }
    }
    // Shift by `max_l` to prevent overflow/underflow at extreme levels.
    let sum_rel: f64 = levels_db
        .iter()
        .map(|&l| det_pow10(0.1 * (l - max_l)))
        .sum();
    Ok(max_l + 10.0 * det_log10(sum_rel))
}

/// Sesquilinear complex acoustic power `S = factor * p * conj(u_vol)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ComplexAcousticPower {
    /// Time-averaged active power `Re(S)` [W].
    pub active_w: f64,
    /// Reactive power `Im(S)` [var].
    pub reactive_var: f64,
    /// Apparent power `|S|` [VA].
    pub apparent_va: f64,
    /// Phasor convention used to compute `S`.
    pub convention: PhasorConvention,
}

/// Compute sesquilinear Hermitian complex power `factor * sum_i p_i * conj(u_i)`.
pub fn sesquilinear_power(
    pressures: &[C64],
    volume_velocities: &[C64],
    convention: PhasorConvention,
) -> Result<ComplexAcousticPower, AcousticError> {
    if pressures.len() != volume_velocities.len() {
        return Err(AcousticError::InvalidInput(
            "pressure and velocity slices must have equal length",
        ));
    }
    let factor = convention.power_factor();
    let mut sum = C64::ZERO;
    for (&p, &u) in pressures.iter().zip(volume_velocities) {
        if !p.re.is_finite() || !p.im.is_finite() || !u.re.is_finite() || !u.im.is_finite() {
            return Err(AcousticError::NonFinite("phasor in sesquilinear power"));
        }
        sum = sum + (p * u.conj());
    }
    let scaled = sum.scale(factor);
    Ok(ComplexAcousticPower {
        active_w: scaled.re,
        reactive_var: scaled.im,
        apparent_va: scaled.abs(),
        convention,
    })
}

/// Audit contrasting **transpose reciprocity** (`p_a^T v_b == p_b^T v_a`, bilinear)
/// against the **Hermitian energy adjoint** (`p_a^H v_b`, sesquilinear).
///
/// In lossless quiescent media, the acoustic operator is complex-symmetric (`A^T = A`)
/// so transpose reciprocity holds; in convected mean flow (`M != 0`) or non-reciprocal
/// gyroscopic/active media, transpose reciprocity breaks even though the Hermitian
/// energy pairing remains well-defined.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ReciprocityAudit {
    /// Bilinear cross-pairing `p_a^T u_b`.
    pub bilinear_ab: C64,
    /// Bilinear cross-pairing `p_b^T u_a`.
    pub bilinear_ba: C64,
    /// Relative transpose-reciprocity defect `|p_a^T u_b - p_b^T u_a| / scale`.
    pub transpose_reciprocity_defect: f64,
    /// Sesquilinear Hermitian pairing `p_a^H u_b`.
    pub hermitian_ab: C64,
    /// Sesquilinear Hermitian pairing `p_b^H u_a`.
    pub hermitian_ba: C64,
    /// Relative Hermitian discrepancy `|p_a^H u_b - conj(p_b^H u_a)| / scale`
    /// (nonzero in lossy media where `A != A^H` even when `A = A^T`!).
    pub hermitian_asymmetry: f64,
}

/// Compare bilinear transpose reciprocity vs Hermitian inner product on two load cases.
pub fn audit_reciprocity_vs_hermitian(
    p_a: &[C64],
    u_a: &[C64],
    p_b: &[C64],
    u_b: &[C64],
) -> Result<ReciprocityAudit, AcousticError> {
    if p_a.len() != u_a.len() || p_a.len() != p_b.len() || p_a.len() != u_b.len() || p_a.is_empty()
    {
        return Err(AcousticError::InvalidInput(
            "reciprocity audit requires non-empty equal-length state vectors",
        ));
    }
    let mut bil_ab = C64::ZERO;
    let mut bil_ba = C64::ZERO;
    let mut her_ab = C64::ZERO;
    let mut her_ba = C64::ZERO;
    for i in 0..p_a.len() {
        bil_ab = bil_ab + p_a[i] * u_b[i];
        bil_ba = bil_ba + p_b[i] * u_a[i];
        her_ab = her_ab + p_a[i].conj() * u_b[i];
        her_ba = her_ba + p_b[i].conj() * u_a[i];
    }
    let scale_bil = bil_ab.abs().max(bil_ba.abs()).max(1.0e-30);
    let scale_her = her_ab.abs().max(her_ba.abs()).max(1.0e-30);
    Ok(ReciprocityAudit {
        bilinear_ab: bil_ab,
        bilinear_ba: bil_ba,
        transpose_reciprocity_defect: (bil_ab - bil_ba).abs() / scale_bil,
        hermitian_ab: her_ab,
        hermitian_ba: her_ba,
        hermitian_asymmetry: (her_ab - her_ba.conj()).abs() / scale_her,
    })
}
