//! Level 5 of the acoustics formulation ladder: uniform subsonic convected
//! Helmholtz propagation and identity-preserving NVH source ladder.

use fs_blake3::{ContentHash, hash_domain};
use fs_evidence::Color;
use fs_math::c64::C64;

use crate::qoi::PhasorConvention;
use crate::{ACOUSTICS_RECEIPT_DOMAIN, AcousticError, AcousticMedium, c_exp};

/// Mean-flow regime classification for convected-acoustics admission.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum MeanFlowRegime {
    /// Uniform subsonic potential/plug mean flow with Mach number `|M| < 1`.
    UniformSubsonic {
        /// Axial mean-flow Mach number `M = U_0 / c_0` (`|M| < 1`).
        mach_number: f64,
    },
    /// Nonuniform or vortical mean flow — explicitly refused here and escalated
    /// to LEE/APE or direct CAA `[M]`.
    NonuniformVortical,
}

/// Result of 1-D uniform subsonic convected Helmholtz propagation across length `L`.
#[derive(Debug, Clone, PartialEq)]
pub struct ConvectedDuctReport {
    /// Downstream propagating wavenumber `k_+ = k / (1 + M)` [1/m].
    pub k_downstream: f64,
    /// Upstream propagating wavenumber `k_- = k / (1 - M)` [1/m].
    pub k_upstream: f64,
    /// Downstream-to-upstream phase-shift factor `exp(i k_+ L)` (in `e^{-i omega t}`).
    pub downstream_transfer: C64,
    /// Upstream-to-downstream phase-shift factor `exp(i k_- L)` (in `e^{-i omega t}`).
    pub upstream_transfer: C64,
    /// True iff `M == 0` (ordinary acoustic transpose reciprocity holds ONLY in quiescent flow).
    pub transpose_reciprocity_holds: bool,
    /// Honest authority color (`Color::Estimated`).
    pub color: Color,
    /// Content-addressed BLAKE3 receipt digest.
    pub receipt_digest: ContentHash,
}

/// Evaluate 1-D convected Helmholtz plane-wave propagation across `length_m`.
///
/// Admits ONLY [`MeanFlowRegime::UniformSubsonic`] with `|M| < 1`.
/// Nonuniform vortical flows refuse with [`AcousticError::EscalationRequired`];
/// transonic/supersonic `|M| >= 1` refuses with [`AcousticError::StabilityRefusal`].
pub fn convected_duct_propagation(
    length_m: f64,
    medium: AcousticMedium,
    freq_hz: f64,
    regime: MeanFlowRegime,
    convention: PhasorConvention,
) -> Result<ConvectedDuctReport, AcousticError> {
    if !length_m.is_finite() || length_m <= 0.0 {
        return Err(AcousticError::InvalidInput("length_m must be positive"));
    }
    let mach = match regime {
        MeanFlowRegime::NonuniformVortical => {
            return Err(AcousticError::EscalationRequired(
                "nonuniform vortical mean flow cannot use convected Helmholtz; escalate to LEE/APE or direct CAA [M]",
            ));
        }
        MeanFlowRegime::UniformSubsonic { mach_number } => {
            if !mach_number.is_finite() {
                return Err(AcousticError::NonFinite("mean-flow Mach number"));
            }
            if mach_number.abs() >= 1.0 {
                return Err(AcousticError::StabilityRefusal(
                    "convected Helmholtz requires strictly subsonic |M| < 1",
                ));
            }
            mach_number
        }
    };
    let (_omega, k) = medium.omega_and_k(freq_hz)?;
    let k_downstream = k / (1.0 + mach);
    let k_upstream = k / (1.0 - mach);
    let sign_w = if convention.is_exp_minus_iwt() {
        1.0
    } else {
        -1.0
    };
    let downstream_transfer = c_exp(C64::new(0.0, sign_w * k_downstream * length_m));
    let upstream_transfer = c_exp(C64::new(0.0, sign_w * k_upstream * length_m));

    let mut payload = Vec::with_capacity(64);
    payload.extend_from_slice(b"CONV_HELM");
    payload.extend_from_slice(&length_m.to_bits().to_le_bytes());
    payload.extend_from_slice(&mach.to_bits().to_le_bytes());
    payload.extend_from_slice(&freq_hz.to_bits().to_le_bytes());
    let receipt_digest = hash_domain(ACOUSTICS_RECEIPT_DOMAIN, &payload);

    Ok(ConvectedDuctReport {
        k_downstream,
        k_upstream,
        downstream_transfer,
        upstream_transfer,
        transpose_reciprocity_holds: mach == 0.0,
        color: Color::Estimated {
            estimator: "fs-acoustics:convected-helmholtz-1d:v1".into(),
            dispersion: 0.0,
        },
        receipt_digest,
    })
}

/// Physical excitation mechanism identity preserved across NVH propagation stages.
#[derive(Debug, Clone, PartialEq)]
pub enum NvhSourceMechanism {
    /// Electric motor electromagnetic radial/tangential force harmonic.
    RotatingEmOrder {
        /// Mechanical shaft speed [RPM] (`> 0`).
        shaft_rpm: f64,
        /// Electrical/spatial harmonic order (`> 0`).
        order: f64,
        /// Spatial circumferential mode number `r`.
        spatial_mode: i32,
    },
    /// Gear-mesh / bearing-pass excitation harmonic.
    GearBearingOrder {
        /// Shaft speed [RPM] (`> 0`).
        shaft_rpm: f64,
        /// Tooth count or bearing fault order (`> 0`).
        mesh_order: f64,
        /// Harmonic index `h >= 1`.
        harmonic: u32,
    },
    /// Synchronous rotor mass imbalance (`1X` shaft order).
    RotorImbalance {
        /// Shaft speed [RPM] (`> 0`).
        shaft_rpm: f64,
        /// Unbalance product `m * e` [kg·m] (`> 0`).
        unbalance_kg_m: f64,
    },
    /// Internal-combustion cylinder pressure harmonic.
    CombustionHarmonic {
        /// Engine speed [RPM] (`> 0`).
        engine_rpm: f64,
        /// Firing order (`> 0`).
        firing_order: f64,
    },
    /// Valve or port unsteady flow acoustic source.
    ValveFlowSource {
        /// Characteristic Strouhal / tonal frequency [Hz] (`> 0`).
        freq_hz: f64,
        /// Equivalent compact monopole volume-velocity amplitude [m^3/s].
        volume_velocity: C64,
    },
    /// Hybrid Lighthill / Ffowcs Williams–Hawkings (FW-H) acoustic analogy source surface.
    ///
    /// Agreement between two acoustic propagators on the same FW-H surface NEVER
    /// validates the underlying CFD turbulence/source model.
    LighthillFwhSurface {
        /// Retained CFD source-surface identifier.
        surface_id: String,
        /// Surface panel quadrature rule label (e.g. `"triangle-gauss-4x4"`).
        quadrature_rule: String,
        /// Acoustic propagation kernel name (e.g. `"farassat-1a-subsonic"`).
        propagation_model: String,
        /// Declared unresolved turbulence/source-model discrepancy note.
        source_model_discrepancy_note: String,
        /// Analysis frequency [Hz] (`> 0`).
        freq_hz: f64,
    },
}

/// Identity-preserving NVH acoustic source record retaining clock/phase
/// provenance and explicit propagator-vs-source honesty flags.
#[derive(Debug, Clone, PartialEq)]
pub struct NvhSourceRecord {
    /// Stable caller-assigned source identifier.
    pub source_id: String,
    /// Physical source mechanism and parameters.
    pub mechanism: NvhSourceMechanism,
    /// Declared phasor convention.
    pub convention: PhasorConvention,
    /// Reference phase at clock `t = 0` [rad].
    pub clock_phase_rad: f64,
    /// Resolved excitation frequency [Hz].
    pub excitation_freq_hz: f64,
    /// Explicitly `false`: propagator agreement never validates the source model.
    pub source_validated_by_propagator_agreement: bool,
    /// Content-addressed BLAKE3 provenance digest.
    pub provenance_digest: ContentHash,
}

impl NvhSourceRecord {
    /// Construct and validate an identity-preserving NVH source record.
    pub fn new(
        source_id: impl Into<String>,
        mechanism: NvhSourceMechanism,
        convention: PhasorConvention,
        clock_phase_rad: f64,
    ) -> Result<Self, AcousticError> {
        let source_id = source_id.into();
        if source_id.trim().is_empty() {
            return Err(AcousticError::InvalidInput(
                "NVH source requires non-empty source_id",
            ));
        }
        if !clock_phase_rad.is_finite() {
            return Err(AcousticError::NonFinite("clock_phase_rad"));
        }
        let excitation_freq_hz = match &mechanism {
            NvhSourceMechanism::RotatingEmOrder {
                shaft_rpm, order, ..
            } => {
                if !shaft_rpm.is_finite()
                    || *shaft_rpm <= 0.0
                    || !order.is_finite()
                    || *order <= 0.0
                {
                    return Err(AcousticError::InvalidInput(
                        "RotatingEmOrder requires positive shaft_rpm and order",
                    ));
                }
                (*shaft_rpm / 60.0) * *order
            }
            NvhSourceMechanism::GearBearingOrder {
                shaft_rpm,
                mesh_order,
                harmonic,
            } => {
                if !shaft_rpm.is_finite()
                    || *shaft_rpm <= 0.0
                    || !mesh_order.is_finite()
                    || *mesh_order <= 0.0
                    || *harmonic == 0
                {
                    return Err(AcousticError::InvalidInput(
                        "GearBearingOrder requires positive rpm, mesh_order, and harmonic >= 1",
                    ));
                }
                (*shaft_rpm / 60.0) * *mesh_order * f64::from(*harmonic)
            }
            NvhSourceMechanism::RotorImbalance {
                shaft_rpm,
                unbalance_kg_m,
            } => {
                if !shaft_rpm.is_finite()
                    || *shaft_rpm <= 0.0
                    || !unbalance_kg_m.is_finite()
                    || *unbalance_kg_m <= 0.0
                {
                    return Err(AcousticError::InvalidInput(
                        "RotorImbalance requires positive shaft_rpm and unbalance",
                    ));
                }
                *shaft_rpm / 60.0
            }
            NvhSourceMechanism::CombustionHarmonic {
                engine_rpm,
                firing_order,
            } => {
                if !engine_rpm.is_finite()
                    || *engine_rpm <= 0.0
                    || !firing_order.is_finite()
                    || *firing_order <= 0.0
                {
                    return Err(AcousticError::InvalidInput(
                        "CombustionHarmonic requires positive engine_rpm and firing_order",
                    ));
                }
                (*engine_rpm / 60.0) * *firing_order
            }
            NvhSourceMechanism::ValveFlowSource {
                freq_hz,
                volume_velocity,
            } => {
                if !freq_hz.is_finite()
                    || *freq_hz <= 0.0
                    || !volume_velocity.re.is_finite()
                    || !volume_velocity.im.is_finite()
                {
                    return Err(AcousticError::InvalidInput(
                        "ValveFlowSource requires positive freq_hz and finite volume_velocity",
                    ));
                }
                *freq_hz
            }
            NvhSourceMechanism::LighthillFwhSurface {
                surface_id,
                quadrature_rule,
                propagation_model,
                source_model_discrepancy_note,
                freq_hz,
            } => {
                if surface_id.trim().is_empty()
                    || quadrature_rule.trim().is_empty()
                    || propagation_model.trim().is_empty()
                    || source_model_discrepancy_note.trim().is_empty()
                    || !freq_hz.is_finite()
                    || *freq_hz <= 0.0
                {
                    return Err(AcousticError::InvalidInput(
                        "LighthillFwhSurface requires complete non-empty provenance metadata and positive freq_hz",
                    ));
                }
                *freq_hz
            }
        };

        let mut payload = Vec::with_capacity(64 + source_id.len());
        payload.extend_from_slice(b"NVH_SRC");
        payload.extend_from_slice(source_id.as_bytes());
        payload.extend_from_slice(&excitation_freq_hz.to_bits().to_le_bytes());
        payload.extend_from_slice(&clock_phase_rad.to_bits().to_le_bytes());
        let provenance_digest = hash_domain(ACOUSTICS_RECEIPT_DOMAIN, &payload);

        Ok(Self {
            source_id,
            mechanism,
            convention,
            clock_phase_rad,
            excitation_freq_hz,
            source_validated_by_propagator_agreement: false,
            provenance_digest,
        })
    }
}
