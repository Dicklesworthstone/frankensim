//! Level 1 of the acoustics formulation ladder: lumped acoustic impedances and
//! 1-D characteristic duct networks (mufflers, silencers, engine manifolds, HVAC).

use fs_blake3::{ContentHash, hash_domain};
use fs_evidence::Color;
use fs_exec::CancelGate;
use fs_la::eigen_complex::lu_complex;
use fs_math::c64::C64;

use crate::qoi::{ComplexAcousticPower, PhasorConvention, sesquilinear_power};
use crate::{
    ACOUSTICS_RECEIPT_DOMAIN, AcousticError, AcousticMedium, MAX_DUCT_NODES, c_cos, c_i, c_sin,
    det_log10,
};

/// One acoustic two-port branch connecting `node_a` and `node_b`, or a shunt
/// impedance attached at `node_a` (to acoustic ground).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum DuctElement {
    /// Uniform straight 1-D duct with exact distributed wave propagation.
    StraightDuct {
        /// First terminal node index.
        node_a: usize,
        /// Second terminal node index.
        node_b: usize,
        /// Duct length `L` [m] (`> 0`).
        length_m: f64,
        /// Cross-sectional area `S` [m^2] (`> 0`).
        area_m2: f64,
        /// Spatial plane-wave attenuation constant `alpha` [Np/m] (`>= 0`).
        attenuation_np_m: f64,
    },
    /// Lumped series acoustic impedance (orifice, perforate, short neck) between
    /// `node_a` and `node_b`: `Z = R + s_t * M_a + 1 / (s_t * C_a)`.
    SeriesImpedance {
        /// First terminal node index.
        node_a: usize,
        /// Second terminal node index.
        node_b: usize,
        /// Acoustic resistance `R >= 0` [Pa·s/m^3].
        resistance: f64,
        /// Acoustic inertance `M_a >= 0` [kg/m^4].
        inertance: f64,
        /// Optional acoustic compliance `C_a > 0` [m^3/Pa].
        compliance: Option<f64>,
    },
    /// Side-branch Helmholtz resonator attached at `node`: neck inertance
    /// `M = rho * L_eff / S_n`, cavity compliance `C = V / (rho * c^2)`, and
    /// passive neck resistance `R >= 0`.
    SideBranchHelmholtz {
        /// Attachment node index.
        node: usize,
        /// Neck cross-sectional area `S_n` [m^2] (`> 0`).
        neck_area_m2: f64,
        /// Effective neck length `L_eff` (including end corrections) [m] (`> 0`).
        neck_eff_length_m: f64,
        /// Cavity volume `V` [m^3] (`> 0`).
        cavity_volume_m3: f64,
        /// Neck acoustic resistance `R >= 0` [Pa·s/m^3].
        neck_resistance: f64,
    },
    /// Shunt acoustic termination impedance `Z` at `node` (e.g. anechoic `rho c / S`,
    /// radiation impedance, or porous liner), with `Re(Z) >= 0` passive.
    ShuntImpedance {
        /// Attachment node index.
        node: usize,
        /// Complex acoustic impedance `Z = p / U` [Pa·s/m^3] (`Re(Z) >= 0`).
        impedance: C64,
    },
}

/// Prescribed nodal volume-velocity injection `U_src` [m^3/s] at `node`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VolumeVelocitySource {
    /// Target node index.
    pub node: usize,
    /// Complex volume velocity phasor [m^3/s] entering the network.
    pub volume_velocity: C64,
}

/// Solved 1-D duct network frequency-domain response.
#[derive(Debug, Clone, PartialEq)]
pub struct DuctNetworkReport {
    /// Analysis frequency [Hz].
    pub freq_hz: f64,
    /// Declared phasor convention.
    pub convention: PhasorConvention,
    /// Complex acoustic pressure phasors at each declared user node [Pa].
    pub nodal_pressures: Vec<C64>,
    /// Total active power injected by all nodal volume-velocity sources [W].
    pub injected_power_w: f64,
    /// Total active power dissipated/radiated across all passive shunts & series resistances [W].
    pub dissipated_shunt_and_series_power_w: f64,
    /// Honest authority color (`Color::Estimated`).
    pub color: Color,
    /// Content-addressed BLAKE3 receipt digest.
    pub receipt_digest: ContentHash,
}

/// Complete 1-D duct network specification.
#[derive(Debug, Clone)]
pub struct DuctNetwork {
    /// Number of user-visible nodes (`1..=MAX_DUCT_NODES`).
    pub num_nodes: usize,
    /// Acoustic elements (ducts, resonators, orifices, terminations).
    pub elements: Vec<DuctElement>,
    /// Nodal volume-velocity injections.
    pub sources: Vec<VolumeVelocitySource>,
}

impl DuctNetwork {
    /// Assemble and solve the nodal admittance system `Y * p = q_src` at `freq_hz`.
    ///
    /// Straight ducts near half-wavelength resonances (`|sin(k L)| < 0.25`) are
    /// automatically subdivided internally so no admittance pole ever occurs.
    pub fn solve(
        &self,
        medium: AcousticMedium,
        freq_hz: f64,
        convention: PhasorConvention,
        gate: &CancelGate,
    ) -> Result<DuctNetworkReport, AcousticError> {
        if gate.is_requested() {
            return Err(AcousticError::Cancelled);
        }
        if self.num_nodes == 0 || self.num_nodes > MAX_DUCT_NODES {
            return Err(AcousticError::BudgetExceeded(
                "duct network node count must be in 1..=MAX_DUCT_NODES",
            ));
        }
        let (omega, k_real) = medium.omega_and_k(freq_hz)?;
        let s_t = convention.time_derivative_factor(omega);
        let sign_wave = if convention.is_exp_minus_iwt() {
            1.0
        } else {
            -1.0
        };

        // Plan internal midpoint nodes for any straight duct near sin(kL) == 0.
        let mut expanded_ducts: Vec<(usize, usize, f64, f64, f64)> = Vec::new();
        let mut total_nodes = self.num_nodes;
        for &el in &self.elements {
            match el {
                DuctElement::StraightDuct {
                    node_a,
                    node_b,
                    length_m,
                    area_m2,
                    attenuation_np_m,
                } => {
                    if node_a >= self.num_nodes || node_b >= self.num_nodes || node_a == node_b {
                        return Err(AcousticError::InvalidInput("invalid duct terminal nodes"));
                    }
                    if !length_m.is_finite()
                        || length_m <= 0.0
                        || !area_m2.is_finite()
                        || area_m2 <= 0.0
                        || !attenuation_np_m.is_finite()
                        || attenuation_np_m < 0.0
                    {
                        return Err(AcousticError::InvalidInput("invalid straight duct parameters"));
                    }
                    // Ensure each sub-segment satisfies k*L_sub <= 0.45*pi (bounded away from pi).
                    let kl = k_real * length_m;
                    let n_sub = if kl > 0.45 * core::f64::consts::PI {
                        ((kl / (0.45 * core::f64::consts::PI)).ceil() as usize).max(2)
                    } else {
                        1
                    };
                    if total_nodes + (n_sub - 1) > MAX_DUCT_NODES {
                        return Err(AcousticError::BudgetExceeded(
                            "subdivided duct network exceeds MAX_DUCT_NODES",
                        ));
                    }
                    let sub_len = length_m / (n_sub as f64);
                    let mut prev = node_a;
                    for sub in 0..n_sub {
                        let next = if sub + 1 == n_sub {
                            node_b
                        } else {
                            let id = total_nodes;
                            total_nodes += 1;
                            id
                        };
                        expanded_ducts.push((prev, next, sub_len, area_m2, attenuation_np_m));
                        prev = next;
                    }
                }
                DuctElement::SeriesImpedance {
                    node_a,
                    node_b,
                    resistance,
                    inertance,
                    compliance,
                } => {
                    if node_a >= self.num_nodes || node_b >= self.num_nodes || node_a == node_b {
                        return Err(AcousticError::InvalidInput(
                            "invalid series impedance nodes",
                        ));
                    }
                    if !resistance.is_finite()
                        || resistance < 0.0
                        || !inertance.is_finite()
                        || inertance < 0.0
                    {
                        return Err(AcousticError::StabilityRefusal(
                            "series acoustic impedance must be passive (R >= 0, M >= 0)",
                        ));
                    }
                    if let Some(c) = compliance
                        && (!c.is_finite() || c <= 0.0)
                    {
                        return Err(AcousticError::InvalidInput(
                            "series acoustic compliance must be positive",
                        ));
                    }
                }
                DuctElement::SideBranchHelmholtz {
                    node,
                    neck_area_m2,
                    neck_eff_length_m,
                    cavity_volume_m3,
                    neck_resistance,
                } => {
                    if node >= self.num_nodes {
                        return Err(AcousticError::InvalidInput("invalid Helmholtz node"));
                    }
                    if !neck_area_m2.is_finite()
                        || neck_area_m2 <= 0.0
                        || !neck_eff_length_m.is_finite()
                        || neck_eff_length_m <= 0.0
                        || !cavity_volume_m3.is_finite()
                        || cavity_volume_m3 <= 0.0
                        || !neck_resistance.is_finite()
                        || neck_resistance < 0.0
                    {
                        return Err(AcousticError::InvalidInput(
                            "invalid Helmholtz resonator parameters",
                        ));
                    }
                }
                DuctElement::ShuntImpedance { node, impedance } => {
                    if node >= self.num_nodes {
                        return Err(AcousticError::InvalidInput("invalid shunt node"));
                    }
                    if !impedance.re.is_finite() || !impedance.im.is_finite() {
                        return Err(AcousticError::NonFinite("shunt impedance"));
                    }
                    if impedance.re < 0.0 {
                        return Err(AcousticError::StabilityRefusal(
                            "shunt impedance must be passive (Re(Z) >= 0)",
                        ));
                    }
                    if impedance.norm_sq() <= 1.0e-30 {
                        return Err(AcousticError::InvalidInput(
                            "shunt impedance magnitude must be non-zero",
                        ));
                    }
                }
            }
        }

        let n = total_nodes;
        let mut y_mat = vec![C64::ZERO; n * n];
        let mut rhs = vec![C64::ZERO; n];

        let mut add_y = |r: usize, c: usize, val: C64| {
            y_mat[r * n + c] = y_mat[r * n + c] + val;
        };

        // 1. Assemble distributed straight ducts.
        for &(a, b, len, area, alpha) in &expanded_ducts {
            if gate.is_requested() {
                return Err(AcousticError::Cancelled);
            }
            let y0 = area / medium.specific_impedance();
            // Complex wavenumber: `k + i*alpha` in `e^{-i omega t}`, `k - i*alpha` in `e^{+i omega t}`.
            let k_c = C64::new(k_real, sign_wave * alpha);
            let kl = k_c.scale(len);
            let sin_kl = c_sin(kl);
            let cos_kl = c_cos(kl);
            if sin_kl.norm_sq() <= 1.0e-28 {
                return Err(AcousticError::SingularSystem(
                    "straight duct subdivision hit sin(kL) == 0",
                ));
            }
            // In e^{-i omega t}: Y_aa = +i Y_0 cot(kL), Y_ab = -i Y_0 csc(kL).
            // In e^{+i omega t}: conjugate sign (`-i` / `+i`).
            let i_y0 = c_i().scale(sign_wave * y0);
            let y_diag = i_y0 * (cos_kl * sin_kl.recip());
            let y_off = (i_y0 * sin_kl.recip()).scale(-1.0);
            add_y(a, a, y_diag);
            add_y(b, b, y_diag);
            add_y(a, b, y_off);
            add_y(b, a, y_off);
        }

        // 2. Assemble lumped series impedances, Helmholtz resonators, and shunts.
        for &el in &self.elements {
            match el {
                DuctElement::StraightDuct { .. } => {}
                DuctElement::SeriesImpedance {
                    node_a,
                    node_b,
                    resistance,
                    inertance,
                    compliance,
                } => {
                    let mut z = C64::from_re(resistance) + s_t.scale(inertance);
                    if let Some(c) = compliance {
                        z = z + s_t.scale(c).recip();
                    }
                    if z.norm_sq() <= 1.0e-30 {
                        return Err(AcousticError::SingularSystem(
                            "zero series impedance magnitude",
                        ));
                    }
                    let y = z.recip();
                    add_y(node_a, node_a, y);
                    add_y(node_b, node_b, y);
                    add_y(node_a, node_b, y.scale(-1.0));
                    add_y(node_b, node_a, y.scale(-1.0));
                }
                DuctElement::SideBranchHelmholtz {
                    node,
                    neck_area_m2,
                    neck_eff_length_m,
                    cavity_volume_m3,
                    neck_resistance,
                } => {
                    let m_neck = medium.density_kg_m3 * neck_eff_length_m / neck_area_m2;
                    let c_cav = cavity_volume_m3
                        / (medium.density_kg_m3 * medium.sound_speed_m_s * medium.sound_speed_m_s);
                    let z = C64::from_re(neck_resistance)
                        + s_t.scale(m_neck)
                        + s_t.scale(c_cav).recip();
                    if z.norm_sq() <= 1.0e-30 {
                        return Err(AcousticError::SingularSystem(
                            "lossless Helmholtz resonator exact short-circuit resonance",
                        ));
                    }
                    add_y(node, node, z.recip());
                }
                DuctElement::ShuntImpedance { node, impedance } => {
                    add_y(node, node, impedance.recip());
                }
            }
        }

        // 3. Assemble nodal volume-velocity sources.
        for src in &self.sources {
            if src.node >= self.num_nodes {
                return Err(AcousticError::InvalidInput("source node out of bounds"));
            }
            if !src.volume_velocity.re.is_finite() || !src.volume_velocity.im.is_finite() {
                return Err(AcousticError::NonFinite("source volume velocity"));
            }
            rhs[src.node] = rhs[src.node] + src.volume_velocity;
        }

        if gate.is_requested() {
            return Err(AcousticError::Cancelled);
        }
        let lu = lu_complex(&y_mat, n)
            .map_err(|_| AcousticError::SingularSystem("duct network admittance is singular"))?;
        let mut p_all = rhs.clone();
        lu.solve(&mut p_all);
        for &p in &p_all {
            if !p.re.is_finite() || !p.im.is_finite() {
                return Err(AcousticError::NonFinite("solved duct nodal pressure"));
            }
        }

        let nodal_pressures = p_all[..self.num_nodes].to_vec();
        let injected = sesquilinear_power(&p_all, &rhs, convention)?.active_w;

        // Compute passive dissipated/radiated power in all shunts, Helmholtz necks, and series elements.
        let pf = convention.power_factor();
        let mut diss = 0.0_f64;
        for &el in &self.elements {
            match el {
                DuctElement::StraightDuct { .. } => {}
                DuctElement::SeriesImpedance {
                    node_a,
                    node_b,
                    resistance,
                    inertance,
                    compliance,
                } => {
                    let mut z = C64::from_re(resistance) + s_t.scale(inertance);
                    if let Some(c) = compliance {
                        z = z + s_t.scale(c).recip();
                    }
                    let dp = nodal_pressures[node_a] - nodal_pressures[node_b];
                    let u = dp * z.recip();
                    diss += pf * (dp * u.conj()).re;
                }
                DuctElement::SideBranchHelmholtz {
                    node,
                    neck_area_m2,
                    neck_eff_length_m,
                    cavity_volume_m3,
                    neck_resistance,
                } => {
                    let m_neck = medium.density_kg_m3 * neck_eff_length_m / neck_area_m2;
                    let c_cav = cavity_volume_m3
                        / (medium.density_kg_m3 * medium.sound_speed_m_s * medium.sound_speed_m_s);
                    let z = C64::from_re(neck_resistance)
                        + s_t.scale(m_neck)
                        + s_t.scale(c_cav).recip();
                    let p = nodal_pressures[node];
                    let u = p * z.recip();
                    diss += pf * (p * u.conj()).re;
                }
                DuctElement::ShuntImpedance { node, impedance } => {
                    let p = nodal_pressures[node];
                    let u = p * impedance.recip();
                    diss += pf * (p * u.conj()).re;
                }
            }
        }

        let mut payload = Vec::with_capacity(64 + nodal_pressures.len() * 16);
        payload.extend_from_slice(b"DUCT_NET");
        payload.extend_from_slice(&freq_hz.to_bits().to_le_bytes());
        payload.extend_from_slice(&(self.num_nodes as u64).to_le_bytes());
        for &p in &nodal_pressures {
            payload.extend_from_slice(&p.re.to_bits().to_le_bytes());
            payload.extend_from_slice(&p.im.to_bits().to_le_bytes());
        }
        let receipt_digest = hash_domain(ACOUSTICS_RECEIPT_DOMAIN, &payload);

        Ok(DuctNetworkReport {
            freq_hz,
            convention,
            nodal_pressures,
            injected_power_w: injected,
            dissipated_shunt_and_series_power_w: diss,
            color: Color::Estimated {
                estimator: "fs-acoustics:duct-network:v1".into(),
                dispersion: 0.0,
            },
            receipt_digest,
        })
    }
}

/// Evaluate exact two-port Transmission Loss `TL = 10 log10(W_inc / W_trans)` [dB]
/// between `inlet_node` (area `inlet_area_m2`) and `outlet_node` (area `outlet_area_m2`)
/// using matched anechoic source/load terminations.
pub fn compute_two_port_transmission_loss_db(
    base_elements: &[DuctElement],
    num_nodes: usize,
    inlet_node: usize,
    inlet_area_m2: f64,
    outlet_node: usize,
    outlet_area_m2: f64,
    medium: AcousticMedium,
    freq_hz: f64,
    convention: PhasorConvention,
    gate: &CancelGate,
) -> Result<(f64, ComplexAcousticPower, DuctNetworkReport), AcousticError> {
    let z_in = medium.duct_impedance(inlet_area_m2)?;
    let z_out = medium.duct_impedance(outlet_area_m2)?;
    let p_inc = C64::ONE;
    let q_norton = p_inc.scale(2.0 / z_in);

    let mut elements = base_elements.to_vec();
    elements.push(DuctElement::ShuntImpedance {
        node: inlet_node,
        impedance: C64::from_re(z_in),
    });
    elements.push(DuctElement::ShuntImpedance {
        node: outlet_node,
        impedance: C64::from_re(z_out),
    });

    let net = DuctNetwork {
        num_nodes,
        elements,
        sources: vec![VolumeVelocitySource {
            node: inlet_node,
            volume_velocity: q_norton,
        }],
    };
    let report = net.solve(medium, freq_hz, convention, gate)?;
    let p_out = report.nodal_pressures[outlet_node];
    let u_out = p_out.scale(1.0 / z_out);
    let trans_power = sesquilinear_power(&[p_out], &[u_out], convention)?;
    let w_inc = convention.power_factor() * p_inc.norm_sq() / z_in;
    if trans_power.active_w <= 0.0 {
        return Err(AcousticError::SingularSystem(
            "zero transmitted acoustic power",
        ));
    }
    let tl_db = 10.0 * det_log10(w_inc / trans_power.active_w);
    Ok((tl_db, trans_power, report))
}

/// Closed-form plane-wave reflection coefficient `R = (Z_L - Z_0) / (Z_L + Z_0)`
/// and power absorption coefficient `alpha = 1 - |R|^2`.
pub fn plane_wave_reflection(
    z_load_specific: C64,
    medium: AcousticMedium,
) -> Result<(C64, f64), AcousticError> {
    if !z_load_specific.re.is_finite() || !z_load_specific.im.is_finite() {
        return Err(AcousticError::NonFinite("load specific impedance"));
    }
    if z_load_specific.re < 0.0 {
        return Err(AcousticError::StabilityRefusal(
            "load specific impedance must be passive (Re(Z) >= 0)",
        ));
    }
    let z0 = C64::from_re(medium.specific_impedance());
    let num = z_load_specific - z0;
    let den = z_load_specific + z0;
    let r = num * den.recip();
    let absorption = (1.0 - r.norm_sq()).clamp(0.0, 1.0);
    Ok((r, absorption))
}
