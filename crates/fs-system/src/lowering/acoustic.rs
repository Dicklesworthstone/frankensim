//! Built-in `AcousticAssembly` family lowering constructors (string, plate,
//! duct, and cavity families).

#![deny(unsafe_code)]

use super::*;

use fs_ports::component::Component;

// ============================================================================
// AcousticAssembly Family Constructors (Do 5)
// ============================================================================

fn acoustic_param(
    member: &AcousticMemberSpec,
    name: &str,
    recorder: &mut ProvenanceRecorder,
) -> Result<f64, LoweringError> {
    let scope = format!("acoustic:{}", member.name);
    let &(value, dims) = member
        .parameters
        .get(name)
        .ok_or_else(|| LoweringError::Invalid {
            item: scope.clone(),
            detail: format!(
                "acoustic member '{}' (family '{}') requires parameter '{name}'",
                member.name, member.family
            ),
        })?;
    recorder.record_declared_field(name, value, dims, &scope, name);
    Ok(value)
}

fn acoustic_optional_unit_fraction(
    member: &AcousticMemberSpec,
    name: &str,
    default: f64,
    scope: &str,
    recorder: &mut ProvenanceRecorder,
) -> Result<f64, LoweringError> {
    match member.parameters.get(name) {
        Some(&(val, dims)) => {
            if dims != Dims([0, 0, 0, 0, 0, 0])
                || !(val.is_finite() && val > 0.0 && val < 1.0)
            {
                return Err(LoweringError::Invalid {
                    item: scope.to_owned(),
                    detail: format!("{name} must be dimensionless and lie strictly in (0, 1), got {val}"),
                });
            }
            recorder.record_declared_field(name, val, dims, scope, name);
            Ok(val)
        }
        None => Ok(default),
    }
}

fn acoustic_optional_nonnegative(
    member: &AcousticMemberSpec,
    name: &str,
    scope: &str,
    recorder: &mut ProvenanceRecorder,
) -> Result<Option<f64>, LoweringError> {
    match member.parameters.get(name) {
        Some(&(val, dims)) => {
            if !(val.is_finite() && val >= 0.0) {
                return Err(LoweringError::Invalid {
                    item: scope.to_owned(),
                    detail: format!("{name} must be non-negative finite, got {val}"),
                });
            }
            recorder.record_declared_field(name, val, dims, scope, name);
            Ok(Some(val))
        }
        None => Ok(None),
    }
}

fn acoustic_optional_binary_flag(
    member: &AcousticMemberSpec,
    name: &str,
    default: bool,
    scope: &str,
    recorder: &mut ProvenanceRecorder,
) -> Result<bool, LoweringError> {
    match member.parameters.get(name) {
        Some(&(val, dims)) if val == 0.0 || val == 1.0 => {
            recorder.record_declared_field(name, val, dims, scope, name);
            Ok(val == 1.0)
        }
        Some(&(val, _)) => Err(LoweringError::Invalid {
            item: scope.to_owned(),
            detail: format!("{name} must be 0 or 1, got {val}"),
        }),
        None => Ok(default),
    }
}

fn acoustic_mode_count(
    member: &AcousticMemberSpec,
    scope: &str,
    recorder: &mut ProvenanceRecorder,
) -> Result<Option<usize>, LoweringError> {
    let Some(&(count_f, dims)) = member.parameters.get("mode_count") else {
        return Ok(None);
    };
    if !(count_f.is_finite()
        && count_f >= 1.0
        && count_f <= 512.0
        && (count_f - count_f.round()).abs() <= 1.0e-12)
    {
        return Err(LoweringError::Invalid {
            item: scope.to_owned(),
            detail: format!("mode_count must be an integer in 1..=512, got {count_f}"),
        });
    }
    recorder.record_declared_field("mode_count", count_f, dims, scope, "mode_count");
    Ok(Some(count_f.round() as usize))
}

// Initial conditions are dimensioned, signed physical coordinates, not work
// injected on the first step. The kernel ledger starts from this stored state.
fn acoustic_optional_initial_value(
    member: &AcousticMemberSpec,
    name: &str,
    expected_dims: Dims,
    recorder: &mut ProvenanceRecorder,
) -> Result<Option<f64>, LoweringError> {
    let Some(&(value, dims)) = member.parameters.get(name) else {
        return Ok(None);
    };
    let scope = format!("acoustic:{}", member.name);
    if dims != expected_dims || !value.is_finite() {
        return Err(LoweringError::Invalid {
            item: scope,
            detail: format!("{name} requires finite SI value with dimensions {expected_dims:?}"),
        });
    }
    recorder.record_declared_field(name, value, dims, &scope, name);
    Ok(Some(value))
}

// Fourier sine coefficient of a triangular pinned-string displacement.
// Folding about the midpoint avoids cancellation in sin(n*pi*p) near p = 1,
// and sin(angle)/angle keeps the endpoint limit finite for very small p.
fn triangular_pluck_mode(height_m: f64, fraction: f64, mode: usize) -> f64 {
    if height_m == 0.0 {
        return 0.0;
    }
    let nf = mode as f64;
    let x = fraction.min(1.0 - fraction);
    let angle = PI * nf * x;
    let shape = (2.0 / (PI * nf)) * (angle.sin() / angle) / (1.0 - x);
    let sign = if fraction > 0.5 && mode % 2 == 0 {
        -1.0
    } else {
        1.0
    };
    height_m * (sign * shape)
}

fn acoustic_initial_energy(energy_j: f64, scope: &str) -> Result<(), LoweringError> {
    if !(energy_j.is_finite() && energy_j >= 0.0) {
        return Err(LoweringError::Invalid {
            item: scope.to_owned(),
            detail: "initial acoustic state must have finite non-negative stored energy".to_owned(),
        });
    }
    Ok(())
}

pub(super) fn lower_acoustic_string_family(
    ctx: &AcousticFamilyContext<'_>,
    graph: &mut LoweringGraph,
) -> Result<LoweredAcousticMemberOutput, LoweringError> {
    let scope = format!("acoustic:{}", ctx.member.name);
    let mut recorder = ProvenanceRecorder::default();
    let length_m = acoustic_param(ctx.member, "length_m", &mut recorder)?;
    let tension_n = acoustic_param(ctx.member, "tension_n", &mut recorder)?;
    let linear_density = acoustic_param(ctx.member, "linear_density_kg_m", &mut recorder)?;
    let damping = acoustic_param(ctx.member, "modal_damping_n_s_m", &mut recorder)?;
    let pluck_fraction =
        acoustic_optional_unit_fraction(ctx.member, "pluck_fraction", 0.5, &scope, &mut recorder)?;
    let pluck_height = acoustic_optional_initial_value(
        ctx.member,
        "pluck_displacement_m",
        LENGTH_DIMS,
        &mut recorder,
    )?;
    // An outgoing bridge is initialized against its resting support below.
    // Incoming attachments would need this member's initial attachment
    // coordinate too; do not silently give those springs a false preload.
    if pluck_height.is_some_and(|height| height != 0.0)
        && ctx.spec.members.iter().any(|other| {
            other.coupled_to.as_deref() == Some(ctx.member.name.as_str())
        })
    {
        return Err(LoweringError::Invalid {
            item: scope,
            detail: "a nonzero plucked string cannot be another member's coupled_to target; initial attachment-coordinate transfer is not yet supported".to_owned(),
        });
    }

    // Multi-mode SoA ModalBank fusion when `mode_count >= 2` is declared on a
    // string member, supporting both uncoupled (1-port) and bridge-coupled
    // (2-port) strings (bead frankensim-rc-1109-root-3gc12.15.8).
    if let Some(mode_count) = acoustic_mode_count(ctx.member, &scope, &mut recorder)?
        && mode_count >= 2
    {
        let is_coupled = ctx.member.coupled_to.is_some();
        let bridge_fraction = if is_coupled {
            Some(acoustic_optional_unit_fraction(
                ctx.member,
                "bridge_fraction",
                0.1,
                &scope,
                &mut recorder,
            )?)
        } else {
            None
        };
        let bending_stiffness = acoustic_optional_nonnegative(
            ctx.member,
            "bending_stiffness_n_m2",
            &scope,
            &mut recorder,
        )?;
        let declared_b = acoustic_optional_nonnegative(
            ctx.member,
            "inharmonicity_b",
            &scope,
            &mut recorder,
        )?;
        if bending_stiffness.is_some() && declared_b.is_some() {
            return Err(LoweringError::Invalid {
                item: scope,
                detail: "cannot specify both 'bending_stiffness_n_m2' and 'inharmonicity_b'"
                    .to_owned(),
            });
        }
        let stiffness_damping_s = acoustic_optional_nonnegative(
            ctx.member,
            "stiffness_damping_s",
            &scope,
            &mut recorder,
        )?;
        let modal_damping_ratio = acoustic_optional_nonnegative(
            ctx.member,
            "modal_damping_ratio",
            &scope,
            &mut recorder,
        )?;
        if modal_damping_ratio.is_some() && (stiffness_damping_s.is_some() || damping > 0.0) {
            return Err(LoweringError::Invalid {
                item: scope,
                detail: "modal_damping_ratio is mutually exclusive with stiffness_damping_s and nonzero modal_damping_n_s_m".to_owned(),
            });
        }
        if !(length_m.is_finite() && length_m > 0.0) {
            return Err(LoweringError::Invalid {
                item: scope,
                detail: format!("length_m must be positive finite, got {length_m}"),
            });
        }
        if !(tension_n.is_finite() && tension_n > 0.0) {
            return Err(LoweringError::Invalid {
                item: scope,
                detail: format!("tension_n must be positive finite, got {tension_n}"),
            });
        }
        // Euler-Bernoulli pinned-pinned stiff string dispersion:
        // f_n = n * f_1 * sqrt(1 + B * n^2), with B = pi^2 * EI / (T * L^2).
        let inharmonicity_b = match (bending_stiffness, declared_b) {
            (Some(ei), None) => {
                let b = PI * PI * ei / (tension_n * length_m * length_m);
                if !b.is_finite() {
                    return Err(LoweringError::Invalid {
                        item: scope,
                        detail: format!("derived inharmonicity_b is not finite: {b}"),
                    });
                }
                recorder.record_declared_field(
                    "inharmonicity_b",
                    b,
                    Dims([0, 0, 0, 0, 0, 0]),
                    &scope,
                    "pi^2 * bending_stiffness_n_m2 / (tension_n * length_m^2)",
                );
                Some(b)
            }
            (None, Some(b)) => Some(b),
            (None, None) => None,
            (Some(_), Some(_)) => unreachable!("rejected above"),
        };
        let m_mode = 0.5 * linear_density * length_m;
        let k1 = 0.5 * PI * PI * tension_n / length_m;
        let mut masses = Vec::with_capacity(mode_count);
        let mut stiffnesses = Vec::with_capacity(mode_count);
        let mut dampings = Vec::with_capacity(mode_count);
        let mut participation = Vec::with_capacity(mode_count * if is_coupled { 2 } else { 1 });
        for n in 1..=mode_count {
            let nf = n as f64;
            let n2 = nf * nf;
            let kn = match inharmonicity_b {
                Some(b) => n2 * k1 * (1.0 + b * n2),
                None => n2 * k1,
            };
            let cn = match (modal_damping_ratio, stiffness_damping_s) {
                (Some(zeta), None) => 2.0 * zeta * (m_mode * kn).sqrt(),
                (None, Some(beta)) => damping + beta * kn,
                (None, None) => damping,
                (Some(_), Some(_)) => unreachable!("rejected above"),
            };
            if !(kn.is_finite() && cn.is_finite()) {
                return Err(LoweringError::Invalid {
                    item: scope,
                    detail: format!("string mode {n} stiffness/damping overflowed f64"),
                });
            }
            masses.push(m_mode);
            stiffnesses.push(kn);
            dampings.push(cn);
            participation.push((nf * PI * pluck_fraction).sin());
        }
        if let Some(bf) = bridge_fraction {
            for n in 1..=mode_count {
                let nf = n as f64;
                participation.push((nf * PI * bf).sin());
            }
        }
        let bank = crate::elements::ModalBank::new(
            PortKind::MechanicalForceVelocity,
            masses,
            stiffnesses,
            dampings,
            participation,
        )
        .map_err(|source| LoweringError::Element {
            item: scope.clone(),
            source,
        })?;
        let mut state = bank.zero_state();
        if let Some(height) = pluck_height {
            for (index, q) in state.displacement.iter_mut().enumerate() {
                *q = triangular_pluck_mode(height, pluck_fraction, index + 1);
            }
            let energy_j = bank.stored_energy_j(&state).map_err(|source| LoweringError::Element {
                item: scope.clone(),
                source,
            })?;
            acoustic_initial_energy(energy_j, &scope)?;
        }
        let bridge_displacement = bridge_fraction.map_or(0.0, |fraction| {
            state.displacement.iter().enumerate().map(|(index, &q)| {
                ((index + 1) as f64 * PI * fraction).sin() * q
            }).sum::<f64>()
        });
        let has_heat = bank.has_heat();
        let bank_name = format!("{}.modal_bank", ctx.member.name);
        let bank_node = graph.add_with_tangent_and_residual(&bank_name, None, bank, state)?;
        let bank_p0 = graph.port(bank_node, "p0")?;
        let is_coupled_target = ctx
            .spec
            .members
            .iter()
            .any(|other| other.coupled_to.as_deref() == Some(ctx.member.name.as_str()));
        let mut created_nodes = vec![bank_name];
        if let Some(target_name) = &ctx.member.coupled_to {
            let target_port =
                ctx.member_ports
                    .get(target_name)
                    .copied()
                    .ok_or_else(|| LoweringError::Invalid {
                        item: scope.clone(),
                        detail: format!(
                            "coupled acoustic member '{target_name}' has not been lowered yet"
                        ),
                    })?;
            let k_bridge = match ctx.member.parameters.get("bridge_stiffness_n_m") {
                Some(&(val, dims)) => {
                    if !(val.is_finite() && val > 0.0) {
                        return Err(LoweringError::Invalid {
                            item: scope,
                            detail: format!(
                                "bridge_stiffness_n_m must be positive finite, got {val}"
                            ),
                        });
                    }
                    recorder.record_declared_field(
                        "bridge_stiffness_n_m",
                        val,
                        dims,
                        &scope,
                        "bridge_stiffness_n_m",
                    );
                    val
                }
                None => k1,
            };
            acoustic_initial_energy(
                0.5 * k_bridge * bridge_displacement * bridge_displacement,
                &scope,
            )?;
            let bridge_extension = if bridge_displacement == 0.0 {
                0.0
            } else {
                -bridge_displacement
            };
            let bank_p1 = graph.port(bank_node, "p1")?;
            let b_name = format!("{}.bridge_spring", ctx.member.name);
            let b_node = graph.add_with_tangent_and_residual(
                &b_name,
                None,
                Spring::new(k_bridge, 0.0).map_err(|source| LoweringError::Element {
                    item: scope.clone(),
                    source,
                })?,
                bridge_extension,
            )?;
            let (ba, bb) = (graph.port(b_node, "a")?, graph.port(b_node, "b")?);
            graph.attach_common_flow(bank_p1, ba, 1.0);
            graph.attach_common_flow(target_port, bb, 1.0);
            created_nodes.push(b_name);
        }
        if !is_coupled_target {
            graph.bind_zero_boundary_if_unconnected(bank_p0);
        }
        if has_heat {
            let b_heat = graph.port(bank_node, "heat")?;
            graph.add_heat_route(
                b_heat,
                Vec::new(),
                Some(ambient_heat_sink(&scope, ctx.spec.ambient_temperature_k)?),
                RouteTemperature::Fixed(ctx.spec.ambient_temperature_k),
            );
        }
        let (property_receipts, parameter_sources) = recorder.finish();
        return Ok(LoweredAcousticMemberOutput {
            created_nodes,
            exposed_port: Some(bank_p0),
            property_receipts,
            parameter_sources,
        });
    }

    // Fundamental pinned-string modal mass (0.5 * mu * L) and stiffness (pi^2 * T / (2 * L)).
    let m_eff = 0.5 * linear_density * length_m;
    let k_eff = 0.5 * PI * PI * tension_n / length_m;
    recorder.record_declared_field(
        "modal_mass",
        m_eff,
        MASS_DIMS,
        &scope,
        "0.5 * linear_density_kg_m * length_m",
    );
    recorder.record_declared_field(
        "modal_stiffness",
        k_eff,
        STIFFNESS_DIMS,
        &scope,
        "0.5 * pi^2 * tension_n / length_m",
    );

    let initial_q = pluck_height
        .map(|height| triangular_pluck_mode(height, pluck_fraction, 1))
        .unwrap_or(0.0);
    acoustic_initial_energy(0.5 * k_eff * initial_q * initial_q, &scope)?;
    // Spring extension is x_b - x_a; its a end is attached to the string mass.
    let initial_extension = if initial_q == 0.0 { 0.0 } else { -initial_q };
    let m_name = format!("{}.mass", ctx.member.name);
    let s_name = format!("{}.spring", ctx.member.name);
    let d_name = format!("{}.damper", ctx.member.name);
    let m_node = graph.add_with_tangent_and_residual(
        &m_name,
        None,
        Mass::new(m_eff).map_err(|source| LoweringError::Element {
            item: scope.clone(),
            source,
        })?,
        Motion {
            position_m: initial_q,
            velocity_m_s: 0.0,
        },
    )?;
    let s_node = graph.add_with_tangent_and_residual(
        &s_name,
        None,
        Spring::new(k_eff, 0.0).map_err(|source| LoweringError::Element {
            item: scope.clone(),
            source,
        })?,
        initial_extension,
    )?;
    let d_node = graph.add_with_tangent_and_residual(
        &d_name,
        None,
        Damper::new(damping).map_err(|source| LoweringError::Element {
            item: scope.clone(),
            source,
        })?,
        (),
    )?;

    let m_p = graph.port(m_node, "p")?;
    let (sa, sb) = (graph.port(s_node, "a")?, graph.port(s_node, "b")?);
    let (da, db, d_heat) = (
        graph.port(d_node, "a")?,
        graph.port(d_node, "b")?,
        graph.port(d_node, "heat")?,
    );
    graph.attach_common_flow(m_p, sa, 1.0);
    graph.attach_common_flow(m_p, da, 1.0);
    if let Some(target_name) = &ctx.member.coupled_to {
        let target_port =
            ctx.member_ports
                .get(target_name)
                .copied()
                .ok_or_else(|| LoweringError::Invalid {
                    item: scope.clone(),
                    detail: format!(
                        "coupled acoustic member '{target_name}' has not been lowered yet"
                    ),
                })?;
        graph.attach_common_flow(target_port, sb, 1.0);
        graph.attach_common_flow(target_port, db, 1.0);
    } else {
        graph.bind_zero_boundary(sb);
        graph.bind_zero_boundary(db);
    }
    graph.add_heat_route(
        d_heat,
        Vec::new(),
        Some(ambient_heat_sink(&scope, ctx.spec.ambient_temperature_k)?),
        RouteTemperature::Fixed(ctx.spec.ambient_temperature_k),
    );

    let (property_receipts, parameter_sources) = recorder.finish();
    Ok(LoweredAcousticMemberOutput {
        created_nodes: vec![m_name, s_name, d_name],
        exposed_port: Some(m_p),
        property_receipts,
        parameter_sources,
    })
}

#[allow(clippy::too_many_lines)]
fn enumerate_kirchhoff_plate_modes(
    mode_count: usize,
    aspect: f64,
    dy_over_dx: f64,
    h_over_dx: f64,
) -> Vec<(f64, usize, usize)> {
    let aspect2 = aspect * aspect;
    if (dy_over_dx - 1.0).abs() == 0.0 && (h_over_dx - 1.0).abs() == 0.0 {
        let norm = 1.0 + aspect2;
        let n_f = mode_count as f64;
        let mut lo = 0.0_f64;
        let mut hi = (n_f * n_f + aspect2).min(1.0 + aspect2 * n_f * n_f);
        let count_le = |r: f64| -> usize {
            let mut total = 0_usize;
            let p_max = (r - aspect2).max(0.0).sqrt().floor() as usize;
            for p in 1..=p_max.max(1) {
                let pf = p as f64;
                let rem = r - pf * pf;
                if rem < aspect2 {
                    break;
                }
                let q_max = (rem / aspect2).sqrt().floor() as usize;
                total = total.saturating_add(q_max);
                if total >= mode_count {
                    return total;
                }
            }
            total
        };
        for _ in 0..48 {
            let mid = 0.5 * (lo + hi);
            if count_le(mid) >= mode_count {
                hi = mid;
            } else {
                lo = mid;
            }
        }
        let cut = hi * (1.0 + 1.0e-9) + 1.0e-9;
        let p_max = (cut - aspect2).max(0.0).sqrt().floor() as usize;
        let mut pairs = Vec::with_capacity(mode_count.saturating_mul(2));
        for p in 1..=p_max.max(1) {
            let pf = p as f64;
            let rem = cut - pf * pf;
            if rem < aspect2 {
                break;
            }
            let q_max = (rem / aspect2).sqrt().floor() as usize;
            for q in 1..=q_max {
                let qf = q as f64;
                pairs.push(((pf * pf + aspect2 * qf * qf) / norm, p, q));
            }
        }
        pairs.sort_by(|a, b| {
            a.0.total_cmp(&b.0)
                .then_with(|| a.1.cmp(&b.1))
                .then_with(|| a.2.cmp(&b.2))
        });
        pairs.truncate(mode_count);
        return pairs;
    }

    let aspect4 = aspect2 * aspect2;
    let c2 = dy_over_dx * aspect4;
    let r_val = |pf: f64, qf: f64| -> f64 {
        let p2 = pf * pf;
        let q2 = qf * qf;
        p2 * p2 + 2.0 * h_over_dx * aspect2 * p2 * q2 + c2 * q2 * q2
    };
    let r11 = r_val(1.0, 1.0);
    let n_f = mode_count as f64;
    let mut lo = 0.0_f64;
    let mut hi = r_val(n_f, 1.0).min(r_val(1.0, n_f));
    let max_q_for_p = |pf: f64, r: f64| -> usize {
        let p2 = pf * pf;
        let p4 = p2 * p2;
        if r < p4 {
            return 0;
        }
        let c1 = 2.0 * h_over_dx * aspect2 * p2;
        let disc = (c1 * c1 + 4.0 * c2 * (r - p4)).max(0.0);
        let q2 = (-c1 + disc.sqrt()) / (2.0 * c2);
        if q2 < 1.0 {
            0
        } else {
            q2.sqrt().floor() as usize
        }
    };
    let count_le = |r: f64| -> usize {
        let mut total = 0_usize;
        let p_max = r.max(0.0).sqrt().sqrt().floor() as usize;
        for p in 1..=p_max.max(1) {
            let q_max = max_q_for_p(p as f64, r);
            if q_max == 0 {
                break;
            }
            total = total.saturating_add(q_max);
            if total >= mode_count {
                return total;
            }
        }
        total
    };
    for _ in 0..56 {
        let mid = 0.5 * (lo + hi);
        if count_le(mid) >= mode_count {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    let cut = hi * (1.0 + 1.0e-9) + 1.0e-9;
    let p_max = cut.max(0.0).sqrt().sqrt().floor() as usize;
    let mut pairs = Vec::with_capacity(mode_count.saturating_mul(2));
    for p in 1..=p_max.max(1) {
        let pf = p as f64;
        let q_max = max_q_for_p(pf, cut);
        if q_max == 0 {
            break;
        }
        for q in 1..=q_max {
            let qf = q as f64;
            pairs.push(((r_val(pf, qf) / r11).sqrt(), p, q));
        }
    }
    pairs.sort_by(|a, b| {
        a.0.total_cmp(&b.0)
            .then_with(|| a.1.cmp(&b.1))
            .then_with(|| a.2.cmp(&b.2))
    });
    pairs.truncate(mode_count);
    pairs
}

pub(super) fn lower_acoustic_plate_family(
    ctx: &AcousticFamilyContext<'_>,
    graph: &mut LoweringGraph,
) -> Result<LoweredAcousticMemberOutput, LoweringError> {
    let scope = format!("acoustic:{}", ctx.member.name);
    let mut recorder = ProvenanceRecorder::default();
    let modal_mass = acoustic_param(ctx.member, "modal_mass_kg", &mut recorder)?;
    let modal_freq = acoustic_param(ctx.member, "modal_frequency_hz", &mut recorder)?;
    let modal_damping = acoustic_param(ctx.member, "modal_damping_n_s_m", &mut recorder)?;
    let omega = 2.0 * PI * modal_freq;
    let k_modal = modal_mass * omega * omega;
    recorder.record_declared_field(
        "modal_stiffness",
        k_modal,
        STIFFNESS_DIMS,
        &scope,
        "modal_mass_kg * (2 * pi * modal_frequency_hz)^2",
    );

    // Multi-mode SoA ModalBank fusion for simply-supported rectangular
    // Kirchhoff plates when `mode_count >= 2` (bead frankensim-rc-1109-root-3gc12.15.8).
    if let Some(mode_count) = acoustic_mode_count(ctx.member, &scope, &mut recorder)?
        && mode_count >= 2
    {
        let aspect = match ctx.member.parameters.get("aspect_ratio") {
            Some(&(val, dims)) => {
                if !(val.is_finite() && val > 0.0) {
                    return Err(LoweringError::Invalid {
                        item: scope,
                        detail: format!("aspect_ratio must be positive finite, got {val}"),
                    });
                }
                recorder.record_declared_field("aspect_ratio", val, dims, &scope, "aspect_ratio");
                val
            }
            None => 1.0,
        };
        let strike_x = acoustic_optional_unit_fraction(
            ctx.member,
            "strike_x_fraction",
            0.5,
            &scope,
            &mut recorder,
        )?;
        let strike_y = acoustic_optional_unit_fraction(
            ctx.member,
            "strike_y_fraction",
            0.5,
            &scope,
            &mut recorder,
        )?;
        let is_coupled = ctx.member.coupled_to.is_some();
        let bridge_xy = if is_coupled {
            let bx = acoustic_optional_unit_fraction(
                ctx.member,
                "bridge_x_fraction",
                0.25,
                &scope,
                &mut recorder,
            )?;
            let by = acoustic_optional_unit_fraction(
                ctx.member,
                "bridge_y_fraction",
                0.25,
                &scope,
                &mut recorder,
            )?;
            Some((bx, by))
        } else {
            None
        };
        let dy_over_dx = match ctx.member.parameters.get("orthotropic_dy_dx_ratio") {
            Some(&(val, dims)) => {
                if !(val.is_finite() && val > 0.0) {
                    return Err(LoweringError::Invalid {
                        item: scope,
                        detail: format!(
                            "orthotropic_dy_dx_ratio must be positive finite, got {val}"
                        ),
                    });
                }
                recorder.record_declared_field(
                    "orthotropic_dy_dx_ratio",
                    val,
                    dims,
                    &scope,
                    "orthotropic_dy_dx_ratio",
                );
                val
            }
            None => 1.0,
        };
        let h_over_dx = match ctx.member.parameters.get("orthotropic_h_dx_ratio") {
            Some(&(val, dims)) => {
                if !(val.is_finite() && val >= 0.0) {
                    return Err(LoweringError::Invalid {
                        item: scope,
                        detail: format!(
                            "orthotropic_h_dx_ratio must be non-negative finite, got {val}"
                        ),
                    });
                }
                recorder.record_declared_field(
                    "orthotropic_h_dx_ratio",
                    val,
                    dims,
                    &scope,
                    "orthotropic_h_dx_ratio",
                );
                val
            }
            None => 1.0,
        };
        // Enumerate the `mode_count` lowest-frequency simply-supported rectangular
        // Kirchhoff plate modes (Navier exact closed form for isotropic and
        // unrotated orthotropic bending rigidities D_x, H, D_y).
        let pairs = enumerate_kirchhoff_plate_modes(mode_count, aspect, dy_over_dx, h_over_dx);

        let stiffness_damping_s = acoustic_optional_nonnegative(
            ctx.member,
            "stiffness_damping_s",
            &scope,
            &mut recorder,
        )?;
        let modal_damping_ratio = acoustic_optional_nonnegative(
            ctx.member,
            "modal_damping_ratio",
            &scope,
            &mut recorder,
        )?;
        if modal_damping_ratio.is_some() && (stiffness_damping_s.is_some() || modal_damping > 0.0) {
            return Err(LoweringError::Invalid {
                item: scope,
                detail: "modal_damping_ratio is mutually exclusive with stiffness_damping_s and nonzero modal_damping_n_s_m".to_owned(),
            });
        }
        let mut masses = Vec::with_capacity(mode_count);
        let mut stiffnesses = Vec::with_capacity(mode_count);
        let mut dampings = Vec::with_capacity(mode_count);
        let mut participation = Vec::with_capacity(mode_count * if is_coupled { 2 } else { 1 });
        for &(ratio, p, q) in &pairs {
            let f_pq = modal_freq * ratio;
            let w_pq = 2.0 * PI * f_pq;
            let k_pq = modal_mass * w_pq * w_pq;
            let c_pq = match (modal_damping_ratio, stiffness_damping_s) {
                (Some(zeta), None) => 2.0 * zeta * (modal_mass * k_pq).sqrt(),
                (None, Some(beta)) => modal_damping + beta * k_pq,
                (None, None) => modal_damping,
                (Some(_), Some(_)) => unreachable!("rejected above"),
            };
            masses.push(modal_mass);
            stiffnesses.push(k_pq);
            dampings.push(c_pq);
            participation
                .push((p as f64 * PI * strike_x).sin() * (q as f64 * PI * strike_y).sin());
        }
        if let Some((bx, by)) = bridge_xy {
            for &(_, p, q) in &pairs {
                participation.push((p as f64 * PI * bx).sin() * (q as f64 * PI * by).sin());
            }
        }
        let bank = crate::elements::ModalBank::new(
            PortKind::MechanicalForceVelocity,
            masses,
            stiffnesses,
            dampings,
            participation,
        )
        .map_err(|source| LoweringError::Element {
            item: scope.clone(),
            source,
        })?;
        let state = bank.zero_state();
        let has_heat = bank.has_heat();
        let bank_name = format!("{}.modal_bank", ctx.member.name);
        let bank_node = graph.add_with_tangent_and_residual(&bank_name, None, bank, state)?;
        let bank_p0 = graph.port(bank_node, "p0")?;
        let is_coupled_target = ctx
            .spec
            .members
            .iter()
            .any(|other| other.coupled_to.as_deref() == Some(ctx.member.name.as_str()));
        let mut created_nodes = vec![bank_name];
        if let Some(target_name) = &ctx.member.coupled_to {
            let target_port =
                ctx.member_ports
                    .get(target_name)
                    .copied()
                    .ok_or_else(|| LoweringError::Invalid {
                        item: scope.clone(),
                        detail: format!(
                            "coupled acoustic member '{target_name}' has not been lowered yet"
                        ),
                    })?;
            let k_bridge = match ctx.member.parameters.get("coupling_stiffness_n_m") {
                Some(&(val, dims)) => {
                    if !(val.is_finite() && val > 0.0) {
                        return Err(LoweringError::Invalid {
                            item: scope,
                            detail: format!(
                                "coupling_stiffness_n_m must be positive finite, got {val}"
                            ),
                        });
                    }
                    recorder.record_declared_field(
                        "coupling_stiffness_n_m",
                        val,
                        dims,
                        &scope,
                        "coupling_stiffness_n_m",
                    );
                    val
                }
                None => k_modal,
            };
            let bank_p1 = graph.port(bank_node, "p1")?;
            let b_name = format!("{}.bridge_spring", ctx.member.name);
            let b_node = graph.add_with_tangent_and_residual(
                &b_name,
                None,
                Spring::new(k_bridge, 0.0).map_err(|source| LoweringError::Element {
                    item: scope.clone(),
                    source,
                })?,
                0.0,
            )?;
            let (ba, bb) = (graph.port(b_node, "a")?, graph.port(b_node, "b")?);
            graph.attach_common_flow(bank_p1, ba, 1.0);
            graph.attach_common_flow(target_port, bb, 1.0);
            created_nodes.push(b_name);
        }
        if !is_coupled_target {
            graph.bind_zero_boundary_if_unconnected(bank_p0);
        }
        if has_heat {
            let b_heat = graph.port(bank_node, "heat")?;
            graph.add_heat_route(
                b_heat,
                Vec::new(),
                Some(ambient_heat_sink(&scope, ctx.spec.ambient_temperature_k)?),
                RouteTemperature::Fixed(ctx.spec.ambient_temperature_k),
            );
        }
        let (property_receipts, parameter_sources) = recorder.finish();
        return Ok(LoweredAcousticMemberOutput {
            created_nodes,
            exposed_port: Some(bank_p0),
            property_receipts,
            parameter_sources,
        });
    }

    let m_name = format!("{}.modal_mass", ctx.member.name);
    let s_name = format!("{}.modal_spring", ctx.member.name);
    let d_name = format!("{}.modal_damper", ctx.member.name);
    let m_node = graph.add_with_tangent_and_residual(
        &m_name,
        None,
        Mass::new(modal_mass).map_err(|source| LoweringError::Element {
            item: scope.clone(),
            source,
        })?,
        Motion {
            position_m: 0.0,
            velocity_m_s: 0.0,
        },
    )?;
    let s_node = graph.add_with_tangent_and_residual(
        &s_name,
        None,
        Spring::new(k_modal, 0.0).map_err(|source| LoweringError::Element {
            item: scope.clone(),
            source,
        })?,
        0.0,
    )?;
    let d_node = graph.add_with_tangent_and_residual(
        &d_name,
        None,
        Damper::new(modal_damping).map_err(|source| LoweringError::Element {
            item: scope.clone(),
            source,
        })?,
        (),
    )?;

    let m_p = graph.port(m_node, "p")?;
    let (sa, sb) = (graph.port(s_node, "a")?, graph.port(s_node, "b")?);
    let (da, db, d_heat) = (
        graph.port(d_node, "a")?,
        graph.port(d_node, "b")?,
        graph.port(d_node, "heat")?,
    );
    graph.attach_common_flow(m_p, sa, 1.0);
    graph.attach_common_flow(m_p, da, 1.0);
    graph.bind_zero_boundary(sb);
    graph.bind_zero_boundary(db);
    graph.add_heat_route(
        d_heat,
        Vec::new(),
        Some(ambient_heat_sink(&scope, ctx.spec.ambient_temperature_k)?),
        RouteTemperature::Fixed(ctx.spec.ambient_temperature_k),
    );

    let (property_receipts, parameter_sources) = recorder.finish();
    Ok(LoweredAcousticMemberOutput {
        created_nodes: vec![m_name, s_name, d_name],
        exposed_port: Some(m_p),
        property_receipts,
        parameter_sources,
    })
}

pub(super) fn lower_acoustic_duct_family(
    ctx: &AcousticFamilyContext<'_>,
    graph: &mut LoweringGraph,
) -> Result<LoweredAcousticMemberOutput, LoweringError> {
    let scope = format!("acoustic:{}", ctx.member.name);
    let mut recorder = ProvenanceRecorder::default();
    let inertance = acoustic_param(ctx.member, "acoustic_inertance_kg_m4", &mut recorder)?;
    let resistance = acoustic_param(ctx.member, "viscothermal_resistance", &mut recorder)?;

    // Multi-mode standing-wave SoA ModalBank fusion in FluidPressureFlux domain
    // when `mode_count >= 2` is declared on a duct member (open-open harmonic
    // series `n * f_1` when `end_condition = 0`, closed-open quarter-wave odd
    // harmonics `(2n - 1) * f_1` when `end_condition = 1`, and optional Pierce
    // (1981) sec. 10-4 `sqrt(f_n / f_1)` viscothermal wall-loss scaling).
    if let Some(mode_count) = acoustic_mode_count(ctx.member, &scope, &mut recorder)?
        && mode_count >= 2
    {
        if !(inertance.is_finite() && inertance > 0.0) {
            return Err(LoweringError::Invalid {
                item: scope,
                detail: format!("acoustic_inertance_kg_m4 must be positive finite, got {inertance}"),
            });
        }
        if !(resistance.is_finite() && resistance >= 0.0) {
            return Err(LoweringError::Invalid {
                item: scope,
                detail: format!(
                    "viscothermal_resistance must be non-negative finite, got {resistance}"
                ),
            });
        }
        let fundamental_hz = acoustic_param(ctx.member, "fundamental_frequency_hz", &mut recorder)?;
        if !(fundamental_hz.is_finite() && fundamental_hz > 0.0) {
            return Err(LoweringError::Invalid {
                item: scope,
                detail: format!(
                    "fundamental_frequency_hz must be positive finite, got {fundamental_hz}"
                ),
            });
        }
        let closed_open = acoustic_optional_binary_flag(
            ctx.member,
            "end_condition",
            false,
            &scope,
            &mut recorder,
        )?;
        let sqrt_loss = acoustic_optional_binary_flag(
            ctx.member,
            "viscothermal_sqrt_scaling",
            true,
            &scope,
            &mut recorder,
        )?;
        let is_coupled = ctx.member.coupled_to.is_some();
        let omega1 = 2.0 * PI * fundamental_hz;
        let k1 = inertance * omega1 * omega1;
        recorder.record_declared_field(
            "acoustic_stiffness_1",
            k1,
            Dims([-4, 1, -2, 0, 0, 0]),
            &scope,
            "acoustic_inertance_kg_m4 * (2 * pi * fundamental_frequency_hz)^2",
        );

        let mut masses = Vec::with_capacity(mode_count);
        let mut stiffnesses = Vec::with_capacity(mode_count);
        let mut dampings = Vec::with_capacity(mode_count);
        let mut participation = Vec::with_capacity(mode_count * if is_coupled { 2 } else { 1 });
        for n in 1..=mode_count {
            let ratio = if closed_open {
                (2 * n - 1) as f64
            } else {
                n as f64
            };
            let kn = k1 * ratio * ratio;
            let rn = if sqrt_loss {
                resistance * ratio.sqrt()
            } else {
                resistance
            };
            if !(kn.is_finite() && rn.is_finite()) {
                return Err(LoweringError::Invalid {
                    item: scope,
                    detail: format!("duct mode {n} stiffness/resistance overflowed f64"),
                });
            }
            masses.push(inertance);
            stiffnesses.push(kn);
            dampings.push(rn);
            participation.push(1.0);
        }
        if is_coupled {
            for n in 1..=mode_count {
                let sign = if closed_open {
                    if n % 2 == 1 { 1.0 } else { -1.0 }
                } else if n % 2 == 0 {
                    1.0
                } else {
                    -1.0
                };
                participation.push(sign);
            }
        }
        let bank = crate::elements::ModalBank::new(
            PortKind::FluidPressureFlux,
            masses,
            stiffnesses,
            dampings,
            participation,
        )
        .map_err(|source| LoweringError::Element {
            item: scope.clone(),
            source,
        })?;
        let state = bank.zero_state();
        let has_heat = bank.has_heat();
        let bank_name = format!("{}.modal_bank", ctx.member.name);
        let bank_node = graph.add_with_tangent_and_residual(&bank_name, None, bank, state)?;
        let bank_p0 = graph.port(bank_node, "p0")?;
        let is_coupled_target = ctx
            .spec
            .members
            .iter()
            .any(|other| other.coupled_to.as_deref() == Some(ctx.member.name.as_str()));
        if let Some(target_name) = &ctx.member.coupled_to {
            let target_port =
                ctx.member_ports
                    .get(target_name)
                    .copied()
                    .ok_or_else(|| LoweringError::Invalid {
                        item: scope.clone(),
                        detail: format!(
                            "coupled acoustic member '{target_name}' has not been lowered yet"
                        ),
                    })?;
            let bank_p1 = graph.port(bank_node, "p1")?;
            graph.attach_common_flow(bank_p1, target_port, 1.0);
        }
        if !is_coupled_target {
            graph.bind_zero_boundary_if_unconnected(bank_p0);
        }
        if has_heat {
            let b_heat = graph.port(bank_node, "heat")?;
            graph.add_heat_route(
                b_heat,
                Vec::new(),
                Some(ambient_heat_sink(&scope, ctx.spec.ambient_temperature_k)?),
                RouteTemperature::Fixed(ctx.spec.ambient_temperature_k),
            );
        }
        let (property_receipts, parameter_sources) = recorder.finish();
        return Ok(LoweredAcousticMemberOutput {
            created_nodes: vec![bank_name],
            exposed_port: Some(bank_p0),
            property_receipts,
            parameter_sources,
        });
    }

    if !(resistance.is_finite() && resistance >= 0.0) {
        return Err(LoweringError::Invalid {
            item: scope,
            detail: format!(
                "viscothermal_resistance must be non-negative finite, got {resistance}"
            ),
        });
    }

    let l_name = format!("{}.inertance", ctx.member.name);
    let r_name = format!("{}.resistance", ctx.member.name);
    let l_node = graph.add_with_tangent_and_residual(
        &l_name,
        None,
        Mass::in_domain(PortKind::FluidPressureFlux, inertance).map_err(|source| {
            LoweringError::Element {
                item: scope.clone(),
                source,
            }
        })?,
        Motion {
            position_m: 0.0,
            velocity_m_s: 0.0,
        },
    )?;
    let l_p = graph.port(l_node, "p")?;
    let mut created_nodes = vec![l_name];
    let is_coupled_target = ctx
        .spec
        .members
        .iter()
        .any(|other| other.coupled_to.as_deref() == Some(ctx.member.name.as_str()));
    if resistance > 0.0 {
        let r_node = graph.add_with_tangent_and_residual(
            &r_name,
            None,
            Damper::in_domain(PortKind::FluidPressureFlux, resistance).map_err(|source| {
                LoweringError::Element {
                    item: scope.clone(),
                    source,
                }
            })?,
            (),
        )?;
        let (ra, rb, r_heat) = (
            graph.port(r_node, "a")?,
            graph.port(r_node, "b")?,
            graph.port(r_node, "heat")?,
        );
        graph.attach_common_flow(l_p, ra, 1.0);
        graph.bind_zero_boundary(rb);
        graph.add_heat_route(
            r_heat,
            Vec::new(),
            Some(ambient_heat_sink(&scope, ctx.spec.ambient_temperature_k)?),
            RouteTemperature::Fixed(ctx.spec.ambient_temperature_k),
        );
        created_nodes.push(r_name);
    } else if ctx.member.coupled_to.is_none() && !is_coupled_target {
        graph.bind_zero_boundary(l_p);
    }
    if let Some(target_name) = &ctx.member.coupled_to {
        let target_port =
            ctx.member_ports
                .get(target_name)
                .copied()
                .ok_or_else(|| LoweringError::Invalid {
                    item: scope,
                    detail: format!(
                        "coupled acoustic member '{target_name}' has not been lowered yet"
                    ),
                })?;
        // Duct inertance `l_p` (EffortIn) joins series FlowIn compliance/cavity
        // and optional resistance ports on one common_flow junction.
        graph.attach_common_flow(l_p, target_port, 1.0);
    }

    let (property_receipts, parameter_sources) = recorder.finish();
    Ok(LoweredAcousticMemberOutput {
        created_nodes,
        exposed_port: Some(l_p),
        property_receipts,
        parameter_sources,
    })
}

pub(super) fn lower_acoustic_cavity_family(
    ctx: &AcousticFamilyContext<'_>,
    graph: &mut LoweringGraph,
) -> Result<LoweredAcousticMemberOutput, LoweringError> {
    let scope = format!("acoustic:{}", ctx.member.name);
    let mut recorder = ProvenanceRecorder::default();
    let compliance = acoustic_param(ctx.member, "acoustic_compliance_m5_n", &mut recorder)?;
    let initial_pressure = acoustic_optional_initial_value(
        ctx.member,
        "initial_pressure_pa",
        Dims([-1, 1, -2, 0, 0, 0]),
        &mut recorder,
    )?;

    // Multi-mode standing-wave ModalBank fusion in FluidPressureFlux domain
    // when `mode_count >= 2` is declared on a cavity member.
    if let Some(mode_count) = acoustic_mode_count(ctx.member, &scope, &mut recorder)?
        && mode_count >= 2
    {
        if initial_pressure.is_some() {
            return Err(LoweringError::Invalid {
                item: scope,
                detail: "initial_pressure_pa requires a lumped cavity; a modal cavity needs a spatial pressure projection".to_owned(),
            });
        }
        let targeted_by_duct = ctx.spec.members.iter().any(|other| {
            other.family == "duct" && other.coupled_to.as_deref() == Some(ctx.member.name.as_str())
        });
        if targeted_by_duct {
            return Err(LoweringError::Invalid {
                item: scope,
                detail: "multi-mode ModalBank cavity exposes an EffortIn port and cannot be directly targeted by a duct EffortIn common-flow junction".to_owned(),
            });
        }
        let fundamental_hz = acoustic_param(ctx.member, "fundamental_frequency_hz", &mut recorder)?;
        if !(fundamental_hz.is_finite() && fundamental_hz > 0.0) {
            return Err(LoweringError::Invalid {
                item: scope,
                detail: format!(
                    "fundamental_frequency_hz must be positive finite, got {fundamental_hz}"
                ),
            });
        }
        if !(compliance.is_finite() && compliance > 0.0) {
            return Err(LoweringError::Invalid {
                item: scope,
                detail: format!(
                    "acoustic_compliance_m5_n must be positive finite, got {compliance}"
                ),
            });
        }
        let modal_damping = match ctx.member.parameters.get("modal_damping") {
            Some(&(val, dims)) => {
                if !(val.is_finite() && val >= 0.0) {
                    return Err(LoweringError::Invalid {
                        item: scope,
                        detail: format!("modal_damping must be non-negative finite, got {val}"),
                    });
                }
                recorder.record_declared_field("modal_damping", val, dims, &scope, "modal_damping");
                val
            }
            None => 0.0,
        };
        let k1 = 1.0 / compliance;
        let omega1 = 2.0 * PI * fundamental_hz;
        let inertance = k1 / (omega1 * omega1);
        let mut masses = Vec::with_capacity(mode_count);
        let mut stiffnesses = Vec::with_capacity(mode_count);
        let mut dampings = Vec::with_capacity(mode_count);
        let mut participation = Vec::with_capacity(mode_count);
        for n in 1..=mode_count {
            let nf = n as f64;
            masses.push(inertance);
            stiffnesses.push(nf * nf * k1);
            dampings.push(modal_damping);
            participation.push(1.0);
        }
        let bank = crate::elements::ModalBank::new(
            PortKind::FluidPressureFlux,
            masses,
            stiffnesses,
            dampings,
            participation,
        )
        .map_err(|source| LoweringError::Element {
            item: scope.clone(),
            source,
        })?;
        let state = bank.zero_state();
        let has_heat = bank.has_heat();
        let bank_name = format!("{}.modal_bank", ctx.member.name);
        let bank_node = graph.add_with_tangent_and_residual(&bank_name, None, bank, state)?;
        let bank_p0 = graph.port(bank_node, "p0")?;
        let is_coupled_target = ctx
            .spec
            .members
            .iter()
            .any(|other| other.coupled_to.as_deref() == Some(ctx.member.name.as_str()));
        if !is_coupled_target {
            graph.bind_zero_boundary_if_unconnected(bank_p0);
        }
        if has_heat {
            let b_heat = graph.port(bank_node, "heat")?;
            graph.add_heat_route(
                b_heat,
                Vec::new(),
                Some(ambient_heat_sink(&scope, ctx.spec.ambient_temperature_k)?),
                RouteTemperature::Fixed(ctx.spec.ambient_temperature_k),
            );
        }
        let (property_receipts, parameter_sources) = recorder.finish();
        return Ok(LoweredAcousticMemberOutput {
            created_nodes: vec![bank_name],
            exposed_port: Some(bank_p0),
            property_receipts,
            parameter_sources,
        });
    }

    // The acoustic pressure is a signed perturbation about ambient pressure.
    // Storage owns integrated volume q, with p = q / C and E = q^2 / (2*C).
    let initial_q = initial_pressure.map(|pressure| compliance * pressure).unwrap_or(0.0);
    if initial_pressure.is_some() {
        acoustic_initial_energy(0.5 * initial_q * (initial_q / compliance), &scope)?;
    }
    let c_name = format!("{}.compliance", ctx.member.name);
    let c_node = graph.add_with_tangent_and_residual(
        &c_name,
        None,
        Storage::in_domain(PortKind::FluidPressureFlux, compliance).map_err(|source| {
            LoweringError::Element {
                item: scope,
                source,
            }
        })?,
        initial_q,
    )?;
    let c_p = graph.port(c_node, "p")?;

    let (property_receipts, parameter_sources) = recorder.finish();
    Ok(LoweredAcousticMemberOutput {
        created_nodes: vec![c_name],
        exposed_port: Some(c_p),
        property_receipts,
        parameter_sources,
    })
}

// ============================================================================
// Bridge: fs_scenario::AcousticAssembly -> AcousticAssemblySpec (Do 5)
// ============================================================================

/// Dry ideal-gas specific gas constant for air [J/(kg K)].
const DRY_AIR_R_J_KG_K: f64 = 287.058;
/// Dry ideal-gas ratio of specific heats for diatomic air.
const DRY_AIR_GAMMA: f64 = 1.4;
/// Dry-air Prandtl number for Pierce (1981) viscothermal duct boundary losses.
const DRY_AIR_PRANDTL: f64 = 0.71;

/// Acoustic inertance dimensions: kg / m^4.
const ACOUSTIC_INERTANCE_DIMS: Dims = Dims([-4, 1, 0, 0, 0, 0]);
/// Acoustic resistance dimensions: kg / (m^4 s).
const ACOUSTIC_RESISTANCE_DIMS: Dims = Dims([-4, 1, -1, 0, 0, 0]);
/// Acoustic compliance dimensions: m^5 / N = m^4 s^2 / kg.
const ACOUSTIC_COMPLIANCE_DIMS: Dims = Dims([4, -1, 2, 0, 0, 0]);
/// Linear mass density dimensions: kg / m.
const LINEAR_DENSITY_DIMS: Dims = Dims([-1, 1, 0, 0, 0, 0]);
/// Bending stiffness EI dimensions: N m^2 = kg m^3 / s^2.
const BENDING_STIFFNESS_DIMS: Dims = Dims([3, 1, -2, 0, 0, 0]);

fn dry_air_properties(
    ambient: fs_scenario::AmbientGas,
    scope: &str,
) -> Result<(f64, f64, f64), LoweringError> {
    if !(ambient.temperature_k.is_finite() && ambient.temperature_k > 0.0) {
        return Err(LoweringError::Invalid {
            item: scope.to_owned(),
            detail: format!(
                "ambient.temperature_k must be positive finite, got {}",
                ambient.temperature_k
            ),
        });
    }
    if !(ambient.pressure_pa.is_finite() && ambient.pressure_pa > 0.0) {
        return Err(LoweringError::Invalid {
            item: scope.to_owned(),
            detail: format!(
                "ambient.pressure_pa must be positive finite, got {}",
                ambient.pressure_pa
            ),
        });
    }
    if !(ambient.relative_humidity.is_finite()
        && (0.0..=1.0).contains(&ambient.relative_humidity))
    {
        return Err(LoweringError::Invalid {
            item: scope.to_owned(),
            detail: format!(
                "ambient.relative_humidity must lie in [0, 1], got {}",
                ambient.relative_humidity
            ),
        });
    }
    if ambient.relative_humidity > 0.0 {
        return Err(LoweringError::Invalid {
            item: scope.to_owned(),
            detail: "humid air (relative_humidity > 0) is not yet lowered by the kernel acoustic registry; use relative_humidity = 0.0".to_owned(),
        });
    }
    let t = ambient.temperature_k;
    let rho = ambient.pressure_pa / (DRY_AIR_R_J_KG_K * t);
    let c = (DRY_AIR_GAMMA * DRY_AIR_R_J_KG_K * t).sqrt();
    // Sutherland dynamic viscosity of dry air [Pa s].
    let mu = 1.458e-6 * t * t.sqrt() / (t + 110.4);
    let nu = mu / rho;
    Ok((rho, c, nu))
}

fn neck_end_correction(radius_m: f64, end: fs_scenario::NeckEnd) -> f64 {
    match end {
        fs_scenario::NeckEnd::Flanged => (8.0 / (3.0 * PI)) * radius_m,
        fs_scenario::NeckEnd::Unflanged => 0.6133 * radius_m,
    }
}

fn radiating_plate_member(
    name: String,
    rp: fs_scenario::RadiatingPlate,
    scope: &str,
) -> Result<AcousticMemberSpec, LoweringError> {
    if !(rp.area_m2.is_finite() && rp.area_m2 > 0.0) {
        return Err(LoweringError::Invalid {
            item: scope.to_owned(),
            detail: format!("radiating plate '{name}' area_m2 must be positive finite"),
        });
    }
    if !(rp.mass_kg.is_finite() && rp.mass_kg > 0.0) {
        return Err(LoweringError::Invalid {
            item: scope.to_owned(),
            detail: format!("radiating plate '{name}' mass_kg must be positive finite"),
        });
    }
    if !(rp.frequency_hz.is_finite() && rp.frequency_hz > 0.0) {
        return Err(LoweringError::Invalid {
            item: scope.to_owned(),
            detail: format!("radiating plate '{name}' frequency_hz must be positive finite"),
        });
    }
    if !(rp.damping_ratio.is_finite() && rp.damping_ratio >= 0.0) {
        return Err(LoweringError::Invalid {
            item: scope.to_owned(),
            detail: format!("radiating plate '{name}' damping_ratio must be non-negative finite"),
        });
    }
    let omega = 2.0 * PI * rp.frequency_hz;
    let c_modal = 2.0 * rp.damping_ratio * rp.mass_kg * omega;
    Ok(AcousticMemberSpec {
        name,
        family: "plate".to_owned(),
        material_card: None,
        parameters: BTreeMap::from([
            ("modal_mass_kg".to_owned(), (rp.mass_kg, MASS_DIMS)),
            (
                "modal_frequency_hz".to_owned(),
                (rp.frequency_hz, FREQUENCY_DIMS),
            ),
            ("modal_damping_n_s_m".to_owned(), (c_modal, DAMPING_DIMS)),
        ]),
        coupled_to: None,
    })
}

impl AcousticAssemblySpec {
    /// Translate a typed [`fs_scenario::AcousticAssembly`] into a lowering-ready
    /// [`AcousticAssemblySpec`] using first-principles linear modal/acoustic
    /// relations, refusing any feature not yet supported by the kernel acoustic
    /// family constructors rather than silently dropping physics.
    ///
    /// For uniform rigid cylindrical ducts, `duct_mode_count = None` lowers the
    /// fundamental lumped inertance + Pierce viscothermal resistance; passing
    /// `Some(n)` with `n >= 2` lowers an `n`-mode standing-wave `ModalBank`.
    #[allow(clippy::too_many_lines)]
    pub fn from_acoustic_assembly_with_duct_modes(
        name: impl Into<String>,
        assembly: &fs_scenario::AcousticAssembly,
        duct_mode_count: Option<usize>,
    ) -> Result<Self, LoweringError> {
        let name = name.into();
        let scope = format!("acoustic_assembly:{name}");
        if name.trim().is_empty() {
            return Err(LoweringError::Invalid {
                item: scope,
                detail: "assembly name must be non-empty".to_owned(),
            });
        }
        if assembly.sample_rate_hz == 0 {
            return Err(LoweringError::Invalid {
                item: scope,
                detail: "sample_rate_hz must be positive".to_owned(),
            });
        }
        if !(assembly.duration_s.is_finite() && assembly.duration_s > 0.0) {
            return Err(LoweringError::Invalid {
                item: scope,
                detail: format!(
                    "duration_s must be positive finite, got {}",
                    assembly.duration_s
                ),
            });
        }
        if !(assembly.listener.distance_m.is_finite() && assembly.listener.distance_m > 0.0) {
            return Err(LoweringError::Invalid {
                item: scope,
                detail: format!(
                    "listener.distance_m must be positive finite, got {}",
                    assembly.listener.distance_m
                ),
            });
        }
        if assembly.bow.is_some() {
            return Err(LoweringError::Invalid {
                item: scope,
                detail: "bow exciter lowering is not yet wired in the acoustic registry; lower bowed strings via fs-tribo FrictionInterface".to_owned(),
            });
        }
        if assembly.reed.is_some() {
            return Err(LoweringError::Invalid {
                item: scope,
                detail: "beating-reed exciter lowering is not yet wired in the acoustic registry".to_owned(),
            });
        }
        if assembly.blow.is_some() {
            return Err(LoweringError::Invalid {
                item: scope,
                detail: "volume-velocity blow pulse lowering is not yet wired in the acoustic registry".to_owned(),
            });
        }
        if !assembly.obstacles.is_empty() {
            return Err(LoweringError::Invalid {
                item: scope,
                detail: "unilateral string obstacle lowering is not yet wired in the acoustic registry".to_owned(),
            });
        }
        if assembly.contact_texture.is_some() {
            return Err(LoweringError::Invalid {
                item: scope,
                detail: "contact_texture lowering is not yet wired in the acoustic registry".to_owned(),
            });
        }
        if !assembly.body_modes.is_empty() && assembly.soundboard.is_none() {
            return Err(LoweringError::Invalid {
                item: scope,
                detail: "AcousticAssembly declares body_modes without a primary soundboard".to_owned(),
            });
        }
        if assembly.soundboard.is_some() && assembly.plate.is_some() {
            return Err(LoweringError::Invalid {
                item: scope,
                detail: "AcousticAssembly cannot declare both 'soundboard' and 'plate'; thin plate replaces named-Hertz soundboard".to_owned(),
            });
        }
        if let Some(n) = duct_mode_count
            && !(1..=512).contains(&n)
        {
            return Err(LoweringError::Invalid {
                item: scope,
                detail: format!("duct_mode_count must lie in 1..=512, got {n}"),
            });
        }

        let (rho_air, c_air, nu_air) = dry_air_properties(assembly.ambient, &scope)?;
        let mut members: Vec<AcousticMemberSpec> = Vec::new();
        let mut bridge_target: Option<String> = None;

        // 1. Named-Hertz soundboard & extra body modes (lowered before string).
        if let Some(sb) = assembly.soundboard {
            members.push(radiating_plate_member("soundboard".to_owned(), sb, &scope)?);
            bridge_target = Some("soundboard".to_owned());
        }
        for (idx, bm) in assembly.body_modes.iter().copied().enumerate() {
            members.push(radiating_plate_member(
                format!("body_mode_{idx}"),
                bm,
                &scope,
            )?);
        }

        // 2. Simply-supported isotropic or unrotated orthotropic Kirchhoff ThinPlate.
        if let Some(plate) = assembly.plate {
            if plate.clamped {
                return Err(LoweringError::Invalid {
                    item: scope,
                    detail: "clamped ThinPlate requires FE modal extraction (plate-slices), not closed-form simply-supported Kirchhoff lowering".to_owned(),
                });
            }
            if plate.geometric_nonlinearity {
                return Err(LoweringError::Invalid {
                    item: scope,
                    detail: "von Karman geometric_nonlinearity ThinPlate is not lowered by linear ModalBank".to_owned(),
                });
            }
            if plate.pretension_n_m != 0.0 {
                return Err(LoweringError::Invalid {
                    item: scope,
                    detail: "prestressed ThinPlate (pretension_n_m != 0) is not lowered by the unloaded Kirchhoff plate family".to_owned(),
                });
            }
            if plate.material_angle_rad != 0.0 {
                return Err(LoweringError::Invalid {
                    item: scope,
                    detail: "rotated orthotropic ThinPlate (material_angle_rad != 0) is not lowered by the closed-form Navier Kirchhoff plate family".to_owned(),
                });
            }
            if plate.thermoelastic.is_some() || plate.kelvin_voigt_bending.is_some() {
                return Err(LoweringError::Invalid {
                    item: scope,
                    detail: "thermoelastic and kelvin_voigt_bending ThinPlate loss laws are not yet lowered by the acoustic registry".to_owned(),
                });
            }
            if !(plate.length_m.is_finite()
                && plate.length_m > 0.0
                && plate.width_m.is_finite()
                && plate.width_m > 0.0
                && plate.thickness_m.is_finite()
                && plate.thickness_m > 0.0
                && plate.density_kg_m3.is_finite()
                && plate.density_kg_m3 > 0.0
                && plate.e1_pa.is_finite()
                && plate.e1_pa > 0.0
                && plate.e2_pa.is_finite()
                && plate.e2_pa > 0.0
                && plate.nu12.is_finite()
                && plate.g12_pa.is_finite()
                && plate.g12_pa > 0.0
                && plate.damping_ratio.is_finite()
                && plate.damping_ratio >= 0.0)
            {
                return Err(LoweringError::Invalid {
                    item: scope,
                    detail: "ThinPlate contains invalid or non-finite geometric/material parameters".to_owned(),
                });
            }
            let nu21 = plate.nu12 * (plate.e2_pa / plate.e1_pa);
            if !(plate.nu12 > -1.0 && nu21 > -1.0 && plate.nu12 * nu21 < 1.0) {
                return Err(LoweringError::Invalid {
                    item: scope,
                    detail: format!(
                        "ThinPlate Poisson ratios violate positive-definite orthotropic compliance (nu12={}, nu21={nu21})",
                        plate.nu12
                    ),
                });
            }
            if !(1..=512).contains(&plate.n_modes) {
                return Err(LoweringError::Invalid {
                    item: scope,
                    detail: format!("ThinPlate n_modes must lie in 1..=512, got {}", plate.n_modes),
                });
            }
            let h = plate.thickness_m;
            let h3 = h * h * h;
            let denom = 12.0 * (1.0 - plate.nu12 * nu21);
            let d_x = plate.e1_pa * h3 / denom;
            let d_y = plate.e2_pa * h3 / denom;
            let d_xy = plate.g12_pa * h3 / 12.0;
            let h_eff = nu21 * d_x + 2.0 * d_xy;
            if !(d_x.is_finite()
                && d_x > 0.0
                && d_y.is_finite()
                && d_y > 0.0
                && h_eff.is_finite()
                && h_eff >= 0.0)
            {
                return Err(LoweringError::Invalid {
                    item: scope,
                    detail: "ThinPlate orthotropic bending rigidities (D_x, D_y, H) must be finite and non-negative".to_owned(),
                });
            }
            let areal_mass = plate.density_kg_m3 * h;
            let m_modal = 0.25 * areal_mass * plate.length_m * plate.width_m;
            let inv_a2 = 1.0 / (plate.length_m * plate.length_m);
            let inv_b2 = 1.0 / (plate.width_m * plate.width_m);
            let is_isotropic = (d_y - d_x).abs() <= 1.0e-12 * d_x
                && (h_eff - d_x).abs() <= 1.0e-6 * d_x;
            let f11 = if is_isotropic {
                0.5 * PI * (d_x / areal_mass).sqrt() * (inv_a2 + inv_b2)
            } else {
                0.5 * PI
                    * ((d_x * inv_a2 * inv_a2
                        + 2.0 * h_eff * inv_a2 * inv_b2
                        + d_y * inv_b2 * inv_b2)
                        / areal_mass)
                        .sqrt()
            };
            let aspect = plate.length_m / plate.width_m;

            let mut params = BTreeMap::from([
                ("modal_mass_kg".to_owned(), (m_modal, MASS_DIMS)),
                ("modal_frequency_hz".to_owned(), (f11, FREQUENCY_DIMS)),
            ]);
            if plate.n_modes >= 2 {
                params.insert("modal_damping_n_s_m".to_owned(), (0.0, DAMPING_DIMS));
                params.insert(
                    "modal_damping_ratio".to_owned(),
                    (plate.damping_ratio, Dims::NONE),
                );
                params.insert("mode_count".to_owned(), (plate.n_modes as f64, Dims::NONE));
                params.insert("aspect_ratio".to_owned(), (aspect, Dims::NONE));
                if !is_isotropic {
                    params.insert(
                        "orthotropic_dy_dx_ratio".to_owned(),
                        (d_y / d_x, Dims::NONE),
                    );
                    params.insert(
                        "orthotropic_h_dx_ratio".to_owned(),
                        (h_eff / d_x, Dims::NONE),
                    );
                }
            } else {
                let c1 = 2.0 * plate.damping_ratio * m_modal * (2.0 * PI * f11);
                params.insert("modal_damping_n_s_m".to_owned(), (c1, DAMPING_DIMS));
            }
            members.push(AcousticMemberSpec {
                name: "plate".to_owned(),
                family: "plate".to_owned(),
                material_card: None,
                parameters: params,
                coupled_to: None,
            });
            bridge_target = Some("plate".to_owned());
        }

        // 3. Linear prestressed string (optionally stiff Euler-Bernoulli, optionally bridge-coupled).
        if let Some(s) = &assembly.string {
            if s.axial_stiffness_n != 0.0 {
                return Err(LoweringError::Invalid {
                    item: scope,
                    detail: "nonlinear Kirchhoff-Carrier string (axial_stiffness_n != 0) is not lowered by linear ModalBank".to_owned(),
                });
            }
            if s.polarization_detune != 0.0 {
                return Err(LoweringError::Invalid {
                    item: scope,
                    detail: "dual-polarization string (polarization_detune != 0) is not lowered by the single-polarization string family".to_owned(),
                });
            }
            if s.moving_end {
                return Err(LoweringError::Invalid {
                    item: scope,
                    detail: "moving_end Dirac-joined string is not yet lowered by the pinned-string family".to_owned(),
                });
            }
            if s.kelvin_voigt_bending.is_some()
                || s.relaxation_bending.is_some()
                || s.tension_loss_factor.is_some()
                || s.bending_loss_factor.is_some()
            {
                return Err(LoweringError::Invalid {
                    item: scope,
                    detail: "viscous/Prony/complex-modulus string bending laws are not yet lowered by the acoustic registry".to_owned(),
                });
            }
            if !(s.length_m.is_finite()
                && s.length_m > 0.0
                && s.tension_n.is_finite()
                && s.tension_n > 0.0
                && s.lin_density_kg_m.is_finite()
                && s.lin_density_kg_m > 0.0
                && s.damping_ratio.is_finite()
                && s.damping_ratio >= 0.0
                && s.bending_stiffness_n_m2.is_finite()
                && s.bending_stiffness_n_m2 >= 0.0)
            {
                return Err(LoweringError::Invalid {
                    item: scope,
                    detail: "PrestressedString contains invalid or non-finite parameters".to_owned(),
                });
            }
            if !(1..=512).contains(&s.n_modes) {
                return Err(LoweringError::Invalid {
                    item: scope,
                    detail: format!(
                        "PrestressedString n_modes must lie in 1..=512, got {}",
                        s.n_modes
                    ),
                });
            }
            if s.n_modes == 1 && s.bending_stiffness_n_m2 > 0.0 {
                return Err(LoweringError::Invalid {
                    item: scope,
                    detail: "single-mode stiff string (n_modes == 1, bending_stiffness_n_m2 > 0) requires n_modes >= 2 for Euler-Bernoulli dispersion".to_owned(),
                });
            }
            let m_mode = 0.5 * s.lin_density_kg_m * s.length_m;
            let k1 = 0.5 * PI * PI * s.tension_n / s.length_m;
            let omega1 = (k1 / m_mode).sqrt();
            let mut params = BTreeMap::from([
                ("length_m".to_owned(), (s.length_m, LENGTH_DIMS)),
                ("tension_n".to_owned(), (s.tension_n, FORCE_DIMS)),
                (
                    "linear_density_kg_m".to_owned(),
                    (s.lin_density_kg_m, LINEAR_DENSITY_DIMS),
                ),
            ]);

            if let Some(rayleigh) = s.rayleigh {
                if s.damping_ratio > 0.0 {
                    return Err(LoweringError::Invalid {
                        item: scope,
                        detail: "PrestressedString cannot specify both nonzero damping_ratio and RayleighParams".to_owned(),
                    });
                }
                if !(rayleigh.alpha_per_s.is_finite()
                    && rayleigh.alpha_per_s >= 0.0
                    && rayleigh.beta_s.is_finite()
                    && rayleigh.beta_s >= 0.0)
                {
                    return Err(LoweringError::Invalid {
                        item: scope,
                        detail: "RayleighParams coefficients must be non-negative finite".to_owned(),
                    });
                }
                if s.n_modes >= 2 {
                    params.insert(
                        "modal_damping_n_s_m".to_owned(),
                        (rayleigh.alpha_per_s * m_mode, DAMPING_DIMS),
                    );
                    if rayleigh.beta_s > 0.0 {
                        params.insert(
                            "stiffness_damping_s".to_owned(),
                            (rayleigh.beta_s, TIME_DIMS),
                        );
                    }
                } else {
                    let c1 = rayleigh.alpha_per_s * m_mode + rayleigh.beta_s * k1;
                    params.insert("modal_damping_n_s_m".to_owned(), (c1, DAMPING_DIMS));
                }
            } else if s.n_modes >= 2 {
                params.insert("modal_damping_n_s_m".to_owned(), (0.0, DAMPING_DIMS));
                params.insert(
                    "modal_damping_ratio".to_owned(),
                    (s.damping_ratio, Dims::NONE),
                );
            } else {
                let c1 = 2.0 * s.damping_ratio * m_mode * omega1;
                params.insert("modal_damping_n_s_m".to_owned(), (c1, DAMPING_DIMS));
            }

            if let Some(pluck) = assembly.pluck {
                if !(pluck.station_frac.is_finite()
                    && pluck.station_frac > 0.0
                    && pluck.station_frac < 1.0)
                {
                    return Err(LoweringError::Invalid {
                        item: scope,
                        detail: format!(
                            "pluck.station_frac must lie in (0, 1), got {}",
                            pluck.station_frac
                        ),
                    });
                }
                if !pluck.height_m.is_finite() {
                    return Err(LoweringError::Invalid {
                        item: scope,
                        detail: format!("pluck.height_m must be finite, got {}", pluck.height_m),
                    });
                }
                params.insert("pluck_fraction".to_owned(), (pluck.station_frac, Dims::NONE));
                params.insert(
                    "pluck_displacement_m".to_owned(),
                    (pluck.height_m, LENGTH_DIMS),
                );
            }
            if s.n_modes >= 2 {
                params.insert("mode_count".to_owned(), (s.n_modes as f64, Dims::NONE));
                if s.bending_stiffness_n_m2 > 0.0 {
                    params.insert(
                        "bending_stiffness_n_m2".to_owned(),
                        (s.bending_stiffness_n_m2, BENDING_STIFFNESS_DIMS),
                    );
                }
            }

            members.push(AcousticMemberSpec {
                name: "string".to_owned(),
                family: "string".to_owned(),
                material_card: None,
                parameters: params,
                coupled_to: bridge_target.clone(),
            });
        } else if assembly.pluck.is_some() {
            return Err(LoweringError::Invalid {
                item: scope,
                detail: "AcousticAssembly declares pluck without a string".to_owned(),
            });
        }

        // 4. Lumped Helmholtz cavity (and its neck inertance when no separate duct).
        let mut cavity_member_name: Option<String> = None;
        if let Some(cav) = assembly.cavity {
            if !(cav.volume_m3.is_finite()
                && cav.volume_m3 > 0.0
                && cav.neck_radius_m.is_finite()
                && cav.neck_radius_m > 0.0
                && cav.neck_length_m.is_finite()
                && cav.neck_length_m >= 0.0)
            {
                return Err(LoweringError::Invalid {
                    item: scope,
                    detail: "HelmholtzCavity dimensions must be finite positive (neck_length_m >= 0)".to_owned(),
                });
            }
            let compliance = cav.volume_m3 / (rho_air * c_air * c_air);
            members.push(AcousticMemberSpec {
                name: "cavity".to_owned(),
                family: "cavity".to_owned(),
                material_card: None,
                parameters: BTreeMap::from([(
                    "acoustic_compliance_m5_n".to_owned(),
                    (compliance, ACOUSTIC_COMPLIANCE_DIMS),
                )]),
                coupled_to: None,
            });
            cavity_member_name = Some("cavity".to_owned());

            if assembly.duct.is_none() {
                let l_eff = cav.neck_length_m
                    + neck_end_correction(cav.neck_radius_m, cav.inner_end)
                    + neck_end_correction(cav.neck_radius_m, cav.outer_end);
                let neck_area = PI * cav.neck_radius_m * cav.neck_radius_m;
                let neck_inertance = rho_air * l_eff / neck_area;
                members.push(AcousticMemberSpec {
                    name: "cavity_neck".to_owned(),
                    family: "duct".to_owned(),
                    material_card: None,
                    parameters: BTreeMap::from([
                        (
                            "acoustic_inertance_kg_m4".to_owned(),
                            (neck_inertance, ACOUSTIC_INERTANCE_DIMS),
                        ),
                        (
                            "viscothermal_resistance".to_owned(),
                            (0.0, ACOUSTIC_RESISTANCE_DIMS),
                        ),
                    ]),
                    coupled_to: Some("cavity".to_owned()),
                });
            }
        }

        // 5. Uniform rigid cylindrical ViscothermalDuct.
        if let Some(duct) = &assembly.duct {
            if duct.segments.len() != 1 {
                return Err(LoweringError::Invalid {
                    item: scope,
                    detail: format!(
                        "multi-segment ViscothermalDuct ({} segments) is not yet lowered by the uniform cylindrical duct family",
                        duct.segments.len()
                    ),
                });
            }
            let seg = duct.segments[0];
            if seg.is_taper() {
                return Err(LoweringError::Invalid {
                    item: scope,
                    detail: "tapered (conical) ViscothermalDuct is not yet lowered by the uniform cylindrical duct family".to_owned(),
                });
            }
            if !duct.tone_holes.is_empty() {
                return Err(LoweringError::Invalid {
                    item: scope,
                    detail: "ViscothermalDuct with tone_holes is not yet lowered by the uniform cylindrical duct family".to_owned(),
                });
            }
            if duct.wall.is_some() {
                return Err(LoweringError::Invalid {
                    item: scope,
                    detail: "locally reacting duct wall is not yet lowered by the rigid cylindrical duct family".to_owned(),
                });
            }
            if !(seg.radius_m.is_finite()
                && seg.radius_m > 0.0
                && seg.length_m.is_finite()
                && seg.length_m > 0.0)
            {
                return Err(LoweringError::Invalid {
                    item: scope,
                    detail: "ViscothermalDuct radius_m and length_m must be positive finite".to_owned(),
                });
            }
            let area = PI * seg.radius_m * seg.radius_m;
            let (end_cond_flag, l_eff, f1) = match duct.termination {
                fs_scenario::WaveguideEnd::Closed => (1.0, seg.length_m, c_air / (4.0 * seg.length_m)),
                fs_scenario::WaveguideEnd::UnflangedOpen => {
                    let le = seg.length_m + 0.6133 * seg.radius_m;
                    (0.0, le, c_air / (2.0 * le))
                }
                fs_scenario::WaveguideEnd::FlangedOpen => {
                    let le = seg.length_m + (8.0 / (3.0 * PI)) * seg.radius_m;
                    (0.0, le, c_air / (2.0 * le))
                }
            };
            let inertance = rho_air * l_eff / area;
            let omega1 = 2.0 * PI * f1;
            let thermal_factor = 1.0 + (DRY_AIR_GAMMA - 1.0) / DRY_AIR_PRANDTL.sqrt();
            let resistance = (2.0 * rho_air * seg.length_m / (area * seg.radius_m))
                * (0.5 * nu_air * omega1).sqrt()
                * thermal_factor;

            let mut params = BTreeMap::from([
                (
                    "acoustic_inertance_kg_m4".to_owned(),
                    (inertance, ACOUSTIC_INERTANCE_DIMS),
                ),
                (
                    "viscothermal_resistance".to_owned(),
                    (resistance, ACOUSTIC_RESISTANCE_DIMS),
                ),
            ]);
            if let Some(n_modes) = duct_mode_count
                && n_modes >= 2
            {
                params.insert("mode_count".to_owned(), (n_modes as f64, Dims::NONE));
                params.insert("fundamental_frequency_hz".to_owned(), (f1, FREQUENCY_DIMS));
                params.insert("end_condition".to_owned(), (end_cond_flag, Dims::NONE));
                params.insert("viscothermal_sqrt_scaling".to_owned(), (1.0, Dims::NONE));
            }
            members.push(AcousticMemberSpec {
                name: "duct".to_owned(),
                family: "duct".to_owned(),
                material_card: None,
                parameters: params,
                coupled_to: cavity_member_name,
            });
        }

        if members.is_empty() {
            return Err(LoweringError::Invalid {
                item: scope,
                detail: "AcousticAssembly requires at least one physical resonator (string, duct, plate, soundboard, body_modes, or cavity)".to_owned(),
            });
        }

        Ok(Self {
            name,
            sample_rate_hz: assembly.sample_rate_hz,
            ambient_temperature_k: assembly.ambient.temperature_k,
            ambient_pressure_pa: assembly.ambient.pressure_pa,
            members,
        })
    }

    /// Translate a typed [`fs_scenario::AcousticAssembly`] into a lowering-ready
    /// [`AcousticAssemblySpec`] using declared resonator mode counts (lumped
    /// fundamental for ducts; use [`Self::from_acoustic_assembly_with_duct_modes`]
    /// to request multi-mode standing-wave duct `ModalBank` lowering).
    pub fn from_acoustic_assembly(
        name: impl Into<String>,
        assembly: &fs_scenario::AcousticAssembly,
    ) -> Result<Self, LoweringError> {
        Self::from_acoustic_assembly_with_duct_modes(name, assembly, None)
    }
}

