//! Two mechanical contacts on a pinned, tensioned Euler–Bernoulli span.

use super::{BowedStringCard, CancelGate, ReciprocalStringError, interior, invalid, poll};
use super::{static_green_m_n, unit_shape};
use fs_ports::PortKind;
use fs_system::elements::ModalBank;

/// Lower a uniform span and two distinct interior fractions into one component.
/// Both transverse forces [N] act on the same modes. Ports p0 and p1 return
/// their work-conjugate midpoint velocities [m/s] in the supplied order.
/// Positive retained modal loss also requires a temperature on the heat port.
///
/// The first N coordinates carry the card's dispersive standing waves. Two
/// lossless coordinates realize the omitted static flexibility at the first
/// omitted frequency. Specifically, for residual G = L Lᵀ, unit masses with
/// stiffness ω² and port map ω L contribute G at DC. This keeps the full
/// cross compliance even near a pin. The tail approximates response only
/// well below that pole. Resolve the excitation band in N and the step size
/// before using contact transients. No moving ends or contact law here.
///
/// # Errors
/// Refuses invalid cards, stations, cancellation, unrepresentable modes or
/// a numerically unresolved positive-definite residual.
pub fn pinned_guide(
    card: &BowedStringCard,
    [x, y]: [f64; 2],
    gate: &CancelGate,
) -> Result<ModalBank, ReciprocalStringError> {
    poll(gate)?;
    card.validate().map_err(|_| invalid("invalid guide span"))?;
    if !interior(x) || !interior(y) || x == y {
        return Err(invalid("guide contacts must be distinct and interior"));
    }
    let n = card.mode_count;
    let m = n + 2;
    let mut phi = vec![0.0; 2 * m];
    let mut stiffness = Vec::with_capacity(m);
    let mut damping = vec![0.0; m];
    let green = |a, b| static_green_m_n(card, a, b);
    let mut g = [green(x, x), 0.0, green(x, y), green(y, y)];
    for i in 0..=n {
        poll(gate)?;
        let omega = card.mode_omega_rad_s(i + 1);
        let k = omega * omega;
        if !k.is_finite() || k <= 0.0 {
            return Err(invalid("unrepresentable guide stiffness"));
        }
        stiffness.push(k);
        if i == n {
            let l = fs_la::factor::cholesky(&g, 2)
                .map_err(|_| invalid("unresolved guide residual compliance"))?;
            stiffness.push(k);
            phi[n] = omega * l.l(0, 0);
            phi[m + n] = omega * l.l(1, 0);
            phi[m + n + 1] = omega * l.l(1, 1);
            break;
        }
        damping[i] = 2.0 * omega * card.zetas[i];
        let shape = |s| unit_shape(i, s, card.length_m, card.linear_density_kg_m);
        let (a, b) = (shape(x), shape(y));
        phi[i] = a;
        phi[m + i] = b;
        g[0] -= a * a / k;
        g[2] -= a * b / k;
        g[3] -= b * b / k;
    }
    ModalBank::new(
        PortKind::MechanicalForceVelocity,
        vec![1.0; m],
        stiffness,
        damping,
        phi,
    )
    .map_err(|_| invalid("nonpassive or unrepresentable guide modes"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use fs_exec::{Budget, Cx, ExecMode, StreamKey};
    use fs_ports::component::{Component, Proposal};

    const TAPS: [f64; 2] = [7.0 / 16.0, 0.5];
    const DT: f64 = 1e-6;

    fn span(ei: f64, n: usize) -> BowedStringCard {
        BowedStringCard {
            length_m: 16.0 * 0.007506,
            tension_n: 40.0,
            linear_density_kg_m: 0.004,
            bending_stiffness_n_m2: ei,
            viscous_bending_n_m2_s: 0.0,
            mode_count: n,
            zetas: vec![0.0; n],
            sample_rate_hz: 1_000_000,
        }
    }

    fn compliance(bank: &ModalBank, sign: f64) -> f64 {
        let (a, b) = bank.participation().split_at(bank.mode_count());
        (0..a.len())
            .map(|i| (a[i] + sign * b[i]).powi(2) / bank.stiffnesses()[i])
            .sum()
    }

    fn pulse(phase: f64) -> f64 {
        (core::f64::consts::PI * phase.clamp(0.0, 1.0))
            .sin()
            .powi(2)
    }

    // Stream a unit pulse and check the power identity even after release.
    fn drive(bank: &ModalBank, load: [f64; 2], width: usize) -> (f64, Vec<[f64; 2]>) {
        let gate = CancelGate::new_clock_free();
        let pool = fs_alloc::ArenaPool::new(fs_alloc::ArenaConfig::default());
        pool.scope(|arena| {
            let key = StreamKey {
                seed: 0,
                kernel_id: 1,
                tile: 0,
                iteration: 0,
            };
            let cx = Cx::new(&gate, arena, key, Budget::INFINITE, ExecMode::Deterministic);
            let (mut old, mut new) = (bank.zero_state(), bank.zero_state());
            let mut work = 0.0;
            let mut trace = Vec::new();
            for i in 0..=256 {
                let force = load.map(|a| a * pulse((i as f64 + 0.5) / width as f64));
                let mut flow = [0.0; 2];
                let proposal = bank
                    .propose(&old, DT, &force, &mut new, &mut flow, &cx)
                    .unwrap();
                assert!(matches!(proposal, Proposal::Step(_)));
                work += DT * (force[0] * flow[0] + force[1] * flow[1]);
                assert!((work - bank.stored_energy_j(&new).unwrap()).abs() < 1e-15);
                trace.push(flow);
                core::mem::swap(&mut old, &mut new);
            }
            (work, trace)
        })
    }

    // Independent finite beam. D = tridiag(-1,2,-1) on interior nodes,
    // K = (T/h)D + (EI/h³)D². Squaring D enforces zero end moments.
    // Static Cholesky and staggered central differences share this K.
    fn finite_beam(card: &BowedStringCard, cells: usize, sign: f64) -> [f64; 2] {
        let n = cells - 1;
        let h = card.length_m / cells as f64;
        let (t, b) = (card.tension_n / h, card.bending_stiffness_n_m2 / h.powi(3));
        let mut k = vec![0.0; n * n];
        for i in 0..n {
            for j in 0..n {
                k[i * n + j] = match i.abs_diff(j) {
                    0 if i == 0 || i + 1 == n => 2.0 * t + 5.0 * b,
                    0 => 2.0 * t + 6.0 * b,
                    1 => -t - 4.0 * b,
                    2 => b,
                    _ => 0.0,
                };
            }
        }
        let [a, z] = TAPS.map(|x| (x * cells as f64) as usize - 1);
        let mut f = vec![0.0; n];
        f[a] = 1.0;
        f[z] = sign;
        let mut equilibrium = f.clone();
        fs_la::factor::cholesky(&k, n)
            .unwrap()
            .solve(&mut equilibrium);
        let mass = card.linear_density_kg_m * h;
        let dt = 0.5 * DT;
        assert!(dt * dt * (4.0 * t + 16.0 * b) < 4.0 * mass);
        let (mut q, mut v) = (vec![0.0; n], vec![0.0; n]);
        let mut work = 0.0;
        for step in 0..512 {
            let p = pulse(step as f64 / 512.0);
            for (i, row) in k.chunks_exact(n).enumerate() {
                let restoring: f64 = row.iter().zip(&q).map(|(a, x)| a * x).sum();
                let dv = dt * (p * f[i] - restoring) / mass;
                work += dt * p * f[i] * (v[i] + 0.5 * dv);
                v[i] += dv;
            }
            for i in 0..n {
                q[i] += dt * v[i];
            }
        }
        [equilibrium[a] + sign * equilibrium[z], work]
    }

    #[test]
    fn g1_common_and_opposed_beam_compliance_and_pulse_work() {
        let card = span(3.6e-4, 48);
        let bank = pinned_guide(&card, TAPS, &CancelGate::new_clock_free()).unwrap();
        for sign in [1.0, -1.0] {
            let reference = [compliance(&bank, sign), drive(&bank, [1.0, sign], 256).0];
            let coarse = finite_beam(&card, 64, sign);
            let fine = finite_beam(&card, 128, sign);
            for i in 0..2 {
                let error = (fine[i] - reference[i]).abs();
                assert!(error < 0.01 * reference[i], "{sign} {fine:?} {reference:?}");
                assert!(error < 0.4 * (coarse[i] - reference[i]).abs());
            }
        }
    }

    #[test]
    fn g3_flexible_travelling_pulse_and_reciprocity() {
        let card = span(0.0, 512);
        let bank = pinned_guide(&card, TAPS, &CancelGate::new_clock_free()).unwrap();
        let d = (TAPS[1] - TAPS[0]) * card.length_m;
        let exact = d * (1.0 - d / card.length_m) / card.tension_n;
        assert!((compliance(&bank, -1.0) - exact).abs() < 1e-12 * exact);
        let (_, left) = drive(&bank, [1.0, 0.0], 128);
        let (_, right) = drive(&bank, [0.0, 1.0], 128);
        let c = card.wave_speed_m_s();
        let impedance = card.linear_density_kg_m * c;
        // Before the first end reflection the two travelling waves split F equally.
        for i in 0..left.len() {
            let phase = ((i as f64 + 0.5) * DT - d / c) / (128.0 * DT);
            assert!((left[i][1] - right[i][0]).abs() < 1e-12);
            assert!((2.0 * impedance * left[i][1] - pulse(phase)).abs() < 0.01);
        }
    }

    #[test]
    fn g0_near_pin_tail_and_admission() {
        let mut card = span(3.6e-4, 4);
        let gate = CancelGate::new_clock_free();
        let [x, y] = [0.002, 0.0645];
        let bank = pinned_guide(&card, [x, y], &gate).unwrap();
        let g = |a, b| static_green_m_n(&card, a, b);
        let exact = g(x, x) + g(y, y) - 2.0 * g(x, y);
        assert!((compliance(&bank, -1.0) - exact).abs() < 1e-12 * exact);
        assert!(pinned_guide(&card, [x, x], &gate).is_err());
        assert!(pinned_guide(&card, [0.0, y], &gate).is_err());
        card.zetas[0] = -0.1;
        assert!(pinned_guide(&card, TAPS, &gate).is_err());
        card.zetas[0] = 0.1;
        assert!(pinned_guide(&card, TAPS, &gate).unwrap().has_heat());
        gate.request();
        assert!(pinned_guide(&card, TAPS, &gate).is_err());
    }
}
