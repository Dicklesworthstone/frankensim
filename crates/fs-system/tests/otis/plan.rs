//! The catch's constants and hand calculations (O3b), shared by fs-system's `pawl_catch` and
//! fs-runtime's `elevator` test (`#[path]`, as fs-couple's `eddy_enthalpy` shares fs-em's
//! `common`), so that both check one plan.

use fs_dcontact::hunt_crossley_loss_from_restitution;

pub const G_M_S2: f64 = 9.806_65;
/// A36 steel (`steel-a36-onlinemetals-reference`, the OnlineMetals guide): density
/// [kg/m^3], Young's modulus [Pa] and Poisson's ratio, as the card gives them. The platform,
/// the pawl, the plates, the stops and the fitting are its boxes.
pub const A36: [f64; 3] = [7_805.733_128_277_28, 199_947_961_501.882_48, 0.26];
/// The platform's box [m], and its mass `density * volume`, in the lowering's order.
pub const PLATFORM_M: [f64; 3] = [0.1, 0.05, 0.05];
pub const MASS_KG: f64 = A36[0] * (PLATFORM_M[0] * PLATFORM_M[1] * PLATFORM_M[2]);
/// The rail's shoes press with `N`, at which the Katsivardi 2025 card's one measured point
/// (PLA on a dry metal plate, `N = 5 N`, `0.0025 m/s`) gives `mu_s` and `mu_k`.
pub const NORMAL_N: f64 = 5.0;
pub const MU_S: f64 = 0.371;
pub const MU_K: f64 = 0.195;
/// Pivot to tip and pivot to heel [m].
pub const ARM_M: f64 = 0.02;
pub const HEEL_M: f64 = 0.005;
/// The pawl's box [m], centred on its pivot, its first side along the pin, and its inertia
/// about the pin `density * V (ly^2 + lz^2) / 12`, in the lowering's order.
pub const PAWL_M: [f64; 3] = [0.011_82, 0.04, 0.004];
pub const PAWL_KG_M2: f64 = A36[0]
    * (PAWL_M[0] * PAWL_M[1] * PAWL_M[2] * (PAWL_M[1] * PAWL_M[1] + PAWL_M[2] * PAWL_M[2]) / 12.0);
pub const LEAF_N_M_RAD: f64 = 0.05;
/// The turn at the cut and at the stop, where the tip is straight below the pivot [rad].
pub const RETRACTED: f64 = 0.6;
pub const STRUT: f64 = 0.3;
/// The plates span from `INNER_M` beside the pivot's line, on the side the tip comes from, to
/// `OUTER_M` past it, with a band `DEPTH_M` deep.
pub const INNER_M: f64 = 2.0e-3;
pub const OUTER_M: f64 = 5.0e-3;
pub const DEPTH_M: f64 = 3.0e-4;
/// The first plate's top below the tip at the cut, and the pitch of the plates [m].
pub const FIRST_M: f64 = 2.0e-4;
pub const PITCH_M: f64 = 2.5e-3;
pub const TEETH: usize = 4;
/// A plate's and a stop's Hertz law from declared modelling choices, no source: the tip's
/// radius `R*` [m], and a restitution at an approach speed [m/s] (a plate's near the 0.18 m/s
/// it is struck at, a stop's at the heel's 0.4 m/s at the strut, nearly plastic).
pub const TOOTH_LAW: [f64; 3] = [5.0e-3, 0.8, 0.18];
pub const STOP_LAW: [f64; 3] = [0.5, 0.05, 0.4];
/// The rope's modulus [Pa] (8.1e6 psi, the rope card's) on its metallic area `METALLIC d^2`,
/// its diameter and length [m], the fitting's box [m] (the rope's mass, lumped), and its tie on
/// the pawl from the pivot [m].
pub const ROPE_PA: f64 = 8.1e6 * 6_894.757_293_168_361;
pub const METALLIC: f64 = 0.357;
pub const ROPE_M: [f64; 2] = [3.0e-3, 1.05];
pub const FITTING_M: [f64; 3] = [0.02, 0.02, 0.008];
pub const LEVER_M: f64 = 5.0e-3;
/// A binary step (2^-20 s), so that the cut, after 32 of them, ends a step at `dt / 2` too.
pub const DT_S: f64 = 1.0 / 1_048_576.0;
pub const CUT_S: f64 = 32.0 * DT_S;
/// The release's RK4 steps in a step.
pub const SUBSTEPS: usize = 100;
/// A run's events: the rail's break-away, the tip's entry into the plates' span, then the first
/// change of each gap's contact from its start, open or closed: the stop (`2`), the plates, the
/// retract stop (the pawl leaves it) and the rope (slack).
pub const EVENTS: usize = 5 + TEETH;
pub const RETRACT: usize = 3 + TEETH;
pub const ROPE: usize = 4 + TEETH;
/// Steps of the reference's quadrature; half as many give its error.
pub const QUADRATURE: usize = 16_000;

/// The tip from the pivot at the turn `theta` [m]: beside it (towards the retracted side) and up.
pub fn tip(theta: f64) -> [f64; 2] {
    let (sin, cos) = (theta - STRUT).sin_cos();
    [ARM_M * sin, -ARM_M * cos]
}

/// The height of plate `k`'s top, from the pivot at the cut [m].
pub fn top_m(k: usize) -> f64 {
    tip(RETRACTED)[1] - FIRST_M - PITCH_M * k as f64
}

/// A36 on A36: the effective modulus `1/((1 - nu^2)/E + (1 - nu^2)/E)` [Pa].
pub fn e_star() -> f64 {
    let [_, e, nu] = A36;
    1.0 / ((1.0 - nu * nu) / e + (1.0 - nu * nu) / e)
}

/// The Hertz stiffness `(4/3) E* sqrt(R*)` [N/m^1.5] and the Hunt-Crossley loss [s/m] of a law
/// `[R*, e, v0]`, in the lowering's order.
pub fn hertz([radius_m, restitution, speed_m_s]: [f64; 3]) -> [f64; 2] {
    let chi = hunt_crossley_loss_from_restitution(restitution, speed_m_s).unwrap();
    [(4.0 / 3.0) * e_star() * radius_m.sqrt(), chi]
}

/// The peak of a smooth series sampled at equal steps: the parabola through its largest sample
/// and the two beside it.
pub fn vertex(y: &[f64]) -> f64 {
    let i = (1..y.len() - 1)
        .max_by(|&i, &j| y[i].total_cmp(&y[j]))
        .unwrap();
    let (a, b, c) = (y[i - 1], y[i], y[i + 1]);
    b + (c - a).powi(2) / (8.0 * (2.0 * b - a - c))
}

/// `w = v^2 / 2` against `delta`, `dw/d delta = (F - K delta^1.5 (1 + chi sqrt(2 w))) / M`, by
/// RK4 in `steps` steps over `span`, to `w = 0`: the deepest penetration and the peak load.
pub fn impact(force_n: f64, v0: f64, span: f64, steps: usize) -> [f64; 2] {
    let [k, chi] = hertz(TOOTH_LAW);
    let load = |d: f64, w: f64| k * d.powf(1.5) * (1.0 + chi * (2.0 * w.max(0.0)).sqrt());
    let slope = |d: f64, w: f64| (force_n - load(d, w)) / MASS_KG;
    let (h, mut d, mut w, mut loads) = (span / steps as f64, 0.0, 0.5 * v0 * v0, vec![0.0]);
    loop {
        let k1 = slope(d, w);
        let k2 = slope(d + 0.5 * h, w + 0.5 * h * k1);
        let k3 = slope(d + 0.5 * h, w + 0.5 * h * k2);
        let next = w + h / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + slope(d + h, w + h * k3));
        if next <= 0.0 {
            return [d + h * w / (w - next), vertex(&loads)];
        }
        (d, w) = (d + h, next);
        loads.push(load(d, w));
    }
}

/// The hand calculations.
pub struct Plan {
    pub accel_m_s2: f64,
    pub entry_s: f64,
    pub stop_s: f64,
    /// The plate the tip is above at entry.
    pub plate: usize,
    pub contact_s: f64,
    /// Deepest penetration [m], peak load [N] and the plate's heat at the arrest [J], with the
    /// quadrature's error of each.
    pub impact: [f64; 3],
    pub quadrature: [f64; 3],
}

/// The swing and the fall from `[t, theta, theta', s, s']`, the pawl free of the rope: `theta`
/// is `A cos(omega (t' - t) + phase)`, the fall is at `a`.
pub fn plan([t0, theta, rate, s0, u0]: [f64; 5]) -> Plan {
    let accel_m_s2 = G_M_S2 - MU_K * NORMAL_N / MASS_KG;
    let omega = (LEAF_N_M_RAD / PAWL_KG_M2).sqrt();
    let (amplitude, phase) = (theta.hypot(rate / omega), (-rate / omega).atan2(theta));
    let swing = |turn: f64| t0 + ((turn / amplitude).acos() - phase) / omega;
    let entry = STRUT + (INNER_M / ARM_M).asin();
    let entry_s = swing(entry);
    let fall = |t: f64| s0 + u0 * (t - t0) + 0.5 * accel_m_s2 * (t - t0).powi(2);
    let height = -fall(entry_s) + tip(entry)[1];
    let plate = (0..TEETH).find(|&k| height >= top_m(k)).unwrap();
    // The plates above it have the tip behind them, under their band.
    assert!((0..plate).all(|k| height < top_m(k) - DEPTH_M));
    let drop_m = -ARM_M - top_m(plate) - s0;
    let tau = (u0.mul_add(u0, 2.0 * accel_m_s2 * drop_m).sqrt() - u0) / accel_m_s2;
    let v0 = u0 + accel_m_s2 * tau;
    let [k, chi] = hertz(TOOTH_LAW);
    let free = (2.5 * MASS_KG * (chi * v0 - (chi * v0).ln_1p()) / (k * chi * chi)).powf(0.4);
    let reference = |force_n: f64, steps: usize| {
        let [deepest_m, peak_n] = impact(force_n, v0, 2.0 * free, steps);
        let heat_j = 0.5 * MASS_KG * v0 * v0 + force_n * deepest_m - k * deepest_m.powf(2.5) / 2.5;
        [deepest_m, peak_n, heat_j]
    };
    let [fine, coarse] = [QUADRATURE, QUADRATURE / 2].map(|n| reference(0.0, n)[0]);
    assert!(
        (fine - free).abs() <= (coarse - fine).abs(),
        "{fine} {coarse} {free}"
    );
    let weight = MASS_KG * accel_m_s2;
    let [fine, coarse] = [QUADRATURE, QUADRATURE / 2].map(|n| reference(weight, n));
    Plan {
        accel_m_s2,
        entry_s,
        stop_s: swing(STRUT),
        plate,
        contact_s: t0 + tau,
        impact: fine,
        quadrature: [0, 1, 2].map(|i| (coarse[i] - fine[i]).abs()),
    }
}

/// The platform hung at rest: the rope's stiffness [N/m], the fitting's mass [kg], the pawl's
/// turn on the retract stop, where the rope's torque meets the stop's and the leaf's (by
/// bisection) [rad], and the height above the pivot of the rope's face, at which the rope holds
/// the platform's weight [m].
pub fn hung(leaf: bool) -> [f64; 4] {
    let stiffness = ROPE_PA * METALLIC * ROPE_M[0] * ROPE_M[0] / ROPE_M[1];
    let (tension, spring) = (MASS_KG * G_M_S2, if leaf { LEAF_N_M_RAD } else { 0.0 });
    let [stop_k, _] = hertz(STOP_LAW);
    let torque = |theta: f64| {
        let (sin, cos) = (theta - RETRACTED).sin_cos();
        let stop = stop_k * (HEEL_M * sin).max(0.0).powf(1.5);
        (tension * LEVER_M - stop * HEEL_M) * cos - spring * theta
    };
    let (mut lo, mut hi) = (RETRACTED, RETRACTED + 1.0e-3);
    for _ in 0..64 {
        let mid = 0.5 * (lo + hi);
        if torque(mid) > 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let face_m = tension / stiffness + LEVER_M * (lo - RETRACTED).sin();
    let fitting_kg = A36[0] * (FITTING_M[0] * FITTING_M[1] * FITTING_M[2]);
    [stiffness, fitting_kg, lo, face_m]
}

/// The release, from the cut to the rope's slack.
pub struct Release {
    /// The step of the break-away, and the fraction of it at which the force the rail would
    /// hold, as step means, passes `mu_s N`.
    pub step: usize,
    pub fraction: f64,
    /// When the pawl leaves the retract stop and the rope goes slack, from the cut [s].
    pub leave_s: f64,
    pub slack_s: f64,
    /// At the first substep with the rope slack: its time, the turn and the fall with rates.
    pub end: [f64; 5],
}

/// The release by RK4 at `dt / SUBSTEPS`: the fitting falls under the rope and its weight, the
/// pawl turns under the rope, the stop and the leaf, and the platform is held until the first
/// step whose mean rope force (the mean of its step-end tensions: the rope is linear) puts the
/// rail's load past `mu_s N`, then slides at `mu_k N` from that step's start, as the `Slider`
/// decides.
pub fn release(dt: f64) -> Release {
    let [stiffness, fitting_kg, theta, face_m] = hung(true);
    let h = dt / SUBSTEPS as f64;
    let stop_law = hertz(STOP_LAW);
    // The fitting's fall, the platform's, the turn, each with its rate.
    let closure = |y: &[f64; 6]| face_m + y[2] - LEVER_M * (y[4] - RETRACTED).sin() - y[0];
    let slope = |y: &[f64; 6], slides: bool| -> [f64; 6] {
        let tension = stiffness * closure(y).max(0.0);
        let (sin, cos) = (y[4] - RETRACTED).sin_cos();
        let ([k, chi], press) = (stop_law, (HEEL_M * sin).max(0.0));
        let stop = k * press.powf(1.5) * (1.0 + chi * HEEL_M * cos * y[5]).max(0.0);
        let fall = G_M_S2 - (tension + MU_K * NORMAL_N) / MASS_KG;
        let fall = if slides { fall } else { 0.0 };
        let torque = (tension * LEVER_M - stop * HEEL_M) * cos - LEAF_N_M_RAD * y[4];
        let pulled = tension / fitting_kg + G_M_S2;
        [y[1], pulled, y[3], fall, y[5], torque / PAWL_KG_M2]
    };
    let advance = |y: &[f64; 6], slides: bool| -> [f64; 6] {
        let at = |k: &[f64; 6], by: f64| std::array::from_fn(|i| y[i] + by * k[i]);
        let k1 = slope(y, slides);
        let k2 = slope(&at(&k1, 0.5 * h), slides);
        let k3 = slope(&at(&k2, 0.5 * h), slides);
        let k4 = slope(&at(&k3, h), slides);
        std::array::from_fn(|i| y[i] + h / 6.0 * (k1[i] + 2.0 * (k2[i] + k3[i]) + k4[i]))
    };
    let load = |c0: f64, c1: f64| (MASS_KG * G_M_S2 - stiffness * 0.5 * (c0 + c1)).abs();
    let mut y = [0.0, 0.0, 0.0, 0.0, theta, 0.0];
    let (mut n, mut broke, mut leave_s) = (0, None, f64::NAN);
    let c0 = closure(&y);
    let (mut saved, mut before) = (y, [c0, load(c0, c0) - MU_S * NORMAL_N]);
    loop {
        let next = advance(&y, broke.is_some());
        n += 1;
        if broke.is_none() && n % SUBSTEPS == 0 {
            let c = closure(&next);
            let over = load(before[0], c) - MU_S * NORMAL_N;
            if over > 0.0 {
                broke = Some((n / SUBSTEPS, before[1] / (before[1] - over)));
                (y, n) = (saved, n - SUBSTEPS);
                continue;
            }
            (saved, before) = (next, [c, over]);
        }
        let t = n as f64 * h;
        let cross = |old: f64, new: f64| t - h * new / (new - old);
        let (old, new) = ((y[4] - RETRACTED).sin(), (next[4] - RETRACTED).sin());
        if leave_s.is_nan() && new <= 0.0 && old > 0.0 {
            leave_s = cross(old, new);
        }
        let (old, new) = (closure(&y), closure(&next));
        if new <= 0.0 {
            let (step, fraction) = broke.unwrap();
            let end = [t, next[4], next[5], next[2], next[3]];
            let slack_s = cross(old, new);
            return Release {
                step,
                fraction,
                leave_s,
                slack_s,
                end,
            };
        }
        y = next;
    }
}

/// What a run at one step length shows: its events; the deepest penetration, the peak load and
/// the plate's heat at the arrest; the largest penetration sampled and the tip's longest move in
/// a step [m]; before the cut, the platform's and the fitting's fastest speeds [m/s], the pawl's
/// largest turn off its rest [rad] and the rail's largest heat [J]; the fitting's fall past the
/// platform's at the arrest [m], and the arrest's step.
#[derive(Default)]
pub struct Run {
    pub events: [Option<usize>; EVENTS],
    pub arrest: Option<usize>,
    pub impact: [f64; 3],
    pub deepest_m: f64,
    pub travel_m: f64,
    pub held: [f64; 4],
    pub gain_m: f64,
}

/// The kernel's step is second order: its error at `dt / 2` is a third of the change from `dt`.
/// The reference may change between the two by its own error too.
pub fn second_order(runs: [(&Plan, &Run); 2]) {
    let names = ["deepest penetration [m]", "peak load [N]", "plate heat [J]"];
    for (i, name) in names.iter().enumerate() {
        let [(plan_x, x), (plan_y, y)] = runs.map(|(plan, run)| (plan.impact[i], run.impact[i]));
        let allowed = (x - y).abs() + runs[1].0.quadrature[i] + (plan_x - plan_y).abs();
        assert!(
            (y - plan_y).abs() <= allowed,
            "{name}: {x} and {y} against {plan_y}"
        );
        println!("{name}: {x:.9e} at dt, {y:.9e} at dt/2, {plan_y:.9e} by hand");
    }
}
