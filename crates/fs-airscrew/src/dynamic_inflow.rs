//! Uniform axial dynamic inflow with an explicit apparent-air-mass state.
//!
//! Carpenter–Fridovich's normal-flow model is
//! `m_a dv_i/dt = T - 2 rho A v_i (V + v_i)`, with
//! `m_a = (8/3) rho R^3`. See Chen and Hindson, NASA TM-88327,
//! equation (1), <https://ntrs.nasa.gov/citations/19870015049>.
//! The coefficient is the potential-flow apparent mass of a normal disk,
//! not a fitted time constant or additional rigid-aircraft mass.
//! Positive `v_i` increases the oncoming relative flow seen by the blades;
//! the corresponding physical air impulse opposes aircraft thrust.
//! An optional generalized wake force `e` enters as `T + e` and exchanges
//! power `e v_i` with another owner. It does not change the blade thrust or
//! torque reported by the original section law.
//!
//! This is a declared UNIFORM-disk model. Blade forces reuse the native
//! section law and radial quadrature at the current induced velocity;
//! they are never obtained by solving a steady BEMT problem and delaying
//! its answer. Uniform disk momentum replaces the steady annular Prandtl
//! closure, so their steady radial distributions are different. No blade
//! unsteadiness, azimuthal harmonics, skew wake, swirl, moving-wake geometry
//! or historical validation is supplied. Reverse throughflow needs
//! [`AxialFlow::Any`]; the default law refuses it.

use fs_math::det;

use super::{MAX_BRAKING_INDUCTION, Refusal, RotorInput, StationProblem, refuse};

const MAX_MIDPOINT_ITERS: usize = 80;
const MIDPOINT_REL_TOL: f64 = 1.0e-13;
const MAX_BRACKET_EXPANSIONS: usize = 24;

/// Mean and first spatial harmonics with physical modal air inertia.
pub mod first_harmonic;

/// The axial flows over which the disk's momentum law is stated.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum AxialFlow {
    /// A normal slipstream: head flow, with braking induction up to `0.4 V`. Any other flow is refused.
    #[default]
    Normal,
    /// Every head and tail flow, with the blades turning either way. With `a = -v_i / V`, the share of
    /// the oncoming flow that the disk takes out, momentum theory `T = 2 rho A v_i |V + v_i|` holds on
    /// both sides of `0.348 < a < 1.333`. Inside that range the wake is not carried away from the disk
    /// and momentum theory fails; there the induced velocity is Johnson's baseline curve through measured
    /// rotors in axial descent, `v_i/v_h = b x + c x^2 + d x^3` in `x = V/v_h` from -1.5 to -2.1, with
    /// `v_h^2 = T / (2 rho A)` (NASA/TP-2005-213477, table 3 step 2.2 and table 4 points A and B, at zero
    /// edgewise speed).
    /// A braking head flow is the same flow seen from the other side.
    ///
    /// That curve is a mean: the flow it stands for is unsteady. It leaves out the report's added
    /// vortex-ring increment, whose falling branch gives several inductions for one thrust.
    Any,
}

/// `b`, `c`, `d` of the measured curve: momentum theory's value and slope at A (`x = -1.5`), its value
/// at B (`x = -2.1`).
const DESCENT_CUBIC: [f64; 3] = [
    2.961_179_201_998_940_2,
    6.081_572_269_331_921,
    2.145_709_274_962_492_4,
];
/// `a = -v_i / V` at A, on momentum theory's descent branch, and at B, on its windmill branch.
const DESCENT_SHARES: [f64; 2] = [4.0 / 3.0, 0.347_544_661_013_503_56];

/// Constant-density uniform disk, with SI geometry and physical air inertia.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct UniformAxialInflow {
    radius_m: f64,
    density_kg_m3: f64,
    area_m2: f64,
    apparent_mass_kg: f64,
    flow: AxialFlow,
    finite_blades: bool,
}

/// Continuous axial momentum balance at one stored induced velocity.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct InflowRate {
    /// `dv_i/dt` [m/s²].
    pub acceleration_mps2: f64,
    /// Advected axial momentum per unit time `2 rho A v_i (V+v_i)` [N].
    pub momentum_flux_n: f64,
}

/// Actual section loads and wake acceleration at the same physical state.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RotorEvaluation {
    /// Thrust along the positive disk axis [N], without sign clipping.
    pub thrust_n: f64,
    /// Required torque in the positive blade-spin convention [N m].
    pub torque_nm: f64,
    /// Wake momentum balance; a nonzero rate is a physical transient.
    pub inflow: InflowRate,
}

/// Implicit-midpoint wake step using the accepted midpoint thrust.
/// Blade-induced work is thrust times INDUCED velocity, not total shaft work.
/// External wake work is an independent power transfer at that same velocity.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct InflowStep {
    /// Accepted disk-induced velocity [m/s].
    pub induced_mps: f64,
    /// Arithmetic midpoint used by the implicit wake flux [m/s].
    pub midpoint_induced_mps: f64,
    /// Blade impulse into the induced-flow coordinate [N s]; the physical
    /// air reaction is opposite the positive aircraft-thrust direction.
    pub thrust_impulse_ns: f64,
    /// External generalized force times duration [N s], positive into the
    /// induced-flow coordinate; zero for steps without an external load.
    pub external_impulse_ns: f64,
    /// Momentum transported out of this reduced wake state [N s].
    pub transport_impulse_ns: f64,
    /// `m_a Δv_i - thrust_impulse - external_impulse + transport_impulse` [N s].
    pub momentum_residual_ns: f64,
    /// Apparent-fluid kinetic energy before this step [J].
    pub kinetic_before_j: f64,
    /// Apparent-fluid kinetic energy after this step [J].
    pub kinetic_after_j: f64,
    /// Accepted midpoint thrust times midpoint induced velocity times duration [J].
    pub induced_work_j: f64,
    /// External force times the same midpoint induced velocity and duration [J].
    /// Positive work enters the wake; zero for steps without an external load.
    pub external_work_j: f64,
    /// Work carried by the modeled momentum flux [J].
    pub transport_work_j: f64,
    /// Stored-energy change minus blade-induced and external work, plus
    /// transport work [J].
    pub energy_residual_j: f64,
}

/// Coupled blade/wake step with actual section loads at the accepted midpoint.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CoupledRotorStep {
    /// Accepted induction and its physical momentum, storage and work accounts.
    pub inflow: InflowStep,
    /// Signed midpoint thrust along the positive disk axis [N].
    pub thrust_n: f64,
    /// Signed midpoint required torque in the positive blade-spin convention [N m].
    pub torque_nm: f64,
}

fn invalid(message: &str) -> Refusal {
    refuse(
        "dynamic-inflow-invalid",
        message.into(),
        "supply finite constant-density normal axial flow and a matching physical rotor",
    )
}

fn nonconverged(message: &str) -> Refusal {
    refuse(
        "dynamic-inflow-nonconvergence",
        message.into(),
        "reduce the timestep or supply a section/wake model covering this operating point",
    )
}

impl UniformAxialInflow {
    /// Prepare the physical disk area and its apparent air mass.
    ///
    /// # Errors
    /// `dynamic-inflow-invalid` for nonpositive/nonfinite or overflowing data.
    pub fn new(radius_m: f64, density_kg_m3: f64) -> Result<Self, Refusal> {
        let area_m2 = core::f64::consts::PI * radius_m * radius_m;
        let apparent_mass_kg = (8.0 / 3.0) * density_kg_m3 * radius_m * radius_m * radius_m;
        if ![radius_m, density_kg_m3, area_m2, apparent_mass_kg]
            .into_iter()
            .all(|x| x.is_finite() && x > 0.0)
        {
            return Err(invalid("invalid radius, density, area or apparent mass"));
        }
        Ok(Self {
            radius_m,
            density_kg_m3,
            area_m2,
            apparent_mass_kg,
            flow: AxialFlow::Normal,
            finite_blades: false,
        })
    }

    /// The same disk with its momentum law stated over `flow`.
    #[must_use]
    pub const fn over(self, flow: AxialFlow) -> Self {
        Self { flow, ..self }
    }

    /// The same disk driven by as many blades as the rotor has. Without this every section meets the disk's mean
    /// induced velocity, as if the blades were innumerable, and the tips carry full load. With it a section meets that
    /// velocity divided by Prandtl's tip and root factor, the one `bemt_solve` uses. The blades' extra work goes
    /// into their tip vortices: it is part of the shaft's work and never of the wake's.
    #[must_use]
    pub const fn finite_blades(self) -> Self {
        Self {
            finite_blades: true,
            ..self
        }
    }

    /// Fixed density [kg/m³]. It must not change while this wake is advanced.
    #[must_use]
    pub fn density_kg_m3(self) -> f64 {
        self.density_kg_m3
    }

    /// Disk swept area `pi * R^2` [m^2].
    #[must_use]
    pub fn area_m2(self) -> f64 {
        self.area_m2
    }

    /// Apparent normal air mass [kg], excluded from carrier mass/inertia.
    #[must_use]
    pub fn apparent_mass_kg(self) -> f64 {
        self.apparent_mass_kg
    }

    pub(crate) const fn flow(self) -> AxialFlow {
        self.flow
    }

    /// The disk's axial momentum flux [N] at one induced velocity: the thrust it holds in steady flow.
    fn momentum_flux_n(self, axial_mps: f64, induced_mps: f64) -> f64 {
        let normal =
            2.0 * self.density_kg_m3 * self.area_m2 * induced_mps * (axial_mps + induced_mps);
        if self.flow == AxialFlow::Normal {
            return normal;
        }
        let share = -induced_mps / axial_mps;
        let [share_a, share_b] = DESCENT_SHARES;
        if share > share_b && share < share_a {
            // `v_i / V = b + c x + d x^2`, solved for the root between A and B; then `T = 2 rho A (V/x)^2`.
            let [b, c, d] = DESCENT_CUBIC;
            let x = (-c - det::sqrt(c * c - 4.0 * d * (b + share))) / (2.0 * d);
            let hover = axial_mps / x;
            return (2.0 * self.density_kg_m3 * self.area_m2 * hover * hover).copysign(induced_mps);
        }
        normal.abs().copysign(induced_mps)
    }

    /// Whether the disk's own law covers this flow.
    pub(crate) fn admit(self, axial_mps: f64, induced_mps: f64) -> Result<(), Refusal> {
        match self.flow {
            AxialFlow::Normal => self.admit_flow(axial_mps, induced_mps),
            AxialFlow::Any if axial_mps.is_finite() && induced_mps.is_finite() => Ok(()),
            AxialFlow::Any => Err(invalid("nonfinite flow")),
        }
    }

    /// Whether the disk has a normal slipstream, whatever flow its law covers.
    pub(crate) fn admit_flow(self, axial_mps: f64, induced_mps: f64) -> Result<(), Refusal> {
        if !axial_mps.is_finite() || !induced_mps.is_finite() || axial_mps < 0.0 {
            return Err(invalid(
                "nonfinite flow or reversed incident axial velocity",
            ));
        }
        if induced_mps < -MAX_BRAKING_INDUCTION * axial_mps {
            return Err(refuse(
                "dynamic-inflow-wake-domain",
                "wake is outside the normal-flow branch (braking induction exceeds 0.4)".into(),
                "reduce the timestep if the transient overshot; otherwise supply an applicable wake model",
            ));
        }
        Ok(())
    }

    /// Evaluate the continuous wake momentum equation for a declared thrust.
    /// Signed thrust and moderate braking are retained without clamping.
    ///
    /// # Errors
    /// `dynamic-inflow-invalid` or `dynamic-inflow-wake-domain`.
    pub fn rate(
        self,
        axial_mps: f64,
        induced_mps: f64,
        thrust_n: f64,
    ) -> Result<InflowRate, Refusal> {
        self.admit(axial_mps, induced_mps)?;
        let momentum_flux_n = self.momentum_flux_n(axial_mps, induced_mps);
        let acceleration_mps2 = (thrust_n - momentum_flux_n) / self.apparent_mass_kg;
        if ![thrust_n, momentum_flux_n, acceleration_mps2]
            .into_iter()
            .all(f64::is_finite)
        {
            return Err(invalid("unrepresentable wake momentum equation"));
        }
        Ok(InflowRate {
            acceleration_mps2,
            momentum_flux_n,
        })
    }

    /// Integrate the SAME blade section force law used by `bemt_solve` at a
    /// stored, spatially uniform induction. No annular equilibrium is imposed. With [`Self::finite_blades`] each
    /// section meets that induction over Prandtl's factor.
    /// Prepared source tables use the actual induced section speed for Reynolds
    /// number, together with this wake's fixed density. A stopped blade retains
    /// the section law's drag and signed torque under axial throughflow; only
    /// exactly zero local relative velocity bypasses the section-law query.
    ///
    /// # Errors
    /// Native rotor/section admission, `dynamic-inflow-invalid`, or
    /// `dynamic-inflow-wake-domain`. Negative physical blade speed is refused.
    pub fn evaluate(
        self,
        input: &dyn RotorInput,
        axial_mps: f64,
        induced_mps: f64,
        omega_rad_s: f64,
    ) -> Result<RotorEvaluation, Refusal> {
        let rotor = input.geometry();
        rotor.admit()?;
        self.admit(axial_mps, induced_mps)?;
        if rotor.radius_m != self.radius_m
            || !omega_rad_s.is_finite()
            || (omega_rad_s < 0.0 && self.flow == AxialFlow::Normal)
        {
            return Err(invalid(
                "rotor radius mismatch or negative/nonfinite blade speed",
            ));
        }
        let root_ratio = input
            .hub_radius_ratio()
            .unwrap_or(rotor.stations[0].r_over_r * 0.8);
        if !root_ratio.is_finite() || root_ratio < 0.0 || root_ratio >= rotor.stations[0].r_over_r {
            return Err(invalid(
                "hub_radius_ratio must be finite, nonnegative, and strictly below first station r/R",
            ));
        }
        let root_radius = root_ratio * rotor.radius_m;
        let mut thrust_n = 0.0;
        let mut torque_nm = 0.0;
        for (index, station) in rotor.stations.iter().enumerate() {
            let radius = station.r_over_r * rotor.radius_m;
            let problem = StationProblem {
                rotor: input,
                station,
                index,
                rho: self.density_kg_m3,
                axial: axial_mps,
                tangential: omega_rad_s * radius,
                radius,
                root_radius,
            };
            let loads = if self.finite_blades {
                problem.finite_blade_loads(induced_mps)?
            } else {
                problem.section_loads(induced_mps)?
            };
            let width = if index == 0 {
                let high = if rotor.stations.len() == 1 {
                    1.0
                } else {
                    (rotor.stations[0].r_over_r + rotor.stations[1].r_over_r) / 2.0
                };
                (high - root_ratio) * rotor.radius_m
            } else {
                rotor.station_width_m(index)
            };
            thrust_n += loads.thrust * width;
            torque_nm += loads.torque * width;
        }
        if !torque_nm.is_finite() {
            return Err(invalid("unrepresentable integrated shaft torque"));
        }
        Ok(RotorEvaluation {
            thrust_n,
            torque_nm,
            inflow: self.rate(axial_mps, induced_mps, thrust_n)?,
        })
    }

    /// Advance blade forces and uniform wake together by implicit midpoint.
    ///
    /// Incident axial speed and blade spin are held over the step. The solver
    /// evaluates the original section law at each trial midpoint induction;
    /// it does not freeze a previously evaluated thrust. The accepted loads and
    /// wake accounts use the same midpoint. Normal-flow admission and source
    /// section domains remain authoritative, including at a stationary shaft.
    ///
    /// # Errors
    /// Native rotor/section and wake refusals, invalid duration, unrepresentable
    /// accounts, or `dynamic-inflow-nonconvergence` after bounded root search.
    pub fn step_rotor(
        self,
        input: &dyn RotorInput,
        induced_mps: f64,
        axial_mps: f64,
        omega_rad_s: f64,
        dt_s: f64,
    ) -> Result<CoupledRotorStep, Refusal> {
        self.step_rotor_checkpointed::<Refusal>(
            input,
            induced_mps,
            axial_mps,
            omega_rad_s,
            dt_s,
            || Ok(()),
        )
    }

    /// The same coupled step with caller-owned cancellation/budget checkpoints.
    ///
    /// Checkpoints run before solving, before residual evaluations, and before
    /// returning an accepted value. Callback errors propagate unchanged. Neither
    /// input state nor caller-owned output storage is mutated; successful steps
    /// allocate no heap storage. The callback and section provider own any work
    /// or allocation they perform themselves.
    ///
    /// # Errors
    /// The refusals of [`Self::step_rotor`] converted into `E`, or the exact
    /// error returned by `checkpoint`.
    pub fn step_rotor_checkpointed<E: From<Refusal>>(
        self,
        input: &dyn RotorInput,
        induced_mps: f64,
        axial_mps: f64,
        omega_rad_s: f64,
        dt_s: f64,
        checkpoint: impl FnMut() -> Result<(), E>,
    ) -> Result<CoupledRotorStep, E> {
        self.step_rotor_with_load_checkpointed(
            input,
            induced_mps,
            axial_mps,
            omega_rad_s,
            0.0,
            dt_s,
            checkpoint,
        )
    }

    /// Advance the original blade/wake equations with an external wake force.
    ///
    /// The finite signed `wake_load_n` is held over the step and enters
    /// `m_a dv_i/dt = T_blades + wake_load_n - 2 rho A v_i (V + v_i)`.
    /// Its impulse and work are reported separately from the actual blade
    /// thrust and induced work. Both use the accepted midpoint induction;
    /// no separate steady solve or delayed load is introduced. A zero load
    /// preserves [`Self::step_rotor`] bit for bit.
    ///
    /// # Errors
    /// The refusals of [`Self::step_rotor`], or `dynamic-inflow-invalid` for
    /// a nonfinite force or unrepresentable external work/impulse.
    pub fn step_rotor_with_load(
        self,
        input: &dyn RotorInput,
        induced_mps: f64,
        axial_mps: f64,
        omega_rad_s: f64,
        wake_load_n: f64,
        dt_s: f64,
    ) -> Result<CoupledRotorStep, Refusal> {
        self.step_rotor_with_load_checkpointed::<Refusal>(
            input,
            induced_mps,
            axial_mps,
            omega_rad_s,
            wake_load_n,
            dt_s,
            || Ok(()),
        )
    }

    /// The externally loaded coupled step with caller-owned checkpoints.
    ///
    /// Checkpoint locations and transactional behavior are those of
    /// [`Self::step_rotor_checkpointed`]; callback errors propagate unchanged.
    ///
    /// # Errors
    /// The refusals of [`Self::step_rotor_with_load`] converted into `E`, or
    /// the exact error returned by `checkpoint`.
    #[allow(clippy::too_many_arguments)]
    pub fn step_rotor_with_load_checkpointed<E: From<Refusal>>(
        self,
        input: &dyn RotorInput,
        induced_mps: f64,
        axial_mps: f64,
        omega_rad_s: f64,
        wake_load_n: f64,
        dt_s: f64,
        mut checkpoint: impl FnMut() -> Result<(), E>,
    ) -> Result<CoupledRotorStep, E> {
        checkpoint()?;
        if !dt_s.is_finite() || dt_s <= 0.0 {
            return Err(invalid("wake step duration must be positive finite").into());
        }
        if !wake_load_n.is_finite() {
            return Err(invalid("external wake force must be finite").into());
        }
        self.admit(axial_mps, induced_mps)?;
        let (after, midpoint, thrust_n, torque_nm) = self.solve_rotor_midpoint(
            input,
            induced_mps,
            axial_mps,
            omega_rad_s,
            wake_load_n,
            dt_s,
            &mut checkpoint,
        )?;
        let inflow = self.step_receipt(
            induced_mps,
            axial_mps,
            thrust_n,
            wake_load_n,
            dt_s,
            midpoint,
            after,
        )?;
        checkpoint()?;
        Ok(CoupledRotorStep {
            inflow,
            thrust_n,
            torque_nm,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn midpoint_residual(
        self,
        input: &dyn RotorInput,
        v_old: f64,
        v_rel: f64,
        omega: f64,
        wake_load_n: f64,
        dt_s: f64,
        v_mid: f64,
    ) -> Result<(f64, f64, f64), Refusal> {
        let loads = self.evaluate(input, v_rel, v_mid, omega)?;
        let inertia_term = (2.0 * self.apparent_mass_kg / dt_s) * (v_mid - v_old);
        let residual = inertia_term + loads.inflow.momentum_flux_n - loads.thrust_n;
        // Retain the original arithmetic, including signed zero, when unloaded.
        let residual = if wake_load_n == 0.0 {
            residual
        } else {
            residual - wake_load_n
        };
        if !residual.is_finite() {
            return Err(invalid("unrepresentable coupled midpoint residual"));
        }
        Ok((residual, loads.thrust_n, loads.torque_nm))
    }

    #[allow(clippy::too_many_arguments)]
    fn solve_rotor_midpoint<E: From<Refusal>>(
        self,
        input: &dyn RotorInput,
        v_old: f64,
        v_rel: f64,
        omega: f64,
        wake_load_n: f64,
        dt_s: f64,
        checkpoint: &mut impl FnMut() -> Result<(), E>,
    ) -> Result<(f64, f64, f64, f64), E> {
        checkpoint()?;
        let (g_old, t_old, q_old) =
            self.midpoint_residual(input, v_old, v_rel, omega, wake_load_n, dt_s, v_old)?;
        let inv_inertia = 2.0 * self.apparent_mass_kg / dt_s;
        let scale0 = (t_old.abs() + inv_inertia * (v_old.abs() + 1.0))
            .max(1.0)
            .max(wake_load_n.abs());
        let tol = MIDPOINT_REL_TOL * scale0;
        if !tol.is_finite() {
            return Err(invalid("unrepresentable midpoint residual tolerance").into());
        }
        // Keep exact `tol` when local loads stay within `scale0`, while scaling with
        // local thrust/momentum flux/inertia when a step leaves a small `t_old` toward
        // large equilibrium loads (prevents false nonconvergence at 1-ULP resolution).
        let tol_at = |v_mid: f64, t_mid: f64| -> f64 {
            let flux_abs = self.momentum_flux_n(v_rel, v_mid).abs();
            let inertia_abs = (inv_inertia * (v_mid - v_old)).abs();
            MIDPOINT_REL_TOL * scale0.max(t_mid.abs()).max(flux_abs).max(inertia_abs)
        };
        if g_old.abs() <= tol_at(v_old, t_old) {
            return Ok((v_old, v_old, t_old, q_old));
        }

        // Use the exact held-total-force midpoint as the same O(dt^2) seed. A
        // rejected seed falls back to v_old without constructing a Refusal:
        // the coupled blade law may still have an admissible normal-flow root.
        let v_normal = -MAX_BRAKING_INDUCTION * v_rel;
        let v_min = match self.flow {
            AxialFlow::Normal => v_normal,
            AxialFlow::Any => f64::NEG_INFINITY,
        };
        let held_force = if wake_load_n == 0.0 {
            t_old
        } else {
            t_old + wake_load_n
        };
        let v_seed = self
            .held_midpoint(v_old, v_rel, held_force, dt_s)
            .and_then(|midpoint| {
                let after = midpoint + (midpoint - v_old);
                if !after.is_finite()
                    || !midpoint.is_finite()
                    || v_rel < 0.0
                    || after < v_normal
                    || midpoint < v_normal
                {
                    return None;
                }
                self.step_values(v_old, v_rel, t_old, wake_load_n, dt_s, midpoint, after)
                    .map(|s| s.midpoint_induced_mps)
            })
            .unwrap_or(v_old)
            .max(v_min);

        let mut prev_v = v_old;
        let mut prev_g = g_old;
        let mut bracket = None;
        if (v_seed - v_old).abs() > 0.0 {
            checkpoint()?;
            let (g_seed, t_seed, q_seed) =
                self.midpoint_residual(input, v_old, v_rel, omega, wake_load_n, dt_s, v_seed)?;
            if g_seed.abs() <= tol_at(v_seed, t_seed) {
                return Ok((v_seed + (v_seed - v_old), v_seed, t_seed, q_seed));
            }
            if (g_old > 0.0) != (g_seed > 0.0) {
                bracket = Some(if v_old < v_seed {
                    (v_old, g_old, v_seed, g_seed)
                } else {
                    (v_seed, g_seed, v_old, g_old)
                });
            } else {
                prev_v = v_seed;
                prev_g = g_seed;
            }
        }
        let (mut lo, mut f_lo, mut hi, mut f_hi) = if let Some(b) = bracket {
            b
        } else {
            let dir = if prev_g < 0.0 { 1.0 } else { -1.0 };
            let mut step_len = (prev_v - v_old)
                .abs()
                .max(0.05 * (v_old.abs() + v_rel.abs() + 1.0));
            let mut found = None;
            for _ in 0..MAX_BRACKET_EXPANSIONS {
                checkpoint()?;
                let cand = (prev_v + dir * step_len).max(v_min);
                if cand == prev_v {
                    break;
                }
                let (gc, tc, qc) =
                    self.midpoint_residual(input, v_old, v_rel, omega, wake_load_n, dt_s, cand)?;
                if gc.abs() <= tol_at(cand, tc) {
                    return Ok((cand + (cand - v_old), cand, tc, qc));
                }
                if (prev_g > 0.0) != (gc > 0.0) {
                    found = Some(if prev_v < cand {
                        (prev_v, prev_g, cand, gc)
                    } else {
                        (cand, gc, prev_v, prev_g)
                    });
                    break;
                }
                prev_v = cand;
                prev_g = gc;
                step_len *= 2.0;
            }
            let Some(found_bracket) = found else {
                return Err(nonconverged(
                    "could not bracket normal-flow implicit-midpoint induction root",
                )
                .into());
            };
            found_bracket
        };

        // Illinois regula falsi retains a sign bracket, with bisection when
        // the interpolant is unrepresentable or falls outside that bracket.
        let mut last_side = 0_i8;
        let mut best_v = 0.5 * (lo + hi);
        let mut best_g = f64::INFINITY;
        let mut best_t = t_old;
        let mut best_q = q_old;
        for _ in 0..MAX_MIDPOINT_ITERS {
            checkpoint()?;
            let span = hi - lo;
            let mid = 0.5 * (lo + hi);
            if mid == lo || mid == hi || span <= 8.0 * f64::EPSILON * lo.abs().max(hi.abs()) {
                let (gm, tm, qm) =
                    self.midpoint_residual(input, v_old, v_rel, omega, wake_load_n, dt_s, mid)?;
                if gm.abs() < best_g {
                    best_g = gm.abs();
                    best_v = mid;
                    best_t = tm;
                    best_q = qm;
                }
                if best_g > tol_at(best_v, best_t) {
                    return Err(nonconverged("midpoint bracket exhausted floating-point resolution before residual convergence").into());
                }
                return Ok((best_v + (best_v - v_old), best_v, best_t, best_q));
            }
            let denom = f_hi - f_lo;
            let cand = if denom.is_finite() && denom.abs() > 0.0 {
                lo - (f_lo / denom) * span
            } else {
                0.5 * (lo + hi)
            };
            let v_try = if cand > lo && cand < hi {
                cand
            } else {
                0.5 * (lo + hi)
            };
            let (gv, tv, qv) =
                self.midpoint_residual(input, v_old, v_rel, omega, wake_load_n, dt_s, v_try)?;
            if gv.abs() < best_g {
                best_g = gv.abs();
                best_v = v_try;
                best_t = tv;
                best_q = qv;
            }
            if gv.abs() <= tol_at(v_try, tv) {
                return Ok((v_try + (v_try - v_old), v_try, tv, qv));
            }
            if (f_lo > 0.0) != (gv > 0.0) {
                hi = v_try;
                f_hi = gv;
                if last_side == -1 {
                    f_lo *= 0.5;
                }
                last_side = -1;
            } else {
                lo = v_try;
                f_lo = gv;
                if last_side == 1 {
                    f_hi *= 0.5;
                }
                last_side = 1;
            }
        }
        Err(
            nonconverged("implicit-midpoint induction root exceeded 80 bracketed iterations")
                .into(),
        )
    }

    /// Advance the nonlinear wake flux with implicit midpoint. The scalar
    /// quadratic is solved analytically, without an iterative wake solver.
    /// Its rationalized normal root retains arbitrarily weak loading.
    /// Momentum and the quadratic storage/work balance close to roundoff.
    /// This is second order for held inputs, not a global coupled passivity
    /// claim. A step that leaves normal throughflow refuses instead of clipping,
    /// whatever flow the disk's law covers: the quadratic is the normal law's.
    ///
    /// # Errors
    /// `dynamic-inflow-invalid`, `dynamic-inflow-wake-domain`, or
    /// `dynamic-inflow-step-domain` if the midpoint quadratic has no real root.
    pub fn step_held(
        self,
        induced_mps: f64,
        axial_mps: f64,
        thrust_n: f64,
        dt_s: f64,
    ) -> Result<InflowStep, Refusal> {
        self.rate(axial_mps, induced_mps, thrust_n)?;
        if !dt_s.is_finite() || dt_s <= 0.0 {
            return Err(invalid("wake step duration must be positive finite"));
        }
        let midpoint = self
            .held_midpoint(induced_mps, axial_mps, thrust_n, dt_s)
            .ok_or_else(|| {
                refuse(
                    "dynamic-inflow-step-domain",
                    "normal midpoint wake root is non-real or unrepresentable".into(),
                    "reduce the timestep or use an applicable non-normal-flow wake model",
                )
            })?;
        let after = midpoint + (midpoint - induced_mps);
        for flow in [induced_mps, after, midpoint] {
            self.admit_flow(axial_mps, flow)?;
        }
        self.step_receipt(induced_mps, axial_mps, thrust_n, 0.0, dt_s, midpoint, after)
    }

    fn held_midpoint(
        self,
        induced_mps: f64,
        axial_mps: f64,
        thrust_n: f64,
        dt_s: f64,
    ) -> Option<f64> {
        let half_step_per_mass = 0.5 * dt_s / self.apparent_mass_kg;
        let a = half_step_per_mass * 2.0 * self.density_kg_m3 * self.area_m2;
        let b = 1.0 + a * axial_mps;
        let c = induced_mps + half_step_per_mass * thrust_n;
        let discriminant = b * b + 4.0 * a * c;
        if !discriminant.is_finite() || discriminant < 0.0 {
            return None;
        }
        Some(2.0 * c / (b + det::sqrt(discriminant)))
    }

    #[allow(clippy::too_many_arguments)]
    fn step_receipt(
        self,
        induced_mps: f64,
        axial_mps: f64,
        thrust_n: f64,
        wake_load_n: f64,
        dt_s: f64,
        midpoint: f64,
        after: f64,
    ) -> Result<InflowStep, Refusal> {
        self.admit(axial_mps, after)?;
        self.admit(axial_mps, midpoint)?;
        self.step_values(
            induced_mps,
            axial_mps,
            thrust_n,
            wake_load_n,
            dt_s,
            midpoint,
            after,
        )
        .ok_or_else(|| invalid("unrepresentable wake impulse or work"))
    }

    // Pure accounting permits a rejected held-thrust seed to fall back without
    // allocating a Refusal. Callers admit both midpoint and endpoint flow first.
    #[allow(clippy::too_many_arguments)]
    fn step_values(
        self,
        induced_mps: f64,
        axial_mps: f64,
        thrust_n: f64,
        wake_load_n: f64,
        dt_s: f64,
        midpoint: f64,
        after: f64,
    ) -> Option<InflowStep> {
        let flux = self.momentum_flux_n(axial_mps, midpoint);
        let total_force = if wake_load_n == 0.0 {
            thrust_n
        } else {
            thrust_n + wake_load_n
        };
        let acceleration = (total_force - flux) / self.apparent_mass_kg;
        let thrust_impulse_ns = dt_s * thrust_n;
        let external_impulse_ns = if wake_load_n == 0.0 {
            0.0
        } else {
            dt_s * wake_load_n
        };
        let transport_impulse_ns = dt_s * flux;
        let momentum_residual_ns = self.apparent_mass_kg * (after - induced_mps)
            - thrust_impulse_ns
            + transport_impulse_ns;
        let momentum_residual_ns = if wake_load_n == 0.0 {
            momentum_residual_ns
        } else {
            momentum_residual_ns - external_impulse_ns
        };
        let kinetic_before_j = 0.5 * self.apparent_mass_kg * induced_mps * induced_mps;
        let kinetic_after_j = 0.5 * self.apparent_mass_kg * after * after;
        let induced_work_j = thrust_impulse_ns * midpoint;
        let external_work_j = if wake_load_n == 0.0 {
            0.0
        } else {
            external_impulse_ns * midpoint
        };
        let transport_work_j = transport_impulse_ns * midpoint;
        let energy_residual_j =
            kinetic_after_j - kinetic_before_j - induced_work_j + transport_work_j;
        let energy_residual_j = if wake_load_n == 0.0 {
            energy_residual_j
        } else {
            energy_residual_j - external_work_j
        };
        if ![
            thrust_n,
            wake_load_n,
            flux,
            acceleration,
            midpoint,
            after,
            thrust_impulse_ns,
            external_impulse_ns,
            transport_impulse_ns,
            momentum_residual_ns,
            kinetic_before_j,
            kinetic_after_j,
            induced_work_j,
            external_work_j,
            transport_work_j,
            energy_residual_j,
        ]
        .into_iter()
        .all(f64::is_finite)
        {
            return None;
        }
        Some(InflowStep {
            induced_mps: after,
            midpoint_induced_mps: midpoint,
            thrust_impulse_ns,
            external_impulse_ns,
            transport_impulse_ns,
            momentum_residual_ns,
            kinetic_before_j,
            kinetic_after_j,
            induced_work_j,
            external_work_j,
            transport_work_j,
            energy_residual_j,
        })
    }
}
