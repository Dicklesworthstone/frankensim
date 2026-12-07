//! Regression suite for `frankensim-d0zx5`: right block-Jacobi preconditioning
//! and field-scale Jacobian probing/tolerances in `System`'s monolithic Newton--Krylov
//! solver (`BlockSolveMode::MonolithicNewtonKrylov`).

use fs_alloc::{ArenaConfig, ArenaPool};
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_ports::StableId;
use fs_ports::component::{Class, Component, PortRole, PortSpec, Proposal, Receipt, StageResidual};
use fs_system::{BlockSolveMode, BlockSolverPolicy, MonolithicConfig, SystemBuilder};

fn with_cx<R>(f: impl FnOnce(&Cx<'_>) -> R) -> R {
    let gate = CancelGate::new();
    ArenaPool::new(ArenaConfig::default()).scope(|arena| {
        f(&Cx::new(
            &gate,
            arena,
            StreamKey {
                seed: 7,
                kernel_id: 13,
                tile: 0,
                iteration: 0,
            },
            Budget::INFINITE,
            ExecMode::Deterministic,
        ))
    })
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct TestErr(&'static str);

impl core::fmt::Display for TestErr {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(self.0)
    }
}

impl std::error::Error for TestErr {}

/// 3-D structured `box_grid` linear heat-conduction body (`nx * ny * nz` cells,
/// `(nx+1) * (ny+1) * (nz+1)` vertices) with lumped vertex capacitance `C` and
/// 7-point SPD conductance `K`, coupled on its first vertex (`idx = 0`) through a
/// conservative `FlowIn` heat port `q` returning endpoint temperature `z[0]`.
struct BoxConductionBody {
    ports: [PortSpec; 1],
    mx: usize,
    my: usize,
    mz: usize,
    cap: Vec<f64>,
    gx: f64,
    gy: f64,
    gz: f64,
    /// Optional nonsymmetric upwind advection conductance along `+x` [W/K] for BiCGSTAB test.
    adv_x: f64,
}

impl BoxConductionBody {
    fn new(nx: usize, ny: usize, nz: usize, lx: f64, ly: f64, lz: f64, k: f64, rho_cp: f64) -> Self {
        let (mx, my, mz) = (nx + 1, ny + 1, nz + 1);
        let dx = lx / nx as f64;
        let dy = ly / ny as f64;
        let dz = lz / nz as f64;
        let cell_v = dx * dy * dz;
        let mut cap = vec![0.0_f64; mx * my * mz];
        for iz in 0..mz {
            let wz = if iz == 0 || iz + 1 == mz { 0.5 } else { 1.0 };
            for iy in 0..my {
                let wy = if iy == 0 || iy + 1 == my { 0.5 } else { 1.0 };
                for ix in 0..mx {
                    let wx = if ix == 0 || ix + 1 == mx { 0.5 } else { 1.0 };
                    cap[(iz * my + iy) * mx + ix] = rho_cp * cell_v * wx * wy * wz;
                }
            }
        }
        Self {
            ports: [PortSpec::heat(StableId::new("tip").expect("port id"), PortRole::FlowIn)
                .expect("heat port")],
            mx,
            my,
            mz,
            cap,
            gx: k * dy * dz / dx,
            gy: k * dx * dz / dy,
            gz: k * dx * dy / dz,
            adv_x: 0.0,
        }
    }

    #[inline]
    fn idx(&self, ix: usize, iy: usize, iz: usize) -> usize {
        (iz * self.my + iy) * self.mx + ix
    }

    fn apply_k(&self, z: &[f64], out: &mut [f64]) {
        out.fill(0.0);
        let (mx, my, mz) = (self.mx, self.my, self.mz);
        for iz in 0..mz {
            let wz = if iz == 0 || iz + 1 == mz { 0.5 } else { 1.0 };
            for iy in 0..my {
                let wy = if iy == 0 || iy + 1 == my { 0.5 } else { 1.0 };
                for ix in 0..mx {
                    let wx = if ix == 0 || ix + 1 == mx { 0.5 } else { 1.0 };
                    let i = self.idx(ix, iy, iz);
                    if ix + 1 < mx {
                        let j = self.idx(ix + 1, iy, iz);
                        let g = self.gx * wy * wz;
                        let flux = g * (z[i] - z[j]);
                        out[i] += flux;
                        out[j] -= flux;
                        if self.adv_x != 0.0 {
                            // Upwind conservative advection flux from i -> j (nonsymmetric!).
                            let af = self.adv_x * wy * wz * z[i];
                            out[i] += af;
                            out[j] -= af;
                        }
                    }
                    if iy + 1 < my {
                        let j = self.idx(ix, iy + 1, iz);
                        let g = self.gy * wx * wz;
                        let flux = g * (z[i] - z[j]);
                        out[i] += flux;
                        out[j] -= flux;
                    }
                    if iz + 1 < mz {
                        let j = self.idx(ix, iy, iz + 1);
                        let g = self.gz * wx * wy;
                        let flux = g * (z[i] - z[j]);
                        out[i] += flux;
                        out[j] -= flux;
                    }
                }
            }
        }
    }

    fn apply_operator(&self, dt_s: f64, z: &[f64], out: &mut [f64]) {
        self.apply_k(z, out);
        for (i, o) in out.iter_mut().enumerate() {
            *o = self.cap[i] * z[i] + dt_s * *o;
        }
    }

    fn step_initial_field(&self) -> Vec<f64> {
        let mut t = vec![300.0_f64; self.cap.len()];
        let half = self.mx / 2;
        for iz in 0..self.mz {
            for iy in 0..self.my {
                for ix in 0..half {
                    let i = self.idx(ix, iy, iz);
                    t[i] = 400.0;
                }
            }
        }
        t
    }

    /// Independent tight-tolerance (`1e-14`) Jacobi-CG owner reference for the coupled backward-Euler
    /// step with boundary conductance `g_sink` to `t_sink` on vertex `0`.
    fn owner_solve_spd(&self, t_old: &[f64], dt_s: f64, g_sink: f64, t_sink: f64) -> Vec<f64> {
        let n = self.cap.len();
        let mut rhs = vec![0.0_f64; n];
        for i in 0..n {
            rhs[i] = self.cap[i] * t_old[i];
        }
        rhs[0] += dt_s * g_sink * t_sink;
        let apply = |v: &[f64], out: &mut [f64]| {
            self.apply_operator(dt_s, v, out);
            out[0] += dt_s * g_sink * v[0];
        };
        let mut diag = vec![0.0_f64; n];
        let (mx, my, mz) = (self.mx, self.my, self.mz);
        for iz in 0..mz {
            let wz = if iz == 0 || iz + 1 == mz { 0.5 } else { 1.0 };
            for iy in 0..my {
                let wy = if iy == 0 || iy + 1 == my { 0.5 } else { 1.0 };
                for ix in 0..mx {
                    let wx = if ix == 0 || ix + 1 == mx { 0.5 } else { 1.0 };
                    let i = self.idx(ix, iy, iz);
                    let mut d = self.cap[i];
                    let nx_n = usize::from(ix > 0) + usize::from(ix + 1 < mx);
                    let ny_n = usize::from(iy > 0) + usize::from(iy + 1 < my);
                    let nz_n = usize::from(iz > 0) + usize::from(iz + 1 < mz);
                    d += dt_s
                        * (nx_n as f64 * self.gx * wy * wz
                            + ny_n as f64 * self.gy * wx * wz
                            + nz_n as f64 * self.gz * wx * wy);
                    diag[i] = d;
                }
            }
        }
        diag[0] += dt_s * g_sink;

        let mut x = t_old.to_vec();
        let mut ax = vec![0.0_f64; n];
        apply(&x, &mut ax);
        let mut r: Vec<f64> = rhs.iter().zip(&ax).map(|(b, a)| b - a).collect();
        let mut z: Vec<f64> = r.iter().zip(&diag).map(|(ri, di)| ri / di).collect();
        let mut p = z.clone();
        let mut rz: f64 = r.iter().zip(&z).map(|(a, b)| a * b).sum();
        let b_norm = rhs.iter().map(|v| v * v).sum::<f64>().sqrt();
        for _ in 0..2_000 {
            let r_norm = r.iter().map(|v| v * v).sum::<f64>().sqrt();
            if r_norm <= 1.0e-15 * b_norm {
                break;
            }
            apply(&p, &mut ax);
            let pap: f64 = p.iter().zip(&ax).map(|(a, b)| a * b).sum();
            let alpha = rz / pap;
            let mut rz_new = 0.0;
            for i in 0..n {
                x[i] += alpha * p[i];
                r[i] -= alpha * ax[i];
                z[i] = r[i] / diag[i];
                rz_new += r[i] * z[i];
            }
            let beta = rz_new / rz;
            for i in 0..n {
                p[i] = z[i] + beta * p[i];
            }
            rz = rz_new;
        }
        x
    }
}

impl Component for BoxConductionBody {
    type State = Vec<f64>;
    type Error = TestErr;

    fn ports(&self) -> &[PortSpec] {
        &self.ports
    }

    fn class(&self) -> Class {
        Class::Smooth
    }

    fn stored_energy_j(&self, state: &Self::State) -> Result<f64, Self::Error> {
        Ok(self.cap.iter().zip(state).map(|(c, t)| c * t).sum())
    }

    fn propose(
        &self,
        _old: &Self::State,
        _dt_s: f64,
        _inputs: &[f64],
        _new: &mut Self::State,
        _outputs: &mut [f64],
        _cx: &Cx<'_>,
    ) -> Result<Proposal, Self::Error> {
        Err(TestErr("exercised strictly through monolithic StageResidual"))
    }
}

impl StageResidual for BoxConductionBody {
    fn unknowns(&self) -> usize {
        self.cap.len()
    }

    fn initial_guess(
        &self,
        old: &Self::State,
        _dt_s: f64,
        _inputs: &[f64],
        z: &mut [f64],
    ) -> Result<(), Self::Error> {
        z.copy_from_slice(old);
        Ok(())
    }

    fn residual(
        &self,
        old: &Self::State,
        dt_s: f64,
        inputs: &[f64],
        z: &[f64],
        r: &mut [f64],
        outputs: &mut [f64],
        _cx: &Cx<'_>,
    ) -> Result<(), Self::Error> {
        self.apply_k(z, r);
        for i in 0..self.cap.len() {
            r[i] = self.cap[i] * (z[i] - old[i]) + dt_s * r[i];
        }
        r[0] -= dt_s * inputs[0];
        outputs[0] = z[0];
        Ok(())
    }

    fn jvp_z(
        &self,
        _old: &Self::State,
        dt_s: f64,
        _inputs: &[f64],
        _z: &[f64],
        dz: &[f64],
        dr: &mut [f64],
        d_outputs: &mut [f64],
        _cx: &Cx<'_>,
    ) -> Result<(), Self::Error> {
        self.apply_operator(dt_s, dz, dr);
        d_outputs[0] = dz[0];
        Ok(())
    }

    fn vjp_z(
        &self,
        _old: &Self::State,
        dt_s: f64,
        _inputs: &[f64],
        _z: &[f64],
        bar_r: &[f64],
        bar_outputs: &[f64],
        bar_z: &mut [f64],
        _cx: &Cx<'_>,
    ) -> Result<(), Self::Error> {
        self.apply_operator(dt_s, bar_r, bar_z);
        bar_z[0] += bar_outputs[0];
        Ok(())
    }

    fn accept(
        &self,
        old: &Self::State,
        dt_s: f64,
        inputs: &[f64],
        z: &[f64],
        new: &mut Self::State,
        _cx: &Cx<'_>,
    ) -> Result<Receipt, Self::Error> {
        new.copy_from_slice(z);
        let de = self.stored_energy_j(new)? - self.stored_energy_j(old)?;
        let e_scale = self.stored_energy_j(new)?.abs() + (dt_s * inputs[0]).abs() + 1.0;
        Ok(Receipt {
            stored_change_j: de,
            dissipated_j: 0.0,
            numerical_loss_j: 0.0,
            entropy_generated_j_per_k: 0.0,
            energy_tolerance_j: 1.0e-9 * e_scale,
            residual: 0.0,
            tolerance: 0.0,
        })
    }
}

/// Zero-unknown linear thermal conductance connecting a body vertex to a fixed reservoir,
/// closing a looped `Heat` bond so `System` enters `BlockSolveMode::MonolithicNewtonKrylov`.
struct RobinSink {
    ports: [PortSpec; 1],
    g_w_k: f64,
    t_sink_k: f64,
}

impl RobinSink {
    fn new(g_w_k: f64, t_sink_k: f64) -> Self {
        Self {
            ports: [PortSpec::heat(StableId::new("port").expect("port id"), PortRole::EffortIn)
                .expect("heat port")],
            g_w_k,
            t_sink_k,
        }
    }
}

impl Component for RobinSink {
    type State = f64;
    type Error = TestErr;

    fn ports(&self) -> &[PortSpec] {
        &self.ports
    }

    fn class(&self) -> Class {
        Class::Smooth
    }

    fn stored_energy_j(&self, state: &f64) -> Result<f64, Self::Error> {
        Ok(*state)
    }

    fn propose(
        &self,
        _old: &f64,
        _dt_s: f64,
        _inputs: &[f64],
        _new: &mut f64,
        _outputs: &mut [f64],
        _cx: &Cx<'_>,
    ) -> Result<Proposal, Self::Error> {
        Err(TestErr("monolithic only"))
    }
}

impl StageResidual for RobinSink {
    fn unknowns(&self) -> usize {
        0
    }

    fn initial_guess(&self, _: &f64, _: f64, _: &[f64], _: &mut [f64]) -> Result<(), Self::Error> {
        Ok(())
    }

    fn residual(
        &self,
        _: &f64,
        _: f64,
        inputs: &[f64],
        _: &[f64],
        _: &mut [f64],
        outputs: &mut [f64],
        _: &Cx<'_>,
    ) -> Result<(), Self::Error> {
        // Positive flow enters the sink = g * (T - T_sink).
        outputs[0] = self.g_w_k * (inputs[0] - self.t_sink_k);
        Ok(())
    }

    fn jvp_z(
        &self,
        _: &f64,
        _: f64,
        _: &[f64],
        _: &[f64],
        _: &[f64],
        _: &mut [f64],
        d_outputs: &mut [f64],
        _: &Cx<'_>,
    ) -> Result<(), Self::Error> {
        d_outputs[0] = 0.0;
        Ok(())
    }

    fn vjp_z(
        &self,
        _: &f64,
        _: f64,
        _: &[f64],
        _: &[f64],
        _: &[f64],
        _: &[f64],
        _: &mut [f64],
        _: &Cx<'_>,
    ) -> Result<(), Self::Error> {
        Ok(())
    }

    fn accept(
        &self,
        old: &f64,
        dt_s: f64,
        inputs: &[f64],
        _: &[f64],
        new: &mut f64,
        _: &Cx<'_>,
    ) -> Result<Receipt, Self::Error> {
        let q = self.g_w_k * (inputs[0] - self.t_sink_k);
        let de = dt_s * q;
        *new = *old + de;
        Ok(Receipt {
            stored_change_j: de,
            dissipated_j: 0.0,
            numerical_loss_j: 0.0,
            entropy_generated_j_per_k: 0.0,
            energy_tolerance_j: 1.0e-9 * (de.abs() + 1.0),
            residual: 0.0,
            tolerance: 0.0,
        })
    }
}

fn run_box_case(
    nx: usize,
    ny: usize,
    nz: usize,
    dt_s: f64,
    g_sink: f64,
    max_expected_iters: u32,
    max_temp_err_k: f64,
) {
    let body_ref = BoxConductionBody::new(nx, ny, nz, 0.040, 0.020, 0.020, 15.0, 3.6e6);
    let t0 = body_ref.step_initial_field();
    let expected = body_ref.owner_solve_spd(&t0, dt_s, g_sink, 300.0);

    let mut b = SystemBuilder::new();
    let body = b
        .add_with_stage_residual(
            "body",
            BoxConductionBody::new(nx, ny, nz, 0.040, 0.020, 0.020, 15.0, 3.6e6),
            t0,
        )
        .expect("add body");
    let sink = b
        .add_with_stage_residual("sink", RobinSink::new(g_sink, 300.0), 0.0_f64)
        .expect("add sink");
    let p_tip = b.port(body, "tip").unwrap();
    let p_sink = b.port(sink, "port").unwrap();
    b.bond(p_tip, p_sink).expect("bond heat");
    let mut sys = b.seal().expect("seal");
    sys.set_solver_policy(BlockSolverPolicy::MonolithicNewtonKrylov(
        MonolithicConfig::default(),
    ));
    let _ = sys.guess(p_sink, &[400.0]);
    let _ = sys.guess(p_tip, &[0.0]);

    let (rep, diag) = with_cx(|cx| sys.step_diagnosed(dt_s, cx))
        .unwrap_or_else(|(e, _)| panic!("{nx}x{ny}x{nz} dt={dt_s} failed to converge: {e}"));
    let mode = diag
        .blocks
        .first()
        .expect("block diag")
        .mode;
    assert_eq!(mode, BlockSolveMode::MonolithicNewtonKrylov);
    assert!(
        rep.iterations <= max_expected_iters,
        "{nx}x{ny}x{nz} dt={dt_s}: took {} Newton iters (expected <= {max_expected_iters})",
        rep.iterations
    );

    let actual = sys.state::<Vec<f64>>(body).expect("body state");
    let max_err = actual
        .iter()
        .zip(&expected)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    eprintln!(
        "[d0zx5] {nx}x{ny}x{nz} ({} unknowns) dt={dt_s}s g={g_sink}: iters={} max_err={max_err:.3e} K ledger_res={:.3e} J",
        actual.len(),
        rep.iterations,
        sys.ledger().energy_residual_j()
    );
    assert!(
        max_err <= max_temp_err_k,
        "{nx}x{ny}x{nz} dt={dt_s}: max |T - T_owner| = {max_err:.3e} K (limit {max_temp_err_k:.3e} K)"
    );
}

#[test]
fn monolithic_preconditioner_converges_stiff_16x8x8_and_preserves_scene_sizes() {
    // Scene-sized cases (36 and 45 unknowns): keep <= 2 Newton iterations.
    run_box_case(3, 2, 2, 0.04, 0.05, 2, 1.0e-11);
    run_box_case(4, 2, 2, 2.0, 0.05, 2, 1.0e-11);
    // 16x8x8 (1,377 unknowns) at dt = 2 s: <= 2 Newton iterations.
    run_box_case(16, 8, 8, 2.0, 0.05, 2, 1.0e-10);
    // 8x4x4 (225 unknowns) at dt = 500 s: previously stopped at 1.724e-13 after 7 iters.
    run_box_case(8, 4, 4, 500.0, 0.05, 3, 1.0e-9);
    // 16x8x8 (1,377 unknowns) at dt = 500 s: previously stopped at 5.625e-5 (1.08e-3 K off).
    run_box_case(16, 8, 8, 500.0, 0.0, 3, 1.0e-8);
    // 16x8x8 (1,377 unknowns) at dt = 500 s with active interface heat coupling!
    run_box_case(16, 8, 8, 500.0, 0.25, 3, 1.0e-8);
}

#[test]
fn monolithic_preconditioner_bicgstab_fallback_converges_nonsymmetric_block() {
    // 120-unknown 3-D advection-diffusion block (nonsymmetric upwind term triggers BiCGSTAB fallback).
    let mut comp = BoxConductionBody::new(19, 2, 1, 0.040, 0.010, 0.010, 15.0, 3.6e6);
    comp.adv_x = 0.08;
    let t0 = comp.step_initial_field();
    let mut b = SystemBuilder::new();
    let body = b.add_with_stage_residual("adv", comp, t0.clone()).unwrap();
    let sink = b
        .add_with_stage_residual("sink", RobinSink::new(0.05, 300.0), 0.0_f64)
        .unwrap();
    let p_tip = b.port(body, "tip").unwrap();
    let p_sink = b.port(sink, "port").unwrap();
    b.bond(p_tip, p_sink).unwrap();
    let mut sys = b.seal().unwrap();
    sys.set_solver_policy(BlockSolverPolicy::MonolithicNewtonKrylov(
        MonolithicConfig::default(),
    ));
    let _ = sys.guess(p_sink, &[400.0]);
    let _ = sys.guess(p_tip, &[0.0]);
    let rep = with_cx(|cx| sys.step(200.0, cx)).expect("nonsymmetric block must converge");
    assert!(rep.iterations <= 4, "took {} iters", rep.iterations);
    let actual = sys.state::<Vec<f64>>(body).unwrap();
    // Independently check backward-Euler residual ||C(z - T_old) + dt K_adv z - dt q||_inf.
    let mut check = BoxConductionBody::new(19, 2, 1, 0.040, 0.010, 0.010, 15.0, 3.6e6);
    check.adv_x = 0.08;
    let mut r = vec![0.0_f64; actual.len()];
    check.apply_k(actual, &mut r);
    for i in 0..actual.len() {
        r[i] = check.cap[i] * (actual[i] - t0[i]) + 200.0 * r[i];
    }
    let q_in = -0.05 * (actual[0] - 300.0);
    r[0] -= 200.0 * q_in;
    let r_inf = r.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
    assert!(r_inf < 1.0e-8, "nonsymmetric residual too large: {r_inf:.3e}");
}

#[test]
fn monolithic_preconditioner_handles_even_stride_anisotropic_thin_slab() {
    // mx = 4 (even), my = 4 (even), mz = 12 => 192 unknowns with lz = 2 mm << lx = ly = 80 mm,
    // so z-conductance dominates by > 1000x and pure alternating `(k & 1)` misses K_z completely.
    let comp = BoxConductionBody::new(3, 3, 11, 0.080, 0.080, 0.002, 15.0, 3.6e6);
    let mut t0 = vec![300.0_f64; comp.cap.len()];
    for iz in 0..6 {
        for iy in 0..comp.my {
            for ix in 0..comp.mx {
                let i = comp.idx(ix, iy, iz);
                t0[i] = 420.0;
            }
        }
    }
    let dt_s = 500.0;
    let g_sink = 0.25;
    let expected = comp.owner_solve_spd(&t0, dt_s, g_sink, 300.0);

    let mut b = SystemBuilder::new();
    let body = b.add_with_stage_residual("slab", comp, t0).unwrap();
    let sink = b
        .add_with_stage_residual("sink", RobinSink::new(g_sink, 300.0), 0.0_f64)
        .unwrap();
    let p_tip = b.port(body, "tip").unwrap();
    let p_sink = b.port(sink, "port").unwrap();
    b.bond(p_tip, p_sink).unwrap();
    let mut sys = b.seal().unwrap();
    sys.set_solver_policy(BlockSolverPolicy::MonolithicNewtonKrylov(
        MonolithicConfig::default(),
    ));
    let _ = sys.guess(p_sink, &[420.0]);
    let _ = sys.guess(p_tip, &[0.0]);
    let (rep, diag) = with_cx(|cx| sys.step_diagnosed(dt_s, cx)).expect("thin slab must converge");
    assert_eq!(diag.blocks[0].mode, BlockSolveMode::MonolithicNewtonKrylov);
    assert!(rep.iterations <= 3, "thin slab took {} iters", rep.iterations);
    let actual = sys.state::<Vec<f64>>(body).unwrap();
    let max_err = actual
        .iter()
        .zip(&expected)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    eprintln!(
        "[d0zx5] thin-slab 3x3x11 (even mx=4, my=4, {} unknowns) dt={dt_s}s: iters={} max_err={max_err:.3e} K",
        actual.len(),
        rep.iterations
    );
    assert!(max_err <= 1.0e-8, "thin slab max_err={max_err:.3e} K");
}

#[test]
fn monolithic_preconditioner_is_scale_invariant_at_micro_operator_scale() {
    // Exercise 196 orders of magnitude of operator scale across both SPD (PCG) and
    // nonsymmetric (BiCGSTAB) paths:
    // - 1e-36: below the old hardcoded `1e-30` Krylov guards (coupled with scaled sink).
    // - 1e80:  extreme coupled macro-scale (116 decades above 1e-36).
    // - 1e160: above sqrt(f64::MAX) = 1.34e154 so unnormalized `pc_rhs` dot products
    //          overflow (`g_sink = 0` keeps interface flux `u` O(1) inside outer FGMRES).
    for &(scale, g_base) in &[(1.0e-36_f64, 0.05_f64), (1.0e80_f64, 0.05_f64), (1.0e160_f64, 0.0_f64)] {
        for &adv in &[0.0_f64, 0.08 * scale] {
            let mut comp = BoxConductionBody::new(
                19,
                2,
                1,
                0.040,
                0.010,
                0.010,
                15.0 * scale,
                3.6e6 * scale,
            );
            comp.adv_x = adv;
            let t0 = comp.step_initial_field();
            let g_sink = g_base * scale;
            let dt_s = 200.0;
            let mut b = SystemBuilder::new();
            let body = b.add_with_stage_residual("scaled", comp, t0.clone()).unwrap();
            let sink = b
                .add_with_stage_residual("sink", RobinSink::new(g_sink, 300.0), 0.0_f64)
                .unwrap();
            let p_tip = b.port(body, "tip").unwrap();
            let p_sink = b.port(sink, "port").unwrap();
            b.bond(p_tip, p_sink).unwrap();
            let mut sys = b.seal().unwrap();
            sys.set_solver_policy(BlockSolverPolicy::MonolithicNewtonKrylov(
                MonolithicConfig::default(),
            ));
            let _ = sys.guess(p_sink, &[400.0]);
            let _ = sys.guess(p_tip, &[0.0]);
            let (rep, diag) = with_cx(|cx| sys.step_diagnosed(dt_s, cx))
                .unwrap_or_else(|e| panic!("scale={scale:e} adv={adv:e} failed: {e:?}"));
            assert_eq!(diag.blocks[0].mode, BlockSolveMode::MonolithicNewtonKrylov);
            assert!(
                rep.iterations <= 4,
                "scale={scale:e} adv={adv:e} took {} iters",
                rep.iterations
            );
            let actual = sys.state::<Vec<f64>>(body).unwrap();
            let mut check = BoxConductionBody::new(
                19,
                2,
                1,
                0.040,
                0.010,
                0.010,
                15.0 * scale,
                3.6e6 * scale,
            );
            check.adv_x = adv;
            let mut r = vec![0.0_f64; actual.len()];
            check.apply_k(actual, &mut r);
            let mut a_inf = 0.0_f64;
            for i in 0..actual.len() {
                r[i] = check.cap[i] * (actual[i] - t0[i]) + dt_s * r[i];
                let op_row = check.cap[i]
                    + dt_s * 2.0 * (check.gx + check.gy + check.gz + check.adv_x);
                a_inf = a_inf.max(op_row * t0[i].abs());
            }
            r[0] -= dt_s * (-g_sink * (actual[0] - 300.0));
            let r_inf = r.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
            let rel = r_inf / a_inf;
            // True physical scale invariance: compare temperature directly against scale = 1.0.
            let mut ref_comp = BoxConductionBody::new(19, 2, 1, 0.040, 0.010, 0.010, 15.0, 3.6e6);
            ref_comp.adv_x = adv / scale;
            let mut rb = SystemBuilder::new();
            let r_body = rb.add_with_stage_residual("ref", ref_comp, t0.clone()).unwrap();
            let r_sink = rb
                .add_with_stage_residual("sink", RobinSink::new(g_base, 300.0), 0.0_f64)
                .unwrap();
            let rp_tip = rb.port(r_body, "tip").unwrap();
            let rp_sink = rb.port(r_sink, "port").unwrap();
            rb.bond(rp_tip, rp_sink).unwrap();
            let mut r_sys = rb.seal().unwrap();
            r_sys.set_solver_policy(BlockSolverPolicy::MonolithicNewtonKrylov(
                MonolithicConfig::default(),
            ));
            let _ = r_sys.guess(rp_sink, &[400.0]);
            let _ = r_sys.guess(rp_tip, &[0.0]);
            with_cx(|cx| r_sys.step(dt_s, cx)).expect("unit-scale reference must converge");
            let ref_t = r_sys.state::<Vec<f64>>(r_body).unwrap();
            let max_dt = actual
                .iter()
                .zip(ref_t)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            eprintln!(
                "[d0zx5] extreme-scale ({scale:.0e}, adv={adv:.2e}): iters={} rel_op_res={rel:.3e} max_|T_scaled-T_unit|={max_dt:.3e} K",
                rep.iterations
            );
            assert!(
                rel < 1.0e-12,
                "scale={scale:e} operator-normalized residual too large: {rel:.3e}"
            );
            assert!(
                max_dt < 1.0e-8,
                "scale={scale:e} temperature diverged from unit-scale: {max_dt:.3e} K"
            );
        }
    }
}
