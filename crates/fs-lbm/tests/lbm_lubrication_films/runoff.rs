//! Analytic cases from SWASHES, https://arxiv.org/abs/1110.0288, §§4.1–4.2.
//! These exercise the Component exactly as a system would, including dry cells.

#[path = "../../../fs-ports/tests/component_reference/allocations.rs"]
mod allocations;

use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_lbm::film::runoff::{Cell, Edge, Friction, Outlet, Refusal, Runoff, State, Surface};
use fs_ports::component::conformance::{
    Case, check_component, check_temporal_order, check_zero_alloc_propose,
};
use fs_ports::component::{Component, PortLayout, Proposal, audit_mass_step, audit_step};

const G: f64 = 9.81;
const RHO: f64 = 1000.0;

fn run(f: impl FnOnce(&Cx<'_>)) {
    let gate = CancelGate::new_clock_free();
    fs_alloc::ArenaPool::new(fs_alloc::ArenaConfig::default()).scope(|arena| {
        f(&Cx::new(
            &gate,
            arena,
            StreamKey {
                seed: 11,
                kernel_id: 12,
                tile: 0,
                iteration: 0,
            },
            Budget::INFINITE,
            ExecMode::Deterministic,
        ));
    });
}

fn grid(nx: usize, ny: usize, dx: f64) -> Surface {
    Surface {
        shape: [nx, ny],
        spacing_m: [dx, dx],
        bed_m: vec![0.0; nx * ny],
        gravity_m_s2: G,
        density_kg_m3: RHO,
        friction: Some(Friction::Inviscid),
        inlet: None,
        outfall: None,
        outlet: None,
    }
}

fn at_rest(h: f64) -> Cell {
    Cell {
        depth_m: h,
        discharge_m2_s: [0.0; 2],
    }
}

fn evolve(owner: &Runoff, state: &mut State, duration: f64, rain: f64, cx: &Cx<'_>) -> [f64; 14] {
    let inputs = owner.inputs(rain, 0.0, G, 0.0, 293.15);
    let mut trial = state.clone();
    let mut out = [f64::NAN; 14];
    let mut t = 0.0;
    for _ in 0..50_000 {
        let dt = owner.limit_dt_s(state, (duration - t).min(0.1)).unwrap();
        let Proposal::Step(r) = owner
            .propose(state, dt, &inputs, &mut trial, &mut out, cx)
            .unwrap_or_else(|e| panic!("t={t} dt={dt}: {e:?}"))
        else {
            panic!("unstable step")
        };
        assert!(out[11].abs() <= r.tolerance);
        assert!(r.dissipated_j >= 0.0 && r.numerical_loss_j.is_finite());
        std::mem::swap(state, &mut trial);
        t += dt;
        if t >= duration {
            return out;
        }
    }
    panic!("did not reach {duration}, stopped at {t}");
}

#[test]
fn standing_water_over_a_bump_and_dry_shoreline() {
    run(|cx| {
        let mut s = grid(23, 19, 0.15);
        for (i, z) in s.bed_m.iter_mut().enumerate() {
            let x = i % 23;
            let y = i / 23;
            *z = 0.4 * (0.4 * x as f64).sin() * (0.3 * y as f64).cos();
        }
        let cells: Vec<_> = s
            .bed_m
            .iter()
            .map(|&z| at_rest((0.2 - z).max(0.0)))
            .collect();
        let owner = Runoff::new(s, cells.len(), cx).unwrap();
        let mut lake = owner.state(cells.clone()).unwrap();
        let out = evolve(&owner, &mut lake, 0.6, 0.0, cx);
        assert!(out[13] < 2e-14, "{out:?}");
        for (a, b) in cells.iter().zip(lake.cells()) {
            assert!((a.depth_m - b.depth_m).abs() < 1e-14);
            if a.depth_m == 0.0 {
                assert_eq!(a, b);
            }
        }
    });
}

/// The star depth follows by intersecting the rarefaction invariant and
/// the Rankine-Hugoniot shock curve. The dry limit has no right shock.
fn dam_solution(right: f64) -> impl Fn(f64) -> [f64; 2] {
    let c = G.sqrt();
    let mut star = 0.0;
    let mut front = 2.0 * c;
    if right > 0.0 {
        let (mut lo, mut hi) = (right, 1.0);
        for _ in 0..60 {
            star = 0.5 * (lo + hi);
            let u = 2.0 * (c - (G * star).sqrt());
            if u > (star - right) * (0.5 * G * (1.0 / star + 1.0 / right)).sqrt() {
                lo = star;
            } else {
                hi = star;
            }
        }
        front = star * 2.0 * (c - (G * star).sqrt()) / (star - right);
    }
    let u = 2.0 * (c - (G * star).sqrt());
    move |xi: f64| {
        if xi <= -c {
            [1.0, 0.0]
        } else if xi >= front {
            [right, 0.0]
        } else if xi < u - (G * star).sqrt() {
            let h = (2.0 * c - xi).powi(2) / (9.0 * G);
            [h, h * 2.0 * (c + xi) / 3.0]
        } else {
            [star, star * u]
        }
    }
}

#[test]
fn ritter_and_stoker_dam_breaks_converge_in_depth_and_discharge() {
    run(|cx| {
        for right in [0.0, 0.25] {
            let exact = dam_solution(right);
            let mut last = [f64::INFINITY; 2];
            for nx in [48, 96, 192] {
                let dx = 6.0 / nx as f64;
                let mut s = grid(nx, 1, dx);
                s.spacing_m[1] = 1.0;
                let owner = Runoff::new(s, nx, cx).unwrap();
                let mut state = owner
                    .state(
                        (0..nx)
                            .map(|i| at_rest(if i < nx / 2 { 1.0 } else { right }))
                            .collect(),
                    )
                    .unwrap();
                let time = 0.32;
                let out = evolve(&owner, &mut state, time, 0.0, cx);
                let mut e = [0.0; 2];
                for (i, cell) in state.cells().iter().enumerate() {
                    let [h, q] = exact(((i as f64 + 0.5) * dx - 3.0) / time);
                    e[0] += (cell.depth_m - h).abs() / nx as f64;
                    e[1] += (cell.discharge_m2_s[0] - q).abs() / nx as f64;
                }
                eprintln!("dam bed={right} cells={nx} L1(h,q)={e:?}");
                assert!(e[0] < last[0] * 0.9 && e[1] < last[1] * 0.9);
                assert!((out[9] - 3.0 * (1.0 + right)).abs() < 5e-13);
                last = e;
            }
            assert!(last[0] < 0.02 && last[1] < 0.05);
        }
    });
}

/// Planar free surface in a circular paraboloid. The wet disk translates
/// with centre b(cos wt, sin wt), w² = 2 g beta. The initial and final
/// shoreline positions are both sampled, including cells changing phase.
#[test]
fn thacker_bowl_moves_the_wet_front_in_both_directions() {
    run(|cx| {
        let (b, beta) = (0.4, 0.25);
        let omega = (2.0 * G * beta).sqrt();
        let mut last = f64::INFINITY;
        for n in [32, 64] {
            let dx = 3.2 / n as f64;
            let mut s = grid(n, n, dx);
            let axis = |i: usize| (i as f64 + 0.5) * dx - 1.6;
            let mut cells = Vec::new();
            let mut reference = Vec::new();
            for (i, z) in s.bed_m.iter_mut().enumerate() {
                let (x, y) = (axis(i % n), axis(i / n));
                *z = beta * (x * x + y * y);
                let h = (beta * (1.0 - (x - b).powi(2) - y * y)).max(0.0);
                reference.push((beta * (1.0 - x * x - (y - b).powi(2))).max(0.0));
                cells.push(Cell {
                    depth_m: h,
                    discharge_m2_s: [0.0, h * b * omega],
                });
            }
            let owner = Runoff::new(s, n * n, cx).unwrap();
            let mut state = owner.state(cells.clone()).unwrap();
            let initial = owner.readings(&state, cx).unwrap().volume_m3;
            let out = evolve(
                &owner,
                &mut state,
                std::f64::consts::FRAC_PI_2 / omega,
                0.0,
                cx,
            );
            let mut l1 = 0.0;
            let (mut wetted, mut receded) = (0, 0);
            for ((old, c), h) in cells.iter().zip(state.cells()).zip(reference) {
                l1 += (c.depth_m - h).abs() * dx * dx;
                if old.depth_m == 0.0 && h > 0.05 && c.depth_m > 0.04 {
                    wetted += 1;
                }
                if old.depth_m > 0.05 && h == 0.0 && c.depth_m < 0.01 {
                    receded += 1;
                }
            }
            eprintln!("bowl n={n} L1(h)={l1} wetted={wetted} receded={receded}");
            assert!(wetted > 0 && receded > 0);
            assert!(l1 < last);
            assert!((out[9] - initial).abs() < 2e-13);
            last = l1;
        }
        assert!(last < 0.04);
    });
}

#[test]
fn steady_rain_needs_manning_drag_to_match_the_kinematic_profile() {
    run(|cx| {
        // Explicit hypothetical SI inputs. The wide-sheet kinematic limit
        // is q(x)=rain*x and n² q² / h^(10/3) = slope. Compare the interior,
        // excluding the wall and the free-overfall drawdown.
        let (length, slope, rain, n) = (5.0_f64, 0.025_f64, 0.0004, 0.05);
        let nx = 128;
        let dx = length / nx as f64;
        let mut s = grid(nx, 1, dx);
        s.spacing_m[1] = 1.0;
        s.outfall = Some(Edge::East);
        let x = |i: usize| (i as f64 + 0.5) * dx;
        for (i, z) in s.bed_m.iter_mut().enumerate() {
            *z = slope * (length - x(i));
        }
        for friction in [
            Friction::Manning {
                n,
                source: "synthetic plane".into(),
            },
            Friction::Inviscid,
        ] {
            let rough = matches!(friction, Friction::Manning { .. });
            s.friction = Some(friction);
            let owner = Runoff::new(s.clone(), nx, cx).unwrap();
            let mut state = owner.state(vec![Cell::default(); nx]).unwrap();
            let out = evolve(&owner, &mut state, 100.0, rain, cx);
            let mut error = 0.0;
            for i in nx / 4..3 * nx / 4 {
                let depth = (n * rain * x(i) / slope.sqrt()).powf(0.6);
                error += (state.cells()[i].depth_m / depth - 1.0).abs() * 2.0 / nx as f64;
            }
            let rate = -out[4] / RHO;
            eprintln!(
                "rough={rough} Q={rate} m3/s rain={} h relative error={error}",
                rain * length
            );
            assert!((rate / (rain * length) - 1.0).abs() < 0.005);
            if rough {
                assert!(error < 0.06);
            } else {
                assert!(error > 0.25);
            }
        }
    });
}

#[test]
fn a_bowl_retains_the_volume_below_its_rim() {
    run(|cx| {
        let mut s = grid(5, 5, 0.5);
        for (i, z) in s.bed_m.iter_mut().enumerate() {
            if (1..=3).contains(&(i % 5)) && (1..=3).contains(&(i / 5)) {
                *z = -0.25;
            }
        }
        let pool: Vec<_> = s.bed_m.iter().map(|z| at_rest(-z)).collect();
        for outfall in [None, Some(Edge::West)] {
            s.outfall = outfall;
            let owner = Runoff::new(s.clone(), 25, cx).unwrap();
            let mut state = owner.state(pool.clone()).unwrap();
            let out = evolve(&owner, &mut state, 1.0, 0.0, cx);
            assert_eq!(out[9], 9.0 * 0.25 * 0.25);
            assert_eq!(out[10], out[9]);
            assert_eq!(out[4], 0.0);
            let excess = owner
                .state(s.bed_m.iter().map(|z| at_rest(0.125 - z)).collect())
                .unwrap();
            let m = owner.readings(&excess, cx).unwrap();
            assert_eq!(
                m.below_spill_m3,
                if outfall.is_none() {
                    m.volume_m3
                } else {
                    out[9]
                }
            );
        }
    });
}

fn rated() -> Surface {
    let mut s = grid(1, 1, 1.0);
    s.inlet = Some(0);
    s.outlet = Some(Outlet {
        cell: 0,
        sill_m: 0.125,
        rating: vec![[0.0, 0.0], [0.125, 0.25], [0.375, 0.5]],
    });
    s
}

#[test]
fn rated_outlet_decay_is_first_order_above_the_sill() {
    run(|cx| {
        // A = 1 m², Q = 2 (h - 1/8) m³/s on the first rating interval.
        // The initial excess is 1/8 m. Compare the water left after 0.5 s.
        let owner = Runoff::new(rated(), 1, cx).unwrap();
        let state = owner.state(vec![at_rest(0.25)]).unwrap();
        let inputs = owner.inputs(0.0, 0.0, 0.0, 0.0, 293.15);
        let result = check_temporal_order(
            &owner,
            "rated-outlet-recession",
            &state,
            0.5,
            &[16, 32, 64, 128],
            1.0,
            |_, _, u| u.copy_from_slice(&inputs),
            |s, t| (s.cells()[0].depth_m - 0.125 * (1.0 + (-2.0 * t).exp())).abs(),
            cx,
        )
        .unwrap();
        eprintln!(
            "recession order={} errors_m={:?}",
            result.verdict.fit.observed, result.errors
        );
        assert!(result.errors[3] < 0.0002);
    });
}

#[test]
fn rating_is_interpolated_and_a_cell_can_dry_and_rewet_without_mass_repair() {
    run(|cx| {
        let owner = Runoff::new(rated(), 1, cx).unwrap();
        let mut state = owner.state(vec![at_rest(0.375)]).unwrap();
        let out = evolve(&owner, &mut state, 0.01, 0.0, cx);
        assert_eq!(out[6], -0.375 * RHO);
        assert!((out[9] - (0.375 - 0.00375)).abs() < 1e-15);
        let out = evolve(&owner, &mut state, 18.0, 0.0, cx);
        assert!((out[9] - 0.125).abs() < 1e-13);
        assert_eq!(out[10], 0.125);

        let mut s = rated();
        let o = s.outlet.as_mut().unwrap();
        o.sill_m = 0.0;
        o.rating = vec![[0.0, 0.0], [1.0, 1000.0]];
        let fast = Runoff::new(s, 1, cx).unwrap();
        let mut state = fast.state(vec![at_rest(0.01)]).unwrap();
        let dry = evolve(&fast, &mut state, 0.01, 0.0, cx);
        assert_eq!((dry[6], dry[9], dry[11]), (-RHO, 0.0, 0.0));
        let wet = evolve(&fast, &mut state, 0.01, 0.02, cx);
        assert_eq!(wet[9], 0.0002);
        assert_eq!(state.cells()[0].speed_m_s(), 0.0);
    });
}

#[test]
fn component_balances_open_streams_heat_and_storage_and_roundtrips_the_state() {
    run(|cx| {
        let mut s = rated();
        s.shape = [3, 2];
        s.bed_m = vec![0.1, 0.1, 0.0, 0.1, 0.1, 0.0];
        s.friction = Some(Friction::Manning {
            n: 0.035,
            source: "analytic control".into(),
        });
        s.outfall = Some(Edge::North);
        let owner = Runoff::new(s, 6, cx).unwrap();
        let old = owner
            .state(vec![
                Cell {
                    depth_m: 0.25,
                    discharge_m2_s: [0.04, 0.01]
                };
                6
            ])
            .unwrap();
        let mut next = owner.state(vec![Cell::default(); 6]).unwrap();
        let inputs = owner.inputs(0.001, 0.02, 5.0, 3.0, 293.15);
        let dt = 0.01;
        let case = Case {
            state: &old,
            stale: &next,
            dt_s: dt,
            inputs: &inputs,
        };
        check_component(&owner, &case, cx).unwrap();
        check_zero_alloc_propose(&owner, &case, 2, 10, |f| allocations::allocations_of(f), cx)
            .unwrap();
        let mut out = [f64::NAN; 14];
        let Proposal::Step(receipt) = owner
            .propose(&old, dt, &inputs, &mut next, &mut out, cx)
            .unwrap()
        else {
            panic!("step unexpectedly shortened")
        };
        assert!(receipt.dissipated_j > 0.0 && out[4] < 0.0 && out[6] < 0.0);
        let ports = owner.ports();
        let layout = PortLayout::new(ports).unwrap();
        audit_mass_step(
            ports,
            &layout,
            dt,
            &inputs,
            &out,
            owner.stored_mass_kg(&old).unwrap(),
            owner.stored_mass_kg(&next).unwrap(),
        )
        .unwrap()
        .unwrap();
        audit_step(
            ports,
            &layout,
            dt,
            &inputs,
            &out,
            &receipt,
            owner.stored_energy_j(&old).unwrap(),
            owner.stored_energy_j(&next).unwrap(),
        )
        .unwrap();
        let mut words = Vec::new();
        assert!(owner.encode_state(&next, &mut words));
        assert_eq!(owner.decode_state(&words).unwrap(), next);
        words[0] = (-0.1_f64).to_bits();
        assert!(owner.decode_state(&words).is_none());
        assert!(
            matches!(owner.propose(&old,1.0,&inputs,&mut next,&mut out,cx),
            Ok(Proposal::Shorten {dt_s}) if dt_s == owner.limit_dt_s(&old,1.0).unwrap())
        );
    });
}

#[test]
fn refuse_missing_drag_bad_curves_negative_depth_and_backpressure() {
    run(|cx| {
        let mut s = rated();
        s.friction = None;
        assert!(matches!(Runoff::new(s, 1, cx), Err(Refusal::FrictionCard)));
        for last in [[0.125, 0.26], [0.25, 0.0], [0.25, 0.25]] {
            let mut s = rated();
            s.outlet.as_mut().unwrap().rating[2] = last;
            assert!(matches!(Runoff::new(s, 1, cx), Err(Refusal::Boundary)));
        }
        let owner = Runoff::new(rated(), 1, cx).unwrap();
        for c in [
            at_rest(-0.1),
            Cell {
                depth_m: 0.0,
                discharge_m2_s: [0.1, 0.0],
            },
        ] {
            assert_eq!(owner.state(vec![c]), Err(Refusal::Cell(0)));
        }
        let over = owner.state(vec![at_rest(1.0)]).unwrap();
        let mut next = over.clone();
        let mut inputs = owner.inputs(0.0, 0.0, 0.0, 0.0, 293.15);
        assert_eq!(
            owner.propose(&over, 0.01, &inputs, &mut next, &mut [0.0; 14], cx),
            Err(Refusal::OutsideRating)
        );
        inputs[6] = 20.0;
        assert_eq!(
            owner.propose(&over, 0.01, &inputs, &mut next, &mut [0.0; 14], cx),
            Err(Refusal::Ports)
        );
    });
}
