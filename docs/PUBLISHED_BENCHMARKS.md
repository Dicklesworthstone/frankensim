# FrankenSim beside published numbers

Five problems that other people defined and solved, or measured, run here with
FrankenSim's ordinary solvers. Each row gives the computed value beside the
published one, misses included. The tests that compute these numbers also read
this page, and fail if a row is no longer what the solver returns.

| Problem and quantity | FrankenSim | Published | Difference | Mesh or steps | CPU time |
| --- | --- | --- | --- | --- | --- |
| Andrews' squeezer, crank angle after 0.03 s | 15.81144 rad | 15.81077 rad | +0.00067 rad | 600 steps | 1 s |
| Rectangular Bricard linkage, z of point P2 after 9 s | -0.45734 m | -0.45719 m | -0.00016 m | 1000 steps | 1 s |
| Plate with convection (NAFEMS T4), temperature at the marked point | 18.19 °C | 18.3 °C | -0.11 °C | 24 x 40 cells | under 0.1 s |
| Plate with convection (NAFEMS T4), temperature at the marked point | 18.24 °C | 18.3 °C | -0.06 °C | 48 x 80 cells | under 0.1 s |
| Sound of a vibrating cylinder (NAFEMS R0083 CA2), k = 1 /m, pressure ratio at 20°, the worst of ten angles | 0.979 | 0.99 | -0.011 | 960 panels | 1 s |
| Sound of a vibrating cylinder (NAFEMS R0083 CA2), k = 2 /m, pressure ratio at 80°, the worst of ten angles | 0.426 | 0.41 | +0.016 | 960 panels | 1 s |
| Magnet with thin steel (TEAM 13), flux density in the plate at mid-height | 1.217 T | 1.330 T | -8.5 % | 57,330 cells | 24 s |
| Magnet with thin steel (TEAM 13), flux density in the channel at mid-height | 0.913 T | 0.985 T | -7.3 % | 57,330 cells | 24 s |
| Magnet with thin steel (TEAM 13), flux density in the plate at mid-height | 1.297 T | 1.330 T | -2.5 % | 163,836 cells | 209 s |
| Magnet with thin steel (TEAM 13), flux density in the channel at mid-height | 0.959 T | 0.985 T | -2.6 % | 163,836 cells | 209 s |

CPU times are for an optimized build on an Apple M5 Ultra.

## What the rows show

**Andrews' squeezer.** Seven links in three closed loops, driven by a constant
torque. The published angles come from a high-accuracy solution. Over all seven
joints the largest error is 0.00084 rad, and halving the step divides it by four.
The library that collects the problem also asks that energy drift stay below
1e-5 J over 0.05 s. That takes 8000 steps (drift 7.6e-6 J); 4000 steps miss it
(3.0e-5 J).

**Rectangular Bricard linkage.** Six bars that can move although a simple count of
their joints says they cannot. The solver is given independent closing equations
only, and the test checks that the one left out holds too. Over 10 s, P2 stays
within 0.6 mm of the published track at 1000 steps, and energy drifts by
1.2e-4 J where the library allows 1e-3 J.

**Plate with convection.** The published 18.3 °C is rounded. The exact series
solution is 18.254 °C, and the computed values approach it.

**Vibrating cylinder.** The reference is another program's result, printed to two
digits, not a measurement. Finer panels do not close the gap at 80°: 3744 panels
give 0.427. Ansys reports 0.424 for the same point, also above 0.41.

**Magnet with thin steel.** The references are measurements at 1000 ampere-turns.
The mean difference over 25 sections of the steel falls from 7.6 % with 57,330
cells to 2.1 % with 163,836, and almost every computed value is still too low. Both
meshes crowd around the 0.5 mm gaps between plate and channels. A separate run with
160,650 cells spread evenly was 13 % off, so the gaps matter more than the number
of cells. The 3000 ampere-turn case and the field in the air have not been
compared.

## Run them again

The definitions, material curves and published values are in
[`data/validation/published`](../data/validation/published). Change a published
value there and the test that reads it fails.

```bash
cargo test -p fs-mbd --test articulated_prescribed_bilateral_motion published
cargo test -p fs-conduction --test analytic nafems
cargo test -p fs-bem --test acoustics_core_e3 published
cargo test -p fs-em --test em_3d_gauged_e4 team_13
```

The last command runs a small magnet mesh, which is 22 % off on average. The
finer magnet meshes, the 8000-step squeezer and the finer cylinder panels need an
optimized build, for example:

```bash
cargo test --release -p fs-em --test em_3d_gauged_e4 team_13 -- --ignored --nocapture
```

## Where the numbers come from

| Problem | Edition | Sources |
| --- | --- | --- |
| Andrews' squeezer | IFToMM library description of 2016-04-18; Test Set for IVP Solvers, release 2.4 | [IFToMM](https://www.iftomm-multibody.org/benchmark/problem/Andrews'_squeezer_mechanism/), [IVP Test Set](https://archimede.uniba.it/~testset/report/andrews.pdf) |
| Rectangular Bricard linkage | IFToMM library files read 2026-12-22 | [IFToMM](https://www.iftomm-multibody.org/benchmark/problem/Rectangular_Bricard_mechanism/) |
| NAFEMS T4 | FEBSTA Rev. 1, October 1986 | [Ansys](https://ansyshelp.ansys.com/public/Views/Secured/corp/v251/en/ans_vm/Hlp_V_VMC6.html), [Altair](https://help.altair.com/hwsolvers/os/topics/solvers/os/nafems_test_problem_t4_r.htm) |
| NAFEMS R0083 CA2 | Report R0083, 2003 | [Altair](https://help.altair.com/hwsolvers/os/topics/solvers/os/nafems_test_problem_ca2_r.htm), [Ansys](https://ansyshelp.ansys.com/public/views/secured/corp/v252/en/ans_vm/vmr083ca2.html) |
| TEAM 13 | COMPUMAG definition file of June 2018 | [COMPUMAG](https://www.compumag.org/wp/wp-content/uploads/2018/06/problem13.pdf), [measurements as listed by NGSolve](https://ngsolve.github.io/TEAM-problems/TEAM-13/solution_of_team13_problem.html) |

The NAFEMS reports are sold and were not used; both NAFEMS problems are taken from
the public pages above. The IFToMM library is free for research and its files stay
with their owners, so only the numbers compared are quoted here.

## Not run

These problems are named in the project's plan. FrankenSim has no result for them,
and no test claims to run them.

- TEAM 10, steel plates around a coil with eddy currents
- TEAM 20, force on a pole piece
- TEAM 24, a rotational device in time
- TEAM 30a and 30b, single-phase and three-phase induction motors
- CFR engine pressure traces
- NASA computational aeroacoustics problems
- Sandia Engine Combustion Network spray
- Flow around an oscillating cylinder
- Gerotor pump with moving boundaries
