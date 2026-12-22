# fs-surface-accelerator

## Authority and units

The host accepts admitted `fs_vkplate::Instrument` assemblies. Grid and
observer geometry use metres, forces use newtons, and the solver clock is
in Hz. `pressure_history` advances that model in place and returns one Pa
trace per receiver at the internal rate. No monitor gain enters these data.
The `render-gpu` executable supplies a musical description and writes
decimated pressure to a floating-point WAV.

## Admission

`render-gpu` checks every score with `fs_vkplate::kit::parse_score` before
batch padding. It validates pressure samples before writing each WAV. Chunk
joins retain the decimation filter's support across the fade. G3 compares
full-history chunks against one continuous CPU run. Shorter pre-roll can
omit ringing from earlier strokes and has no equivalence guarantee.

`Batch::prepare` packs unstepped states. Each assembly needs the same
material, atmosphere, clock, grid operators, links, applied force program,
contacts, cavity operators and receiver taps. Initial motion and scheduled
impacts may differ. Preparation fixes the receiver geometry without stepping
time. An operator omitted by the device kernels must be refused, including
nonuniform cavity pressure, a dipole load, viscoelastic contact, a coupled
normal or sliding contact solve, Mindlin memory, and a nonpressure receiver.
The native CPU model retains those operators.

The device bindings receive the admitted batch and expose samples to a
callback in step, state, receiver order. Scratch and output capacity depend
on grid, batch and launch size. The dense Airy inverse costs quadratic space.
Callers supply a feasible budget and validated geometry. This interface
does not certify mesh accuracy or stability.

## Verification and limits

G1 checks a force-driven calibration piston against retarded baffled
pressure. G3 checks refusals after changing the mass, force or receiver.
Further tests check annular rest curvature, material viscosity, work
ordering and CPU trajectory repeatability. The CPU reference is deterministic
for one binary and machine. Reordered reductions, double-float arithmetic
and lower device precision can affect trajectories and contact timing.
Each device, precision and case requires its own comparison. Host tests
alone establish neither GPU equivalence nor throughput.
