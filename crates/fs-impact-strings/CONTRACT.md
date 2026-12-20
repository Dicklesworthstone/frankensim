# Impact assembly and pressure receiver

The assembly prepares tensioned spans and a modal support from explicit
geometry, material and contact inputs. It uses `fs_modal` for modal flow,
`fs_couple::fiber_pad` for compression and creep, and
`fs_couple::flexure_link` for driven beam motion. Signed surface velocities
feed a Rayleigh half-space receiver. `PressureStream::step_pressure` yields
pascals. Float output uses a fixed declared full-scale pressure.

The browser binding maps the piano description and controller events onto
this system. The keyboard, score and sensor choices belong to this assembly.
An independent user of the mechanical blocks needs none of them. The
published dimensions, estimated losses and extension assumptions are in
`data/instruments/descriptions/piano`. The unbound wire spectrum is an
estimate. The model omits unresolved coordinates and reports retired energy.

G0 and G3 tests cover contact force, energy, material substitutions and
pressure decimation. G5 checks replay and copying within a single build.
No cross-ISA bit identity, measured specimen accuracy, perceptual grade,
or universal real-time rate is claimed.
