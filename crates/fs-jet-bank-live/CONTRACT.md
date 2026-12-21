# fs-jet-bank-live

The binding re-exports `SupplyLine` and `slot::ValveStroke` from
`fs-duct::live_duct`. Live and offline controls use the same `StagedValve`
clock. The rack supplies the pocket dimensions, command times and
choice of shared or independent pressure.

`SupplyLine` advances an axial feed with an optional dead-end pocket. It
receives simultaneous volume demands in m³/s. A positive draw lowers
the pressure at the near junction. The far end radiates to a reservoir.
The caller samples the current pressure perturbation in Pa before
advancing the connected loads, then submits their interval mean flows
together. This is a staggered acoustic coupling.

`SlotTube` describes a pressure-driven slot discharging across a tube
opening. `discharge` solves one implicit aperture exchange between the
jet and duct. The shear-layer pressure acts on the moving plug.
The microphone receives the outward opening and termination flows.
Only the vibrating gas produces the signal. The reduced plane-wave
duct, empirical spreading and turbulence closures, compact radiation
and specular room model do not resolve 3D turbulent flow or diffraction.
`ValveStroke` is a prescribed input trajectory. Valve mechanics and
regulator dynamics are outside this model.

The browser adapter accepts the existing 13-field pipe descriptions,
48 kHz clock and 1–128 frame requests. A rack contains at most 64
pipes. `shared_wind` selects the common feed and the separately supplied
rank remains independent. `render` returns pressure samples and
simultaneous probes. Failure invalidates the block. Replay requires
identical geometry, clock, build, random stream and control schedule.

G1 checks free-space pressure and first wall images. G2 measures the
pitch and release of a tube from a fixed geometry. G3 compares two
intermittent pneumatic tool loads with one equivalent downstream draw
and checks cancellation of a balanced supply and return. Tests cover
the numerical model and make no claim of measured room or supply fidelity.
