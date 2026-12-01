# Geometry to radiated pressure: an offline percussion reference

The example now composes the existing mechanical and exterior-acoustic owners.
The boundary and observer triangle quadrature, whole-band formulation, and
reusable geometry preparation described below have **not yet passed a native
regression or WAV run**. The current build attempt exhausted available disk
space during dependency compilation, before either `fs-bem` or the percussion
tests ran. Independent quadrature checks verify the new static triangle formulas
and reduced transfer witnesses; they do not establish that a complete source
bake passes the numerical-power and filter gates. No new native WAV, listening
result or real-time benchmark is claimed. A failed solve/fit aborts export.
This is not yet a full-band or calibrated instrument.

For the recorded-reference comparison, render budget and WAV receipts, see the
[percussion audio acceptance bench](ACCEPTANCE.md).

## Commands

From the workspace root, on the repository's supported Rust toolchain:

```sh
# One second of 48 kHz mono pressure, 1 Pa mapped to digital full-scale.
cargo run --release -p fs-couple --example percussion -- --shell-profile crates/fs-couple/examples/percussion/estimated-splash.profile splash-wav 48000 1.0 > splash.wav
cargo run --release -p fs-couple --example percussion -- --drum-spec crates/fs-couple/examples/percussion/estimated_drum.fsd drum-wav 48000 1.0 > drum.wav

# Finite-distance microphone: actual point pressure, not a far-field shortcut.
cargo run --release -p fs-couple --example percussion -- --shell-profile crates/fs-couple/examples/percussion/estimated-splash.profile splash-mic 48000 1.0 > splash-mic.wav
cargo run --release -p fs-couple --example percussion -- --drum-spec crates/fs-couple/examples/percussion/estimated_drum.fsd drum-mic 48000 1.0 0.08 0.05 0.35 > drum-mic.wav

# The original mechanical CSV paths remain available at their original 2 us step.
cargo run -p fs-couple --example percussion -- --shell-profile crates/fs-couple/examples/percussion/estimated-splash.profile splash 4096 > splash.csv
cargo run -p fs-couple --example percussion -- --drum-spec crates/fs-couple/examples/percussion/estimated_drum.fsd drum 4096 > drum.csv

# Added skin and acoustic-composition regressions.
cargo test -p fs-plate shell::reduction::radiation
cargo test -p fs-couple --example percussion
```

The WAV count is audio frames, not mechanical steps; maximum 480000 frames.
The full-scale pressure is explicit and strictly positive. No peak normalization
or hidden gain adjustment is applied. Clipped sample count and peak pressure
are printed to stderr. The candidate WAV is written only after every requested
mechanical and acoustic sample succeeds. A redirection shell can still create
an empty destination file if the program refuses. Native runs may be expensive:
81 dense BEM frequency solves precede the mechanical solve in the default band.

## WAV receipt and audio claims

Every successful WAV or microphone command emits one line to stderr beginning with
`percussion_wav_receipt ` after it flushes the binary WAV to stdout. The JSON
record gives the command, sample rate, frames, fitted receiver band in Hz and
retained elastic instrument mode count. The count includes both heads, the
elastic barrel and snare wires on a drum, or the elastic modes of each selected
cymbal. Rigid translations and tilts, hardware, strikers and cavity air are
excluded. The fitted band describes the acoustic transfer used for this WAV.

The renderer sets `bench_verdict` to `not_run`. The [acceptance bench](ACCEPTANCE.md) compares
the rendered WAVs with the recorded reference set and writes the measured
verdict. To promote an articulation's row in `instrument-claims.json` to
`green`, retain the bench summary in the repository and cite its relative path
as `kind: receipt`. The registry check looks for `bench_verdict: pass` under that
articulation in a `frankensim-percussion-bench-v1` summary.

## Physical path and reusable pieces

`ShellReduction::radiation_surface` constructs both physical faces of the same
curved, tapered shell plus its outer rim and mounting-hole walls. Physical axial
rotations contribute through `u_skin = u_mid + theta cross offset`; the side
walls do not silently lose rotary motion. Mode normalization and ordering remain
those of the mechanical reduction. A pressure-force projection is the negative
area-weighted transpose of outward velocity, preserving the sign of interface
power. This projection is available for future loading, but the example does
not yet apply the exterior pressure back to the mechanics.

The drum adapter constructs the two existing film meshes, rigid bearing-edge
annuli and a subdivided outer cylindrical shell at the supplied actual outer
radius and depth. It does not acoustically replace the shell with a cylinder
at the smaller clear film radius. Both mechanical film coordinates point down;
outward top velocity is negative, bottom velocity is positive. The diagnostic
internal pressure is positive for net compression; its former CSV sign was
reversed. The mechanical volume-spring Hamiltonian is unchanged.

The boundary uses `fs-bem::helmholtz`'s batch radiation solve with exact
triangles. One frequency shares its matrix/factorization across all modes.
Normal velocities for a unit generalized acceleration obey `v = i a/omega`
under BEM's `exp(-i omega t)` convention. Materially negative radiated power
beyond the solver's roundoff interval is refused, as are BEM work/resolution
limits. The default splash and drum each have 1024 exterior panels.

The entire frequency band uses one boundary operator. Plain CBIE is selected
when the actual closed body fits in a slab of width `h` satisfying
`k_max * h < pi`: the one-dimensional Dirichlet Poincare inequality excludes
all interior Dirichlet resonances in that band. A thin cymbal can satisfy this
bound even when its radius is large compared with the wavelength. If the bound
does not establish exclusion, the renderer retains Burton-Miller. It never
switches operators between frequency samples to hide a bad transfer.

For CBIE, `fs-bem` evaluates the static triangle single and double layers
analytically throughout the surface. It integrates the regular Helmholtz
remainders with an 8-by-8 Gauss rule for near interactions and a 4-by-4 rule for
far interactions; self remainders use the Gauss-Duffy rule. The self and nearby
opposite-face single layers retain the same static integral. This resolves the
narrow interactions between the cymbal's two skins: a fixed area quadrature can
miss most of the double-layer contribution at a 0.5 mm gap. Retaining the far
remainders' spatial moments also matters for weakly radiating bending motion.
The tests compare both signs and sub-millimetre gaps to independent closed
rectangular-panel integrals and exercise a closed thin plate. These changes do
not loosen the negative-power, resolution, or filter-error gates and do not
certify continuum convergence.

`PreparedCbieGeometry` computes those frequency-independent static integrals
once per source bake and borrows the exact immutable surface. Its two real
coefficients per panel pair require 16 MiB for a 1024-panel source. The declared
panel budget bounds the extra table to `16 * max_panels^2` bytes (64 MiB at the
default 2048-panel budget); this is additional to the existing dense solve
storage. The highest requested frequency must pass the original resolution
guard before table allocation or integration. Reservation is fallible and
geometry preparation polls cancellation between target rows.

The default bake therefore avoids 80 repetitions of the same static integrals.
All 81 frequency-dependent operators still integrate their dynamic remainders
and receive fresh matrices and LU factors, with every original training,
selection, and independent audit sample retained. This is reuse of an unchanged
calculation, not a measured wall-clock speedup. The ordinary one-shot BEM entry
points remain uncached, and Burton-Miller retains its original path. Frequency
assembly and LU are still synchronous between the existing cancellation polls.

The `*-wav` observer at `[1.5, 0.7, 1.5]` metres is an explicit **far-field** receiver,
not a close drum microphone. Its direction is projected before vector fitting,
so it needs one proper filter per retained generalized acceleration rather than
a full spherical-harmonic bank. `fs-vfit` owns fitting, stability and Tustin
realization. Negative-time BEM responses are conjugated and physical frequencies
are warped before fitting; omitting either changes the transfer's phase.

The percussion receiver explicitly calls `far_field_integrated`: the source
phase is integrated over each retained triangle with a 4-by-4 Gauss rule.
This preserves spatial moments of bending motion that a centroid sample loses.
The public centroid observer remains available to existing callers with that
numerical contract; the boundary solution and normalization are unchanged.

The origin-referenced far field can contain a geometric advance from the near
side of a finite source. It is delayed by the enclosing radius divided by sound
speed before fitting. The existing propagation line then applies only the
remaining `(range-radius)/c` delay and `1/r` once. The complete frequency-domain
phase remains that of the original field propagated by `range/c`. The delay
line uses its existing two-tap fractional interpolation, not an exact all-band
delay. The ten-source-radius admission is a screening rule, not a near-field
error certificate.

The separate `*-mic` commands use
`fs-bem::helmholtz::exterior_pressure_at_points_integrated`
at an actual finite position. Its Green representation retains near-field
terms as well as outgoing waves; the sound is not approximated by taking a
far-field direction and dividing by distance. The default microphone is
`[0.08, 0.05, 0.35]` metres in the geometry frame, with x/y in the head plane
and z upward. An optional complete x/y/z triple follows frame count and
full-scale. For the drum, the heads are at z = +/- depth/2.

Finite observation integrates complete Green kernels with a 4-by-4 rule for
well-separated triangles, and exact static terms plus 8-by-8 regular remainders
for near triangles. These fixed rules have no per-request error certificate.
The explicit adaptive near-field receiver retains its own integration and
diagnostics; this does not change its admission or work budget.

This owner already returns physical pressure INCLUDING spreading and travel.
Only a lower-bound travel delay `(range-enclosing_radius)/c` is peeled before
fitting and restored once by the existing propagation line. **No additional
1/r gain** is applied. A conservative rule requires the microphone to be
outside the source's enclosing sphere with at least two samples of remaining
propagation. Some physically exterior positions closer to a face are therefore
not admitted. This is a point-pressure reference, not a microphone capsule,
proximity-effect/electronics model or moving microphone. The same fit and mesh
accuracy limits still apply.

Mechanical steps are `1/768000 s`; the new renderer observes interval-average
modal acceleration without adding a force pulse. The existing causal integer
`Decimator` filters this observation by 16 before the 48 kHz transfer filters.
It does not filter the contact forces or modify the nonlinear energy state.
Its extra 47-audio-frame latency is retained; interval averages are tagged at
step end. The implicit mechanics remains the original `ImpactSystem`/`fs-phs`
owner. The observer errors are terminal for this example; no cross-owner retry
or rollback is asserted. Export uses the existing pressure PCM encoder.

## What the gates establish, and what they do not

There are 21 training, 20 order-selection and 40 independent final-audit BEM
frequencies from 40 to 1640 Hz. Per-input maximum and RMS complex errors are
normalized by that input's
largest sampled response, with limits 0.15 and 0.05. These are authored numerical
fit tolerances, not measured perceptual tolerances or a continuum certificate.
A refusal requires better resolution/order/sampling, not disabling the gate.
The same mesh supplies the training and held-out data: mesh error does not
vanish because a filter agrees with those data. The reference fit is evaluated
outside its checked band by a transient; **above-band transfer error is unknown**.
The output anti-alias filter does not restrict the input to the 1640 Hz fit band.

The estimated default splash still requests only 50–1200 Hz, and each default
head still requests 80–500 Hz. The shell host no longer imposes the former
32-mode reduction ceiling on supplied cymbal geometry: an explicit profile or
mesh may retain as many as 192 shell coordinates, provided the complete requested
window fits the mechanical Nyquist guard and the 131072 facet-mode cold-work
ceiling. Every eigenmode returned in that window is retained or the build refuses;
none is silently dropped to meet the budget. This makes multi-kHz nonlinear shell
experiments possible without fabricating an output shimmer, but it is not a
convergence result. Mesh resolution, in-plane/high-frequency completeness,
nonlinear transfer convergence, radiation fitting above its verified band,
contact-time-step convergence and aliasing remain major accuracy gates. A 48 kHz
WAV header does not by itself turn any finite basis into a full-band cymbal crash.

Exterior radiation is one-way and linear about the undeformed boundary. No
radiation mass/damping back-coupling, deformation-updated normals, microphone
capsule/electronics, air absorption, room, snare wires, vent flow, flexible maple
shell, full stand rocking, hand/grip model or flexible/anisotropic hickory stick
is inferred. The enclosed volume spring, the cavities and the exterior radiation
all use the instrument's declared ambient gas (rho c^2, rho and c); see
DRUM_SPEC.md. A complete timpani needs bowl/head/
air modes and their loading, not just rescaling the example's volume spring.

Geometry, material and contact provenance remain in [README.md](README.md).
The Zildjian manufacturer page confirms Z5A length, diameter, hickory, taper
category and oval tip, not its complete radius profile or tip compliance.
Kaselouris et al. supply the splash's diameter, bell diameter, mounting hole,
edge thickness and literature B20 constants, not a surveyed complete taper or
hammer map. Their paper uses a different, 394 mm stick. These facts were checked
against the primary sources on 19 September 2026:

- https://zildjian.com/products/5a-drumsticks
- Kaselouris et al., *FEM-BEM Vibroacoustic Simulations of Motion Driven
  Cymbal-Drumstick Interactions*, Acoustics 2023, DOI 10.3390/acoustics5010010;
  https://www.mdpi.com/2624-599X/5/1/10

Native regressions have been added for skin closure/rotation, reciprocity, drum
outer dimensions and opposite head motion, acceleration phasors, held-out fit
phase, source-delay decomposition, propagation scale/delay and compression sign.
Independent Python geometry checks reproduce the polygonal drum volume to
2.43e-17 m^3 and head volume derivatives to 1.75e-10 relative error over four
meshes. An independent real rational least-squares oracle reproduces a known
two-state transfer on the withheld warped grid to 1.30e-15; it is **not execution
of fs-vfit**. These checks do not establish compilation, native acoustic quality
or real-time performance.

Three additional Rust regressions cover finite-point admission versus far field,
no double distance gain, and the existing Green evaluator plus delay peeling.
An independent 64-by-128 spherical surface quadrature of a known translating
(dipole) field matches its analytic finite-distance pressure to below 1e-13
relative error at four microphone ranges. At k*r=0.2 its pressure magnitude is
5.099 times the far-field approximation, so the distinction is load-bearing.
That independent calculation is not execution of the Rust BEM or its new tests.

Two further Rust regressions compare triangle far-field phase against an
analytic rectangular-aperture integral and default finite pressure against
independently adaptive Green rows for the same thin-plate boundary trace.
An independent 192-triangle, 1 mm plate calculation at 1640 Hz found about
4.4% far-transfer error and up to 3.2% default finite-microphone error from
centroid observation. The new 4-by-4 rule agreed with an 8-by-8 reference to
below 2.3e-8 relative error across sixteen bending fields at those observers.
This reduced calculation establishes a material observer discrepancy; it does
not validate the native cymbal or drum WAV path.

The focused native checks still required for the current quadrature repair are:

```sh
cargo test --release -p fs-bem --lib helmholtz
cargo test --release -p fs-couple --example percussion
cargo run --release -p fs-couple --example percussion -- --shell-profile crates/fs-couple/examples/percussion/estimated-splash.profile splash-wav 480 20 > splash-smoke.wav
```

The short splash request retains the full default source basis and 40–1640 Hz
acoustic preparation while allowing the far-field propagation delay to elapse.
In particular, correcting the
triangle kernels does not prove that every weakly radiating elastic mode passes
the existing power gate; far-panel discretization and fit error remain subject
to those unchanged checks. The small vented-snare regression explicitly verifies
that its coarse boundary refuses the default 1640 Hz band, then requests a
resolved 40–500 Hz band covering its complete retained 80–500 Hz head window.

### Close-microphone multipole near-field refusal (`frankensim-1z1gz`)

Native execution confirms that `splash-wav` (`Receiver::FarField`) fits all 30 modes at `order <= 6` and renders, whereas `splash-mic` (`Receiver::FinitePoint([0.08, 0.05, 0.35])`, `range = 0.3625 m`, `radius = 0.1003 m`, `propagation_delay_s = 0.7643 ms`) fits modes 0..25 at `order <= 8` (`independent_audit_rms = 3.85e-5 .. 3.53e-2`) and refuses on mode 26 (`1077.88 Hz`, `m = 8` azimuthal multipole on the 16-sector mesh) with `max = 0.1064, rms = 0.0724` at order 6, `max = 0.1578, rms = 0.0759` at order 8, and `max = 0.146, rms = 0.0743` at order 24 against the `0.15 / 0.05` relative gate:

- Peak transfer magnitude on mode 26 is `7.1169e-14 Pa/(m/s^2)` (`236 dB` below mode 0's `4.4831e-2 Pa/(m/s^2)`).
- From `40..1000 Hz` (`k r < m`), `exterior_pressure_at_points_integrated` is dominated by the static/incompressible Laplace multipole near-field (`1.47e-15 .. 5.15e-15 Pa/(m/s^2)` with zero retardation phase `arg(p_raw) ≈ 0°`, because `Im G_k = sin(k r)/(4 pi r)` expands in even powers `r^{2l}` that are orthogonal to `cos(8 theta)` on the symmetric 16-sector mesh up to `O((k r)^17)`), before the propagating `(k a)^8` radiation term rises 50x to `7.12e-14 Pa/(m/s^2)` at `1640 Hz`.
- When `receiver_response` peels the shared traveling-wave delay `propagation_delay_s = (range - radius)/c = 0.7643 ms` (`shift_to_enclosing_sphere(..., -propagation_delay_s)`), the zero-phase Laplace near-field acquires an anticausal phase advance `exp(+s * tau_prop)` (`+360°` across `40..1320 Hz` on `s = +i omega`) at nearly constant amplitude.
- By Bode's gain-phase relationship, no stable proper rational model (`Re(p_k) < 0`) of any finite order can follow an anticausal phase advance `+omega * tau_prop` without simultaneous exponential gain growth; any stable fit must zero the `40..1080 Hz` near-field floor to fit the causal `1200..1640 Hz` radiative rise, leaving an irreducible `~7.2..7.6%` relative RMS residual on that `-236 dB` mode. The refusal is therefore the mathematically sound outcome of applying uniform per-mode relative holdout gates after peeling a traveling-wave delay from a finite-point multipole near-field.

## Air

The air is data, never a constant in code. The built-in reference instruments
load the committed record `examples/moist-air-20c-65rh.gas`. An imported description
declares its own `ambient,<gas record>` row, and `--gas-record FILE` overrides
either. The record is the shared declaration (`T_K P_PA RH`, `mixture ...`, or
`thermochemical ...`). A record that does not resolve refuses; there is no air
default. Each run prints which declaration supplied the air.

Thermochemical records use explicit normalized species, NASA-9 and transport
source packs, loaded once by the shared native gas loader:

```sh
cargo run --release -p fs-couple --example percussion -- \
  drum-mic 12000 --drum-spec path/to/drum.fsd \
  --gas-component path/to/species.pack path/to/nasa9.pack path/to/transport.pack \
  --gas-water none --gas-phase frozen
```

The description can contain, for example,
`ambient,thermochemical 293.15 101325 mole 1 supplied-species-id 1`; the identifier
must match the supplied species pack. Repeat `--gas-component` for mixtures.
`--gas-water SPECIES_ID` explicitly identifies water when present;
`--gas-phase liquid-water` requests the material owner's liquid-water saturation
admission. Neither water identity nor phase policy is inferred.

The same source registry resolves drum descriptions, cymbal profiles and
explicit meshes, a hi-hat pair and both of its referenced shell files, and
`--gas-record` overrides. The admitted state supplies drum compressibility,
distributed cavity acoustics and exterior radiation. Original composition,
phase admission and species/model/transport identities stay attached to the
run and appear in its ambient receipt. Missing, ambiguous or out-of-domain
sources refuse before construction; legacy moist-air and built-in mixture
records retain their existing numerical behavior. Source packs do not retune
the solid or add a damping term. A hi-hat squeeze film declares its gas
separately and uses these same source options; see [SQUEEZE_FILM.md](SQUEEZE_FILM.md).
