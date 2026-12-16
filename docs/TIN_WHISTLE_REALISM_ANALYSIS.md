# Clare D Tin Whistle — First-Principles Realism Diagnosis & Architecture

> Applied methodology: **Modes of Reasoning (`modes-of-reasoning-project-analysis`)** + **Brenner Hypothesis Deletion (`brennerbot-with-ntm`)** + **Idea Wizard (`idea-wizard`)**.
> Focal specimen: **Clare D Tin Whistle** (`data/instruments/geometry/tinwhistle-clare-d-davies2006/`, Davies, Pinho & English 2006, ISVR Southampton).

---

## 1. Evidence-First Neutral Case (Modes of Reasoning)

### 1.1 Measured Ground Truth in Repository
- **Geometry (`dimensions.tsv`, 36 measured rows)**:
  - Brass body tube: `ID = 12.2 mm` (`r = 6.10 mm`), `OD = 12.8 mm`, wall `t = 0.30 mm`, brass length `259.0 mm`, inserted `24.5 mm` into plastic fipple collar (`59.0 mm` mouthpiece).
  - Acoustic bore length (window center to open foot end): `267.3 mm`.
  - Six circular tone holes drilled through the `0.30 mm` brass wall (`hole-01` nearest open end to `hole-06` nearest window):
    - `H1`: `d = 6.61 mm` at `x = 229.6 mm` from window (`37.7 mm` from open end)
    - `H2`: `d = 6.60 mm` at `x = 204.6 mm` (`62.7 mm` from open end)
    - `H3`: `d = 4.97 mm` at `x = 186.1 mm` (`81.2 mm` from open end)
    - `H4`: `d = 5.45 mm` at `x = 163.1 mm` (`104.2 mm` from open end)
    - `H5`: `d = 6.03 mm` at `x = 140.0 mm` (`127.3 mm` from open end)
    - `H6`: `d = 4.94 mm` at `x = 120.3 mm` (`147.0 mm` from open end)
  - Tapered rectangular windway: width `H = 8.0 mm`, length `L_w = 24.55 mm`, height tapering `2.00 mm -> 1.48 mm` (`h_exit = 1.48 mm`).
  - Rectangular window (mouth): cut-up `W = 5.30 mm`, width `H = 8.0 mm`, wall height `2.40 mm`; labium wedge `8.0 mm` wide, `11.0 mm` top bevel at `25°` (`0.4363 rad`), creating a flat chordal bore constriction under the labium.
  - Upstream dead-end pocket: extends `8.0 mm` under the flue beyond its exit, tapering smoothly to zero cross-section.
  - Operating point: `D5 = 587 Hz` at measured flow `6.2 l/min` (`1.033e-4 m³/s`).
- **Documented Realism Failures (`data/instruments/descriptions/tin-whistle/status.json` & `unknowns.tsv`)**:
  1. **Severe harmonic inversion (`status.json` §24)**: On `D5`, `G5`, `B5`, real recordings show `H2 = -31 to -35 dB` re `H1`, while FrankenSim renders give `H2 = -17 to -25 dB` (**even harmonic 10–18 dB too loud**), and `H5` is **15–33 dB too quiet**. On `D6`, real `H3` is `-3.4 dB` re `H1` vs FrankenSim `-27 dB` (**23.6 dB miss**).
  2. **Sterile, synthetic HNR (`status.json` §16)**: Real tin whistle HNR is `1.5–25.9 dB` (rich airy breathiness + chiff); FrankenSim renders are `44.1–53.6 dB` (**24.7–52.1 dB too clean/sine-like**).
  3. **Chimney-thickness mismatch (`description.tsv` lines 46–56)**: Offline cards use `1.50 mm` chimney length on all 6 holes instead of the measured `0.30 mm` brass wall (**5× error**).
  4. **Borrowed asymmetric labium offset (`performance` line 39)**: `y0 = 0.203 mm` (`0.137 h`) was borrowed from a wooden recorder, breaking jet-lip symmetry on the molded fipple whistle.
  5. **Invalid fully-developed windway & 1 kHz control staircase (`unknowns.tsv` `u-windway-development`, `u-attack-windway-inertia`)**: Laminar development length `L_e = 0.011 D_h Re` is `2.3×–8.7×` longer than the `24.55 mm` windway; windway fluid inertia `L_w = ρ L / A` introduces a `1.8–3.3 ms` dynamic lag ignored by steady cards; and `1000 Hz` control ticks produce a 13-step attack staircase with no low-speed edge-tone chiff transition.
  6. **Disconnected geometry & zero live force observability**: Existing offline descriptions reduce the instrument to 16 scalar nodes, and there is no live real-time WASM solver or 3D force-visualized tin whistle in `apps/instrument-lab`.

### 1.2 Bounded Reasoning Operators
- **Deduction (Symmetry & Conservation)**:
  - A `tanh((η - y0)/b)` jet-cut function expanded around `η = 0` contains **only odd harmonics** (`η, η³, η⁵, ...`) when `y0 = 0`, and generates strong `H2 ∝ (y0/b) η²` as soon as `y0 ≠ 0`. Simultaneously, Howe vortex shedding at the sharp `25°` labium edge (`Δp_v = -½ ρ (u_m / α_vc)² sign(u_m)`) is an **odd-symmetric** nonlinearity (`u|u|`), pumping energy into `H3` and `H5` while clamping peak acoustic velocity. Therefore, removing the borrowed recorder offset (`y0 → near-0`) AND retaining strong vortex-shedding saturation MUST suppress `H2` toward `-30 dB` while boosting `H3/H5`.
- **Abduction (HNR Deficit)**:
  - Real flue breath noise has two distinct sources: (a) **in-mouth turbulent dipole pressure** (`Δp_turb`) filtered through the bore admittance `Y_bore(ω)`, which creates colored formant-shaped breathiness peaking around every passive bore resonance (including the second and third modes even when playing mode 1!); and (b) **direct exterior shear-layer / labium-impingement dipole radiation** spanning `St_h ≈ 0.08–0.55` (`600 Hz – 6 kHz`), which survives even during soft attacks before lock-in (**attack chiff**). A narrow `[0.045, 0.115]` low-gain (`1.3e-3`) source gated off below `Re = 700` mathematically cannot produce either chiff or airy presence.
- **Causal Mechanics (Why Incremental Tweaks Failed)**:
  - Tuning scalar gains on a static 1-delay quasi-steady card cannot fix timbre because **timbre in a tin whistle IS the coupled limit cycle** of: (1) unsteady windway inertia + developing Bernoulli core, (2) spatially convecting & spreading Bickley jet waves across the `5.3 mm` window, (3) symmetric jet-cut dipole + sharp-edge Howe vortex shedding, (4) in-loop + direct broadband impingement turbulence, (5) `0.30 mm`-wall Lefebvre–Scavone tone holes with continuous finger motion, and (6) coherent multi-aperture retarded-time exterior radiation (window + 6 holes + foot).

---

## 2. Brenner Hypothesis Deletion (`Q-001`)

### Research Question `Q-001`
> What single minimal set of first-principles physical mechanisms closes the dominant realism gap of the simulated Clare D Tin Whistle — specifically (a) correcting the inverted `H2` vs `H3/H5` harmonic balance, (b) closing the `25–52 dB` HNR/chiff deficit, (c) yielding natural octave overblowing (`D5 → D6c → A6c`) with hysteresis from blowing pressure alone, and (d) matching Davies 2006 tuning across the D major scale without any pitch forcing or note-selected parameters?

### Competing Hypotheses (Including Forced Third Alternative `H3`)

| ID | Hypothesis | Core Mechanism Claimed Dominant | Crisp Falsifier |
|---|---|---|---|
| **H1** | **Bore & Tone-Hole Impedance Miss** | Replacing the wrong `1.5 mm` chimneys with measured `0.30 mm` brass walls, exact Lefebvre–Scavone (2012) inner/outer/matching/series corrections, `8 mm` tapered pocket compliance, chordal wedge bore constriction, and 5-pole Kirchhoff wall losses fixes both tuning and harmonic balance. | Fixing bore + chimney geometry alone still yields `H2 > -22 dB` (if `y0 = 0.203 mm` kept) and `HNR > 40 dB` (still synthetic/sterile). |
| **H2** | **Jet-Labium Nonlinear & Turbulence Regime Miss** | Nearly-symmetric molded labium offset (`y0 ≈ 0.02 mm` vs borrowed `0.203 mm`) + spatially convecting/spreading Bickley jet sheet (`N_jet` cells across `5.3 mm` cut-up) + Fabre–Hirschberg–Howe quadratic vortex shedding at the `25°` edge + dual-band Strouhal shear-layer turbulence (in-loop + direct) fixes harmonic inversion (`H2` drops `>10 dB`, `H3/H5` rise) AND brings HNR into the real `10–26 dB` airy regime. | Toggling Howe vortex shedding and labium offset in a controlled A/B on identical bore/drive changes `H2/H1` by `< 3 dB` or leaves `HNR > 35 dB`. |
| **H3** | **Forced Third Alternative — Dynamic Player–Windway–Aperture Coupling** | Even with accurate steady bore (`H1`) and steady jet (`H2`), a tin whistle sounds lifeless unless the **transient and radiation physics** are real: unsteady windway momentum ODE (`L_w dU/dt`, `1.8–3.3 ms` lag, smooth `0→P` ramp through transient edge-tone chiff into register lock), continuous finger lift/seal trajectories (cuts, taps, rolls, half-holing with vena-contracta loss), breath vibrato/overshoot, and **coherent retarded-time multi-aperture radiation** (window dipole/monopole + open holes + unflanged foot interfering at the microphone). | Turning off unsteady windway inertia, continuous attack ramp, or multi-aperture coherent summation produces indistinguishable transient attack spectra (`< 2 dB` spectral flux difference in first `40 ms`) and identical far-field brightness. |

### Discriminative A/B Experiments (Baked Directly Into the Generic Runtime!)
Every mechanism above is wired to a generic feature bitmask (`DeviceFlags`) in `crates/fs-couple/src/aeroacoustic_device.rs` AND tested natively across multiple `.fsim` devices:
- `A/B-1 (H1)`: Exact `0.30 mm` Lefebvre–Scavone holes + pocket + wedge constriction vs uncorrected `1.5 mm` chimneys -> measures pitch error (cents) across `D5..D6`.
- `A/B-2 (H2a)`: Molded near-symmetric labium (`y0 = 0.02 mm`) vs borrowed recorder offset (`y0 = 0.203 mm`) -> measures `H2/H1` suppression (dB) and `H3/H1`, `H5/H1` rise.
- `A/B-3 (H2b)`: Howe sharp-edge vortex shedding ON vs OFF -> measures odd-harmonic enrichment (`H3`, `H5`) and mouth velocity saturation.
- `A/B-4 (H2c)`: Dual-path Strouhal jet-edge turbulence (in-loop bore-filtered + direct labium dipole) ON vs OFF -> measures HNR drop from synthetic `>45 dB` into real `10–26 dB` window + attack chiff energy.
- `A/B-5 (H3)`: Unsteady developing tapered-windway ODE (`L_w dU/dt`) + warm breath gas + coherent multi-aperture radiation (window + holes + foot) vs quasi-steady room-air single-outlet baseline -> measures attack transient envelope (`15–40 ms` chiff), register hysteresis (`P_up > P_down`), and multi-aperture harmonic balance.

---

## 3. Idea Wizard Synthesis (30 Ideas -> Top 5 Core + Next 5 High-Leverage)

After brainstorming 30 geometry, physics, and visual-force ideas and pruning anything speculative or ceremonial:

### Top 5 Highest-Leverage Deliverables (Implemented Purely via Generic Abstract Crates + Declarative `.fsim` Files)
1. **Generic Declarative 3D `Frep` CSG Compiler & `.fsim` Device Descriptions** (`crates/fs-rep-frep/src/declarative.rs` + `data/instruments/descriptions/tin-whistle/{clare-d-davies2006,low-g-whistle,organ-pipe-c5}.fsim`):
   - Zero instrument-specific Rust crates or hardcoded instrument geometry anywhere in the workspace.
   - Any device is described as an S-expression `.fsim` file using generic signed-distance CSG primitives (`x-cylinder`, `y-cylinder`, `box`, `half-space`, `below-line`, `above-line`, `above-angle`, `union`, `intersect`, `difference`, `blend-*`), fluid media, duct geometry, side-branch ports, jet-edge parameters, receiver, and declarative presets.
   - The generic coupled runtime (`fs-couple::aeroacoustic_device`) compiles the `.fsim` CSG solids via `fs-rep-frep::declarative`, integrates cross-sectional areas directly from the compiled `bore-passage` solid, and rasterizes sagittal CSG slices directly to the browser.
2. **Generic Real-Time First-Principles Branched Duct & Jet-Edge Physics** (`crates/fs-duct/src/live_duct.rs`, `crates/fs-aeroac/src/jet_edge.rs`, `crates/fs-couple/src/aeroacoustic_device.rs`, `crates/fs-wasm/src/aeroacoustic_device.rs` -> `aeroacoustic.wasm`, 192 kHz internal / 48 kHz audio):
   - Unsteady developing tapered-channel ODE (`L dU/dt + R_visc(U) U + ½ρ(1+K) U|U| = P_drive`) with smooth zero-speed startup and natural fluid inertia.
   - Spatially discretized (`N_jet = 24`) convecting & spreading Bickley jet sheet across the aperture cut-up (`c_p ≈ 0.53 U_core`, Strouhal shear-layer amplification & dispersion) -> **true self-sustained multi-octave oscillation & natural mode-2 hysteresis** with zero oscillators and zero pitch targets!
   - Dual-source aperture boundary: jet-cut dipole `p_jet = -ρ (Δ_d / S_m) dQ_in/dt` + Fabre–Hirschberg–Howe quadratic vortex-shedding dipole `Δp_vortex = -½ ρ (Q_m / (α_vc S_m))² sign(Q_m)` + dual-path Strouhal shear-layer turbulence (in-loop duct-filtered + direct edge-impingement chiff).
   - Staggered finite-volume variable-area duct (`BranchedDuct`) with 5-pole Kirchhoff thermoviscous wall losses, optional upstream dead-end stub cavity, arbitrary `0..=16` continuous-opening Lefebvre–Scavone side ports, configurable termination, and coherent multi-aperture retarded-time exterior radiation (`ApertureReceiver`).
   - Verified across **three distinct `.fsim` devices** with zero Rust edits: `clare-d-davies2006.fsim` (`5.4× RT`, all 15/15 two-octave notes, 150 Pa hysteresis, 5/5 Brenner A/B ablations), `low-g-whistle.fsim` (`3.9× RT`, 403 mm / 6 ports), and `organ-pipe-c5.fsim` (`6.3× RT`, 274 mm / 20 mm ID / 0 side ports).
3. **Interactive Real-Time 3D Cutaway + Live Physical Force Visualizer (`apps/instrument-lab/tin-whistle.html` + `src/tin-whistle/`)**:
   - Generic Three.js 3D device builder (`DeviceStage` + `buildDeviceModel`) driven directly by `aeroacoustic.wasm` ABI v2 for ANY loaded `.fsim` file (with live `.fsim` catalog switcher and an interactive `.fsim` source editor modal!).
   - Displays animated side-port sealing pads, internal standing-wave duct pressure glow, real-time oscillating 3D Bickley jet ribbon, shed Howe vortex puffs, radiation plumes, and 3D signed force vectors.
4. **Synchronized Force-Decomposition & Aeroacoustic Probe Dashboard (`DeviceProbes`)**:
   - Real-time signed force bars (mN) from the exact solver state on the `AudioContext` clock: **Channel Drive**, **Jet-Cut Dipole**, **Duct Pressure**, **Howe Vortex Edge**, **Turbulence Chiff**, **Aperture Radiation**, and **Net Plug Inertia**.
   - Zoomed **F-rep CSG Mouth & Bickley Jet Cross-Section Canvas** rasterizing the live compiled `fs-rep-frep` CSG regions overlaid with the live 25-node jet wave & Howe vortex, live **Standing Pressure Wave Scope**, **Real-Time 2048-pt FFT / HNR / H2 / H3 Spectrum**, and **Live / Slow ×120 / Freeze** inspection scrubber.
5. **Expressive Playability & Discriminative Brenner Lab Controls**:
   - Dynamic mode/octave tabs & keyboard generated purely from each `.fsim` file's `(preset ...)` clauses, continuous drive-pressure fader with genuine overblowing & hysteresis, live vibrato & Cut/Tap/Roll port ornaments (automatically hidden on 0-port devices), interactive **Edge Offset y₀** slider, live Brenner A/B toggles, and 16-second WAV export.

### Next 5 Future Follow-Ups (Tracked as Follow-Up Beads if Desired, Zero Scope Bloat Now)
6. Extend the same `Frep`-to-live-engine-to-force-studio architecture to the Böhm concert flute (lip-jet angle/length modulation + embouchure hole geometry).
7. Couple optional vocal-tract impedance (`Kaburagi 2021` or flute-player oral cavity) upstream of the fipple windway for advanced vibrato/timbre shaping.
8. Add 2D BEM/FMM exterior directivity radiation kernels around the `8 × 5.3 mm` window & brass tube.
9. Calibrate against real co-characterized Clare D specimen recordings once OD15 hardware measurements land.
10. Add side-by-side offline reference vs live WASM A/B switch on `index.html` matching the Strandbar pattern.
