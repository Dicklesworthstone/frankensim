# Live clarinet player

The playable Tosca page (`/clarinet/?play`) uses the 24-port B-flat specimen,
4C mouthpiece and Forestone reed. Try holding concert A4 (D on the Tosca
keyboard). The left thumb covers hole 18 while its edge depresses the
register lever for vent 24. In **Keywork**, select hole 18. Ease **Grip**
toward zero and watch the thumb lift. The aperture and the tone can change
even while you hold the same note. **Player** hides or reveals the hands
without changing the solve. **Anatomy** shows the flexor in red, the
extensor in teal, collateral ligaments in brown and the fingertip cushion
in gold.

In **Reed**, hold A4 and vary **Rest gap**. This offsets the player's
existing fitted lip gesture by up to 30 µm in either direction. The
command stays within the 400–650 µm range of this setup. The displayed
rest setting follows the compliant jaw. The instantaneous gap also
depends on the pressure and reed motion. The section magnifies blade
travel sixfold. The lip surface illustrates the support patch.

## Scope of the model

- The live build advances 12 coordinates at 6 kHz. Seven fingertips cover
  open holes, two little fingers operate banks of levers, and three rolls
  operate the register, throat and side keys. The right thumb has a fixed
  rest. A little finger unloads before crossing between paddles. A shared
  ring can hold a vent closed even if an adjacent finger lifts.
- Each digit uses a flexion synergy about a curved grip. Three joint
  excursions project to fingertip motion and tendon excursion. The
  14, 10 and 5 mm flexor moment arms are representative approximations
  informed by [Franko et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC3124620/).
  Thumb and roll geometry, segment lengths, reflected masses, activation,
  tendon limits, damping, ligament stiffness, web coupling, spring loads
  and duplicate paddle positions are engineering estimates. Mesh poses
  reconstruct the measured state of the solver. Palm, wrist and support
  posture are illustrative.
- A linear skin layer and a nonlinear 2.8 mm pulp layer compress in
  series. For elastic force F in N, indentation in metres is
  `F/3400 + 0.0028 F/(F + 0.462)`. Damping opposes relative motion.
  Contact cannot pull. A 2.2 mm touch stroke acts on spring-loaded keys
  with inelastic stops. Lift is converted to each chimney's own travel.
  A gap admits flow through the ordinary bore solve. Once a bare hole
  is completely covered its seal is ideal.
- For scale, [Hofmann and Goebl](https://www.frontiersin.org/journals/psychology/articles/10.3389/fpsyg.2016.01140/full)
  reported mean forces of 0.64 N for exercises and 1.21 N for expressive
  playing on a different instrument. These are contextual comparisons.
  Grip sets tendon demand, with no force target taken from those means.
- A 3.5 g effective jaw mass, 950 N/m spring and 3.6 N·s/m damper
  respond to the rest command. In equivalent tip-gap coordinates the
  reaction is 0.035 times the reed's lip load above a 12 ms moving
  baseline. These are assumed parameters. The existing distributed
  reed support carries static preload. Lip load is the integrated
  reaction of that support, not pressure on an individual tooth.
- These reductions omit individual muscle recruitment, volumetric soft
  tissue, whole-hand collision and subject-specific reach limits. They
  cannot certify that a particular performer could execute every passage.
  The concert takes retain their own original player and probe data.

## Browser interface and checks

Build the separate live module in `crates/fs-wind-live` with
`cargo build --offline --locked -j 2 --target wasm32-unknown-unknown`.
The optimized dev artifact is `target/wasm32-unknown-unknown/debug/fs_wind_live.wasm`.
Run `TOSCA_PLAYER_WASM="$PWD/target/wasm32-unknown-unknown/debug/fs_wind_live.wasm" node --test ../../apps/instrument-lab/tests/tosca-live.test.mjs`
to test that candidate before packaging as `src/clarinet/wind-grip.wasm`
in the instrument lab. Keep the concert Wasm and its hash unchanged.

After `wind_init`, call `wind_player(effort)` with a finite value in
[0, 1] to opt into articulated playback. This fifteenth default-grid
export returns null on refusal. Later calls retain the hand and return
a read-only offset to 12 rows of 12 f32 values. Copy before another
export call. Row order matches the finger selector. Each row contains
inward displacement (m), contact and flexor forces (N), three angular
excursions (rad), skin and pulp compression (m), current and previous
one-based lever IDs, slide fraction and extensor force (N). The worklet
appends them to the ordinary 495 probes. The input masks are the supported
live fingerings. Arbitrary independent pad combinations are outside this
player's contract.

The live G2 tests check the sounding register and all 24 final apertures.
G3 covers thumb roll, pressure loss, lip response, a short tap and
sample equality across the two audio delivery paths.
