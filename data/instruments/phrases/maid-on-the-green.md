# Maid on the Green on a Clare D whistle

[Play the jig](https://frankensim.org/instrument-tests/tin-whistle/) · [Explore the family](https://frankensim.org/instrument-tests/#/f/tin-whistle/studio) · [Hear Mary Bergin](https://www.youtube.com/watch?v=rdJYbOkbetQ)

Select **Low G**, then **High G**. The same three holes are open. At the second snapshot a region of compression faces one of rarefaction inside the sounding length. On low G the air moves in its first register. There is no octave switch in the command. The higher drive changes the speed of the jet and the mode that sustains it.

**Roll** stops inside the upper cut of a long G. Step one snapshot at a time to watch the extra hole close. The jet bends across the lip as pressure in the bore feeds back at the window. The dot on the jet is the transverse displacement at its downstream end. The line width is illustrative.

## Music and player

This setting of the traditional Irish double jig uses the call, pickup and two AABB turns heard at the start of Bergin’s recording. The next tune begins around 57 seconds. The reference sounds roughly a semitone higher than this setting in G. The model retains the dimensions of a D whistle. The final G closes the standalone performance. These are interpretive choices. For variants see [Henrik Norbeck's settings, hn-jig-169](https://abcnotation.com/tunePage?a=www.atrilcoral.com%2FPartituras_ABC%2Fm.zip%2Fm%2F0137) and [O’Neill, *The Dance Music of Ireland*, no. 114](https://tradtab.com/tunes/the-maid-on-the-green/).

1. The score in [jig.ts](../../../apps/instrument-lab/src/tin-whistle/jig.ts) spells out 64 bars of 6/8, plus the two opening notes. A dash holds the preceding quaver. Uppercase is the low octave. The section strip marks the first and second turns with 1 and 2 and the repeats with a prime.
2. The player starts from the card's suggested fingering and pressure for each note. A low-note boost, accent, four-bar pressure arch and short initial push give the line its shape. The descending B run leans on the first note. The repeat varies the emphasis and finger durations. The roll lifts an adjacent finger and then taps the last open hole. The player takes air in the A strain and at the end of B, carrying support across the leap to high B. These movements are authored, with register stability checked by pressure sweeps. They are not measurements of Bergin.
3. Commands are composed on the device's native 375 Hz control clock. A dotted crotchet lasts 160 ticks, giving 140.625 per minute. Each change starts at a packet boundary by construction. The device slews pressure at 22,000 Pa/s rising and 9,500 Pa/s falling. The hole transition takes 7.5 ms. There is no solver reset between notes or across breaths.

## Where the inputs come from

| Quantity | Origin and interpretation |
| --- | --- |
| Bore, holes and flue | [Davies, Pinho and English, ISVR 2006](../geometry/tinwhistle-clare-d-davies2006/dimensions.tsv). The tube has 12.2 mm inside diameter, a 0.30 mm wall and six drilled openings. The flue goes from 2 to 1.48 mm deep in 24.55 mm. The free jet crosses a 5.3 mm window. |
| Head | [Device description](../descriptions/tin-whistle/clare-d-davies2006.fsim). The pocket extends 8 mm behind the flue exit. Its estimated roof at the lower edge of the window shaft leaves about 0.62–0.71 mm of solid beneath the windway. The pocket cross section tapers to zero. The exterior beak, linear taper and 55 µm edge offset are model assumptions. See the [unmeasured features](../geometry/tinwhistle-clare-d-davies2006/unknowns.tsv). |
| Jet and duct | The existing generic Rust device couples a developing windway, convecting jet, edge dipole, vortex and turbulence model to a viscothermal 110-cell duct with moving branches. The solver samples the bore and upstream pocket from the solid description. The jet model is a reduced sheet, the duct is one-dimensional, and the shell is rigid. |
| Medium | The default interior runs from warm humid inlet air at 34 °C to 27 °C at the foot. **Dry air** substitutes the card's 20 °C exterior gas at both ends and at the jet inlet. Holding all controls fixed lowers the median pitch by about 38 cents. Low F♯ and A can fall more than 50 cents flat in that experiment. |
| Listener | An authored free-field microphone at (−150, 410, 245) mm relative to the window. Positive x points towards the foot. The retarded receiver combines the window, six holes and foot. Moving it leaves the internal pressure, flow and force probes unchanged. There is no room model in this performance. |
| Appearance | A 0.15 mm surface net samples the device's head solid, including the windway, window and pocket. The tube uses the returned bore, wall and port dimensions. Its inner and outer intersections with each drill define the chimneys. Studio lighting, surface finish, colours, occlusion and the finger symbols are illustrations. |

## Signal and checks

The [performance driver](../../../apps/instrument-lab/src/tin-whistle/take.ts) runs the same generic WebAssembly module as the interactive whistle lab. Four internal steps produce each 48 kHz microphone sample. The browser plays the pressure divided by 2.5 Pa, at unit playback rate. No recording enters the build. There is no equalisation, pitch correction, added ambience, dynamics processing, crossfade or level matching.

The default solve contains 2,756,480 mono samples including one second of release. A single SHA-256 covers the little-endian float32 geometry header, microphone and 21,535 simultaneous 166-value rows. The page checks the hash, dimensions and every microphone join before playback. Each row is the first of the 16 telemetry snapshots in a packet. It contains all 111 axial pressures, 25 jet displacements, six opening fractions, six volume flows and the exciter and receiver readings. The display samples oscillations far faster than its frame rate. Use a paused snapshot for sign and magnitude. Apparent animation frequency is not pitch.

The [tests](../../../apps/instrument-lab/tests/whistle.test.mjs) estimate frequency from the radiated pressure alone, using the first strong peak of a normalized lag correlation from one third to nine tenths of each event. Against A4 = 440 Hz, 334 of 334 warm note centres are within 40 cents. This test does not grade ornament attacks. Tests also check the plug force sum including viscous drag, the sign of vortex work at each saved instant, closed-port flow, deterministic replay, the two breath histories and corrupted exports. The force check is local to the exciter. A global energy audit and an independent measurement of the jet profile remain open.

## Reproduce

Use Node 24 or later with the lab dependencies installed and a sibling checkout of `franken_threed`. Run from `apps/instrument-lab`. The standalone builder writes only the performance page and its assets. Use a new output directory for each comparison. Serve the directory over HTTPS or localhost for Web Crypto.

```sh
node --test tests/whistle.test.mjs
node tools/build-whistle.mjs "$OUT"
node tests/whistle-browser.mjs "$OUT" chromium "$SHOTS/desktop"
node tests/whistle-browser.mjs "$OUT" webkit "$SHOTS/mobile"
```

The browser check uses Playwright from the local installation or `PLAYWRIGHT_PATH`. It reads the buffer sent directly to the audio destination and silences the test sink. A phone-sized browser viewport does not establish device performance.
