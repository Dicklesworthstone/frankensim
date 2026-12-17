# Playing and observing a B♭ clarinet

## Decision Contract

Decision for the FrankenSim owner, this implementation: which change to the B-flat clarinet's geometry, excitation, air column or radiation measurably improves its sound generation, and how can the same state produce an inspectable real-time rendering? Include supplied geometry, player inputs, solver and browser. Exclude fitting notes by ear, replaying real recordings as synthesis and unmeasured visual forces. Prefer reversible inputs and bounded simulations. Costs in order are false realism, degraded sound or stability, an inconsistent picture, then delay. Success requires a physically justified change, independent quantitative tests and playable synchronized motion, with missing evidence visible.

## Evidence Index

All paths start at the FrankenSim root. Baseline d6e2ccac6c.

- E001 Owner brief on 16 December 2026. Pick one instrument, improve the physical cause of its sound and show the forces live.
- E002 `crates/fs-wasm/src/lib.rs` lines 101–175. Parameters and controls of the small reed demonstration.
- E003 `data/instruments/geometry/clarinet-buffet-prestige-1981-taillard2016/` contains `dimensions.tsv`, `fingerings.tsv` and `unknowns.tsv`. Published dimensions, normal fingering map and limits.
- E004 `data/instruments/descriptions/clarinet/description.tsv` and `performances/BbClar.mf.D3.performance`. Source annotations and generated performance for the closed fingering.
- E005 [Chatziioannou & van Walstijn, DAFx 2009](https://www.dafx.de/paper-archive/2009/papers/paper_30.pdf), Table 1. Single reed operating conditions.
- E006 `data/instruments/ledger.tsv`, UNSW clarinet impedance record. One scalar with a different specimen. The local `apps/instrument-lab/src/native-passive-sweep.ts` display was untracked at the baseline.
- E007 `crates/fs-duct/src/hole_lengths.rs` and `crates/fs-couple/src/reed_bore.rs`. Existing acoustic conventions.

## Pivotal Unknowns

Which geometric quantities can be used for both a sounding air column and a picture? Which observations can distinguish a reed problem from a bore, radiation or player problem? Which live implementation can retain these observables within a browser audio deadline?

## Source Access

The tables are local transcriptions. The full 2016 source, CT, player-specific measurements, and matched microphone recordings of this specimen were unavailable. The interactive demonstration, offline cards and live browser path have distinct scopes. No conclusion on listening quality follows from the presence of any one model.
