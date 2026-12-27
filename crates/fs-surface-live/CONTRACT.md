# fs-surface-live

This standalone L6 crate exposes the `fs-vkplate` streaming solver to the
instrument lab. The browser API retains `KitPiece`. Native callers can bind
an `Instrument`, a `SurfaceImpact` and an optional actuator node without
selecting a named preset.

## Boundary

- Input lengths are metres, velocity is metres per second, temperatures
  are kelvin and actuator force is in newtons. The source material and gas
  owners admit the records and keep their thermodynamic state.
- A block returns the computed microphone pressure times the caller's
  declared sensitivity. A sensitivity of one returns pascals. The default
  page mix uses fixed monitor faders. The common-pressure view maps 200 Pa
  to full scale identically across meshes and materials. Neither sensitivity
  enters the mechanical state or its sleep test.
- `KitPiece.fromSettings(piece, scale, rows)` builds a piece from rows of
  `setting<TAB>value`, read by `kit_cards::Setup::read`. A row without a tab
  and an unknown setting are refused.
- A contact refusal in `KitPiece.render` throws a JavaScript error carrying
  the solver diagnosis. No partial output block is published. Release the
  failed piece and start from a new assembly or an earlier copy.
- The solver owns contact, friction, force programs, geometry, receiver
  delay and causal decimation. Initialization settles the physical preload
  before exposure to the user. A copied voice retains the accepted field
  and its receiver history.

## Evidence and limits

G0 and G3 checks cover force reversal on a clamped cover, stationary inputs,
independent overlapping probes, gas and material admission and source loss.
The live grids are coarser than the native reference. The original monitoring
mix and some preset mechanical parameters were fitted to recordings.
Material packs have independent loss declarations. There is no claim of
specimen accuracy, headroom for arbitrary simultaneous inputs or an error
bound outside the spatial and temporal bandwidth of the grid.
