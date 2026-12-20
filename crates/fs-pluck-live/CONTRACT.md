# Live plucked strings

This standalone L3 leaf is the real-time companion to the K.208 study.
A wire takes SI construction data, a finite cantilever, a bridge load
and key gestures. Output is a stereo pressure estimate at 48 kHz. Each
key controls two separately regulated wires. State belongs to the audio
thread. The host supplies one construction before the first block.

The cutoff is the lower of 80 modes per wire and 16.5 kHz. Two transverse
directions use mass-normalised pinned stiff-string modes. The constant
contact force over a sample acts through the pluck-point shape. The leaf
shares its unilateral law with the offline solver. Touch selects key
travel time. The return lifts the leaf clear and drops a viscous damper.
Support dissipation and the higher sheet modes are reduced at the frequency
of each wire mode. The 128 lowest plate modes advance under the combined
normal and rolling forces from all active strings. The plate coefficients are computed from the dry
mass and stiffness matrix, with diagonal loss, local air impedance and
two baffled receivers. They contain neither samples nor a performance.
See `apps/instrument-lab/tools/k208_live.py`.

This is a weak-loading approximation. It omits high plate free transients,
sympathetic coupling back to other strings, moving ends, the jack follower
dynamics, axial strain, afterlengths, cavity and lid. The pressure quadrature
applies to a narrow band around each mode. The stereo receivers include
up to four wall reflections in the salon, using a monopole for the remote
images. Panel-covered wall area is approximated as fully absorbing.
Calibration is 3 Pa per full scale for all constructions. Attack transients
and output level have no accuracy guarantee. The full score remains a
different, offline solver.

The Wasm exports operate on one thread-local instance. Only the export
attributes opt out of the unsafe-code lint. There are no unsafe memory
operations in Rust. The host must copy plate data before configuring
the wires, and read the two 128-frame channels and probes after rendering.
No memory growth, I/O, locks or allocation during audio rendering.
The bank widens the interleaved bridge coefficients once at setup. Wasm
SIMD advances the two transverse components together, adding their receiver
contributions in the original order. Gestures split blocks at the requested
sample. An empty block leaves the last output and probes intact. Quill
contact and changing damper pressure use the sample loop. With zero drive
and constant drag the solver batches each mode across the free interval
or up to the next retirement check under a fully seated damper.
G1 checks pole frequency and free decay. G3 checks pluck, return and
re-strike. G5 compares different block partitions on the same target.
