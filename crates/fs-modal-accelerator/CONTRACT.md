# Modal operator accelerator

The library composes prepared SI operator images from
`fs_modal::bank_flow::image`. Local modes and foundation modes use
mass-normalized coordinates. Force and velocity projections are reciprocal.
The caller owns the energy ledger, contact decisions, retry and rollback.
Every call to the reference emulator requires state and output slices sized
for the same program and frame count. A program assumes a physically admitted
operator image. Dimension checks alone cannot certify passive material data.

G1 checks a three-spring system against its normal modes. The command uses
the native assembly to re-evaluate intervals when contact can occur. G3 tests
exercise CPU phase equivalence and rollback. Phase reductions can round
differently across devices. GPU accuracy and throughput require measurements
on the chosen hardware and input.
