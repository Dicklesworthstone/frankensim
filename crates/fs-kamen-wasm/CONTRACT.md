# fs-kamen-wasm browser contract

## Purpose and layer

L6 browser binding for the source-bounded tri-wheel stair-contact exhibit.
The generic rigid geometry and support evaluation live in `fs-mbd`.

## Public types and semantics

`kamen_cluster_step(state_index)` maps the six public teaching states for US
5,701,965 onto the nominal geometry printed in Table 1 and the discrete poses
shown in Figures 39–42, then delegates rigid wheel-axis transforms and
horizontal-support gap evaluation to
`fs-mbd::tri_wheel_cluster::step_tri_wheel_stair_contact`.

## Invariants

The input is a state index in `0..=5`. State indices are ordered as follows:

0. ground support
1. fore-aft balance
2. stair start
3. weight transfer
4. climb
5. transition gate

The success envelope reports SI geometry, pose, three wheel centers, signed
vertical gaps, contact flags, and the generic owner/boundary strings.

## Error model

`state-outside-domain` covers an index outside the six poses. Geometry
refusals distinguish invalid source poses, support or riser penetration, and
poses without horizontal support.

## Determinism class

The output is a function of the selected state on the same build. The pose
table and geometry owner supply every input.

## Cancellation behavior

The bounded evaluation completes synchronously at the call boundary.

## Unsafe boundary

The manifest forbids unsafe Rust.

## Feature flags

The crate has zero Cargo feature flags. The WASM export is selected on
`wasm32`.

## Conformance tests

Native tests check the single support contact in the balance pose, successive
support levels for start and climb, and refusal of an unknown index.

## No-claim boundaries

The boundary is deliberately narrow: three rigid equal wheels, one planar carrier,
horizontal level/tread contacts, ideal sharp stair corners, and no force,
friction, tire compliance, impact, motor, controller, sensor, or riser-side
contact calculation. Unsupported or penetrating poses are typed refusals.

Classification: **kinematic illustration** — six discrete static teaching
poses with zero force or time-integrated dynamics.
