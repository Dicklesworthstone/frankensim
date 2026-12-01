# ASHRAE 205 chiller cooling-map example

This is the unmodified ASHRAE/open205 JSON example for ASHRAE 90.1-2022
Appendix J curve set AA. It is **synthetic data and does not represent any
physical product**. The original disclaimer remains in the source and every
compiled model's provenance.

Source: https://github.com/open205/schema-205/blob/main/examples/RS0001/ASHRAE90-1-2022-AppJ-Curve-Set-AA.RS0001.a205.json
Original Git blob: 7217be23cc9c7d2edf197f1f40b54bd051bc84c3.
Schema: RS0001 version 3.0.0; schema-source/RS0001.schema.yaml,
Git blob 2f678c85599c6dab9a2eb6d36f727312eff69738.
Copyright ASHRAE; Apache-2.0, retained in LICENSE.txt.

## Compile and use

From the repository root:

~~~sh
cargo run -p xtask -- matdb-pack \
  --manifest data/matdb/ashrae205-rs0001-example/manifest.tsv \
  --out /tmp/chiller-aa.fsmodpk
~~~

The resulting ordinary NormalizedModelPack contains five version-2
equipment-performance-curve cards: input_power, net_evaporator_capacity,
net_condenser_capacity, oil_cooler_heat, and auxiliary_heat. Each output's
name is retained as the generated [lookup:NAME] suffix in its provenance,
following the existing constitutive compiler's named-model convention.
Use the exact card content hash when binding a particular channel downstream.
All outputs are unnormalized watts; CurveCard::output_dims reports their
physical dimensions. The lower grid corner is only a storage reference,
not a manufacturer rating point.

Load a card with CurveCard::from_model and evaluate with eval_in_domain.
Coordinates are coherent SI in this exact schema order:

1. Evaporator liquid volume flow, m³/s.
2. Evaporator leaving temperature, K.
3. Condenser liquid volume flow, m³/s.
4. Condenser entering temperature, K.
5. Compressor sequence number, dimensionless.

The last coordinate varies fastest. For this source, one supported point is
[0.03390460960124702, 275.37222222222226, 0.04342396574867613,
285.9277777777778, 1]. Its input power is 43227.77381997539 W and
evaporator capacity is 187663.79495048185 W.

This profile compiles JSON source data for continuous-speed, liquid-cooled
RS0001 3.0.0 cooling maps whose original operation states are all NORMAL.
It refuses unsupported schema versions, discrete compressors, other condenser
types, unavailable nodes, malformed grids and inconsistent lookup lengths.
Grid coordinates and bounds retain source literal hashes; scalar node storage
explicitly divides each SI coordinate by its one-unit axis scale.

The profile extracts the cooling response only. Fluid identity, fouling,
cycling, scaling, standby and pressure-drop models remain in the original
source; this output does not implement them or claim complete chiller behavior.
It is not a full ASHRAE 205 validator or CBOR reader. Normal source licensing
and manifest gates apply, and the raw representation and compiler envelope are
bound into every card's source hashes. Extrapolation remains explicitly flagged;
eval_in_domain refuses it.
