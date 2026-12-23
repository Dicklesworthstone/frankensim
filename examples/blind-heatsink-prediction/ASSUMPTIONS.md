# Blind heat-sink prediction: assumptions fixed before any run (frankensim-rc-1109-root-3gc12.29.10)

Written 2026-12-23 before the first FrankenSim run of these cases, from the results-free specification
(sha256 cc649fde0922efd761313bbbca66a994a6e0cd9247fa177843b752f25b5ab6c0). The predictor has not read the
paper, its figures, the sealed table (sha256 afb70101...) or the reader's notes. The predictor is a language
model and may have seen the paper in training; nothing in this session recalled it.

Quantity: R_hs = (T_base - T_in) / Q for case A (RF-7, 7 plate fins, U = 3.7 m/s) and case B (PF-7, 7 x 7
in-line pins, U = 3.3 m/s), Q about 24.35 W.

## What FrankenSim computes

`frankensim run` on a closed STL of each heat sink (made by `make_heatsinks.py`), heated uniformly through
the 50 x 50 mm underside, with the four base edges insulated and every other face cooled by an
`airflow-convection` law whose coefficient and air temperature come from the flow network's operating
point. The QoI is the hottest temperature in the body. Each run also reports FrankenSim's own uncertainty
terms (parameters = conductivity, geometry = every face moved by the declared offset, model-form = the
card's allowance, discretization when the ladder runs).

R_solver = (T_max - T_in) / Q.

## Choices the predictor made (each with the range carried into the interval)

| # | Input | Nominal | Range | How it enters |
|---|---|---|---|---|
| 1 | AlSi12 as-cast conductivity | 145 W/(m K) | 120-170 | card `alsi12-cast-blind-2026`, FrankenSim parameters term |
| 2 | bulk velocity / hot-wire reading | 0.925 | 0.85-1.00, plus the probe's +-0.26 m/s | runs `flow-low`, `flow-high` |
| 3 | share of channel flow through the fins or pins | middle of the range | plate 0.30-0.57, pins 0.15-0.39 | runs `share-low`, `share-high` |
| 4 | as-built faces | drawing | every face +-0.1 mm | FrankenSim geometry term |
| 5 | heat-transfer card | plate gaps: Hausen developing (round duct); pins: Churchill-Bernstein single cylinder at the gap velocity | plate: true Nu up to 40 % higher (parallel plates, developing flow); pins: up to 25 % higher (in-line bank) | FrankenSim model-form term (+-15 %, +-20 %), extended one-sidedly by linear scaling of that term |
| 6 | paste, 2 mm aluminium plate and sensor top between thermocouple and base | 0.018 K/W | 0.005-0.031 K/W | added in series (arithmetic, not solved) |
| 7 | radiation (not modelled) | R lower by 1.0 % | 0.4-1.8 % | factor on R |
| 8 | heat leaving through plate and base edges before the fins | 1.5 % | 0-3 % | factor on R |
| 9 | thermocouple reading vs hottest point of the base underside | midpoint of [face mean, T_max] | that range | from the solved field |
| 10 | remaining transient at 30 min | 0.5 % | 0-1 % | factor on R |
| 11 | mesh | single rung | ladder run where it fits the 1 h / 16 GiB limit | FrankenSim discretization term |

Not varied: inlet temperature (294.65 K; R barely depends on it), heat load 24.35 W (R barely depends on
it within 24.0-24.7 W), air properties (FrankenSim's own), channel walls adiabatic, outlet at room pressure,
screw holes ignored (outside the fin square), roughness ignored.

## Known biases of this model, stated now

- Flow split: FrankenSim divides the flow between passage and bypass by orifice area. Real passages also
  have wall friction, so the solver alone would send too much air through the fins; the nominal run uses
  an effective bypass area instead (item 3).
- The air in the passage is a 1-D stream that does not mix with the bypass. With most air bypassing the
  pins, this overstates how hot the pin-region air gets, so it biases R(B) high.
- Hausen's card is for round ducts; between parallel plates the coefficient is higher, so R(A) is biased
  high. The isolated-cylinder card ignores the bank; in-line banks transfer somewhat more at the same gap
  velocity, so R(B) is biased high too. Both are covered one-sidedly by item 5.

## Interval

Outer interval: nominal R plus, for each item, its full one-sided excursion, summed linearly (no
cancellation assumed). Also reported: the root-sum-square band. Scored against the outer interval.
