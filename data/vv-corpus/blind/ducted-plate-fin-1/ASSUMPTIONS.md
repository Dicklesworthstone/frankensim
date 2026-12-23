# Blind case ducted-plate-fin-1: assumptions and the rule for the intervals

Written on 2026-12-23 at 07:28Z, when two of the seven solves (P1 and P4) had finished and before anyone had released the
measured values. One dated amendment below; nothing else was changed. "Percent" is percent of the predicted value.

## What is solved

One half fin pitch of the heatsink (half a channel, half a fin, the base under them) with `frankensim cooling-cht`: steady
laminar flow and conduction in the metal, solved together, no convection law. Mirror planes on both sides. 10 mm of
insulated floor before the heatsink and 14 mm after it. Air properties are constant at the film temperature, which is
iterated; the density is the inlet's. The scene files are in `scenes/`.

By hand, outside the solver:

- the pressure the solver gives is raised for the air's falling density along the channel (mean air rise / 2 / inlet
  temperature), and the pressure needed to accelerate the warming air, 2 x (rho u^2 / 2) x (air rise / inlet
  temperature), is added;
- the step from the duct (73 x 43 mm) into the heatsink's outline and back is added with Bernoulli, a contraction loss
  0.42 (1 - area ratio) and a Borda-Carnot recovery.

## Inputs the source leaves out

| Input | Used | Range |
|---|---|---|
| inlet air | 296.15 K | 292 to 300 K |
| heat that does not reach the air | 6.75 % of 100 W | 4.2 to 9.3 % (the source's own range for its whole programme) |
| conductivity of 6063-T5 | 209 W/(m K) | 193 to 218 |
| ambient pressure | 101 325 Pa | 96 to 102 kPa |
| air over the fin tips | none | 0 to 0.5 mm of clear height under the insulation sheet |
| turbulence of the blower's air, blunt fin edges | none: laminar, fins resolved with two cells per half thickness | see below |

## Nominal value

The base mesh (56 x 7 x 21 cells) at every point, times one plus the change that halving the cells makes at P4 in each of
the three directions, one direction at a time.

## Interval, meant to hold the measured value in 95 of 100 cases

Each line is taken as a limit in its own right. Lines that act on both sides are combined as the root of the sum of
squares. One-sided lines are combined the same way with them, on their side only.

**Heat-transfer coefficient**

| Cause | Size |
|---|---|
| heat loss range | 2.7 % |
| flow, 2.55 % | 1.5 % at P1 to 1.1 % at P7 (from the textbook model in `model.py`) |
| inlet temperature range | 1.0 % |
| heater power, 2 % | 2.0 % |
| thermocouples 0.5 K and inlet thermometer 0.2 K | 0.54 K / rise |
| sensor places, 0.02 L, and which end is the inlet | 0.33 K / rise |
| channel width, 0.0254 mm | 0.7 % |
| mesh | the size of each of the three changes at P4 |
| only downwards: heater narrower than the base, thermocouples close to the heater | 2.5 % |
| only downwards: 0.5 mm of air over the tips | from a solve at P1, P4 and P7 |
| only upwards: film coefficient above the laminar one | 10 % at P1 rising in a straight line to 38 % at P7, turned into h with the textbook model |

The last line is not a guess about this heatsink. It is how far measured film coefficients lay above this same laminar
solver for the flat fins of Pires-Fonseca 2024 already in this repository: 4 % at Re 850 to 42 % at Re 2050.

**Pressure drop**

| Cause | Size |
|---|---|
| flow, 2.55 % | 3.2 % at P1 to 3.6 % at P7 |
| inlet temperature range | 3.3 % |
| channel width, 0.0254 mm at a fixed flow | 3.5 % |
| step from and to the duct | half of it |
| pressure transducer, whose full scale is not given | 2 Pa |
| mesh | the size of each of the three changes at P4 |
| only downwards: 0.5 mm of air over the tips | from a solve at P1, P4 and P7 |
| only upwards: ambient pressure down to 96 kPa | 5.5 % |
| only upwards: friction of the duct between the taps | 2 % |
| only upwards: blunt edges and turbulence | 5 % at P1 rising in a straight line to 15 % at P7 (judgement, no source) |

## Amendment of 08:00Z, still before anyone had released the measured values

The grid with halved cells across the channel did not finish in its 3,000 seconds. Where that happens, the change that
halving makes is taken from solves at P4 with other numbers of cells in that direction, with the error falling as the
square of the cell size: value(n) = limit + C / n^2, C from the base grid and the next finer one, or from the base grid
and a coarser one where no finer one finished. Across the half channel the numbers are 3, 5 and 7 cells (1, 2 and 3 in the
half fin); along the flow 28 and 56; over the fin's height 12 and 20. Nothing else in the rule changes.

## Second amendment, of 10:30Z, also before anyone had released the measured values

The solve with air over the tips did not finish at P7 in two attempts of 3,000 and 3,450 seconds. The straight line through
the changes at P1 and P4 is carried on to P7 instead. Between P1 and P4 the change goes from 0.7 to 0.8 % for the
heat-transfer coefficient and from -3.2 to -3.4 % for the pressure in the channels.

## How each point is scored

Inside the interval; outside it by less than its half width; or further out, which counts as confidently wrong. All
fourteen are published.
