# Blind case 1: straight plate-fin heatsink in a closed air duct

Seven flow points at one heat input, two quantities at each point. All numbers below are the source's own unless a line says "arithmetic" or "read from a drawing".

## Geometry (SI)

| Item | Value |
|---|---|
| Fins | 20, straight, solid, continuous over the full length |
| Air channels between fins, N | 19 |
| Fin thickness, t_f | 0.96e-3 m |
| Channel width (gap between fins), W_ch | 2.18e-3 m |
| Channel height = fin height above the base, H | 22.86e-3 m |
| Channel length along the flow = heatsink length, L | 0.203 m |
| Base thickness, t_b | 2.54e-3 m |
| Heatsink width, W | not given as a number; arithmetic: 20 t_f + 19 W_ch = 60.62e-3 m |
| Channel hydraulic diameter, D_h = 2 H W_ch / (H + W_ch) | arithmetic: 3.980e-3 m |
| Stated uncertainty of dimensions | +/- 2.54e-5 m |

No joint between fins and base is mentioned; the drawing shows one piece.

## Material

Aluminium alloy 6063-T5. No conductivity value is given.

## Duct and air path

- Stainless-steel duct, 0.91 m long, inner cross-section 0.073 m x 0.043 m, with a clear polycarbonate cover as its top wall. The joint between duct and cover has a rubber gasket, and the source calls the duct completely airtight.
- A centrifugal blower at one end pushes air through the duct towards the heatsink.
- The drawings show the heatsink on the duct floor, base down, fins up. An insulation sheet covers the duct floor under it. Insulation sheets also stand against both long sides and lie over the fin tips.
- Bypass: none is mentioned. The source divides the whole duct flow equally over the 19 channels. Arithmetic: the space left over beside the heatsink is 12.4e-3 m of the duct width, and above and below it 17.6e-3 m of the duct height; the insulation and the heater occupy this space. The source does not say in words that they fill it completely.

## Heat input

- A thin flexible electric heater, 0.051 m x 0.203 m, is glued to the underside of the base. The source says it has almost the same footprint as the base and gives a uniform heat load. (Arithmetic: its width is 84 % of the 60.62e-3 m base width.)
- Q_input = 100 W for all points below: the electrical power (voltage x current).
- Stated loss: Q_loss = Q_input - rho V_t c_p (T_out - T_in), with air properties at the inlet temperature, was between 4.2 % and 9.3 % of Q_input over all runs of the test programme. That programme covers several heatsinks of the same outer size and two heat inputs. No loss is given per point.
- The source does NOT subtract this loss: its data reduction uses the full Q_input = 100 W.

## Flow points to predict

The source gives the flow as a channel Reynolds number:

- V_ch = V_t / N, with V_t the total volume flow in the duct
- U = V_ch / (W_ch H), the mean velocity inside a channel
- Re = rho U D_h / mu, with D_h as above
- rho and mu are taken at the film temperature T_film = (T_s,avg + T_in) / 2, where T_s,avg is defined below

| Id | Re | Q_input (W) |
|---|---|---|
| P1 | 1037 | 100 |
| P2 | 1200 | 100 |
| P3 | 1350 | 100 |
| P4 | 1500 | 100 |
| P5 | 1650 | 100 |
| P6 | 1800 | 100 |
| P7 | 1934 | 100 |

P1 and P7 are the lowest and highest flow tested. The source reports this series as a continuous line through its runs (seven blower settings) without marking the single runs, so P2 to P6 are chosen positions on that line, not necessarily run positions. Reading uncertainty of Re at P1 and P7: +/- 2.

V_t was found with an airflow bench (AMCA 210-99), from the operating point of the heatsink at each blower voltage. Stated uncertainty: +/- 2 % of the measured flow; at most 2.55 % for Re. This is an uncertainty of an input. It is not part of the measurement uncertainty that goes with the two quantities below.

## Quantities to predict

### 1. `average_heat_transfer_coefficient`, unit W/(m2 K)

h = (Q_input / N) / [ 2 H L (T_s,avg - T_in) ]

- The area is only the two fin sides of a channel, 2 H L. The channel floor is left out. Arithmetic: N x 2 H L = 0.17635 m2.
- No fin efficiency is applied. h is defined with the inlet air temperature, not a mean or outlet air temperature.
- T_s,avg = T_b,avg - Q_input d / (K_s L W): the mean of five thermocouples in the base, moved over the distance d from the thermocouple plane to the channel floor by one-dimensional conduction.
- The same quantity as a temperature rise (exact, by definition): T_s,avg - T_in = Q_input / (0.17635 m2 x h).

### 2. `pressure_drop`, unit Pa

Pressure difference across the heatsink, by one differential pressure transducer. The high-pressure tap is between the blower and the heatsink inlet, the low-pressure tap near the duct exit. The source treats the pressure losses of the empty duct between taps and heatsink as negligible, so the reading includes the entrance and exit effects of the heatsink. Heat input 100 W, as for quantity 1.

## Sensors

- Base: five T-type thermocouples in grooves cut into the underside of the base, filled with a bonding resin. The five grooves run along the flow direction from one end face and stop at different distances from it, each at a different position across the width.
- Read from a drawing that has no dimensions: the groove ends are about evenly spaced, at about 0.12, 0.31, 0.49, 0.68 and 0.87 of L from that end face (+/- 0.02), and at about 0.15, 0.33, 0.50, 0.67 and 0.84 of the width. The source gives no numbers for them. The drawing does not say which end face is the air inlet.
- Air: one resistance thermometer at the entrance of the heatsink (T_in) and one at its exit (T_out).

## Measurement uncertainty stated by the source (manufacturers' figures)

| Instrument | Uncertainty |
|---|---|
| T-type thermocouples | +/- 0.5 K |
| Resistance thermometers | +/- (0.15 + 0.002 t) K, t in degrees C |
| Differential pressure transducer | 0.3 % of full scale |
| Airflow bench | +/- 2 % of the measured flow |
| Heater voltage | +/- 2 % |
| Q_input, combined | at most 2.00 % |

The source does not say whether these are limits or 95 % figures.

Steady state: all temperatures changed by less than 0.2 K over 10 minutes; data were then collected for 3 minutes.

## Left out by the source

- **Inlet air temperature**: measured, but no value or range is given.
- Ambient pressure and air humidity.
- Volume flow or velocity in SI units at each point (only Re, at the film temperature).
- Conductivity of the alloy.
- Distance d between the thermocouple plane and the channel floor; depth, width and exact positions of the grooves.
- Thickness, conductivity and exact fit of the insulation sheets; whether the sheet over the fin tips touches the tips.
- Thickness of the heater and of its glue layer.
- Heat loss at each point.
- Position of the heatsink along the duct, and the flow profile and turbulence at its inlet (the blower is in the same duct; no flow straightener is mentioned).
- Exact positions of the pressure taps, and the full-scale value of the pressure transducer.
- Surface finish and emissivity of the fins; radius at the fin roots; shape of the fin leading edges.

## Conditions of the search that are not fully met

1. The inlet air temperature is not stated.
2. The flow is given as a clearly defined channel Reynolds number, not as a volume flow or a velocity.
3. The measured values come from figures (a line without run markers), not from a table.
