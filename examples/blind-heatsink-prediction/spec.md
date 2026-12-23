# Blind specification: two cast heat sinks (plate fin RF-7, pin fin PF-7) in a small air channel

This is a results-free description of a published experiment. The only facts given here are geometry, materials, boundary conditions, instrumentation and the definitions of the quantities to predict. Specimen labels RF-7 and PF-7 are the source's own names.

## 0. Metadata
- Source license: CC BY-NC-ND 4.0. Only facts and numbers are reused here; no text or figures are copied.
- Withheld reference values: the source has no table of the measured values, so they were digitized from a vector figure in the source PDF.
- Number of operating points: 2 (one per specimen, single run each).
- Sealed files: `sealed/results.tsv` and `sealed/identity.txt` in this folder. Hashes are in `hashes.txt`.

## 1. Geometry

### 1.1 Coordinate frame
- x: streamwise, measured from the inlet plane of the test section (x = 0).
- y: spanwise, measured from the channel centreline (y = 0, side walls at y = ±25 mm).
- z: vertical, measured from the channel floor (z = 0, top wall at z = 40 mm).

### 1.2 Test section (channel)
- Straight rectangular channel, 300 mm long (x = 0 to 300 mm).
- Inner cross-section: 50 mm wide (y) × 40 mm high (z). Hydraulic diameter 44.4 mm.
- The heat-sink base plate is set into the channel floor with its top face flush with the floor (z = 0). In the streamwise direction it spans x = 85 mm to x = 135 mm. In the spanwise direction it spans the full 50 mm channel width.
- All test-section walls are insulated on the outside with a ceramic fibre mat. The text does not state what the walls are made of.

### 1.3 Heat sinks (common features)
- Base plate: 50 mm × 50 mm × 3 mm. The bottom face was machined flat after casting to the final 3 mm thickness. Four through-holes for M3 screws were drilled in the base plate; their positions are not given.
- Fin region: a 40 mm × 40 mm footprint is centred on the base plate. Inside it there is an edge margin of 2 mm on every side, so the fins occupy a centred 36 mm × 36 mm square. That square runs from 7 mm to 43 mm from each base-plate edge: x = 92 mm to 128 mm and y = −18 mm to +18 mm.
- Fin height: 38 mm above the top face of the base plate, which leaves a gap of about 2 mm to the channel top wall.
- Side clearance: 7 mm between the outermost fins or pins and each channel side wall (y = ±18 to ±25 mm). This bypass is open, so the flow is not confined to the fins.
- Design rule: the solid volume above the base plate is 19 200 mm³ for both specimens (solid volume fraction 0.30 of a 40 mm × 40 mm × 40 mm design cube).

### 1.4 RF-7: rectangular plate fins
- 7 straight, parallel plate fins aligned with the flow. Each fin is 36 mm long in the flow direction and 38 mm high.
- Fin thickness t = 19 200 / (7 × 38 × 36) mm = 2.005 mm.
- Fin pitch p = (36 − t) / 6 = 5.666 mm (centre to centre); the gap between fins is 3.661 mm.
- The outer faces of the two outermost fins are at y = ±18 mm. Fin leading edges are at x = 92 mm and trailing edges at x = 128 mm.
- Square-edged plates. The text mentions no fillets or taper.

### 1.5 PF-7: cylindrical pin fins
- 7 × 7 in-line square array of cylindrical pins (not staggered), 38 mm high.
- Pin diameter D = sqrt(4 × 19 200 / (π × 38 × 49)) mm = 3.623 mm.
- Pitch p = (36 − D) / 6 = 5.396 mm in both the streamwise and spanwise directions; the gap between pins is 1.773 mm.
- Pins are placed so that the outer surfaces of the outer rows and columns touch the boundaries of the 36 mm × 36 mm square. Pin centres therefore run from −16.19 mm to +16.19 mm in y, and from x = 93.81 mm to 126.19 mm.

### 1.6 Specimen metrology (an input, not a quantity to predict)
- Mass computed from the CAD volume (minus the four holes) with an assumed density of 2650 kg/m³: RF-7 70.48 g; PF-7 70.35 g.
- Measured mass of the cast specimens: RF-7 64.30 g; PF-7 65.29 g. The source attributes the difference to wax-pattern dimensional tolerances, casting contraction, and possibly porosity.

### 1.7 Layer stack below the base plate (top to bottom)
1. Heat-sink base plate, 3 mm.
2. Thermal paste. 1 g was applied between the base plate and the aluminium plate for every specimen.
3. Aluminium plate, 2 mm thick. The heat sink is fastened to this plate with four M3 screws.
4. Thermal paste.
5. Heat-flux sensor, 50 mm × 50 mm × 0.4 mm, with an integrated thermocouple. The base temperature is measured here.
6. Thermal paste.
7. Aluminium intermediate plate, 2 mm thick. It spreads the heat and gives the sensor a flat face to sit on.
8. Polyimide film heater, 50.8 mm × 50.8 mm.
9. Insulation. All layers below the base plate are enclosed in ceramic fibre mat.

Thermal paste (product: Thermal Grizzly Kryonaut) is applied at all interfaces.

## 2. Materials
- Heat sinks: aluminium casting alloy AlSi12, material number 3.2585. They were investment cast in-house by vacuum pressure casting: the melt at 720 °C under argon, flask at 300 °C, flask pressure −0.6 bar, casting pressure 0.4 bar. The patterns were 3D-printed wax. Fin and pin surfaces are as-cast.
- The stated thermal conductivity applies only to the filler wire used as casting stock: a manufacturer guide value of 150 to 170 W/(m·K) at 20 °C. The conductivity of the as-cast material was not measured.
- The 2 mm aluminium plate and the 2 mm intermediate plate are "aluminum"; no alloy is stated.
- Thermal paste: Thermal Grizzly Kryonaut. No bond-line thickness is stated.

## 3. Heater and heat load
- Heater: polyimide film heater, Omega KHLVA-202/10-P, 50.8 mm × 50.8 mm, under the stack described in 1.7.
- The heat load Q entering the heat sink comes from the heat-flux sensor, not from electrical power:
  Q = E_s · A_s / ( S_0 · [1 + 0.002 · (T_base − 20)] ),
  where E_s is the sensor voltage, A_s = 50 mm × 50 mm, S_0 = 17.13 µV·m²/W at 20 °C (from the calibration certificate), and T_base is in °C.
- Across all runs, Q was between 24.0 W and 24.7 W. Per-run values are not given.

## 4. Flow and channel
- Air is drawn from the laboratory. Inlet temperature is laboratory ambient; the source describes this as about 294.65 K (21.5 °C). Per-run inlet temperatures are not given.
- Flow path, upstream to downstream:
  1. Centrifugal blower: Sanyo Denki San Ace B97, model 9BMB24P2K01, rated 38.9 W.
  2. Wide-angle diffuser (about 88 mm long), with screens at its inlet and outlet.
  3. Settling chamber, 80 mm × 100 mm cross-section, containing a honeycomb (4 mm square cells, length-to-cell-size ratio 8, open-area ratio 0.79) and then two more screens. All four screens have an open-area ratio of 0.50.
  4. Contraction (about 100 mm long), area ratio 4, into the 40 mm × 50 mm channel.
  5. A 30 mm straight extension, where the hot-wire probe sits.
  6. The 300 mm test section described in 1.2.
- The outlet condition is not described; the flow presumably discharges to the room.
- How the flow rate was set: the blower ran at the same PWM duty cycle (20 %) for every specimen. That duty cycle was chosen with RF-7 installed to give an inlet velocity of about 3.7 m/s. Because the duty cycle was fixed, the inlet velocity measured for each specimen depends on that specimen's flow resistance. The measured velocities are listed in Section 6 as inputs.
- Buoyancy is not controlled. The channel is horizontal with the fins pointing up from the floor.

## 5. Instrumentation
- T_base: thermocouple integrated in the heat-flux sensor, 2 mm below the bottom face of the heat-sink base plate. Between this thermocouple and the base plate are the 2 mm aluminium plate and two thin paste layers. Uncertainty ±1 K.
- T_in: inlet air temperature, measured upstream of the heat sink. The exact position and sensor type are not stated.
- Q: from the heat-flux sensor (Section 3). Sensitivity calibration uncertainty ±5 %.
- Inlet velocity U: hot-wire anemometer (VOLTCRAFT PL-135HAN) in the 30 mm extension upstream of the test section, measured separately for each specimen. Accuracy ±0.26 m/s (manufacturer). Probe position in the cross-section is not stated.
- Data acquisition: an in-house Arduino Uno R4 WiFi system records all signals at 1 Hz and also controls the blower and heater.
- Procedure: for each run the blower and heater are switched on together and data are logged for 30 min; the authors judge this long enough to reach steady state. T_base and Q are averaged over the last 10 s of the run, and T_in over the first 10 s. There is one run per specimen.
- Stated uncertainty of the thermal resistance: u_R = sqrt( 0.05² + (1 K / (T_base − T_in))² ), a relative value.
- No pressure-drop measurement was made in the experiments.

## 6. Operating points to be predicted (inputs only)

| Case | Specimen | Inlet velocity U (hot-wire, m/s) | Heat load Q (W) | Inlet air temperature |
|---|---|---|---|---|
| A | RF-7 (7 plate fins) | 3.7 | 24.0–24.7 (per-run value not given) | lab ambient, about 21.5 °C |
| B | PF-7 (7 × 7 in-line pins) | 3.3 | 24.0–24.7 (per-run value not given) | lab ambient, about 21.5 °C |

Both runs used the same blower duty cycle (20 %). Each case was run once, at steady state.

## 7. Quantity to predict (for each case)
- Measured thermal resistance R_hs in K/W:
  R_hs = (T_base − T_in) / Q
  - T_base is the reading of the thermocouple integrated in the heat-flux sensor, 2 mm below the heat-sink base plate. The measured value therefore includes the conduction resistance of the 2 mm aluminium plate and of the two paste layers between sensor and base plate.
  - T_in is the inlet air temperature upstream of the heat sink.
  - Q is the heat load from the heat-flux sensor (Section 3).
- Give a central value and an uncertainty interval for each case. Optionally also predict the ratio R_hs(B) / R_hs(A).

## 8. Inputs the paper leaves out (each range below is my assumption, not from the source)
1. Thermal conductivity of as-cast AlSi12. Assume 120–170 W/(m·K). The filler-wire guide value is 150–170; as-cast material and porosity may be lower.
2. As-built fin and pin dimensions. These were not measured. The mass deficit in 1.6 suggests the fins or pins may be thinner than CAD, or the casting porous. Assume a uniform loss of 0–10 % of solid volume above the base.
3. Alloy and conductivity of the two 2 mm aluminium plates. Assume 150–235 W/(m·K). Lateral size is not stated; assume 50 mm × 50 mm, the same as the sensor and base.
4. Paste bond-line thickness and effective conductivity. Assume an area-specific resistance of 2–20 K·mm²/W per paste layer, which is roughly 0.001–0.008 K/W per layer over 50 mm × 50 mm.
5. Thermal resistance of the heat-flux sensor itself, between its integrated thermocouple and its top face. Assume ≤ 0.01 K/W over 50 mm × 50 mm.
6. Relation between the hot-wire reading and the bulk mean velocity in the 40 mm × 50 mm channel. The probe position is unknown. Assume bulk mean = 0.85–1.0 × reading.
7. Inlet turbulence intensity. Not measured. Assume 1–6 %, typical for a short contraction with honeycomb and screens.
8. Inlet air temperature per run. Assume 20–24 °C. R_hs depends only weakly on it.
9. Air properties. Assume dry air at 1 atm, evaluated at whatever film temperature your own model gives.
10. Surface emissivity. As-cast AlSi12 fins and pins: assume 0.1–0.4. Inner channel walls: assume 0.8–0.95. Radiation is part of the measured R_hs.
11. Heat losses. Q is measured at the sensor, so losses below the sensor do not enter R_hs. Losses from the edges of the aluminium plate and base plate into the insulated channel floor: assume 0–3 % of Q.
12. Channel wall material and thermal boundary condition. Assume an adiabatic channel (walls insulated).
13. Outlet boundary. Assume free discharge to the room at atmospheric pressure.
14. Positions of the four M3 screw holes in the base plate. Assume near the corners, outside the 36 mm × 36 mm fin region.
15. Surface roughness of as-cast fins and pins. Assume Ra 2–10 µm. Base underside: machined, smooth.
16. Steady state. The authors judge 30 min sufficient. Assume the remaining transient error is ≤ 1 % of (T_base − T_in).
