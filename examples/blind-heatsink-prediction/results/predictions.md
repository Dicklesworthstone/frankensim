| Case | R (K/W) | Outer interval | RSS band | Items without a run |
|---|---|---|---|---|
| A: RF-7 plate fins, 3.7 m/s | 1.489 | 0.580 - 2.155 | 0.914 - 1.820 | 11 mesh |
| B: PF-7 in-line pins, 3.3 m/s | 0.852 | 0.414 - 1.519 | 0.640 - 1.270 | 4 faces, 11 mesh |

A: RF-7 plate fins, 3.7 m/s: excursions in K/W

| Item | Low | High | Basis |
|---|---|---|---|
| 1 conductivity | 0.0377 | 0.0377 | parameters term 0.9471 K |
| 2 flow | 0.0816 | 0.0948 | low +0.0948, high -0.0816 |
| 3 share | 0.1464 | 0.2352 | low +0.2352, high -0.1464 |
| 4 faces | 0.0221 | 0.0221 | geometry term 0.5555 K |
| 5 card | 0.5469 | 0.2051 | model-form 5.1468 K at +-0.15, low side scaled to 0.4 |
| 6 stack | 0.0126 | 0.0126 | 0.005-0.031 K/W |
| 7 radiation | 0.0120 | 0.0090 | 0.4-1.8 % |
| 8 edges | 0.0227 | 0.0227 | 0-3 % |
| 9 thermocouple | 0.0191 | 0.0191 | face mean 331.0989 K, max 332.0592 K |
| 10 transient | 0.0075 | 0.0075 | 0-1 % |
| 11 mesh | 0.0000 | 0.0000 | not bounded: ladder run missing |

B: PF-7 in-line pins, 3.3 m/s: excursions in K/W

| Item | Low | High | Basis |
|---|---|---|---|
| 1 conductivity | 0.0373 | 0.0373 | parameters term 0.9361 K |
| 2 flow | 0.0739 | 0.0919 | low +0.0919, high -0.0739 |
| 3 share | 0.1620 | 0.3959 | low +0.3959, high -0.1620 |
| 4 faces | 0.0000 | 0.0000 | not bounded: geometry term no-data (vertex `declared surface offset outward` refused: the declared surface offset collapses tet 18619 below a tenth of its v) |
| 5 card | 0.1041 | 0.0832 | model-form 2.0892 K at +-0.2, low side scaled to 0.25 |
| 6 stack | 0.0126 | 0.0126 | 0.005-0.031 K/W |
| 7 radiation | 0.0069 | 0.0052 | 0.4-1.8 % |
| 8 edges | 0.0130 | 0.0130 | 0-3 % |
| 9 thermocouple | 0.0237 | 0.0237 | face mean 315.0028 K, max 316.1916 K |
| 10 transient | 0.0043 | 0.0043 | 0-1 % |
| 11 mesh | 0.0000 | 0.0000 | not bounded: ladder run missing |

R(B) / R(A) = 0.572
