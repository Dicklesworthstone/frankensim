# A pin fin from an Abaqus deck

`fin.inp` describes an aluminium pin fin, 10 mm square and 50 mm long, cut into 240 linear
tetrahedra. Its base is held at 80 °C. A film of 10 W/(m² K) to air at 25 °C covers its sides
and tip. The file is an ordinary Abaqus or CalculiX steady heat-transfer deck in SI units.

```
frankensim heat-deck examples/heat-deck/fin.inp
```

This command reports 1.1302 W through the base. The tip corners are at 78.23 °C. The exact
one-dimensional fin with a convective tip passes 1.13024 W. The fin is thin enough, with a Biot
number of 3e-4, for the one-dimensional answer to apply.

The command also reads tetrahedra of 10 nodes and hexahedra of 8 or 20, heat put in at nodes
(`*CFLUX`) and heat generated in some of the elements (`*DFLUX` with `BF`). The cards it reads and the
cards it refuses are listed in `crates/fs-cli/CONTRACT.md`, under `heat-deck`.
