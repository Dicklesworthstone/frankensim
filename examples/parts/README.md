# A board to look at

`adafruit-1782-mcp9808.step` is a small circuit board as its maker publishes it: the board, a temperature sensor, a
capacitor and one resistor that is used five times.

```sh
frankensim part examples/parts/adafruit-1782-mcp9808.step
frankensim part examples/parts/adafruit-1782-mcp9808.step --only "MSOP8_0.65MM" --density "1850 kg/m^3"
```

The first command names the parts and measures the whole board. The second takes the sensor out of it. The density is an
example for a plastic package, not a value of this chip.

The maker also publishes a mesh of the whole board, `1782 MCP9808.stl`. A test compares the volume, the balance point and
the size with it.

Source: [Adafruit_CAD_Parts](https://github.com/adafruit/Adafruit_CAD_Parts), folder `1782 MCP9808`, Git blob
`bd3442afffdbc86df3adedad71981dd1079416a8`. Copyright (c) 2016 Adafruit Industries, MIT License; its text is in
[`data/cad-import-corpus/LICENSE-Adafruit-MIT.txt`](../../data/cad-import-corpus/LICENSE-Adafruit-MIT.txt).
