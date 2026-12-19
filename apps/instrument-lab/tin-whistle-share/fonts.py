"""Prepare static faces for Satori from the lab's installed variable WOFF2 fonts."""
from pathlib import Path
from sys import argv

from fontTools.ttLib import TTFont
from fontTools.varLib.instancer import instantiateVariableFont

base = Path(__file__).resolve().parents[1] / "node_modules/@fontsource-variable"
out = Path(argv[1])
for face, weight, style in [("fraunces", 580, "normal"), ("fraunces", 540, "italic"),
                            ("inter", 520, "normal")]:
    kind = "full" if face == "fraunces" else "wght"
    font = TTFont(base / face / "files" / f"{face}-latin-{kind}-{style}.woff2")
    settings = {"wght": weight, "opsz": 82, "SOFT": 25}
    axes = {a.axisTag: settings.get(a.axisTag, a.defaultValue) for a in font["fvar"].axes}
    result = instantiateVariableFont(font, axes)
    result.flavor = None
    with (out / f"{face}-{style}.ttf").open("xb") as dest:
        result.save(dest)
