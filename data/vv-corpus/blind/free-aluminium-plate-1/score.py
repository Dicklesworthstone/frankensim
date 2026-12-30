"""Score the committed predictions against the released measurements, by the rule in ASSUMPTIONS.md.

usage: score.py <predictions.csv> <observations.csv> <output csv>
"""
import csv
import sys


def rows(path):
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


measured = {int(r["mode"]): r for r in rows(sys.argv[2])}
out, counts, errors = [], {}, []
for p in rows(sys.argv[1]):
    m = measured.pop(int(p["mode"]))
    value, nominal = float(m["frequency_hz"]), float(p["predicted_hz"])
    lo, hi = float(p["low_hz"]), float(p["high_hz"])
    beyond = max(lo - value, value - hi, 0.0)
    verdict = "inside" if beyond == 0 else "outside" if beyond < (hi - lo) / 2 else "confidently wrong"
    counts[verdict] = counts.get(verdict, 0) + 1
    error = 100 * (nominal / value - 1)
    errors.append(error)
    out.append([p["mode"], p["nodal_lines"], m["shape"], p["predicted_hz"], p["low_hz"], p["high_hz"],
                m["frequency_hz"], f"{error:.2f}", f"{beyond:.3f}", verdict])
assert not measured, measured
with open(sys.argv[3], "x", encoding="utf-8", newline="") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow("mode,nodal_lines,measured_shape,predicted_hz,low_hz,high_hz,measured_hz,error_percent,beyond_interval_hz,"
               "verdict".split(","))
    w.writerows(out)
print(counts)
print("predicted minus measured, percent:", [round(v, 2) for v in errors])
