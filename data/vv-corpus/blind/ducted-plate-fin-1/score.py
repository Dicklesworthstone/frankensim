"""Score the committed predictions against the released measurements, by the rule in ASSUMPTIONS.md.

usage: score.py <predictions.csv> <observations.csv> <output csv>
"""
import csv
import sys


def rows(path):
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(line for line in f if not (line.startswith("#") or ": " in line.split(",")[0])))


measured = {(r["specimen_id"], r["qoi_name"]): r for r in rows(sys.argv[2])}
out, counts, errors = [], {}, {}
for p in rows(sys.argv[1]):
    m = measured.pop((p["specimen_id"], p["qoi_name"]))
    assert m["unit"] == p["unit"]
    value, nominal = float(m["observed_value"]), float(p["predicted_nominal"])
    lo, hi = float(p["interval_lo"]), float(p["interval_hi"])
    beyond = max(lo - value, value - hi, 0.0)
    verdict = "inside" if beyond == 0 else "outside" if beyond < (hi - lo) / 2 else "confidently wrong"
    counts[verdict] = counts.get(verdict, 0) + 1
    error = 100 * (nominal / value - 1)
    errors.setdefault(p["qoi_name"], []).append(error)
    out.append([p["specimen_id"], p["qoi_name"], p["unit"], p["predicted_nominal"], p["interval_lo"], p["interval_hi"],
                m["observed_value"], m["measurement_sigma"], f"{error:.1f}", f"{beyond:.4f}", verdict])
assert not measured, measured
with open(sys.argv[3], "x", encoding="utf-8", newline="") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow("specimen_id,qoi_name,unit,predicted_nominal,interval_lo,interval_hi,observed_value,measurement_sigma,"
               "error_percent,beyond_interval,verdict".split(","))
    w.writerows(out)
print(counts)
for name, e in errors.items():
    print(name, "predicted minus measured, percent:", [round(v, 1) for v in e])
