#!/usr/bin/env python3
"""Put the printed series length t_a of Lefebvre and Scavone on a DG card as a passive bore shortening.

usage: python3 -I lower_printed_series_lengths_dg.py LIVE.performance DG.performance OUT.performance [--elements COUNT]

LIVE is the reed-performance card of the note (its `hole RADIUS HEIGHT BORE_RADIUS OPEN` rows give each hole's radius b, chimney
height t, bore radius a at the hole and open/closed state). DG is a frankensim-material-modal-dg-valve-v1 card whose
`dg_side_chimney PORT ELEMENT X Y RADIUS LENGTH K P` rows are the same holes in the same order (PORT = hole number + 1).

THE PHYSICS. The printed thick-wall hole of Lefebvre and Scavone (J. Acoust. Soc. Am. 131(4), 2012) is a shunt (the chimney, whose
lengths lower_printed_hole_lengths_dg.py lowers) plus a SERIES impedance Z_a = -i k Z_0 t_a acting on the bore at the hole,
with the signed series length (fs-duct hole_lengths.rs, `series_m`, with hand values in its tests)
    open   (Eq. 33):  t_a = (-0.35 + 0.06 tanh(2.7 t / b)) b d^2
    closed (Eq. 34):  t_a = (-0.12 - 0.17 tanh(2.4 t / b)) b d^2        d = b / a
Both are NEGATIVE: an inertance -rho |t_a| / (pi a^2). A DG junction has no series element and a negative lumped inertance would
not be passive. The passive equivalent is a bore SHORTENING by |t_a| at the hole: it removes the same inertance at the hole's own
area. The compliance of the removed volume goes with it (A |t_a| / (rho c^2)); that is second order in k a and is not corrected.

WHAT THE SCRIPT DOES, per hole in order from the reed, on a card whose hole faces are exact `dg_segment` boundaries (the card writes the
segment list so; the face station is the bore length minus X_M):
  * the dg_segment that ENDS at the hole's face is shortened by |t_a| (a cone keeps its end radii);
  * every `gas_station` keeps its RELATIVE position inside its segment (the profile follows the geometry; the first station stays at 0
    and the last becomes the new bore length, which the engine requires);
  * X_M of each hole is the new bore length minus its new face station (X_M is measured from the bell);
  * each chimney's downstream ELEMENT is checked on the original DG mesh and reassigned to that same physical boundary on the shortened mesh. K, P, radii and chimney lengths are retained.
It REFUSES by name unless: every hole face is a segment boundary within 1e-9 m, no gas station lands within 1e-9 m of a boundary
before or after (so no span appears or disappears), the mesh resolves all active spans, no segment is shortened by more than half of its length, b < a at every hole, and the new bore length is the old
one minus the sum of the shortenings.

NAMED, NOT HIDDEN: G(ka) of Eq. 32 is still frozen at 1 and the mutual length of open holes is not represented (as in
lower_printed_hole_lengths_dg.py). The location of the removed inertance is the hole's face, as the printed series element is.
With --elements COUNT the output uses that many axial bore elements. Every rung starts from the original, unshortened card.
The source face indices are validated at the original resolution. Each output chimney connects at the corresponding face on
the new resolution. Branch meshes, polynomial order, propagation settings, and state budgets remain as authored; the renderer
enforces its usual limits on the resulting model. A segmented bore may use homogeneous ambient gas or prescribed gas stations.
Writing never overwrites an existing file.
"""
import argparse
import math
import re
import sys

TOL = 1e-9  # metres
# Rust str::split_ascii_whitespace used by the native DG Reader. Record
# detection and field replacement must see exactly the same column positions.
FIELDS = re.compile(r"[^ \t\n\r\f]+")


def series_length_m(b, t, a, is_open):
    """Eq. 33 (open) or Eq. 34 (closed): the signed series length referred to the bore."""
    d = b / a
    if is_open:
        return (-0.35 + 0.06 * math.tanh(2.7 * t / b)) * b * d * d
    return (-0.12 - 0.17 * math.tanh(2.4 * t / b)) * b * d * d


def refuse(message):
    sys.exit(f"lower_printed_series_lengths_dg: {message}")


def live_holes(text):
    holes = []
    for line in text.split("\n"):
        fields = FIELDS.findall(line)
        if fields and fields[0] == "hole":
            if len(fields) != 5 or fields[4] not in ("0", "1"):
                refuse(f"malformed live hole row: {line!r}")
            holes.append((float(fields[1]), float(fields[2]), float(fields[3]), fields[4] == "1"))
    return holes


def segment_length_index(fields):
    if fields[1] == "cylinder" and len(fields) == 4:
        return 3
    if fields[1] == "cone" and len(fields) == 5:
        return 4
    refuse(f"unsupported dg_segment row: {' '.join(fields)!r}")


def downstream_elements(lengths, bounds, stations, elements, uniform):
    """Element immediately downstream of each segment end, matching DgDuct::assemble_at_stations.

    The uniform-field route uses each original segment length verbatim. A nonuniform
    field splits spans by subtraction, even on a segment with no interior gas knot.
    Preserve that arithmetic: a one-ulp difference can break a tied remainder.
    """
    spans = []
    segment_ends = []
    station = 0
    for i, length in enumerate(lengths):
        if uniform:
            spans.append(length)
        else:
            left = bounds[i]
            while station < len(stations) and stations[station] < bounds[i + 1]:
                right = stations[station]
                spans.append(right - left)
                left = right
                station += 1
            spans.append(bounds[i + 1] - left)
        segment_ends.append(len(spans))

    extra = elements - len(spans)
    if extra < 0:
        refuse(f"the card has {len(spans)} spans for only {elements} elements")
    # One element per span, then proportional whole shares; the largest
    # fractional shares take the leftover elements, in span order on ties.
    shares = [extra * (length / bounds[-1]) for length in spans]
    whole = [math.floor(x) for x in shares]
    counts = [1 + n for n in whole]
    order = sorted(range(len(spans)), key=lambda i: whole[i] - shares[i])
    for i in order[:extra - sum(whole)]:
        counts[i] += 1
    faces = [0]
    for n in counts:
        faces.append(faces[-1] + n)
    return [faces[end] for end in segment_ends]


def lower(live_text, dg_text, *, target_elements=None):
    """Return (new DG text, table rows). Refuses any mismatch between the live holes and the DG chimneys or any broken invariant."""
    holes = live_holes(live_text)
    lines = dg_text.split("\n")
    if not lines or lines[0] != "frankensim-material-modal-dg-valve-v1":
        refuse("the DG card's first line must be frankensim-material-modal-dg-valve-v1")
    # Only inspect the main bore. An optional upstream_tract owns a second
    # independent DG bore with its own segments, gas stations, walls and ports.
    fields_by_line = []
    for line in lines:
        fields = FIELDS.findall(line)
        if fields and fields[0] in ("upstream_tract", "player_tract", "supply", "finite_gas", "slit_length", "schedule"):
            break
        fields_by_line.append(fields)

    def rows_with(name):
        return [i for i, fields in enumerate(fields_by_line) if fields and fields[0] == name]

    for i in rows_with("dg_wall") + rows_with("dg_wall_main"):
        if fields_by_line[i][1:2] == ["regions"]:
            refuse("regional main-bore wall intervals need their own geometry remapping")
    seg_at = rows_with("dg_segment")
    chim_at = rows_with("dg_side_chimney")
    gas_at = rows_with("gas_station")
    bore_at = rows_with("dg_bore")
    if len(bore_at) != 1 or not seg_at:
        refuse("the DG card needs one dg_bore row and dg_segment rows")
    if not holes or len(holes) != len(chim_at):
        refuse(f"the live card has {len(holes)} holes and the DG card {len(chim_at)} chimneys")
    bore = fields_by_line[bore_at[0]]
    elements = int(bore[3])
    output_elements = elements if target_elements is None else target_elements
    if not 1 <= output_elements <= 512:  # fs_duct::dg::MAX_DG_ELEMENTS
        refuse("the output bore mesh needs between 1 and 512 elements")
    if "gas_steady" in bore:
        refuse("a generated steady gas field needs its own geometry remapping")
    if "gas_field" in bore:
        if int(bore[bore.index("gas_field") + 1]) != len(gas_at) or len(gas_at) < 2:
            refuse("gas_field must declare the complete list of at least two gas stations")
    elif gas_at:
        refuse("gas_station rows need a prescribed gas_field on the bore")
    if int(bore[1]) != len(seg_at):
        refuse(f"dg_bore says {bore[1]} segments, the card has {len(seg_at)}")
    seg_fields = [fields_by_line[i] for i in seg_at]
    length_index = [segment_length_index(f) for f in seg_fields]
    seg_len = [float(f[k]) for f, k in zip(seg_fields, length_index)]
    if any(not math.isfinite(length) or length <= 0.0 for length in seg_len):
        refuse("DG segment lengths must be positive and finite")
    if rows_with("dg_side_opening") or rows_with("dg_gas_network"):
        refuse("additional flush openings or a gas network need their own geometry remapping")
    bounds = [0.0]
    for length in seg_len:
        bounds.append(bounds[-1] + length)
    total = bounds[-1]
    gas_z = [float(fields_by_line[i][1]) for i in gas_at]
    if (not math.isfinite(total) or not all(math.isfinite(z) for z in gas_z)
            or any(b <= a for a, b in zip(gas_z, gas_z[1:]))):
        refuse("DG gas stations must be finite and strictly increasing")
    if gas_z and (gas_z[0] != 0.0 or abs(gas_z[-1] - total) > TOL):
        refuse("the gas stations must run from 0 to the full bore length")
    inside = gas_z[1:-1]
    for z in inside:
        if not 0 < z < total or min(abs(z - b) for b in bounds) <= TOL:
            refuse(f"a gas station at {z} m sits on a segment boundary")
    states = [tuple(map(float, fields_by_line[i][2:])) for i in gas_at]
    uniform = not states or all(state == states[0] for state in states)
    old_faces = downstream_elements(seg_len, bounds, inside, elements, uniform)
    closed_ports = {int(fields_by_line[i][1]) for i in rows_with("dg_terminal_closed")}
    shorten = [0.0] * len(seg_len)
    rows = []
    for k, ((b, t, a, is_open), i) in enumerate(zip(holes, chim_at)):
        fields = fields_by_line[i]
        if len(fields) != 9:
            refuse(f"chimney row {i + 1} does not have nine fields: {lines[i]!r}")
        port, x_m, radius = int(fields[1]), float(fields[3]), float(fields[5])
        if port != k + 2 or not math.isclose(radius, b, rel_tol=1e-12):
            refuse(f"hole {k + 1}: live (b {b}) does not match DG chimney port {port} (radius {radius})")
        if (port not in closed_ports) != is_open:
            refuse(f"hole {k + 1}: live card says {'open' if is_open else 'closed'}, the DG card's dg_terminal_closed list says the opposite")
        if not 0.0 < b < a:
            refuse(f"hole {k + 1}: b {b} is not inside the bore radius {a}; the printed fits are for d = b / a <= 1")
        face = total - x_m
        ends = [s for s in range(len(seg_len)) if abs(bounds[s + 1] - face) <= TOL]
        if len(ends) != 1:
            refuse(f"hole {k + 1} (port {port}): its face at {face} m is not a segment boundary")
        face_element = old_faces[ends[0]]
        if face_element >= elements or int(fields[2]) != face_element:
            refuse(f"hole {k + 1}: downstream element {fields[2]} does not select the interior boundary at {face} m (element {face_element})")
        t_a = series_length_m(b, t, a, is_open)
        if not t_a < 0.0:
            refuse(f"hole {k + 1}: t_a {t_a} is not negative")
        shorten[ends[0]] += -t_a
        rows.append([k + 1, port, is_open, b, a, t, t_a, ends[0], x_m])
    for s, cut in enumerate(shorten):
        if cut > 0.5 * seg_len[s]:
            refuse(f"segment {s + 1} would lose {cut} of {seg_len[s]} m (more than half)")
    new_len = [length - cut for length, cut in zip(seg_len, shorten)]
    new_bounds = [0.0]
    for length in new_len:
        new_bounds.append(new_bounds[-1] + length)
    new_total = new_bounds[-1]
    if abs(new_total - (total - sum(shorten))) > 1e-12:
        refuse("the new bore length is not the old one minus the shortenings")
    # segment rows
    for i, fields, k, length in zip(seg_at, seg_fields, length_index, new_len):
        fields = list(fields)
        fields[k] = repr(length)
        lines[i] = " ".join(fields)
    # gas stations keep their relative position inside their segment
    new_gas = []
    for i, z in zip(gas_at, gas_z):
        if abs(z) <= TOL:
            z_new = 0.0
        elif abs(z - total) <= TOL:
            z_new = new_total
        else:
            s = max(s for s in range(len(seg_len)) if bounds[s] < z)
            z_new = new_bounds[s] + (z - bounds[s]) / seg_len[s] * new_len[s]
        new_gas.append(z_new)
        fields = fields_by_line[i]
        fields[1] = repr(z_new)
        lines[i] = " ".join(fields)
    for z in new_gas[1:-1]:
        if min(abs(z - b) for b in new_bounds) <= TOL:
            refuse(f"after the shortening a gas station at {z} m sits on a segment boundary")
    new_faces = downstream_elements(new_len, new_bounds, new_gas[1:-1], output_elements, uniform)
    if output_elements != elements:
        bore[3] = str(output_elements)
        lines[bore_at[0]] = " ".join(bore)
    # Keep both the DG junction and the exterior footprint on the same segment end.
    for (k, port, is_open, b, a, t, t_a, end, x_m), i in zip(rows, chim_at):
        fields = fields_by_line[i]
        fields[2] = str(new_faces[end])
        fields[3] = repr(new_total - new_bounds[end + 1])
        lines[i] = " ".join(fields)
    return "\n".join(lines), rows, total, new_total


def main(argv):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("live_path", metavar="LIVE.performance")
    parser.add_argument("dg_path", metavar="DG.performance")
    parser.add_argument("out_path", metavar="OUT.performance")
    parser.add_argument("--elements", type=int, metavar="COUNT", help="target number of axial bore elements")
    args = parser.parse_args(argv[1:])
    live_path, dg_path, out_path = args.live_path, args.dg_path, args.out_path
    with open(live_path, encoding="utf-8") as handle:
        live_text = handle.read()
    with open(dg_path, encoding="utf-8") as handle:
        dg_text = handle.read()
    text, rows, total, new_total = lower(live_text, dg_text, target_elements=args.elements)
    with open(out_path, "x", encoding="utf-8") as handle:  # never overwrite
        handle.write(text)
    print(f"wrote {out_path}: {len(rows)} holes shortened the bore from {total!r} to {new_total!r} m (sum {total - new_total!r}); G(ka) frozen at 1")
    print("# hole port state b_m a_m t_m t_a_m (the bore is shortened by -t_a at the hole's face)")
    for k, port, is_open, b, a, t, t_a, end, x_m in rows:
        print(f"{k} {port} {'open' if is_open else 'closed'} {b!r} {a!r} {t!r} {t_a!r}")


if __name__ == "__main__":
    main(sys.argv)
