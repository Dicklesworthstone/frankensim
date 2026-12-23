#!/usr/bin/env python3
"""analyze.py RUN_LOG OUTDIR: the predicted thermal resistances and their intervals from one run_all.sh log.

Written, and its sha256 put on the bead, before the prediction runs returned. It applies ASSUMPTIONS.md as follows.
Every number comes from the log (report.json of each run, field_stats.py of each field) or from ASSUMPTIONS.md.

Per heat sink g (rf7 = case A, pf7 = case B), Q = 24.35 W, T_in = 294.65 K:
  T_tc       = midpoint of the heated face's area-weighted mean and the body's hottest temperature (item 9)
  R_solver   = (T_tc - T_in) / Q, from run g-nominal
  F          = 0.990 * 0.985 * 0.995  (radiation 1.0 %, edge losses 1.5 %, transient 0.5 %; items 7, 8, 10)
  R          = (R_solver + 0.018) * F (item 6 in series, then the factors)
Each item adds a low and a high excursion (both >= 0), in K/W of R:
  1 conductivity  FrankenSim `parameters` half-width / Q * F, both sides (its tolerance is the 120-170 range)
  2 flow          R of runs g-flow-low and g-flow-high minus R; positive parts go high, negative parts low
  3 share         the same with g-share-low and g-share-high
  4 faces         FrankenSim `geometry` half-width / Q * F, both sides
  5 card          FrankenSim `model-form` half-width / Q * F on the high side; on the low side scaled linearly
                  from the card's own fraction (read from the term's reason) to the true-Nu excess of item 5:
                  0.40 for the plate card, 0.25 for the pin card
  6 stack         0.013 * F both sides (0.005-0.031 around 0.018)
  7 radiation     R * (0.996/0.990 - 1) high, R * (1 - 0.982/0.990) low
  8 edges         R * (1/0.985 - 1) high, R * (1 - 0.970/0.985) low
  9 thermocouple  (T_max - face mean) / 2 / Q * F, both sides
  10 transient    R * (1/0.995 - 1) high, R * (1 - 0.990/0.995) low
  11 mesh         FrankenSim `discretization` half-width of run g-ladder / Q * F, both sides; "not bounded" if
                  the ladder run did not finish
Outer interval: [R - sum of low, R + sum of high]; RSS band: [R - sqrt(sum low^2), R + sqrt(sum high^2)].
Items whose run is missing count zero and are listed in the table. Not added (reported): `boundary-conditions` (the ambient envelope moves T_in and T_max together), roundoff and
solver-algebraic terms. Writes OUTDIR/predictions.json and OUTDIR/predictions.md.
"""
import json
import math
import re
import sys

Q, T_IN = 24.35, 294.65
F = 0.990 * 0.985 * 0.995
R_STACK, STACK_HALF = 0.018, 0.013
CARD_EXCESS = {'rf7': 0.40, 'pf7': 0.25}
NAME = {'rf7': 'A: RF-7 plate fins, 3.7 m/s', 'pf7': 'B: PF-7 in-line pins, 3.3 m/s'}


def parse(log):
    reports, fields, notes = {}, {}, []
    lines = log.split('\n')
    i = 0
    while i < len(lines):
        line = lines[i]
        m = re.match(r'=== (\S+) report \S+ begin$', line)
        if m:
            j = lines.index(f'=== {m.group(1)} report end', i)
            reports[m.group(1)] = json.loads('\n'.join(lines[i + 1:j]))
            i = j + 1
            continue
        m = re.match(r'=== (\S+) field (\{.*\})$', line)
        if m:
            fields[m.group(1)] = json.loads(m.group(2))
        elif re.match(r'=== (workdir|binary|host|card|source-hash) ', line) or re.match(r'^[0-9a-f]{64}  ', line):
            notes.append(line)
        i += 1
    return reports, fields, notes


def term(report, kind):
    for t in report['budget_terms']:
        if t['kind'] == kind:
            return t
    return None


def r_total(report, field):
    t_max = report['qois'][0]['value']
    t_tc = (field['heated_face_mean_k'] + t_max) / 2
    return ((t_tc - T_IN) / Q + R_STACK) * F, t_max, t_tc


def stage(report, name):
    return next((s['summary'] for s in report['stages'] if s['stage'] == name), {})


def one(g, reports, fields):
    nom, fnom = reports.get(f'{g}-nominal'), fields.get(f'{g}-nominal')
    if nom is None or fnom is None:
        return {'case': NAME[g], 'missing': 'nominal run'}
    r, t_max, t_tc = r_total(nom, fnom)
    k = lambda kind: (term(nom, kind) or {}).get('value')
    items = []
    p = k('parameters')
    items.append(('1 conductivity', p / Q * F, p / Q * F, 'parameters term %.4f K' % p))
    for n, name in (('2 flow', 'flow'), ('3 share', 'share')):
        lo = hi = 0.0
        seen = []
        for side in ('low', 'high'):
            c = f'{g}-{name}-{side}'
            if c in reports and c in fields:
                d = r_total(reports[c], fields[c])[0] - r
                hi, lo = max(hi, d), max(lo, -d)
                seen.append('%s %+.4f' % (side, d))
            else:
                seen.append(f'{side} missing')
        items.append((n, lo, hi, ', '.join(seen)))
    gm = k('geometry')
    if gm is not None:
        items.append(('4 faces', gm / Q * F, gm / Q * F, 'geometry term %.4f K' % gm))
    else:
        # 2026-12-23 17:4xZ, after the runs returned and before any measurement was opened: the posted script
        # (sha256 0c3140f2...) stopped here on a `geometry` term without a value. Same rule as item 11 and the
        # docstring's missing items: count zero, list it as not bounded, with the solver's reason.
        gt = term(nom, 'geometry') or {}
        items.append(('4 faces', 0.0, 0.0, 'not bounded: geometry term %s (%s)' % (
            gt.get('state'), (gt.get('reason') or 'absent')[:120])))
    mf = term(nom, 'model-form')
    frac = float(re.search(r'1 -/\+ ([0-9.]+)', mf['reason']).group(1))
    base = mf['value'] / Q * F
    items.append(('5 card', base * CARD_EXCESS[g] / frac, base,
                  'model-form %.4f K at +-%g, low side scaled to %g' % (mf['value'], frac, CARD_EXCESS[g])))
    items.append(('6 stack', STACK_HALF * F, STACK_HALF * F, '0.005-0.031 K/W'))
    items.append(('7 radiation', r * (1 - 0.982 / 0.990), r * (0.996 / 0.990 - 1), '0.4-1.8 %'))
    items.append(('8 edges', r * (1 - 0.970 / 0.985), r * (1 / 0.985 - 1), '0-3 %'))
    half_tc = (t_max - fnom['heated_face_mean_k']) / 2 / Q * F
    items.append(('9 thermocouple', half_tc, half_tc, 'face mean %.4f K, max %.4f K' % (fnom['heated_face_mean_k'], t_max)))
    items.append(('10 transient', r * (1 - 0.990 / 0.995), r * (1 / 0.995 - 1), '0-1 %'))
    lad = reports.get(f'{g}-ladder')
    disc = (term(lad, 'discretization') or {}) if lad else {}
    if disc.get('value') is not None and disc.get('state') != 'no-data':
        items.append(('11 mesh', disc['value'] / Q * F, disc['value'] / Q * F,
                      'ladder discretization %.4f K (ladder T_max %.4f K)' % (disc['value'], lad['qois'][0]['value'])))
        bounded = True
    else:
        items.append(('11 mesh', 0.0, 0.0, 'not bounded: ladder run %s' % ('missing' if lad is None else disc.get('state'))))
        bounded = False
    low, high = sum(i[1] for i in items), sum(i[2] for i in items)
    gaps = [i[0] for i in items if 'missing' in i[3] or 'not bounded' in i[3]]
    flow = stage(nom, 'flow-network')
    cond = stage(nom, 'conduction')
    return {
        'case': NAME[g], 'R_K_per_W': r, 'outer': [r - low, r + high],
        'rss': [r - math.sqrt(sum(i[1] ** 2 for i in items)), r + math.sqrt(sum(i[2] ** 2 for i in items))],
        'mesh_bounded': bounded, 'incomplete_items': gaps, 'T_max_K': t_max, 'T_tc_K': t_tc, 'face_mean_K': fnom['heated_face_mean_k'],
        'R_solver_K_per_W': (t_tc - T_IN) / Q,
        'items': [{'item': i[0], 'low': i[1], 'high': i[2], 'basis': i[3]} for i in items],
        'not_added': {kd: k(kd) for kd in ('boundary-conditions', 'roundoff', 'solver-algebraic')},
        'flow_m3_s': flow.get('flow_mid'), 'bypass_fraction': flow.get('leakage_fraction'),
        'mesh': {'elements': cond.get('elements'), 'vertices': cond.get('vertices'),
                 'energy_relative_closure': cond.get('energy_relative_closure')},
        'verdict': nom['qois'][0]['verdict'], 'run_id': nom['run_id'],
        'code_version': nom['provenance']['code_version'],
    }


def main():
    with open(sys.argv[1]) as f:
        log = f.read()
    out = sys.argv[2]
    reports, fields, notes = parse(log)
    res = {g: one(g, reports, fields) for g in ('rf7', 'pf7')}
    if 'R_K_per_W' in res['rf7'] and 'R_K_per_W' in res['pf7']:
        res['ratio_B_over_A'] = res['pf7']['R_K_per_W'] / res['rf7']['R_K_per_W']
    res['runs_in_log'] = sorted(reports)
    res['log_notes'] = notes
    with open(out + '/predictions.json', 'w') as f:
        json.dump(res, f, indent=1)
    md = ['| Case | R (K/W) | Outer interval | RSS band | Items without a run |', '|---|---|---|---|---|']
    for g in ('rf7', 'pf7'):
        c = res[g]
        if 'R_K_per_W' not in c:
            md.append(f"| {c['case']} | missing: {c['missing']} | | | |")
            continue
        md.append('| %s | %.3f | %.3f - %.3f | %.3f - %.3f | %s |' % (
            c['case'], c['R_K_per_W'], *c['outer'], *c['rss'], ', '.join(c['incomplete_items']) or 'none'))
    for g in ('rf7', 'pf7'):
        c = res[g]
        if 'items' not in c:
            continue
        md += ['', f"{c['case']}: excursions in K/W", '', '| Item | Low | High | Basis |', '|---|---|---|---|']
        md += ['| %s | %.4f | %.4f | %s |' % (i['item'], i['low'], i['high'], i['basis']) for i in c['items']]
    if 'ratio_B_over_A' in res:
        md += ['', 'R(B) / R(A) = %.3f' % res['ratio_B_over_A']]
    with open(out + '/predictions.md', 'w') as f:
        f.write('\n'.join(md) + '\n')
    print('\n'.join(md))


if __name__ == '__main__':
    main()
