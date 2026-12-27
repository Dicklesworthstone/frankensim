#!/usr/bin/env python3
"""after_score.py: how much of case A's error its mesh explains. Written after the score; it changes neither.

Reads results/run.log (the prediction runs) and results/after-score-rf7-ladder.log (rf7-ladder, run again with
a conduction solve that retries a stalled solve once with smoothed-aggregation AMG, frankensim-w6oy9) and
prints R by analyze.py's formula for the nominal mesh and for the finest rung of the ladder, the rungs' maximum
temperatures, and the nominal mesh's distance from the Richardson-extrapolated maximum."""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from analyze import F, Q, r_total  # noqa: E402  (the prediction's own formula, unchanged)
MEASURED_A = 1.126  # results/score.md, case A


def read(log, name):
    report, fld, lines, inside = None, None, [], False
    with open(log, encoding='utf-8', errors='replace') as f:
        for line in f:
            if line.startswith(f'=== {name} report ') and line.rstrip().endswith(' begin'):
                inside, lines = True, []
            elif line.startswith(f'=== {name} report end'):
                inside, report = False, json.loads(''.join(lines))
            elif inside:
                lines.append(line)
            elif line.startswith(f'=== {name} field '):
                fld = json.loads(line[len(f'=== {name} field '):])
    return report, fld


def main():
    nom, fnom = read(os.path.join(HERE, 'results', 'run.log'), 'rf7-nominal')
    lad, flad = read(os.path.join(HERE, 'results', 'after-score-rf7-ladder.log'), 'rf7-ladder')
    rn, rf = r_total(nom, fnom)[0], r_total(lad, flad)[0]
    disc = next(t for t in lad['budget_terms'] if t['kind'] == 'discretization')
    conv = lad['convergence']
    rungs, extra = conv['rungs'], conv['richardson_extrapolated']
    print('rungs (maximum temperature):')
    for g in rungs:
        print('  %d  %6d dof  %.3f K' % (g['ordinal'], g['dof'], g['qoi_value']))
    print('  extrapolated   %.3f K (%s: observed order %.2f, theoretical %.0f)' % (
        extra, conv['status'], conv['observed_order'], conv['theoretical_order']))
    print('nominal mesh: %d cells, maximum %.3f K (rung 0: %.3f K)' % (
        fnom['cells'], fnom['t_max_points'], rungs[0]['qoi_value']))
    print('R nominal %.3f K/W, R finest rung (%d cells) %.3f K/W: %+.3f K/W, %+.1f %%' % (
        rn, flad['cells'], rf, rf - rn, 100 * (rf / rn - 1)))
    d0 = extra - rungs[0]['qoi_value']
    print('nominal maximum below the extrapolated one by %.3f K = %.3f K/W, %.1f %% of R' % (
        d0, d0 / Q * F, 100 * d0 / Q * F / rn))
    print('ladder half-width %.3f K = %.4f K/W (the rule of item 11)' % (disc['value'], disc['value'] / Q * F))
    print('error against the measured %.3f K/W: nominal %+.1f %%, finest rung %+.1f %%' % (
        MEASURED_A, 100 * (rn / MEASURED_A - 1), 100 * (rf / MEASURED_A - 1)))


if __name__ == '__main__':
    main()
