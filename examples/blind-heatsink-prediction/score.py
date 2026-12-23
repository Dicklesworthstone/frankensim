#!/usr/bin/env python3
"""score.py PREDICTIONS_JSON SEALED_RESULTS_TSV OUTDIR: score the committed prediction against the measured values.

The rule is the one ASSUMPTIONS.md fixed before any run: each case is scored against its outer interval, inside or
outside (with the distance beyond it). Also reported, not scored: the RSS band, the error of the nominal value and
the measured R(B) / R(A) beside the predicted one. Writes OUTDIR/score.tsv and OUTDIR/score.md.
"""
import csv
import json
import sys

SPECIMEN = {'rf7': 'RF-7', 'pf7': 'PF-7'}


def main():
    pred = json.load(open(sys.argv[1]))
    with open(sys.argv[2], encoding='utf-8') as f:
        rows = list(csv.DictReader((line for line in f if not line.startswith('#')), delimiter='\t'))
    measured = {r['specimen']: r for r in rows if r['in_spec'] == 'yes'}
    assert sorted(measured) == sorted(SPECIMEN.values()), measured
    out = []
    for g, name in SPECIMEN.items():
        p, m = pred[g], measured[name]
        assert m['quantity'] == 'R_hs_measured' and m['unit'] == 'K/W' and m['uncertainty_unit'] == 'K/W', m
        value, u = float(m['value']), float(m['uncertainty_halfwidth'])
        lo, hi = p['outer']
        beyond = max(lo - value, value - hi, 0.0)
        out.append({
            'case': m['case'], 'specimen': name, 'measured_K_per_W': value, 'measured_halfwidth_K_per_W': u,
            'predicted_K_per_W': p['R_K_per_W'], 'error_percent': 100 * (p['R_K_per_W'] / value - 1),
            'error_in_measured_halfwidths': (p['R_K_per_W'] - value) / u,
            'outer_lo': lo, 'outer_hi': hi, 'beyond_outer_K_per_W': beyond,
            'verdict': 'inside' if beyond == 0 else 'outside',
            'rss_lo': p['rss'][0], 'rss_hi': p['rss'][1],
            'inside_rss': p['rss'][0] <= value <= p['rss'][1],
            'outer_width_ratio': hi / lo,
        })
    ratio_measured = float(measured['PF-7']['value']) / float(measured['RF-7']['value'])
    with open(sys.argv[3] + '/score.tsv', 'w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]), delimiter='\t', lineterminator='\n')
        w.writeheader()
        for r in out:
            w.writerow({k: ('%.4f' % v if isinstance(v, float) else v) for k, v in r.items()})
    md = ['| Case | Measured R (K/W) | Predicted R (K/W) | Error | Outer interval | Score | RSS band |',
          '|---|---|---|---|---|---|---|']
    for r in out:
        md.append('| %s, %s | %.3f +- %.3f | %.3f | %+.1f %% (%+.1f half-widths) | %.3f to %.3f | %s | %.3f to %.3f (%s) |' % (
            r['case'], r['specimen'], r['measured_K_per_W'], r['measured_halfwidth_K_per_W'], r['predicted_K_per_W'],
            r['error_percent'], r['error_in_measured_halfwidths'], r['outer_lo'], r['outer_hi'], r['verdict'],
            r['rss_lo'], r['rss_hi'], 'inside' if r['inside_rss'] else 'outside'))
    md += ['', 'R(B) / R(A): measured %.3f, predicted %.3f.' % (ratio_measured, pred['ratio_B_over_A'])]
    with open(sys.argv[3] + '/score.md', 'w', encoding='utf-8') as f:
        f.write('\n'.join(md) + '\n')
    print('\n'.join(md))


if __name__ == '__main__':
    main()
