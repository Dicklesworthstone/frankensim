// Pure SVG charts for Kitchen Explorer — zero external charting libraries.
import { s, h, fmt } from './store.js';

const svgTitle = (text) => s('title', null, text);

/** Dual repeatability ruler bar: shaded loose band, dashed strict line, dot for candidate error. */
export function rulerBar(m) {
  const W = 240;
  const H = 24;
  const vals = [m.candidate_error, m.strict_ruler, m.loose_ruler].filter(
    (v) => typeof v === 'number' && Number.isFinite(v)
  );
  const maxVal = Math.max(...vals.map(Math.abs), 1e-9) * 1.15;
  const x = (v) => 8 + ((W - 16) * Math.min(Math.abs(v), maxVal)) / maxVal;

  const kids = [s('line.track', { x1: 8, x2: W - 8, y1: H / 2, y2: H / 2 })];
  if (typeof m.loose_ruler === 'number' && Number.isFinite(m.loose_ruler)) {
    kids.push(
      s(
        'rect.spread',
        { x: 8, y: 4, width: Math.max(2, x(m.loose_ruler) - 8), height: H - 8, rx: 2 },
        svgTitle(`Loose cross-load/day ruler: <= ${fmt.num(m.loose_ruler, 3)} ${m.unit}`)
      )
    );
  }
  if (typeof m.strict_ruler === 'number' && Number.isFinite(m.strict_ruler)) {
    const sx = x(m.strict_ruler);
    kids.push(
      s(
        'line.strict',
        { x1: sx, x2: sx, y1: 2, y2: H - 2 },
        svgTitle(`Strict repeat-trial ruler: <= ${fmt.num(m.strict_ruler, 3)} ${m.unit}`)
      )
    );
  }
  if (typeof m.candidate_error === 'number' && Number.isFinite(m.candidate_error)) {
    const cls =
      m.ruler_verdict === 'inside'
        ? 'in'
        : m.ruler_verdict === 'loose-only'
          ? 'near'
          : m.ruler_verdict === 'outside'
            ? 'out'
            : 'na';
    kids.push(
      s(
        `circle.gap.${cls}`,
        { cx: x(m.candidate_error), cy: H / 2, r: 5 },
        svgTitle(`Candidate error: ${fmt.num(m.candidate_error, 3)} ${m.unit} (${m.ruler_verdict})`)
      )
    );
  }
  return s('svg.ruler', { viewBox: `0 0 ${W} ${H}`, width: W, height: H }, kids);
}

/** Lock-step physical vs simulated trace chart (raw SI units; zero peak-normalization). */
export function traceCompareChart(comp, opts = {}) {
  const mode = opts.mode || 'both'; // 'both' | 'sim' | 'real'
  const blind = Boolean(opts.blind);
  const blindOrder = opts.blindOrder || ['sim', 'real'];
  const ts = comp.timestamps_s || [];
  const sim = comp.simulated || [];
  const meas = comp.measured || [];
  const nullSeries = !blind && Array.isArray(comp.null_fldt) ? comp.null_fldt : [];

  if (!ts.length || (!sim.length && !meas.length)) {
    return h('p.empty', null, 'No synchronized samples in this trace.');
  }

  const W = 860;
  const H = 250;
  const L = 66;
  const R = 18;
  const T = 16;
  const B = 34;

  const allY = [...sim, ...meas, ...nullSeries].filter((v) => typeof v === 'number' && Number.isFinite(v));
  const finiteT = ts.filter((v) => typeof v === 'number' && Number.isFinite(v));
  if (!allY.length || !finiteT.length) {
    return h('p.empty', null, 'No finite raw-SI samples in this trace.');
  }
  const t0 = finiteT[0];
  const t1 = Math.max(finiteT[finiteT.length - 1], t0 + 1e-6);
  let yMin = Math.min(...allY);
  let yMax = Math.max(...allY);
  if (Math.abs(yMax - yMin) < 1e-6) {
    yMin -= 1;
    yMax += 1;
  } else {
    const pad = 0.08 * (yMax - yMin);
    yMin -= pad;
    yMax += pad;
  }

  const x = (t) => L + ((W - L - R) * (t - t0)) / (t1 - t0);
  const y = (v) => T + (H - T - B) * (1 - (v - yMin) / (yMax - yMin));
  const poly = (vals) =>
    vals
      .map((v, i) =>
        i < ts.length && Number.isFinite(ts[i]) && Number.isFinite(v)
          ? `${x(ts[i]).toFixed(1)},${y(v).toFixed(1)}`
          : null
      )
      .filter(Boolean)
      .join(' ');

  const kids = [];
  for (let i = 0; i <= 4; i++) {
    const v = yMin + ((yMax - yMin) * i) / 4;
    const py = y(v);
    kids.push(
      s('line.grid', { x1: L, x2: W - R, y1: py, y2: py }),
      s('text.axis', { x: L - 8, y: py + 4, 'text-anchor': 'end' }, `${fmt.num(v, 1)}`)
    );
  }
  for (let i = 0; i <= 5; i++) {
    const t = t0 + ((t1 - t0) * i) / 5;
    const px = x(t);
    kids.push(
      s('line.grid.v', { x1: px, x2: px, y1: T, y2: H - B }),
      s('text.axis', { x: px, y: H - B + 16, 'text-anchor': 'middle' }, `${fmt.num(t, 0)} s`)
    );
  }
  kids.push(
    s('text.axis', { x: L + 4, y: T + 10 }, `${comp.channel_label || comp.channel || 'Observable'} [${comp.unit || 'SI'}] (raw SI, unnormalized)`)
  );

  if (nullSeries.length && mode === 'both') {
    kids.push(s('polyline.trace-null', { points: poly(nullSeries) }, svgTitle('Null baseline (fldt-stub-v0)')));
  }

  if (blind) {
    const firstKey = blindOrder[0];
    const secondKey = blindOrder[1];
    const firstVals = firstKey === 'sim' ? sim : meas;
    const secondVals = secondKey === 'sim' ? sim : meas;
    if ((mode === 'both' || mode === 'sim') && firstVals.length) {
      kids.push(s('polyline.trace-a', { points: poly(firstVals) }, svgTitle('Trace A (blind)')));
    }
    if ((mode === 'both' || mode === 'real') && secondVals.length) {
      kids.push(s('polyline.trace-b', { points: poly(secondVals) }, svgTitle('Trace B (blind)')));
    }
  } else {
    if ((mode === 'both' || mode === 'real') && meas.length) {
      kids.push(s('polyline.trace-real', { points: poly(meas) }, svgTitle('Physical measurement')));
    }
    if ((mode === 'both' || mode === 'sim') && sim.length) {
      kids.push(s('polyline.trace-sim', { points: poly(sim) }, svgTitle('FrankenSim simulation')));
    }
  }

  return s('svg.chart', { viewBox: `0 0 ${W} ${H}`, role: 'img', 'aria-label': `Synchronized comparison trace for ${comp.title || comp.id}` }, kids);
}

/** Signed difference plot (simulation minus physical measurement) in raw SI units. */
export function signedDiffChart(comp) {
  const ts = comp.timestamps_s || [];
  const sim = comp.simulated || [];
  const meas = comp.measured || [];
  const n = Math.min(ts.length, sim.length, meas.length);
  if (!n) return null;

  const pairs = [];
  let sq = 0;
  let maxAbs = 0;
  for (let i = 0; i < n; i++) {
    if (!Number.isFinite(ts[i]) || !Number.isFinite(sim[i]) || !Number.isFinite(meas[i])) continue;
    const d = sim[i] - meas[i];
    pairs.push([ts[i], d]);
    sq += d * d;
    if (Math.abs(d) > maxAbs) maxAbs = Math.abs(d);
  }
  if (!pairs.length) return null;
  const rmse = Math.sqrt(sq / pairs.length);
  const span = Math.max(maxAbs * 1.15, 1e-6);

  const W = 860;
  const H = 165;
  const L = 66;
  const R = 18;
  const T = 18;
  const B = 28;
  const t0 = pairs[0][0];
  const t1 = Math.max(pairs[pairs.length - 1][0], t0 + 1e-6);
  const x = (t) => L + ((W - L - R) * (t - t0)) / (t1 - t0);
  const y = (v) => T + (H - T - B) * (0.5 - v / (2 * span));
  const y0 = y(0);

  const kids = [
    s('line.zero-line', { x1: L, x2: W - R, y1: y0, y2: y0 }),
    s('text.axis', { x: L - 8, y: y(span) + 4, 'text-anchor': 'end' }, `+${fmt.num(span, 2)}`),
    s('text.axis', { x: L - 8, y: y0 + 4, 'text-anchor': 'end' }, '0'),
    s('text.axis', { x: L - 8, y: y(-span) + 4, 'text-anchor': 'end' }, `-${fmt.num(span, 2)}`),
    s(
      'text.axis',
      { x: L + 4, y: T + 8 },
      `Signed difference (sim − measured) [${comp.unit || 'SI'}] · RMSE ${fmt.num(rmse, 3)} · Max |Δ| ${fmt.num(maxAbs, 3)}`
    ),
  ];

  const pts = pairs.map(([t, d]) => `${x(t).toFixed(1)},${y(d).toFixed(1)}`).join(' ');
  const polyArea = `${x(pairs[0][0]).toFixed(1)},${y0.toFixed(1)} ${pts} ${x(pairs[pairs.length - 1][0]).toFixed(1)},${y0.toFixed(1)}`;
  const meanDiff = pairs.reduce((a, [, d]) => a + d, 0) / pairs.length;
  kids.push(
    s(meanDiff >= 0 ? 'polygon.trace-diff-pos' : 'polygon.trace-diff-neg', { points: polyArea }),
    s('polyline', {
      points: pts,
      fill: 'none',
      stroke: meanDiff >= 0 ? 'var(--out)' : 'var(--real)',
      'stroke-width': 1.8,
    })
  );

  for (let i = 0; i <= 5; i++) {
    const t = t0 + ((t1 - t0) * i) / 5;
    kids.push(s('text.axis', { x: x(t), y: H - B + 15, 'text-anchor': 'middle' }, `${fmt.num(t, 0)} s`));
  }

  return s('svg.chart', { viewBox: `0 0 ${W} ${H}`, role: 'img', 'aria-label': 'Signed difference plot' }, kids);
}

/** Longitudinal commit progression SVG chart (strict & loose inside fractions across receipts). */
export function historyChart(historyGroups) {
  const flat = [];
  for (const g of historyGroups || []) {
    for (const e of g.entries || []) {
      const denom = e.loose_total || e.strict_total || 0;
      const strictFrac = e.strict_total ? e.strict_inside / e.strict_total : null;
      const looseFrac = e.loose_total ? e.loose_inside / e.loose_total : strictFrac;
      if (denom > 0) {
        flat.push({
          scenario_id: g.scenario_id,
          seq: e.seq,
          sha: (e.render_git_sha || '').slice(0, 8) || `#${e.seq}`,
          strictFrac,
          looseFrac,
          refused: (e.refusal_codes || []).length > 0,
        });
      }
    }
  }
  if (!flat.length) return null;

  const W = 860;
  const H = 190;
  const L = 48;
  const R = 24;
  const T = 18;
  const B = 34;
  const x = (i) => (flat.length === 1 ? (L + W - R) / 2 : L + ((W - L - R) * i) / (flat.length - 1));
  const y = (v) => T + (H - T - B) * (1 - v);

  const kids = [];
  for (const tick of [0, 0.25, 0.5, 0.75, 1]) {
    kids.push(
      s('line.grid', { x1: L, x2: W - R, y1: y(tick), y2: y(tick) }),
      s('text.axis', { x: L - 6, y: y(tick) + 4, 'text-anchor': 'end' }, `${Math.round(tick * 100)}%`)
    );
  }

  const loosePts = flat.map((p, i) => `${x(i).toFixed(1)},${y(p.looseFrac ?? 0).toFixed(1)}`).join(' ');
  const strictPts = flat
    .map((p, i) => (p.strictFrac !== null ? `${x(i).toFixed(1)},${y(p.strictFrac).toFixed(1)}` : null))
    .filter(Boolean)
    .join(' ');

  if (flat.length > 1) {
    kids.push(s('polyline', { points: loosePts, fill: 'none', stroke: 'var(--real)', 'stroke-width': 2 }));
    if (strictPts) {
      kids.push(
        s('polyline', {
          points: strictPts,
          fill: 'none',
          stroke: 'var(--sim)',
          'stroke-width': 2.2,
          'stroke-dasharray': '5 3',
        })
      );
    }
  }
  flat.forEach((p, i) => {
    const cx = x(i);
    kids.push(
      s(
        'circle',
        { cx, cy: y(p.looseFrac ?? 0), r: 4, fill: p.refused ? 'var(--refusal)' : 'var(--real)' },
        svgTitle(`${p.scenario_id} @ ${p.sha}: loose ${fmt.pct(p.looseFrac)}, strict ${fmt.pct(p.strictFrac)}`)
      )
    );
    if (p.strictFrac !== null) {
      kids.push(
        s(
          'circle',
          { cx, cy: y(p.strictFrac), r: 3.5, fill: p.refused ? 'var(--refusal)' : 'var(--sim)' },
          svgTitle(`${p.scenario_id} @ ${p.sha}: strict ${fmt.pct(p.strictFrac)}`)
        )
      );
    }
    const stride = Math.max(1, Math.ceil(flat.length / 8));
    if (i % stride === 0 || i === flat.length - 1) {
      kids.push(s('text.axis', { x: cx, y: H - B + 16, 'text-anchor': 'middle' }, p.sha));
    }
  });

  return s('svg.chart', { viewBox: `0 0 ${W} ${H}`, role: 'img', 'aria-label': 'Longitudinal grading progression' }, kids);
}

const baselineNames = ['static_nameplate', 'lumped_const_h', 'fldt_stub_v0'];

export function hasBaselineComparison(baselines) {
  const candidate = baselines?.static_nameplate;
  const error = (v) => Number.isFinite(v) && v >= 0;
  return baselineNames.every((name) => {
    const r = baselines?.[name];
    return typeof r?.beaten === 'boolean' &&
      error(r.null_primary_error) && error(r.null_composite_error) &&
      error(r.candidate_primary_error) && error(r.candidate_composite_error) &&
      r.candidate_primary_error === candidate.candidate_primary_error &&
      r.candidate_composite_error === candidate.candidate_composite_error;
  });
}

/** Three-null normalized composite error comparison bars (lower is better). */
export function nullMarginBars(nullBaselines) {
  if (!hasBaselineComparison(nullBaselines)) return null;
  const rows = baselineNames.map((name) => [name.replaceAll('_', '-'), nullBaselines[name]]);
  const candComp = nullBaselines.static_nameplate.candidate_composite_error;
  const maxErr = Math.max(candComp, ...rows.map(([, r]) => r.null_composite_error)) || 1;
  // Put the labels above the bars so a phone can show them at reading size.
  const W = 300;
  const pad = 9;
  const rowH = 38;
  const H = pad + rowH * (rows.length + 1);
  const barW = (v) => (v / maxErr) * (W - 2 * pad);

  const kids = [];
  const items = [['FrankenSim', candComp, true, 'var(--sim)'], ...rows.map(([name, r]) => [name, r.null_composite_error, r.beaten, r.beaten ? 'var(--gray)' : 'var(--refusal)'])];
  const descriptions = [];
  items.forEach(([label, val, ok, fill], idx) => {
    const y0 = pad + idx * rowH;
    const value = `${fmt.num(val, 2)}×${idx > 0 ? (ok ? ' (beaten)' : ' (NOT beaten)') : ''}`;
    descriptions.push(`${label} ${value}`);
    kids.push(
      s('text.axis', { x: pad, y: y0 + 11 }, label),
      s('rect', { x: pad, y: y0 + 17, width: barW(val), height: 9, rx: 2, fill }),
      s('text.axis', { x: W - pad, y: y0 + 11, 'text-anchor': 'end' }, value)
    );
  });

  return s('svg.chart.baselines', { viewBox: `0 0 ${W} ${H}`, role: 'img', 'aria-label': 'Normalized composite error, ' + descriptions.join(', ') }, kids);
}
