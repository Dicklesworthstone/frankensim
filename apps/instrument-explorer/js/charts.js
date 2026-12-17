// SVG charts drawn from the built data. Colours come from CSS classes so light and dark themes both work.
import { s, h, fmt, stack } from './app.js';

export const SECTION_COLORS = {
  Reeds: '#4c6ef5',
  'Flutes and pipes': '#15aabf',
  Brass: '#f59f00',
  'Bowed strings': '#e64980',
  'Plucked strings': '#be4bdb',
  Keyboard: '#7950f2',
  Mallets: '#12b886',
  Drums: '#fd7e14',
  Voice: '#82c91e',
  'Several families': '#868e96',
  'Shared physics and tools': '#adb5bd',
};

const title = text => s('title', null, text);

/**
 * One measure against its ruler: the shaded band is the spread between real recordings (0 to the largest real-vs-real
 * distance), grey ticks are the individual real-vs-real distances, the dashed line the same-note (strict) maximum, and the
 * dot our render's distance from the recording.
 */
export function rulerBar(m) {
  const W = 240;
  const H = 22;
  const values = [m.gap, m.ruler_max, m.ruler_strict_max, ...m.ruler.map(r => r.value)].filter(v => Number.isFinite(v));
  const max = Math.max(...values.map(Math.abs), 1e-9) * 1.08;
  const x = v => 6 + ((W - 12) * Math.abs(v)) / max;
  const kids = [s('line.track', { x1: 6, x2: W - 6, y1: H / 2, y2: H / 2 })];
  if (Number.isFinite(m.ruler_max)) {
    kids.push(s('rect.spread', { x: 6, y: 4, width: x(m.ruler_max) - 6, height: H - 8, rx: 2 },
      title(`real spread: up to ${fmt.num(m.ruler_max, 3)} ${m.unit}`)));
  }
  for (const r of m.ruler) {
    kids.push(s('line.rtick', { x1: x(r.value), x2: x(r.value), y1: 5, y2: H - 5 }, title(`${r.label}: ${fmt.num(r.value, 3)}`)));
  }
  if (Number.isFinite(m.ruler_strict_max) && m.ruler_strict_max !== m.ruler_max) {
    kids.push(s('line.strict', { x1: x(m.ruler_strict_max), x2: x(m.ruler_strict_max), y1: 2, y2: H - 2 },
      title(`same note only: up to ${fmt.num(m.ruler_strict_max, 3)}`)));
  }
  if (Number.isFinite(m.gap)) {
    kids.push(s(`circle.gap.${m.inside ? 'in' : m.inside === false ? 'out' : 'na'}`, { cx: x(m.gap), cy: H / 2, r: 5 },
      title(`simulation: ${fmt.num(m.gap, 3)} ${m.unit}`)));
  }
  return s('svg.ruler', { viewBox: `0 0 ${W} ${H}`, width: W, height: H }, kids);
}

function niceMax(v) {
  if (v <= 0) return 1;
  const p = 10 ** Math.floor(Math.log10(v));
  return [1, 2, 2.5, 5, 10].map(k => k * p).find(k => k >= v);
}

/** Stacked daily bars. rows: [{label, by: {key: n}}]; keys in stacking order. */
export function stackedBars(rows, keys, colors, { height = 220, yLabel = '' } = {}) {
  const W = 900;
  const H = height;
  const L = 40;
  const B = 34;
  const T = 10;
  const totals = rows.map(r => keys.reduce((a, k) => a + (r.by[k] || 0), 0));
  const ymax = niceMax(Math.max(...totals, 1));
  const bw = (W - L - 10) / Math.max(rows.length, 1);
  const y = v => T + (H - T - B) * (1 - v / ymax);
  const kids = [];
  // counts: whole-number ticks (a 25 top gives 0, 5 … 25, not 6.25 and 18.75)
  const p = 10 ** Math.floor(Math.log10(ymax / 4));
  const step = [1, 2, 2.5, 5, 10].map(k => k * p).find(st => Number.isInteger(st) && ymax / st <= 5) || Math.max(1, ymax / 4);
  for (let v = 0; v <= ymax + 1e-9; v += step) {
    kids.push(s('line.grid', { x1: L, x2: W - 10, y1: y(v), y2: y(v) }), s('text.axis', { x: L - 6, y: y(v) + 4, 'text-anchor': 'end' }, String(v)));
  }
  rows.forEach((r, i) => {
    let acc = 0;
    const x0 = L + i * bw + bw * 0.12;
    for (const k of keys) {
      const n = r.by[k] || 0;
      if (!n) continue;
      kids.push(s('rect', { x: x0, y: y(acc + n), width: bw * 0.76, height: y(acc) - y(acc + n), fill: colors[k] || '#999' },
        title(`${r.label}: ${n} ${k}`)));
      acc += n;
    }
    const every = Math.ceil(rows.length / 12);
    if (i % every === 0) kids.push(s('text.axis', { x: x0 + bw * 0.38, y: H - B + 16, 'text-anchor': 'middle' }, fmt.date(r.label)));
  });
  if (yLabel) kids.push(s('text.axis', { x: L + 4, y: T + 4 }, yLabel));
  return s('svg.chart', { viewBox: `0 0 ${W} ${H}`, preserveAspectRatio: 'xMidYMid meet' }, kids);
}

export function legend(keys, colors) {
  return h('div.legend', null, keys.map(k => h('span', null, h('i', { style: { background: colors[k] } }), k)));
}

/**
 * Inside fraction over grading snapshots, one line per note. series: [{name, points: [{t: Date, y, label}], muted?, color?}];
 * a muted series is a thin grey line with no end label (its points keep their titles), for when there are too many to colour.
 */
export function historyChart(series, { height = 200 } = {}) {
  // a phone draws it narrower, so its text is not scaled down to unreadable; tall enough for every end label 12 apart
  const W = (window.innerWidth || 1200) < 760 ? 420 : 900;
  const H = Math.max(height, series.filter(x => !x.muted).length * 12 + 16);
  const L = 44;
  const B = 30;
  const T = 10;
  const R = 110;
  const all = series.flatMap(x => x.points);
  if (!all.length) return null;
  let t0 = Math.min(...all.map(p => p.t));
  let t1 = Math.max(...all.map(p => p.t));
  if (t1 - t0 < 3.6e6) {
    t0 -= 3.6e6;
    t1 += 3.6e6;
  }
  const x = t => L + ((W - L - R) * (t - t0)) / (t1 - t0);
  const y = v => T + (H - T - B) * (1 - v);
  const kids = [];
  for (const v of [0, 0.25, 0.5, 0.75, 1]) {
    kids.push(s('line.grid', { x1: L, x2: W - R, y1: y(v), y2: y(v) }), s('text.axis', { x: L - 6, y: y(v) + 4, 'text-anchor': 'end' }, `${v * 100}%`));
  }
  const days = Math.ceil((t1 - t0) / 864e5);
  // a date label needs about 48 units, so a long span labels every few days
  const every = Math.max(1, Math.ceil((days * 48) / (W - L - R)));
  for (let d = 0; d <= days; d += every) {
    // local midnights: fmt.date labels in local time, as the grading times in the cards are
    const t = new Date(t0);
    t.setHours(0, 0, 0, 0);
    t.setDate(t.getDate() + d);
    if (t < t0 || t > t1) continue;
    kids.push(s('line.grid.v', { x1: x(t), x2: x(t), y1: T, y2: H - B }), s('text.axis', { x: x(t), y: H - B + 16, 'text-anchor': 'middle' }, fmt.date(t.toISOString())));
  }
  const palette = ['#4c6ef5', '#e64980', '#12b886', '#f59f00', '#7950f2', '#15aabf', '#fd7e14', '#82c91e', '#be4bdb', '#868e96'];
  const ends = [];
  let k = 0;
  // muted series first, so the coloured lines draw over them
  for (const ser of [...series.filter(x => x.muted), ...series.filter(x => !x.muted)]) {
    const pts = ser.points.slice().sort((a, b) => a.t - b.t);
    // a step: a grading's score holds until the next grading replaces it, so nothing slopes between them
    const line = pts.map((p, i) => (i ? `${x(p.t)},${y(pts[i - 1].y)} ` : '') + `${x(p.t)},${y(p.y)}`).join(' ');
    if (ser.muted) {
      if (pts.length > 1) kids.push(s('polyline.faint', { points: line }));
      for (const p of pts) kids.push(s('circle.faint', { cx: x(p.t), cy: y(p.y), r: 2.5 }, title(`${ser.name} ${p.label}`)));
      continue;
    }
    // as a style, so a CSS variable works as well as a hex colour
    const c = ser.color || palette[k++ % palette.length];
    if (pts.length > 1) kids.push(s('polyline', { points: line, fill: 'none', 'stroke-width': 2, style: `stroke: ${c}` }));
    for (const p of pts) kids.push(s('circle', { cx: x(p.t), cy: y(p.y), r: 3.5, style: `fill: ${c}` }, title(`${ser.name} ${p.label}`)));
    ends.push({ name: ser.name, c, y: y(pts[pts.length - 1].y) + 4 });
  }
  // End labels in their line's colour (as a style: the .axis rule would override a fill attribute), pushed at least
  // 12 px apart so lines that finish at the same value stay readable.
  ends.sort((a, b) => a.y - b.y);
  for (let i = 1; i < ends.length; i++) ends[i].y = Math.max(ends[i].y, ends[i - 1].y + 12);
  const over = ends.length ? ends[ends.length - 1].y - (H - 4) : 0;
  for (const e of ends) kids.push(s('text.axis', { x: W - R + 8, y: over > 0 ? e.y - over : e.y, style: `fill: ${e.c}` }, e.name));
  return s('svg.chart', { viewBox: `0 0 ${W} ${H}` }, kids);
}

/** Each run's identified body modes against the pre-registered bands. */
export function bodyModes(e) {
  const runs = e.runs;
  const W = 900;
  const L = 150;
  const R = 20;
  const T = 30;
  const rowH = 18;
  const H = T + rowH * runs.length + 30;
  const found = runs.flatMap(r => Object.values(r.modes).map(m => m.f_hz)).filter(Number.isFinite);
  const f0 = Math.min(200, 50 * Math.floor(Math.min(...found, 200) / 50 - 0.2));
  const f1 = Math.max(720, 50 * Math.ceil(Math.max(...found, 720) / 50 + 0.2));
  const x = f => L + ((W - L - R) * (f - f0)) / (f1 - f0);
  const kids = [];
  for (const b of e.bands) {
    kids.push(s('rect.band', { x: x(b.lo), y: T - 6, width: x(b.hi) - x(b.lo), height: rowH * runs.length + 6 }, title(`${b.id}: ${b.lo}-${b.hi} Hz`)));
    kids.push(s('text.bandlabel', { x: (x(b.lo) + x(b.hi)) / 2, y: T - 12, 'text-anchor': 'middle' }, b.id.toUpperCase()));
  }
  for (let f = f0 + 50; f < f1; f += 50) {
    kids.push(s('line.grid.v', { x1: x(f), x2: x(f), y1: T - 4, y2: T + rowH * runs.length }), s('text.axis', { x: x(f), y: H - 10, 'text-anchor': 'middle' }, `${f}`));
  }
  kids.push(s('text.axis', { x: W - R, y: H - 10, 'text-anchor': 'end' }, 'Hz'));
  const shapes = { a0: 'circle', cbr: 'rect', 'b1-': 'diamond', 'b1+': 'triangle' };
  runs.forEach((run, i) => {
    const cy = T + rowH * i + rowH / 2;
    const superseded = run.run.startsWith('cracked');
    kids.push(s(`text.axis${superseded ? '.dim' : ''}`, { x: L - 8, y: cy + 4, 'text-anchor': 'end' }, run.run));
    kids.push(s('line.grid', { x1: L, x2: W - R, y1: cy, y2: cy }));
    for (const [id, m] of Object.entries(run.modes)) {
      if (!Number.isFinite(m.f_hz)) continue;
      const band = e.bands.find(b => b.id === id);
      const hit = band && m.f_hz >= band.lo && m.f_hz <= band.hi;
      const cls = `mode.${hit ? 'hit' : 'miss'}${superseded ? '.dim' : ''}`;
      const cx = x(Math.min(Math.max(m.f_hz, f0), f1));
      const tip = title(`${run.run} ${id.toUpperCase()}: ${m.f_hz} Hz, ${m.outcome}. ${m.note}`);
      const shape = shapes[id] || 'circle';
      if (shape === 'circle') kids.push(s(`circle.${cls}`, { cx, cy, r: 5 }, tip));
      else if (shape === 'rect') kids.push(s(`rect.${cls}`, { x: cx - 4.5, y: cy - 4.5, width: 9, height: 9 }, tip));
      else if (shape === 'diamond') kids.push(s(`path.${cls}`, { d: `M${cx},${cy - 6}L${cx + 6},${cy}L${cx},${cy + 6}L${cx - 6},${cy}Z` }, tip));
      else kids.push(s(`path.${cls}`, { d: `M${cx},${cy - 6}L${cx + 6},${cy + 5}L${cx - 6},${cy + 5}Z` }, tip));
    }
  });
  return s('svg.chart', { viewBox: `0 0 ${W} ${H}` }, kids);
}

const REGIME = { playable: 'playable', raucous: 'raucous', 'surface-or-dead': 'surface sound or dead', null: 'not classified' };

/** All strips share the same sampled forces. The machine fit is independent of the detector. */
function monochord(series) {
  const forces = series[0].points.map(p => p.force_n);
  const last = forces.length - 1;
  const x = f => 8 + 768 * Math.log(f / forces[0]) / Math.log(forces[last] / forces[0]);
  const force = f => Number(f.toPrecision(4)) + ' N';
  const slider = h('input', { type: 'range', min: 0, max: last, step: 1, value: Math.floor(last / 2),
    'aria-label': 'Bow force in newtons' });
  const value = h('b.sim');
  const updates = [];
  const detail = [];
  function select(i) {
    slider.value = i;
    value.textContent = force(forces[i]);
    slider.setAttribute('aria-valuetext', value.textContent);
    for (const update of updates) update(i);
  }
  slider.addEventListener('input', () => select(slider.valueAsNumber));
  // Let a tap anywhere on a strip select the nearest sampled force, even on a phone.
  function pick(event) {
    const box = event.currentTarget.getBoundingClientRect();
    const pos = (event.clientX - box.left) * 784 / box.width;
    select(forces.reduce((best, f, i) => Math.abs(x(f) - pos) < Math.abs(x(forces[best]) - pos) ? i : best, 0));
  }
  const state = p => p.slip_match ? 'playable + slip match' : REGIME[p.cls] || p.cls;
  const strips = series.map(({ label, beta, points, low, high, low_se, high_se }) => {
    const hits = points.filter(p => p.slip_match);
    const fit = (limit, error) => `${force(limit)} ± ${force(error)}`;
    const name = `${label}, β ${beta}`;
    detail.push(h('tr', null, h('th', { scope: 'row' }, name),
      h('td.num', null, fit(low, low_se)), h('td.num', null, fit(high, high_se)),
      h('td.num', null, hits.length ? force(hits[0].force_n) : '–'),
      h('td.num', null, hits.length ? force(hits.at(-1).force_n) : '–'), h('td.num', null, `${hits.length}/${points.length}`)));
    const cursor = s('rect', { width: 14, height: 22, y: 1, rx: 3, fill: 'none', stroke: 'var(--ink)', 'stroke-width': 2 });
    const verdict = h('b');
    const metrics = h('span.small.muted');
    updates.push(i => {
      const p = points[i];
      cursor.setAttribute('x', x(p.force_n) - 7);
      verdict.textContent = state(p);
      metrics.textContent = `Slip ${fmt.pct(p.slip, 1)} · peak ${fmt.num(p.peak_hz, 1)} Hz`;
    });
    const fitBand = s('g', { fill: 'var(--real)' },
      title(`Machine fit from ${fit(low, low_se)} to ${fit(high, high_se)}`),
      s('rect', { x: x(low), y: 31, width: x(high) - x(low), height: 2 }),
      [[low, low_se], [high, high_se]].map(([f, se]) => [
        s('rect', { x: x(f - se), y: 27, width: x(f + se) - x(f - se), height: 10, opacity: 0.35 }),
        s('rect', { x: x(f) - 1, y: 26, width: 2, height: 12 })]));
    return h('div.bowstrip', null, h('div', null, h('b', null, label), h('span.small.muted', null, `β ${beta}`)),
      s('svg', { viewBox: '0 0 784 40', preserveAspectRatio: 'none', 'aria-label': name, onclick: pick },
        fitBand, cursor, points.map(p => s(`rect.regime.r-${p.slip_match ? 'match' : p.cls}`,
          { x: x(p.force_n) - 5, y: 5, width: 10, height: 14, rx: 3 },
          title(`${force(p.force_n)}, ${state(p)}, slip ${fmt.pct(p.slip, 1)}, peak ${fmt.num(p.peak_hz, 1)} Hz`)))),
      h('div', null, verdict, metrics));
  });
  select(slider.valueAsNumber);
  return h('div.bowmachine', null,
    h('p.small', null, `Tap a strip or move the slider to compare ${forces.length} tested forces at ${series[0].points[0].speed} m/s. β is the bow’s distance from the bridge as a fraction of string length.`),
    h('div.bowstrip.control', null, h('div', null, 'Bow force ', value), slider, h('span.small.muted', null, `${force(forces[0])} to ${force(forces[last])} · log scale`)),
    h('div.legend', null, ['match', 'playable', 'raucous', 'surface-or-dead'].map(c =>
      h('span', null, h(`i.regime.r-${c}`), c === 'match' ? 'playable + slip match' : REGIME[c])),
    h('span', null, h('i.fitkey'), 'machine fit ± 1 standard error')),
    strips,
    h('p.small', null, 'A slip match requires playable motion and a slip fraction within 25% of β. The machine study used a different detector. Its fitted limits are shown for comparison only. ',
      h('a', { href: 'https://doi.org/10.3813/AAA.918070' }, 'Schoonderwaldt et al. (2008), Table VII')),
    h('details', null, h('summary', null, 'Compare force limits'),
      h('p.small.muted', null, 'The first and last matching forces can have misses between them. Each ± value is one standard error of a fitted limit.'),
      h('div.tablewrap', null, stack(h('table.metrics', null,
        h('thead', null, h('tr', null, ['String and position', 'Machine minimum', 'Machine maximum', 'First match', 'Last match', 'Matches'].map(t => h('th', { scope: 'col' }, t)))),
        h('tbody', null, detail))))));
}

/** Taillard's static M30 traces. Each grid cell is a figure vertex or an explicit gap. */
export function reedFlow(e) {
  const colors = ['var(--real)', 'var(--sim)', 'var(--listen)', 'var(--out)'];
  const position = h('select', { 'aria-label': 'Lip support position', onchange: draw },
    e.curves.map((group, i) => h('option', { value: i }, group.psi_mm.toFixed(3) + ' mm')));
  const slider = h('input', { type: 'range', min: 0, max: 14, step: 0.2, value: 3,
    'aria-label': 'Pressure drop in kPa', oninput: read });
  const pressure = h('strong');
  const plot = s('svg.chart', { viewBox: '0 0 600 282', role: 'img',
    'aria-label': 'Volume flow in cubic centimetres per second against pressure drop in kilopascals' });
  const marks = s('g');
  const cards = h('div.reed-cards', { 'aria-live': 'polite', 'aria-atomic': 'true' });
  const means = h('div.reed-means');
  const x = i => 46 + 536 * i / 70;
  let traces, top;
  const y = flow => 250 - 228 * flow / top;

  function draw() {
    traces = Object.entries(e.curves[position.selectedIndex].flows).map(([id, samples], i) => {
      const peak = Math.max(...samples.filter(Number.isFinite));
      const value = h('b');
      const card = h('div', { style: { borderColor: colors[i] } },
        h('strong', { style: { color: colors[i] } }, id), value,
        h('span.small.muted', null, 'Peak ' + peak.toFixed(2) + ' at ' + (samples.indexOf(peak) / 5).toFixed(1) + ' kPa'));
      return { id, samples, peak, value, card, color: colors[i] };
    });
    cards.replaceChildren(...traces.map(t => t.card));
    // Keep small flows legible at the tightest settings. All four reeds share this axis.
    const peak = Math.max(...traces.map(t => t.peak));
    top = [20, 40, 80, 120, 200, 300, 400, 500, 600].find(limit => limit >= peak) || Math.ceil(peak / 4) * 4;
    plot.replaceChildren();
    for (let i = 0; i <= 4; i++) {
      const v = top * i / 4;
      plot.append(s('line.grid', { x1: x(0), x2: x(70), y1: y(v), y2: y(v) }),
        s('text.axis', { x: 38, y: y(v) + 5, 'text-anchor': 'end' }, v));
    }
    for (let i = 0; i <= 70; i += 10) {
      plot.append(s('text.axis', { x: x(i), y: 274, 'text-anchor': 'middle' }, i / 5));
    }
    for (const t of traces) {
      const d = t.samples.map((v, i, a) => v === null ? '' :
        (i && a[i - 1] !== null ? 'L' : 'M') + x(i) + ' ' + y(v)).join(' ');
      plot.append(s('path', { d, stroke: t.color, 'stroke-width': 2.5, fill: 'none' }, title(t.id)));
      // A lone point between two gaps has no line segment.
      t.samples.forEach((v, i, a) => {
        if (v !== null && a[i - 1] == null && a[i + 1] == null) {
          plot.append(s('circle', { cx: x(i), cy: y(v), r: 2, fill: t.color }));
        }
      });
    }
    plot.append(marks);
    read();
  }

  function read() {
    const i = Math.round(slider.valueAsNumber * 5);
    pressure.textContent = (i / 5).toFixed(1) + ' kPa';
    slider.setAttribute('aria-valuetext', pressure.textContent);
    marks.replaceChildren(s('line', { x1: x(i), x2: x(i), y1: 14, y2: 250, stroke: 'var(--ink)', 'stroke-dasharray': '4 3' }));
    for (const t of traces) {
      const v = t.samples[i];
      t.value.textContent = v === null ? 'No reading' : v.toFixed(2) + ' cm³/s';
      if (v !== null) marks.append(s('circle', { cx: x(i), cy: y(v), r: 5, fill: t.color, stroke: 'var(--bg)' }));
    }
    const group = e.curves[position.selectedIndex].means;
    const reading = (label, v, places, unit) => h('span', null, label + ' ',
      h('b', null, v === null ? 'No reading' : v.toFixed(places) + ' ' + unit));
    means.replaceChildren(
      reading('Channel area', group.area[i], 4, 'mm²'),
      reading('Left tip', group.left[i], 5, 'mm'),
      reading('Right tip', group.right[i], 5, 'mm'));
  }
  plot.addEventListener('click', event => {
    const point = new DOMPoint(event.clientX, event.clientY).matrixTransform(plot.getScreenCTM().inverse());
    slider.valueAsNumber = Math.round((point.x - x(0)) / (x(1) - x(0))) / 5;
    read();
  });
  draw();
  return h('div.reed-flow', null,
    h('div.reed-settings', null, h('label', null, 'Lip support ψ ', position), h('span', null, 'Pressure drop ', pressure), slider),
    h('div.small.muted', null, 'Flow (cm³/s) · vertical scale adjusts to the lip position'), plot,
    h('div.small.muted', null, 'Pressure drop (kPa) · tap the chart or move the slider'), cards,
    h('strong', null, 'Same settings · averages over 40 broken-in reeds'), means,
    h('p.small.muted', null, 'Tip displacement is negative relative to the lay. Below 1 kPa the area is estimated optically.'),
    h('p.small', null, 'Peaks are the largest sampled flows. The five intermediate lip settings are inferred from the figure colours. Plot reading bounds are 0.001 kPa, 0.01 cm³/s, 0.0001 mm² and 0.0001 mm. ',
      h('a', { href: 'https://hal.science/tel-01858244' }, 'Taillard (2018), Figs. 4.12, 8.4 and 8.5')));
}

export function reedTable(e) {
  const force = e.kind === 'reed-force';
  const headers = force ? ['BD4 measurement', 'One reed × 10', '50 reeds'] :
    ['Tenor TL5 reed', 'Equivalent area', 'Reported spread', 'Lip pressure per newton'];
  const rows = force
    ? e.stats.map(t => [t.label, ...t.values.map(([mean, sd]) => mean.toFixed(2) + ' ± ' + sd.toFixed(2))])
    : e.areas.map(t => [t.reed, (t.area_m2 * 1e4).toFixed(2) + ' cm²', '±' + (t.spread * 100).toFixed(1) + '%',
      (0.001 / t.area_m2).toFixed(2) + ' kPa/N']);
  return h('div', null, h('div.tablewrap', null, stack(h('table.metrics', null,
    h('thead', null, h('tr', null, headers.map(t => h('th', { scope: 'col' }, t)))),
    h('tbody', null, rows.map(row => h('tr', null, row.map(t => h('td', null, t)))))))),
  h('p.small', null, force
    ? h('a', { href: 'https://doi.org/10.3397/IN_2024_3261' }, 'Gaillard, Gazengel & Koehl (2024), Tables 1 and 2')
    : h('a', { href: 'https://doi.org/10.1051/aacus/2024082' }, 'Gazengel et al. (2025), §5.2 · CC BY 4.0')));
}

/** Bow-force sweep: one strip per string (or bow position), bow force on a log axis, colour = regime. */
export function bowedSweep(e) {
  if (e.series) return monochord(e.series);
  const rows = e.rows.filter(r => Number.isFinite(r.force_n) && r.force_n > 0);
  if (!rows.length) return h('p.muted', null, 'No bow forces recorded.');
  if (rows.some(r => r.sweep === 'monochord' && !r.card)) {
    return h('p.muted', null, 'Rebuild the Explorer data to distinguish the two E-string models.');
  }
  // Display rounding must never decide which simulations occupy the same strip.
  const groups = new Map();
  for (const row of rows) {
    const key = JSON.stringify([row.card, row.f1_hz, row.beta, row.speed]);
    if (!groups.has(key)) groups.set(key, []);
    groups.get(key).push(row);
  }
  const strips = [...groups.values()].sort((a, b) => a[0].f1_hz - b[0].f1_hz);
  const W = 900;
  const L = 150;
  const R = 20;
  const T = 10;
  const rowH = 22;
  const H = T + rowH * strips.length + 34;
  const fmin = Math.min(...rows.map(r => r.force_n));
  const fmax = Math.max(...rows.map(r => r.force_n));
  const x = f => L + (W - L - R) * (fmax === fmin ? 0.5 : Math.log(f / fmin) / Math.log(fmax / fmin));
  const kids = [];
  for (let p = Math.floor(Math.log10(fmin)); p <= Math.ceil(Math.log10(fmax)); p++) {
    for (const k of [1, 2, 5]) {
      const f = k * 10 ** p;
      if (f < fmin * 0.999 || f > fmax * 1.001) continue;
      kids.push(s('line.grid.v', { x1: x(f), x2: x(f), y1: T, y2: T + rowH * strips.length }), s('text.axis', { x: x(f), y: H - 16, 'text-anchor': 'middle' }, `${f}`));
    }
  }
  kids.push(s('text.axis', { x: W - R, y: H - 2, 'text-anchor': 'end' }, 'bow force [N]'));
  strips.forEach((strip, i) => {
    const cy = T + rowH * i + rowH / 2;
    const first = strip[0];
    kids.push(s('text.axis', { x: L - 8, y: cy + 4, 'text-anchor': 'end' },
      `${fmt.num(first.f1_hz, 0)} Hz, β ${fmt.num(first.beta, 3)}`,
      title(`${first.card || ''} at ${first.speed} m/s, β ${first.beta}`)));
    for (const r of strip) {
      kids.push(s(`circle.regime.r-${r.cls || 'none'}`, { cx: x(r.force_n), cy, r: 5 },
        title(`${fmt.num(r.force_n, 3)} N, ${REGIME[r.cls] || r.cls}; slip fraction ${fmt.num(r.slip, 3)}; spectral peak ${fmt.num(r.peak_hz, 1)} Hz`)));
    }
  });
  return h('div', null, s('svg.chart', { viewBox: `0 0 ${W} ${H}` }, kids),
    h('div.legend', null, ['playable', 'raucous', 'surface-or-dead', 'none'].map(c => h('span', null, h(`i.regime.r-${c}`), REGIME[c === 'none' ? null : c]))));
}

/** Drum decay per octave band: the render (filled; an arrow when it is a lower bound) against the recordings (grey). */
export function bandDecays(e) {
  const W = 900;
  const H = 260;
  const L = 56;
  const B = 40;
  const T = 12;
  const R = 12;
  const bands = e.bands_hz;
  const pieces = e.pieces;
  const allMs = pieces.flatMap(p => [...p.render_decays, ...p.references.flatMap(r => r.decays)].map(d => d.decay_ms)).filter(v => v > 0);
  const lo = 10;
  const hi = niceMax(Math.max(...allMs) * 1.2);
  const y = v => T + ((H - T - B) * (1 - Math.log(Math.max(v, lo) / lo) / Math.log(hi / lo)));
  const groupW = (W - L - R) / bands.length;
  const pieceW = groupW / (pieces.length + 1);
  const kids = [];
  for (const v of [10, 30, 100, 300, 1000, 3000, 10000]) {
    if (v > hi) continue;
    kids.push(s('line.grid', { x1: L, x2: W - R, y1: y(v), y2: y(v) }), s('text.axis', { x: L - 6, y: y(v) + 4, 'text-anchor': 'end' }, v >= 1000 ? `${v / 1000} s` : `${v} ms`));
  }
  const palette = ['#fd7e14', '#e64980', '#4c6ef5', '#12b886', '#7950f2'];
  bands.forEach((fc, bi) => {
    const gx = L + groupW * bi;
    kids.push(s('text.axis', { x: gx + groupW / 2, y: H - B + 16, 'text-anchor': 'middle' }, fc >= 1000 ? `${fc / 1000}k` : String(fc)));
    pieces.forEach((p, pi) => {
      const cx = gx + pieceW * (pi + 1);
      for (const r of p.references) {
        const d = r.decays.find(q => q.fc_hz === fc);
        if (d && d.decay_ms > 0 && d.mark !== 'nm') kids.push(s('circle.refdot', { cx, cy: y(d.decay_ms), r: 2.5 }, title(`${p.piece} recording ${r.id}: ${d.decay_ms} ms`)));
      }
      const d = p.render_decays.find(q => q.fc_hz === fc);
      if (d && d.decay_ms > 0) {
        const c = palette[pi % palette.length];
        const lower = d.mark === '>';
        const cy = y(d.decay_ms);
        kids.push(lower
          ? s('path', { d: `M${cx},${cy - 8}L${cx + 5},${cy}L${cx - 5},${cy}Z`, fill: c }, title(`${p.piece} render: more than ${d.decay_ms} ms (still ringing at the end of the clip)`))
          : s('circle', { cx, cy, r: 4.5, fill: c }, title(`${p.piece} render: ${d.decay_ms} ms`)));
      }
    });
  });
  kids.push(s('text.axis', { x: W - R, y: H - 4, 'text-anchor': 'end' }, 'octave band centre [Hz]'));
  return h('div', null, s('svg.chart', { viewBox: `0 0 ${W} ${H}` }, kids),
    h('div.legend', null, pieces.map((p, i) => h('span', null, h('i', { style: { background: palette[i % palette.length] } }), `${p.piece} (render)`)),
      h('span', null, h('i.refdot'), 'recordings of the same kind of drum')));
}
