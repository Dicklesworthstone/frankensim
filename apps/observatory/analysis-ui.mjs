// Native analysis reports have their own axes. Row order never implies elapsed
// time, excitation frequency, physical mode correspondence or spatial geometry.
import {analysisCSV, matchAnalysisProbes} from './analysis-data.mjs';
import {drawPlot, palette} from './visuals.mjs';
import {RequirementResults} from './requirement-ui.mjs';
const $ = id => document.getElementById(id);
const node = (tag, text, className) => {const e = document.createElement(tag); if (text != null) e.textContent = text; if (className) e.className = className; return e;};
const PAGE = 48;
const exact = value => value == null ? 'No data' : Object.is(value, -0) ? '-0' : String(value);
const groupKey = (probe, index) => /^(si|unknown|unspecified)$/i.test(probe.unit.trim()) ? `probe:${index}` : `unit:${probe.unit}`;
const boundaries = {
  modal: 'The horizontal axis is recorded mode order, not time. Frequencies and damping are shown only where the report supplies them. A mode shape or geometry is not inferred.',
  harmonic: 'This report supplies recorded response magnitudes without excitation frequencies or phase. The horizontal axis is recorded row order; a frequency sweep or phase response is not inferred.',
  transient: 'This report does not supply sample times. The horizontal axis is recorded row order. Duration, sample rate, spectrum and audio are not inferred.',
  stationary: 'These are reported stationary quantities. A time history, frequency sweep or geometry is not inferred.',
};
export class AnalysisWorkspace {
  constructor({notify, onBack, download}) {
    this.notify = notify; this.download = download; this.active = false; this.probeIndex = 0; this.index = 0; this.baselinePage = 0;
    const inspector = node('div'); inspector.id = 'analysis-inspector';
    // Static application markup; report-supplied labels are assigned as text only.
    inspector.innerHTML = `<div class="panel-heading"><span class="eyebrow">01 / ANALYSIS</span><span class="tag">ASSEMBLY DATA</span></div>
      <h2 id="analysis-kind"></h2><p class="small muted">Inspect the quantities actually reported.</p>
      <label for="analysis-unit">Quantity unit</label><select id="analysis-unit"></select>
      <label for="analysis-probe">Recorded probe</label><select id="analysis-probe"></select>
      <dl id="analysis-probe-details"></dl><p id="analysis-source" class="small muted"></p>
      <details class="analysis-notes"><summary>Model boundaries</summary><div id="analysis-notes"></div></details>
      <button id="analysis-back" class="button secondary">← New native experiment</button>`;
    document.querySelector('.inspector').append(inspector);
    const panel = node('section', null, 'panel'); panel.id = 'analysis-workspace'; panel.setAttribute('aria-labelledby', 'analysis-title');
    panel.innerHTML = `<header class="analysis-heading"><div><p class="eyebrow" id="analysis-origin"></p><h2 id="analysis-title"></h2></div>
      <div class="analysis-actions"><button id="analysis-csv" class="small-button">All probes CSV ↗</button><button id="analysis-png" class="small-button">Chart PNG ↗</button></div></header>
      <p id="analysis-boundary" class="analysis-boundary"></p><dl id="analysis-metadata" class="analysis-metadata"></dl><div id="analysis-requirements"></div>
      <section id="analysis-stationary"><h3>Reported quantities</h3><div class="analysis-table-scroll"><table id="analysis-stationary-table"></table></div></section>
      <h3 id="analysis-probe-heading"></h3><p id="analysis-probe-summary" class="small muted"></p>
      <div id="analysis-plot-wrap" class="analysis-plot-wrap"><canvas id="analysis-plot" tabindex="0" aria-label="Reported values by recorded index. Left and right arrow keys inspect source rows."></canvas></div>
      <p id="analysis-empty" class="analysis-empty"></p>
      <div class="analysis-cursor"><label for="analysis-index" id="analysis-index-label">Recorded row</label><input id="analysis-index" type="number" min="1" step="1" value="1"><label class="sr-only" for="analysis-slider">Inspect recorded row</label><input id="analysis-slider" type="range" min="1" max="1" step="1" value="1"></div>
      <p id="analysis-inspected" class="analysis-inspected" role="status"></p><p id="analysis-comparison" class="small muted"></p>
      <section class="analysis-table-section"><div class="analysis-table-heading"><h3 id="analysis-values-heading">Exact source values</h3><div class="analysis-pagination"><button id="analysis-prev" class="small-button" aria-label="Previous source rows">‹</button><span id="analysis-page"></span><button id="analysis-next" class="small-button" aria-label="Next source rows">›</button></div></div>
        <div class="analysis-table-scroll"><table id="analysis-values-table"></table></div></section>
      <section id="analysis-baseline-table-section" class="analysis-table-section"><div class="analysis-table-heading"><h3>Baseline source values</h3><div class="analysis-pagination"><button id="analysis-baseline-prev" class="small-button" aria-label="Previous baseline rows">‹</button><span id="analysis-baseline-page"></span><button id="analysis-baseline-next" class="small-button" aria-label="Next baseline rows">›</button></div></div>
        <p id="analysis-baseline-label" class="small muted"></p><div class="analysis-table-scroll"><table id="analysis-baseline-table"></table></div></section>`;
    document.querySelector('.stage-column').append(panel);
    this.requirements = new RequirementResults({container: $('analysis-requirements'), download, notify, onProbe: name => {
      const matches = this.probes.map((probe, index) => ({probe, index})).filter(p => p.probe.name === name);
      if (matches.length !== 1) return notify('This requirement has no uniquely named probe in the recorded values.', true);
      this.selectProbe(matches[0].index); $('analysis-probe-heading').scrollIntoView({block: 'center'}); $('analysis-probe').focus({preventScroll: true});
    }});
    const link = node('link'); link.rel = 'stylesheet'; link.href = '/analysis.css'; document.head.append(link);
    $('analysis-unit').addEventListener('change', () => this.selectProbe(this.probes.findIndex((p, i) => groupKey(p, i) === $('analysis-unit').value)));
    $('analysis-probe').addEventListener('change', () => this.selectProbe(Number($('analysis-probe').value)));
    $('analysis-index').addEventListener('change', () => this.inspect($('analysis-index').valueAsNumber));
    $('analysis-slider').addEventListener('input', () => this.inspect($('analysis-slider').valueAsNumber));
    $('analysis-prev').addEventListener('click', () => this.inspect(Math.max(1, (Math.floor(this.index / PAGE) - 1) * PAGE + 1)));
    $('analysis-next').addEventListener('click', () => this.inspect(Math.min(this.probe.count, (Math.floor(this.index / PAGE) + 1) * PAGE + 1)));
    for (const [id, delta] of [['analysis-baseline-prev', -1], ['analysis-baseline-next', 1]]) $(id).addEventListener('click', () => {
      this.baselinePage = Math.max(0, this.baselinePage + delta); this.renderTables();
    });
    $('analysis-plot').addEventListener('keydown', e => {
      if (!this.active || !this.probe?.count || !['ArrowLeft', 'ArrowRight'].includes(e.key)) return;
      e.preventDefault(); this.inspect(Math.max(1, Math.min(this.probe.count, this.index + 1 + (e.key === 'ArrowLeft' ? -1 : 1))));
    });
    $('analysis-plot').addEventListener('pointerdown', e => {
      if (!this.plot || !this.probe?.count) return;
      const x = e.clientX - $('analysis-plot').getBoundingClientRect().left;
      const value = this.plot.range[0] + (x - this.plot.start) / this.plot.width * (this.plot.range[1] - this.plot.range[0]);
      this.inspect(Math.max(1, Math.min(this.probe.count, Math.round(value))));
    });
    $('analysis-back').addEventListener('click', onBack);
    $('analysis-csv').hidden = !download; $('analysis-png').hidden = !download;
    $('analysis-csv').addEventListener('click', () => download(this.csv(), 'text/csv', this.filename('csv')));
    $('analysis-png').addEventListener('click', () => this.screenshot(download, this.filename('png')));
    this.resize = new ResizeObserver(() => this.invalidate()); this.resize.observe($('analysis-plot'));
    document.addEventListener('visibilitychange', () => {if (!document.hidden) this.invalidate();});
    this.setVisible(false);
  }
  get probes() {return this.run?.snapshot.analysis.probes ?? [];}
  get probe() {return this.probes[this.probeIndex];}
  get orderLabel() {return this.run?.snapshot.analysis.kind === 'modal' ? 'Mode order' : 'Recorded row';}
  get baselineProbe() {
    const pair = this.matches?.find(p => p.currentIndex === this.probeIndex);
    return pair == null ? null : this.baseline.snapshot.analysis.probes[pair.baselineIndex];
  }
  setVisible(active) {
    this.active = active; document.body.classList.toggle('analysis-mode', active);
    $('analysis-inspector').hidden = !active; $('analysis-workspace').hidden = !active;
  }
  enter(run, baseline) {
    const changed = this.run !== run, baselineChanged = this.baseline !== baseline;
    this.run = run; this.baseline = baseline;
    if (changed) {this.probeIndex = 0; this.index = 0;}
    if (changed || baselineChanged) this.baselinePage = 0;
    this.matches = baseline && baseline !== run && baseline.snapshot.analysis ? matchAnalysisProbes(run.snapshot, baseline.snapshot) : [];
    this.setVisible(true); this.render();
  }
  exit() {this.setVisible(false);}
  reset() {this.probeIndex = 0; this.index = 0; this.baselinePage = 0; if (this.active) this.render();}
  selectProbe(index) {
    if (!Number.isInteger(index) || index < 0 || index >= this.probes.length) return;
    this.probeIndex = index; this.index = 0; this.baselinePage = 0; this.render();
  }
  inspect(row) {
    if (!this.probe?.count) return;
    if (!Number.isSafeInteger(row) || row < 1 || row > this.probe.count) {
      $('analysis-index').value = this.index + 1; this.notify(`Choose a recorded row from 1 to ${this.probe.count}.`, true); return;
    }
    this.index = row - 1; this.renderSelection(); this.renderTables(); this.invalidate();
  }
  render() {
    if (!this.active) return;
    const s = this.run.snapshot, kind = s.analysis.kind, p = this.probe;
    $('analysis-kind').textContent = `${kind[0].toUpperCase() + kind.slice(1)} analysis`;
    $('analysis-origin').textContent = `${this.run.origin.toUpperCase()} · ${s.source.model}`;
    $('analysis-title').textContent = s.title; $('analysis-boundary').textContent = boundaries[kind];
    this.requirements.render(this.run, this.baseline);
    $('analysis-source').textContent = s.source.material;
    $('analysis-notes').replaceChildren(...s.source.notes.map(text => node('p', text)));
    const groups = new Map(); this.probes.forEach((probe, i) => {const key = groupKey(probe, i); if (!groups.has(key)) groups.set(key, key.startsWith('probe:') ? `${probe.unit} · ${probe.name}` : probe.unit);});
    const unit = $('analysis-unit'), select = $('analysis-probe'); unit.replaceChildren(); select.replaceChildren();
    for (const [value, label] of groups) {const o = node('option', label); o.value = value; unit.append(o);}
    const selectedGroup = p ? groupKey(p, this.probeIndex) : ''; unit.value = selectedGroup;
    this.probes.forEach((probe, i) => {if (groupKey(probe, i) === selectedGroup) {const o = node('option', probe.name); o.value = i; select.append(o);}});
    if (!p) {unit.append(node('option', 'No quantities reported')); select.append(node('option', 'No probes reported'));}
    if (p) select.value = this.probeIndex; unit.disabled = !p; select.disabled = !p;
    const details = $('analysis-probe-details'); details.replaceChildren();
    for (const [key, value] of [['Probe kind', p?.kind ?? 'No data'], ['Unit as reported', p?.unit ?? 'No data'], ['Recorded values', p ? String(p.count) : 'No data'], ['Final value', p?.count ? exact(p.final) : 'No data'], ['Algebraic maximum', p?.count ? exact(p.peak) : 'No data']]) details.append(node('dt', key), node('dd', value));
    const metadata = $('analysis-metadata'); metadata.replaceChildren();
    for (const [key, value] of [['Probes', String(this.probes.length)], ['Run', s.metadata?.run], ['Plan hash', s.metadata?.plan_hash], ['Stages completed', s.metadata?.stages_completed]]) if (value != null) metadata.append(node('dt', key), node('dd', String(value)));
    $('analysis-probe-heading').textContent = p ? `${p.name} · ${p.unit}` : 'No recorded probes';
    $('analysis-probe-summary').textContent = p ? `${p.count} original values. The selected probe is plotted independently; choose a unit to browse related quantities.` : 'The full report remains available for export.';
    $('analysis-csv').disabled = !this.probes.length; $('analysis-png').disabled = !p || p.count < 2;
    this.renderStationary(); this.renderSelection(); this.renderTables(); this.invalidate();
  }
  renderSelection() {
    const p = this.probe, count = p?.count ?? 0; this.index = Math.max(0, Math.min(this.index, count - 1));
    for (const id of ['analysis-index', 'analysis-slider']) {$(id).max = Math.max(1, count); $(id).value = this.index + 1; $(id).disabled = !count;}
    $('analysis-index-label').textContent = this.orderLabel;
    $('analysis-slider').setAttribute('aria-label', `Inspect ${this.orderLabel.toLowerCase()}`);
    $('analysis-inspected').textContent = count ? `${this.orderLabel} ${this.index + 1}: ${exact(p.values[this.index])} ${p.unit}` : 'No data reported for this selection.';
    const baseline = this.baselineProbe;
    $('analysis-comparison').textContent = baseline ? `${count > 1 && baseline.count > 1 ? 'Dashed' : 'Matched'} baseline: ${this.baseline.snapshot.title} · ${baseline.name} · ${baseline.unit}. Each result keeps its own recorded row order. This is an index comparison; time, frequency and physical modes are not aligned.`
      : this.baseline && this.baseline !== this.run ? 'The pinned result has no unique probe with the same analysis, name, kind and declared unit.' : 'Pin another result to compare an exactly matched probe. Unknown units are never matched.';
  }
  modalColumns() {
    if (this.run.snapshot.analysis.kind !== 'modal') return null;
    const columns = [['modal.frequency_hz', 'Hz'], ['modal.natural_rad_s', 'rad/s'], ['modal.damping_ratio', '1']].map(([name, unit]) => {
      const found = this.probes.filter(p => p.name === name && p.unit === unit && p.kind === 'modal-spectrum'); return found.length === 1 ? found[0] : null;
    });
    return columns.every(p => p && p.count > 0 && p.count === columns[0]?.count) && columns.includes(this.probe) ? columns : null;
  }
  table(table, headers, rows, selected = -1) {
    const head = node('thead'), header = node('tr'), body = node('tbody');
    for (const label of headers) {const th = node('th', label); th.scope = 'col'; header.append(th);} head.append(header);
    for (const [index, cells] of rows.entries()) {const tr = node('tr'); if (index === selected) tr.className = 'selected'; for (const value of cells) tr.append(node('td', value)); body.append(tr);}
    table.replaceChildren(head, body);
  }
  renderTables() {
    const p = this.probe, count = p?.count ?? 0, start = Math.floor(this.index / PAGE) * PAGE, end = Math.min(count, start + PAGE), columns = this.modalColumns();
    const rows = []; for (let i = start; i < end; i++) rows.push([String(i + 1), ...(columns ?? [p]).map(probe => exact(probe.values[i]))]);
    $('analysis-values-heading').textContent = columns ? 'Recorded modal frequencies and damping' : 'Exact source values';
    this.table($('analysis-values-table'), [this.orderLabel, ...(columns ?? (p ? [p] : [])).map(probe => `${probe.name} (${probe.unit})`)], rows, this.index - start);
    $('analysis-page').textContent = count ? `${start + 1}–${end} of ${count}` : 'No data';
    $('analysis-prev').disabled = !count || start === 0; $('analysis-next').disabled = end >= count;
    const baseline = this.baselineProbe; $('analysis-baseline-table-section').hidden = !baseline;
    if (!baseline) return;
    this.baselinePage = Math.min(this.baselinePage, Math.max(0, Math.ceil(baseline.count / PAGE) - 1));
    const baseStart = this.baselinePage * PAGE, baseEnd = Math.min(baseline.count, baseStart + PAGE), baseRows = [];
    for (let i = baseStart; i < baseEnd; i++) baseRows.push([String(i + 1), exact(baseline.values[i])]);
    $('analysis-baseline-label').textContent = `${this.baseline.snapshot.title} · ${baseline.name}. This table pages through the baseline independently; rows are not asserted to correspond to the current result.`;
    this.table($('analysis-baseline-table'), [`Baseline ${this.orderLabel.toLowerCase()}`, `${baseline.name} (${baseline.unit})`], baseRows);
    $('analysis-baseline-page').textContent = baseline.count ? `${baseStart + 1}–${baseEnd} of ${baseline.count}` : 'No data';
    $('analysis-baseline-prev').disabled = baseStart === 0; $('analysis-baseline-next').disabled = baseEnd >= baseline.count;
  }
  renderStationary() {
    const stationary = this.run.snapshot.analysis.kind === 'stationary'; $('analysis-stationary').hidden = !stationary;
    if (!stationary) return;
    this.table($('analysis-stationary-table'), ['Probe', 'Kind', 'Unit as reported', 'Reported value'], this.probes.map(p => [p.name, p.kind, p.unit, p.count === 1 ? exact(p.values[0]) : p.count ? `${p.count} values — select probe to inspect` : 'No data']));
  }
  invalidate() {
    if (!this.active || document.hidden) return;
    const p = this.probe, count = p?.count ?? 0, baseline = this.baselineProbe, colors = palette();
    $('analysis-plot-wrap').hidden = count < 2; $('analysis-empty').hidden = count >= 2;
    $('analysis-empty').textContent = count === 1 ? 'One reported value. A progression curve is not inferred.' : 'No recorded values to plot.';
    if (count < 2) {this.plot = null; return;}
    const x = Array.from({length: count}, (_, i) => i + 1), lines = [{x, y: p.values, color: colors[0]}];
    if (baseline?.count > 1) lines.push({x: Array.from({length: baseline.count}, (_, i) => i + 1), y: baseline.values, color: colors[2], dashed: true});
    this.plot = drawPlot($('analysis-plot'), lines, {range: [1, Math.max(count, baseline?.count ?? 0, 2)], cursor: this.index + 1, xunit: this.run.snapshot.analysis.kind === 'modal' ? 'mode order' : 'row', yunit: p.unit});
    $('analysis-plot').setAttribute('aria-label', `${p.name} in ${p.unit}, by ${this.orderLabel.toLowerCase()}. No time or frequency alignment. Left and right arrows inspect source rows.`);
  }
  csv() {return analysisCSV(this.run.snapshot);}
  filename(extension) {return (this.run.snapshot.title || 'analysis').replace(/[^a-z0-9_-]+/gi, '-').slice(0, 70) + '.' + extension;}
  screenshot(download, name) {
    if (!this.active || !this.probe || this.probe.count < 2) return this.notify('Select a probe with at least two reported values to export a chart.');
    this.invalidate(); const source = $('analysis-plot'), canvas = node('canvas'); canvas.width = source.width; canvas.height = source.height + 150;
    const c = canvas.getContext('2d'), css = getComputedStyle(document.documentElement);
    c.fillStyle = css.getPropertyValue('--panel'); c.fillRect(0, 0, canvas.width, canvas.height); c.drawImage(source, 0, 0);
    c.fillStyle = css.getPropertyValue('--text'); c.font = '14px monospace';
    const labels = [`${this.run.origin} · ${this.run.snapshot.title}`, `${this.run.snapshot.analysis.kind} · ${this.probe.name} (${this.probe.unit})`,
      `${this.orderLabel} ${this.index + 1}: ${exact(this.probe.values[this.index])} ${this.probe.unit}`, 'Recorded index only · no time, frequency or physical mode alignment',
      this.baselineProbe?.count > 1 ? `Dashed baseline: ${this.baseline.snapshot.title} · independent recorded indices` : `${this.probe.count} original reported values · no inferred samples`];
    labels.forEach((text, i) => c.fillText(text, 16, source.height + 25 + i * 25, canvas.width - 32));
    canvas.toBlob(blob => {if (blob) download(blob, 'image/png', name);});
  }
}
