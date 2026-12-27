// Native analysis reports have their own axes. Row order never implies elapsed
// time, excitation frequency, physical mode correspondence or spatial geometry.
import {analysisCSV, assemblyInputs, matchAnalysisProbes, timedReadings} from './analysis-data.mjs';
import {drawPlot, nearest, palette} from './visuals.mjs';
import {RequirementResults} from './requirement-ui.mjs';
const $ = id => document.getElementById(id);
const node = (tag, text, className) => {const e = document.createElement(tag); if (text != null) e.textContent = text; if (className) e.className = className; return e;};
const PAGE = 48;
const exact = value => value == null ? 'No data' : Object.is(value, -0) ? '-0' : String(value);
const compact = value => exact(value === 0 ? value : Number(value.toPrecision(13)));
function temperatureChange(delta) {
  const size = Math.abs(delta);
  const [scale, unit] = size === 0 || size >= 1 ? [1,'K'] : size >= .001 ? [1e3,'mK'] : [1e6,'µK'];
  return (delta>0 ? '+' : '') + Number((delta*scale).toPrecision(5)) + ' ' + unit;
}
function displayPair(before, current) {
  if ($('analysis-exact').checked || (before != null && before !== current && compact(before) === compact(current))) return exact;
  return compact;
}
const point = (p, i) => p.frequency_hz
  ? [exact(p.frequency_hz[i]), exact(p.values[i]), exact(p.phase_rad[i])]
  : p.time_s ? [exact(p.time_s[i]), exact(p.values[i])] : [exact(p.values[i])];
const headers = p => p.frequency_hz ? ['Frequency (Hz)', `Magnitude (${p.unit})`, 'Phase (rad)']
  : [...(p.time_s ? ['Time (s)'] : []), `${p.name} (${p.unit})`];
const groupKey = (probe, index) => /^(si|unknown|unspecified)$/i.test(probe.unit.trim()) ? `probe:${index}` : `unit:${probe.unit}`;
const boundaries = {
  modal: 'The horizontal axis is recorded mode order, not time. Frequencies and damping are shown only where the report supplies them. A mode shape or geometry is not inferred.',
  harmonic: 'This report supplies recorded response magnitudes without excitation frequencies or phase. The horizontal axis is recorded row order; a frequency sweep or phase response is not inferred.',
  transient: 'This report does not supply sample times. The horizontal axis is recorded row order. Duration, sample rate, spectrum and audio are not inferred.',
  stationary: 'These are reported stationary quantities. A time history, frequency sweep or geometry is not inferred.',
};
// Build an inert document. All names and receipt fields are untrusted text,
// including those that arrived by way of a local ledger.
function timeReport(run, baseline, readings, inputs) {
  const s=run.snapshot, page=document.implementation.createHTMLDocument(s.title);
  const charset=node('meta'), view=node('meta');
  charset.setAttribute('charset','utf-8'); view.name='viewport'; view.content='width=device-width, initial-scale=1';
  page.head.prepend(charset,view);
  // Keep the print stylesheet outside the live document's style policy.
  const style=node('style',`
    body{font:15px/1.55 system-ui,sans-serif;color:#142937;max-width:880px;margin:32px auto;padding:0 18px;overflow-wrap:anywhere}
    h1,h2{line-height:1.25;margin:8px 0}h1{font-size:1.8em}h2{font-size:1.25em}
    section{border-top:2px solid #153949;margin:24px 0;padding-top:10px;break-inside:avoid}
    .meta,small{color:#536878;font-size:.83em}small,code{display:block}.answer{font-size:1.1em}
    strong{color:#006c66}.pin{color:#9a490b}
    .stats{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:12px;margin:8px 0 14px}
    b,.value{font-variant-numeric:tabular-nums}b{display:block;font-size:1.08em}
    svg{display:block;width:100%;margin:8px 0 0;background:#f2f7f8}
    .axis{display:flex;justify-content:space-between}
    .input{border-top:1px solid #d9e3e7;padding:9px 0;break-inside:avoid}
    code{font-size:12px}.input strong{display:inline-block;margin-right:12px}
    @media(max-width:570px){.stats{grid-template-columns:1fr 1fr}body{font-size:14px;padding:0 14px}}
    @media print{body{margin:0;font-size:10pt;padding:0}svg{max-height:125px}h2{break-after:avoid}}
  `);
  const body=page.body, paired=readings.some(r=>r.pinned);
  const full=$('analysis-exact').checked;
  const show=v=>full?exact(v):String(Number(v.toPrecision(7)));
  const identify=(label,r)=>{
    const {title,metadata:m}=r.snapshot;
    body.append(node('strong',label+' · '+title,label==='Pinned'?'pin':''),
      node('small',[r.origin,m?.missingReport?'Partial run, final report missing':''].filter(Boolean).join(' · ')));
  };
  body.append(node('small','FRANKENSIM   /   ASSEMBLY   /   ESTIMATE'),node('h1','Temperature and field histories'));
  identify('Current',run);
  if (paired) identify('Pinned',baseline);
  const excursion=readings.find(r=>r.maximum.value>Math.max(r.first.value,r.last.value));
  if (excursion) {
    const r=excursion, gap=r.maximum.value-r.last.value;
    body.append(node('p',`${r.name} peaked at ${show(r.maximum.value)} ${r.unit} at ${show(r.maximum.time_s)} s. The final reading was ${show(gap)} ${r.unit} lower.`,'answer'));
  }
  body.append(node('p',`${readings.length} of ${s.analysis.probes.length} current probes are thermocouples or field quantities with recorded times. Highs and lows are the first occurrences among samples. Between samples, a larger excursion is possible.`),
    node('p','Each chart uses its own vertical range. Solid teal shows the current run.'+
      (paired?' Dashed amber shows a uniquely matched pinned probe in the same units, on its own clock.':'')+
      ' Lines join recorded points. Run IDs and material references are supplied by the input and have not been authenticated.','meta'));
  const describe=(section,row,label,unit,thermocouple)=>{
    section.append(node('strong',label+' · '+row.count+(row.count===1?' reading':' readings'),label==='Pinned'?'pin':''));
    const grid=node('div',null,'stats');
    for (const [title,p] of [['Start',row.first],['Low',row.minimum],['High',row.maximum],['End',row.last]]) {
      const cell=node('div');
      const value=node('b',show(p.value)); value.title=exact(p.value);
      cell.append(node('small',title+' · '+unit),value,node('small','at '+show(p.time_s)+' s'));
      if (thermocouple && unit==='K') cell.append(node('small',show(p.value-273.15)+' °C'));
      grid.append(cell);
    }
    section.append(grid);
  };
  const svg=(name,attrs)=>{
    const el=page.createElementNS('http://www.w3.org/2000/svg',name);
    for (const [k,v] of Object.entries(attrs)) el.setAttribute(k,v);
    return el;
  };
  for (const row of readings) {
    const section=node('section');
    section.append(node('h2',row.name));
    describe(section,row,'Current',row.unit,row.kind==='thermocouple');
    if (row.pinned) describe(section,row.pinned,'Pinned',row.unit,row.kind==='thermocouple');
    const traces=[[row,s.analysis.probes[row.index],false]];
    if (row.pinned) traces.unshift([row.pinned,baseline.snapshot.analysis.probes[row.baselineIndex],true]);
    if (traces.some(([t])=>t.minimum.value!==t.maximum.value)) {
      const start=Math.min(...traces.map(([t])=>t.first.time_s)), end=Math.max(...traces.map(([t])=>t.last.time_s));
      const low=Math.min(...traces.map(([t])=>t.minimum.value)), high=Math.max(...traces.map(([t])=>t.maximum.value));
      const chart=svg('svg',{viewBox:'0 0 800 150',role:'img','aria-label':row.name+' over time in seconds'});
      for (const [t,p,pin] of traces) {
        const color=pin?'#ac560e':'#007770';
        const x=i=>(5+790*((p.time_s[i]-start)/(end-start))).toFixed(3);
        const y=i=>(145-140*((p.values[i]-low)/(high-low))).toFixed(3);
        // Preserve every recorded sample, even when two readings share a pixel.
        if (p.count>1) chart.append(svg('polyline',{points:p.values.map((_,i)=>x(i)+','+y(i)).join(' '),
          fill:'none',stroke:color,'stroke-width':2,'stroke-dasharray':pin?'6 4':'none','stroke-linejoin':'round'}));
        for (const i of new Set([t.minimum.index,t.maximum.index])) chart.append(svg('circle',{cx:x(i),cy:y(i),r:4,fill:color}));
      }
      const axis=node('small',null,'axis');
      axis.append(node('span',show(start)+' s'),node('span',show(end)+' s'));
      section.append(node('small',show(high)+' '+row.unit),chart,node('small',show(low)+' '+row.unit),axis);
    } else section.append(node('small','No variation within the recorded series.'));
    body.append(section);
  }
  if (inputs.length) {
    body.append(node('h2','Model inputs'),node('p','Recorded values at assembly setup. Properties may change during a solve. Up to 512 inputs are shown, changes first.','meta'));
    for (const r of inputs) {
      const item=node('div',null,'input');
      item.append(node('strong',r.label),node('span',exact(r.value)+' '+r.unit,'value'),node('small',r.origin));
      const source=(v,prefix)=>{
        if (v.conditions) item.append(node('code',prefix+'Query '+JSON.stringify(v.conditions)));
        if (v.card) item.append(node('code',prefix+'Card '+v.card));
        if (v.claim) item.append(node('code',prefix+'Claim '+v.claim));
      };
      source(r,'');
      if (paired && r.previous) {
        item.append(node('small','Pinned · '+exact(r.previous.value)+' '+r.previous.unit,'pin'));
        if (r.previous.card!==r.card || r.previous.claim!==r.claim || JSON.stringify(r.conditions)!==JSON.stringify(r.previous.conditions))
          source(r.previous,'Pinned ');
      }
      body.append(item);
    }
  }
  if (s.metadata?.run) body.append(node('small','Current run · '+s.metadata.run));
  if (paired && baseline.snapshot.metadata?.run) body.append(node('small','Pinned run · '+baseline.snapshot.metadata.run));
  return '<!doctype html>\n'+page.documentElement.outerHTML.replace('</head>',()=>style.outerHTML+'</head>');
}

export class AnalysisWorkspace {
  constructor({notify, onBack, download, onSignals}) {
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
      <div class="analysis-actions"><label id="analysis-precision" class="small"><input id="analysis-exact" type="checkbox"> Show full precision</label>
        <button id="analysis-engineering" class="small-button" aria-haspopup="dialog" hidden>Engineering report</button>
        <button id="analysis-history" class="small-button" hidden>Time report ↗</button>
        <button id="analysis-extrema" class="small-button" hidden>Highs and lows JSON ↗</button>
        <button id="analysis-csv" class="small-button">All probes CSV ↗</button><button id="analysis-png" class="small-button">Chart PNG ↗</button></div></header>
      <p id="analysis-boundary" class="analysis-boundary"></p><dl id="analysis-metadata" class="analysis-metadata"></dl>
      <details id="analysis-inputs" hidden>
        <summary>Model inputs <span id="analysis-input-summary"></span></summary>
        <select id="analysis-input" aria-label="Recorded model parameter"></select>
        <div id="analysis-input-value" aria-live="polite"></div>
        <p id="analysis-input-origin" class="small muted"></p>
        <details id="analysis-input-conditions"><summary>Material card and conditions in SI</summary><div></div></details>
      </details>
      <div id="analysis-requirements"></div>
      <section id="analysis-stationary"><h3>Reported quantities</h3><div class="analysis-table-scroll"><table id="analysis-stationary-table"></table></div></section>
      <h3 id="analysis-probe-heading"></h3><p id="analysis-probe-summary" class="small muted"></p>
      <button id="analysis-low" class="small-button" hidden>Jump to low</button>
      <button id="analysis-high" class="small-button" hidden>Jump to high</button>
      <button id="analysis-signals" class="small-button" hidden>Open signals on this clock</button>
      <div id="analysis-response" hidden>
        <button id="analysis-phase" class="small-button"></button>
        <button id="analysis-peak" class="small-button">Jump to peak</button>
      </div>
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
    $('analysis-input').addEventListener('change', () => this.renderInput());
    $('analysis-exact').addEventListener('change', () => {this.renderInput(); this.renderStationary();});
    $('analysis-index').addEventListener('change', () => this.inspect($('analysis-index').valueAsNumber));
    $('analysis-slider').addEventListener('input', () => this.inspect($('analysis-slider').valueAsNumber));
    $('analysis-phase').addEventListener('click', () => {this.phase = !this.phase; this.render();});
    $('analysis-signals').addEventListener('click', () => onSignals(this.run, this.probeIndex, this.probe.time_s[this.index]));
    $('analysis-peak').addEventListener('click', () => this.inspect(this.probe.values.indexOf(this.probe.peak) + 1));
    $('analysis-history').addEventListener('click', () =>
      download(timeReport(this.run,this.baseline,this.timed,this.inputs), 'text/html', this.filename('history.html')));
    $('analysis-extrema').addEventListener('click', () => {
      const identity = r => ({title:r.snapshot.title, origin:r.origin, run:r.snapshot.metadata?.run,
        partial:!!r.snapshot.metadata?.missingReport});
      const result = {current:identity(this.run), pinned:this.timed.some(row=>row.pinned)?identity(this.baseline):null,
        scope:'First occurrences among recorded samples. Indices start at zero. No bound between samples.',over_time:this.timed};
      download(JSON.stringify(result,null,2)+'\n','application/json',this.filename('extrema.json'));
    });
    $('analysis-prev').addEventListener('click', () => this.inspect(Math.max(1, (Math.floor(this.index / PAGE) - 1) * PAGE + 1)));
    $('analysis-next').addEventListener('click', () => this.inspect(Math.min(this.probe.count, (Math.floor(this.index / PAGE) + 1) * PAGE + 1)));
    for (const [id, delta] of [['analysis-baseline-prev', -1], ['analysis-baseline-next', 1]]) $(id).addEventListener('click', () => {
      this.baselinePage = Math.max(0, this.baselinePage + delta); this.renderTables();
    });
    $('analysis-plot').addEventListener('keydown', e => {
      if (!this.active || !this.probe?.count || e.altKey || e.metaKey || e.ctrlKey) return;
      if (!['ArrowLeft','ArrowRight','Home','End'].includes(e.key)) return;
      e.preventDefault();
      const row = {ArrowLeft:this.index, ArrowRight:this.index+2, Home:1, End:this.probe.count}[e.key];
      this.inspect(Math.max(1,Math.min(this.probe.count,row)));
    });
    $('analysis-plot').addEventListener('pointerdown', e => {
      if (!this.plot || !this.probe?.count) return;
      const rect = $('analysis-plot').getBoundingClientRect(), x = e.clientX - rect.left;
      if (this.plot.pick) return this.inspect(this.plot.pick(x, e.clientY - rect.top));
      const value = this.plot.range[0] + (x - this.plot.start) / this.plot.width * (this.plot.range[1] - this.plot.range[0]);
      if (this.probe.time_s) return this.inspect(nearest(this.probe.time_s, value) + 1);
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
    this.matches = baseline && baseline !== run && baseline.snapshot.analysis ? matchAnalysisProbes(run.snapshot, baseline.snapshot) : [];
    if (changed) {
      this.probeIndex = 0;
      if (run.snapshot.analysis.kind === 'stationary') {
        const moved = this.stationaryPairs().find(([i,v]) => this.probes[i].final !== v);
        this.probeIndex = moved?.[0] ?? Math.max(0,this.probes.findIndex(p => p.count && p.kind !== 'stationary-equilibrium'));
      }
      this.index = 0; this.phase = false;
    }
    if (changed || baselineChanged) this.baselinePage = 0;
    if (changed || baselineChanged) this.showInputs();
    this.setVisible(true); this.render();
  }
  exit() {this.setVisible(false);}
  reset() {this.probeIndex = 0; this.index = 0; this.baselinePage = 0; this.phase = false; if (this.active) this.render();}
  selectProbe(index) {
    if (!Number.isInteger(index) || index < 0 || index >= this.probes.length) return;
    this.probeIndex = index; this.index = 0; this.baselinePage = 0; this.phase = false; this.render();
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
    $('analysis-title').textContent = s.title;
    let boundary = boundaries[kind];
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
    $('analysis-probe-summary').textContent = p
      ? `${p.count} recorded ${p.count === 1 ? 'value' : 'values'}. Choose a unit to browse related quantities.`
      : 'The full report remains available for export.';
    $('analysis-response').hidden = !p?.frequency_hz?.length;
    $('analysis-signals').hidden = !(p?.time_s?.length >= 2 && p.time_s[0] >= 0);
    const timed = this.timed.find(row=>row.index===this.probeIndex);
    $('analysis-low').hidden = $('analysis-high').hidden = !timed || timed.minimum.value===timed.maximum.value;
    if (timed && timed.count>1) {
      $('analysis-low').onclick = () => this.inspect(timed.minimum.index+1);
      $('analysis-high').onclick = () => this.inspect(timed.maximum.index+1);
    }
    if (p?.time_s) {
      boundary = p.count > 1
        ? 'The clock follows this probe’s recorded samples. Click the curve to inspect the nearest reading or use the arrow keys to step through samples.'
        : 'The table uses the sample times saved for this probe.';
      $('analysis-probe-summary').textContent = p.count > 1
        ? `${p.count} readings from ${exact(p.time_s[0])} s to ${exact(p.time_s.at(-1))} s. Maximum ${exact(p.peak)} ${p.unit} at ${exact(p.time_s[p.values.indexOf(p.peak)])} s.`
        : p.count ? `One reading at ${exact(p.time_s[0])} s.` : 'No samples recorded.';
      if (timed && timed.count>1) $('analysis-probe-summary').textContent +=
        ` Minimum ${exact(timed.minimum.value)} ${p.unit} at ${exact(timed.minimum.time_s)} s. Final ${exact(p.final)} ${p.unit}.`;
    }
    if (p?.frequency_hz) {
      boundary = 'Each point represents one excitation frequency. Phase is wrapped to ±π. The largest sampled response may miss a peak between frequencies.';
      $('analysis-probe-heading').textContent = this.phase ? 'Phase · rad' : `Transfer magnitude · ${p.unit}`;
      $('analysis-phase').textContent = this.phase ? 'Show magnitude' : 'Show phase';
      if (p.count) $('analysis-probe-summary').textContent = `Largest sampled magnitude ${exact(p.peak)} ${p.unit} at ${exact(p.frequency_hz[p.values.indexOf(p.peak)])} Hz. Select a point to inspect both readings.`;
    }
    const partialBaseline = this.baseline !== this.run && this.baseline?.snapshot.metadata?.missingReport;
    $('analysis-boundary').textContent = [
      s.metadata?.missingReport && 'Partial run. The ledger contains probes but no final report stage.',
      partialBaseline && 'The pinned baseline comes from a partial run.',
      boundary,
    ].filter(Boolean).join(' ');
    $('analysis-csv').disabled = !this.probes.length; $('analysis-png').disabled = !p || p.count < 2;
    this.renderStationary(); this.renderSelection(); this.renderTables(); this.invalidate();
  }
  renderSelection() {
    const p = this.probe, count = p?.count ?? 0; this.index = Math.max(0, Math.min(this.index, count - 1));
    for (const id of ['analysis-index', 'analysis-slider']) {$(id).max = Math.max(1, count); $(id).value = this.index + 1; $(id).disabled = !count;}
    $('analysis-index-label').textContent = this.orderLabel;
    $('analysis-slider').setAttribute('aria-label', `Inspect ${this.orderLabel.toLowerCase()}`);
    $('analysis-inspected').textContent = count ? `${this.orderLabel} ${this.index + 1}: ${exact(p.values[this.index])} ${p.unit}` : 'No data reported for this selection.';
    if (p?.time_s && count) {
      const value = p.values[this.index], change = value - p.values[0];
      const relative = p.unit === 'K' && count>1 && Number.isFinite(change)
        ? ` · ${temperatureChange(change)} from first reading` : '';
      $('analysis-inspected').textContent = `${exact(p.time_s[this.index])} s · ${exact(value)} ${p.unit}${relative}`;
    }
    if (p?.frequency_hz && count) {
      const [hz, mag, phase] = point(p, this.index);
      $('analysis-inspected').textContent = `${hz} Hz · Magnitude ${mag} ${p.unit} · Phase ${phase} rad`;
    }
    const baseline = this.baselineProbe;
    $('analysis-comparison').textContent = baseline ? `${count > 1 && baseline.count > 1 ? 'Dashed' : 'Matched'} baseline: ${this.baseline.snapshot.title} · ${baseline.name} · ${baseline.unit}. Each result keeps its own recorded row order. This is an index comparison; time, frequency and physical modes are not aligned.`
      : this.baseline && this.baseline !== this.run ? 'The pinned result has no unique probe with the same analysis, name, kind and declared unit.' : 'Pin another result to compare an exactly matched probe. Unknown units are never matched.';
    if (baseline && this.run.snapshot.analysis.kind === 'stationary' && count === 1 && baseline.count === 1)
      $('analysis-comparison').textContent = `Pinned reading from ${this.baseline.snapshot.title} · ${exact(baseline.values[0])} ${p.unit}`;
    if (baseline && (p.frequency_hz || baseline.frequency_hz)) {
      $('analysis-comparison').textContent = p.frequency_hz && baseline.frequency_hz && count > 1 && baseline.count > 1
        ? `Open squares show ${this.baseline.snapshot.title} at its own recorded frequencies.`
        : 'See the independent baseline table below. Overlay requires two frequency sweeps with at least two points each.';
    }
    if (baseline && (p.time_s || baseline.time_s)) {
      $('analysis-comparison').textContent = p.time_s && baseline.time_s && count > 1 && baseline.count > 1
        ? `Dashed baseline · ${this.baseline.snapshot.title}. Each trace uses its own sample times.`
        : 'See the independent baseline table below. Overlay requires at least two timestamped readings on each curve.';
    }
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
    table.classList.toggle('analysis-columns', headers.length > 2);
    for (const [index, cells] of rows.entries()) {
      const tr = node('tr'); if (index === selected) tr.className = 'selected';
      cells.forEach((value, i) => {const td = node('td', value); td.dataset.label = headers[i]; tr.append(td);});
      body.append(tr);
    }
    table.replaceChildren(head, body);
  }
  renderTables() {
    const p = this.probe, count = p?.count ?? 0, start = Math.floor(this.index / PAGE) * PAGE, end = Math.min(count, start + PAGE), columns = this.modalColumns();
    const rows = []; for (let i = start; i < end; i++) rows.push([String(i + 1), ...(columns ?? [p]).flatMap(probe => point(probe, i))]);
    $('analysis-values-heading').textContent = columns ? 'Recorded modal frequencies and damping' : 'Exact source values';
    this.table($('analysis-values-table'), [this.orderLabel, ...(columns ?? (p ? [p] : [])).flatMap(headers)], rows, this.index - start);
    $('analysis-page').textContent = count ? `${start + 1}–${end} of ${count}` : 'No data';
    $('analysis-prev').disabled = !count || start === 0; $('analysis-next').disabled = end >= count;
    const baseline = this.baselineProbe; $('analysis-baseline-table-section').hidden = !baseline;
    if (!baseline) return;
    this.baselinePage = Math.min(this.baselinePage, Math.max(0, Math.ceil(baseline.count / PAGE) - 1));
    const baseStart = this.baselinePage * PAGE, baseEnd = Math.min(baseline.count, baseStart + PAGE), baseRows = [];
    for (let i = baseStart; i < baseEnd; i++) baseRows.push([String(i + 1), ...point(baseline, i)]);
    $('analysis-baseline-label').textContent = `${this.baseline.snapshot.title} · ${baseline.name}. This table pages through the baseline independently; rows are not asserted to correspond to the current result.`;
    this.table($('analysis-baseline-table'), [`Baseline ${this.orderLabel.toLowerCase()}`, ...headers(baseline)], baseRows);
    $('analysis-baseline-page').textContent = baseline.count ? `${baseStart + 1}–${baseEnd} of ${baseline.count}` : 'No data';
    $('analysis-baseline-prev').disabled = baseStart === 0; $('analysis-baseline-next').disabled = baseEnd >= baseline.count;
  }
  showInputs() {
    const report = $('analysis-engineering');
    report.hidden = !this.run.engineering && !this.run.exportError;
    report.textContent = this.run.exportError ? 'Report export failed' : 'Engineering report';
    this.timed = timedReadings(this.run.snapshot,this.baseline===this.run ? null : this.baseline?.snapshot);
    $('analysis-history').hidden = $('analysis-extrema').hidden = !this.download || !this.timed.length;
    const rows = assemblyInputs(this.run.snapshot, this.baseline?.snapshot);
    const panel = $('analysis-inputs'), select = $('analysis-input');
    panel.hidden = !rows.length;
    $('analysis-precision').hidden = !rows.length && !this.timed.length && this.run.snapshot.analysis.kind !== 'stationary';
    select.replaceChildren();
    // Keep the native selector responsive even for large imported graphs.
    this.inputs = rows.slice(0, 512);
    if (!rows.length) return;
    const changed = rows.filter(r => r.changed).length, paired = rows.filter(r => r.previous).length;
    const counts = [paired === rows.length ? `${changed} changed of ${paired} compared` : `${rows.length} recorded`];
    if (paired && paired !== rows.length) counts.unshift(`${changed} changed of ${paired} compared`);
    if (this.inputs.length < rows.length) counts.push('showing first 512, changes first');
    $('analysis-input-summary').textContent = counts.join(' · ');
    for (const r of this.inputs) select.append(node('option', (r.changed ? 'Δ  ' : '') + r.label));
    panel.open = changed > 0;
    $('analysis-input-conditions').open = false;
    this.renderInput();
  }
  renderInput() {
    const row = this.inputs[$('analysis-input').selectedIndex];
    if (!row) return;
    const {previous, unit} = row, values = $('analysis-input-value');
    const format = displayPair(previous?.value, row.value);
    values.replaceChildren();
    if (previous) values.append(node('span', `Pinned  ${format(previous.value)} ${unit}`));
    values.append(node('strong', `Current  ${format(row.value)} ${unit}`));
    const origin = $('analysis-input-origin');
    origin.textContent = previous && previous.origin !== row.origin ? previous.origin+' → '+row.origin : row.origin;
    const details = $('analysis-input-conditions'), list = details.querySelector('div');
    details.hidden = !row.card && !row.conditions && !row.claim;
    list.replaceChildren();
    const item = (label, value, old) => {
      if (value == null) return;
      const edited = old != null && old !== value;
      list.append(node('p', label+'  '+(edited ? old+' → ' : '')+value, edited ? 'input-change' : ''));
    };
    for (const [name, value] of Object.entries(row.conditions ?? {})) {
      if (name.length > 256 || !Number.isFinite(value)) continue;
      const old = previous?.conditions?.[name];
      item(name, exact(value), Number.isFinite(old) ? exact(old) : null);
    }
    item('Card', row.card, previous?.card);
    item('Claim', row.claim, previous?.claim);
  }
  stationaryPairs() {
    if (this.run.snapshot.metadata?.missingReport || this.baseline?.snapshot.metadata?.missingReport) return [];
    const pairs = [];
    for (const {currentIndex, baselineIndex} of this.matches) {
      const prior = this.baseline.snapshot.analysis.probes[baselineIndex];
      if (this.probes[currentIndex].count === 1 && prior.count === 1)
        pairs.push([currentIndex, prior.values[0]]);
    }
    return pairs;
  }
  renderStationary() {
    const stationary = this.run.snapshot.analysis.kind === 'stationary'; $('analysis-stationary').hidden = !stationary;
    if (!stationary) return;
    const pinned = new Map(this.stationaryPairs());
    const columns = pinned.size
      ? ['Probe', 'Kind', 'Unit', 'Pinned', 'Current − pinned', 'Current']
      : ['Probe', 'Kind', 'Unit as reported', 'Reported value'];
    const show = $('analysis-exact').checked ? exact : compact;
    this.table($('analysis-stationary-table'), columns, this.probes.map((p, index) => {
      const row = [p.name, p.kind, p.unit];
      let format = show;
      if (pinned.has(index)) {
        const before = pinned.get(index), change = p.values[0] - before;
        format = displayPair(before, p.values[0]);
        row.push(format(before), Number.isFinite(change) ? show(change) : 'Out of range');
      } else if (pinned.size) row.push('—', '—');
      row.push(p.count === 1 ? format(p.values[0]) : p.count ? `${p.count} values — select probe to inspect` : 'No data');
      return row;
    }));
    const rows = $('analysis-stationary-table').tBodies[0].rows;
    for (const [index,before] of pinned) if (before !== this.probes[index].final) rows[index].classList.add('changed');
  }
  invalidate() {
    if (!this.active || document.hidden) return;
    const p = this.probe, count = p?.count ?? 0, baseline = this.baselineProbe, colors = palette();
    $('analysis-plot-wrap').hidden = count < 2; $('analysis-empty').hidden = count >= 2;
    $('analysis-empty').textContent = count === 1 ? 'One reported value. A progression curve is not inferred.' : 'No recorded values to plot.';
    if (count < 2) {this.plot = null; return;}
    const line = (probe, dashed) => ({
      x: probe.time_s ?? Array.from({length: probe.count}, (_, i) => i + 1),
      y: this.phase ? probe.phase_rad : probe.values, pair: probe.frequency_hz,
      scatter: !!probe.frequency_hz, color: colors[dashed ? 2 : this.phase ? 1 : 0], dashed,
    });
    const lines = [line(p, false)];
    if (baseline?.count > 1 && !!baseline.frequency_hz === !!p.frequency_hz && !!baseline.time_s === !!p.time_s)
      lines.push(line(baseline, true));
    const range = [Math.min(...lines.map(l => l.x[0])), Math.max(...lines.map(l => l.x.at(-1)))];
    const xunit = p.time_s ? (range[1] - range[0] < .1 ? 'ms' : 's')
      : p.frequency_hz ? 'Hz' : this.run.snapshot.analysis.kind === 'modal' ? 'mode order' : 'row';
    this.plot = drawPlot($('analysis-plot'), lines, {range, cursor: lines[0].x[this.index], xunit, yunit: this.phase ? 'rad' : p.unit});
    $('analysis-plot').setAttribute('aria-label', `${$('analysis-probe-heading').textContent} by ${xunit}. Left and right arrows inspect source rows. Home and End select the first and last rows.`);
  }
  csv() {return analysisCSV(this.run.snapshot);}
  filename(extension) {return (this.run.snapshot.title || 'analysis').replace(/[^a-z0-9_-]+/gi, '-').slice(0, 70) + '.' + extension;}
  screenshot(download, name) {
    if (!this.active || !this.probe || this.probe.count < 2) return this.notify('Select a probe with at least two reported values to export a chart.');
    this.invalidate(); const source = $('analysis-plot'), canvas = node('canvas'); canvas.width = source.width; canvas.height = source.height + 150;
    const c = canvas.getContext('2d'), css = getComputedStyle(document.documentElement);
    c.fillStyle = css.getPropertyValue('--panel'); c.fillRect(0, 0, canvas.width, canvas.height); c.drawImage(source, 0, 0);
    c.fillStyle = css.getPropertyValue('--text'); c.font = '14px monospace';
    const labels = [`${this.run.origin} · ${this.run.snapshot.title}`, `${this.run.snapshot.analysis.kind} · ${$('analysis-probe-heading').textContent}`,
      $('analysis-inspected').textContent, this.probe.time_s ? 'Recorded sample times · cursor in seconds'
        : this.probe.frequency_hz ? 'Recorded frequencies in Hz · wrapped phase in radians' : 'Recorded index only · no time, frequency or physical mode alignment',
      this.baselineProbe ? $('analysis-comparison').textContent : `${this.probe.count} original reported values · no inferred samples`];
    labels.forEach((text, i) => c.fillText(text, 16, source.height + 25 + i * 25, canvas.width - 32));
    canvas.toBlob(blob => {if (blob) download(blob, 'image/png', name);});
  }
}
