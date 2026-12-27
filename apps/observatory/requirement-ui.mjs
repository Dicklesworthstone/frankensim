// Display the native requirement decisions; do not recompute or certify them.
import {compareRequirementBudgets, requirementCSV} from './requirement-data.mjs';
const node = (tag, text, className) => {const e = document.createElement(tag); if (text != null) e.textContent = text; if (className) e.className = className; return e;};
const exact = value => value == null ? 'No data' : Object.is(value, -0) ? '-0' : String(value);
const PAGE = 24, RUN_PAGE = 32;
export class RequirementResults {
  constructor({container, download, notify, onProbe}) {
    this.download = download; this.notify = notify; this.onProbe = onProbe;
    const panel = node('section', null, 'requirement-panel'); panel.setAttribute('aria-labelledby', 'requirement-heading');
    panel.innerHTML = `<div class="analysis-table-heading"><h3 id="requirement-heading">Requirement results</h3><button class="small-button" data-part="csv">Requirement terms CSV ↗</button></div>
      <p class="requirement-origin" data-part="origin"></p><p class="small muted" data-part="trust"></p>
      <p class="requirement-summary" data-part="summary" role="status"></p>
      <section data-part="comparison" hidden><h4>Compared with pinned run</h4>
        <p class="small muted" data-part="compare-summary" role="status"></p>
        <div class="analysis-table-scroll"><table data-part="compare-table"></table></div>
        <div class="analysis-pagination requirement-pagination" data-part="compare-navigation">
          <button class="small-button" data-part="compare-prev" aria-label="Previous comparison rows">‹</button>
          <span data-part="compare-page"></span><button class="small-button" data-part="compare-next" aria-label="Next comparison rows">›</button></div>
      </section>
      <div data-part="results"><p class="small muted">Select a requirement to inspect its reported uncertainty terms. A positive nominal margin alone does not establish a pass.</p>
        <div class="analysis-table-scroll"><table data-part="table"></table></div>
        <div class="analysis-pagination requirement-pagination"><button class="small-button" data-part="prev" aria-label="Previous requirements">‹</button><span data-part="page"></span><button class="small-button" data-part="next" aria-label="Next requirements">›</button></div>
        <section id="requirement-details" class="requirement-details"><h4 data-part="detail-title"></h4><dl class="analysis-metadata" data-part="facts"></dl>
          <p class="small muted">Reported unknown-term decision headroom describes how large a missing term would need to be to change the assessment.</p>
          <p class="small muted" data-part="missing"></p><button class="small-button" data-part="probe">Inspect reported probe</button>
          <p class="small muted">Term states are shown as reported. Measured can describe a numerical comparison such as step halving; it does not indicate experimental validation.</p>
          <div class="analysis-table-scroll"><table data-part="terms"></table></div></section></div>
      <details class="requirement-reruns" data-part="reruns"><summary data-part="rerun-summary">Supporting native runs</summary><p class="small muted" data-part="rerun-budget"></p>
        <p class="small muted">These are source-reported execution outcomes. An ok run does not determine whether a requirement passes.</p>
        <div class="analysis-table-scroll"><table data-part="rerun-table"></table></div>
        <div class="analysis-pagination requirement-pagination"><button class="small-button" data-part="rerun-prev" aria-label="Previous supporting runs">‹</button><span data-part="rerun-page"></span><button class="small-button" data-part="rerun-next" aria-label="Next supporting runs">›</button></div></details>`;
    container.append(panel); this.panel = panel;
    this.parts = Object.fromEntries([...panel.querySelectorAll('[data-part]')].map(e => [e.dataset.part, e]));
    this.parts.csv.hidden = !download;
    this.parts.csv.addEventListener('click', () => {
      try {
        const name = this.run.snapshot.title.replace(/[^a-z0-9_-]+/gi, '-').slice(0, 70) + '.requirement-terms.csv';
        download(requirementCSV(this.budget), 'text/csv', name);
      } catch (error) {notify(error.message, true);}
    });
    for (const [part, delta] of [['prev', -1], ['next', 1]]) this.parts[part].addEventListener('click', () => {
      this.page += delta; this.selected = this.page * PAGE; this.renderTable(); this.renderDetail();
    });
    for (const [part, delta] of [['rerun-prev', -1], ['rerun-next', 1]]) this.parts[part].addEventListener('click', () => {this.rerunPage += delta; this.renderReruns();});
    this.parts.probe.hidden = !onProbe;
    this.parts.probe.addEventListener('click', () => onProbe(this.budget.requirements[this.selected].probe));
    for (const [part, delta] of [['compare-prev', -1], ['compare-next', 1]]) {
      this.parts[part].addEventListener('click', () => {this.comparePage += delta; this.renderComparison();});
    }
  }
  render(run, baseline = null) {
    if (run === baseline) baseline = null;
    if (this.run === run && this.baseline === baseline) return;
    const changed = this.run !== run;
    this.baseline = baseline;
    this.comparison = baseline ? compareRequirementBudgets(run.snapshot, baseline.snapshot) : null;
    this.comparePage = 0;
    this.renderComparison();
    if (!changed) {
      if (this.budget?.requirements.length) this.renderDetail();
      return;
    }
    this.run = run; this.budget = run.snapshot.budget; this.page = 0; this.selected = 0; this.rerunPage = 0;
    const p = this.parts, issue = run.snapshot.budgetIssue, requirements = this.budget?.requirements ?? [];
    p.origin.textContent = `${run.origin.toUpperCase()} · ESTIMATE · SOURCE-REPORTED DECISIONS`;
    p.trust.textContent = 'Source claims are unverified. A successful explanation does not establish requirement compliance or completion of every stage.';
    p.summary.classList.toggle('requirement-error', !!issue);
    p.summary.textContent = issue ? `Requirement results unavailable: ${issue} Recorded probes remain available below.`
      : !this.budget ? 'No requirement assessment supplied in this report.'
      : !requirements.length ? 'No active requirements evaluated in supplied budget.'
      : `${requirements.length} evaluated requirements · ${requirements.filter(r => r.outcome === 'pass').length} reported pass · ${requirements.filter(r => r.outcome === 'fail').length} reported fail · ${requirements.filter(r => r.outcome === 'indeterminate').length} indeterminate`;
    p.results.hidden = !!issue || !requirements.length; p.csv.disabled = !!issue || !requirements.length;
    p.reruns.hidden = !!issue || !this.budget?.extra_runs.length; p.reruns.open = false;
    if (issue || !this.budget) return;
    if (requirements.length) {this.renderTable(); this.renderDetail();}
    this.renderReruns();
  }
  renderComparison() {
    const p = this.parts, comparison = this.comparison;
    p.comparison.hidden = !comparison;
    if (!comparison) return;
    const {reason, rows} = comparison;
    const changed = rows.filter(r => r.status === 'matched' && r.before.outcome !== r.after.outcome).length;
    const matched = rows.filter(r => r.status === 'matched').length;
    const summary = reason || (rows.length
      ? `${matched} comparable · ${changed} changed outcome · ${rows.length - matched} unmatched or changed definition`
      : 'Both assessments contain zero requirements.');
    p['compare-summary'].textContent = `${this.baseline.snapshot.title} · ${summary}`;
    p['compare-table'].hidden = !rows.length;
    p['compare-navigation'].hidden = rows.length <= PAGE;
    if (!rows.length) return;
    const labels = {'matched':'Same definition', 'ambiguous':'Repeated identifier',
      'current-only':'Current only', 'baseline-only':'Baseline only', 'unspecified-unit':'Unspecified unit'};
    const start = this.comparePage * PAGE, end = Math.min(rows.length, start + PAGE);
    const cells = rows.slice(start, end).map(({id, before, after, status, changedFields, marginChange}) => {
      const definition = status === 'definition-changed' ? changedFields.map(field =>
        `${field}: ${before[field]} → ${after[field]}`).join(' · ') : labels[status];
      return [id, definition, before ? this.outcome(before.outcome) : '—', after ? this.outcome(after.outcome) : '—',
        marginChange === null ? '—' : `${exact(marginChange)} ${after.unit}`];
    });
    this.makeTable(p['compare-table'], ['Requirement', 'Comparison', 'Pinned outcome', 'Current outcome', 'Nominal margin change (current − pinned)'], cells);
    p['compare-page'].textContent = `${start + 1}–${end} of ${rows.length}`;
    p['compare-prev'].disabled = start === 0;
    p['compare-next'].disabled = end >= rows.length;
  }
  makeTable(table, headers, rows) {
    const head = node('thead'), tr = node('tr'), body = node('tbody');
    for (const label of headers) {const th = node('th', label); th.scope = 'col'; tr.append(th);} head.append(tr);
    for (const cells of rows) {
      const row = node('tr');
      for (const value of cells) {const cell = node('td'); cell.append(value instanceof Node ? value : document.createTextNode(String(value))); row.append(cell);}
      body.append(row);
    }
    table.replaceChildren(head, body); return body;
  }
  outcome(value) {return node('span', value.toUpperCase(), `requirement-outcome outcome-${value}`);}
  renderTable() {
    const requirements = this.budget.requirements, start = this.page * PAGE, end = Math.min(requirements.length, start + PAGE), rows = [];
    for (let index = start; index < end; index++) {
      const r = requirements[index], select = node('button', r.id, 'requirement-select');
      select.setAttribute('aria-pressed', String(index === this.selected)); select.setAttribute('aria-controls', 'requirement-details');
      select.addEventListener('click', () => {this.selected = index; this.renderTable(); this.renderDetail(); this.parts.table.querySelector('button[aria-pressed=true]')?.focus({preventScroll: true});});
      rows.push([select, r.probe, r.stat, exact(r.nominal), r.relation, exact(r.limit), r.unit, exact(r.nominal_margin), this.outcome(r.outcome)]);
    }
    const body = this.makeTable(this.parts.table, ['Requirement', 'Probe', 'Statistic', 'Nominal', 'Relation', 'Limit', 'Unit', 'Nominal margin', 'Reported outcome'], rows);
    body.children[this.selected - start]?.classList.add('selected');
    this.parts.page.textContent = `${start + 1}–${end} of ${requirements.length}`;
    this.parts.prev.disabled = start === 0; this.parts.next.disabled = end >= requirements.length;
  }
  renderDetail() {
    const r = this.budget.requirements[this.selected], p = this.parts;
    p['detail-title'].textContent = `${r.id} · reported uncertainty terms`;
    const facts = [['Quantity of interest', r.qoi], ['Reported outcome', r.outcome.toUpperCase()],
      ['Nominal margin', `${exact(r.nominal_margin)} ${r.unit}`],
      ['Reported unknown-term decision headroom', r.decision_headroom == null ? 'No data' : `${exact(r.decision_headroom)} ${r.unit}`]];
    const parameters = r.terms.find(t=>t.kind==='parameters');
    if (parameters?.product_tolerance) {
      for (const [label,part] of [['Source uncertainty',parameters.source_uncertainty],['Product tolerance',parameters.product_tolerance]]) {
        facts.push([label+' effect',part.value==null ? 'No data' : `${exact(part.value)} ${r.unit}`]);
      }
    }
    p.facts.replaceChildren(); for (const [label, value] of facts) p.facts.append(node('dt', label), node('dd', value));
    p.missing.textContent = r.unmeasured_terms.length ? `Unmeasured terms reported: ${r.unmeasured_terms.join(', ')}. Missing values remain no data.` : 'No unmeasured terms listed in the report.';
    const pair = this.comparison?.rows.find(row => row.id === r.id && row.status === 'matched');
    const headers = ['Term', 'Reported state', `Value (${r.unit})`, 'Reason', 'Owner'];
    if (pair) headers.push('Pinned state', `Pinned value (${r.unit})`);
    const pinnedTerms = new Map(pair?.before.terms.map(t => [t.kind, t]));
    this.makeTable(p.terms, headers, r.terms.map(term => {
      const cells = [term.kind, term.state, exact(term.value), term.reason, term.owner];
      const pinned = pinnedTerms.get(term.kind);
      if (pinned) cells.push(pinned.state, exact(pinned.value));
      return cells;
    }));
  }
  renderReruns() {
    const runs = this.budget.extra_runs, p = this.parts; if (!runs.length) return;
    const start = this.rerunPage * RUN_PAGE, end = Math.min(runs.length, start + RUN_PAGE);
    p['rerun-summary'].textContent = `Supporting native runs (${runs.length})`;
    p['rerun-budget'].textContent = `Reported wall-time budget: ${exact(this.budget.wall_budget_s)} s. Step and tolerance values are recorded from these supporting runs.`;
    this.makeTable(p['rerun-table'], ['Kind', 'Label', 'Step (s)', 'Relative tolerance', 'Monolithic tolerance', 'Steps', 'Reported status', 'Wall time (s)', 'Detail'],
      runs.slice(start, end).map(r => [r.kind, r.label, exact(r.dt_s), exact(r.rel_tol), exact(r.mono_tol), exact(r.steps), r.status, exact(r.wall_s), r.detail]));
    p['rerun-page'].textContent = `${start + 1}–${end} of ${runs.length}`;
    p['rerun-prev'].disabled = start === 0; p['rerun-next'].disabled = end >= runs.length;
  }
}
