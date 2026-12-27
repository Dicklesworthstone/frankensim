// Full 7-Tab Per-Family Deep Page:
// (1) status: Limits-first status.json summary + physics_present/missing + unknowns.tsv blockers
// (2) compare: Lock-step physical vs simulated traces, keyboard 1/2 toggle, signed diff, optional blind A/B
// (3) grades: Dual loose/strict ruler bars, 3 mandatory null baselines, visible red grader refusals & KQ0 closure
// (4) history: Longitudinal commit progression
// (5) qualification: KQ0-KQ4 ladder & kitchen-claims.json rows
// (6) provenance: Parameter source tier, calibration window/expiry, git_sha, receipt SHA-256 digests
// (7) timeline: Commits, beads, ASTM/ASHRAE/Datta/Atkins citations & V&V corpus rows

import {
  DATA,
  h,
  getJSON,
  fmt,
  badge,
  chip,
  splitBar,
  link,
  empty,
  refusalBanner,
  kqLadder,
} from './store.js';
import { rulerBar, traceCompareChart, signedDiffChart, historyChart, hasBaselineComparison, nullMarginBars } from './charts.js';

let currentTitle = 'Family';
export function title() {
  return currentTitle;
}

const TABS = [
  ['status', '1. Limits & Status'],
  ['compare', '2. Compare'],
  ['grades', '3. Grades'],
  ['history', '4. History'],
  ['qualification', '5. Qualification'],
  ['provenance', '6. Provenance'],
  ['timeline', '7. Timeline & Refs'],
];

export async function render(root, route) {
  const doc = await getJSON(`families/${route.id}.json`);
  currentTitle = doc.title || route.id;
  const activeTab = TABS.some(([id]) => id === route.tab) ? route.tab : 'status';
  const v = doc.verdict || {};
  const summaries = (doc.receipts_latest || []).filter((r) =>
    r.receipt_sha256_verified && r.conservation?.passed && !(r.refusals || []).length &&
    r.verdict !== 'refused' && hasBaselineComparison(r.null_baselines)
  );
  const counts = {
    status: (doc.unknowns || []).length,
    compare: (doc.comparisons || []).length || summaries.length,
    grades: (doc.receipts_latest || []).length,
    history: doc.receipts_all_count || 0,
    qualification: ((doc.qualification && doc.qualification.claims) || []).length,
    provenance: ((doc.provenance && doc.provenance.parameters) || []).length,
    timeline:
      ((doc.timeline && doc.timeline.commits) || []).length +
      ((doc.references && doc.references.corpus) || []).length,
  };

  const head = h(
    'header.familyhead',
    null,
    h(
      'nav.crumbs',
      { 'aria-label': 'Breadcrumb' },
      h('a', { href: '#/overview' }, 'Overview'),
      h('span', { 'aria-hidden': 'true' }, '/'),
      h('span', null, doc.section),
      chip(doc.wave, 'wave')
    ),
    h(
      'div.titlerow',
      null,
      h('h1', null, doc.title),
      badge(v.badge, v.label),
      h('a.btn.small', { href: DATA + `families/${encodeURIComponent(doc.id)}.json`, download: true }, 'Download family data (JSON)')
    ),
    v.hand_authored_badge_overridden
      ? h(
          'div.note.warn',
          null,
          h('strong', null, 'Hand-authored badge ignored: '),
          `status.json declared "${v.ignored_hand_authored_badge}", which was overridden to "${v.badge}" by raw kitchengrade receipt recomputation.`
        )
      : null,
    refusalBanner(v)
  );

  const tabBar = h(
    'nav.tabs',
    { 'aria-label': `${doc.title} tabs` },
    TABS.map(([id, label]) => {
      const isAlert = id === 'grades' && v.has_red_refusal;
      return h(
        `a${id === activeTab ? '.active' : ''}`,
        { href: link('family', doc.id, id) },
        label,
        h(`span.count${isAlert ? '.alert' : ''}`, null, String(counts[id] || 0))
      );
    })
  );

  let cleanup = null;
  let body;
  if (activeTab === 'status') body = renderStatusTab(doc);
  else if (activeTab === 'compare') {
    const res = renderCompareTab(doc, route.item, summaries);
    body = res.node;
    cleanup = res.cleanup;
  } else if (activeTab === 'grades') body = renderGradesTab(doc);
  else if (activeTab === 'history') body = renderHistoryTab(doc);
  else if (activeTab === 'qualification') body = renderQualificationTab(doc);
  else if (activeTab === 'provenance') body = renderProvenanceTab(doc);
  else body = renderTimelineAndRefsTab(doc);

  root.replaceChildren(h('article.family-page', null, head, tabBar, body));
  return cleanup;
}

// ------------------------------------------------------------------ Tab 1: Limits & Status
function renderStatusTab(doc) {
  const st = doc.status || {};
  const unknowns = doc.unknowns || [];
  const present = st.physics_present || [];
  const missing = st.physics_missing || [];
  const limits = st.known_limits || [];

  const physicsDetails = h(
    'details.physics',
    { open: true },
    h('summary', null, `Physics present (${present.length}) vs. Physics missing (${missing.length})`),
    h(
      'div.cols',
      null,
      h(
        'div',
        null,
        h('h4', null, 'Physics present (first-principles)'),
        present.length
          ? h('ul', null, present.map((x) => h('li', null, x)))
          : empty('No implemented physics list committed in status.json yet.')
      ),
      h(
        'div',
        null,
        h('h4', null, 'Physics missing / deferred'),
        missing.length
          ? h('ul', null, missing.map((x) => h('li', null, x)))
          : empty('No missing physics items documented yet.')
      )
    )
  );

  const unknownsSection = h(
    'section.panel',
    null,
    h('h2', null, 'Open unknowns & blockers (unknowns.tsv)'),
    unknowns.length
      ? h(
          'div.tablewrap',
          null,
          h(
            'table',
            null,
            h('thead', null, h('tr', null, ['ID', 'Parameter / Mechanism', 'Severity', 'Physical Impact', 'Resolution Path'].map((t) => h('th', null, t)))),
            h(
              'tbody',
              null,
              unknowns.map((u) =>
                h(
                  'tr',
                  null,
                  h('td.mono', null, u.id || '–'),
                  h('td', null, h('b', null, u.parameter || '–')),
                  h('td', null, chip(u.severity || 'blocker', u.severity === 'blocker' ? 'out' : 'near')),
                  h('td', null, u.impact || '–'),
                  h('td', null, u.resolution || '–')
                )
              )
            )
          )
        )
      : empty('No unknowns.tsv blockers committed for this family yet.')
  );

  return h(
    'div',
    null,
    h(
      'section.panel',
      null,
      h('h2', null, 'Limits-first summary'),
      h('p', null, st.limits_summary || 'No status summary available.'),
      st.reference_protocol ? h('p.small.muted', null, `Reference protocol: ${st.reference_protocol}`) : null,
      st.blocked ? h('div.note.warn', null, h('strong', null, 'Blocked: '), st.blocked) : null,
      doc.example && h('section.run-example', null,
        h('h3', null, doc.example.layout_only ? 'Check an appliance layout' : 'Run an example kitchen'),
        h('p', null, doc.example.layout_only
          ? 'Check the room, fixtures and connected loads. This file has no operating schedule. It gives no estimate of daily energy or cooking results.'
          : doc.example.description + '. Edit the schedule and rates to try your own day. Grades apply only to the measured tests.'),
        h('a.btn.primary', {
          download: doc.example.filename,
          href: DATA + 'examples/' + encodeURIComponent(doc.example.filename),
        }, 'Download kitchen input (JSON)'),
        h('p', null, 'Open this file in the Kitchen Lab request panel or run this command in the download folder.'),
        h('code', null, `frankensim kitchen-run ${doc.example.filename} results`),
        h('p', null, 'Open ', h('code', null, 'results/kitchen_run.json'),
          doc.example.layout_only ? ' to check the connected load and assumed fixture directions.' : ' for the energy breakdown.')
      ),
      limits.length
        ? h('div', null, h('h4', null, 'Explicit validity & model-form limits'), h('ul', null, limits.map((x) => h('li', null, x))))
        : null,
      physicsDetails
    ),
    unknownsSection
  );
}

function verdictChip(verdict) {
  return chip(verdict, verdict === 'verified-inside' ? 'in' : verdict === 'verified-loose-only' ? 'near' : 'out');
}

// ------------------------------------------------------------------ Tab 2: Compare
function sampleTable(rec) {
  if (!rec.comparison_samples?.length) return empty('No matching measurement pairs are available.');
  return h('div.tablewrap', null, h(
    'table.samples',
    { 'aria-label': `Measurements and simulation for ${rec.scenario_id}` },
    h('thead', null, h('tr', null,
      ['Quantity', 'Measured', 'Simulated'].map((label) => h('th', { scope: 'col' }, label))
    )),
    h('tbody', null, rec.comparison_samples.map((s) => {
      const quantity = s.time_s == null
        ? rec.metrics.find((m) => m.name === s.metric)?.label || s.metric
        : ['Temperature', h('br'), `at ${s.time_s} s`];
      const digits = s.unit === 'kWh' ? 4 : 2;
      return h('tr', null,
        h('th', { scope: 'row' }, quantity, ' (', s.unit === 'pct' ? '%' : s.unit, ')'),
        h('td.num', null, fmt.num(s.measured, digits)),
        h('td.num', null, fmt.num(s.simulated, digits))
      );
    }))
  ));
}

function renderCompareTab(doc, selectedKey, summaries) {
  const comps = doc.comparisons || [];
  if (!comps.length) {
    return {
      node: h(
        'div.panel',
        null,
        h('h2', null, 'Measurements, simulations and baseline errors'),
        h('p', null, summaries.some((r) => r.comparison_samples?.length)
          ? 'Tables show the observations used for grading. Temperatures are shown only at the reported times.'
          : 'No synchronized measurement and simulation traces are published for this family.'),
        summaries.length
          ? h('p', null, 'These scenario summaries show normalized composite error. Shorter bars mean less error. To beat a baseline, FrankenSim must have lower primary and composite errors. Each chart has its own scale.')
          : empty('No complete baseline comparisons are available.'),
        summaries.map((rec) => h(
          'section',
          null,
          h('div.titlerow', null,
            h('h3', { style: { overflowWrap: 'anywhere' } }, rec.scenario_id),
            chip(rec.partition, rec.partition === 'holdout' ? 'in' : 'na'),
            verdictChip(rec.verdict)
          ),
          h('div.sample-summary', null, sampleTable(rec), nullMarginBars(rec.null_baselines))
        )),
        (doc.receipts_latest || []).length
          ? h('a.btn.small', { href: link('family', doc.id, 'grades') }, 'See individual measurements and grading limits')
          : h('a.btn.small', { href: link('family', doc.id, 'status') }, 'See limits and missing measurements')
      ),
      cleanup: null,
    };
  }

  const sel = comps.find((c) => c.id === selectedKey) || comps[0];
  let mode = 'both';
  let blind = false;
  let blindOrder = Math.random() < 0.5 ? ['sim', 'real'] : ['real', 'sim'];
  let blindGuessed = false;

  const list = h(
    'aside.itemlist',
    null,
    h('h4', null, 'Synchronized channels'),
    comps.map((c) =>
      h(
        `a.item${c.id === sel.id ? '.on' : ''}`,
        { href: link('family', doc.id, 'compare', c.id) },
        h('span', null, c.title || c.id),
        chip(c.sensor_type || c.unit || 'SI', 'na')
      )
    )
  );

  const stage = h('div');
  const blindStatus = h('div');

  const drawStage = () => {
    const toggle = h(
      'div.segmented',
      { role: 'group', 'aria-label': 'Trace display toggle' },
      [
        ['both', 'Overlay (0)', ''],
        ['sim', blind ? 'Trace A (1)' : 'Simulation (1)', 'sim'],
        ['real', blind ? 'Trace B (2)' : 'Measured (2)', 'real'],
      ].map(([m, lbl, cls]) => {
        const b = h(`button${mode === m ? '.on' : ''}${cls ? '.' + cls : ''}`, { type: 'button' }, lbl);
        b.addEventListener('click', () => {
          mode = m;
          drawStage();
        });
        return b;
      })
    );

    const blindBtn = h(
      'button.ghost',
      {
        type: 'button',
        onclick: () => {
          blind = !blind;
          blindGuessed = false;
          if (blind) blindOrder = Math.random() < 0.5 ? ['sim', 'real'] : ['real', 'sim'];
          blindStatus.replaceChildren();
          drawStage();
        },
      },
      blind ? 'Exit blind A/B mode' : 'Blind A/B mode: which trace is measured?'
    );

    const legend = blind
      ? h('div.legendrow', null, h('span', null, 'Blind A/B active: Trace A and Trace B identities & difference plot hidden until reveal.'))
      : h(
          'div.legendrow',
          null,
          h('span', null, h('span.sw.sim'), 'FrankenSim simulation'),
          h('span', null, h('span.sw.real'), `Physical ${sel.sensor_type || 'measurement'}`),
          sel.null_fldt ? h('span', null, h('span.sw.null'), 'fldt-stub-v0 null') : null
        );

    const blindPanel = blind
      ? h(
          'div.blind-box',
          null,
          h('p.small', null, 'Compare Trace A (key 1) and Trace B (key 2). Which one is the physical sensor measurement?'),
          h(
            'div.picks',
            null,
            ['A', 'B'].map((letter, idx) =>
              h(
                'button.btn.small',
                {
                  type: 'button',
                  disabled: blindGuessed,
                  onclick: () => {
                    blindGuessed = true;
                    const realIdx = blindOrder.indexOf('real');
                    const right = idx === realIdx;
                    const tally = recordBlindScore(doc.id, right);
                    blindStatus.replaceChildren(
                      h(
                        'p.small',
                        null,
                        h(`strong.${right ? 'good' : 'bad'}`, null, right ? 'Correct. ' : 'Incorrect. '),
                        `Trace ${['A', 'B'][realIdx]} was the physical ${sel.sensor_type || 'sensor'} measurement. `,
                        `Browser session score for ${doc.title}: ${tally.right}/${tally.total}.`
                      )
                    );
                    drawStage();
                  },
                },
                `Trace ${letter} is measured`
              )
            )
          ),
          blindStatus
        )
      : null;

    const diffPlot = blind ? null : signedDiffChart(sel);

    stage.replaceChildren(
      h(
        'div.panel',
        null,
        h('h2', null, sel.title || sel.id),
        h(
          'p.small.muted',
          null,
          [
            `Sensor: ${sel.sensor_type || 'thermocouple'}`,
            `Channel: ${sel.channel || sel.channel_label || 'raw-si'}`,
            `Unit: ${sel.unit || 'K'} (raw SI, never peak-normalized)`,
            sel.withheld_reason ? `Clip status: ${sel.withheld_reason}` : null,
          ]
            .filter(Boolean)
            .join(' · ')
        ),
        h(
          'div.compare-controls',
          null,
          toggle,
          blindBtn,
          h('span.keys', null, 'Keys: ', h('kbd', null, '1'), ' / ', h('kbd', null, '2'), ' / ', h('kbd', null, '0'))
        ),
        legend,
        traceCompareChart(sel, { mode, blind, blindOrder }),
        blindPanel,
        diffPlot ? h('div', { style: { marginTop: '0.85rem' } }, diffPlot) : null,
        sel.notes ? h('p.small.muted', { style: { marginTop: '0.6rem' } }, sel.notes) : null
      )
    );
  };

  const onKeyDown = (e) => {
    if (e.target && ['INPUT', 'TEXTAREA', 'SELECT'].includes(e.target.tagName)) return;
    if (e.metaKey || e.ctrlKey || e.altKey) return;
    if (e.key === '1') {
      mode = 'sim';
      drawStage();
    } else if (e.key === '2') {
      mode = 'real';
      drawStage();
    } else if (e.key === '0') {
      mode = 'both';
      drawStage();
    }
  };
  window.addEventListener('keydown', onKeyDown);
  drawStage();

  return {
    node: h('div.compare-layout', null, list, stage),
    cleanup: () => window.removeEventListener('keydown', onKeyDown),
  };
}

function recordBlindScore(familyId, right) {
  let all = {};
  try {
    all = JSON.parse(localStorage.getItem('kdt-blind-scores') || '{}');
  } catch (_err) {
    all = {};
  }
  const s = all[familyId] || { right: 0, total: 0 };
  s.total += 1;
  if (right) s.right += 1;
  all[familyId] = s;
  try {
    localStorage.setItem('kdt-blind-scores', JSON.stringify(all));
  } catch (_err) {
    // Private browsing mode: keep in-memory result only.
  }
  return s;
}

// ------------------------------------------------------------------ Tab 3: Grades & Dual Rulers
function renderGradesTab(doc) {
  const recs = doc.receipts_latest || [];
  if (!recs.length) {
    return h(
      'div.panel',
      null,
      h('h2', null, 'Grades, dual repeatability rulers & 3 null baselines'),
      empty('No committed kitchengrade receipts exist for this family yet. Status remains honestly ungraded.')
    );
  }

  const cards = recs.map((rec) => {
    const cons = rec.conservation;
    const nb = rec.null_baselines;
    const isRefused = (rec.refusals || []).length > 0;
    return h(
      'section.panel',
      null,
      h(
        'div.titlerow',
        null,
        h('h3', null, rec.scenario_id),
        chip(rec.qualification_tier, 'wave'),
        chip(rec.partition, rec.partition === 'holdout' ? 'in' : 'na'),
        verdictChip(rec.verdict),
        h('span.small.mono.muted', null, `git ${String(rec.render_git_sha || '').slice(0, 10)}`)
      ),
      isRefused
        ? h(
            'div.note.refusal-box',
            null,
            h('strong', null, 'RED GRADER REFUSAL: '),
            rec.refusals.map((r) => h('div', null, chip(r.code, 'refusal'), ' ', r.detail))
          )
        : null,
      cons
        ? h(
            'div.note' + (cons.passed ? '.ok' : '.refusal-box'),
            null,
            h('strong', null, `KQ0 Conservation Closure (${cons.passed ? 'PASS' : 'FAILED'}): `),
            `energy=${fmt.sci(cons.energy_residual_rel)}, mass=${fmt.sci(cons.mass_residual_rel)}` +
              (cons.elemental_residual_rel !== null ? `, elemental=${fmt.sci(cons.elemental_residual_rel)}` : '') +
              ` vs limit <= ${fmt.sci(cons.kq0_limit)}.`
          )
        : null,
      rec.metrics && rec.metrics.length
        ? h(
            'div.tablewrap',
            null,
            h(
              'table',
              null,
              h(
                'thead',
                null,
                h('tr', null, ['Metric', 'Candidate error', 'Strict ruler', 'Loose ruler', 'Dual ruler plot', 'Verdict'].map((t) => h('th', null, t)))
              ),
              h(
                'tbody',
                null,
                rec.metrics.map((m) =>
                  h(
                    'tr',
                    null,
                    h('td', { title: m.description }, h('b', null, m.label), h('div.small.mono.muted', null, m.name)),
                    h('td.num', null, `${fmt.num(m.candidate_error, 3)} ${m.unit}`),
                    h('td.num', null, m.strict_ruler !== null ? `<= ${fmt.num(m.strict_ruler, 3)}` : '–'),
                    h('td.num', null, m.loose_ruler !== null ? `<= ${fmt.num(m.loose_ruler, 3)}` : '–'),
                    h('td', null, rulerBar(m)),
                    h(
                      'td',
                      null,
                      chip(
                        m.ruler_verdict,
                        m.ruler_verdict === 'inside'
                          ? 'in'
                          : m.ruler_verdict === 'loose-only'
                            ? 'near'
                            : m.ruler_verdict === 'outside'
                              ? 'out'
                              : 'na'
                      )
                    )
                  )
                )
              )
            )
          )
        : empty('No metric measurements recorded (run refused before evaluation).'),
      nb
        ? h(
            'div',
            { style: { marginTop: '0.9rem' } },
            h('h4', null, `Three mandatory null baselines (${nb.beats_all_three ? 'ALL 3 BEATEN' : 'FAILED TO BEAT ALL 3'})`),
            h(
              'div.null-grid',
              null,
              [
                ['static-nameplate', nb.static_nameplate],
                ['lumped-const-h', nb.lumped_const_h],
                ['fldt-stub-v0', nb.fldt_stub_v0],
              ].map(([name, row]) =>
                h(
                  `div.null-card${row && row.beaten ? '.beaten' : '.failed'}`,
                  null,
                  h('div.cardhead', null, h('strong.mono', null, name), chip(row && row.beaten ? 'BEATEN' : 'NOT BEATEN', row && row.beaten ? 'in' : 'out')),
                  row
                    ? h(
                        'p.small.mono',
                        null,
                        `primary margin: ${fmt.num(row.primary_margin, 3)} (null ${fmt.num(row.null_primary_error, 3)} vs cand ${fmt.num(row.candidate_primary_error, 3)})`,
                        h('br'),
                        `composite margin: ${fmt.num(row.composite_margin, 3)} (null ${fmt.num(row.null_composite_error, 3)} vs cand ${fmt.num(row.candidate_composite_error, 3)})`
                      )
                    : h('p.small', null, 'Missing baseline record')
                )
              )
            ),
            nullMarginBars(nb)
          )
        : null
    );
  });

  return h('div', null, cards);
}

// ------------------------------------------------------------------ Tab 4: History
function renderHistoryTab(doc) {
  const groups = doc.history || [];
  if (!groups.length) {
    return h('div.panel', null, h('h2', null, 'Longitudinal commit progression'), empty('No historical receipts recorded for this family yet.'));
  }

  const chart = historyChart(groups);
  const tables = groups.map((g) =>
    h(
      'section.panel',
      null,
      h('h3', null, `Scenario: ${g.scenario_id}`),
      h(
        'div.tablewrap',
        null,
        h(
          'table',
          null,
          h('thead', null, h('tr', null, ['Seq', 'Commit SHA', 'Tier', 'Partition', 'Strict', 'Loose', 'Nulls', 'KQ0', 'Verdict', 'Receipt SHA-256'].map((t) => h('th', null, t)))),
          h(
            'tbody',
            null,
            g.entries
              .slice()
              .reverse()
              .map((e) =>
                h(
                  `tr${(e.refusal_codes || []).length ? '.refusal-row' : ''}`,
                  null,
                  h('td.num', null, `#${e.seq}`),
                  h('td.mono', null, String(e.render_git_sha || '–').slice(0, 10)),
                  h('td', null, chip(e.qualification_tier, 'wave')),
                  h('td', null, e.partition),
                  h('td.num', null, `${e.strict_inside}/${e.strict_total}`),
                  h('td.num', null, `${e.loose_inside}/${e.loose_total}`),
                  h('td', null, e.beats_all_nulls === true ? chip('3/3', 'in') : e.beats_all_nulls === false ? chip('fail', 'out') : '–'),
                  h('td', null, e.conservation_passed === true ? chip('pass', 'in') : e.conservation_passed === false ? chip('fail', 'out') : '–'),
                  h('td', null, chip(e.verdict, e.verdict === 'verified-inside' ? 'in' : e.verdict === 'verified-loose-only' ? 'near' : 'out')),
                  h('td.mono.small', null, e.receipt_sha256 ? e.receipt_sha256.slice(0, 14) + '…' : '–')
                )
              )
          )
        )
      )
    )
  );

  return h(
    'div',
    null,
    h(
      'section.panel',
      null,
      h('h2', null, 'Longitudinal commit progression'),
      h('p.small.muted', null, 'Solid verdigris line: loose ruler pass fraction. Dashed brass line: strict repeat-trial ruler pass fraction. Red points indicate refused runs.'),
      chart || empty('No scored points to plot.')
    ),
    ...tables
  );
}

// ------------------------------------------------------------------ Tab 5: Qualification
function renderQualificationTab(doc) {
  const qual = doc.qualification || {};
  const ladder = qual.ladder || [];
  const claims = qual.claims || [];

  return h(
    'div',
    null,
    h(
      'section.panel',
      null,
      h('h2', null, 'Qualification ladder (KQ0–KQ4)'),
      kqLadder(ladder),
      h(
        'div.tablewrap',
        null,
        h(
          'table',
          null,
          h('thead', null, h('tr', null, ['Tier', 'Requirement', 'Status'].map((t) => h('th', null, t)))),
          h(
            'tbody',
            null,
            ladder.map((r) =>
              h(
                'tr',
                null,
                h('td.mono', null, h('b', null, r.tier)),
                h('td', null, r.name),
                h('td', null, chip(r.state, r.state === 'pass' ? 'in' : r.state === 'fail' ? 'out' : r.state === 'partial' ? 'near' : 'na'))
              )
            )
          )
        )
      )
    ),
    h(
      'section.panel',
      null,
      h('h2', null, 'kitchen-claims.json rows'),
      claims.length
        ? h(
            'div.tablewrap',
            null,
            h(
              'table',
              null,
              h('thead', null, h('tr', null, ['Numerical image', 'QoI', 'Owner crates', 'Status', 'Gate', 'Live default', 'Determinism', 'Evidence'].map((t) => h('th', null, t)))),
              h(
                'tbody',
                null,
                claims.map((c) =>
                  h(
                    'tr',
                    null,
                    h('td.mono', null, c.numerical_image),
                    h('td.mono', null, c.qoi),
                    h('td.small.mono', null, (c.owner_crates || []).join(', ')),
                    h('td', null, chip(c.implementation_status, c.implementation_status === 'implemented' ? 'in' : 'na')),
                    h('td', null, chip(c.gate, c.gate === 'green' ? 'in' : c.gate === 'refused' ? 'out' : 'na')),
                    h('td', null, c.live_default),
                    h('td.mono', null, c.determinism),
                    h('td.small.mono', null, (c.evidence || []).length ? c.evidence.map((e) => h('div', { style: { minWidth: '18rem', overflowWrap: 'anywhere' } }, `${e.kind}: ${e.ref}`)) : 'none yet')
                  )
                )
              )
            )
          )
        : empty('No kitchen-claims.json rows linked to this family yet.')
    )
  );
}

// ------------------------------------------------------------------ Tab 6: Provenance
function renderProvenanceTab(doc) {
  const prov = doc.provenance || {};
  const params = prov.parameters || [];
  const recs = doc.receipts_latest || [];

  return h(
    'div',
    null,
    h(
      'section.panel',
      null,
      h('h2', null, 'Calibration & parameter provenance'),
      h(
        'dl.prov',
        null,
        h('dt', null, 'Archetype ID (Law V-L16)'),
        h('dd.mono', null, prov.archetype_id || 'Not assigned yet'),
        h('dt', null, 'Parameter source tier'),
        h('dd', null, chip(prov.parameter_source_tier || 'unverified-seed', `tier-${prov.parameter_source_tier || 'estimated'}`)),
        h('dt', null, 'Calibration window (UTC)'),
        h('dd.mono', null, prov.calibration_window_utc ? String(prov.calibration_window_utc) : 'Uncalibrated'),
        h('dt', null, 'Calibration expiry (UTC)'),
        h('dd.mono', null, prov.calibration_expiry_utc || 'Not set'),
        h('dt', null, 'Latest render git_sha'),
        h('dd.mono', null, prov.latest_render_git_sha || 'None')
      ),
      params.length
        ? h(
            'div.tablewrap',
            null,
            h(
              'table',
              null,
              h('thead', null, h('tr', null, ['Parameter', 'Value', 'Source tier', 'Source / Citation', 'Calibration window', 'Expiry', 'git_sha'].map((t) => h('th', null, t)))),
              h(
                'tbody',
                null,
                params.map((p) =>
                  h(
                    'tr',
                    null,
                    h('td.mono', null, p.parameter),
                    h('td.num', null, p.value),
                    h('td', null, chip(p.source_tier, `tier-${p.source_tier}`)),
                    h('td', null, p.source || '–'),
                    h('td.mono.small', null, p.calibration_window || '–'),
                    h('td.mono.small', null, p.calibration_expiry || '–'),
                    h('td.mono.small', null, String(p.git_sha || '–').slice(0, 12))
                  )
                )
              )
            )
          )
        : empty('No per-parameter provenance table committed yet.')
    ),
    h(
      'section.panel',
      null,
      h('h2', null, 'Receipt cryptographic provenance'),
      recs.length
        ? h(
            'div.tablewrap',
            null,
            h(
              'table',
              null,
              h('thead', null, h('tr', null, ['Scenario', 'render_git_sha', 'reference_sha256', 'holdout_manifest_sha256', 'receipt_sha256', 'Integrity'].map((t) => h('th', null, t)))),
              h(
                'tbody',
                null,
                recs.map((r) =>
                  h(
                    'tr',
                    null,
                    h('td', null, r.scenario_id),
                    h('td.mono.small', null, String(r.render_git_sha || '–').slice(0, 12)),
                    h('td.mono.small', null, String(r.reference_sha256 || '–').slice(0, 14)),
                    h('td.mono.small', null, String(r.holdout_manifest_sha256 || '–').slice(0, 14)),
                    h('td.mono.small', null, String(r.receipt_sha256 || '–').slice(0, 14)),
                    h('td', null, chip(r.receipt_sha256_verified ? 'SHA-256 OK' : 'TAMPERED', r.receipt_sha256_verified ? 'in' : 'out'))
                  )
                )
              )
            )
          )
        : empty('No graded receipts committed for this family yet.')
    )
  );
}

// ------------------------------------------------------------------ Tab 7: Timeline & References
function renderTimelineAndRefsTab(doc) {
  const tl = doc.timeline || {};
  const refs = doc.references || {};
  const commits = tl.commits || [];
  const beads = tl.beads || [];
  const corpus = refs.corpus || [];
  const citations = refs.citations || [];

  return h(
    'div',
    null,
    h(
      'section.panel',
      null,
      h('h2', null, 'V&V Corpus references & citations (ASTM / ASHRAE / USDA / Datta / Atkins)'),
      corpus.length
        ? h(
            'div.tablewrap',
            null,
            h(
              'table',
              null,
              h('thead', null, h('tr', null, ['Case ID', 'Level', 'Metric', 'Reference (SI)', 'Acceptance', 'Source', 'Status / Partition'].map((t) => h('th', null, t)))),
              h(
                'tbody',
                null,
                corpus.map((r) =>
                  h(
                    'tr',
                    null,
                    h('td.mono.small', null, r.case_id),
                    h('td', null, chip(r.level || 'ref', r.status === 'absent-hunt' ? 'near' : 'na')),
                    h('td.mono.small', null, r.metric || '–'),
                    h('td.num', null, r.reference_value_si || '–'),
                    h('td.mono.small', null, r.acceptance || '–'),
                    h('td.small', null, r.source || r.formula || '–'),
                    h('td', null, chip(r.status || 'ref', r.status === 'absent-hunt' ? 'out' : 'in'), ' ', chip(r.partition || 'n/a', 'na'))
                  )
                )
              )
            )
          )
        : empty('No kitchen-v1.tsv corpus anchors linked yet.'),
      citations.length
        ? h('div', null, h('h4', null, 'Additional literature citations'), h('ul.small', null, citations.map((c) => h('li', null, c))))
        : null
    ),
    h(
      'section.panel',
      null,
      h('h2', null, 'Related Beads'),
      beads.length
        ? h(
            'ol.timeline',
            null,
            beads.map((b) =>
              h(
                'li',
                null,
                h('span.when', null, fmt.date(b.updated_at || b.created_at)),
                chip(b.status, `st-${b.status}`),
                h('span.mono.small', null, b.id),
                h('span', null, b.title)
              )
            )
          )
        : empty('No KDT beads matched this family.')
    ),
    h(
      'section.panel',
      null,
      h('h2', null, 'Recent committed git history'),
      commits.length
        ? h(
            'ol.timeline',
            null,
            commits.map((c) =>
              h(
                'li',
                null,
                h('span.when', null, c.when),
                chip(c.type || 'commit', 'na'),
                h('span', null, c.subject),
                h('span.mono.small.muted', null, c.sha)
              )
            )
          )
        : empty('No commits matched this family in the sampled git log.')
    )
  );
}
