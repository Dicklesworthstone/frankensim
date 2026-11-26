// Full-kitchen shift benchmarks view (Commissary catering T-1/T-0, QSR surge, dish-pit peak kW, 4K occupancy).
import { h, getJSON, badge, chip, empty, refusalBanner, nullMarginBadge, fmt } from './store.js';
import { rulerBar, traceCompareChart, signedDiffChart, nullMarginBars } from './charts.js';

export function title() {
  return 'Full-kitchen shifts';
}

export async function render(root, route) {
  const doc = await getJSON('shifts.json');
  const shifts = doc.shifts || [];

  const intro = h(
    'section.hero-intro',
    null,
    h('p.eyebrow', null, 'Full-kitchen coupled shift benchmarks'),
    h('h1', null, 'Service shifts, utility peaks & cold-chain walls'),
    h(
      'p.lede',
      null,
      'Whole-kitchen verification benchmarks compose multiple appliances, walk-in refrigeration, 3-phase electrical demand meters, and blind 4K occupancy frustums under realistic commissary and QSR shift schedules.'
    )
  );

  if (!shifts.length) {
    root.replaceChildren(
      intro,
      h(
        'div.panel',
        null,
        empty(
          'No committed full-kitchen shift benchmarks exist at this git revision yet. Wave 1–3 shift scenarios (commissary T-1/T-0 walk-in BTU wall, dish-pit 15-min peak-kW coincidence, and blind 4K occupancy parity) will appear here automatically once committed.'
        )
      )
    );
    return;
  }

  const ordered = route && route.id ? [...shifts.filter((s) => s.id === route.id), ...shifts.filter((s) => s.id !== route.id)] : shifts;

  const cards = ordered.map((sh) => {
    const traces = sh.traces || [];
    const recs = sh.receipts || [];
    return h(
      'section.panel',
      { id: `shift-${sh.id}` },
      h(
        'div.titlerow',
        null,
        h('h2', null, sh.title),
        badge(sh.badge, sh.label),
        sh.archetype_id ? chip(sh.archetype_id, 'wave') : null
      ),
      h(
        'p.small.muted',
        null,
        [sh.archetype, sh.meal_volume ? `${sh.meal_volume} meals` : null, sh.window_hours ? `${sh.window_hours} h shift window` : null]
          .filter(Boolean)
          .join(' · ')
      ),
      sh.summary ? h('p', null, sh.summary) : null,
      refusalBanner(sh.verdict),
      h(
        'div.null-strip',
        null,
        nullMarginBadge('static-nameplate', sh.null_margins && sh.null_margins.static_nameplate),
        nullMarginBadge('lumped-const-h', sh.null_margins && sh.null_margins.lumped_const_h),
        nullMarginBadge('fldt-stub-v0', sh.null_margins && sh.null_margins.fldt_stub_v0)
      ),
      traces.map((tr) =>
        h(
          'div',
          { style: { marginTop: '0.8rem' } },
          h('h4', null, tr.title || tr.channel_label || 'Shift trace'),
          traceCompareChart(tr, { mode: 'both' }),
          signedDiffChart(tr)
        )
      ),
      recs.map((rec) =>
        h(
          'div',
          { style: { marginTop: '0.9rem' } },
          h('h4', null, `Receipt ${rec.scenario_id} (${rec.qualification_tier} · ${rec.partition})`),
          rec.metrics && rec.metrics.length
            ? h(
                'div.tablewrap',
                null,
                h(
                  'table',
                  null,
                  h('thead', null, h('tr', null, ['Metric', 'Error', 'Strict', 'Loose', 'Ruler', 'Verdict'].map((t) => h('th', null, t)))),
                  h(
                    'tbody',
                    null,
                    rec.metrics.map((m) =>
                      h(
                        'tr',
                        null,
                        h('td', null, m.label),
                        h('td.num', null, `${fmt.num(m.candidate_error, 3)} ${m.unit}`),
                        h('td.num', null, m.strict_ruler !== null ? fmt.num(m.strict_ruler, 3) : '–'),
                        h('td.num', null, m.loose_ruler !== null ? fmt.num(m.loose_ruler, 3) : '–'),
                        h('td', null, rulerBar(m)),
                        h('td', null, chip(m.ruler_verdict, m.ruler_verdict === 'inside' ? 'in' : m.ruler_verdict === 'loose-only' ? 'near' : 'out'))
                      )
                    )
                  )
                )
              )
            : null,
          rec.null_baselines ? nullMarginBars(rec.null_baselines) : null
        )
      )
    );
  });

  root.replaceChildren(intro, ...cards);
}
