// Overview view: all 19 commercial appliance/process families + Canonical 3D Kitchen Exemplars + shifts.
import { DATA, h, getJSON, fmt, badge, chip, splitBar, link, kqLadder, nullMarginBadge, BADGE_TEXT, empty } from './store.js';

export function title() {
  return 'Overview';
}

let activeFilter = 'all';
let searchQuery = '';

function familyCard(f) {
  const c = f.counts || {};
  const strictTot = (c.strict_inside || 0) + (c.strict_outside || 0);
  const looseTot = (c.loose_inside || 0) + (c.loose_outside || 0);
  const facts = [f.wave, `${f.claim_gate || 'ungated'} claim`];
  if (c.scenarios) facts.push(fmt.plural(c.scenarios, 'scenario'));
  if (f.unknowns_count) facts.push(fmt.plural(f.unknowns_count, 'open unknown'));

  return h(
    `a.card${f.has_red_refusal ? '.has-refusal' : ''}`,
    { href: link('family', f.id, 'status') },
    h('div.cardhead', null, h('h3', null, f.title), badge(f.badge)),
    h('p.facts', null, facts.join(' · ')),
    f.has_red_refusal
      ? h('div', null, (f.refusal_codes || ['KQ0 Conservation']).map((code) => chip(`REFUSAL: ${code}`, 'refusal')))
      : null,
    f.hand_authored_badge_overridden
      ? h('p.small.warn-text', null, 'Note: hand-authored status badge was overridden by raw receipt recomputation.')
      : null,
    looseTot || strictTot
      ? h(
          'div.measure',
          null,
          splitBar(c.strict_inside, c.strict_outside, `Strict ruler: ${c.strict_inside}/${strictTot}`),
          h('span.small', null, `strict ${c.strict_inside}/${strictTot} · loose ${c.loose_inside}/${looseTot}`)
        )
      : null,
    h(
      'div.null-strip',
      null,
      nullMarginBadge('nameplate', f.null_margins && f.null_margins.static_nameplate),
      nullMarginBadge('lumped-h', f.null_margins && f.null_margins.lumped_const_h),
      nullMarginBadge('fldt-v0', f.null_margins && f.null_margins.fldt_stub_v0)
    ),
    h('p.summary', null, f.limits_summary || ''),
    kqLadder(f.ladder)
  );
}

export async function render(root, route) {
  const idx = await getJSON('index.json');
  const t = idx.totals || {};
  const strictTot = (t.strict_inside || 0) + (t.strict_outside || 0);
  const looseTot = (t.loose_inside || 0) + (t.loose_outside || 0);

  const unknownNotice =
    route && route.unknown
      ? h('div.note.warn', null, `No page matched ${route.unknown}; showing the 19-family verification overview.`)
      : null;

  const hero = h(
    'section.hero-intro',
    null,
    h('p.eyebrow', null, 'frankensim.org/kitchen-tests/ · Public Engineering Verification'),
    h('h1', null, 'Commercial kitchen physics, ', h('em', null, 'graded honestly'), ' against raw SI reality'),
    h(
      'p.lede',
      null,
      'Every appliance, vessel, food medium, and service shift is composed from first-principles conservation laws — never fitted answers. ',
      'Every badge below is recomputed directly from committed kitchengrade receipts against a strict and a loose ruler (the loose one decides pass or fail, the strict one inside or mixed), three mandatory null baselines, and zero-tolerance red grader refusals.'
    ),
    h(
      'div.actions',
      null,
      h('a.btn.primary', { href: '#/exemplars' }, `3D Kitchen Exemplars (${t.exemplars_total || 5})`),
      h('a.btn', { href: '#/method' }, 'How we grade (KQ0–KQ4)'),
      h('a.btn', { href: '#/shift' }, `Full-kitchen shifts (${t.shifts_total || 0})`),
      h('a.btn', { href: '#/decisions' }, 'Decisions notebook'),
      h('a.btn', { href: '#/provenance' }, 'Provenance & absences')
    )
  );

  const stats = h(
    'section.stats',
    { 'aria-label': 'Program verification totals' },
    stat(t.families_total || idx.families.length, 'commercial appliance & process families'),
    stat(
      `${t.families_inside || 0} / ${t.families_mixed || 0} / ${t.families_off || 0} / ${t.families_ungraded || 0}`,
      'inside · mixed · off · ungraded'
    ),
    stat(
      strictTot ? `${t.strict_inside}/${strictTot} (${fmt.pct(t.strict_inside / strictTot)})` : '0 graded',
      'strict repeat-trial ruler measures inside'
    ),
    stat(
      looseTot ? `${t.loose_inside}/${looseTot} (${fmt.pct(t.loose_inside / looseTot)})` : '0 graded',
      'loose cross-load/day ruler measures inside'
    ),
    stat(t.families_with_refusals || 0, 'families with active red grader refusals'),
    stat(`${t.corpus_references || 0} + ${t.corpus_absences || 0} absent`, 'V&V corpus anchors & logged gaps')
  );

  // Filter toolbar
  const groupsHost = h('div.groups');
  const filterBar = h('div.segmented', { role: 'group', 'aria-label': 'Filter families by status' });
  const filters = [
    ['all', `All (${idx.families.length})`],
    ['inside', `Inside (${t.families_inside || 0})`],
    ['mixed', `Mixed (${t.families_mixed || 0})`],
    ['off', `Off / Refused (${t.families_off || 0})`],
    ['ungraded', `Ungraded (${t.families_ungraded || 0})`],
    ['wave1', 'Wave 1'],
  ];

  const searchInput = h('input.search', {
    type: 'search',
    value: searchQuery,
    placeholder: 'Filter 19 families by name, section, or wave…',
    'aria-label': 'Filter families',
  });

  const drawFamilies = () => {
    for (const btn of filterBar.children) {
      const isOn = btn.dataset.f === activeFilter;
      btn.classList.toggle('on', isOn);
      btn.setAttribute('aria-pressed', isOn ? 'true' : 'false');
    }
    const q = searchQuery.trim().toLowerCase();
    const matched = idx.families.filter((f) => {
      if (activeFilter === 'wave1' && f.wave !== 'Wave 1') return false;
      if (['inside', 'mixed', 'off', 'ungraded'].includes(activeFilter) && f.badge !== activeFilter) return false;
      if (q && !`${f.title} ${f.id} ${f.section} ${f.wave} ${f.limits_summary}`.toLowerCase().includes(q)) {
        return false;
      }
      return true;
    });

    if (!matched.length) {
      groupsHost.replaceChildren(empty('No appliance or process families match the current filter.'));
      return;
    }

    const sections = [];
    for (const sec of idx.sections || []) {
      const fams = matched.filter((f) => f.section === sec);
      if (!fams.length) continue;
      sections.push(h('section.group', null, h('h2', null, sec), h('div.grid', null, fams.map(familyCard))));
    }
    groupsHost.replaceChildren(...sections);
  };

  for (const [key, label] of filters) {
    const b = h('button', { type: 'button', 'data-f': key }, label);
    b.addEventListener('click', () => {
      activeFilter = key;
      drawFamilies();
    });
    filterBar.append(b);
  }
  searchInput.addEventListener('input', (e) => {
    searchQuery = e.target.value;
    drawFamilies();
  });
  drawFamilies();

  const shiftSection =
    idx.shifts && idx.shifts.length
      ? h(
          'section',
          null,
          h(
            'div.sechead',
            null,
            h(
              'div',
              null,
              h('h2', null, 'Full-kitchen shift benchmarks'),
              h(
                'p',
                null,
                'Coupled multi-appliance shift scenarios testing walk-in Stage-1 BTU walls, peak-kW demand coincidence, and blind 4K occupancy parity.'
              )
            ),
            h('a.btn', { href: '#/shift' }, 'Open all shifts')
          ),
          h(
            'div.grid',
            null,
            idx.shifts.map((sh) =>
              h(
                `a.card${sh.has_red_refusal ? '.has-refusal' : ''}`,
                { href: link('shift', sh.id) },
                h('div.cardhead', null, h('h3', null, sh.title), badge(sh.badge)),
                h('p.facts', null, [sh.archetype, sh.meal_volume ? `${sh.meal_volume} meals` : null].filter(Boolean).join(' · ')),
                h('p.summary', null, sh.summary || '')
              )
            )
          )
        )
      : null;

  const exemplarSection =
    idx.exemplars && idx.exemplars.length
      ? h(
          'section',
          { id: 'canonical-3d-exemplars' },
          h(
            'div.sechead',
            null,
            h(
              'div',
              null,
              h('h2', null, 'Canonical 3D Kitchen Exemplars'),
              h(
                'p',
                null,
                'Five dimension-accurate commercial kitchens (400 to 3,200 sq ft) with raw-receipt conservation, zero-collision staff audits, and direct 3D Kitchen Studio links.'
              )
            ),
            h('a.btn', { href: '#/exemplars' }, 'Open 3D gallery')
          ),
          h(
            'div.grid',
            null,
            idx.exemplars.map((ex) =>
              h(
                `div.card${ex.has_red_refusal ? '.has-refusal' : ''}`,
                null,
                h('div.cardhead', null, h('h3', null, ex.title), badge(ex.badge)),
                h('p.facts', null, ex.subtitle),
                ex.thumbnail
                  ? h('img.exemplar-thumb-mini', {
                      src: DATA + ex.thumbnail,
                      alt: `${ex.title} orthographic floorplan`,
                      loading: 'lazy',
                    })
                  : null,
                h(
                  'div.null-strip',
                  null,
                  ex.geometry ? chip(`${ex.geometry.fixture_count} fixtures`, ex.geometry.passed ? 'in' : 'out') : chip('geometry: ungraded', 'na'),
                  ex.conservation ? chip(`G0 ${fmt.sci(ex.conservation.max_defect_rel)}`, ex.conservation.passed ? 'in' : 'out') : chip('G0: ungraded', 'na'),
                  ex.collision ? chip(`pen ${fmt.num(ex.collision.max_penetration_mm, 2)} mm`, ex.collision.passed ? 'in' : 'out') : chip('collision: ungraded', 'na')
                ),
                h('p.summary', null, ex.summary || ''),
                h(
                  'div.exemplar-footer',
                  null,
                  h('a.small', { href: '#/exemplars' }, 'Scorecard details'),
                  h('a.btn', { href: ex.studio_href }, 'Open in Studio →')
                )
              )
            )
          )
        )
      : null;

  root.replaceChildren(
    ...[
      unknownNotice,
      hero,
      stats,
      exemplarSection,
      h('div.badgekey', null, Object.keys(BADGE_TEXT).map((k) => badge(k))),
      h(
        'div.sechead',
        null,
        h(
          'div',
          null,
          h('h2', null, `All ${idx.families.length} commercial appliance & process families`),
          h(
            'p',
            null,
            'Unimplemented or ungraded families are marked honestly as ungraded. Click any card for its 7-tab limits, lock-step traces, dual rulers, history, qualification, provenance, and references.'
          )
        )
      ),
      h('div.toolbar', null, filterBar, searchInput),
      groupsHost,
      shiftSection,
    ].filter(Boolean)
  );
}

function stat(value, label) {
  return h('div.stat', null, h('b', null, String(value)), h('span', null, label));
}
