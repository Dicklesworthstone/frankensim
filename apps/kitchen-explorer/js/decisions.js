// Decisions view: chronological engineering lab notebook (owner | ruling | finding | method) + KDT beads.
import { h, getJSON, fmt, chip, empty } from './store.js';

export function title() {
  return 'Decisions';
}

const KINDS = {
  owner: ['Owner decision', 'k-owner'],
  ruling: ['Ruling', 'k-ruling'],
  finding: ['Finding', 'k-finding'],
  method: ['Grading method', 'k-method'],
};

export async function render(root) {
  const doc = await getJSON('decisions.json');
  const entries = (doc.entries || []).slice().reverse();
  const beads = doc.program_beads || [];
  const active = new Set(Object.keys(KINDS));

  const list = h('ol.decisions');
  const draw = () => {
    const shown = entries.filter((e) => active.has(e.kind));
    if (!shown.length) {
      list.replaceChildren(empty('No entries match the active category filters.'));
      return;
    }
    list.replaceChildren(
      ...shown.map((e) => {
        const [label, cls] = KINDS[e.kind] || [e.kind, ''];
        return h(
          `li.decision.${cls}`,
          null,
          h('div.dhead', null, h('span.when', null, fmt.date(e.date)), chip(label, cls), h('h3', null, e.title)),
          h(
            'dl.dbody',
            null,
            e.decided ? [h('dt', null, 'Decided'), h('dd', null, e.decided)] : null,
            e.why ? [h('dt', null, 'Why'), h('dd', null, e.why)] : null,
            e.effect ? [h('dt', null, 'Effect'), h('dd', null, e.effect)] : null,
            e.refs && e.refs.length ? [h('dt', null, 'Record'), h('dd.mono.small', null, e.refs.join(' · '))] : null
          )
        );
      })
    );
  };

  const filters = h(
    'div.segmented',
    { role: 'group', 'aria-label': 'Filter decision kinds' },
    Object.entries(KINDS).map(([k, [label]]) => {
      const btn = h('button.on', { type: 'button' }, label);
      btn.addEventListener('click', () => {
        if (active.has(k)) active.delete(k);
        else active.add(k);
        btn.classList.toggle('on', active.has(k));
        draw();
      });
      return btn;
    })
  );
  draw();

  root.replaceChildren(
    h(
      'article.decisions-page',
      null,
      h(
        'section.hero-intro',
        null,
        h('p.eyebrow', null, 'Engineering lab notebook'),
        h('h1', null, 'Decisions & rulings'),
        h('p.lede', null, doc.about || 'Chronological engineering decisions governing the commercial kitchen digital twin program.')
      ),
      h('section', null, h('div.toolbar', null, h('span.small.muted', null, 'Show:'), filters), list),
      beads.length
        ? h(
            'section.panel',
            null,
            h('h2', null, 'Program milestone epics (.beads/issues.jsonl)'),
            h(
              'div.tablewrap',
              null,
              h(
                'table',
                null,
                h('thead', null, h('tr', null, ['Bead ID', 'Title', 'Status', 'Updated'].map((t) => h('th', null, t)))),
                h(
                  'tbody',
                  null,
                  beads.map((b) =>
                    h(
                      'tr',
                      null,
                      h('td.mono.small', null, b.id),
                      h('td', null, b.title),
                      h('td', null, chip(b.status, `st-${b.status}`)),
                      h('td.mono.small', null, fmt.date(b.updated_at || b.created_at))
                    )
                  )
                )
              )
            )
          )
        : null
    )
  );
}
