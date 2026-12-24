// Provenance view: parameter source tiers, calibration windows/expiries, git_sha,
// receipt SHA-256 verification ledger, and explicit V&V corpus absence log.
import { DATA, h, getJSON, badge, chip, link, empty } from './store.js';

export function title() {
  return 'Provenance';
}

export async function render(root) {
  const doc = await getJSON('provenance.json');
  const families = doc.families || [];
  const absences = doc.corpus_absences || [];

  root.replaceChildren(
    h(
      'article.provenance-page',
      null,
      h(
        'section.hero-intro',
        null,
        h('p.eyebrow', null, `Provenance ledger · ref ${doc.ref || 'origin/main'} (${doc.ref_sha || 'unknown'})`),
        h('h1', null, 'Parameter tiers, calibration windows & logged data gaps'),
        h(
          'p.lede',
          null,
          'Check which families have measurements, calibration dates and verified receipts. Missing entries indicate gaps in the published data.'
        ),
        h(
          'div.actions',
          null,
          h('a.btn', { href: DATA + 'index.json', download: 'kitchen-index.json' }, 'Download family index (JSON)'),
          h('a.btn', { href: DATA + 'provenance.json', download: 'kitchen-provenance.json' }, 'Download provenance (JSON)')
        )
      ),
      h(
        'section.panel',
        null,
        h('h2', null, `All ${families.length} families — provenance & SHA-256 receipt integrity`),
        h(
          'div.tablewrap',
          null,
          h(
            'table',
            null,
            h(
              'thead',
              null,
              h('tr', null, ['Family', 'Wave', 'Badge', 'Archetype ID', 'Source tier', 'Calibration window', 'Expiry (UTC)', 'Render git_sha', 'Receipts / SHA-256'].map((t) => h('th', null, t)))
            ),
            h(
              'tbody',
              null,
              families.map((f) =>
                h(
                  'tr',
                  null,
                  h('td', null, h('a', { href: link('family', f.family, 'provenance') }, f.title)),
                  h('td', null, chip(f.wave, 'wave')),
                  h('td', null, badge(f.badge)),
                  h('td.mono.small', null, f.archetype_id || '–'),
                  h('td', null, chip(f.parameter_source_tier || 'unverified-seed', `tier-${f.parameter_source_tier || 'estimated'}`)),
                  h('td.mono.small', null, f.calibration_window_utc ? String(f.calibration_window_utc) : '–'),
                  h('td.mono.small', null, f.calibration_expiry_utc || '–'),
                  h('td.mono.small', null, f.latest_render_git_sha ? String(f.latest_render_git_sha).slice(0, 10) : '–'),
                  h(
                    'td',
                    null,
                    f.receipt_count
                      ? [
                          h('span.mono.small', null, `${f.receipt_count} `),
                          chip(f.all_receipts_sha256_verified ? 'SHA-256 OK' : 'TAMPERED', f.all_receipts_sha256_verified ? 'in' : 'out'),
                        ]
                      : chip('none', 'na')
                  )
                )
              )
            )
          )
        )
      ),
      h(
        'section.panel',
        null,
        h('h2', null, `Logged V&V corpus absences (${absences.length} of ${doc.corpus_total || absences.length} rows)`),
        h(
          'p.small.muted',
          null,
          'Paywalled laboratory trace series and unreleased field datasets are tracked explicitly as absent-hunt entries in data/vv-corpus/kitchen/kitchen-v1.tsv — never silently digitized or replaced with fabricated curves.'
        ),
        absences.length
          ? h(
              'div.tablewrap',
              null,
              h(
                'table',
                null,
                h('thead', null, h('tr', null, ['Case ID', 'Missing physical dataset', 'Acquisition status', 'Blocks'].map((t) => h('th', null, t)))),
                h(
                  'tbody',
                  null,
                  absences.map((a) =>
                    h(
                      'tr',
                      null,
                      h('td.mono.small', null, a.case_id),
                      h('td.small', null, a.formula || '–'),
                      h('td.small', null, a.source || '–'),
                      h('td.small.muted', null, a.license || '–')
                    )
                  )
                )
              )
            )
          : empty('No absent-hunt corpus rows loaded in this build.')
      ),
      h(
        'section.panel',
        null,
        h('h2', null, 'Where each part comes from (Subsystem Origin)'),
        h(
          'div.tablewrap',
          null,
          h(
            'table',
            null,
            h('thead', null, h('tr', null, ['Subsystem', 'Origin', 'Where', 'Notes'].map((t) => h('th', null, t)))),
            h(
              'tbody',
              null,
              [
                ['Appliance & shift benchmark scores', 'core solve', 'Committed kitchengrade JSON receipts on origin/main', 'Read-only static presentation of receipts produced by fs-cli / physics crates'],
                ['Dashboard views & charts', 'scripted', 'apps/kitchen-explorer/js/*.js', 'Pure static rendering and badge recomputation from receipt numbers; no browser physics stepping'],
                ['Static build & redaction publisher', 'scripted', 'apps/kitchen-explorer/tools/{build,publish,serve}.py', 'Deterministic bundler and Law V-L16 private-name/path audit'],
              ].map(([sub, orig, where, notes]) =>
                h('tr', null, h('td', null, sub), h('td', null, orig), h('td.mono.small', null, where), h('td.small.muted', null, notes))
              )
            )
          )
        )
      )
    )
  );
}
