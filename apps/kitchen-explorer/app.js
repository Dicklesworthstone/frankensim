// Kitchen Explorer (frankensim.org/kitchen-tests/): hash router and top-level view lifecycle.
import { getJSON, h, fmt } from './js/store.js';

const VIEWS = {
  overview: () => import('./js/overview.js'),
  exemplars: () => import('./js/exemplars.js'),
  family: () => import('./js/family.js'),
  shift: () => import('./js/shift.js'),
  method: () => import('./js/method.js'),
  decisions: () => import('./js/decisions.js'),
  provenance: () => import('./js/provenance.js'),
};

let navSeq = 0;
let activeCleanup = null;

export function parseRoute(hashStr = location.hash) {
  const decode = (x) => {
    try {
      return decodeURIComponent(x);
    } catch (_err) {
      return x;
    }
  };
  const parts = String(hashStr || '')
    .replace(/^#\/?/, '')
    .split('/')
    .filter((p) => p.length > 0)
    .map(decode);

  if (parts.length === 0 || parts[0] === 'overview') {
    return { view: 'overview' };
  }
  if ((parts[0] === 'family' || parts[0] === 'f') && parts[1]) {
    return {
      view: 'family',
      id: parts[1],
      tab: parts[2] || 'status',
      item: parts[3] || null,
    };
  }
  if (parts[0] === 'shift') {
    return { view: 'shift', id: parts[1] || null };
  }
  if (['exemplars', 'method', 'decisions', 'provenance'].includes(parts[0])) {
    return { view: parts[0] };
  }
  return { view: 'overview', unknown: hashStr };
}

function updateNav(route) {
  for (const a of document.querySelectorAll('header.site nav a')) {
    const active =
      a.dataset.view === route.view ||
      (route.view === 'family' && a.dataset.view === 'overview');
    a.classList.toggle('active', active);
    if (active) a.setAttribute('aria-current', 'page');
    else a.removeAttribute('aria-current');
  }
}

async function renderRoute() {
  const seq = ++navSeq;
  if (typeof activeCleanup === 'function') {
    try {
      activeCleanup();
    } catch (_err) {
      // Ignore view teardown error so navigation cannot stall.
    }
    activeCleanup = null;
  }

  const route = parseRoute();
  updateNav(route);
  const main = document.getElementById('main');
  if (!main) return;
  main.replaceChildren(h('p.loading', null, 'Loading verification data…'));

  try {
    const mod = await VIEWS[route.view]();
    const container = document.createElement('div');
    const teardown = await mod.render(container, route);
    if (seq !== navSeq) {
      if (typeof teardown === 'function') teardown();
      return;
    }
    activeCleanup = typeof teardown === 'function' ? teardown : null;
    main.replaceChildren(...container.childNodes);
    const pageTitle = typeof mod.title === 'function' ? mod.title(route) : '';
    document.title = `${pageTitle ? `${pageTitle} · ` : ''}Kitchen tests · FrankenSim`;
    window.scrollTo(0, 0);
  } catch (err) {
    if (seq !== navSeq) return;
    document.title = 'Unavailable · Kitchen tests · FrankenSim';
    main.replaceChildren(
      h(
        'div.note.refusal-box',
        null,
        h('h2', null, 'Could not load verification view'),
        h('p', null, String((err && err.message) || err)),
        h(
          'p.small.muted',
          null,
          'Run python3 apps/kitchen-explorer/tools/build.py to generate ./data/*.json, then serve with tools/serve.py.'
        ),
        h('p', null, h('a.btn', { href: '#/overview' }, 'Return to Overview'))
      )
    );
  }
}

async function hydrateFooter() {
  const el = document.getElementById('built');
  if (!el) return;
  try {
    const idx = await getJSON('index.json');
    const t = idx.totals || {};
    el.textContent =
      `Source ${idx.source_mode || 'git'} (${idx.ref_sha || 'unknown'}) · ` +
      `${t.families_total || 19} appliance/process families (` +
      `${t.families_inside || 0} inside, ${t.families_mixed || 0} mixed, ` +
      `${t.families_off || 0} off, ${t.families_ungraded || 0} ungraded) · ` +
      `${fmt.plural(t.corpus_references || 0, 'V&V reference')}, ` +
      `${fmt.plural(t.corpus_absences || 0, 'logged absence')}.`;
  } catch (_err) {
    el.textContent =
      'No built data bundle detected yet. Run python3 apps/kitchen-explorer/tools/build.py to compile ./data/.';
  }
}

const skip = document.querySelector('a.skip');
if (skip) {
  skip.addEventListener('click', (e) => {
    e.preventDefault();
    const main = document.getElementById('main');
    if (main) main.focus();
  });
}

window.addEventListener('hashchange', renderRoute);
renderRoute();
hydrateFooter();
