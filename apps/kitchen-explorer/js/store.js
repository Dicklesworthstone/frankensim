// Shared data store, safe DOM/SVG builders, formatters, and verification badge primitives.

export const DATA = './data/';
export const DISCLAIMER = 'PreOperationalDesignScreen / NoRegulatoryCertification';

const cache = new Map();

/** Fetch a built JSON document once and memoize; transient errors retry once and are not cached. */
export function getJSON(path) {
  if (!cache.has(path)) {
    const load = () =>
      fetch(DATA + path).then((resp) => {
        if (!resp.ok) {
          throw Object.assign(new Error(`${path}: HTTP ${resp.status}`), {
            transient: resp.status >= 500,
          });
        }
        return resp.json();
      });
    const promise = load().catch((err) => {
      if (err instanceof TypeError || err instanceof SyntaxError || err.transient) {
        return new Promise((resolve) => setTimeout(resolve, 400)).then(load);
      }
      return Promise.reject(err);
    });
    cache.set(path, promise);
    promise.catch(() => {
      if (cache.get(path) === promise) cache.delete(path);
    });
  }
  return cache.get(path);
}

function appendKids(node, kids) {
  for (const k of kids) {
    if (k === null || k === undefined || k === false) continue;
    if (Array.isArray(k)) appendKids(node, k);
    else if (k instanceof Node) node.append(k);
    else node.append(document.createTextNode(String(k)));
  }
}

function setAttrs(node, attrs) {
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v === null || v === undefined || v === false) continue;
    if (k.startsWith('on') && typeof v === 'function') {
      node.addEventListener(k.slice(2), v);
    } else if (k === 'style' && typeof v === 'object') {
      Object.assign(node.style, v);
    } else {
      node.setAttribute(k, v === true ? '' : String(v));
    }
  }
}

/** Safe HTML element helper: h('div.card.has-refusal', { id: 'x' }, ...children) */
export function h(tag, attrs, ...kids) {
  const [name, ...classes] = tag.split('.');
  const node = document.createElement(name || 'div');
  if (classes.length) node.className = classes.join(' ');
  setAttrs(node, attrs);
  appendKids(node, kids);
  return node;
}

const SVG_NS = 'http://www.w3.org/2000/svg';

/** Safe SVG element helper. */
export function s(tag, attrs, ...kids) {
  const [name, ...classes] = tag.split('.');
  const node = document.createElementNS(SVG_NS, name);
  if (classes.length) node.setAttribute('class', classes.join(' '));
  setAttrs(node, attrs);
  appendKids(node, kids);
  return node;
}

export function link(...parts) {
  return '#/' + parts.filter((p) => p !== null && p !== undefined && p !== '').map(encodeURIComponent).join('/');
}

export const fmt = {
  num(v, digits = 2) {
    if (v === null || v === undefined || typeof v !== 'number' || !Number.isFinite(v)) return '–';
    const a = Math.abs(v);
    if (a !== 0 && (a < 10 ** -digits || a >= 1e5)) return v.toExponential(2);
    return v.toFixed(digits);
  },
  sci(v) {
    if (v === null || v === undefined || typeof v !== 'number' || !Number.isFinite(v)) return '–';
    return v === 0 ? '0.00e+0' : v.toExponential(2);
  },
  pct(frac, digits = 0) {
    if (frac === null || frac === undefined || !Number.isFinite(frac)) return '–';
    return `${(100 * frac).toFixed(digits)}%`;
  },
  date(iso) {
    if (!iso) return '–';
    return String(iso).slice(0, 10);
  },
  datetime(iso) {
    if (!iso) return '–';
    return String(iso).replace('T', ' ').replace(/Z$/, ' UTC').slice(0, 20);
  },
  plural(n, one, many = `${one}s`) {
    return `${n} ${n === 1 ? one : many}`;
  },
};

export const BADGE_TEXT = {
  inside: 'Inside rulers',
  mixed: 'Mixed (loose ruler only)',
  off: 'Off / Refused',
  ungraded: 'Ungraded',
};

export function badge(kind, label) {
  const safe = BADGE_TEXT[kind] ? kind : 'ungraded';
  const text = label || BADGE_TEXT[safe];
  return h(`span.badge.b-${safe}`, { title: text }, h('span.dot'), text);
}

export function chip(text, cls = '') {
  return h(`span.chip${cls ? '.' + cls : ''}`, null, text);
}

export function empty(text) {
  return h('p.empty', null, text);
}

export function splitBar(inside, outside, title) {
  const total = (inside || 0) + (outside || 0);
  if (!total) return h('div.split', { title: title || 'No graded measures' });
  return h(
    'div.split',
    { title: title || `${inside} inside, ${outside} outside` },
    h('span.in', { style: { flex: String(inside) } }),
    h('span.out', { style: { flex: String(outside) } })
  );
}

export function kqLadder(ladder) {
  if (!Array.isArray(ladder) || !ladder.length) return null;
  return h(
    'div.ladder',
    { role: 'img', 'aria-label': ladder.map((r) => `${r.tier} ${r.state}`).join(', ') },
    ladder.map((r) =>
      h(`span.rung.${r.state || 'open'}`, { title: `${r.tier} (${r.name}): ${r.state}` }, r.tier)
    )
  );
}

export function nullMarginBadge(shortLabel, summary) {
  if (!summary || !summary.scenarios) {
    return chip(`${shortLabel}: ungraded`, 'na');
  }
  const allBeaten = summary.beaten === summary.scenarios;
  const marginTxt =
    summary.median_primary_margin !== null && summary.median_primary_margin !== undefined
      ? ` (${summary.median_primary_margin >= 0 ? '+' : ''}${fmt.num(summary.median_primary_margin, 2)})`
      : '';
  return chip(
    `${shortLabel}: ${summary.beaten}/${summary.scenarios}${marginTxt}`,
    allBeaten ? 'in' : 'out'
  );
}

export function refusalBanner(verdict) {
  if (!verdict || !verdict.has_red_refusal) return null;
  const items = [];
  for (const r of verdict.refusals || []) {
    items.push(
      h('li', null, chip(r.code, 'refusal'), ` [${r.scenario_id}] `, r.detail || 'Grader refused scenario.')
    );
  }
  for (const c of verdict.conservation_failures || []) {
    items.push(
      h(
        'li',
        null,
        chip('KQ0 ConservationFailed', 'refusal'),
        ` [${c.scenario_id}] energy=${fmt.sci(c.energy_residual_rel)}, mass=${fmt.sci(c.mass_residual_rel)} (limit ${fmt.sci(c.kq0_limit)})`
      )
    );
  }
  return h(
    'div.note.refusal-box',
    { role: 'alert' },
    h('h4', null, 'RED GRADER REFUSAL — VERDICT FORCED TO OFF'),
    h(
      'p.small',
      null,
      'Grader refusals and conservation defects are never silently dropped or averaged away:'
    ),
    h('ul.small', null, items)
  );
}

export function disclaimerCallout() {
  return h(
    'div.disclaimer-banner',
    { role: 'note' },
    h('strong', null, DISCLAIMER),
    h(
      'span',
      null,
      'All thermal cooling, pasteurization lethality, hot-holding, ventilation, and equipment capacity predictions are engineering design screens only. Never use as regulatory HACCP certification or as a replacement for calibrated physical thermometers.'
    )
  );
}
