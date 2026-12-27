// Project the native eight-term requirement record without reassessing its
// outcome, supplying missing uncertainty, or changing its reported units.
export const QOI_SCHEMA = 'frankensim.cli.assembly-qoi-budget.v1';
const termKinds = new Set([
  'roundoff', 'solver-algebraic', 'discretization', 'geometry',
  'parameters', 'boundary-conditions', 'model-form', 'measurement',
]);
const outcomes = new Set(['pass', 'fail', 'indeterminate']);
const object = value => value !== null && typeof value === 'object' && !Array.isArray(value);
const fail = message => { throw new Error(message); };

function text(value, label, maximum = 200) {
  if (typeof value !== 'string' || !value.trim() || value.length > maximum)
    fail(label + ' must contain 1–' + maximum + ' characters.');
  return value;
}

function number(value, label, nonnegative = false) {
  if (typeof value !== 'number' || !Number.isFinite(value) || Math.abs(value) > 1e100
    || (nonnegative && value < 0))
    fail(label + ' must be ' + (nonnegative ? 'nonnegative and ' : '') + 'finite with magnitude at most 1e100.');
  return value;
}

function choice(value, allowed, label) {
  if (!allowed.has(value)) fail('Unsupported ' + label + '.');
  return value;
}

function list(value, maximum, label) {
  if (!Array.isArray(value) || value.length > maximum)
    fail(label + ' must be an array with at most ' + maximum + ' entries.');
  return value;
}

const parameterParts = ['source_uncertainty','product_tolerance'];

function contribution(raw, label, part=false) {
  if (!object(raw)) fail(label + ' must be an object.');
  const allowed = part ? ['measured','no-data'] : ['measured','negligible','no-data'];
  const state = choice(raw.state, new Set(allowed), label + ' uncertainty state');
  let value;
  if (state === 'no-data') {
    if (raw.value !== null) fail(label + ' no-data uncertainty must retain a null value.');
    value = null;
  } else {
    value = number(raw.value, label + ' uncertainty value', true);
    if (state === 'negligible' && value !== 0)
      fail(label + ' negligible uncertainty must retain a zero value.');
  }
  return {state,value,reason:text(raw.reason, label + ' reason', 6000)};
}

function termFrom(raw, label, seen) {
  if (!object(raw)) fail(label + ' must be an object.');
  const kind = choice(raw.kind, termKinds, label + ' uncertainty kind');
  if (seen.has(kind)) fail(label + ' repeats an uncertainty kind.');
  seen.add(kind);
  const term = {kind,...contribution(raw,label),owner:text(raw.owner, label + ' owner')};
  if (parameterParts.some(k=>Object.hasOwn(raw,k))) {
    if (kind!=='parameters') fail(label+' has a breakdown outside the parameters term.');
    for (const key of parameterParts) term[key] = contribution(raw[key],label+' '+key,true);
  }
  return term;
}

function requirementFrom(raw, index) {
  const label = 'Requirement ' + (index + 1);
  if (!object(raw)) fail(label + ' must be an object.');
  const inputTerms = list(raw.terms, 8, label + ' terms');
  if (inputTerms.length !== 8) fail(label + ' must retain all eight native uncertainty terms.');
  const seen = new Set();
  const terms = inputTerms.map((term, termIndex) => termFrom(term, label + ' term ' + (termIndex + 1), seen));
  const unmeasured_terms = list(raw.unmeasured_terms, 8, label + ' unmeasured terms')
    .map(kind => choice(kind, termKinds, label + ' unmeasured uncertainty kind'));
  const noData = terms.filter(term => term.state === 'no-data').map(term => term.kind);
  if (new Set(unmeasured_terms).size !== unmeasured_terms.length
    || unmeasured_terms.length !== noData.length
    || noData.some(kind => !unmeasured_terms.includes(kind)))
    fail(label + ' unmeasured terms must match its no-data uncertainty kinds.');
  const outcome = choice(raw.outcome, outcomes, label + ' outcome');
  // Native v1 only lists unmeasured terms on an indeterminate assessment.
  // The converse need not hold when a complete interval straddles the limit.
  if (unmeasured_terms.length && outcome !== 'indeterminate')
    fail(label + ' has unmeasured terms and must report an indeterminate outcome.');
  return {
    id:text(raw.id, label + ' identifier'),
    probe:text(raw.probe, label + ' probe'),
    stat:choice(raw.stat, new Set(['max', 'min', 'final']), label + ' statistic'),
    qoi:text(raw.qoi, label + ' QoI label', 400),
    unit:text(raw.unit, label + ' unit', 64),
    relation:choice(raw.relation, new Set(['at-most', 'at-least']), label + ' relation'),
    limit:number(raw.limit, label + ' limit'),
    nominal:number(raw.nominal, label + ' nominal'),
    nominal_margin:number(raw.nominal_margin, label + ' nominal margin'),
    outcome,
    budget_hash:text(raw.budget_hash, label + ' claimed budget hash'),
    decision_headroom:raw.decision_headroom === null ? null : number(raw.decision_headroom, label + ' decision headroom', true),
    unmeasured_terms, terms,
  };
}

function extraRunFrom(raw, index) {
  const label = 'Supporting run ' + (index + 1);
  if (!object(raw)) fail(label + ' must be an object.');
  if (!Number.isSafeInteger(raw.steps) || raw.steps < 0)
    fail(label + ' steps must be a nonnegative safe integer.');
  return {
    kind:text(raw.kind, label + ' kind', 100),
    label:text(raw.label, label + ' label'),
    dt_s:number(raw.dt_s, label + ' dt_s', true),
    rel_tol:number(raw.rel_tol, label + ' relative tolerance', true),
    mono_tol:number(raw.mono_tol, label + ' monolithic tolerance', true),
    steps:raw.steps,
    status:choice(raw.status, new Set(['ok', 'refused', 'budget_exceeded']), label + ' status'),
    detail:text(raw.detail, label + ' detail', 6000),
    wall_s_metric:text(raw.wall_s_metric, label + ' wall-time metric', 300),
    // The native export adds this from retained metrics only when a rerun ran.
    ...(Object.hasOwn(raw, 'wall_s') ? {wall_s:number(raw.wall_s, label + ' wall time', true)} : {}),
  };
}

export function readRequirementBudget(raw) {
  if (raw == null) return null;
  if (!object(raw) || raw.schema !== QOI_SCHEMA) fail('Expected requirement budget schema ' + QOI_SCHEMA + '.');
  return {
    schema:QOI_SCHEMA,
    wall_budget_s:number(raw.wall_budget_s, 'Requirement evaluation wall budget', true),
    requirements:list(raw.requirements, 256, 'Requirements').map(requirementFrom),
    extra_runs:list(raw.extra_runs, 1024, 'Supporting runs').map(extraRunFrom),
  };
}

export function requirementCSV(budget) {
  const normalized = readRequirementBudget(budget);
  const quoted = value => '"' + (/^[\u0000-\u0020]*[=+@-]/.test(value) ? "'" + value : value).replaceAll('"', '""') + '"';
  const numeric = value => value === null ? '' : Object.is(value, -0) ? '-0' : String(value);
  const rows = ['requirement,probe,stat,unit,relation,limit,nominal,nominal_margin,outcome,decision_headroom,term,state,term_value,reason,owner'];
  const split = normalized?.requirements.some(r=>r.terms.some(t=>t.product_tolerance));
  if (split) rows[0] += parameterParts.map(k=>','+k+'_state,'+k+'_value,'+k+'_reason').join('');
  for (const requirement of normalized?.requirements ?? []) {
    const prefix = [
      quoted(requirement.id), quoted(requirement.probe), quoted(requirement.stat), quoted(requirement.unit),
      quoted(requirement.relation), numeric(requirement.limit), numeric(requirement.nominal),
      numeric(requirement.nominal_margin), quoted(requirement.outcome), numeric(requirement.decision_headroom),
    ];
    for (const term of requirement.terms) {
      const row = [...prefix, quoted(term.kind), quoted(term.state), numeric(term.value),
        quoted(term.reason), quoted(term.owner)];
      if (split) for (const key of parameterParts) {
        const part = term[key];
        row.push(...(part ? [quoted(part.state),numeric(part.value),quoted(part.reason)] : ['','','']));
      }
      rows.push(row.join(','));
    }
  }
  return rows.join('\n') + '\n';
}

/** Compare source-reported decisions from two imported assembly snapshots. */
export function compareRequirementBudgets(current, baseline) {
  if (!current?.budget || !baseline?.budget)
    return {reason:'Both runs need a readable requirement assessment.', rows:[]};
  if (current.analysis?.kind !== baseline.analysis?.kind)
    return {reason:'The runs use different analysis types.', rows:[]};

  const groups = new Map();
  for (const [side, requirements] of [['current', current.budget.requirements], ['baseline', baseline.budget.requirements]]) {
    for (const requirement of requirements) {
      if (!groups.has(requirement.id)) groups.set(requirement.id, {current:[], baseline:[]});
      groups.get(requirement.id)[side].push(requirement);
    }
  }
  const fields = ['probe', 'stat', 'qoi', 'unit', 'relation', 'limit'];
  const rows = [];
  for (const [id, group] of groups) {
    const after = group.current.length === 1 ? group.current[0] : null;
    const before = group.baseline.length === 1 ? group.baseline[0] : null;
    const changedFields = before && after ? fields.filter(field => before[field] !== after[field]) : [];
    let status = 'matched';
    if (group.current.length > 1 || group.baseline.length > 1) status = 'ambiguous';
    else if (!before) status = 'current-only';
    else if (!after) status = 'baseline-only';
    else if (changedFields.length) status = 'definition-changed';
    else if (/^(si|unknown|unspecified)$/i.test(after.unit.trim())) status = 'unspecified-unit';
    rows.push({id, before, after, status, changedFields,
      marginChange:status === 'matched' ? after.nominal_margin - before.nominal_margin : null});
  }
  return {reason:null, rows};
}
