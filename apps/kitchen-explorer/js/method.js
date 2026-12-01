// Method view: KQ0-KQ4 ladder, badge rule (loose ruler: pass or fail; strict: inside or mixed), 3 mandatory null baselines,
// red grader refusals, walked ASTM F1521 example, and non-waivable regulatory disclaimer.
import { h, getJSON, fmt, chip, splitBar, disclaimerCallout, empty } from './store.js';

export function title() {
  return 'How we grade';
}

const NON_WAIVABLE_DISCLAIMER = 'PreOperationalDesignScreen / NoRegulatoryCertification';

const KQ_TIERS = [
  ['KQ0', 'Builds, admits & conserves', 'Every coupled step conserves energy, total mass, and elemental stoichiometry to <= 1e-9 relative residual on deterministic replay. Any conservation defect forces verdict off.'],
  ['KQ1', 'Published component oracle', 'Reproduces published ASTM F1521 / F1275 / F1361 / F2144 / F1496 / F2861 / F1704, IEC 60705, ASHRAE Ch. 9/24/154, NSF 3, and USDA FSIS benchmarks from geometry and material cards with zero fitted answers.'],
  ['KQ2', 'Held-out food & equipment parity', 'Evaluated strictly on >= 25% permanently locked holdout scenarios; must land inside repeatability rulers and strictly beat all three mandatory null baselines on primary and composite error.'],
  ['KQ3', 'Blind unseen-meal live kitchen parity', 'Blind held-out commissary and QSR shift parity across walk-in T/reed/CT, carrier T/RH, scale yield, KDS timestamps, and >= 70% unoccluded 4K virtual-frustum occupancy IoU.'],
  ['KQ4', 'Certified surrogate & claim gate', 'Exact-integer quantized surrogate pack passes BLAKE3 digest, convex-hull domain, outward-padded conformal coverage (90% / 95%), and green kitchen-claims.json evidence.'],
];

const THREE_NULLS = [
  ['static-nameplate', 'Nameplate BTU/kW x static efficiency spreadsheet', 'Ignores thermal mass inertia, platen/oil recovery slump, moisture evaporation, phase-change plateaus, and walk-in Stage-1 transient walls.'],
  ['lumped-const-h', 'Isothermal 0D lumped-capacitance ODE (constant h)', 'Analytic single-exponential T(t) with zero Biot core-vs-surface gradient, no latent boiling/freezing plateau, and no water-activity crispness coupling.'],
  ['fldt-stub-v0', 'Legacy linear thermal & 5-waypoint heuristic stub', 'Replicates linear cook durations, flat 6-hour walk-in BTU spread, static cook yield ppm, and linear crew-congestion heuristics. Every physics model must strictly beat it.'],
];

const RED_REFUSALS = [
  ['ProbeDetached', 'Thermocouple open-circuit, outside physical [190, 1200] K envelope, or slew > 25 K/s.'],
  ['CameraOccludedBelow70Pct', 'Unoccluded 4K virtual-frustum camera visibility fell below 70% due to steam or hood obstruction.'],
  ['ScaleTareDrift', 'Pre/post digital scale tare drift exceeded allowable 5 g mass uncertainty ceiling.'],
  ['HoldoutLeakageDetected', 'A locked holdout scenario ID appeared in calibration inputs or calibration time window.'],
  ['PeakNormalizedTraceDetected', 'Trace carried peak_normalized=true, non-SI units, or unit-band rescaled Kelvin values.'],
  ['ReceiptTamperDetected', 'Trailing SHA-256 digest of a committed receipt.jsonl record failed verification.'],
];

export async function render(root) {
  const idx = await getJSON('index.json');
  const measures = idx.measures || [];

  root.replaceChildren(
    h(
      'article.method',
      null,
      h(
        'section.hero-intro',
        null,
        h('p.eyebrow', null, 'The Kitchen Ruler · tools/kitchengrade'),
        h('h1', null, 'How commercial kitchen physics is graded'),
        h(
          'p.lede',
          null,
          'Every badge on frankensim.org/kitchen-tests/ is recomputed strictly from raw physical errors in committed SHA-256 receipts. ',
          'Hand-authored badges are ignored, peak-normalized traces are refused, and ungraded families stay honestly ungraded.'
        )
      ),
      disclaimerCallout(),
      h(
        'section.panel',
        null,
        h('h2', null, `Non-waivable scope boundary: ${NON_WAIVABLE_DISCLAIMER}`),
        h(
          'p.small',
          null,
          `Every verification receipt, surrogate pack, and public dashboard page carries ${NON_WAIVABLE_DISCLAIMER}. Thermal cooling durations, pasteurization dwell curves, and holding envelopes are pre-operational engineering screens — never regulatory HACCP certification.`
        )
      ),
      h(
        'section.panel',
        null,
        h('h2', null, 'Qualification ladder (KQ0–KQ4)'),
        h(
          'div.tablewrap',
          null,
          h(
            'table',
            null,
            h('thead', null, h('tr', null, ['Tier', 'Name', 'Executable gate requirement'].map((t) => h('th', null, t)))),
            h(
              'tbody',
              null,
              KQ_TIERS.map(([code, name, desc]) =>
                h('tr', null, h('td.mono', null, h('b', null, code)), h('td', null, h('b', null, name)), h('td', null, desc))
              )
            )
          )
        )
      ),
      h(
        'section.panel',
        null,
        h('h2', null, 'Badge rule & the strict and loose rulers'),
        h(
          'p',
          null,
          'Each physical metric is evaluated against two raw-SI bounds: a strict ruler (the spread of real repeat trials or, for a single published run, the precision its numbers are printed to) and a loose ruler (cross-load / cross-day spread, or the test standard’s uncertainty ceiling). The loose ruler decides pass or fail; the strict ruler separates inside from mixed:'
        ),
        h(
          'ul',
          null,
          h('li', null, chip('inside', 'in'), ' 100% of measured metrics inside BOTH strict and loose rulers, KQ0 conservation passed, all 3 nulls beaten, zero refusals.'),
          h('li', null, chip('mixed', 'near'), ' >= 50% of metrics inside the loose ruler but not every metric inside the strict one (for example, inside a 10% loose ruler and outside a strict ruler set by one run’s printing precision), zero refusals, KQ0 & 3 nulls passed.'),
          h('li', null, chip('off', 'out'), ' < 50% of metrics inside the loose ruler, OR any red grader refusal, OR any KQ0 conservation failure, OR failure to strictly beat all 3 null baselines.'),
          h('li', null, chip('ungraded', 'na'), ' No committed receipt or no repeatability ruler supplied yet.')
        )
      ),
      h(
        'section.panel',
        null,
        h('h2', null, 'Three mandatory null baselines'),
        h(
          'p.small.muted',
          null,
          'A simulation cannot earn a verified grade merely by running: it must strictly beat all three baselines on BOTH primary error and normalized composite error on the exact same physical inputs.'
        ),
        h(
          'div.tablewrap',
          null,
          h(
            'table',
            null,
            h('thead', null, h('tr', null, ['Baseline ID', 'Model', 'What it misses'].map((t) => h('th', null, t)))),
            h(
              'tbody',
              null,
              THREE_NULLS.map(([id, model, miss]) =>
                h('tr', null, h('td.mono', null, h('b', null, id)), h('td', null, model), h('td', null, miss))
              )
            )
          )
        )
      ),
      h(
        'section.panel',
        null,
        h('h2', null, 'Explicit red grader refusals (never hidden)'),
        h(
          'div.tablewrap',
          null,
          h(
            'table',
            null,
            h('thead', null, h('tr', null, ['Refusal code', 'Trigger condition'].map((t) => h('th', null, t)))),
            h(
              'tbody',
              null,
              RED_REFUSALS.map(([code, desc]) =>
                h('tr.refusal-row', null, h('td', null, chip(code, 'refusal')), h('td', null, desc))
              )
            )
          )
        )
      ),
      h(
        'section.panel',
        null,
        h('h2', null, 'Walked ASTM F1521 grading example'),
        h(
          'ol',
          null,
          h('li', null, h('b', null, 'Describe the hardware: '), 'Open-top commercial burner or induction coil + stockpot + water mass in SI cards (zero hardcoded 38% or 87% efficiency constant).'),
          h('li', null, h('b', null, 'Verify KQ0 closure: '), 'Audit relative energy, mass, and CHON elemental residuals <= 1e-9 over the full boil-test window.'),
          h('li', null, h('b', null, 'Compare raw SI traces: '), 'Compute core/surface Kelvin RMSE, recovery time [s], and integrated energy [kWh] without peak normalization.'),
          h('li', null, h('b', null, 'Beat all 3 nulls: '), 'Verify strictly lower error than static-nameplate, lumped-const-h, and fldt-stub-v0 on primary and composite error.'),
          h('li', null, h('b', null, 'Seal receipt: '), 'Emit canonical JSONL receipt with trailing SHA-256 digest into data/kitchens/grades/<family>/receipt.jsonl.')
        )
      ),
      h(
        'section.panel',
        null,
        h('h2', null, 'Current metric pass rates across all graded families'),
        measures.length
          ? h(
              'div.tablewrap',
              null,
              h(
                'table',
                null,
                h('thead', null, h('tr', null, ['Metric', 'Unit', 'Strict inside', 'Loose inside', 'Median loose ratio', 'Missed most by'].map((t) => h('th', null, t)))),
                h(
                  'tbody',
                  null,
                  measures.map((m) =>
                    h(
                      'tr',
                      null,
                      h('td', null, h('b', null, m.label), h('div.small.mono.muted', null, m.name)),
                      h('td.mono', null, m.unit),
                      h('td.num', null, splitBar(m.strict_inside, m.graded - m.strict_inside), ` ${m.strict_inside}/${m.graded}`),
                      h('td.num', null, splitBar(m.loose_inside, m.graded - m.loose_inside), ` ${m.loose_inside}/${m.graded}`),
                      h('td.num', null, fmt.num(m.median_ratio_loose, 2)),
                      h(
                        'td.small.muted',
                        null,
                        Object.entries(m.missed_by || {})
                          .slice(0, 3)
                          .map(([k, n]) => `${k} (${n})`)
                          .join(', ') || 'none'
                      )
                    )
                  )
                )
              )
            )
          : empty('No graded metrics recorded at this git revision yet.')
      )
    )
  );
}
