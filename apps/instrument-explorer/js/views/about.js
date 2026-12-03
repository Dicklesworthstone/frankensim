// About: what the badges and measures mean, where every number comes from, and how to rebuild.
import { h, badge, BADGES } from '../app.js';

export function title() {
  return 'About';
}

export async function render(root) {
  root.replaceChildren(h('article.about', null,
    h('h1', null, 'About this explorer'),
    h('p', null, 'FrankenSim renders musical instruments from physical models: geometry, material cards, gas state and coupled dynamics. Nothing is sampled, and each part below states whether it comes from a core physics solve, a continuous lab render, or scripted phrase assembly. This explorer puts those renders next to real recordings of the same notes, with the grading, the qualification work and the history behind them.'),
    h('h2', null, 'Where the sound comes from'),
    h('div.tablewrap', null, h('table.claims', null,
      h('thead', null, h('tr', null, h('th', null, 'Part'), h('th', null, 'Origin'), h('th', null, 'Where'))),
      h('tbody', null, [
        ['Each note of a planned phrase', 'Core solve — individual music_render job (fs-couple) on the committed instrument description', 'tools/phrases/phrases.py'],
        ['Trumpet phrases', 'Core solve — single continuous render where mouth pressure and lip pre-stress evolve inside the simulation', 'tools/phrases/phrasekit.py (native)'],
        ['Piano and kit phrases', 'Continuous renders from Instrument Lab (see its origin table; live kit defaults to recording-fitted presets unless packs are imported)', 'apps/instrument-lab'],
        ['Joins between separately rendered notes (detaché, tongued, cut, legato)', 'Scripted — notes placed at written onset times with 30–80 ms fades or crossfades; detaché shortens a string rigidly without a finger', 'tools/phrases/phrasekit.py (HOW)'],
        ['Phrase playback level', 'Scripted — each phrase is scaled to a −1 dBFS peak', 'tools/phrases/phrasekit.py'],
        ['Measured pitch, spectrograms, grades & badges', 'Measured on rendered audio and reference recordings', 'tools/phrases/pitchlib.py, tools/build.py'],
      ].map(([part, origin, where]) => h('tr', null, h('td', null, part), h('td', null, origin), h('td.mono', null, where)))))),
    h('h2', null, 'What the badges mean'),
    h('ul.badgelist', null, Object.keys(BADGES).map(b => h('li', null, badge(b), ' ', {
      close: 'every graded measure of every graded note is inside the spread between real recordings.',
      mixed: 'at least half of the graded measures are inside, on both the loose and the same-note ruler.',
      off: 'fewer than half of the graded measures are inside.',
      listening: 'renders exist, but there is no recording of the same note to grade them against (recorder, tin whistle, pan pipes).',
      ungraded: 'renders exist but none is graded: the grader refused them (wrong note, no signal) or they are work in progress.',
      none: 'nothing has been rendered yet; the recordings the grader holds are listed.',
    }[b]))),
    h('h2', null, 'How a note is graded'),
    h('p', null, 'The grader (instrgrade decompose) aligns the render with a University of Iowa recording of the same note and dynamic, matches their loudness, and measures 15 or 16 differences: spectral and envelope distances, spectrogram and scalogram differences, partial frequencies and levels, inharmonicity, odd/even balance, noise, attack, brightness and its motion, and decay for struck and plucked strings. The ruler for each measure is how far real recordings of the instrument differ from each other on that measure: another dynamic, another take, the neighbouring notes. A measure is inside when the render is no further from the recording than the largest of those real-vs-real distances; the strict ruler uses only the same note. As a check of the rulers, recordings from a second library (TinySOL) are scored the same way; most of them fall inside.'),
    h('p', null, 'Inside the ruler is necessary, not sufficient: a render can pass every measure and still sound synthetic. Blind listening (Q4) is the gate that answers that, and the blind test on each Listen page is a private version of it.'),
    h('h2', null, 'Where the data comes from'),
    h('ul', null,
      h('li', null, 'Renders, recordings at the grading segment, spectrogram and scalogram images and grades: the grading tree on the analysis host (frankensim.instrument-pair.v1), mirrored by tools/sync.sh. Earlier gradings of a note are kept and shown under History.'),
      h('li', null, 'Family descriptions, the reference screening, the parameter provenance and specimen-mismatch table (data/instruments/provenance-table.json), the physics claims register, the violin body-mode tables and the bow sweeps: files committed to the repository, read at origin/main (never the shared working tree).'),
      h('li', null, 'Milestones, bead closes and progress: the beads tracker export. Timelines: git history of origin/main.'),
      h('li', null, 'Work in progress (drum renders, the assembled violin): renders by lanes that have not been committed or graded yet. They are labelled as such.')),
    h('h2', null, 'Licences'),
    h('p', null, 'No recording is ever committed to the repository. The University of Iowa Musical Instrument Samples are free to use without restriction. Recordings under CC BY are played with their credit, shown in each instrument\'s References section. Recordings whose licence does not allow redistribution (YouTube videos under the standard licence) were used only to grade: they are listed with their source link and are not played here.'),
    h('h2', null, 'Rebuilding'),
    h('pre', null, 'apps/instrument-explorer/tools/sync.sh           # mirror renders, grades and recordings\npython3 apps/instrument-explorer/tools/build.py  # build the site data\npython3 apps/instrument-explorer/tools/serve.py  # http://localhost:8742')));
}
