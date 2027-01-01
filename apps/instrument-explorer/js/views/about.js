// About: what the badges and measures mean, where every number comes from, and how to rebuild.
import { h, badge, BADGES } from '../app.js';

export function title() {
  return 'About';
}

export async function render(root) {
  root.replaceChildren(h('article.about', null,
    h('h1', null, 'About this explorer'),
    h('p', null, 'FrankenSim computes instrument sounds from geometry, material properties and motion. This explorer puts those renders next to recordings and shows how each instrument was tested.'),
    h('h2', null, 'Where the sound comes from'),
    h('p', null, 'In a continuous performance the simulation carries its state across notes. A fade between separate renders can sound smooth even though the previous note’s vibration never reached the next simulation. “Listening only” means the phrase data leaves continuity unverified. You can still compare pitches and hear the clip.'),
    h('div.tablewrap', null, h('table.claims', null,
      h('thead', null, h('tr', null, h('th', null, 'Part'), h('th', null, 'Origin'), h('th', null, 'Where'))),
      h('tbody', null, [
        ['Planned notes', 'music_render (fs-couple) runs one note or a whole gesture. Repeated whistle notes share a run until the fingering changes.', 'tools/phrases/phrases.py'],
        ['Trumpet', 'Continuous performances vary mouth pressure and lip pre-stress during the run. Other examples join separate holds.', 'tools/phrases/phrasekit.py'],
        ['Piano controls', 'The reduced Instrument Lab piano plays the score continuously. Splice fades between takes. Restart cuts to a fresh piano.', 'tools/phrases/piano.mjs, js/audio.js'],
        ['Drum kit', 'The two-bar groove mixes separately simulated strokes. The live kit in Instrument Lab uses recording-fitted presets by default unless packs are imported.', 'apps/instrument-lab'],
        ['Joins between separately rendered notes (detaché, tongued, cut, legato)', 'The phrase builder places each render at its written onset with a 30–80 ms fade or crossfade. Detaché shortens a string rigidly without a finger.', 'tools/phrases/phrasekit.py (HOW)'],
        ['Phrase playback level', 'Each phrase or matched pair shares a gain that sets the peak to −1 dBFS.', 'tools/phrases/phrasekit.py'],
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
    h('p', null, 'The only recordings in the repository are ten short clarinet excerpts (MIPCAT, CC BY 4.0), beside the descriptions they were measured for. The University of Iowa Musical Instrument Samples are free to use without restriction. Recordings under CC BY are played with their credit, shown in each instrument\'s References section. Recordings whose licence does not allow redistribution (YouTube videos under the standard licence) were used only to grade: they are listed with their source link and are not played here.'),
    h('h2', null, 'Rebuilding'),
    h('pre', null, 'apps/instrument-explorer/tools/sync.sh           # mirror renders, grades and recordings\npython3 apps/instrument-explorer/tools/build.py  # build the site data\npython3 apps/instrument-explorer/tools/serve.py  # http://localhost:8742')));
}
