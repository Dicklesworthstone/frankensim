// A phrase (scale, double stops, melody, groove, a row of notes): its player, its spectrogram with the notes it asks
// for drawn on it, the measured pitch of every note, and how it was made. Shared by the home gallery and family pages.
import { h, fmt, link, DATA } from '../app.js';
import { Player, controls, phraseRoute, playButton } from '../audio.js';
import { mapFrame, pitchClass, silentCounts, silentShort, unpitched } from '../spectro.js';

export const KIND_LABEL = {
  scale: 'scale', arpeggio: 'arpeggio', slur: 'lip slur', chords: 'chords', melody: 'melody', groove: 'groove',
  vowels: 'vowels', row: 'every note', 'bow-change': 'bow change', 'pressure-change': 'pressure break',
  'pressure-cycle': 'pressure sweep', 'jet-angle': 'jet angle', 'bow-motion': 'bow motion', 'breath-motion': 'breath pressure',
  microphone: 'microphone position', 'jet-drive': 'jet momentum', 'mouth-loss': 'mouth loss', 'breath-release': 'release',
  'jet-length': 'octave slur', 'jet-width': 'lip opening',
  pedal: 'sustain pedal', sostenuto: 'sostenuto', 'silent-keys': 'silent keys', dynamics: 'dynamics',
};

export const FILTERS = [
  ['all', 'All'],
  ['microphone', 'Microphones', ['microphone']],
  ['jet-drive', 'Jet and breath', ['jet-drive', 'mouth-loss', 'breath-release', 'jet-angle', 'jet-length', 'jet-width', 'breath-motion']],
  ['scales', 'Scales and gestures', ['scale', 'arpeggio', 'slur', 'bow-change', 'bow-motion', 'breath-motion', 'pressure-change', 'pressure-cycle', 'jet-angle', 'jet-length', 'jet-width', 'pedal', 'sostenuto', 'dynamics']],
  ['chords', 'Chords', ['chords', 'silent-keys']],
  ['melody', 'Melodies and grooves', ['melody', 'groove']],
  ['rows', 'Rows of notes', ['row', 'vowels']],
];

const players = new Map();

export function phraseKind(p) {
  if (p.flute_exterior) return 'flute exterior';
  if (p.kind === 'jet-width') {
    if (p.timing === 'aim') return 'jet aim';
    if (p.timing === 'repeat') return 'repeated attack';
    if (p.timing === 'entry') return 'breath between notes';
    if (p.timing === 'feedback') return 'jet feedback';
    if (p.timing === 'edge') return 'blowing edge';
    if (p.timing === 'drive' || p.timing === 'rim-drive') return KIND_LABEL['jet-drive'];
    if (p.timing === 'loss') return KIND_LABEL['mouth-loss'];
  }
  return KIND_LABEL[p.kind] || p.kind;
}

export function renderKind(p) {
  const route = phraseRoute(p);
  if (route === 'unknown') return 'Listening only · continuity unverified';
  if (route === 'montage') {
    return p.notes?.some(n => n.continues === true)
      ? 'Joined renders · some beats share a run' : 'Joined note renders';
  }
  if (p.bow_motion) return p.bow_motion.shell
    ? 'Four-string cello · continuous simulation with coupled shell'
    : 'Cello · continuous simulation with one body resonance';
  if (p.piano) return 'Reduced piano · continuous simulation';
  return 'One simulation per performance';
}

export function simulationLabel(p) {
  if (p.flute_exterior) return 'Rigid shell';
  if (p.kind === 'microphone') return 'Off axis';
  if (p.kind === 'jet-drive' || p.timing === 'drive' || p.timing === 'rim-drive') return 'Profile';
  if (p.kind === 'mouth-loss' || p.timing === 'loss') return 'Exposed strip';
  if (p.kind === 'jet-length' && p.timing === 'pressure') return '4 ms';
  if (p.kind === 'jet-length' && p.timing === 'height') return '0.78 mm';
  if (p.kind === 'jet-length' && p.timing === 'played') return 'Moving lips';
  if (p.kind === 'jet-length') return p.timing === 'return' ? 'Longer jet' : 'Together';
  if (p.timing === 'aim') return 'Scaled offset';
  if (p.timing === 'repeat') return 'After G5';
  if (p.timing === 'entry') return 'Trailing air';
  if (p.timing === 'feedback') return 'Acoustic flow';
  if (p.timing === 'edge') return 'Curved edge';
  if (p.kind === 'jet-width' && p.timing === 'sheet') return 'Moving height';
  if (p.kind === 'jet-width' && p.timing === 'shape') return '0.78 mm';
  if (p.kind === 'jet-width' && p.timing === 'area') return 'Moving area';
  if (p.kind === 'jet-width') return 'Width varies';
  if (p.kind === 'breath-release') return 'Long release';
  if (p.player_motion === 'lips') return 'Moving lips';
  if (p.player_motion === 'pressure') return 'Moving breath';
  if (p.breath_vibrato) return p.jet_offset ? 'Turning jet' : 'Vibrato';
  if (p.kind === 'breath-motion') return 'Moving';
  if (p.piano?.controlBoard) return 'Supplied';
  if (p.bow_motion) return 'Bow trace';
  if (p.kind === 'pedal') return 'After A3';
  if (p.kind === 'sostenuto') return 'A3 caught';
  if (p.piano && p.kind === 'dynamics' && p.control_audio) return 'All strings';
  if (p.kind === 'silent-keys') return 'Keys held';
  if (p.fixed_audio) return 'Moving jet';
  if (!p.rest_audio) return 'Simulation';
  return p.kind === 'bow-change' ? 'Bow reversal' : 'After sound';
}

export function comparisonSource(p) {
  const rel = p.control_audio || p.fixed_audio || p.rest_audio;
  if (!rel) return null;
  if (p.flute_exterior) return { rel, label: 'Flat baffle', side: 'sim' };
  if (p.kind === 'microphone') return { rel, label: 'Overhead', side: 'sim' };
  if (p.kind === 'jet-drive' || p.timing === 'drive' || p.timing === 'rim-drive') return { rel, label: 'Lumped', side: 'sim' };
  if (p.kind === 'mouth-loss' || p.timing === 'loss') return { rel, label: 'Jet opening', side: 'sim' };
  if (p.kind === 'jet-length' && p.timing === 'pressure') return { rel, label: 'Frame average', side: 'sim' };
  if (p.kind === 'jet-length' && p.timing === 'height') return { rel, label: '0.98 mm', side: 'sim' };
  if (p.kind === 'jet-length' && p.timing === 'played') return { rel, label: 'Fixed distance', side: 'sim' };
  if (p.kind === 'jet-length' && p.timing === 'return') return { rel, label: 'Direct return', side: 'sim' };
  if (p.kind === 'jet-length') return { rel, label: p.timing === 'early' ? 'Lips early' : 'Lips late', side: 'sim' };
  if (p.timing === 'aim') return { rel, label: '0.29 mm', side: 'sim' };
  if (p.timing === 'repeat') return { rel, label: 'After rest', side: 'sim' };
  if (p.timing === 'entry') return { rel, label: 'Closed gap', side: 'sim' };
  if (p.timing === 'feedback') return { rel, label: 'Full flow', side: 'sim' };
  if (p.timing === 'edge') return { rel, label: 'Straight edge', side: 'sim' };
  if (p.kind === 'jet-width' && p.timing === 'sheet') return { rel, label: '0.778 mm', side: 'sim' };
  if (p.kind === 'jet-width' && p.timing === 'shape') return { rel, label: '0.98 mm', side: 'sim' };
  if (p.kind === 'jet-width' && p.timing === 'area') return { rel, label: 'Fixed area', side: 'sim' };
  if (p.kind === 'jet-width') return { rel, label: 'Fixed width', side: 'sim' };
  if (p.kind === 'breath-release') return { rel, label: 'Short ramp', side: 'sim' };
  if (p.player_motion === 'lips') return { rel, label: 'Fixed lips', side: 'sim' };
  if (p.breath_vibrato && p.jet_offset) return { rel, label: 'Fixed aim', side: 'sim' };
  if (p.kind === 'breath-motion') return { rel, label: 'Steady', side: 'sim' };
  if (p.piano?.controlBoard) return { rel, label: 'Built-in', side: 'sim' };
  if (p.kind === 'sostenuto') return { rel, label: 'Pedal up', side: 'sim' };
  if (p.piano && p.kind === 'dynamics') return { rel, label: 'Una corda', side: 'sim' };
  if (p.bow_motion) {
    const label = { both: 'Steady', speed: 'Fixed speed', station: 'Fixed point',
      constant: 'Constant', lag: 'Delayed point' }[p.bow_motion.held];
    return { rel, label, side: 'sim' };
  }
  const label = p.kind === 'silent-keys' ? 'Keys up' : p.fixed_audio ? 'Fixed jet' : 'After rest';
  return { rel, label, side: 'sim' };
}

export function compareHistory(p) {
  if (phraseRoute(p) !== 'native') return 'Use keys 1 and 2 to switch between the clips.';
  if (p.flute_exterior) {
    const rows = p.flute_exterior.partials;
    const third = rows.find(r => r.partial === 3);
    const hint = 'Switch between the rigid shell (1) and flat baffle (2) at one microphone. The map follows the shell.';
    if (!third || ![third, rows[0]].every(r => r.shell_pa > 0 && r.baffle_pa > 0)) return hint;
    const ratio = key => (20 * Math.log10(third[key] / rows[0][key])).toFixed(1);
    return hint + ` Relative to the fundamental, the third harmonic is ${ratio('shell_pa')} dB with the shell and ${ratio('baffle_pa')} dB with the baffle.`;
  }
  if (p.timing === 'edge') return 'Switch with 1 and 2 on low G. Listen for the octave above it in the tone, then check whether the second note holds until release.';
  if (p.timing === 'entry') return 'Play from Before the break to hear the end of G5. Use Restart to compare the next attacks and check the strongest frequency at 55 ms.';
  if (p.timing === 'feedback') return 'Set the volume on the first octave. Use Restart on each side. Listen for a sustained low note and its jump to the high note, even if the attack is quiet.';
  if (p.timing === 'rim-drive') return 'Use Restart to compare the whistle on each attack. Listen for a low G before the octave jump. Check the pitch as well as the level of the repeat.';
  if (p.timing === 'drive' || p.timing === 'loss') return 'Switch with 1 and 2 at the attack, then compare the tone on low G. Listen for the octave change and check whether it holds until release.';
  if (p.timing === 'repeat') return 'Use the two Restart buttons to compare the attacks at 2.075 seconds. Listen for the high whistle before low G settles. The second take is silent until the restart.';
  if (p.timing === 'aim') return 'Switch with 1 and 2 during the first note. Listen for the brief whistle at the attack, then compare the tone after the lips narrow. Positive jet positions are outside the edge.';
  if (p.kind === 'jet-width' && p.timing === 'sheet') return 'Switch with 1 and 2 as the jet thins. The widths adjust to keep the area matched. Listen for when the pitch changes and how long it holds.';
  if (p.kind === 'jet-width' && p.timing === 'area') return 'Switch with 1 and 2 as the lips narrow at about one second. Listen for a change in loudness or register.';
  if (p.kind === 'jet-width' && p.timing === 'shape') return 'Switch with 1 and 2 at the same point. Listen to the attacks and check whether either take sustains the upper register. The two area curves coincide.'
  if (p.kind === 'jet-length' && p.timing === 'pressure') return 'Switch with 1 and 2 to hear the effect of averaging the breath over a video frame. Compare the attack, the register change and the upper note.';
  if (p.kind === 'jet-length' && p.timing === 'height') return 'Switch with 1 and 2 around 1.25 seconds. Listen for which opening reaches the upper note first. Compare the attacks too.';
  if (p.kind === 'jet-length' && p.timing === 'played') return 'Switch with 1 and 2 as the jet shortens around one second. Listen for a register change on each take.';
  if (p.kind === 'jet-length' && p.timing === 'return') return 'Switch with 1 and 2 just before the pressure dip at 1.55 seconds. Listen for the lower note after the lips return to the same position.';
  if (p.kind === 'jet-width') return 'Switch with 1 and 2 at one gain. Listen for a change in tone or register as the lip opening widens or narrows. The spectrogram follows the changing width.';
  if (p.kind === 'jet-length') return 'Switch with 1 and 2 at one gain. Listen for the octave change and whether the first pitch returns when the player comes back to the same breath and lip position. The spectrogram follows Together.';
  if (p.breath_vibrato && p.jet_offset) return 'Switch with 1 and 2 during the pulse. Both breaths vary together. Listen for changes in brightness and pitch as one jet turns. The two takes share one gain.';
  if (p.jet_offset) return 'Switch jets with 1 and 2. Compare the sound at 0.7 s, when the moving jet points outside, and 1.3 s, when it points just inside. Both play at one gain.';
  if (p.kind === 'microphone') return 'Use 1 and 2 to switch microphones at a shared gain. Listen for changes in brightness and volume as sound from the openings adds or cancels. The spectrogram follows the off-axis microphone.';
  if (p.kind === 'jet-drive') return 'Use 1 and 2 to switch jet models at the same gain. Listen to the attack and upper harmonics. The spectrogram follows the integrated profile.';
  if (p.kind === 'mouth-loss') return 'Use 1 and 2 to switch between openings at the same gain. Listen for a change of register as the note starts. The spectrogram follows the exposed strip.';
  if (p.kind === 'breath-release') return 'Switch with 1 and 2 just before the pressure falls. Listen for the last change of pitch and the air left in the sound as the player stops.';
  if (p.player_motion === 'lips') return 'Switch with 1 and 2 from 0.28 to 0.70 seconds. Listen for a change in tone as the lips move at the same breath pressure in both takes.';
  if (p.player_motion === 'pressure') return 'Switch with 1 and 2 from 0.28 to 0.70 seconds. Listen for the response to the rise in pressure near the end of the note.';
  if (p.breath_vibrato) return 'Switch with 1 and 2 after 0.4 seconds. Follow the pressure peaks. Does the pitch move, the tone brighten, or the note jump an octave? Both clips share one gain.'
  if (p.kind === 'breath-motion') return 'Switch with 1 and 2 during the held note. Listen for changes in pitch and brightness as the breath varies. Both clips share one gain. The spectrogram follows the moving breath.';
  if (p.piano?.controlBoard) return 'Use 1 and 2 to switch soundboards during the same scale. Listen for changes in attack and decay from note to note. The spectrogram and note table follow the supplied board.';
  if (p.bow_motion) return 'Use 1 and 2 to switch between two simulations at the same gain. Listen from 0.3 s for changes in the swell. The spectrogram follows the first run.';
  if (p.kind === 'pedal') return 'Switch with keys 1 and 2 as E4 starts at 1 s. Listen for the earlier A3 under the new note. Both runs use the same pedal position and gain. The spectrogram follows the first run.';
  if (p.kind === 'sostenuto') return 'Switch with keys 1 and 2 after E4 lifts at 1.80 s. Listen for A3 continuing alone until the middle pedal lifts. Both runs share a gain. The spectrogram follows the first run.';
  if (p.piano && p.kind === 'dynamics') return 'Switch with keys 1 and 2 to compare the same three hammer speeds at one gain. Listen to the attack and the beating as the strings ring. The spectrogram and note table follow the unshifted hammer.';
  if (p.kind === 'silent-keys') return 'Switch with keys 1 and 2 after the bass key lifts at 0.32 s. Listen for strings ringing through the soundboard before the chord is struck. Both clips share a gain. The spectrogram follows the held keys.';
  if (p.fixed_audio) return 'Use keys 1 and 2 to switch between the moving and fixed jet at the same gain. Listen from 0.4 s for changes in tone as the jet turns. The spectrogram shows the moving jet.';
  if (!p.notes?.[1]) return 'Use keys 1 and 2 to switch between the clips.';
  const { note, at } = p.notes[1];
  return `Switch with keys 1 and 2 to compare both simulations at the same gain. Listen for ${note} at ${at} s. The spectrogram and note table show “${simulationLabel(p)}”.`;
}

/** One player per phrase, shared by every view that shows it (so a card and its page stay in step). */
export function phrasePlayer(p, familyTitle) {
  if (!players.has(p.id)) {
    const sources = [{ rel: p.audio, label: simulationLabel(p), side: 'sim' }];
    const comparison = comparisonSource(p);
    if (comparison) sources.push(comparison);
    else if (p.real && p.real.audio) sources.push({ rel: p.real.audio, label: 'Recording', side: 'real' });
    else if (p.ref && p.ref.audio) sources.push({ rel: p.ref.audio, label: 'Real notes', side: 'real' });
    players.set(p.id, new Player(sources, { title: p.title, sub: `${familyTitle || p.family} · ${phraseKind(p)}`, duration: p.duration_s }));
  }
  return players.get(p.id);
}

/** Pitch verdict counts for a phrase's notes that have a target. */
export function pitchTally(p) {
  const t = { in: 0, near: 0, out: 0, refused: 0 };
  // A double stop has no single pitch to check, so a refused chord is silent, not a wrong note.
  const checked = p.kind !== 'chords';
  for (const n of p.notes || []) {
    const c = pitchClass(n);
    if (c === 'refused') {  // asked for and not played: a miss, counted among the wrong notes and named apart
      if (checked) t.out += 1;
      t.refused += 1;
    } else if (c !== 'none') t[c] += 1;
  }
  return t;
}

function centsText(n) {
  if (n.refused) return silentShort(n);
  if (unpitched(n)) return 'no steady pitch';
  if (n.cents === null || n.cents === undefined) return n.f0_hz ? `${fmt.num(n.f0_hz, 0)} Hz` : '–';
  const c = Math.round(n.cents);
  if (Math.abs(c) >= 600) {
    const semis = Math.round(c / 100);
    return `${semis > 0 ? '+' : '−'}${Math.abs(semis)} st`;
  }
  return `${c > 0 ? '+' : c < 0 ? '−' : '±'}${Math.abs(c)}¢`;
}

function when(iso) {
  return h('time', { datetime: iso, title: `${iso} UTC` }, fmt.datetime(iso));
}

/** When the phrase's audio was rendered, from which commit. A row of test pages gives the range of its notes' renders; a phrase
 * made before dates were kept says only that it is older than the first phrase build that still holds it. */
export function phraseStamp(p) {
  const t = p.rendered_utc;
  if (!t && !p.rendered_before_utc) return null;
  const sha = /^[0-9a-f]{7,}/.exec(String(p.git_sha || ''));
  return h('div.renderstamp', null, h('div.when', null,
    h('span.label', null, t ? 'Latest render' : 'Older render'),
    t ? [p.rendered_from_utc && p.rendered_from_utc !== t ? [when(p.rendered_from_utc), ' to '] : null, when(t)]
      : ['before ', when(p.rendered_before_utc)],
    sha ? h('span.sha', null, sha[0].slice(0, 9)) : null));
}

/** A gallery card: the phrase's map as a thumbnail you can play in place, and a link to its page. */
export function phraseCard(p, familyTitle) {
  const player = phrasePlayer(p, familyTitle);
  const img = h('img', { src: DATA + p.map, alt: `Spectrogram of ${p.title}`, loading: 'lazy', decoding: 'async' });
  const head = h('div.playhead');
  const thumb = h('div.thumb', null, img, head, playButton(player, { small: true, label: p.title }),
    h('span.dur', null, `${fmt.num(p.duration_s, 0)} s`));
  thumb.addEventListener('click', () => player.toggle());
  const t = pitchTally(p);
  const total = t.in + t.near + t.out;
  const page = link('p', p.id);
  const card = h('article.pcard', null, thumb,
    h('div.body', null,
      h('div.fam', null, h('b', null, familyTitle || p.family), h('span.chip.kind', null, phraseKind(p))),
      h('h3', null, h('a', { href: page }, p.title)),
      h('div.pitchline', null, renderKind(p)),
      total
        ? h('div.pitchline', null, h('span.pitchdots', { 'aria-hidden': 'true' }, (p.notes || []).filter(n => pitchClass(n) !== 'none').slice(0, 24).map(n => h(`i.${pitchClass(n)}`))),
          h('span', null, t.in === total ? `all ${total} notes in tune` : `${t.in} of ${total} in tune${t.out - t.refused ? `, ${t.out - t.refused} wrong` : ''}${t.refused ? `, ${silentCounts(p.notes).join(', ')}` : ''}`))
        : p.notes?.length ? h('div.pitchline', null, fmt.plural(p.notes.length, p.kind === 'chords' ? 'chord' : 'part'),
          t.refused ? `, ${silentCounts(p.notes).join(', ')}` : '') : null,
      p.rendered_utc || p.rendered_before_utc
        ? h('div.pitchline', null, h('span', null, p.rendered_utc ? 'Rendered ' : 'Rendered before ', fmt.datetime(p.rendered_utc || p.rendered_before_utc)))
        : null,
      h('a.open', { href: page, 'aria-label': `Full analysis of ${p.title}` },
        h('span', null, p.real || p.ref ? 'Compare with the real one' : 'Full analysis'), h('span.arrow', { 'aria-hidden': 'true' }, '→'))));
  player.on(q => {
    card.classList.toggle('playing', q.playing);
    head.style.left = `${(100 * Math.min(q.position, p.duration_s)) / p.duration_s}%`;
    head.style.opacity = q.playing || q.position > 0 ? '1' : '0';
  }, card);
  return card;
}

/** The full phrase view: transport, map(s) with note overlays, the note strip, the pitch summary and the method. */
export function phraseStage(p, familyTitle) {
  const player = phrasePlayer(p, familyTitle);
  player.load().catch(() => {});
  const fig = { fLo: p.f_lo_hz, fHi: p.f_hi_hz, duration: p.duration_s, player };
  const maps = h('div.maps', null,
    mapFrame(h('img', { src: DATA + p.map, alt: `Spectrogram of the simulation: ${p.title}` }), { ...fig, notes: p.notes, label: simulationLabel(p), side: 'sim', tall: true }));
  if (p.real && p.real.map) {
    maps.append(mapFrame(h('img', { src: DATA + p.real.map, alt: `Spectrogram of the recording: ${p.title}` }),
      { ...fig, duration: p.real.duration_s || p.duration_s, label: 'Recording', side: 'real', tall: true }));
  }
  const notes = p.notes || [];
  const strip = notes.length ? h('div.notestrip', { role: 'group', 'aria-label': 'Notes and their measured pitch; each plays from its start' }, notes.map(n => {
    const c = pitchClass(n);
    const chip = h(`button.nchip.${c}`, { type: 'button', title: noteTitle(n), 'aria-label': `${noteTitle(n)}: ${centsText(n)}` },
      h('b', null, n.note), h('span', null, centsText(n)));
    chip.addEventListener('click', () => player.load().then(() => { player.seek(n.at); player.play(); }, () => {}));
    return chip;
  })) : null;
  if (strip) {
    const chips = [...strip.children];
    let last = -1;
    player.on(q => {
      const i = q.playing || q.position ? notes.findIndex(n => q.position >= n.at && q.position < n.at + n.dur) : -1;
      if (i === last) return;
      if (last >= 0 && chips[last]) chips[last].classList.remove('now');
      if (i >= 0 && chips[i]) {
        chips[i].classList.add('now');
        if (q.playing) {
          // keep the sounding note in view by scrolling the strip itself, never the page under the reader
          const c = chips[i].getBoundingClientRect();
          const s = strip.getBoundingClientRect();
          if (c.left < s.left || c.right > s.right) strip.scrollLeft += c.left - s.left - (s.width - c.width) / 2;
        }
      }
      last = i;
    }, strip);
  }
  const t = pitchTally(p);
  const total = t.in + t.near + t.out;
  const legend = h('div.legendrow', null,
    notes.some(n => n.target_hz) ? [
      h('span', null, h('i.c-in'), 'note asked for, played within 10¢'),
      h('span', null, h('i.c-near'), 'within 50¢'),
      h('span', null, h('i.c-out'), 'further off'),
      notes.some(n => pitchClass(n) === 'out') ? h('span', null, h('i.solid.c-out'), 'where it actually sounds') : null,
      notes.some(n => n.refused) ? h('span', null, h('i.c-refused'), 'silent: not played') : null,
    ] : null,
    p.real ? [h('span', null, h('span.sw.sim'), 'simulation'), h('span', null, h('span.sw.real'), 'recording')] : null);
  const summary = total ? h('p.pitchsum', null,
    h('b', null, t.in === total ? `Every note in tune (within 10 cents)` : `${t.in} of ${total} notes within 10 cents`),
    t.near ? h('span', null, `${t.near} within 50`) : null, t.out - t.refused ? h('span', null, `${t.out - t.refused} further off`) : null,
    t.refused ? h('span', null, silentCounts(notes).join(', ')) : null,
    h('a', { href: '#/method' }, 'how pitch is measured')) : null;
  const how = h('div.howbox', null,
    h('div', null, h('h4', null, 'How it was made'),
      h('b', null, renderKind(p)),
      h('p', null, p.how || '')),
    h('div', null, h('h4', null, 'What to listen for'), listenFor(p)));
  return h('div.stage', null,
    h('div.detailhead', null, h('h2', null, p.title), h('span.chip.kind', null, phraseKind(p))),
    phraseStamp(p),
    summary,
    controls(player, { keys: Boolean(p.real || p.ref || comparisonSource(p)) }),
    maps, legend, strip, how);
}

function noteTitle(n) {
  const parts = [n.note];
  if (n.hammer_m_s) parts.push(`hammer at ${n.hammer_m_s} m/s`);
  if (n.string) parts.push(`on the ${n.string} string${n.semitones ? `, stopped ${n.semitones} semitone${n.semitones > 1 ? 's' : ''} up` : ' (open)'}`);
  if (n.target_hz) parts.push(`asked for ${fmt.num(n.target_hz, 1)} Hz`);
  if (n.refused) parts.push(`not played: ${n.refused}`);
  else if (unpitched(n)) parts.push('no steady pitch: the waveform never settles into one period');
  else if (n.f0_hz) parts.push(`sounds ${fmt.num(n.f0_hz, 1)} Hz`);
  if (n.octave_check) parts.push(`(${n.octave_check})`);
  if (n.harmonic_check) parts.push(`(${n.harmonic_check})`);
  return parts.join(' · ');
}

function listenFor(p) {
  if (comparisonSource(p)) return h('p', null, compareHistory(p));
  if (p.kind === 'dynamics') return h('p', null, 'Listen for changes in the attack and brightness as the same hammer strikes faster.');
  if (p.kind === 'pressure-cycle') return h('p', null, 'Listen for a jump in pitch. Does it reverse at the same pressure as the breath eases? The note name identifies the fingering.');
  const notes = p.notes || [];
  const t = pitchTally(p);
  const total = t.in + t.near + t.out;
  const out = [];
  if (p.real) out.push(h('p', null, 'Switch between the simulation and the recording while it plays (keys 1 and 2): the playhead stays put, so you hear the same moment of both.'));
  if (total && t.in === total) out.push(h('p', null, 'The pitch is right throughout; listen instead for the tone: how each note starts, how bright it is, and what the body adds.'));
  const worst = notes.filter(n => pitchClass(n) === 'out');
  if (worst.length) {
    out.push(h('p', null, `${worst.length} note${worst.length > 1 ? 's' : ''} land${worst.length > 1 ? '' : 's'} more than 50 cents from the note asked for (${worst.slice(0, 5).map(n => `${n.note} ${centsText(n)}`).join(', ')}${worst.length > 5 ? ', …' : ''}). On the map, the solid line sits where it actually sounds.`));
  }
  const refused = notes.filter(n => n.refused);
  if (refused.length) {
    out.push(h('p', null, `${refused.map(n => n.note).join(', ')}: silent. The solver refused ${refused.length > 1 ? 'these notes' : 'this note'} part way through ${refused.length > 1 ? 'their renders' : 'its render'} rather than return a wrong answer: `,
      refused.map((n, i) => [i ? '; ' : '', h('code', null, n.refused)]), '.'));
  }
  if ((p.family === 'double-bass' || p.family === 'cello') && t.out) {
    out.push(h('p', null, 'Short notes on the lowest strings do not settle into a steady tone in this model: the body\'s single resonance near 280 Hz takes over. Longer notes do settle.'));
  }
  if (!out.length) out.push(h('p', null, 'Listen for changes in tone as one note gives way to the next.'));
  return out;
}
