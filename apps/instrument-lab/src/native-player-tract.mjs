// Convert source dimensions to native card records. The native solver alone
// realizes the viscothermal airway and checks the coupled pressure boundary.
const REED = 'frankensim-reed-performance-v1';
const DG = 'frankensim-material-modal-dg-valve-v1';

const positive = (v) => Number.isFinite(v) && v > 0;

export function measuredTracts(tsv) {
  const rows = tsv.trimEnd().split(/\r?\n/).map(line => line.split('\t'));
  const data = rows.filter(([key]) => !key.startsWith('#'));
  const [header, ...areas] = data;
  const names = header.slice(1);
  const lengths = rows.filter(([key]) => key === '# tract_length_cm');
  if (header[0] !== 'section' || names.length !== 12 || new Set(names).size !== names.length
      || !names.every(n => /^[AB]_(short|long)_(low|mid|high)$/.test(n))
      || lengths.length !== 1 || lengths[0].length !== header.length || areas.length !== 40
      || areas.some((row, i) => row[0] !== String(i + 1) || row.length !== header.length))
    throw new Error('Invalid Kaburagi area-function table or tract-length row.');

  const glottides = new Map();
  for (const [key, posture, length, area, ...extra] of rows) {
    if (key !== '# glottis') continue;
    if (!names.includes(posture) || !positive(Number(length)) || !positive(Number(area))
        || extra.length || glottides.has(posture[0]))
      throw new Error('Invalid participant glottis measurement.');
    glottides.set(posture[0], {posture, lengthM:Number(length) * 0.01, areaM2:Number(area) * 1e-4});
  }
  return names.map((name, i) => {
    const lengthM = Number(lengths[0][i + 1]) * 0.01;
    // The study counts from the glottis; the native source counts from the valve.
    const areasM2 = areas.map(row => Number(row[i + 1]) * 1e-4).reverse();
    const glottis = glottides.get(name[0]);
    if (!positive(lengthM) || !areasM2.every(positive) || !glottis)
      throw new Error('Invalid measured tract dimensions for ' + name);
    return {name, lengthM, areasM2, glottis};
  });
}

export function supportsMeasuredTract(source) {
  const header = source.slice(0, 80).split(/\r?\n/, 1)[0];
  return header === REED || header === DG;
}

/** Replace only the native tract geometry and explicitly selected pressure
 * reference. Existing wall and downstream airway-tree declarations survive. */
export function applyMeasuredTract(source, profile, pressure, includeGlottis) {
  if (!supportsMeasuredTract(source)) throw new Error('Select a reed or material-modal DG performance.');
  const lines = source.split('\n');
  const end = lines.findIndex(line => line.trimEnd() === 'schedule');
  if (end < 0) throw new Error('Missing native schedule delimiter.');
  const keys = lines.slice(0, end).map(line => line.trim().split(/[ \t\f]+/, 1)[0]);
  const dg = keys[0] === DG;
  const supply = keys.indexOf('supply');
  if (dg && (keys.includes('upstream_tract') || keys.includes('finite_gas')
      || (supply >= 0 && lines[supply].trim().split(/[ \t\f]+/)[1] !== 'none')))
    throw new Error('The native player tract cannot share a valve with an upstream DG tract, fixed supply passage, or finite-gas coupling.');
  // In DG the player precedes supply and slit_length. A reed card ends its
  // physical declarations with compile_limits immediately after the tract.
  const anchor = dg ? (supply >= 0 ? 'supply' : 'slit_length') : 'compile_limits';
  const at = keys.indexOf(anchor);
  if (at < 0 || keys.lastIndexOf(anchor) !== at)
    throw new Error('Expected one native ' + anchor + ' row.');
  let start = keys.indexOf('player_tract'), stop;
  if (start >= 0) {
    stop = start + 1;
    while (keys[stop] === 'player_tract_section') stop++;
    let rest = stop;
    if (keys[rest] === 'player_tract_wall') rest++;
    if (keys[rest] === 'player_airway') rest++;
    if (stop === start + 1 || rest !== at
        || keys.some((k, i) => (k.startsWith('player_tract') || k === 'player_airway') && (i < start || i >= rest)))
      throw new Error('The existing player tract must be one complete block in its native position.');
  } else {
    if (keys.some(k => k.startsWith('player_tract') || k === 'player_airway'))
      throw new Error('A player tract section, wall or airway is missing its header.');
    start = stop = at;
  }
  let reference;
  if (pressure.kind === 'existing' && start !== stop) reference = lines[start].trimEnd();
  else if (pressure.kind === 'lung') reference = 'player_tract lung';
  else if (pressure.kind === 'mouth' && positive(pressure.tauS))
    reference = 'player_tract mouth ' + pressure.tauS;
  else throw new Error('Choose where the pressure gesture acts. Mouth pressure needs a positive regulation time.');
  const section = (l, a) => 'player_tract_section ' + l + ' ' + a;
  const records = [reference, ...profile.areasM2.map(a => section(profile.lengthM / profile.areasM2.length, a))];
  if (includeGlottis) records.push(section(profile.glottis.lengthM, profile.glottis.areaM2));
  const cr = lines[start].endsWith('\r') ? '\r' : '';
  lines.splice(start, stop - start, ...records.map(row => row + cr));
  return lines.join('\n');
}
