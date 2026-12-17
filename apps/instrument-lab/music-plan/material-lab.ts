import source from '../../../data/matdb/seed-v1/spruce-sitka-fpl-gtr282/properties.tsv?raw';
import { orthotropicModulus } from './study-physics';

// Read the shipped seed, so display values follow the actual material database.
const scalars = new Map(source.split('\n').flatMap(line => {
  const row = line.split('\t');
  return row[0] === 'scalar' ? [[row[3]!, Number(row[4])] as const] : [];
}));
const el = scalars.get('young_modulus_longitudinal')! * 1e6;
const er = el * scalars.get('er_over_el')!;
const glr = el * scalars.get('glr_over_el')!;
const nu = scalars.get('nu_lr')!;
if (![el, er, glr, nu].every(Number.isFinite) || Math.min(el, er, glr) <= 0) {
  throw new Error('Incomplete Sitka spruce reference data');
}

// Plane stress, engineering shear strain convention. A single independent
// Poisson ratio makes the reference compliance reciprocal; the tabulated
// averages are not represented as a co-characterized specimen tensor.
export function directionalModulus(angle: number): number {
  return orthotropicModulus(angle, el, er, glr, nu);
}

export function mountMaterialLab(): void {
  const input = document.getElementById('grain-angle') as HTMLInputElement;
  const polar = document.getElementById('grain-polar')!;
  const point = (angle: number): [number, number] => {
    const radius = 92 * directionalModulus(angle) / el;
    return [150 + radius * Math.sin(angle), 120 - radius * Math.cos(angle)];
  };
  const path = Array.from({ length: 181 }, (_, i) => {
    const [x, y] = point(i * Math.PI / 90);
    return `${i ? 'L' : 'M'}${x.toFixed(2)},${y.toFixed(2)}`;
  }).join(' ') + ' Z';
  polar.innerHTML = `<g class="polar-grid"><circle cx="150" cy="120" r="92"/><circle cx="150" cy="120" r="46"/><path d="M 150 18 V 222 M 48 120 H 252"/></g><path class="polar-envelope" d="${path}"/><path class="polar-ray" id="polar-ray"/><circle class="polar-point" id="polar-point" r="5"/><text x="150" y="12" text-anchor="middle">L / grain</text><text x="263" y="124">R</text><text x="45" y="235">Radius = E(θ), linear scale</text>`;
  function update(): void {
    const degrees = Number(input.value), angle = degrees * Math.PI / 180;
    const value = directionalModulus(angle), [x, y] = point(angle);
    document.getElementById('grain-angle-value')!.textContent = `${degrees}°`;
    document.getElementById('grain-stiffness')!.textContent = (value / 1e9).toFixed(2);
    document.getElementById('grain-frequency')!.textContent = `${Math.round(100 * Math.sqrt(value / el))}%`;
    document.getElementById('grain-fibres')!.style.transform = `rotate(${degrees}deg)`;
    document.getElementById('polar-ray')!.setAttribute('d', `M 150 120 L ${x} ${y}`);
    document.getElementById('polar-point')!.setAttribute('cx', String(x));
    document.getElementById('polar-point')!.setAttribute('cy', String(y));
  }
  input.addEventListener('input', update);
  update();
}
