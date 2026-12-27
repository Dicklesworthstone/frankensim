// Introductory, lossless reference problems. These are NOT ports of FrankenSim
// solvers and do not predict a complete instrument. SI internally throughout.
// Pipe boundary conditions: UNSW, https://www.phys.unsw.edu.au/jw/pipes.html
// Free–free Euler–Bernoulli beam: cosh(beta) cos(beta) = 1.
import type { Family } from './studies';

export type LessonKind = 'string' | 'tube' | 'membrane' | 'bar' | 'tract';
export type LessonParams = { length: number; mode: number; phase: number; closed: boolean; vowel: 'a' | 'u' };
export type LessonState = { kind: LessonKind; frequency: number; secondary: number[]; equation: string; name: string; boundary: string; shape: Float64Array };
export const SOUND_SPEED = 343; // authored dry-air teaching value, m/s

// Native replay layout from tools/build_data.py::export_viz. Heads have one
// normal coordinate per node; shells retain all three displacement components.
export type ReplayBody = { kind:'head'|'shell'; modes:number; head?:number; frequencies_hz:number[];
  nodes:Float32Array; shapes:Float32Array; tris:Uint32Array; q:Float32Array };

// Sample the closest saved vertex in the undeformed xy plane. Only one row
// of the shape matrix is needed. Match the Float32 mesh accumulation below,
// including downward-positive head coordinates and the shell's rigid mode.
export function replayProbe(body: ReplayBody, x: number, y: number, flexOnly = false) {
  const { nodes, modes, q, shapes } = body;
  const head = body.kind === 'head', stride = head ? 2 : 3, axes = head ? 1 : 3;
  let distance = Infinity, node = 0;
  for (let i = 0; i < nodes.length; i += stride) {
    const d = Math.hypot(nodes[i]! - x, nodes[i + 1]! - y);
    if (d < distance) { distance = d; node = i / stride; }
  }
  const offset = node * modes * axes + axes - 1;
  const values = new Float32Array(q.length / modes);
  let peak = 0;
  for (let f = 0; f < values.length; f++) {
    let z = 0;
    for (let k = 0; k < modes; k++) {
      if (flexOnly && body.frequencies_hz[k] === 0) continue;
      const dz = shapes[offset + k * axes]! * q[f * modes + k]!;
      z = Math.fround(head ? z - dz : z + dz);
    }
    values[f] = z;
    if (Math.abs(z) > Math.abs(values[peak]!)) peak = f;
  }
  return { node, values, peak };
}

export function replayDisplacement(body:ReplayBody,frame:number,out:Float32Array,solo=-1):void {
  const components=body.kind==='head'?1:3,vertices=body.nodes.length/(body.kind==='head'?2:3);
  if(frame<0||!Number.isInteger(frame)||(frame+1)*body.modes>body.q.length||out.length!==vertices*3)throw new RangeError('Replay frame or output shape');
  out.fill(0);
  for(let i=0;i<vertices;i++)for(let k=0;k<body.modes;k++){
    if(solo>=0&&k!==solo)continue;
    if(solo===-2&&body.frequencies_hz[k]===0)continue;
    const q=body.q[frame*body.modes+k]!;
    if(components===1)out[i*3+2]=out[i*3+2]!-body.shapes[i*body.modes+k]!*q;
    else for(let axis=0;axis<3;axis++)out[i*3+axis]!+=body.shapes[(i*body.modes+k)*3+axis]!*q;
  }
}
// Directional uniaxial modulus from reciprocal L-R plane-stress compliance.
// nu is nu_LR; engineering shear strain gives S66 = 1 / G_LR.
export function orthotropicModulus(angle:number,el:number,er:number,g:number,nu:number):number {
  const c=Math.cos(angle),s=Math.sin(angle);
  return 1/(c**4/el+s**4/er+(1/g-2*nu/el)*s**2*c**2);
}
export const TRACT = {
  // Exact transcription of fs-couple/src/tract.rs, Assaneo 2011 Table 2.
  a: { length: .164, diameters: [.0100, .0072, .0062, .0158, .0203, .0248, .0246, .0249, .0284, .0289] },
  u: { length: .174, diameters: [.0123, .0274, .0040, .0164, .0170, .0209, .0179, .0170, .0185, .0204] },
} as const;
export function lessonKind(family: Family): LessonKind {
  if (['piano', 'bowed', 'plucked'].includes(family)) return 'string';
  if (family === 'percussion') return 'membrane';
  if (family === 'bars') return 'bar';
  if (family === 'voice') return 'tract';
  return 'tube';
}
export function defaults(family: Family): LessonParams {
  const kind = lessonKind(family);
  return { length: kind === 'string' ? .65 : kind === 'membrane' ? .1778 : kind === 'bar' ? .35 : .57, mode: 1, phase: 0, closed: family === 'reeds', vowel: 'a' };
}
// J0 is evaluated by its convergent power series on [0, first root].
export function besselJ0(x: number): number {
  let term = 1, sum = 1;
  for (let k = 1; k < 22; k++) { term *= -(x * x) / (4 * k * k); sum += term; }
  return sum;
}

// Lossless pressure/volume-flow transfer matrix, with B/i and C/i real.
// Z is normalized by rho*c; all section ratios are retained. At an open mouth
// p_out = 0, so input resonances (closed glottis) are the roots of D.
function tractMatrix(f: number, vowel: 'a' | 'u'): { b: number; d: number } {
  const chart = TRACT[vowel];
  const angle = 2 * Math.PI * f * chart.length / (SOUND_SPEED * 10);
  const cos = Math.cos(angle), sin = Math.sin(angle);
  let a = 1, b = 0, c = 0, d = 1;
  for (const diameter of chart.diameters) {
    const z = 1 / (Math.PI * (diameter / 2) ** 2);
    const na = a * cos - b * sin / z;
    const nb = a * z * sin + b * cos;
    const nc = c * cos + d * sin / z;
    const nd = d * cos - c * z * sin;
    a = na; b = nb; c = nc; d = nd;
  }
  return { b, d };
}
export function tractResonances(vowel: 'a' | 'u'): number[] {
  const roots: number[] = [];
  let left = 1, previous = tractMatrix(left, vowel).d;
  for (let right = 9; right <= 6000 && roots.length < 3; right += 8) {
    const next = tractMatrix(right, vowel).d;
    if (previous * next < 0) {
      let lo = left, hi = right, sign = previous;
      for (let i = 0; i < 40; i++) {
        const mid = (lo + hi) / 2, value = tractMatrix(mid, vowel).d;
        if (sign * value <= 0) hi = mid;
        else { lo = mid; sign = value; }
      }
      roots.push((lo + hi) / 2);
    }
    left = right; previous = next;
  }
  return roots;
}
const formants = { a: tractResonances('a'), u: tractResonances('u') };

export function computeLesson(family: Family, params: LessonParams): LessonState {
  const kind = lessonKind(family);
  const shape = new Float64Array(97);
  const order = Math.max(1, Math.min(4, Math.round(params.mode)));
  const length = Math.max(.05, params.length);
  let frequency = 0, equation = '', name = '', boundary = '';
  let secondary: number[] = [];
  if (kind === 'string') {
    // Teaching fixture: T=60 N, linear density 1 g/m, pinned endpoints.
    frequency = order / (2 * length) * Math.sqrt(60 / .001);
    equation = 'fₙ = n / (2L) · √(T / μ)'; name = 'Ideal string';
    boundary = 'Pinned ends · T = 60 N · μ = 1 g/m · no bending, losses or body load';
    for (let i = 0; i < shape.length; i++) shape[i] = Math.sin(order * Math.PI * i / 96);
  } else if (kind === 'tube') {
    const harmonic = params.closed ? 2 * order - 1 : order;
    frequency = harmonic * SOUND_SPEED / ((params.closed ? 4 : 2) * length);
    equation = params.closed ? 'fₙ = (2n − 1)c / (4L)' : 'fₙ = nc / (2L)';
    name = 'Ideal tube'; boundary = `${params.closed ? 'Closed–open' : 'Open–open'} · c = 343 m/s · no holes, end correction, flow or loss`;
    for (let i = 0; i < shape.length; i++) shape[i] = params.closed ? Math.cos(harmonic * Math.PI * i / 192) : Math.sin(order * Math.PI * i / 96);
  } else if (kind === 'membrane') {
    frequency = 2.4048255577 / (2 * Math.PI * length) * Math.sqrt(1200 / .25);
    equation = 'f₀₁ = 2.4048 / (2πa) · √(τ / σ)'; name = 'Ideal circular head';
    boundary = 'Fixed rim · τ = 1200 N/m · σ = 0.25 kg/m² · no bending, cavity or loss';
    for (let i = 0; i < shape.length; i++) shape[i] = besselJ0(2.4048255577 * i / 96);
  } else if (kind === 'bar') {
    const beta = 4.7300407449;
    frequency = beta ** 2 / (2 * Math.PI * length ** 2) * .012 * Math.sqrt(69e9 / (12 * 2700));
    equation = 'f₁ = β₁² / (2πL²) · √(EI / ρA)'; name = 'Uniform free–free beam';
    boundary = 'E = 69 GPa · ρ = 2700 kg/m³ · h = 12 mm · no undercut, supports or tube';
    const ratio = (Math.cosh(beta) - Math.cos(beta)) / (Math.sinh(beta) - Math.sin(beta));
    let peak = 0;
    for (let i = 0; i < shape.length; i++) {
      const x = beta * i / 96;
      shape[i] = Math.cosh(x) + Math.cos(x) - ratio * (Math.sinh(x) + Math.sin(x));
      peak = Math.max(peak, Math.abs(shape[i]!));
    }
    for (let i = 0; i < shape.length; i++) shape[i] = shape[i]! / peak;
  } else {
    secondary = formants[params.vowel]; frequency = secondary[0]!;
    equation = 'pᵢ,Qᵢ = Tᵢ(f) · pᵢ₊₁,Qᵢ₊₁'; name = `Ten-tube /${params.vowel}/ tract`;
    boundary = 'Lossless transfer matrices · closed glottis, open lips · no end correction or fold dynamics';
    // Reconstruct a pressure eigenfunction from the open lip boundary upstream.
    const chart = TRACT[params.vowel], dx = chart.length / 10;
    for (let i = 0; i < shape.length; i++) {
      const position = i / 96 * chart.length;
      let p = 0, q = 1;
      for (let section = 9; section >= 0; section--) {
        const span = Math.min(dx, Math.max(0, (section + 1) * dx - position));
        if (span === 0) continue;
        const z = 1 / (Math.PI * (chart.diameters[section]! / 2) ** 2);
        const angle = 2 * Math.PI * frequency * span / SOUND_SPEED;
        const np = p * Math.cos(angle) + z * q * Math.sin(angle);
        q = q * Math.cos(angle) - p * Math.sin(angle) / z; p = np;
      }
      shape[i] = p;
    }
    const peak = Math.max(...shape.map(Math.abs));
    for (let i = 0; i < shape.length; i++) shape[i] = shape[i]! / peak;
  }
  return { kind, frequency, secondary, equation, name, boundary, shape };
}
