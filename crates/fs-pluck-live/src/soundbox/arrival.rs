//! Delayed pressure from a moving surface. Each ray retains the two
//! residues of each damped mode. Its finite onset correction is driven
//! by changes in generalized force. Neither path drives the mechanics.
use super::{BLOCK, CHANNELS, DETAIL, LOADS, M, dot};

const RANK: usize = 8;
const BASIS: usize = RANK * LOADS;
const POLES: usize = 2 * M;
const RAYS: usize = 3 * (1 + POLES);

// Long specular paths use a 16 kHz quadrature. Each field ends in one
// delayed observation of the actual modes, so weakly damped structures
// can keep radiating for longer than the flight budget.
const PORTS: usize = 6;
const TICKS: [usize; 2] = [3328, 7136];
const STEP: usize = 3;
const WIDTH: usize = 29;
const MEMORY: usize = STEP * WIDTH;
const FILTER: usize = MEMORY - 2;
const DRIVE: usize = PORTS + TICKS.len();
const DIRECT: usize = RAYS + BASIS + 3 * 3 * 480;
const WINDOW: usize = DIRECT + PORTS * LOADS;
const RESIDUE: usize = WINDOW + FILTER;
const KERNEL: usize = RESIDUE + POLES * TICKS.len();
pub(super) const CARD: usize = KERNEL + PORTS * (TICKS[0] + TICKS[1]);
pub(super) const STATE: usize =
    RANK + PORTS + 3 * 513 + 1 + DRIVE * MEMORY + TICKS[0] + TICKS[1] + 2 * (1 + WIDTH);

#[derive(Default)]
struct Room {
    wave: Vec<f64>,
    head: usize,
    pressure: [f64; WIDTH],
}

impl Room {
    fn emit(&mut self, taps: &[f64], input: &[f64], tail: f64) -> f64 {
        // Clock the delay line only on grid points, in emission order.
        let n = self.wave.len();
        let (before, after) = self.wave.split_at_mut(self.head);
        for (row, &x) in taps.chunks_exact(n).zip(input) {
            let (a, b) = row.split_at(after.len());
            for (y, k) in after.iter_mut().zip(a) {
                *y += x * k;
            }
            for (y, k) in before.iter_mut().zip(b) {
                *y += x * k;
            }
        }
        // Analysis and synthesis each take 14 ticks of travel time.
        self.wave[(self.head + n - (WIDTH - 1)) % n] += tail;
        let next = std::mem::take(&mut self.wave[self.head]);
        self.head = (self.head + 1) % n;
        next
    }
}

#[derive(Default)]
struct Reflections {
    rooms: [Room; 2],
    history: Vec<[f64; MEMORY]>,
    tick: usize,
}

impl Reflections {
    fn clear(&mut self) {
        self.tick = 0;
        self.history.resize(DRIVE, [0.; MEMORY]);
        self.history.fill([0.; MEMORY]);
        for (room, n) in self.rooms.iter_mut().zip(TICKS) {
            room.head = 0;
            room.pressure.fill(0.);
            room.wave.resize(n, 0.);
            room.wave.fill(0.);
        }
    }

    fn sample(&mut self, card: &[f64], input: &[[f64; BLOCK]], frame: usize) -> [f64; 2] {
        let pos = MEMORY - 1 - self.tick;
        let coarse = pos / STEP;
        let phase = self.tick % STEP;
        self.tick = (self.tick + 1) % MEMORY;
        for (x, col) in self.history.iter_mut().zip(&input[POLES + RANK..]) {
            x[pos] = col[frame];
        }
        for (x, weights) in self.history[PORTS..]
            .iter_mut()
            .zip(card[RESIDUE..KERNEL].chunks_exact(POLES))
        {
            x[pos] = weights.iter().zip(input).map(|(k, v)| k * v[frame]).sum();
        }
        let window = &card[WINDOW..RESIDUE];
        if phase == 0 {
            let drive: [f64; DRIVE] = std::array::from_fn(|i| {
                let (a, b) = self.history[i].split_at(pos);
                window
                    .iter()
                    .zip(b.iter().chain(a))
                    .map(|(k, x)| k * x)
                    .sum()
            });
            let mut taps = &card[KERNEL..];
            for (room, &tail) in self.rooms.iter_mut().zip(&drive[PORTS..]) {
                let (field, next) = taps.split_at(PORTS * room.wave.len());
                taps = next;
                room.pressure[coarse] = room.emit(field, &drive[..PORTS], tail);
            }
        }
        self.rooms.each_ref().map(|room| {
            let (a, b) = room.pressure.split_at(coarse);
            STEP as f64
                * window[phase..]
                    .iter()
                    .step_by(STEP)
                    .zip(b.iter().chain(a))
                    .map(|(k, x)| k * x)
                    .sum::<f64>()
        })
    }
}

struct Term {
    delay: usize,
    column: usize,
    gain: f64,
}

#[derive(Default)]
struct Field {
    terms: Vec<Term>,
    queue: Vec<f64>,
    head: usize,
}

fn index(value: f64, limit: usize) -> Option<usize> {
    (value.fract() == 0. && (0.0..limit as f64).contains(&value)).then_some(value as usize)
}

impl Field {
    // All modes on a ray have the same delay. Load the destination
    // once for four consecutive terms, retaining their summation order.
    #[inline]
    fn accumulate(out: &mut [f64], input: &[[f64; BLOCK]], offset: usize, terms: &[Term]) {
        let (groups, rest) = terms.as_chunks::<4>();
        let range = offset..offset + out.len();
        for [a, b, c, d] in groups {
            let aa = &input[a.column][range.clone()];
            let bb = &input[b.column][range.clone()];
            let cc = &input[c.column][range.clone()];
            let dd = &input[d.column][range.clone()];
            for (i, y) in out.iter_mut().enumerate() {
                *y += aa[i] * a.gain;
                *y += bb[i] * b.gain;
                *y += cc[i] * c.gain;
                *y += dd[i] * d.gain;
            }
        }
        for term in rest {
            for (y, v) in out.iter_mut().zip(&input[term.column][range.clone()]) {
                *y += v * term.gain;
            }
        }
    }

    fn route(&mut self, input: &[[f64; BLOCK]], frames: usize) {
        // Every term fits before the head wraps onto a frame due now.
        // Add in order of emission (longest delay first). This preserves
        // the sum order even when a checkpoint splits the block.
        let len = self.queue.len();
        for terms in self.terms.chunk_by(|a, b| a.delay == b.delay) {
            let start = (self.head + terms[0].delay) % len;
            let n = frames.min(len - start);
            let (before, after) = self.queue.split_at_mut(start);
            Self::accumulate(&mut after[..n], input, 0, terms);
            if n < frames {
                Self::accumulate(&mut before[..frames - n], input, n, terms);
            }
        }
    }

    fn receive(&mut self) -> f64 {
        let y = std::mem::take(&mut self.queue[self.head]);
        self.head = (self.head + 1) % self.queue.len();
        y
    }
}

pub(super) struct Bank {
    fields: [Field; 3],
    reflected: Reflections,
    previous: [f64; RANK + PORTS],
    input: Vec<[f64; BLOCK]>,
}

impl Bank {
    pub fn new() -> Self {
        Self {
            fields: std::array::from_fn(|_| Field::default()),
            reflected: Reflections::default(),
            previous: [0.; RANK + PORTS],
            input: vec![[0.; BLOCK]; POLES + RANK + PORTS],
        }
    }

    pub fn prepare(&mut self, card: &[f64]) -> Option<()> {
        let mut rays = card[..RAYS].chunks_exact(1 + POLES);
        let mut onset = card[RAYS + BASIS..DIRECT].chunks_exact(3);
        self.previous.fill(0.);
        self.reflected.clear();
        for field in &mut self.fields {
            field.head = 0;
            field.queue.resize(512, 0.);
            field.queue.fill(0.);
            field.terms.clear();
            let limit = field.queue.len() - BLOCK + 1;
            let ray = rays.next()?;
            let delay = index(ray[0], limit)?;
            for (column, &gain) in ray[1..].iter().enumerate() {
                field.terms.push(Term {
                    delay,
                    column,
                    gain,
                });
            }
            for tap in onset.by_ref().take(480) {
                field.terms.push(Term {
                    delay: index(tap[0], limit)?,
                    column: POLES + index(tap[1], RANK)?,
                    gain: tap[2],
                });
            }
            field.terms.sort_by_key(|t| std::cmp::Reverse(t.delay));
        }
        Some(())
    }

    pub fn observe(&mut self, frame: usize, mode: usize, dv: f64, du: f64) {
        self.input[mode][frame] = dv;
        self.input[mode + M][frame] = du;
    }

    pub fn drive(&mut self, frame: usize, card: &[f64], force: &[f64; LOADS]) {
        let reflected = card[DIRECT..WINDOW].chunks_exact(LOADS);
        for (i, weights) in card[RAYS..RAYS + BASIS]
            .chunks_exact(LOADS)
            .chain(reflected)
            .enumerate()
        {
            let value = dot(force, weights);
            self.input[POLES + i][frame] = value - self.previous[i];
            self.previous[i] = value;
        }
    }

    pub fn listen(&mut self, output: &mut [f32], frames: usize, card: &[f64]) -> bool {
        for field in &mut self.fields {
            field.route(&self.input, frames);
        }
        for (j, row) in output.chunks_exact_mut(CHANNELS).take(frames).enumerate() {
            let [left, centre, right] = self.fields.each_mut().map(Field::receive);
            let [studio, hall] = self.reflected.sample(card, &self.input, j);
            row[0] = left as f32;
            row[1] = centre as f32;
            row[2] = right as f32;
            row[DETAIL - 2] = (centre + studio) as f32;
            row[DETAIL - 1] = (centre + hall) as f32;
            if row[..6]
                .iter()
                .chain(&row[DETAIL - 2..DETAIL])
                .any(|x| !x.is_finite())
            {
                return false;
            }
        }
        true
    }

    pub fn checkpoint(&mut self, mut transfer: impl FnMut(&mut [f64])) -> bool {
        transfer(&mut self.previous);
        for field in &mut self.fields {
            transfer(&mut field.queue);
            let mut value = [field.head as f64];
            transfer(&mut value);
            let Some(head) = index(value[0], field.queue.len()) else {
                return false;
            };
            field.head = head;
        }
        let r = &mut self.reflected;
        let mut phase = [r.tick as f64];
        transfer(&mut phase);
        let Some(tick) = index(phase[0], MEMORY) else {
            return false;
        };
        r.tick = tick;
        transfer(r.history.as_flattened_mut());
        for room in &mut r.rooms {
            transfer(&mut room.wave);
            transfer(&mut room.pressure);
            let mut value = [room.head as f64];
            transfer(&mut value);
            let Some(head) = index(value[0], room.wave.len()) else {
                return false;
            };
            room.head = head;
        }
        true
    }
}
