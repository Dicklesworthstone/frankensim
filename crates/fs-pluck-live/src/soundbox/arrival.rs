//! Delayed pressure from a moving surface. Each ray retains the two
//! residues of each damped mode. Its finite onset correction is driven
//! by changes in generalized force. Neither path drives the mechanics.
use super::{BLOCK, CHANNELS, DETAIL, M, N, dot};

const RANK: usize = 8;
const BASIS: usize = RANK * 2 * N;
const POLES: usize = 2 * M;
// Reading order in the card: three direct rays, then the two image
// fields. (ray count, delay line length, onset coefficient count)
const FIELDS: [(usize, usize, usize); 5] = [
    (1, 512, 480),
    (1, 512, 480),
    (1, 512, 480),
    (24, 2048, 2304),
    (24, 3072, 2816),
];
const RAYS: usize = 51 * (1 + POLES);
pub(super) const CARD: usize = RAYS + BASIS + 3 * (3 * 480 + 2304 + 2816);
pub(super) const STATE: usize = RANK + 5 + 3 * 512 + 2048 + 3072;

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
    fields: [Field; 5],
    previous: [f64; RANK],
    input: Vec<[f64; BLOCK]>,
}

impl Bank {
    pub fn new() -> Self {
        Self {
            fields: std::array::from_fn(|_| Field::default()),
            previous: [0.; RANK],
            input: vec![[0.; BLOCK]; POLES + RANK],
        }
    }

    pub fn prepare(&mut self, card: &[f64]) -> Option<()> {
        let mut rays = card[..RAYS].chunks_exact(1 + POLES);
        let mut onset = card[RAYS + BASIS..].chunks_exact(3);
        self.previous.fill(0.);
        for (field, (nr, length, count)) in self.fields.iter_mut().zip(FIELDS) {
            field.head = 0;
            field.queue.resize(length, 0.);
            field.queue.fill(0.);
            field.terms.clear();
            let limit = length - BLOCK + 1;
            for ray in rays.by_ref().take(nr) {
                let delay = index(ray[0], limit)?;
                for (column, &gain) in ray[1..].iter().enumerate() {
                    field.terms.push(Term {
                        delay,
                        column,
                        gain,
                    });
                }
            }
            for tap in onset.by_ref().take(count) {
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

    pub fn drive(&mut self, frame: usize, card: &[f64], force: &[f64; 2 * N]) {
        for (i, weights) in card[RAYS..RAYS + BASIS].chunks_exact(2 * N).enumerate() {
            let value = dot(force, weights);
            self.input[POLES + i][frame] = value - self.previous[i];
            self.previous[i] = value;
        }
    }

    pub fn listen(&mut self, output: &mut [f32], frames: usize) -> bool {
        for field in &mut self.fields {
            field.route(&self.input, frames);
        }
        for row in output.chunks_exact_mut(CHANNELS).take(frames) {
            let [left, centre, right, studio, hall] = self.fields.each_mut().map(Field::receive);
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
        true
    }
}
