//! The phase emulator (emulate.rs) on several CPU cores: each thread owns a contiguous run of bridge
//! groups (with their damper pads) and of board rows, the phases are those of the GPU kernel, and the
//! threads meet at a spin barrier between them. Every item's arithmetic is the single-core emulator's,
//! so the state and the traces are bit-identical to it; only the loss sums are added in another order.
//! On Apple silicon the performance cores are used (FS_PIANO_CPU_THREADS overrides).
use crate::accel::Backend;
use crate::plan::{Mat, Program};
use std::sync::atomic::{AtomicUsize, Ordering};

/// A shared f64 array. Within a phase, threads touch disjoint ranges mutably and read only ranges no
/// thread writes in that phase (the phase plan in `step` guarantees it), so the references never alias.
#[derive(Clone, Copy)]
struct Shared(*mut f64, usize);
unsafe impl Send for Shared {}
unsafe impl Sync for Shared {}
impl Shared {
    fn of(v: &mut Vec<f64>) -> Self {
        Self(v.as_mut_ptr(), v.len())
    }
    /// SAFETY: no thread writes [a, b) during this phase.
    unsafe fn r(&self, a: usize, b: usize) -> &[f64] {
        assert!(a <= b && b <= self.1);
        unsafe { std::slice::from_raw_parts(self.0.add(a), b - a) }
    }
    /// SAFETY: only this thread touches [a, b) during this phase.
    #[allow(clippy::mut_from_ref)]
    unsafe fn w(&self, a: usize, b: usize) -> &mut [f64] {
        assert!(a <= b && b <= self.1);
        unsafe { std::slice::from_raw_parts_mut(self.0.add(a), b - a) }
    }
}

struct SpinBarrier {
    count: AtomicUsize,
    generation: AtomicUsize,
    n: usize,
}
impl SpinBarrier {
    fn wait(&self) {
        let g = self.generation.load(Ordering::Acquire);
        if self.count.fetch_add(1, Ordering::AcqRel) + 1 == self.n {
            self.count.store(0, Ordering::Relaxed);
            self.generation.fetch_add(1, Ordering::Release);
        } else {
            // spin briefly (phases are tens of microseconds), then yield: on an oversubscribed host a
            // pure spin would keep a descheduled thread from ever arriving
            let mut spins = 0u32;
            while self.generation.load(Ordering::Acquire) == g {
                if spins < 20_000 {
                    spins += 1;
                    std::hint::spin_loop();
                } else {
                    std::thread::yield_now();
                }
            }
        }
    }
}

fn dot(m: &Mat, i: usize, x: &[f64]) -> f64 {
    m.dot_row(i, x)
}

struct State {
    q: Vec<f64>,
    v: Vec<f64>,
    dvb: Vec<f64>,
    fq: Vec<f64>,
    fv: Vec<f64>,
    vbt: Vec<f64>,
    qbo: Vec<f64>,
    src: Vec<f64>,
    dd: Vec<f64>,
    rea: Vec<f64>,
    b0: Vec<f64>,
    rea2: Vec<f64>,
    src2: Vec<f64>,
    dd2: Vec<f64>,
    a0: Vec<f64>,
    a1: Vec<f64>,
    l: Vec<f64>,
    u: Vec<f64>,
    delta: Vec<f64>,
    c: Vec<f64>,
}

#[derive(Clone, Copy)]
struct Ptrs {
    q: Shared,
    v: Shared,
    dvb: Shared,
    fq: Shared,
    fv: Shared,
    vbt: Shared,
    qbo: Shared,
    src: Shared,
    dd: Shared,
    rea: Shared,
    b0: Shared,
    rea2: Shared,
    src2: Shared,
    dd2: Shared,
    a0: Shared,
    a1: Shared,
    l: Shared,
    u: Shared,
    delta: Shared,
    c: Shared,
    trace: Shared,
    positions: Shared,
}

/// One thread's share: groups [g0, g1) with pads [p0, p1), board rows [j0, j1).
#[derive(Clone, Copy)]
struct Part {
    g0: usize,
    g1: usize,
    p0: usize,
    p1: usize,
    j0: usize,
    j1: usize,
}

pub struct Parallel {
    s: State,
    /// first station of each pad (and the total)
    st: Vec<usize>,
    parts: Vec<Part>,
}

/// Performance cores (macOS) or available parallelism, unless FS_PIANO_CPU_THREADS says otherwise.
pub fn threads() -> usize {
    if let Some(t) = std::env::var("FS_PIANO_CPU_THREADS")
        .ok()
        .and_then(|s| s.parse().ok())
    {
        return t;
    }
    #[cfg(target_os = "macos")]
    if let Ok(out) = std::process::Command::new("/usr/sbin/sysctl")
        .args(["-n", "hw.perflevel0.physicalcpu"])
        .output()
    {
        if let Ok(n) = String::from_utf8_lossy(&out.stdout).trim().parse::<usize>() {
            return n.max(1);
        }
    }
    // the phases stop scaling at about 16 threads (one board row or group run each is too little work)
    std::thread::available_parallelism().map_or(1, |n| n.get().min(16))
}

impl Parallel {
    pub fn new(p: &Program, threads: usize) -> Self {
        let (n, r, ng, np) = (p.n, p.r, p.ng, p.np());
        let mut st = vec![0usize];
        for pad in &p.pads {
            st.push(st.last().unwrap() + pad.stations());
        }
        let ns = *st.last().unwrap();
        let s = State {
            q: vec![0.0; n + r],
            v: vec![0.0; n + r],
            dvb: vec![0.0; r],
            fq: vec![0.0; n + r],
            fv: vec![0.0; n + r],
            vbt: vec![0.0; r],
            qbo: vec![0.0; r],
            src: vec![0.0; ng],
            dd: vec![0.0; ng],
            rea: vec![0.0; ng],
            b0: vec![0.0; ng],
            rea2: vec![0.0; ng],
            src2: vec![0.0; ng],
            dd2: vec![0.0; ng],
            a0: vec![0.0; np],
            a1: vec![0.0; np],
            l: vec![0.0; np],
            u: vec![0.0; ns],
            delta: vec![0.0; ns],
            c: vec![0.0; ns],
        };
        // groups by weight (modes, damper station-modes, the dense rows), rows evenly
        let t = threads.clamp(1, ng.max(1));
        let weight = |g: usize| {
            let (a, b) = p.group_modes[g];
            let (pb, pe) = p.group_pads[g];
            (b - a) * 4
                + p.pads[pb..pe]
                    .iter()
                    .map(|x| x.stations() * x.len())
                    .sum::<usize>()
                + 3 * r
                + 4 * ng
        };
        let total: usize = (0..ng).map(weight).sum();
        let mut parts = Vec::with_capacity(t);
        let (mut g0, mut acc) = (0usize, 0usize);
        for k in 0..t {
            let target = total * (k + 1) / t;
            let mut g1 = g0;
            while g1 < ng && (acc + weight(g1) <= target || g1 == g0) && ng - g1 > t - k - 1 {
                acc += weight(g1);
                g1 += 1;
            }
            if k + 1 == t {
                while g1 < ng {
                    acc += weight(g1);
                    g1 += 1;
                }
            }
            let (p0, p1) = if g1 > g0 {
                (p.group_pads[g0].0, p.group_pads[g1 - 1].1)
            } else {
                (0, 0)
            };
            parts.push(Part {
                g0,
                g1,
                p0,
                p1,
                j0: r * k / t,
                j1: r * (k + 1) / t,
            });
            g0 = g1;
        }
        Self { s, st, parts }
    }

    pub fn threads(&self) -> usize {
        self.parts.len()
    }
}

/// Station speeds of the part's engaged pads from their string velocities; no change accumulated.
unsafe fn stations(p: &Program, x: &Ptrs, st: &[usize], part: Part) {
    for i in part.p0..part.p1 {
        if !p.dampers.active[i] {
            continue;
        }
        let pad = &p.pads[i];
        let m = pad.len();
        let v = unsafe { x.v.r(pad.modes.0, pad.modes.1) };
        let (u, d) = unsafe { (x.u.w(st[i], st[i + 1]), x.delta.w(st[i], st[i + 1])) };
        for s in 0..pad.stations() {
            u[s] = pad.shape[s * m..(s + 1) * m]
                .iter()
                .zip(v)
                .map(|(g, y)| g * y)
                .sum();
            d[s] = 0.0;
        }
    }
}

unsafe fn apply(p: &Program, x: &Ptrs, st: &[usize], part: Part) {
    for i in part.p0..part.p1 {
        if !p.dampers.active[i] {
            continue;
        }
        let pad = &p.pads[i];
        let m = pad.len();
        let d = unsafe { x.delta.r(st[i], st[i + 1]) };
        let v = unsafe { x.v.w(pad.modes.0, pad.modes.1) };
        for (k, y) in v.iter_mut().enumerate() {
            *y += (0..pad.stations())
                .map(|s| pad.shape[s * m + k] * d[s])
                .sum::<f64>();
        }
    }
}

unsafe fn chains(p: &Program, x: &Ptrs, st: &[usize], part: Part, dir: usize) -> f64 {
    let mut loss = 0.0;
    let a = if dir == 0 { x.a0 } else { x.a1 };
    for i in part.p0..part.p1 {
        let ai = unsafe { a.w(i, i + 1) };
        if !p.dampers.active[i] {
            ai[0] = 0.0;
            continue;
        }
        let pad = &p.pads[i];
        let (ns, op) = (pad.stations(), &pad.op[dir]);
        let u = unsafe { x.u.r(st[i], st[i + 1]) };
        let c = unsafe { x.c.w(st[i], st[i + 1]) };
        let dotu = |row: &[f64]| row.iter().zip(u).map(|(a, b)| a * b).sum::<f64>();
        for (s, change) in c[..ns].iter_mut().enumerate() {
            *change = dotu(&op.t[s * ns..(s + 1) * ns]);
        }
        ai[0] = dotu(&op.mu);
        unsafe { x.l.w(i, i + 1)[0] = dotu(&op.rho) };
        loss += (0..ns)
            .map(|s| u[s] * dotu(&op.lambda[s * ns..(s + 1) * ns]))
            .sum::<f64>();
    }
    loss
}

/// Direction `dir`'s superposition for the part's pads (from `board_in`, every pad's a), and the
/// part's board rows into `board_out`.
unsafe fn superpose(
    p: &Program,
    x: &Ptrs,
    st: &[usize],
    part: Part,
    dir: usize,
    board_in: (Shared, usize),
    board_out: (Shared, usize),
) -> f64 {
    let d = &p.dampers;
    let (r, np) = (p.r, p.np());
    let mut loss = 0.0;
    let all = if dir == 0 { x.a0 } else { x.a1 };
    let a = unsafe { all.r(0, np) };
    let bin = unsafe { board_in.0.r(board_in.1, board_in.1 + r) };
    for i in part.p0..part.p1 {
        if !d.active[i] {
            continue;
        }
        let pad = &p.pads[i];
        let beta = dot(&d.p[dir], i, bin) + dot(&d.q[dir], i, a);
        let ns = pad.stations();
        let c = unsafe { x.c.r(st[i], st[i + 1]) };
        let change: Vec<f64> = (0..ns).map(|s| c[s] + beta * pad.uc[dir][s]).collect();
        let (u, dl) = unsafe { (x.u.w(st[i], st[i + 1]), x.delta.w(st[i], st[i + 1])) };
        for s in 0..ns {
            dl[s] += change[s];
            u[s] += pad.gram[s * ns..(s + 1) * ns]
                .iter()
                .zip(&change)
                .map(|(g, y)| g * y)
                .sum::<f64>();
        }
        loss += beta * unsafe { x.l.r(i, i + 1)[0] } + beta * beta * pad.unit_loss[dir];
    }
    for j in part.j0..part.j1 {
        let o = board_out.1 + j;
        unsafe { board_out.0.w(o, o + 1)[0] = dot(&d.v[dir], j, bin) + dot(&d.a[dir], j, a) };
    }
    loss
}

unsafe fn sources(p: &Program, x: &Ptrs, part: Part) {
    for g in part.g0..part.g1 {
        let (s, e) = p.group_modes[g];
        let v = unsafe { x.v.r(s, e) };
        unsafe {
            x.src.w(g, g + 1)[0] = (s..e).map(|k| p.cross[k] * v[k - s]).sum();
            x.dd.w(g, g + 1)[0] = (s..e)
                .map(|k| p.strain[k] * p.beta[k] * p.inverse[k] * v[k - s])
                .sum();
        }
    }
}

fn string_loss(p: &Program, range: (usize, usize), b: f64, v: &mut [f64]) -> f64 {
    let mut loss = 0.0;
    for k in range.0..range.1 {
        let i = k - range.0;
        let old = v[i];
        let mid = p.inverse[k] * old + p.cross[k] * b;
        let rel = mid - p.beta[k] * b;
        v[i] = old - p.duration * (p.mass[k] * mid + p.strain[k] * rel);
        loss += 0.5 * (old - v[i]) * (old + v[i]);
    }
    loss
}

impl Parallel {
    fn ptrs(&mut self, trace: &mut [f64], positions: &mut [f64]) -> Ptrs {
        let s = &mut self.s;
        Ptrs {
            q: Shared::of(&mut s.q),
            v: Shared::of(&mut s.v),
            dvb: Shared::of(&mut s.dvb),
            fq: Shared::of(&mut s.fq),
            fv: Shared::of(&mut s.fv),
            vbt: Shared::of(&mut s.vbt),
            qbo: Shared::of(&mut s.qbo),
            src: Shared::of(&mut s.src),
            dd: Shared::of(&mut s.dd),
            rea: Shared::of(&mut s.rea),
            b0: Shared::of(&mut s.b0),
            rea2: Shared::of(&mut s.rea2),
            src2: Shared::of(&mut s.src2),
            dd2: Shared::of(&mut s.dd2),
            a0: Shared::of(&mut s.a0),
            a1: Shared::of(&mut s.a1),
            l: Shared::of(&mut s.l),
            u: Shared::of(&mut s.u),
            delta: Shared::of(&mut s.delta),
            c: Shared::of(&mut s.c),
            trace: Shared(trace.as_mut_ptr(), trace.len()),
            positions: Shared(positions.as_mut_ptr(), positions.len()),
        }
    }

    pub fn run(
        &mut self,
        p: &Program,
        q: &mut [f64],
        v: &mut [f64],
        steps: usize,
        trace: &mut [f64],
        positions: &mut [f64],
    ) -> (f64, f64) {
        self.s.q.copy_from_slice(q);
        self.s.v.copy_from_slice(v);
        let x = self.ptrs(trace, positions);
        let barrier = SpinBarrier {
            count: AtomicUsize::new(0),
            generation: AtomicUsize::new(0),
            n: self.parts.len(),
        };
        let st = &self.st;
        let totals: Vec<(f64, f64)> = std::thread::scope(|scope| {
            let handles: Vec<_> = self.parts[1..]
                .iter()
                .map(|&part| {
                    let barrier = &barrier;
                    scope.spawn(move || unsafe { worker(p, &x, st, part, steps, barrier) })
                })
                .collect();
            let mut all = vec![unsafe { worker(p, &x, st, self.parts[0], steps, &barrier) }];
            all.extend(
                handles
                    .into_iter()
                    .map(|h| h.join().expect("emulator thread")),
            );
            all
        });
        q.copy_from_slice(&self.s.q);
        v.copy_from_slice(&self.s.v);
        totals
            .iter()
            .fold((0.0, 0.0), |a, b| (a.0 + b.0, a.1 + b.1))
    }
}

/// One thread's phases for `steps` steps (the order of emulate.rs, split at the GPU kernel's barriers).
unsafe fn worker(
    p: &Program,
    x: &Ptrs,
    st: &[usize],
    part: Part,
    steps: usize,
    barrier: &SpinBarrier,
) -> (f64, f64) {
    let (n, r, ng, nc) = (p.n, p.r, p.ng, p.contacts.len());
    let damp = p.dampers.any;
    let (mut modal, mut damper) = (0.0, 0.0);
    unsafe {
        if damp {
            stations(p, x, st, part);
            damper += chains(p, x, st, part, 0);
        } else {
            sources(p, x, part);
        }
        barrier.wait();
        for step in 0..steps {
            if damp {
                damper += superpose(p, x, st, part, 0, (x.v, n), (x.vbt, 0));
                damper += chains(p, x, st, part, 1);
                barrier.wait();
                damper += superpose(p, x, st, part, 1, (x.vbt, 0), (x.v, n));
                apply(p, x, st, part);
                sources(p, x, part);
                barrier.wait();
            }
            // Y1: rows keep the damped board velocity aside (groups still read v_b)
            for j in part.j0..part.j1 {
                let k = n + j;
                let dvb = dot(&p.k1, j, x.v.r(n, n + r))
                    + dot(&p.k2, j, x.src.r(0, ng))
                    + dot(&p.k3, j, x.dd.r(0, ng));
                let vb = x.v.r(k, k + 1)[0];
                modal += 0.5 * (vb * vb - dvb * dvb);
                x.dvb.w(j, j + 1)[0] = dvb;
                let qk = x.q.r(k, k + 1)[0];
                x.fq.w(k, k + 1)[0] = p.qq[k] * qk + p.qv[k] * dvb;
                x.fv.w(k, k + 1)[0] = p.vq[k] * qk + p.vv[k] * dvb;
            }
            for g in part.g0..part.g1 {
                let (s, e) = p.group_modes[g];
                let b = dot(&p.r1, g, x.v.r(n, n + r)) + dot(&p.r2, g, x.src.r(0, ng));
                let vg = x.v.w(s, e);
                modal += string_loss(p, (s, e), b, vg);
                let b0 = dot(&p.gm, g, x.q.r(n, n + r));
                let qg = x.q.r(s, e);
                let (fq, fv) = (x.fq.w(s, e), x.fv.w(s, e));
                let mut reaction = 0.0;
                for k in s..e {
                    let i = k - s;
                    fq[i] = p.qq[k] * qg[i] + p.qv[k] * vg[i];
                    fv[i] = p.vq[k] * qg[i] + p.vv[k] * vg[i];
                    reaction += 0.5 * p.a[k] * (qg[i] + fq[i] + 0.5 * p.bq[k] * p.a[k] * b0);
                }
                x.b0.w(g, g + 1)[0] = b0;
                x.rea.w(g, g + 1)[0] = reaction;
            }
            barrier.wait();
            // P2
            for g in part.g0..part.g1 {
                let (s, e) = p.group_modes[g];
                let b1 = dot(&p.r3, g, x.fq.r(n, n + r)) + dot(&p.r4, g, x.rea.r(0, ng));
                let bbar = 0.5 * (x.b0.r(g, g + 1)[0] + b1);
                let (qg, vg) = (x.q.w(s, e), x.v.w(s, e));
                let (fq, fv) = (x.fq.r(s, e), x.fv.r(s, e));
                let (mut rea2, mut src2, mut dd2) = (0.0, 0.0, 0.0);
                for k in s..e {
                    let i = k - s;
                    let f = p.a[k] * bbar;
                    let nq = fq[i] + p.bq[k] * f;
                    let nv = fv[i] + p.bv[k] * f;
                    rea2 += p.a[k] * 0.5 * (qg[i] + nq);
                    modal += f * (nq - qg[i])
                        - 0.5 * (nv * nv - vg[i] * vg[i] + p.omega2[k] * (nq * nq - qg[i] * qg[i]));
                    qg[i] = nq;
                    vg[i] = nv;
                    src2 += p.cross[k] * nv;
                    dd2 += p.strain[k] * p.beta[k] * p.inverse[k] * nv;
                }
                x.rea2.w(g, g + 1)[0] = rea2;
                x.src2.w(g, g + 1)[0] = src2;
                x.dd2.w(g, g + 1)[0] = dd2;
                for &c in &p.group_contacts[g] {
                    let contact = &p.contacts[c];
                    let pos = (contact.modes.0..contact.modes.1)
                        .map(|k| p.hammer[k] * qg[k - s])
                        .sum::<f64>()
                        + contact.lift * b1;
                    x.positions.w(step * nc + c, step * nc + c + 1)[0] = pos;
                }
            }
            for j in part.j0..part.j1 {
                let k = n + j;
                x.v.w(k, k + 1)[0] = x.dvb.r(j, j + 1)[0];
                let end = dot(&p.k4, j, x.fq.r(n, n + r)) + dot(&p.k5, j, x.rea.r(0, ng));
                x.qbo.w(j, j + 1)[0] = x.q.r(k, k + 1)[0];
                x.q.w(k, k + 1)[0] = end;
            }
            barrier.wait();
            // P3: rows write the board velocity at once (groups read fv_b, rea2, src2, never v_b here)
            for j in part.j0..part.j1 {
                let k = n + j;
                let f = dot(&p.gt, j, x.rea2.r(0, ng));
                let nv = x.fv.r(k, k + 1)[0] + p.bv[k] * f;
                let (qn, qo, dvb) = (
                    x.q.r(k, k + 1)[0],
                    x.qbo.r(j, j + 1)[0],
                    x.dvb.r(j, j + 1)[0],
                );
                modal +=
                    f * (qn - qo) - 0.5 * (nv * nv - dvb * dvb + p.omega2[k] * (qn * qn - qo * qo));
                let fin = dot(&p.k6, j, x.fv.r(n, n + r))
                    + dot(&p.k7, j, x.rea2.r(0, ng))
                    + dot(&p.e2, j, x.src2.r(0, ng))
                    + dot(&p.e3, j, x.dd2.r(0, ng));
                modal += 0.5 * (nv * nv - fin * fin);
                x.v.w(k, k + 1)[0] = fin;
                if !damp {
                    x.trace.w(step * r + j, step * r + j + 1)[0] = fin;
                }
            }
            for g in part.g0..part.g1 {
                let (s, e) = p.group_modes[g];
                let b = dot(&p.r5, g, x.fv.r(n, n + r))
                    + dot(&p.r6, g, x.rea2.r(0, ng))
                    + dot(&p.r2, g, x.src2.r(0, ng));
                modal += string_loss(p, (s, e), b, x.v.w(s, e));
            }
            if damp {
                stations(p, x, st, part);
                damper += chains(p, x, st, part, 0);
            } else {
                sources(p, x, part);
            }
            barrier.wait();
            if damp {
                damper += superpose(p, x, st, part, 0, (x.v, n), (x.vbt, 0));
                damper += chains(p, x, st, part, 1);
                barrier.wait();
                damper += superpose(p, x, st, part, 1, (x.vbt, 0), (x.v, n));
                for j in part.j0..part.j1 {
                    x.trace.w(step * r + j, step * r + j + 1)[0] = x.v.r(n + j, n + j + 1)[0];
                }
                // the next step's first damper call continues from these station speeds
                if step + 1 < steps {
                    damper += chains(p, x, st, part, 0);
                } else {
                    apply(p, x, st, part);
                }
                barrier.wait();
            }
        }
    }
    (modal, damper)
}

pub struct Cores(pub Parallel);
impl Backend for Cores {
    fn name(&self) -> String {
        format!("CPU ({} threads, phase emulator)", self.0.threads())
    }
    fn load_dampers(&mut self, _: &Program) -> Result<(), String> {
        Ok(())
    }
    fn run(
        &mut self,
        p: &Program,
        q: &mut [f64],
        v: &mut [f64],
        steps: usize,
        trace: &mut [f64],
        positions: &mut [f64],
    ) -> Result<(f64, f64), String> {
        Ok(self.0.run(p, q, v, steps, trace, positions))
    }
}

// --- Persistent multi-core ContactBank pool for hammer-contact windows ---

use crate::grand_piano::engine::ContactBank;
use std::cell::UnsafeCell;
use std::sync::atomic::{AtomicBool, AtomicU64};
use std::sync::{Arc, Condvar, Mutex};

/// Default thread count for contact-window acceleration: honors `FS_PIANO_CPU_THREADS`, otherwise
/// caps at 8 performance cores to stay well within host core budgets while keeping contact steps fast.
pub fn contact_threads() -> usize {
    if let Some(t) = std::env::var("FS_PIANO_CPU_THREADS")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
    {
        return t.max(1);
    }
    threads().min(8).max(1)
}

#[derive(Clone, Copy)]
enum ContactOp {
    Energy,
    DampHalf { compute_sources: bool },
    Predict,
    Finish,
    Commit,
}

struct ContactState {
    q: Vec<f64>,
    v: Vec<f64>,
    saved_q: Vec<f64>,
    saved_v: Vec<f64>,
    next_q: Vec<f64>,
    next_v: Vec<f64>,
    damped_v: Vec<f64>,
    fq: Vec<f64>,
    fv: Vec<f64>,
    board_end: Vec<f64>,
    vbt: Vec<f64>,
    src: Vec<f64>,
    dd: Vec<f64>,
    rea: Vec<f64>,
    b0: Vec<f64>,
    rea2: Vec<f64>,
    src2: Vec<f64>,
    dd2: Vec<f64>,
    a0: Vec<f64>,
    a1: Vec<f64>,
    l0: Vec<f64>,
    l1: Vec<f64>,
    u: Vec<f64>,
    c: Vec<f64>,
    board_pre_loss: f64,
}

#[derive(Clone, Copy)]
struct ContactJob {
    op: ContactOp,
    prog: *const Program,
    state: *mut ContactState,
    st: *const usize,
    st_len: usize,
    mode_contact: *const i32,
    forces: *const f64,
    forces_len: usize,
    out_slice: *mut f64,
    out_len: usize,
    results: *mut (f64, bool),
}
unsafe impl Send for ContactJob {}
unsafe impl Sync for ContactJob {}

struct PoolCtrl {
    epoch: AtomicU64,
    shutdown: AtomicBool,
    parked: AtomicUsize,
    mu: Mutex<()>,
    cv: Condvar,
    barrier: SpinBarrier,
    done: SpinBarrier,
    job: UnsafeCell<ContactJob>,
}
unsafe impl Send for PoolCtrl {}
unsafe impl Sync for PoolCtrl {}

pub struct ContactPool {
    state: ContactState,
    st: Vec<usize>,
    mode_contact: Vec<i32>,
    parts: Vec<Part>,
    results: Vec<(f64, bool)>,
    ctrl: Arc<PoolCtrl>,
    workers: Vec<std::thread::JoinHandle<()>>,
}

impl ContactPool {
    pub fn new(p: &Program, threads: usize) -> Self {
        let par = Parallel::new(p, threads);
        let parts = par.parts;
        let st = par.st;
        let t = parts.len();
        let (n, r, ng, np) = (p.n, p.r, p.ng, p.np());
        let ns = *st.last().unwrap_or(&0);
        let mut mode_contact = vec![-1i32; n];
        for (c, contact) in p.contacts.iter().enumerate() {
            for slot in &mut mode_contact[contact.modes.0..contact.modes.1] {
                *slot = c as i32;
            }
        }
        let state = ContactState {
            q: vec![0.0; n + r],
            v: vec![0.0; n + r],
            saved_q: vec![0.0; n + r],
            saved_v: vec![0.0; n + r],
            next_q: vec![0.0; n + r],
            next_v: vec![0.0; n + r],
            damped_v: vec![0.0; n + r],
            fq: vec![0.0; n + r],
            fv: vec![0.0; n + r],
            board_end: vec![0.0; r],
            vbt: vec![0.0; r],
            src: vec![0.0; ng],
            dd: vec![0.0; ng],
            rea: vec![0.0; ng],
            b0: vec![0.0; ng],
            rea2: vec![0.0; ng],
            src2: vec![0.0; ng],
            dd2: vec![0.0; ng],
            a0: vec![0.0; np],
            a1: vec![0.0; np],
            l0: vec![0.0; np],
            l1: vec![0.0; np],
            u: vec![0.0; ns],
            c: vec![0.0; ns],
            board_pre_loss: 0.0,
        };
        let dummy = ContactJob {
            op: ContactOp::Commit,
            prog: std::ptr::null(),
            state: std::ptr::null_mut(),
            st: std::ptr::null(),
            st_len: 0,
            mode_contact: std::ptr::null(),
            forces: std::ptr::null(),
            forces_len: 0,
            out_slice: std::ptr::null_mut(),
            out_len: 0,
            results: std::ptr::null_mut(),
        };
        let ctrl = Arc::new(PoolCtrl {
            epoch: AtomicU64::new(0),
            shutdown: AtomicBool::new(false),
            parked: AtomicUsize::new(0),
            mu: Mutex::new(()),
            cv: Condvar::new(),
            barrier: SpinBarrier {
                count: AtomicUsize::new(0),
                generation: AtomicUsize::new(0),
                n: t,
            },
            done: SpinBarrier {
                count: AtomicUsize::new(0),
                generation: AtomicUsize::new(0),
                n: t,
            },
            job: UnsafeCell::new(dummy),
        });
        let mut workers = Vec::with_capacity(t.saturating_sub(1));
        for (idx, &part) in parts.iter().enumerate().skip(1) {
            let ctrl = Arc::clone(&ctrl);
            workers.push(std::thread::spawn(move || {
                let mut seen = 0u64;
                loop {
                    let mut spins = 0u32;
                    loop {
                        if ctrl.epoch.load(Ordering::Acquire) != seen
                            || ctrl.shutdown.load(Ordering::Acquire)
                        {
                            break;
                        }
                        if spins < 200_000 {
                            spins += 1;
                            std::hint::spin_loop();
                        } else {
                            ctrl.parked.fetch_add(1, Ordering::SeqCst);
                            let mut g = ctrl.mu.lock().expect("contact pool mutex");
                            while ctrl.epoch.load(Ordering::SeqCst) == seen
                                && !ctrl.shutdown.load(Ordering::Acquire)
                            {
                                g = ctrl.cv.wait(g).expect("contact pool condvar");
                            }
                            drop(g);
                            ctrl.parked.fetch_sub(1, Ordering::SeqCst);
                            break;
                        }
                    }
                    if ctrl.shutdown.load(Ordering::Acquire) {
                        break;
                    }
                    seen = ctrl.epoch.load(Ordering::Acquire);
                    let job = unsafe { *ctrl.job.get() };
                    unsafe { run_contact_op(&job, part, idx, &ctrl.barrier) };
                    ctrl.done.wait();
                }
            }));
        }
        Self {
            state,
            st,
            mode_contact,
            parts,
            results: vec![(0.0, true); t],
            ctrl,
            workers,
        }
    }

    pub fn threads(&self) -> usize {
        self.parts.len()
    }

    pub fn load_state(&mut self, q: &[f64], v: &[f64]) {
        self.state.q.copy_from_slice(q);
        self.state.v.copy_from_slice(v);
    }

    pub fn store_state(&self, q: &mut [f64], v: &mut [f64]) {
        q.copy_from_slice(&self.state.q);
        v.copy_from_slice(&self.state.v);
    }

    pub fn as_bank<'a>(&'a mut self, program: &'a Program) -> PoolContactBank<'a> {
        PoolContactBank {
            pool: self,
            program,
        }
    }

    fn dispatch(
        &mut self,
        p: &Program,
        op: ContactOp,
        forces: &[f64],
        out: &mut [f64],
    ) -> (f64, bool) {
        let job = ContactJob {
            op,
            prog: p as *const Program,
            state: &mut self.state as *mut ContactState,
            st: self.st.as_ptr(),
            st_len: self.st.len(),
            mode_contact: self.mode_contact.as_ptr(),
            forces: forces.as_ptr(),
            forces_len: forces.len(),
            out_slice: out.as_mut_ptr(),
            out_len: out.len(),
            results: self.results.as_mut_ptr(),
        };
        if self.parts.len() == 1 {
            unsafe { run_contact_op(&job, self.parts[0], 0, &self.ctrl.barrier) };
            return self.results[0];
        }
        unsafe { *self.ctrl.job.get() = job };
        self.ctrl.epoch.fetch_add(1, Ordering::SeqCst);
        if self.ctrl.parked.load(Ordering::SeqCst) > 0 {
            let _g = self.ctrl.mu.lock().expect("contact pool mutex");
            self.ctrl.cv.notify_all();
        }
        unsafe { run_contact_op(&job, self.parts[0], 0, &self.ctrl.barrier) };
        self.ctrl.done.wait();
        self.results
            .iter()
            .fold((0.0, true), |(sum, ok), &(v, b)| (sum + v, ok && b))
    }
}

impl Drop for ContactPool {
    fn drop(&mut self) {
        {
            let _g = self.ctrl.mu.lock().expect("contact pool mutex");
            self.ctrl.shutdown.store(true, Ordering::Release);
            self.ctrl.cv.notify_all();
        }
        for h in self.workers.drain(..) {
            let _ = h.join();
        }
    }
}

pub struct PoolContactBank<'a> {
    pool: &'a mut ContactPool,
    program: &'a Program,
}

impl ContactBank for PoolContactBank<'_> {
    fn energy_j(&self) -> f64 {
        // Compute exact bank energy in parallel without mutating authoritative motion.
        // SAFETY: dispatch only reads `state.q` and `state.v` and writes disjoint `results[tid]`.
        let pool = unsafe { &mut *(self.pool as *const ContactPool as *mut ContactPool) };
        pool.dispatch(self.program, ContactOp::Energy, &[], &mut []).0
    }

    fn damp_half(&mut self, reverse: bool) -> Result<f64, String> {
        let (loss, _) = self.pool.dispatch(
            self.program,
            ContactOp::DampHalf {
                compute_sources: !reverse,
            },
            &[],
            &mut [],
        );
        if self.program.dampers.any {
            let n = self.program.n;
            self.pool.state.v[n..n + self.program.r].copy_from_slice(&self.pool.state.vbt);
        }
        Ok(loss)
    }

    fn predict(&mut self, free_contact: &mut [f64]) {
        let (pre_loss, _) =
            self.pool
                .dispatch(self.program, ContactOp::Predict, &[], free_contact);
        self.pool.state.board_pre_loss = pre_loss;
    }

    fn finish(&mut self, forces: &[f64], next_contact_pos: &mut [f64]) -> Result<f64, ()> {
        let (modal, ok) =
            self.pool
                .dispatch(self.program, ContactOp::Finish, forces, next_contact_pos);
        if ok {
            Ok(self.pool.state.board_pre_loss + modal)
        } else {
            Err(())
        }
    }

    fn commit(&mut self) {
        std::mem::swap(&mut self.pool.state.q, &mut self.pool.state.next_q);
        std::mem::swap(&mut self.pool.state.v, &mut self.pool.state.next_v);
    }

    fn read_board_v(&self, board_v: &mut [f64]) {
        let n = self.program.n;
        board_v.copy_from_slice(&self.pool.state.v[n..n + self.program.r]);
    }

    fn checkpoint(&mut self) {
        self.pool.state.saved_q.copy_from_slice(&self.pool.state.q);
        self.pool.state.saved_v.copy_from_slice(&self.pool.state.v);
    }

    fn restore(&mut self) {
        self.pool.state.q.copy_from_slice(&self.pool.state.saved_q);
        self.pool.state.v.copy_from_slice(&self.pool.state.saved_v);
    }
}

unsafe fn run_contact_op(job: &ContactJob, part: Part, tid: usize, barrier: &SpinBarrier) {
    let p = unsafe { &*job.prog };
    let s = unsafe { &mut *job.state };
    let st = unsafe { std::slice::from_raw_parts(job.st, job.st_len) };
    let (n, r, ng, np) = (p.n, p.r, p.ng, p.np());
    let (val, ok) = match job.op {
        ContactOp::Energy => {
            let mut e = 0.0;
            let qb = &s.q[n..n + r];
            for g in part.g0..part.g1 {
                let (a, b) = p.group_modes[g];
                let bridge = dot(&p.gm, g, qb);
                for k in a..b {
                    let vk = s.v[k];
                    let rel = s.q[k] - p.beta[k] * bridge;
                    e += 0.5 * (vk * vk + p.omega2[k] * rel * rel);
                }
            }
            for j in part.j0..part.j1 {
                let vj = s.v[n + j];
                e += 0.5 * (vj * vj + qb[j] * dot(&p.physical_board_k, j, qb));
            }
            (e, true)
        }
        ContactOp::DampHalf { compute_sources } => {
            let mut loss = 0.0;
            let damp = p.dampers.any;
            if damp {
                // Phase A: stations + fused half-step chains for this thread's pads
                let u_ptr = Shared::of(&mut s.u);
                let c_ptr = Shared::of(&mut s.c);
                let a0_ptr = Shared::of(&mut s.a0);
                let a1_ptr = Shared::of(&mut s.a1);
                let l0_ptr = Shared::of(&mut s.l0);
                let l1_ptr = Shared::of(&mut s.l1);
                let v_ptr = Shared::of(&mut s.v);
                for i in part.p0..part.p1 {
                    if !p.dampers.active[i] {
                        unsafe {
                            a0_ptr.w(i, i + 1)[0] = 0.0;
                            a1_ptr.w(i, i + 1)[0] = 0.0;
                        }
                        continue;
                    }
                    let pad = &p.pads[i];
                    let (m, ns) = (pad.len(), pad.stations());
                    let v = unsafe { v_ptr.r(pad.modes.0, pad.modes.1) };
                    let u = unsafe { u_ptr.w(st[i], st[i + 1]) };
                    for row in 0..ns {
                        u[row] = pad.shape[row * m..(row + 1) * m]
                            .iter()
                            .zip(v)
                            .map(|(a, b)| a * b)
                            .sum();
                    }
                    let half = &pad.half;
                    let c = unsafe { c_ptr.w(st[i], st[i + 1]) };
                    c.fill(0.0);
                    let mut lam_u = [0.0f64; 32];
                    for col in 0..ns {
                        let ux = u[col];
                        let tcol = &half.t_col[col * ns..(col + 1) * ns];
                        let lcol = &half.lam_col[col * ns..(col + 1) * ns];
                        for row in 0..ns {
                            c[row] += tcol[row] * ux;
                            lam_u[row] += lcol[row] * ux;
                        }
                    }
                    let dotu = |w: &[f64]| w.iter().zip(u.iter()).map(|(a, b)| a * b).sum::<f64>();
                    unsafe {
                        a0_ptr.w(i, i + 1)[0] = dotu(&half.mu0);
                        a1_ptr.w(i, i + 1)[0] = dotu(&half.mu1_tilde);
                        l0_ptr.w(i, i + 1)[0] = dotu(&half.rho0);
                        l1_ptr.w(i, i + 1)[0] = dotu(&half.rho1);
                    }
                    loss += (0..ns).map(|row| u[row] * lam_u[row]).sum::<f64>();
                }
                barrier.wait();
                // Phase B: fused half-step superposition + direct S Delta apply + board half-step
                let d = &p.dampers;
                let a0 = unsafe { a0_ptr.r(0, np) };
                let a1 = unsafe { a1_ptr.r(0, np) };
                let vb = unsafe { v_ptr.r(n, n + r) };
                let vbt_ptr = Shared::of(&mut s.vbt);
                for i in part.p0..part.p1 {
                    if !d.active[i] {
                        continue;
                    }
                    let pad = &p.pads[i];
                    let half = &pad.half;
                    let (m, ns) = (pad.len(), pad.stations());
                    let b0 = dot(&d.p[0], i, vb)
                        + d.q[0].row(i)[..i]
                            .iter()
                            .zip(&a0[..i])
                            .map(|(x, y)| x * y)
                            .sum::<f64>();
                    let b1 = dot(&d.p1_hat, i, vb)
                        + dot(&d.q10_hat, i, a0)
                        + d.q[1].row(i)[i + 1..]
                            .iter()
                            .zip(&a1[i + 1..])
                            .map(|(x, y)| x * y)
                            .sum::<f64>();
                    let c = unsafe { c_ptr.r(st[i], st[i + 1]) };
                    let v = unsafe { v_ptr.w(pad.modes.0, pad.modes.1) };
                    for row in 0..ns {
                        let del = c[row] + b0 * half.uc0[row] + b1 * half.uc1[row];
                        let shape_row = &pad.shape[row * m..(row + 1) * m];
                        for (vk, &gk) in v.iter_mut().zip(shape_row) {
                            *vk += gk * del;
                        }
                    }
                    let l0 = unsafe { l0_ptr.r(i, i + 1)[0] };
                    let l1 = unsafe { l1_ptr.r(i, i + 1)[0] };
                    loss += b0 * l0
                        + b1 * l1
                        + b0 * (b0 * half.c00 + b1 * half.c01)
                        + b1 * b1 * half.c11;
                }
                for j in part.j0..part.j1 {
                    unsafe {
                        vbt_ptr.w(j, j + 1)[0] = dot(&d.v_hat, j, vb)
                            + dot(&d.a0_hat, j, a0)
                            + dot(&d.a[1], j, a1);
                    }
                }
                if compute_sources {
                    let src_ptr = Shared::of(&mut s.src);
                    let dd_ptr = Shared::of(&mut s.dd);
                    for g in part.g0..part.g1 {
                        let (a, b) = p.group_modes[g];
                        let v = unsafe { v_ptr.r(a, b) };
                        unsafe {
                            src_ptr.w(g, g + 1)[0] = (a..b).map(|k| p.cross[k] * v[k - a]).sum();
                            dd_ptr.w(g, g + 1)[0] = (a..b)
                                .map(|k| p.strain[k] * p.beta[k] * p.inverse[k] * v[k - a])
                                .sum();
                        }
                    }
                }
            } else if compute_sources {
                let src_ptr = Shared::of(&mut s.src);
                let dd_ptr = Shared::of(&mut s.dd);
                let v_ptr = Shared::of(&mut s.v);
                for g in part.g0..part.g1 {
                    let (a, b) = p.group_modes[g];
                    let v = unsafe { v_ptr.r(a, b) };
                    unsafe {
                        src_ptr.w(g, g + 1)[0] = (a..b).map(|k| p.cross[k] * v[k - a]).sum();
                        dd_ptr.w(g, g + 1)[0] = (a..b)
                            .map(|k| p.strain[k] * p.beta[k] * p.inverse[k] * v[k - a])
                            .sum();
                    }
                }
            }
            (loss, true)
        }
        ContactOp::Predict => {
            let mut modal = 0.0;
            let q_ptr = Shared::of(&mut s.q);
            let v_ptr = Shared::of(&mut s.v);
            let dv_ptr = Shared::of(&mut s.damped_v);
            let fq_ptr = Shared::of(&mut s.fq);
            let fv_ptr = Shared::of(&mut s.fv);
            let src_ptr = Shared::of(&mut s.src);
            let dd_ptr = Shared::of(&mut s.dd);
            let rea_ptr = Shared::of(&mut s.rea);
            let b0_ptr = Shared::of(&mut s.b0);
            let be_ptr = Shared::of(&mut s.board_end);
            // Phase A (Y1): damped velocities, free motion, reactions (q and v stay untouched)
            let vb = unsafe { v_ptr.r(n, n + r) };
            let qb = unsafe { q_ptr.r(n, n + r) };
            let src = unsafe { src_ptr.r(0, ng) };
            let dd = unsafe { dd_ptr.r(0, ng) };
            for j in part.j0..part.j1 {
                let k = n + j;
                let dvb = dot(&p.k1, j, vb) + dot(&p.k2, j, src) + dot(&p.k3, j, dd);
                let old_vb = vb[j];
                modal += 0.5 * (old_vb * old_vb - dvb * dvb);
                unsafe {
                    dv_ptr.w(k, k + 1)[0] = dvb;
                    let qk = qb[j];
                    fq_ptr.w(k, k + 1)[0] = p.qq[k] * qk + p.qv[k] * dvb;
                    fv_ptr.w(k, k + 1)[0] = p.vq[k] * qk + p.vv[k] * dvb;
                }
            }
            for g in part.g0..part.g1 {
                let (a, b) = p.group_modes[g];
                let bridge_v = dot(&p.r1, g, vb) + dot(&p.r2, g, src);
                let vg_in = unsafe { v_ptr.r(a, b) };
                let dvg = unsafe { dv_ptr.w(a, b) };
                dvg.copy_from_slice(vg_in);
                modal += string_loss(p, (a, b), bridge_v, dvg);
                let b0 = dot(&p.gm, g, qb);
                let qg = unsafe { q_ptr.r(a, b) };
                let fq = unsafe { fq_ptr.w(a, b) };
                let fv = unsafe { fv_ptr.w(a, b) };
                let mut reaction = 0.0;
                for k in a..b {
                    let i = k - a;
                    fq[i] = p.qq[k] * qg[i] + p.qv[k] * dvg[i];
                    fv[i] = p.vq[k] * qg[i] + p.vv[k] * dvg[i];
                    reaction += 0.5 * p.a[k] * (qg[i] + fq[i] + 0.5 * p.bq[k] * p.a[k] * b0);
                }
                unsafe {
                    b0_ptr.w(g, g + 1)[0] = b0;
                    rea_ptr.w(g, g + 1)[0] = reaction;
                }
            }
            barrier.wait();
            // Phase B (P2_predict): unforced board end and free contact positions
            let fqb = unsafe { fq_ptr.r(n, n + r) };
            let rea = unsafe { rea_ptr.r(0, ng) };
            let out = Shared(job.out_slice, job.out_len);
            for j in part.j0..part.j1 {
                unsafe {
                    be_ptr.w(j, j + 1)[0] = dot(&p.k4, j, fqb) + dot(&p.k5, j, rea);
                }
            }
            for g in part.g0..part.g1 {
                if p.group_contacts[g].is_empty() {
                    continue;
                }
                let (a, b) = p.group_modes[g];
                let b1 = dot(&p.r3, g, fqb) + dot(&p.r4, g, rea);
                let bbar = 0.5 * (unsafe { b0_ptr.r(g, g + 1)[0] } + b1);
                let fq = unsafe { fq_ptr.r(a, b) };
                for &c in &p.group_contacts[g] {
                    let contact = &p.contacts[c];
                    let pos = (contact.modes.0..contact.modes.1)
                        .map(|k| p.hammer[k] * (fq[k - a] + p.bq[k] * p.a[k] * bbar))
                        .sum::<f64>()
                        + contact.lift * b1;
                    unsafe { out.w(c, c + 1)[0] = pos };
                }
            }
            (modal, true)
        }
        ContactOp::Finish => {
            let mut modal = 0.0;
            let mut ok = true;
            let forces = unsafe { std::slice::from_raw_parts(job.forces, job.forces_len) };
            let mode_contact = unsafe { std::slice::from_raw_parts(job.mode_contact, n) };
            let out = Shared(job.out_slice, job.out_len);
            let q_ptr = Shared::of(&mut s.q);
            let dv_ptr = Shared::of(&mut s.damped_v);
            let fq_ptr = Shared::of(&mut s.fq);
            let fv_ptr = Shared::of(&mut s.fv);
            let nq_ptr = Shared::of(&mut s.next_q);
            let nv_ptr = Shared::of(&mut s.next_v);
            let be_ptr = Shared::of(&mut s.board_end);
            let b0_ptr = Shared::of(&mut s.b0);
            let rea2_ptr = Shared::of(&mut s.rea2);
            let src2_ptr = Shared::of(&mut s.src2);
            let dd2_ptr = Shared::of(&mut s.dd2);
            // Phase A: board end position with held contact forces
            for j in part.j0..part.j1 {
                let mut nq = unsafe { be_ptr.r(j, j + 1)[0] };
                for (c, &fc) in forces.iter().enumerate() {
                    if fc != 0.0 {
                        nq += p.contact_response.data[c * r + j] * fc;
                    }
                }
                if !nq.is_finite() || nq.abs() > 1e5 {
                    ok = false;
                }
                unsafe { nq_ptr.w(n + j, n + j + 1)[0] = nq };
            }
            barrier.wait();
            // Phase B: string modes with bridge + contact forces, reactions, and post-contact positions
            let nqb = unsafe { nq_ptr.r(n, n + r) };
            for g in part.g0..part.g1 {
                let (a, b) = p.group_modes[g];
                let b1 = dot(&p.gm, g, nqb);
                let bbar = 0.5 * (unsafe { b0_ptr.r(g, g + 1)[0] } + b1);
                let qg = unsafe { q_ptr.r(a, b) };
                let dvg = unsafe { dv_ptr.r(a, b) };
                let fq = unsafe { fq_ptr.r(a, b) };
                let fv = unsafe { fv_ptr.r(a, b) };
                let nqg = unsafe { nq_ptr.w(a, b) };
                let nvg = unsafe { nv_ptr.w(a, b) };
                let mut rea2 = 0.0;
                for &c in &p.group_contacts[g] {
                    rea2 += p.contacts[c].lift * forces[c];
                }
                let (mut src2, mut dd2) = (0.0, 0.0);
                for k in a..b {
                    let i = k - a;
                    let mc = mode_contact[k];
                    let cf = if mc >= 0 { forces[mc as usize] } else { 0.0 };
                    let f = p.a[k] * bbar + cf * p.hammer[k];
                    let nq = fq[i] + p.bq[k] * f;
                    let nv = fv[i] + p.bv[k] * f;
                    if !nq.is_finite() || nq.abs() > 1e5 || !nv.is_finite() || nv.abs() > 1e5 {
                        ok = false;
                    }
                    rea2 += p.a[k] * 0.5 * (qg[i] + nq);
                    modal += f * (nq - qg[i])
                        - 0.5
                            * (nv * nv - dvg[i] * dvg[i]
                                + p.omega2[k] * (nq * nq - qg[i] * qg[i]));
                    nqg[i] = nq;
                    nvg[i] = nv;
                    src2 += p.cross[k] * nv;
                    dd2 += p.strain[k] * p.beta[k] * p.inverse[k] * nv;
                }
                unsafe {
                    rea2_ptr.w(g, g + 1)[0] = rea2;
                    src2_ptr.w(g, g + 1)[0] = src2;
                    dd2_ptr.w(g, g + 1)[0] = dd2;
                }
                for &c in &p.group_contacts[g] {
                    let contact = &p.contacts[c];
                    let pos = (contact.modes.0..contact.modes.1)
                        .map(|k| p.hammer[k] * nqg[k - a])
                        .sum::<f64>()
                        + contact.lift * b1;
                    unsafe { out.w(c, c + 1)[0] = pos };
                }
            }
            barrier.wait();
            // Phase C (P3): board end velocity, flow, string loss, and ledger
            let fvb = unsafe { fv_ptr.r(n, n + r) };
            let rea2 = unsafe { rea2_ptr.r(0, ng) };
            let src2 = unsafe { src2_ptr.r(0, ng) };
            let dd2 = unsafe { dd2_ptr.r(0, ng) };
            for j in part.j0..part.j1 {
                let k = n + j;
                let f = dot(&p.gt, j, rea2);
                let nv = fvb[j] + p.bv[k] * f;
                let qn = nqb[j];
                let qo = unsafe { q_ptr.r(k, k + 1)[0] };
                let dvb = unsafe { dv_ptr.r(k, k + 1)[0] };
                modal += f * (qn - qo)
                    - 0.5 * (nv * nv - dvb * dvb + p.omega2[k] * (qn * qn - qo * qo));
                let fin = dot(&p.k6, j, fvb)
                    + dot(&p.k7, j, rea2)
                    + dot(&p.e2, j, src2)
                    + dot(&p.e3, j, dd2);
                modal += 0.5 * (nv * nv - fin * fin);
                if !fin.is_finite() || fin.abs() > 1e5 {
                    ok = false;
                }
                unsafe { nv_ptr.w(k, k + 1)[0] = fin };
            }
            for g in part.g0..part.g1 {
                let (a, b) = p.group_modes[g];
                let b2 = dot(&p.r5, g, fvb) + dot(&p.r6, g, rea2) + dot(&p.r2, g, src2);
                let nvg = unsafe { nv_ptr.w(a, b) };
                modal += string_loss(p, (a, b), b2, nvg);
                if nvg.iter().any(|x| !x.is_finite() || x.abs() > 1e5) {
                    ok = false;
                }
            }
            (modal, ok)
        }
        ContactOp::Commit => {
            let q_ptr = Shared::of(&mut s.q);
            let v_ptr = Shared::of(&mut s.v);
            let nq_ptr = Shared::of(&mut s.next_q);
            let nv_ptr = Shared::of(&mut s.next_v);
            for g in part.g0..part.g1 {
                let (a, b) = p.group_modes[g];
                unsafe {
                    q_ptr.w(a, b).copy_from_slice(nq_ptr.r(a, b));
                    v_ptr.w(a, b).copy_from_slice(nv_ptr.r(a, b));
                }
            }
            if part.j0 < part.j1 {
                unsafe {
                    q_ptr
                        .w(n + part.j0, n + part.j1)
                        .copy_from_slice(nq_ptr.r(n + part.j0, n + part.j1));
                    v_ptr
                        .w(n + part.j0, n + part.j1)
                        .copy_from_slice(nv_ptr.r(n + part.j0, n + part.j1));
                }
            }
            (0.0, true)
        }
    };
    unsafe { *job.results.add(tid) = (val, ok) };
}
