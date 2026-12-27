//! Stop a long transient between impacts without silencing the resonator.
//! The owner of the inputs supplies the same assembly and run identity.
//! Intended for local continuation by the same binary, not interchange.
use super::ImpactAssembly;

type Result<T> = std::result::Result<T, String>;

// Whole multiples of every permitted FFT partition, with room for the
// differentiator and final two overlapping partitions after the last ray.
const HISTORY: usize = 2048;

/// Receiver input velocities in the *static* basis, before spatial
/// projection or any rounding for graphics. A new recording starts cold.
pub struct Recording {
    history: Vec<f64>,
    frame: u64,
    identity: [u8; 32],
}

impl Recording {
    /// Bind the immutable assembly, contact geometry, control stream and
    /// binary to a recording. The caller hashes these inputs into identity.
    pub fn new(p: &ImpactAssembly, identity: [u8; 32]) -> Result<Self> {
        if p.counters.samples != 0
            || p.field.is_some()
            || p.mic.delay_samples.1 + 512 > HISTORY
            || p.partner.as_ref().is_some_and(|r| r.delay_samples.1 + 512 > HISTORY)
            || p.atmospheric_propagation.is_some()
        {
            return Err(
                "continuation needs a cold finite-aperture receiver within its delay budget".into(),
            );
        }
        Ok(Self {
            history: vec![0.; HISTORY * p.r],
            frame: 0,
            identity,
        })
    }

    /// Record each completed step. A boundary can have sounding, stretched
    /// and partially damped spans. Wait until all impactors are back at rest.
    pub fn observe(&mut self, p: &ImpactAssembly) -> Result<bool> {
        self.observe_block(p, &p.st_v)
    }

    /// The same for an assembly observed in blocks: `Observed::motion` after
    /// every step, empty while a block is filling. Only a block that divides
    /// the 2,048 frames of the history can be complete at a boundary.
    pub fn observe_block(&mut self, p: &ImpactAssembly, motion: &[f64]) -> Result<bool> {
        if p.field.is_some() {
            return Err("continuation cannot carry an enclosed field".into());
        }
        let steps = (motion.len() / p.r) as u64;
        let waiting = (p.unobserved.len() / p.r) as u64;
        if self.frame.checked_add(steps + waiting) != Some(p.counters.samples)
            || !motion.len().is_multiple_of(p.r)
            || self.history.len() != HISTORY * p.r
        {
            return Err("nonconsecutive receiver trace".into());
        }
        for row in motion.chunks_exact(p.r) {
            let i = self.frame as usize % HISTORY * p.r;
            self.history[i..i + p.r].copy_from_slice(row);
            self.frame += 1;
        }
        Ok(self.ready(p))
    }

    fn ready(&self, p: &ImpactAssembly) -> bool {
        self.frame == p.counters.samples
            && p.field.is_none()
            && self.frame > 0
            && self.frame.is_multiple_of(HISTORY as u64)
            && p.busy.is_empty()
            && p.pending_on.is_empty()
            && p.last_error.is_none()
            && p.keys.iter().all(|k| {
                !k.active
                    && !k.relaxing
                    && k.finger.is_none()
                    && k.pending_strike.is_none()
                    && !k.refused
            })
    }

    /// Called only at a boundary returned by observe. No half-step is
    /// settled, no velocity is transformed, and no receiver is flushed.
    pub fn save(&self, p: &ImpactAssembly) -> Result<Vec<u8>> {
        if !self.ready(p) {
            return Err("impact or receiver block in flight".into());
        }
        let mut tape = Tape::Write([b"FSIR0001".as_slice(), &self.identity].concat());
        transfer(&mut p.clone(), &mut tape)?;
        let Tape::Write(mut bytes) = tape else {
            unreachable!()
        };
        for &v in &self.history {
            bytes.extend(v.to_le_bytes());
        }
        Ok(bytes)
    }

    /// Reconstitute the current modal basis from the prepared operators.
    /// As for the inputs, the caller first checks the integrity of the
    /// entire local file. On any error the partially loaded state is dropped.
    pub fn resume(
        mut p: ImpactAssembly,
        identity: [u8; 32],
        bytes: &[u8],
    ) -> Result<(ImpactAssembly, Self)> {
        let mut rec = Self::new(&p, identity)?;
        if bytes.len() < 72 || &bytes[..8] != b"FSIR0001" || bytes[8..40] != identity {
            return Err("different run or unknown continuation".into());
        }
        let mut tape = Tape::Read(&bytes[40..]);
        transfer(&mut p, &mut tape)?;
        tape.vector(&mut rec.history)?;
        rec.frame = p.counters.samples;
        if !matches!(tape, Tape::Read([])) || !rec.ready(&p) {
            return Err("invalid continuation boundary".into());
        }
        for v in rec.history.chunks_exact(p.r) {
            ImpactAssembly::observe_pressure(&mut p.mic, &mut p.extra_apertures, v)?;
            if let Some(other) = &mut p.partner {
                p.partner_pa = other.step_trace(v)?;
            }
        }
        p.st_v
            .copy_from_slice(&rec.history[rec.history.len() - p.r..]);
        Ok((p, rec))
    }
}

// One field order for both directions. No platform pointers, caches or
// native struct layout. All variable dimensions are bounded by the model.
enum Tape<'a> {
    Read(&'a [u8]),
    Write(Vec<u8>),
}
impl Tape<'_> {
    fn word(&mut self, x: &mut u64) -> Result<()> {
        match self {
            Self::Write(out) => out.extend(x.to_le_bytes()),
            Self::Read(data) => {
                let (word, rest) = data.split_first_chunk::<8>().ok_or("short continuation")?;
                *x = u64::from_le_bytes(*word);
                *data = rest;
            }
        }
        Ok(())
    }
    fn flag(&mut self, f: &mut bool) -> Result<()> {
        let mut x = u64::from(*f);
        self.word(&mut x)?;
        if x > 1 {
            return Err("bad flag".into());
        }
        *f = x != 0;
        Ok(())
    }
    fn number(&mut self, v: &mut f64) -> Result<()> {
        let mut x = v.to_bits();
        self.word(&mut x)?;
        *v = f64::from_bits(x);
        if !v.is_finite() {
            return Err("nonfinite motion in continuation".into());
        }
        Ok(())
    }
    fn vector(&mut self, v: &mut [f64]) -> Result<()> {
        for x in v {
            self.number(x)?;
        }
        Ok(())
    }
}

fn transfer(p: &mut ImpactAssembly, t: &mut Tape<'_>) -> Result<()> {
    let loading = matches!(t, Tape::Read(_));
    let mut count = p.active.len() as u64;
    t.word(&mut count)?;
    if count > p.keys.len().min(p.cfg.max_courses) as u64 {
        return Err("excess active spans".into());
    }
    let mut active = Vec::new();
    let mut masks = Vec::new();
    for i in 0..count as usize {
        let mut ci = if loading { 0 } else { p.active[i].ci as u64 };
        t.word(&mut ci)?;
        if ci >= p.keys.len() as u64 || active.contains(&(ci as usize)) {
            return Err("invalid active span index".into());
        }
        active.push(ci as usize);
        for &si in &p.keys[ci as usize].segs {
            let mut keep = !loading && p.active[i].segs.iter().any(|s| s.seg == si);
            t.flag(&mut keep)?;
            if !keep {
                masks.push((i, si));
            }
        }
    }
    if loading {
        p.rebuild(&active, &[])?;
        masks.retain(|&(i, si)| p.active[i].segs.iter().any(|s| s.seg == si));
        if !masks.is_empty() {
            p.rebuild(&[], &masks)?;
        }
        if !p.active.iter().map(|a| a.ci).eq(active) {
            return Err("missing active span".into());
        }
    }
    for a in &mut p.active {
        t.word(&mut a.age)?;
        for s in &mut a.segs {
            t.flag(&mut s.owed)?;
            t.vector(&mut s.owe)?;
            t.vector(&mut s.dn)?;
        }
    }
    for v in [&mut p.q, &mut p.v, &mut p.bq, &mut p.bvel] {
        t.vector(v)?;
    }
    for st in p.stretches.iter_mut().flatten() {
        t.vector(&mut st.u)?;
        t.vector(&mut st.w)?;
        t.number(&mut st.potential)?;
        t.flag(&mut st.dormant)?;
    }
    for k in &mut p.keys {
        for f in [&mut k.held, &mut k.silent, &mut k.latched] {
            t.flag(f)?;
        }
        let mut driven = k.driver_m.is_some();
        t.flag(&mut driven)?;
        if driven {
            t.number(k.driver_m.get_or_insert(0.))?;
        }
        let d = &mut k.follower;
        for v in [
            &mut d.height,
            &mut d.support,
            &mut d.closing_speed,
            &mut k.return_m_s,
            &mut k.engagement,
        ] {
            t.number(v)?;
        }
        for c in &mut k.contacts {
            t.number(&mut c.state.eps_max)?;
            t.number(&mut c.state.sig_max)?;
            t.flag(&mut c.enabled)?;
        }
    }
    t.number(&mut p.sustain)?;
    for f in [
        &mut p.unexcited,
        &mut p.sostenuto,
        &mut p.una_corda,
        &mut p.guides_moving,
    ] {
        t.flag(f)?;
    }
    let a = &mut p.ledger;
    for v in [
        &mut a.input_j,
        &mut a.stored_j,
        &mut a.string_loss_j,
        &mut a.board_loss_j,
        &mut a.damper_loss_j,
        &mut a.felt_loss_j,
        &mut a.shank_loss_j,
        &mut a.catch_loss_j,
        &mut a.retired_j,
        &mut a.coupling_j,
        &mut a.residual_j,
    ] {
        t.number(v)?;
    }
    let c = &mut p.counters;
    for u in [
        &mut c.samples,
        &mut c.note_ons,
        &mut c.refused_note_ons,
        &mut c.rebuilds,
        &mut c.retirements,
        &mut c.forced_retirements,
        &mut c.contact_failures,
        &mut c.clipped_samples,
        &mut c.stretch_out_of_domain,
    ] {
        t.word(u)?;
    }
    t.number(&mut c.peak_pa)
}
