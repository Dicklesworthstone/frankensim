//! A solve put down and taken up again: by another process, on another day, on another machine of the same kind.
//! A crash simulation that outlasts its night, a bridge's year of traffic in slices of an hour, a long piece on
//! slow drums. What went on is a set of numbers: where every body is and was, what every relaxing material and
//! every enclosed wave remembers, what is still on its way to a receiver. The rest (grids, matrices, factors,
//! tables) follows from the description, so it is not kept: the reader builds the same assembly again and is
//! handed the numbers.
//!
//! One walk serves both ways ([`Carry`]): each owner of history lists its numbers once, and the same list writes
//! them and reads them back, so the two cannot drift apart. The numbers are kept with all their bits. A solve
//! that was put down goes on with exactly the steps it would have made (tests below).
//!
//! What is refused: histories that this list does not hold (a closed body's observer, retained tangential
//! contact, mutual resistance of several bodies), a different assembly, a different clock, and bytes that end
//! early or too late. What cannot be noticed: another description with the same names and counts.

use crate::live::Live;
use crate::{Body, Contact, Instrument, OutputFilter, Strike};

/// The first bytes of every record. Another list of numbers gets another word here.
const WORD: &[u8; 8] = b"fsvkst06";

/// The numbers on their way out or back in.
pub struct Carry {
    bytes: Vec<u8>,
    /// Where the reader stands; `None` while writing.
    at: Option<usize>,
}

impl Carry {
    /// An empty record to write into.
    #[must_use]
    pub fn out() -> Carry {
        Carry { bytes: WORD.to_vec(), at: None }
    }

    /// A record to read from.
    ///
    /// # Errors
    /// Refuses bytes that do not begin as a record does.
    pub fn back(bytes: Vec<u8>) -> Result<Carry, String> {
        if !bytes.starts_with(WORD) { return Err("these bytes are no suspended solve".into()); }
        Ok(Carry { bytes, at: Some(WORD.len()) })
    }

    /// The bytes written, or an error if a reader has not come to the end of them.
    ///
    /// # Errors
    /// Refuses a record that holds more than was asked of it.
    pub fn done(self) -> Result<Vec<u8>, String> {
        match self.at {
            Some(at) if at != self.bytes.len() => Err(format!("{} bytes of the suspended solve were not asked for", self.bytes.len() - at)),
            _ => Ok(self.bytes),
        }
    }

    pub(crate) fn reading(&self) -> bool { self.at.is_some() }

    fn word(&mut self, x: u64) -> Result<u64, String> {
        let Some(at) = self.at else {
            self.bytes.extend_from_slice(&x.to_le_bytes());
            return Ok(x);
        };
        let eight = self.bytes.get(at..at + 8).and_then(|b| b.try_into().ok()).ok_or("the suspended solve ends early")?;
        self.at = Some(at + 8);
        Ok(u64::from_le_bytes(eight))
    }

    pub fn real(&mut self, x: &mut f64) -> Result<(), String> {
        *x = f64::from_bits(self.word(x.to_bits())?);
        Ok(())
    }

    pub fn count(&mut self, x: &mut usize) -> Result<(), String> {
        *x = usize::try_from(self.word(*x as u64)?).map_err(|e| e.to_string())?;
        Ok(())
    }

    pub fn flag(&mut self, x: &mut bool) -> Result<(), String> {
        *x = self.word(u64::from(*x))? != 0;
        Ok(())
    }

    /// A number that both sides must know already.
    pub fn same(&mut self, what: &str, x: usize) -> Result<(), String> {
        let mut kept = x;
        self.count(&mut kept)?;
        if kept == x { Ok(()) } else { Err(format!("{what}: the suspended solve has {kept}, this assembly {x}")) }
    }

    /// A setting that both sides must have alike, to its last bit.
    pub fn alike(&mut self, what: &str, x: f64) -> Result<(), String> {
        let mut kept = x;
        self.real(&mut kept)?;
        if kept.to_bits() == x.to_bits() { Ok(()) } else { Err(format!("{what}: the suspended solve has {kept}, this assembly {x}")) }
    }

    /// Numbers whose count belongs to the assembly.
    pub fn reals(&mut self, what: &str, x: &mut [f64]) -> Result<(), String> {
        self.same(what, x.len())?;
        x.iter_mut().try_for_each(|x| self.real(x))
    }

    /// Numbers whose count is part of the history.
    pub fn list(&mut self, x: &mut Vec<f64>) -> Result<(), String> {
        let mut n = x.len();
        self.count(&mut n)?;
        self.bounded(n)?;
        x.resize(n, 0.0);
        x.iter_mut().try_for_each(|x| self.real(x))
    }

    /// A count read from a record is no larger than the record.
    pub(crate) fn bounded(&self, n: usize) -> Result<(), String> {
        if n <= self.bytes.len() { Ok(()) } else { Err(format!("the suspended solve asks for {n} entries")) }
    }

    fn footprint(&mut self, x: &mut Vec<(usize, usize, f64)>) -> Result<(), String> {
        let mut n = x.len();
        self.count(&mut n)?;
        self.bounded(n)?;
        x.resize(n, (0, 0, 0.0));
        for (body, node, weight) in x {
            self.count(body)?;
            self.count(node)?;
            self.real(weight)?;
        }
        Ok(())
    }
}

impl Body {
    fn pass_on(&mut self, c: &mut Carry) -> Result<(), String> {
        let name = self.name.clone();
        for numbers in [&mut self.w, &mut self.wp, &mut self.wn, &mut self.f, &mut self.bias, &mut self.lw, &mut self.lwp, &mut self.g] {
            c.reals(&name, numbers)?;
        }
        for x in [&mut self.psi, &mut self.psi_next, &mut self.r_prev, &mut self.budget, &mut self.radiated_j] { c.real(x)?; }
        c.flag(&mut self.sav)?;
        c.same(&name, usize::from(self.viscosity.is_some()) + 2 * usize::from(self.modal.is_some()) + 4 * usize::from(self.shape_damping.is_some())
            + 8 * usize::from(self.film.is_some()) + 16 * usize::from(self.edge.is_some()) + 32 * usize::from(self.pillow.is_some()) + 64 * usize::from(self.vk.is_some()) + 128 * usize::from(self.held.is_some()))?;
        if let Some(v) = &mut self.viscosity {
            c.real(&mut v.dissipated_j)?;
            c.real(&mut v.last_j)?;
        }
        if let Some(m) = &mut self.modal { c.real(&mut m.dissipated_j)?; }
        if let Some(s) = &mut self.shape_damping { c.real(&mut s.dissipated_j)?; }
        if let Some(film) = &mut self.film { film.pass_on(c)?; }
        if let Some(edge) = &mut self.edge { edge.pass_on(c)?; }
        if let Some(pillow) = &mut self.pillow { pillow.pass_on(c)?; }
        if let Some(v) = &mut self.vk {
            c.reals("the stress function", &mut v.f)?;
            c.reals("the stress function's load", &mut v.q)?;
        }
        Ok(())
    }
}

impl Contact {
    fn pass_on(&mut self, c: &mut Carry) -> Result<(), String> {
        c.footprint(&mut self.a)?;
        c.footprint(&mut self.b)?;
        for x in [&mut self.gap, &mut self.d_now, &mut self.peak_force, &mut self.force, &mut self.series_compliance] { c.real(x)?; }
        c.flag(&mut self.active)?;
        c.same("crushing contacts", usize::from(self.crush.is_some()))?;
        if let Some(crush) = &mut self.crush { c.real(&mut crush.deepest)?; }
        Ok(())
    }
}

impl Instrument {
    /// Everything that has happened, out of this instrument or into it. A reader has built the same bodies and
    /// contacts first.
    pub(crate) fn pass_on(&mut self, c: &mut Carry) -> Result<(), String> {
        if !self.mindlin_contacts.is_empty() || !self.mutual_radiation.is_empty()
            || self.mics.iter().any(|m| m.closed.is_some() || !m.closed_more.is_empty() || m.closed_alignment.is_some())
        {
            return Err("retained tangential contact, mutual resistance and a closed body's observer hold histories that are not carried".into());
        }
        // A static load that is coming on follows from the step's number, which is carried, as is the bias it has reached.
        if self.contact_failure.is_some() { return Err("a solve that has failed does not go on".into()); }
        if !self.prepared { self.prepare(); }
        let mut rate = self.rate;
        c.real(&mut rate)?;
        if rate.to_bits() != self.rate.to_bits() { return Err(format!("the suspended solve steps {rate} times a second, this one {}", self.rate)); }
        let mut step = usize::try_from(self.step_index).map_err(|e| e.to_string())?;
        c.count(&mut step)?;
        self.step_index = step as u64;
        c.same("bodies", self.bodies.len())?;
        for body in &mut self.bodies { body.pass_on(c)?; }
        c.same("cavities", self.cavities.len())?;
        for cavity in &mut self.cavities {
            c.same("vents", usize::from(cavity.port.is_some()))?;
            if let Some(q) = &mut cavity.port { q.pass_on(c)?; }
        }
        c.same("sets of enclosed waves", self.air_modes.len())?;
        for air in &mut self.air_modes {
            c.reals("enclosed waves", &mut air.x)?;
            c.reals("enclosed waves", &mut air.xp)?;
            c.reals("enclosed waves", &mut air.y)?;
            c.same("wall layers", usize::from(air.layers.is_some()))?;
            if let Some(layers) = &mut air.layers {
                c.reals("wall layers", &mut layers.u)?;
                c.reals("wall layers", &mut layers.r)?;
            }
        }
        c.same("dipoles", usize::from(self.rad_dipole.is_some()))?;
        if let Some(dipole) = &mut self.rad_dipole { c.real(&mut dipole.radiated_j)?; }
        c.same("paired openings", self.paired_radiation.len())?;
        for pair in &mut self.paired_radiation { pair.pass_on(c)?; }
        c.same("openings", self.opening_waves.len())?;
        for opening in &mut self.opening_waves { opening.pass_on(c)?; }
        c.same("absorbing faces", self.absorbing_faces.len())?;
        for face in &mut self.absorbing_faces {
            c.reals("absorbing faces", &mut face.entered)?;
            c.real(&mut face.taken_j)?;
        }
        c.same("frames", self.frames.len())?;
        for frame in &mut self.frames { frame.pass_on(c)?; }
        c.same("passing waves", self.passing_waves.len())?;
        for wave in &self.passing_waves { wave.recognise(c)?; }
        c.same("lossy mounts", self.lossy_mounts.len())?;
        for (_, mount) in &mut self.lossy_mounts { mount.pass_on(c)?; }
        c.same("contacts", self.contacts.len())?;
        for contact in &mut self.contacts { contact.pass_on(c)?; }
        c.same("frictions", self.frictions.len())?;
        for friction in &mut self.frictions {
            c.real(&mut friction.force)?;
            c.flag(&mut friction.stuck)?;
        }
        let mut applied: Vec<f64> = self.friction_work.applied.iter().flatten().copied().collect();
        c.list(&mut applied)?;
        self.friction_work.applied = applied.chunks_exact(2).map(|pair| [pair[0], pair[1]]).collect();
        let mut strikes = self.strikes.len();
        c.count(&mut strikes)?;
        c.bounded(strikes)?;
        self.strikes.resize(strikes, Strike { time: 0.0, striker: 0, contact: 0, speed: 0.0, clear: 0.0, done: true });
        for s in &mut self.strikes {
            for x in [&mut s.time, &mut s.speed, &mut s.clear] { c.real(x)?; }
            c.count(&mut s.striker)?;
            c.count(&mut s.contact)?;
            c.flag(&mut s.done)?;
            if s.striker >= self.bodies.len() || s.contact >= self.contacts.len() { return Err("a suspended blow names a body or contact that is not there".into()); }
        }
        let mut swings = self.launches.len();
        c.count(&mut swings)?;
        c.bounded(swings)?;
        self.launches.resize_with(swings, Default::default);
        for (body, launch) in &mut self.launches {
            c.count(body)?;
            launch.pass_on(c)?;
            if self.bodies.get(*body).is_none_or(|b| !launch.fits(b.n, self.contacts.len())) {
                return Err("a suspended swing names a body or contact that is not there".into());
            }
        }
        if self.frames.iter().any(|frame| !frame.pushed_by_known(self.contacts.len())) {
            return Err("a suspended frame is pushed by a contact that is not there".into());
        }
        c.same("drives", self.drives.len())?;
        for drive in &mut self.drives {
            let mut knots: Vec<f64> = drive.knots.iter().flat_map(|k| [k.0, k.1]).collect();
            c.list(&mut knots)?;
            drive.knots = knots.chunks_exact(2).map(|k| (k[0], k[1])).collect();
        }
        c.same("receivers", self.mics.len())?;
        for mic in &mut self.mics {
            c.reals("sound on its way", &mut mic.ring)?;
            c.real(&mut mic.hp.0)?;
            c.real(&mut mic.hp.1)?;
        }
        for contact in &self.contacts {
            if contact.a.iter().chain(&contact.b).any(|&(body, node, _)| self.bodies.get(body).is_none_or(|b| node >= b.n)) {
                return Err("a suspended contact names a place that is not there".into());
            }
        }
        Ok(())
    }
}

impl OutputFilter {
    fn pass_on(&mut self, c: &mut Carry) -> Result<(), String> {
        let (history, place) = match self {
            Self::Same(last) => return c.real(last),
            Self::Down(filter, last) => {
                c.real(last)?;
                (&mut filter.history, &mut filter.next)
            }
            Self::Up(filter) => (&mut filter.history, &mut filter.newest),
        };
        c.reals("an output filter", history)?;
        c.count(place)?;
        if *place < history.len() { Ok(()) } else { Err("an output filter stands outside its own window".into()) }
    }
}

impl Live {
    fn pass_on(&mut self, c: &mut Carry) -> Result<(), String> {
        // Strikers were added as blows overlapped. A reader adds them again in the same order, so that every body
        // and contact has the number it had.
        let mut slots: Vec<(usize, usize, usize)> = self.strikers.iter().map(|&(body, contact)| (body, contact, 0)).collect();
        for (kind, k) in self.kinds.iter().enumerate() { slots.extend(k.1.iter().map(|&(body, contact)| (body, contact, kind + 1))); }
        slots.sort_unstable();
        c.same("kinds of striker", self.kinds.len())?;
        let mut count = slots.len();
        c.count(&mut count)?;
        c.bounded(count)?;
        if count < slots.len() { return Err(format!("the suspended solve has {count} strikers, this one already {}", slots.len())); }
        if !self.ins.prepared { self.ins.prepare(); }
        for i in 0..count {
            let mut slot = slots.get(i).copied().unwrap_or_default();
            for part in [&mut slot.0, &mut slot.1, &mut slot.2] { c.count(part)?; }
            match slots.get(i) {
                Some(own) if *own == slot => {}
                None if slot.2 <= self.kinds.len() && self.add_slot(slot.2.checked_sub(1)) == (slot.0, slot.1) => {}
                _ => return Err(format!("striker {i} is not the one the suspended solve had")),
            }
        }
        self.ins.pass_on(c)?;
        c.count(&mut self.phase)?;
        if self.phase >= self.frames_per_step { return Err("an output clock outside its own step".into()); }
        self.heard.pass_on(c)?;
        c.same("further receivers", self.others.len())?;
        for (filter, last) in &mut self.others {
            filter.pass_on(c)?;
            c.real(last)?;
        }
        c.same("sums round a free body", usize::from(self.round.is_some()))?;
        if let Some(round) = &mut self.round { round.pass_on(c)?; }
        c.flag(&mut self.asleep)?;
        c.count(&mut self.quiet_samples)?;
        c.count(&mut self.sleep_frames)?;
        for x in [&mut self.ke_peak, &mut self.sleep_peak, &mut self.sleep_force, &mut self.kinetic, &mut self.force] { c.real(x)?; }
        let mut strokes = usize::try_from(self.strokes).map_err(|e| e.to_string())?;
        c.count(&mut strokes)?;
        self.strokes = strokes as u64;
        c.same("force actuators", usize::from(self.pedal.is_some()))?;
        if let Some(pedal) = &mut self.pedal { pedal.pass_on(c)?; }
        Ok(())
    }

    /// Put this solve down: everything that has happened in it, as bytes. It could itself go on from here.
    ///
    /// # Errors
    /// Refuses a history that the record does not hold (see the module) and a solve that has failed.
    pub fn suspend(&mut self) -> Result<Vec<u8>, String> {
        let mut c = Carry::out();
        self.pass_on(&mut c)?;
        c.done()
    }

    /// Take a suspended solve up again. This piece was just built from the same description, at the same grid and
    /// receivers, and has not been struck; it goes on with the very steps the other would have made.
    ///
    /// # Errors
    /// Refuses the record of another assembly or clock and bytes of another length. This piece is then spent.
    pub fn take_up(&mut self, record: Vec<u8>) -> Result<(), String> {
        let mut c = Carry::back(record)?;
        self.pass_on(&mut c)?;
        c.done().map(|_| ())
    }
}

#[cfg(test)]
mod tests {
    use super::Carry;
    use crate::kit_cards::{Setup, playable};
    use crate::live::Live;
    use crate::passing_wave::PlaneWave;

    /// Steps `live` over `frames` output samples with the blows that fall into them.
    fn play(live: &mut Live, frames: std::ops::Range<usize>, blows: &[(usize, f64, f64, f64)]) -> Vec<u32> {
        let mut out = Vec::new();
        for at in frames {
            for &(when, x, y, speed) in blows { if when == at { live.strike(x, y, speed); } }
            let mut one = [0.0f32];
            live.read_pressure(&mut one).unwrap();
            out.push(one[0].to_bits());
        }
        out
    }

    /// A tarpaulin over a tank under hail, a gong, a pair of plates on a stand: put down between two blows whose
    /// sound overlaps and taken up by a newly built assembly, the solve gives the same bits as the whole one. The
    /// check can tell: with a single remembered number changed in its last place the bits differ.
    fn goes_on_as_if_never_stopped(build: impl Fn() -> Live) {
        // Three blows, two of them closer together than one contact lasts, so that a second striker is at work.
        let blows = [(240, 0.03, 0.01, 2.0), (1700, -0.05, 0.02, 3.0), (1716, 0.02, -0.04, 1.5), (3100, 0.0, 0.05, 2.5)];
        let (stop, end) = (1733, 5000);
        let mut whole = build();
        let expected = play(&mut whole, 0..end, &blows);
        let mut first = build();
        let mut heard = play(&mut first, 0..stop, &blows);
        let record = first.suspend().unwrap();
        // Writing changes nothing: the one that was put down could itself go on.
        assert_eq!(first.suspend().unwrap(), record);
        let mut second = build();
        second.take_up(record.clone()).unwrap();
        assert_eq!(second.suspend().unwrap(), record, "what was read is what was written");
        heard.extend(play(&mut second, stop..end, &blows));
        assert!(expected.iter().any(|x| *x != 0), "nothing sounded");
        let first_other = expected.iter().zip(&heard).position(|(a, b)| a != b);
        assert_eq!(first_other, None, "the two part at this sample, put down at {stop}");
        assert_eq!(whole.suspend().unwrap(), second.suspend().unwrap(), "and end in the same state");

        let mut other = build();
        let mut wrong = Carry::back(record.clone()).unwrap();
        other.pass_on(&mut wrong).unwrap();
        let body = other.target;
        let node = other.instrument().bodies[body].nodes() / 2;
        let w = &mut other.ins.bodies[body].w[node];
        *w = f64::from_bits(w.to_bits() + (1 << 30));
        assert_ne!(play(&mut other, stop..end, &blows), expected[stop..], "a changed history must be heard");

        let mut short = record.clone();
        short.truncate(record.len() - 8);
        assert!(build().take_up(short).is_err(), "a record that ends early");
        let mut long = record;
        long.extend_from_slice(&[0; 8]);
        assert!(build().take_up(long).is_err(), "a record that goes on");
        assert!(build().take_up(b"something else".to_vec()).is_err());
    }

    #[test]
    fn two_heads_over_enclosed_air_with_wires() {
        goes_on_as_if_never_stopped(|| playable("snare", 3.0, &Setup::default()).unwrap());
    }

    #[test]
    fn a_large_two_headed_vessel_with_a_felt_striker() {
        goes_on_as_if_never_stopped(|| playable("kick", 3.0, &Setup::default()).unwrap());
    }

    #[test]
    fn a_thin_plate_that_stretches() {
        goes_on_as_if_never_stopped(|| playable("crash", 4.0, &Setup::default()).unwrap());
    }

    #[test]
    fn two_plates_that_rattle_with_friction_under_a_pull_rod() {
        goes_on_as_if_never_stopped(|| {
            let mut live = playable("hihat", 4.0, &Setup::default()).unwrap();
            live.set_hihat_pedal(60.0, 0.05).unwrap();
            live
        });
    }

    /// Machines on felt feet: what their mounts still hold belongs to the state.
    #[test]
    fn two_plates_whose_felts_remember_what_they_were_pressed_by() {
        let on = |tangent: f64| {
            let setup = Setup { felts: Some([1.0e5, 2.0e5, tangent]), ..Setup::default() };
            let mut live = playable("hihat", 4.0, &setup).unwrap();
            live.set_hihat_pedal(60.0, 0.05).unwrap();
            live
        };
        goes_on_as_if_never_stopped(|| on(0.25));
        let record = on(0.25).suspend().unwrap();
        assert!(on(0.25).take_up(record.clone()).is_ok());
        assert!(on(0.3).take_up(record.clone()).is_err(), "another loss");
        assert!(playable("hihat", 4.0, &Setup::default()).unwrap().take_up(record).is_err(), "no felts");
    }

    /// A window under an aircraft, a drum beside a louder one: put down while the wave is over it.
    #[test]
    fn a_surface_under_a_passing_wave() {
        let under = |level: f64| {
            let mut live = playable("tom-12", 3.0, &Setup::default()).unwrap();
            let samples = (0..12_000).map(|i| level * (0.02 * f64::from(i)).sin()).collect();
            let wave = PlaneWave { samples, rate: 48_000.0, starts: 0.0, reference: [0.4, 0.0, 0.3], travels: [-0.4, 0.0, -0.3] };
            let head = live.target;
            live.ins.attach_passing_wave(wave, &[head]).unwrap();
            live
        };
        goes_on_as_if_never_stopped(|| under(3.0));
        let record = under(3.0).suspend().unwrap();
        assert!(under(3.0).take_up(record.clone()).is_ok());
        assert!(under(4.0).take_up(record.clone()).is_err(), "another wave");
        assert!(playable("tom-12", 3.0, &Setup::default()).unwrap().take_up(record).is_err(), "no wave");
    }

    #[test]
    fn a_record_of_another_assembly_is_refused() {
        let small = |name: &str, scale: f64| playable(name, scale, &Setup::default()).unwrap();
        let record = small("snare", 3.0).suspend().unwrap();
        assert!(small("kick", 3.0).take_up(record.clone()).is_err());
        assert!(small("snare", 4.0).take_up(record).is_err());
    }
}
