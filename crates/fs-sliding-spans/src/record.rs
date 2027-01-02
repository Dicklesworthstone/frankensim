//! Continuous acquisition on the worklet's thread-local engine.
//! One call is one 48 kHz frame. Never sleeps, rewinds or flushes during
//! silence. The caller owns the frame budget and polls between frames.
//! The band, arm, contacts and eight support channels step exactly as in
//! `render`. Use one host or the other on a given thread, never both.
use super::{BLOCK, CARD, ENGINE, Invalid, LIMBS, PLUCK, POSE, Ports, limbs, pluck, pose};

/// State at one frame boundary for comparing alternative controls.
/// Includes propagation, coating and hand histories. Only the immutable
/// constitutive table is shared. Observations are written on the next call.
pub struct Checkpoint(super::LiveControl);

pub fn checkpoint() -> Result<Checkpoint, Invalid> {
    ENGINE.with_borrow(|v| v.clone().map(Checkpoint).ok_or(Invalid::Drive))
}

impl Checkpoint {
    pub fn restore(&self) {
        ENGINE.with_borrow_mut(|v| *v = Some(self.0.clone()));
    }

    /// Installed length, tension, line mass, requested bearing multiplier.
    pub fn line(&self, i: usize) -> Option<[f64; 4]> {
        let v = &self.0;
        let w = v.system.assembly.wires.get(i)?.propagation;
        (i < v.system.strings.len()).then_some([w[0], w[1], w[2], v.bearing[i]])
    }
}

/// A safe alternative to writing the Wasm coefficient buffer. Returns
/// the byte count for init, grasp or pluck_with.
pub fn coefficients(values: &[f64]) -> Result<usize, Invalid> {
    CARD.with_borrow_mut(|dst| {
        dst.get_mut(..values.len())
            .ok_or(Invalid::Size)?
            .copy_from_slice(values);
        Ok(std::mem::size_of_val(values))
    })
}

/// One 96 kHz sample. Normal load is positive in compression. Traction
/// acts on the cable. Positive traction times slip heats the coating.
#[derive(Clone, Copy, Default)]
pub struct Contact {
    pub load_n: [f64; 2],
    pub traction_n: [f64; 2],
    pub slip_m_s: [f64; 2],
    pub rise_k: f64,
    pub finger_n: [f64; 2],
    pub velocity_m_s: [f64; 2],
    pub length_fraction: f64,
    pub station_m: f64,
    pub draw_m_s: f64,
    pub draw_m: f64,
    pub pressure_n: f64,
}

/// Four bits per cable, two per edge. Absent, adhered, sliding either
/// way. The tolerance is ten times the pair solve's speed residual.
pub fn states(crossings: &[Contact; 4]) -> u16 {
    let mut bits = 0;
    for (i, c) in crossings.iter().enumerate() {
        for k in 0..2 {
            let state = if c.load_n[k] == 0. {
                0
            } else if c.slip_m_s[k].abs() <= 1e-9 {
                1
            } else if c.slip_m_s[k] > 0. {
                2
            } else {
                3
            };
            bits |= state << (4 * i + 2 * k);
        }
    }
    bits
}

#[derive(Clone, Copy, Default)]
pub struct Sample {
    pub contact: [Contact; 4],
    pub force_n: Ports,
    pub velocity_m_s: Ports,
}

impl Sample {
    /// Four 16-value contact rows followed by eight support forces and
    /// eight collocated velocities. Shared by live and continuous hosts.
    #[must_use]
    pub fn meters(&self) -> [f32; 80] {
        let mut result = [0.; 80];
        for (row, c) in result.chunks_exact_mut(16).zip(self.contact) {
            let values = [
                c.load_n,
                c.traction_n,
                c.slip_m_s,
                c.finger_n,
                c.velocity_m_s,
                [c.rise_k, c.length_fraction],
                [c.station_m, c.draw_m_s],
                [c.draw_m, c.pressure_n],
            ];
            for (y, &x) in row.iter_mut().zip(values.as_flattened()) {
                *y = x as f32;
            }
        }
        result[64..72].copy_from_slice(&self.force_n.map(|x| x as f32));
        result[72..].copy_from_slice(&self.velocity_m_s.map(|x| x as f32));
        result
    }

    /// Simultaneous powers in W. First the eight signed powers into the
    /// mount, then four tangential draw powers, four sliding losses and
    /// four passing-pad powers. The last group uses the mean velocity
    /// because the transverse pad force divides equally over both sites.
    /// Normal work and energy stored in the moving band are not included.
    #[must_use]
    pub fn power(&self) -> [f64; 20] {
        let mut p = [0.; 20];
        for (i, (&f, v)) in self.force_n.iter().zip(self.velocity_m_s).enumerate() {
            p[i] = f * v;
        }
        for (i, c) in self.contact.iter().enumerate() {
            let dot = |a: [f64; 2], b: [f64; 2]| a[0] * b[0] + a[1] * b[1];
            p[8 + i] = (c.traction_n[0] + c.traction_n[1]) * c.draw_m_s;
            p[12 + i] = dot(c.traction_n, c.slip_m_s);
            p[16 + i] = dot(c.finger_n, c.velocity_m_s);
        }
        p
    }
}

#[test]
fn g1_opposed_belt_pads_heat_even_at_zero_net_pull() {
    // Two rollers with opposing surface velocities. Averaging the
    // tractions or the velocities before multiplying would give zero.
    let mut s = Sample::default();
    s.force_n[5] = 12.;
    s.velocity_m_s[5] = -0.25;
    s.contact[1].draw_m_s = 0.5;
    s.contact[1].traction_n = [3., -3.];
    s.contact[1].slip_m_s = [0.75, -0.25];
    s.contact[2].finger_n = [0.5, -2.];
    s.contact[2].velocity_m_s = [1., -1.25];
    let mut expected = [0.; 20];
    expected[5] = -3.;
    expected[13] = 3.;
    expected[18] = 3.;
    assert_eq!(s.power(), expected);
}

pub(super) fn read(v: &super::LiveControl) -> Sample {
    let mut sample = Sample {
        force_n: v.filter[(v.system.step - 1) & 15],
        velocity_m_s: v.velocity,
        ..Sample::default()
    };
    for (slot, s) in sample.contact.iter_mut().zip(&v.system.strings) {
        *slot = Contact {
            load_n: s.loads,
            traction_n: s.shear,
            slip_m_s: s.slip,
            rise_k: s.rise(),
            finger_n: s.outside,
            velocity_m_s: s.moving(),
            length_fraction: s.ratio,
            station_m: s.contact,
            draw_m_s: s.speed,
            draw_m: s.position,
            pressure_n: s.pressure,
        };
    }
    sample
}

/// Returns the two steps and the same band-limited port forces (N)
/// presented to the live receiver. Reinitialize after a failed solve.
pub fn frame() -> Result<([Sample; 2], [f32; 8]), Invalid> {
    ENGINE.with_borrow_mut(|engine| {
        let v = engine.as_mut().ok_or(Invalid::Drive)?;
        if v.system.failed {
            return Err(Invalid::Singular);
        }
        let mut pair = [Sample::default(); 2];
        v.system.failed = true;
        for sample in &mut pair {
            if !v.sample() {
                return Err(Invalid::Singular);
            }
            *sample = read(v);
            for s in &mut v.system.strings {
                s.reactions = [0.; 2];
            }
        }
        let forces = v.forces();
        if forces.iter().any(|y| !y.is_finite() || y.abs() > 100.) {
            return Err(Invalid::Singular);
        }
        v.system.failed = false;
        Ok((pair, forces.map(|y| y as f32)))
    })
}

/// Same offsets and units as the three worklet exports.
pub fn posture() -> ([f32; 48], [f32; 84], [f32; 24]) {
    pose();
    limbs();
    pluck();
    (
        POSE.with_borrow(|v| *v),
        LIMBS.with_borrow(|v| *v),
        PLUCK.with_borrow(|v| *v),
    )
}

/// One channel of the last live block, for native/live interoperation checks.
pub fn channel(i: usize) -> Option<[f32; 128]> {
    if i >= 8 {
        return None;
    }
    BLOCK.with_borrow(|x| x[i * super::CHANNEL..].first_chunk().copied())
}
