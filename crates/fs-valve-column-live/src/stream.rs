//! A device driven by rows of numbers, the same way from a file, a test and
//! a browser. A row is a frame count and either the values of [`Drive`] or,
//! where a body works the device, the values of [`Orders`]. Values move
//! linearly to the row over its frames. A piston is ordered at once.

use crate::{Body, Column, Device, Drive, Frame, Orders};

/// Values in one row of controls.
pub const ROW: usize = Drive::LEN + 1;
/// Values in one row of orders.
pub const ORDER_ROW: usize = Orders::LEN + 1;
/// Values in one output frame.
pub const PROBES: usize = 9;

/// A device being played.
pub struct Stream {
    device: Device,
    column: Option<Column>,
    body: Option<Body>,
    drive: [f64; Drive::LEN],
    orders: [f64; Orders::LEN],
    // Flow that left the lungs in the last frame. The body bills it in the
    // next one, which may belong to the next row.
    supplied: f64,
    linear: bool,
}

fn checked<const N: usize>(row: &[f64]) -> Result<(usize, [f64; N]), &'static str> {
    let bad = "invalid row";
    if row.len() != N + 1 || !row.iter().all(|x| x.is_finite()) || !(1.0..=4.8e7).contains(&row[0])
    {
        return Err(bad);
    }
    Ok((row[0] as usize, row[1..].try_into().map_err(|_| bad)?))
}

fn between<const N: usize>(a: &[f64; N], b: &[f64; N], t: f64) -> [f64; N] {
    std::array::from_fn(|i| a[i] + t * (b[i] - a[i]))
}

fn finite(frame: &Frame) -> Result<(), &'static str> {
    if frame.outlet_m3_s.is_finite() && frame.inlet_pa.is_finite() && frame.edge_m[1].is_finite() {
        return Ok(());
    }
    Err("the solve left the finite numbers")
}

impl Stream {
    /// Nothing sounds until the first row arrives.
    #[must_use]
    pub fn new(device: Device, linear: bool) -> Self {
        Self {
            device,
            column: None,
            body: None,
            drive: [0.0; Drive::LEN],
            orders: [0.0; Orders::LEN],
            supplied: 0.0,
            linear,
        }
    }

    /// Bring a fresh device, and a rested body, with the next row.
    pub fn reset(&mut self) {
        (self.column, self.body) = (None, None);
    }

    fn column_at(&mut self, at: Drive) -> Result<&mut Column, &'static str> {
        if self.column.is_none() {
            let mut fresh = Column::new(&self.device, at)?;
            fresh.set_finite_amplitude(!self.linear);
            self.column = Some(fresh);
        }
        self.column.as_mut().ok_or("no device")
    }

    /// Run one row of controls. `each` receives every frame and the device
    /// after it.
    ///
    /// # Errors
    /// Refuses a row that is not finite or has no frames, a device that
    /// cannot be built, and a state that stopped being finite.
    pub fn row(
        &mut self,
        row: &[f64],
        mut each: impl FnMut(&Frame, &Column),
    ) -> Result<(), &'static str> {
        let (count, next) = checked::<{ Drive::LEN }>(row)?;
        let last = if self.column.is_some() {
            self.drive
        } else {
            next
        };
        self.drive = next;
        let column = self.column_at(Drive::from_values(&next))?;
        for k in 1..=count {
            let at = between(&last, &next, k as f64 / count as f64);
            let frame = column.frame(Drive::from_values(&at));
            finite(&frame)?;
            each(&frame, column);
        }
        Ok(())
    }

    /// Run one row of orders to the body.
    ///
    /// # Errors
    /// As [`Self::row`], and when the hand cannot work the device.
    pub fn order(
        &mut self,
        row: &[f64],
        mut each: impl FnMut(&Frame, &Column, &Body),
    ) -> Result<(), &'static str> {
        let (count, next) = checked::<{ Orders::LEN }>(row)?;
        let wanted = Orders::from_values(&next);
        let sliding = self.device.slide.is_some();
        let (mut body, last, mut supplied) = match self.body.take() {
            Some(body) => (body, self.orders, self.supplied),
            None => {
                let body = if let Some(slide) = self.device.slide {
                    let grip = self.device.grip.ok_or("the slide needs a grip")?;
                    Body::holding(grip, slide, &wanted)?
                } else {
                    let button = self.device.button.ok_or("the device has no buttons")?;
                    Body::new(&button, &self.device.diverters, &wanted)?
                };
                #[cfg(feature = "intake")]
                let body = {
                    let mut b = body;
                    if let Some(p) = &self.device.intake {
                        b.intake = Some(crate::intake::Inlet::new(self.device.exterior, p)?);
                    }
                    b
                };
                (body, next, 0.0)
            }
        };
        self.orders = next;
        let column = self.column_at(body.rest(&wanted))?;
        for k in 1..=count {
            let mut now = Orders::from_values(&between(&last, &next, k as f64 / count as f64));
            if sliding {
                body.load_grip(column.reaction_n());
            } else {
                now.down = wanted.down;
            }
            let drive = body.frame(&now, supplied);
            if body.grip_lost() {
                return Err("carriage outside the prepared grasp");
            }
            let frame = column.frame(drive);
            #[cfg(feature = "intake")]
            body.observe_intake(now.nose == 0.)?;
            finite(&frame)?;
            supplied = frame.supply_m3_s;
            each(&frame, column, &body);
        }
        (self.body, self.supplied) = (Some(body), supplied);
        Ok(())
    }

    /// The running device.
    #[must_use]
    pub fn column(&self) -> Option<&Column> {
        self.column.as_ref()
    }

    /// The body that works it, once it has had an order.
    #[must_use]
    pub fn body(&self) -> Option<&Body> {
        self.body.as_ref()
    }
}

/// Outlet flow (cm³/s), pressure behind and before the flaps (Pa), edge
/// position (mm, two), jet and swept flow (cm³/s), contact force (N) and
/// twice the flow of the wave that reaches the outlet from inside (cm³/s).
#[must_use]
pub fn probes(f: &Frame) -> [f32; PROBES] {
    [
        f.outlet_m3_s * 1e6,
        f.inlet_pa,
        f.pocket_pa,
        f.edge_m[0] * 1e3,
        f.edge_m[1] * 1e3,
        f.flaps.jet_m3_s * 1e6,
        f.flaps.swept_m3_s * 1e6,
        f.flaps.contact_n,
        f.arriving_m3_s * 1e6,
    ]
    .map(|x| x as f32)
}

pub mod host;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::SAMPLE_RATE;

    // A bellows that feeds a pipe through a leaky valve.
    const BELLOWS: &str = "
        gas air 1.146 141855 1.65e-5 0.71 1.4
        duct hose air air
        at 0 0.008
        at 0.2 0.008
        duct pipe air air
        at 0 0.006
        at 0.5 0.02
        supply hose 0.012 2.0e-5 6e-7 1.2e-4 0.01
        flaps 0.012 0.002 -0.002 0.006 3 0.5 3 1e-4
        chain pipe
        button 2.2 0.4 0.045 0.5
        outside air";

    #[test]
    fn g0_fixed_length_preserves_all_probes() {
        let fixed = BELLOWS.replace("0.5 0.02", "0.5 0.006");
        let moving = fixed.replace(
            "button 2.2 0.4 0.045 0.5",
            "slide 0.05 0.45 1 0.15 0.34 0.1",
        );
        let run = |spec: &str| {
            let mut stream = Stream::new(crate::Description::parse(spec).unwrap(), false);
            let mut history = Vec::new();
            for (n, pa) in [(1., 0.), (720., 3200.), (4800., 3200.), (240., 0.)] {
                let row = [n, pa, 2e-5, 9e-5, 1e-4, 1000., 0., 1e-4, 0., 0., 0., 0.];
                stream
                    .row(&row, |f, _| {
                        history.push((
                            probes(f).map(f32::to_bits),
                            f.outlet_m3_s.to_bits(),
                            f.supply_m3_s.to_bits(),
                        ));
                    })
                    .unwrap();
            }
            assert!(history.iter().any(|h| f64::from_bits(h.1).abs() > 1e-6));
            history
        };
        let control = run(&fixed);
        for (i, (a, b)) in control.iter().zip(run(&moving)).enumerate() {
            assert_eq!(*a, b, "sample {i}");
        }
    }

    // Move a pneumatic extension by hand without blowing into it. A
    // heavier carriage travels less at first, and both reach the stop.
    // The changing volume must move air all the way to the open end.
    #[test]
    fn g1_guided_hand_drives_the_gas() {
        let run = |mass: f64| {
            let spec = BELLOWS.replace("0.5 0.02", "0.5 0.006").replace(
                "button 2.2 0.4 0.045 0.5",
                &format!(
                    "slide 0.05 0.45 1 0.15 {mass} 0.1\n\
                    grip 0.2 0.2 1 0.3 0.35 5 8 9 42 0.011"
                ),
            );
            let mut s = Stream::new(crate::Description::parse(&spec).unwrap(), false);
            let mut row = [1., 0., 1., 0., 8e-5, 1e-4, 1000., 0., 0., 0., 0., 0., 0.2];
            s.order(&row, |_, _, _| {}).unwrap();
            let (mut early, mut last, mut drawn, mut force) = (0.0, 0.0, 0.0, 0.0_f64);
            for (n, goal) in [(24, 0.15), (960, 0.15), (24000, 0.15)] {
                row[0] = f64::from(n);
                row[9] = goal;
                let mut posture = Vec::new();
                s.order(&row, |f, c, body| {
                    posture.clear();
                    body.observe(&mut posture);
                    let arm = fs_biomech::limb::STUDY_ARM;
                    let a = posture[16] as f64;
                    let b = a + posture[17] as f64;
                    let x = arm.upper * a.cos() + arm.forearm * b.cos();
                    assert!((x - 0.2 - posture[11] as f64).abs() < 2e-7);
                    last = c.drive().pistons[0];
                    assert!((0.0..=0.15).contains(&last));
                    drawn -= f.outlet_m3_s / SAMPLE_RATE as f64;
                    force = force.max(c.reaction_n().abs());
                })
                .unwrap();
                if n == 960 {
                    early = last;
                }
            }
            assert!(force > 1e-5);
            assert!((last - 0.15).abs() < 1e-4, "travel {last}");
            let swept = 0.15 * std::f64::consts::PI * 0.006_f64.powi(2);
            assert!(
                (drawn / swept - 1.0).abs() < 0.02,
                "intake {drawn} vs {swept}"
            );
            early
        };
        assert!(run(0.2) > run(1.5));
    }

    // At the start of a piston stroke the hand goes ahead of the load.
    // The three pad forces and guide loads account for every change in
    // momentum of the carriage. No stop is in play in this test.
    #[test]
    fn g1_carriage_moves_only_through_contacts() {
        let spec = BELLOWS.replace("0.5 0.02", "0.5 0.006").replace(
            "button 2.2 0.4 0.045 0.5",
            "slide 0.05 0.45 1 0.15 0.25 0.1\n\
            grip 0.2 0.2 1 0.3 0.35 5 8 9 42 0.011\n\
            pinch 0.008 6 0.052 0.056 0.046 0.051 0.05 0.056",
        );
        let mut s = Stream::new(crate::Description::parse(&spec).unwrap(), false);
        let mut row = [
            1., 0., 1., 0., 8e-5, 1e-4, 1000., 0., 0., 0.06, 0., 0., 0.25,
        ];
        let mut seen = Vec::new();
        let (mut speed, mut lag) = (0., 0.0_f32);
        let mut frame = 0;
        for (n, target) in [(1., 0.06), (7200., 0.09), (7200., 0.06)] {
            row[0] = n;
            row[9] = target;
            s.order(&row, |_, _, b| {
                if frame % crate::body::STRIDE == 0 {
                    seen.clear();
                    b.observe(&mut seen);
                    assert_eq!(seen.len(), 19 + crate::body::GRASP);
                    let force = seen[20] - seen[24] - seen[28] + seen[14] - 0.1 * speed;
                    assert!(((seen[12] - speed) * 1000.0 - force).abs() < 0.0002);
                    lag = lag.max((seen[11] - seen[19]).abs());
                    speed = seen[12];
                }
                frame += 1;
            })
            .unwrap();
        }
        assert!(lag > 1e-5 && lag < 0.008, "lag {lag}");
    }

    // The outlet's flow bit by bit, the air that left the lungs and what
    // they lost (mL), over half a second of one order cut into `pieces`.
    fn play(pieces: &[usize]) -> (Vec<u64>, f64, f64) {
        let mut s = Stream::new(crate::Description::parse(BELLOWS).unwrap(), false);
        let (mut left, mut gone) = (SAMPLE_RATE / 2, 0.0);
        let (mut heard, mut held) = (Vec::new(), Vec::new());
        for &piece in pieces.iter().cycle() {
            let n = piece.min(left);
            if n == 0 {
                break;
            }
            left -= n;
            let mut row = [0.0; ORDER_ROW];
            row[..9].copy_from_slice(&[n as f64, 3000.0, 0.0, 0.0, 8e-5, 1e-4, 1000.0, 0.0, 1e-4]);
            s.order(&row, |f, _, body| {
                heard.push(f.outlet_m3_s.to_bits());
                gone += f.supply_m3_s * 1e6 / SAMPLE_RATE as f64;
                let mut now = Vec::new();
                body.observe(&mut now);
                held.push(f64::from(now[0]) + f64::from(now[1]));
            })
            .unwrap();
        }
        (heard, gone, held[0] - held[held.len() - 1])
    }

    #[test]
    fn g1_the_lungs_lose_what_left_them_in_rows_of_any_length() {
        let (whole, gone, lost) = play(&[SAMPLE_RATE / 2]);
        assert!(gone > 20.0, "only {gone} mL left the lungs");
        // The body bills once a stride, so the last one may be open.
        assert!((gone - lost).abs() < 0.2, "{gone} mL left, {lost} mL lost");
        for pieces in [&[1][..], &[128], &[83, 1, 128]] {
            let (cut, _, same) = play(pieces);
            assert!(cut == whole, "{pieces:?} sound different");
            assert!(
                (same - lost).abs() < 1e-9,
                "{pieces:?}: {same} for {lost} mL"
            );
        }
    }
}
