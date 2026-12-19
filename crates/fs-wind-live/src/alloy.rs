//! All-metal clarinet, using the same cold-worked 14K card as the cello.
//! The gas, imposed pad displacements and seal constraints stay independent
//! of the solid. Linear elasticity only, no yielding or fatigue model.
use crate::{DT, Gas, Reed, ReedModel, Refusal, Setup, Voice};

#[derive(Clone, Copy)]
pub(crate) struct Gold {
    pub young: f64,
    pub density: f64,
    pub loss: f64,
    poisson: f64,
    proof: f64,
    pub gauge: f64,
    pub area: f64,
    pub inertia: f64,
}

pub(crate) const CARD: &str =
    include_str!("../../../data/matdb/seed-v1/gold-14k-px0314/properties.tsv");

pub(crate) fn scalar(card: &str, key: &str, unit: &str) -> Result<f64, Refusal> {
    let mut entries = card.lines().filter_map(|line| {
        let mut row = line.split('\t');
        (row.next() == Some("scalar") && row.next() == Some(key)).then_some(row)
    });
    let mut row = entries.next().ok_or(Refusal::Reed)?;
    let value = row
        .nth(2)
        .and_then(|s| s.parse::<f64>().ok())
        .ok_or(Refusal::Reed)?;
    if entries.next().is_some() || row.next() != Some(unit) || !value.is_finite() {
        return Err(Refusal::Reed);
    }
    Ok(value)
}

// The wall is driven by the solved pressure. Estimate its radial motion
// in the long-wavelength limit as a stack of open-ended thick rings, no
// axial stress. Quasi-static, one-way. See the compliance check below.
impl Gold {
    pub fn radial(self, bore: f64, outer: f64) -> f64 {
        let ratio = (outer * outer + bore * bore) / (outer * outer - bore * bore);
        bore * (ratio + self.poisson) / self.young
    }
}

impl Voice {
    /// Exchange every solid. Only the Forestone taper and its existing lip
    /// support are admitted. Optionally recut to preserve the original EI
    /// at each station. The increased mass per length is *not* compensated.
    pub fn yellow_gold(setup: Setup, recut: bool, hollow: bool) -> Result<Self, Refusal> {
        if setup.reed_model != ReedModel::Forestone || hollow && !recut {
            return Err(Refusal::Reed);
        }
        let mut voice = Self::new(setup)?;
        let p = &mut voice.geometry;
        let young = scalar(CARD, "young", "Pa")?;
        let density = scalar(CARD, "density", "kg/m^3")?;
        let loss = scalar(CARD, "loss", "1")?;
        let poisson = scalar(CARD, "nu", "1")?;
        let proof = scalar(CARD, "proof", "Pa")?;
        if young <= 0.
            || density <= 0.
            || loss < 0.
            || proof <= 0.
            || poisson <= -1.
            || poisson >= 0.5
        {
            return Err(Refusal::Reed);
        }
        // Closed longitudinal cells. Two 8% face sheets joined by webs
        // occupying 4% of the width. Subtract the voids about the common
        // neutral axis. Perfect bonding, no skin buckling or shear lag.
        let core: f64 = if hollow { 0.84 } else { 0. };
        let area = 1. - 0.96 * core;
        let inertia = 1. - 0.96 * core.powi(3);
        p.blade.alloy = Some(Gold {
            area,
            inertia,
            young,
            density,
            loss,
            poisson,
            proof,
            gauge: if recut {
                (5.5e9 / (young * inertia)).cbrt()
            } else {
                1.
            },
        });
        p.blade.project();
        let gas = if setup.room_air {
            Gas::room()
        } else {
            p.medium(0.)
        };
        let reed = Reed::new(p, gas, DT, setup).ok_or(Refusal::Reed)?;
        voice.opening = reed.rest;
        voice.target_opening = reed.rest;
        voice.reed = reed;
        Ok(voice)
    }

    /// Card and computed free-blade observables followed by the radial
    /// displacement per Pa at each bore pressure tap. The 7 mm nominal
    /// wall is an estimate from the barrel and lower joint jacket.
    pub fn gold_observer(&self) -> Option<Vec<f32>> {
        let p = &self.geometry;
        let g = p.blade.alloy?;
        let beam = self.reed.beam.as_ref()?;
        let mut values = vec![
            g.young,
            g.density,
            g.proof,
            g.gauge,
            g.area,
            g.inertia,
            beam.free_omega() / std::f64::consts::TAU,
            beam.blade_mass(),
        ];
        let dx = p.length / crate::CELLS as f64;
        for i in 0..=crate::CELLS {
            let x = i as f64 * dx;
            let span = if i == 0 || i == crate::CELLS {
                dx * 0.5
            } else {
                dx
            };
            let volume = p.integrals(x - dx * 0.5, x + dx * 0.5).0;
            let r = (volume / (std::f64::consts::PI * span)).sqrt();
            values.push(g.radial(r, r + 0.007));
        }
        Some(values.into_iter().map(|x| x as f32).collect())
    }
}

#[test]
fn g0_gold_card_refuses_missing_wrong_or_ambiguous_properties() {
    for data in [
        "",
        "scalar\tyoung",
        "scalar\tyoung\ta\tb\tNaN\tPa",
        "scalar\tyoung\ta\tb\t80\tGPa",
        "scalar\tyoung\ta\tb\tx\tPa",
    ] {
        assert!(scalar(data, "young", "Pa").is_err());
    }
    assert!(scalar(&[CARD, "\n", CARD].concat(), "young", "Pa").is_err());
}

#[test]
fn g1_g3_gold_section_scaling_and_rigid_wall_limit() {
    let setup = Setup {
        reed_model: ReedModel::Forestone,
        ..Setup::default()
    };
    let original = Voice::new(setup).unwrap();
    let first = original.reed.beam.as_ref().unwrap();
    assert!(original.gold_observer().is_none());
    assert!(Voice::yellow_gold(Setup::default(), true, false).is_err());
    for (recut, hollow) in [(false, false), (true, false), (true, true)] {
        let voice = Voice::yellow_gold(setup, recut, hollow).unwrap();
        let g = voice.geometry.blade.alloy.unwrap();
        let beam = voice.reed.beam.as_ref().unwrap();
        let mass = g.density * g.area * g.gauge / 1140.;
        let stiffness = if recut { 1. } else { g.young / 5.5e9 };
        assert!((beam.blade_mass() / first.blade_mass() - mass).abs() < 1e-10);
        assert!((beam.free_omega() / first.free_omega() - (stiffness / mass).sqrt()).abs() < 1e-6);
        let data = voice.gold_observer().unwrap();
        assert_eq!(data.len(), 9 + crate::CELLS);
        for &u in &data[8..] {
            assert!(u.is_finite() && u > 0.);
        }
        // Area change per Pa relative to gas compression even at a
        // 36 mm inner radius and bulk modulus of 150 kPa.
        let fraction = 2. * g.radial(0.036, 0.043) / 0.036 * 150000.;
        assert!(fraction > 0. && fraction < 0.000025);
    }
}
