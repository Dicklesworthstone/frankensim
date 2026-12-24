//! Reference V12 taper (Taillard et al., 2014, Appendix B). Project a
//! pressure and a small tip patch onto the same shape that the viewer draws.
//! The facing curve is a Bundy proxy scaled to the chosen mouthpiece. The
//! player's actual contact line, lip impedance and blade are unknown.

#[path = "alloy.rs"]
pub(crate) mod alloy;

const NETWORK: &str = include_str!(
    "../../../data/instruments/descriptions/clarinet/reed/reed-thickness-taillard-2014.tsv"
);
// Avanzini & van Walstijn (2004), Table I and Eq. 18, lengths in m.
const SPAN: f64 = 0.034 - 0.009;
pub(crate) const N: usize = 200;
const DX: f64 = SPAN / N as f64;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Cut {
    Cane,
    Plasticover,
    Forestone,
}

pub struct Blade {
    pub(crate) alloy: Option<alloy::Gold>,
    pub area: f64,
    pub tongue: f64,
    pub(crate) patch: f64,
    pub(crate) cut: Cut,
    pub(crate) lay: [f64; 2],
    rails: [[f64; 8]; 3],
    second: [[f64; 8]; 3],
    shape: [f64; N + 1],
}

impl Blade {
    pub(crate) fn reference(patch: f64) -> Self {
        let mut rails = [[0.; 8]; 3];
        let mut second = rails;
        let mut rows = NETWORK.lines().skip(2);
        for (n, line) in rows.by_ref().take(24).enumerate() {
            let (station, rail) = (n / 3, n % 3);
            let mut row = line.split('\t').skip(3).map(|s| s.parse::<f64>().unwrap());
            assert!((row.next().unwrap() - station as f64 * 0.005).abs() < 1e-10);
            assert_eq!(row.next(), Some([0., 0.004, 0.006][rail]));
            rails[rail][station] = row.next().unwrap();
        }
        assert!(rails.iter().flatten().all(|h| *h > 0.));
        // Natural cubic splines along the three rails, unit grid step.
        for (v, m) in rails.iter().zip(&mut second) {
            let mut t = [0.; 8];
            for i in 1..7 {
                t[i] = 1. / (4. - t[i - 1]);
                m[i] = (6. * (v[i + 1] - 2. * v[i] + v[i - 1]) - m[i - 1]) * t[i];
            }
            for i in (1..7).rev() {
                m[i] -= t[i] * m[i + 1];
            }
        }
        let mut b = Self {
            alloy: None,
            area: 0.,
            tongue: 0.,
            patch,
            cut: Cut::Cane,
            lay: [0.00115, SPAN],
            rails,
            second,
            shape: [0.; N + 1],
        };
        b.project();
        b
    }

    pub(crate) fn select_cut(&mut self, cut: Cut) {
        self.cut = cut;
        self.project();
    }

    fn project(&mut self) {
        let mut sections = [[0.; 2]; N];
        let mut widths = [0.; N];
        for (i, section) in sections.iter_mut().enumerate() {
            let x = (i as f64 + 0.5) * DX;
            widths[i] = 2. * self.half_width(x);
            *section = self.section(x);
        }
        self.shape = mode(&sections);
        self.area = 0.;
        self.tongue = 0.;
        let patch = self.patch;
        let mut remaining = patch;
        for (pair, w) in self.shape.windows(2).zip(widths) {
            let mean = (pair[0] + pair[1]) * 0.5;
            self.area += mean * w * DX;
            let overlap = remaining.min(w * DX);
            self.tongue += mean * overlap / patch;
            remaining -= overlap;
        }
        assert!(patch > 0. && remaining == 0.);
    }

    /// Area and second moment about the neutral axis. The thickness
    /// measured along the centreline alone would overstate both.
    pub(crate) fn section(&self, x: f64) -> [f64; 2] {
        let w = self.half_width(x);
        if self.cut != Cut::Cane {
            let h = self.thickness(x, 0.);
            let a = 2. * w * h;
            let i = w * h.powi(3) / 6.;
            return self.alloy.map_or([a, i], |g| [a * g.area, i * g.inertia]);
        }
        let (mut a, mut q, mut j) = (0., 0., 0.);
        for k in 0..24 {
            let h = self.thickness(x, w * (k as f64 + 0.5) / 24.);
            let da = 2. * w / 24. * h;
            a += da;
            q += da * h * 0.5;
            j += da * h * h / 3.;
        }
        [a, j - q * q / a]
    }

    /// Inputs and outputs in metres. The reference contour is printed in mm.
    pub fn half_width(&self, x: f64) -> f64 {
        if self.cut != Cut::Cane {
            return 0.0065;
        }
        let x = x * 1000.;
        0.001
            * if x < 1.13196 {
                ((24.4 - x) * x).sqrt()
            } else if x < 2.94661 {
                4.08044 + (-5.31 + 6.8 * x - x * x).sqrt()
            } else {
                263. / 40. - 11. * x / 900.
            }
    }

    pub fn thickness(&self, x: f64, y: f64) -> f64 {
        if self.cut == Cut::Forestone {
            // Yoshinaga et al. (2024), Eq. 7. Both axes in mm, from
            // the tip to the clamp. Continue at constant depth for display.
            let u = x.min(0.034) * 1000.;
            return self.alloy.map_or(1., |g| g.gauge)
                * 0.001
                * (0.095 + u * (0.0315 + u * (-5.99e-4 + u * (8.00e-5 - 1.27e-6 * u))));
        }
        if self.cut == Cut::Plasticover {
            // Avanzini & van Walstijn (2004), Eq. 19, fitted to 18
            // sections from the clamp to the tip. Extend the root section
            // only for the visible heel, which does not enter the solver.
            let s = (0.034 - x).max(0.);
            return 0.0022633 + s * (-0.049483 + s * (-4.444 + s * (201.26 - 2438.5 * s)));
        }
        let heel = (0.0174_f64.powi(2) - y * y).sqrt() - 0.0141;
        if x >= 0.035 {
            return heel;
        }
        let u = x / 0.005;
        let i = (u as usize).min(6);
        let t = u - i as f64;
        let s = 1. - t;
        let [a, b, c] = std::array::from_fn(|j| {
            let v = &self.rails[j];
            let m = &self.second[j];
            s * v[i] + t * v[i + 1] + ((s * s * s - s) * m[i] + (t * t * t - t) * m[i + 1]) / 6.
        });
        let y2 = y * y * 1e6;
        heel.min(
            a + y2
                * ((-65. * a + 81. * b - 16. * c) / 720. + y2 * (5. * a - 9. * b + 4. * c) / 2880.),
        )
    }

    pub fn facing(&self, x: f64) -> f64 {
        let f = |s: f64| s * s * (1.6181 + s * (1.8604 + 550.77 * s));
        let [opening, length] = self.lay;
        opening * f((length - x).max(0.)) / f(length)
    }

    pub fn displacement(&self, x: f64) -> f64 {
        let u = (x / DX).clamp(0., N as f64);
        let i = (u as usize).min(N - 1);
        self.shape[i] + (u - i as f64) * (self.shape[i + 1] - self.shape[i])
    }
}

// Inverse iteration on a tapered Euler–Bernoulli cantilever. Integrate the
// distributed inertial load from free tip to clamp and M/I back to the tip.
// Common E, density and grid factors cancel in the unit-tip normalization.
// Only the shape is used. Modal coefficients per unit area stay lip-loaded.
pub(crate) fn mode(sections: &[[f64; 2]; N]) -> [f64; N + 1] {
    let mut phi = [1.; N + 1];
    let mut bend = [0.; N];
    for _ in 0..12 {
        let (mut force, mut moment) = (0., 0.);
        for (i, &[area, inertia]) in sections.iter().enumerate() {
            let load = area * 0.5 * (phi[i] + phi[i + 1]);
            bend[i] = (moment + 0.5 * force + 0.125 * load) / inertia;
            moment += force + 0.5 * load;
            force += load;
        }
        phi[N] = 0.;
        let mut slope = 0.;
        for i in (0..N).rev() {
            phi[i] = phi[i + 1] + slope + 0.5 * bend[i];
            slope += bend[i];
        }
        let tip = phi[0];
        for v in &mut phi {
            *v /= tip;
        }
    }
    phi
}

#[test]
fn g1_uniform_beam_and_v12_section() {
    let p = mode(&[[1., 1.]; N]);
    // Analytic clamped-free first mode, integral divided by tip and length.
    let area = (p.iter().sum::<f64>() - 0.5) / N as f64;
    assert!((area - 0.391496).abs() < 2e-5);
    let b = Blade::reference(26e-6);
    assert!((b.thickness(0.010, 0.004) - 0.000542).abs() < 1e-12);
    assert!(b.shape.windows(2).all(|p| p[0] > p[1]));
    assert!((b.area * 1e6 - 80.8).abs() < 0.3 && (b.tongue - 0.848).abs() < 0.002);
}
