//! Air loading for a vibrating sheet backed by a shallow vented box.
//! Also applicable to a panel loudspeaker or a vented cabinet door.
//! The back uses a pressure/flux finite-volume pair. The front uses a
//! multiscale *approximation* of baffled radiation, not an exterior BEM.
use super::{DT, Grid, PI, TAU};
use std::collections::BTreeMap;

struct Edge {
    a: usize,
    b: usize,
    flow: f64, // volume per second, positive a -> b
    mobility: f64,
}

#[derive(Default)]
struct Volume {
    sites: Vec<usize>,
    pressure: f64,
    flow: f64,
    inverse_c: f64,
    open: f64,
    rms: f64,
}

// A positive-real high pass s/(s+p), p = sqrt(2)c/a. For a piston
// of radius a this matches the leading (ka)^2/2 resistance and the
// asymptotic plane wave impedance. Midpoint integration. The work
// accounts for both a stored state and a nonnegative radiation loss.
struct Pole {
    memory: f64,
    alpha: f64,
}
impl Pole {
    fn new(area: f64, speed: f64) -> Self {
        let half = DT * speed * (TAU / area).sqrt() / 2.;
        Self {
            memory: 0.,
            alpha: 1. / (1. + half),
        }
    }
    fn step(&mut self, u: f64) -> f64 {
        let y = self.alpha * (u - self.memory);
        self.memory += 2. * (1. - self.alpha) * (u - self.memory);
        y
    }
}

// Telescoping mean projections. In each subspace of mean-free
// differences between children, only the pole for that size remains.
// The same pole must be used across each level, even on partial tiles.
struct Group {
    children: Vec<usize>,
    count: f64,
    mean: f64,
    traction: f64,
    fine: Pole,
    coarse: Pole,
}
struct Exterior {
    levels: Vec<Vec<Group>>,
    impedance: f64,
}
impl Exterior {
    fn new(g: &Grid, rho: f64, c: f64) -> Self {
        let mut locations: Vec<_> = g
            .cells
            .iter()
            .map(|i| (i % g.nx - 2, i / g.nx - 2, *i, 1.))
            .collect();
        let mut fine = g.h * g.h;
        let mut levels = Vec::new();
        for width in [4, 16, 64, usize::MAX] {
            let mut tiles = BTreeMap::new();
            for (x, y, i, n) in locations.drain(..) {
                let entry = tiles
                    .entry((x / width, y / width))
                    .or_insert((x, y, Vec::new(), 0.));
                entry.2.push(i);
                entry.3 += n;
            }
            let area = (g.h * width as f64)
                .powi(2)
                .min(g.cells.len() as f64 * g.h * g.h);
            let mut layer = Vec::new();
            for (x, y, children, count) in tiles.into_values() {
                locations.push((x, y, layer.len(), count));
                layer.push(Group {
                    children,
                    count,
                    mean: 0.,
                    traction: 0.,
                    fine: Pole::new(fine, c),
                    coarse: Pole::new(area, c),
                });
            }
            levels.push(layer);
            fine = area;
            if locations.len() == 1 {
                break;
            }
        }
        Self {
            levels,
            impedance: rho * c,
        }
    }
    fn load(&mut self, velocity: &[f64], pressure: &mut [f64]) {
        for k in 0..self.levels.len() {
            let (below, here) = self.levels.split_at_mut(k);
            for block in &mut here[0] {
                let sum = if let Some(prev) = below.last() {
                    block
                        .children
                        .iter()
                        .map(|&i| prev[i].mean * prev[i].count)
                        .sum::<f64>()
                } else {
                    block.children.iter().map(|&i| velocity[i]).sum()
                };
                let m = sum / block.count;
                block.mean = m;
                block.traction = self.impedance * (block.coarse.step(m) - block.fine.step(m));
            }
        }
        for k in (0..self.levels.len()).rev() {
            let (below, here) = self.levels.split_at_mut(k);
            for block in &here[0] {
                if let Some(prev) = below.last_mut() {
                    for &j in &block.children {
                        prev[j].traction += block.traction
                    }
                } else {
                    for &i in &block.children {
                        pressure[i] += block.traction
                    }
                }
            }
        }
    }
}

pub struct Air {
    volumes: Vec<Volume>,
    edges: Vec<Edge>,
    vent: Vec<f64>, // fraction of each cell that is open
    solid_velocity: Vec<f64>,
    load: Vec<f64>,
    front: Option<Exterior>,
    local: Vec<Pole>,
    rho_c: f64,
    h2: f64,
    open_area: f64,
    vent_mass: f64,
    vent_drag: f64,
    pub speed: f64,
    pub acceleration: f64,
    pub flux: f64,
    pub radiated_work: f64,
}
impl Air {
    pub fn new(g: &Grid, p: &[f64; 25], box_data: [f64; 5], mutual: bool) -> Self {
        let [depth, x, y, r, porosity] = box_data;
        let (rho, c, h) = (p[22], p[23], g.h);
        assert!(depth > 0. && r > 0. && porosity > 0. && porosity <= 1.);
        // Four-by-four pressure volumes over the irregular sheet. Boundary
        // volumes retain their true area and only share actual open faces.
        let mut volumes = Vec::<Volume>::new();
        let mut ids = BTreeMap::new();
        let mut map = vec![usize::MAX; g.mass.len()];
        let mut vent = vec![0.; map.len()];
        for &i in &g.cells {
            let ix = i % g.nx - 2;
            let iy = i / g.nx - 2;
            let index = *ids.entry(((ix - 1) / 4, (iy - 1) / 4)).or_insert_with(|| {
                volumes.push(Volume::default());
                volumes.len() - 1
            });
            map[i] = index;
            let cell = &mut volumes[index];
            cell.sites.push(i);
            if (ix as f64 * h - x).hypot(iy as f64 * h - y) < r {
                vent[i] = porosity;
                cell.open += porosity * h * h;
            }
        }
        let mut faces = BTreeMap::new();
        let mut total = 0.;
        for (a, cell) in volumes.iter_mut().enumerate() {
            let volume = cell.sites.len() as f64 * h * h * depth;
            total += volume;
            cell.inverse_c = rho * c * c / volume;
            for &i in &cell.sites {
                for b in [map[i + 1], map[i + g.nx]] {
                    if b != usize::MAX && a != b {
                        *faces.entry((a, b)).or_insert(0.) += h * depth;
                    }
                }
            }
        }
        let edges = faces
            .into_iter()
            .map(|((a, b), face)| Edge {
                a,
                b,
                flow: 0.,
                mobility: face / (4. * h * rho),
            })
            .collect();
        let open_area = volumes.iter().map(|v| v.open).sum::<f64>();
        assert!(open_area > 0.);
        // One short, flanged plug, equivalent open radius. Both ends
        // included in its inertance. The exterior provides its own mass
        // through the reactive component, so retain only the inside end
        // when mutual loading is engaged.
        let radius = (open_area / PI).sqrt();
        let length = p[5]
            + if mutual {
                8. * radius / (3. * PI)
            } else {
                16. * radius / (3. * PI)
            };
        let vent_mass = rho * length * open_area;
        let vent_drag = 8. * p[24] * p[5] * open_area / radius.powi(2);
        eprintln!(
            "{} cavity cells, {total:.6} m³, {open_area:.6} m² open, plug {vent_mass:.7} kg",
            volumes.len()
        );
        Self {
            volumes,
            edges,
            vent,
            solid_velocity: vec![0.; map.len()],
            load: vec![0.; map.len()],
            front: mutual.then(|| Exterior::new(g, rho, c)),
            local: (0..map.len()).map(|_| Pole::new(h * h, c)).collect(),
            rho_c: rho * c,
            h2: h * h,
            open_area,
            vent_mass,
            vent_drag,
            speed: 0.,
            acceleration: 0.,
            flux: 0.,
            radiated_work: 0.,
        }
    }

    // Staggered velocity -> volume change, pressure -> force, including
    // aperture fraction on *both* maps. Air and board velocities are
    // advanced together only after both reactions have been evaluated.
    pub fn couple(&mut self, g: &mut Grid) {
        let mut drive = -self.vent_drag * self.speed;
        if let Some(front) = &mut self.front {
            for &i in &g.cells {
                let u = g.v[i] + self.vent[i] * (self.speed - g.v[i]);
                self.solid_velocity[i] = u;
                self.load[i] = self.rho_c * self.local[i].step(u);
            }
            front.load(&self.solid_velocity, &mut self.load);
        }
        for cell in &mut self.volumes {
            for &i in &cell.sites {
                let p = cell.pressure - self.load[i];
                let area = self.h2 * (1. - self.vent[i]);
                g.f[i] += area * p;
                drive += self.h2 * self.vent[i] * p;
                self.radiated_work += self.h2 * DT * self.load[i] * self.solid_velocity[i];
            }
            cell.rms += cell.pressure * cell.pressure;
        }
        self.acceleration = drive / self.vent_mass;
        self.speed += DT * self.acceleration;
        self.flux = self.open_area * self.speed;
    }
    pub fn advance(&mut self, g: &Grid) {
        for cell in &mut self.volumes {
            cell.flow = cell.open * self.speed;
            for &i in &cell.sites {
                cell.flow += self.h2 * (1. - self.vent[i]) * g.v[i];
            }
        }
        for e in &mut self.edges {
            e.flow += DT * e.mobility * (self.volumes[e.a].pressure - self.volumes[e.b].pressure);
            self.volumes[e.a].flow += e.flow;
            self.volumes[e.b].flow -= e.flow;
        }
        for cell in &mut self.volumes {
            cell.pressure -= DT * cell.flow * cell.inverse_c;
        }
    }
    pub fn radiators(&self, g: &mut Grid) {
        for &i in &g.cells {
            g.f[i] += self.vent[i] * (self.acceleration - g.f[i]);
        }
    }
    pub fn save(&mut self, f: &mut impl std::io::Write) {
        super::floats(f, &[self.flux, self.radiated_work]);
        for cell in &mut self.volumes {
            super::floats(f, &[cell.pressure, (cell.rms / 800.).sqrt()]);
            cell.rms = 0.;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn g1_pulsating_disk_and_g3_loss() {
        // Compare a shared pole with the independent low-ka far-field
        // integral of a compact uniform circular source over a hemisphere.
        let a = 0.13;
        let area = PI * a * a;
        let c = 343.;
        let rho = 1.204;
        let f = 40.;
        let expected = rho * (TAU * f * area).powi(2) / (2. * TAU * c);
        let mut pole = Pole::new(area, c);
        let mut energy = 0.;
        let mut tiles: [Pole; 16] = std::array::from_fn(|_| Pole::new(area / 16., c));
        let mut independent = 0.;
        for t in 0..96000 {
            let u = (TAU * f * DT * (t as f64)).sin();
            let y = pole.step(u);
            let local = tiles.iter_mut().map(|p| p.step(u)).sum::<f64>() / 16.;
            if t >= 48000 {
                independent += DT * rho * c * area * local * u;
            }
            if t >= 48000 {
                energy += DT * rho * c * area * y * u;
            }
        }
        assert!((energy / expected - 1.).abs() < 0.01);
        assert!((independent / expected - 1.).abs() > 0.9);
    }
}
