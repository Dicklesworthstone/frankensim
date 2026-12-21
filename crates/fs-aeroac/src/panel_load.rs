//! Staggered acoustic load at a moving, possibly porous boundary.
//!
//! A shallow sealed or vented plenum has uniform depth. Neighbouring
//! finite volumes exchange flux only across shared faces. The exterior
//! can supply a passive multiscale approximation of baffled radiation.
//! Each step is allocation free. The host controls the mechanical step
//! and polls cancellation at its tile boundaries.
use std::collections::{BTreeMap, BTreeSet};
use std::f64::consts::{PI, TAU};

/// One square of the boundary. Lattice coordinates start at zero and
/// need not cover a rectangle. Field indices may be sparse or permuted.
#[derive(Clone, Copy, Debug)]
pub struct PanelCell {
    pub xy: [usize; 2],
    pub node: usize,
    /// Open area divided by the area of this square, in [0,1].
    pub porosity: f64,
}

/// Fluid properties and discretisation, all in SI units.
#[derive(Clone, Copy, Debug)]
pub struct Plenum {
    pub pitch_m: f64,
    pub depth_m: f64,
    /// Maximum number of boundary cells on a side of a pressure volume.
    pub tile_width: usize,
    pub wall_thickness_m: f64,
    pub density_kg_m3: f64,
    pub sound_speed_m_s: f64,
    pub viscosity_pa_s: f64,
    pub dt_s: f64,
    /// Include the exterior reaction. When false the caller supplies
    /// its own exterior load and the vent includes both end corrections.
    pub baffled: bool,
}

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
    fn new(area: f64, speed: f64, dt: f64) -> Self {
        let half = dt * speed * (TAU / area).sqrt() / 2.;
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
    fn new(sites: &[PanelCell], spec: Plenum) -> Self {
        let (h, rho, c, dt) = (
            spec.pitch_m,
            spec.density_kg_m3,
            spec.sound_speed_m_s,
            spec.dt_s,
        );
        // The exterior tree is anchored one lattice spacing outside
        // the pressure grid. Only the exterior projections must nest.
        let mut locations: Vec<_> = sites
            .iter()
            .enumerate()
            .map(|(i, s)| (s.xy[0] + 1, s.xy[1] + 1, i, 1.))
            .collect();
        let mut fine = h * h;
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
            let area = (h * width as f64).powi(2).min(sites.len() as f64 * h * h);
            let mut layer = Vec::new();
            for (x, y, children, count) in tiles.into_values() {
                locations.push((x, y, layer.len(), count));
                layer.push(Group {
                    children,
                    count,
                    mean: 0.,
                    traction: 0.,
                    fine: Pole::new(fine, c, dt),
                    coarse: Pole::new(area, c, dt),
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

/// A connected pressure/flux system with one shared plug velocity across
/// the open area. With zero porosity everywhere the back is sealed.
pub struct PanelLoad {
    volumes: Vec<Volume>,
    edges: Vec<Edge>,
    sites: Vec<PanelCell>,
    field_len: usize,
    dt: f64,
    surface_velocity: Vec<f64>,
    load: Vec<f64>,
    front: Option<Exterior>,
    local: Vec<Pole>,
    rho_c: f64,
    h2: f64,
    total_volume: f64,
    open_area: f64,
    vent_mass: f64,
    vent_drag: f64,
    speed: f64,
    acceleration: f64,
    radiated_work: f64,
    awaiting_motion: bool,
}

impl PanelLoad {
    /// Pressure volumes follow the order in which their first site occurs.
    /// Reject duplicate sites, aliased nodes and unstable acoustic steps.
    pub fn new(spec: Plenum, sites: Vec<PanelCell>) -> Result<Self, &'static str> {
        let Plenum {
            pitch_m: h,
            depth_m: depth,
            tile_width: width,
            wall_thickness_m: thickness,
            density_kg_m3: rho,
            sound_speed_m_s: c,
            viscosity_pa_s: eta,
            dt_s: dt,
            baffled,
        } = spec;
        if sites.is_empty()
            || width == 0
            || ![h, depth, rho, c, dt]
                .iter()
                .all(|&v| v > 0. && v.is_finite())
            || ![thickness, eta].iter().all(|&v| v >= 0. && v.is_finite())
        {
            return Err("invalid plenum or empty boundary");
        }
        let mut volumes = Vec::<Volume>::new();
        let mut ids = BTreeMap::new();
        let mut cells = BTreeMap::new();
        let mut nodes = BTreeSet::new();
        let mut field_len = 0;
        for (
            i,
            &PanelCell {
                xy: [x, y],
                node,
                porosity,
            },
        ) in sites.iter().enumerate()
        {
            if x >= usize::MAX - 1
                || y >= usize::MAX - 1
                || node == usize::MAX
                || !(0.0..=1.).contains(&porosity)
                || !nodes.insert(node)
            {
                return Err("invalid boundary site or repeated field node");
            }
            field_len = field_len.max(node + 1);
            let index = *ids.entry((x / width, y / width)).or_insert_with(|| {
                volumes.push(Volume::default());
                volumes.len() - 1
            });
            if cells.insert([x, y], index).is_some() {
                return Err("repeated boundary site");
            }
            let cell = &mut volumes[index];
            cell.sites.push(i);
            cell.open += porosity * h * h;
        }
        let mut faces = BTreeMap::new();
        let mut total_volume = 0.;
        for (a, cell) in volumes.iter_mut().enumerate() {
            let volume = cell.sites.len() as f64 * h * h * depth;
            total_volume += volume;
            cell.inverse_c = rho * c * c / volume;
            for &i in &cell.sites {
                let [x, y] = sites[i].xy;
                for next in [[x + 1, y], [x, y + 1]] {
                    if let Some(&b) = cells.get(&next)
                        && a != b
                    {
                        *faces.entry((a, b)).or_insert(0.) += h * depth;
                    }
                }
            }
        }
        let mut row_sum = vec![0.; volumes.len()];
        let mut edges = Vec::with_capacity(faces.len());
        for ((a, b), face) in faces {
            let mobility = face / (width as f64 * h * rho);
            row_sum[a] += 2. * mobility;
            row_sum[b] += 2. * mobility;
            edges.push(Edge {
                a,
                b,
                flow: 0.,
                mobility,
            });
        }
        let open_area = volumes.iter().map(|v| v.open).sum::<f64>();
        let (vent_mass, vent_drag) = if open_area > 0. {
            // Equivalent circular flanged plug. The baffled exterior
            // supplies the outer end correction through its reactance.
            let radius = (open_area / PI).sqrt();
            let length = thickness
                + if baffled {
                    8. * radius / (3. * PI)
                } else {
                    16. * radius / (3. * PI)
                };
            (
                rho * length * open_area,
                8. * eta * thickness * open_area / radius.powi(2),
            )
        } else {
            (0., 0.)
        };
        if !total_volume.is_finite()
            || total_volume <= 0.
            || !open_area.is_finite()
            || !vent_mass.is_finite()
            || (open_area > 0. && vent_mass <= 0.)
            || !vent_drag.is_finite()
        {
            return Err("unrepresentable air volume or vent");
        }
        // Bound the largest squared angular frequency of the free cavity
        // by the absolute row sum of C^-1 B M^-1 B^T. Account for the
        // explicit plug drag. Host mechanics have their own step limit.
        for (cell, mut sum) in volumes.iter().zip(row_sum) {
            let mut loss = 0.;
            if vent_mass > 0. {
                sum += cell.open * open_area / vent_mass;
                loss = 2. * dt * vent_drag / vent_mass;
            }
            let limit = dt * dt * cell.inverse_c * sum + loss;
            if !limit.is_finite() || limit >= 4. || cell.inverse_c <= 0. {
                return Err("reduce the pressure time step or rescale the grid");
            }
        }
        let n = sites.len();
        Ok(Self {
            volumes,
            edges,
            field_len,
            dt,
            surface_velocity: vec![0.; n],
            load: vec![0.; n],
            front: baffled.then(|| Exterior::new(&sites, spec)),
            local: (0..n).map(|_| Pole::new(h * h, c, dt)).collect(),
            sites,
            rho_c: rho * c,
            h2: h * h,
            total_volume,
            open_area,
            vent_mass,
            vent_drag,
            speed: 0.,
            acceleration: 0.,
            radiated_work: 0.,
            awaiting_motion: false,
        })
    }

    /// Interior volume in m³, open area in m² and moving plug mass in kg.
    pub fn geometry(&self) -> (f64, f64, f64) {
        (self.total_volume, self.open_area, self.vent_mass)
    }

    /// Pressure relative to ambient in each coarse volume.
    pub fn pressures_pa(&self) -> impl ExactSizeIterator<Item = f64> + '_ {
        self.volumes.iter().map(|cell| cell.pressure)
    }

    /// Net volume flow out through the open area.
    pub fn flux_m3_s(&self) -> f64 {
        self.open_area * self.speed
    }

    /// Cumulative work on the exterior including its reactive storage.
    pub fn exterior_work_j(&self) -> f64 {
        self.radiated_work
    }

    /// Add the pressure difference times the solid area to normal force.
    /// Positive velocity enlarges the plenum. The complementary fraction
    /// of the force advances the plug on the same velocity half step.
    /// Call before advancing the solid, then supply its new velocity to
    /// [`Self::advance`]. Fields must be finite on the selected nodes.
    pub fn couple(
        &mut self,
        velocity_m_s: &[f64],
        force_n: &mut [f64],
    ) -> Result<(), &'static str> {
        if self.awaiting_motion
            || velocity_m_s.len() < self.field_len
            || force_n.len() < self.field_len
        {
            return Err("expected current velocity and force on the whole boundary");
        }
        let mut drive = -self.vent_drag * self.speed;
        if let Some(front) = &mut self.front {
            for (i, site) in self.sites.iter().enumerate() {
                let v = velocity_m_s[site.node];
                let u = v + site.porosity * (self.speed - v);
                self.surface_velocity[i] = u;
                self.load[i] = self.rho_c * self.local[i].step(u);
            }
            front.load(&self.surface_velocity, &mut self.load);
        }
        for cell in &self.volumes {
            for &i in &cell.sites {
                let site = &self.sites[i];
                let p = cell.pressure - self.load[i];
                let area = self.h2 * (1. - site.porosity);
                force_n[site.node] += area * p;
                drive += self.h2 * site.porosity * p;
                self.radiated_work += self.h2 * self.dt * self.load[i] * self.surface_velocity[i];
            }
        }
        if self.vent_mass > 0. {
            self.acceleration = drive / self.vent_mass;
            self.speed += self.dt * self.acceleration;
        }
        self.awaiting_motion = true;
        Ok(())
    }

    /// Update face fluxes then pressures from the advanced solid velocity.
    pub fn advance(&mut self, velocity_m_s: &[f64]) -> Result<(), &'static str> {
        if !self.awaiting_motion || velocity_m_s.len() < self.field_len {
            return Err("expected new boundary motion after applying pressure");
        }
        for cell in &mut self.volumes {
            cell.flow = cell.open * self.speed;
            for &i in &cell.sites {
                let site = &self.sites[i];
                cell.flow += self.h2 * (1. - site.porosity) * velocity_m_s[site.node];
            }
        }
        for e in &mut self.edges {
            e.flow +=
                self.dt * e.mobility * (self.volumes[e.a].pressure - self.volumes[e.b].pressure);
            self.volumes[e.a].flow += e.flow;
            self.volumes[e.b].flow -= e.flow;
        }
        for cell in &mut self.volumes {
            cell.pressure -= self.dt * cell.flow * cell.inverse_c;
        }
        self.awaiting_motion = false;
        Ok(())
    }

    /// Area-average the solid and vent accelerations for radiation.
    /// Operates on the caller's output buffer, leaving other nodes intact.
    pub fn radiators(&self, acceleration_m_s2: &mut [f64]) -> Result<(), &'static str> {
        if acceleration_m_s2.len() < self.field_len {
            return Err("missing acceleration nodes");
        }
        for site in &self.sites {
            let a = &mut acceleration_m_s2[site.node];
            *a += site.porosity * (self.acceleration - *a);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    const DT: f64 = 1. / 48000.;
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
        let mut pole = Pole::new(area, c, DT);
        let mut energy = 0.;
        let mut tiles: [Pole; 16] = std::array::from_fn(|_| Pole::new(area / 16., c, DT));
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

    const SPEC: Plenum = Plenum {
        pitch_m: 0.05,
        depth_m: 0.08,
        tile_width: 1,
        wall_thickness_m: 0.003,
        density_kg_m3: 1.2,
        sound_speed_m_s: 340.,
        viscosity_pa_s: 1.8e-5,
        dt_s: 1. / 32000.,
        baffled: false,
    };

    const PISTON: PanelCell = PanelCell {
        xy: [1, 0],
        node: 2,
        porosity: 0.,
    };

    #[test]
    fn g1_sealed_piston_and_adjacent_chamber_conserve_volume() {
        let atm = SPEC;
        let other = PanelCell {
            xy: [0, 0],
            node: 0,
            ..PISTON
        };
        let isolated = PanelCell {
            xy: [3, 0],
            node: 1,
            ..PISTON
        };
        let mut p = PanelLoad::new(atm, vec![PISTON, isolated, other]).unwrap();
        // Compress one chamber through a known boundary displacement.
        // Only its immediate neighbour can receive a pressure pulse.
        let mut f = [0.; 3];
        p.couple(&[0.; 3], &mut f).unwrap();
        p.advance(&[0., 0., -0.1]).unwrap();
        let peak = atm.density_kg_m3 * atm.sound_speed_m_s.powi(2) * 0.1 * atm.dt_s / atm.depth_m;
        p.couple(&[0.; 3], &mut f).unwrap();
        assert!((f[2] - peak * atm.pitch_m.powi(2)).abs() < 1e-15);
        assert_eq!(&f[..2], &[0., 0.]);
        p.advance(&[0.; 3]).unwrap();
        let press: Vec<_> = p.pressures_pa().collect();
        let transmitted = peak * (atm.sound_speed_m_s * atm.dt_s / atm.pitch_m).powi(2);
        assert!((press[2] - transmitted).abs() < 1e-14);
        assert_eq!(press[1], 0.);
        assert!((press[0] + press[2] - peak).abs() < 1e-14);
        assert_eq!(p.flux_m3_s(), 0.);
    }

    #[test]
    fn g3_perforated_cover_partitions_load_between_metal_and_plug() {
        let area = SPEC.pitch_m.powi(2);
        for fraction in [0.25, 0.75, 1.] {
            let site = PanelCell {
                porosity: fraction,
                ..PISTON
            };
            let mut p = PanelLoad::new(SPEC, vec![site]).unwrap();
            let mut f = [1.; 3];
            p.couple(&[0.; 3], &mut f).unwrap();
            p.advance(&[0., 0., -1.]).unwrap();
            let pressure =
                SPEC.density_kg_m3 * SPEC.sound_speed_m_s.powi(2) * (1. - fraction) * SPEC.dt_s
                    / SPEC.depth_m;
            p.couple(&[0.; 3], &mut f).unwrap();
            let (_, open, mass) = p.geometry();
            let accel = pressure * area * fraction / mass;
            assert!((p.flux_m3_s() - open * SPEC.dt_s * accel).abs() < 1e-14);
            assert!((f[2] - 1. + mass * accel - area * pressure).abs() < 1e-14);
            let mut motion = [2.; 3];
            p.radiators(&mut motion).unwrap();
            assert_eq!(&motion[..2], &[2., 2.]);
            assert!((motion[2] - ((1. - fraction) * 2. + fraction * accel)).abs() < 1e-11);
        }
    }

    #[test]
    fn g1_uniform_partition_has_one_piston_response_across_partial_tiles() {
        // A translating inspection panel has no relative motion within
        // the hierarchy. Its first traction must depend on total area.
        let sites = (0..18)
            .map(|i| PanelCell {
                xy: [i, 0],
                node: 17 - i,
                ..PISTON
            })
            .collect();
        let mut p = PanelLoad::new(
            Plenum {
                baffled: true,
                ..SPEC
            },
            sites,
        )
        .unwrap();
        let mut f = [0.; 18];
        p.couple(&[0.1; 18], &mut f).unwrap();
        let area = SPEC.pitch_m.powi(2);
        let radius = (18. * area / PI).sqrt();
        let rate = 2_f64.sqrt() * SPEC.sound_speed_m_s / radius;
        let expected =
            -area * SPEC.density_kg_m3 * SPEC.sound_speed_m_s * 0.1 / (1. + rate * SPEC.dt_s / 2.);
        assert!(f.iter().all(|&force| (force - expected).abs() < 1e-15));
        assert!((p.exterior_work_j() + 18. * expected * 0.1 * SPEC.dt_s).abs() < 1e-17);
    }

    #[test]
    fn g0_refuse_aliases_unstable_steps_and_out_of_order_updates() {
        for bad in [
            PanelCell {
                xy: [1, 1],
                ..PISTON
            },
            PanelCell { node: 0, ..PISTON },
            PanelCell {
                xy: [0, 1],
                node: 0,
                porosity: f64::NAN,
            },
        ] {
            assert!(PanelLoad::new(SPEC, vec![PISTON, bad]).is_err());
        }
        let other = PanelCell {
            xy: [0, 0],
            node: 0,
            ..PISTON
        };
        assert!(PanelLoad::new(Plenum { dt_s: 0.01, ..SPEC }, vec![PISTON, other]).is_err());
        let mut model = PanelLoad::new(SPEC, vec![PISTON]).unwrap();
        let mut force = [0.; 3];
        assert!(model.advance(&[0.; 3]).is_err());
        assert!(model.couple(&[0.; 3], &mut force[..2]).is_err());
        model.couple(&[0.; 3], &mut force).unwrap();
        assert!(model.couple(&[0.; 3], &mut force).is_err());
        assert!(model.advance(&[0.; 2]).is_err());
        model.advance(&[0.; 3]).unwrap();
        assert_eq!(force, [0.; 3]);
    }
}
