//! Explicit small-deflection Kirchhoff plate on a square lattice.
//!
//! The supplied node indices are row major. Any node outside the active
//! set is clamped, including the two required layers surrounding the set.
//! The first physical station (0,0) is at column 2, row 2. Material axes
//! are aligned with the lattice. A profile may vary along x.

use crate::PlateSection;

/// Orthotropic plane stress expressed by ratios to the y-axis modulus.
/// This form preserves a material table's transverse and shear ratios.
#[derive(Clone, Copy, Debug)]
pub struct Orthotropic {
    /// Thickness of the reference section [m].
    pub thickness_m: f64,
    /// Volumetric mass density [kg/m³].
    pub density_kg_m3: f64,
    /// Young's modulus along y [Pa].
    pub e_y_pa: f64,
    /// Ratio of the Young's moduli E_x/E_y.
    pub ex_over_ey: f64,
    /// In-plane shear modulus divided by E_y.
    pub gxy_over_ey: f64,
    /// Negative transverse strain per longitudinal strain under y loading.
    pub nu_yx: f64,
}

impl Orthotropic {
    /// # Errors
    /// Refuses nonphysical or unrepresentable sections.
    pub fn section(self) -> Result<PlateSection, &'static str> {
        let Self {
            thickness_m: t,
            density_kg_m3,
            e_y_pa: e,
            ex_over_ey: r,
            gxy_over_ey: g,
            nu_yx: nu,
        } = self;
        if !(e > 0. && r > 0. && g > 0.) {
            return Err("expected positive moduli");
        }
        let y = e * t.powi(3) / (12. * (1. - nu * nu * r));
        let x = y * r;
        let shear = g * e * t.powi(3) / 12.;
        let section = PlateSection {
            d: [x, x * nu, 0., x * nu, y, 0., 0., 0., shear],
            thickness: t,
            density: density_kg_m3,
        };
        section
            .validate()
            .map_err(|_| "invalid orthotropic grid section")?;
        Ok(section)
    }
}

/// Bilinear translation and scaled directional slope, with the dual
/// force and moment weights at the same four nodes.
#[derive(Clone, Copy, Debug)]
pub struct Footprint([(usize, [f64; 2]); 4]);

impl Footprint {
    /// Apply the motion map to this grid's displacements or velocities.
    /// The input must cover the grid used to prepare this footprint.
    #[must_use]
    #[inline]
    pub fn sample(self, field: &[f64]) -> [f64; 2] {
        let mut out = [0.; 2];
        for (i, [a, b]) in self.0 {
            out[0] += a * field[i];
            out[1] += b * field[i];
        }
        out
    }

    /// Add conjugate forces [N] to a force buffer on the same grid.
    #[inline]
    pub fn load(self, buffer: &mut [f64], [normal, tangent]: [f64; 2]) {
        for (i, [a, b]) in self.0 {
            buffer[i] += a * normal + b * tangent;
        }
    }
}

/// A prepared sheet. The active list defines iteration order. State and
/// scratch are allocated during construction. The caller checks cancellation
/// at tile boundaries and verifies stability of added stiffeners and loads.
pub struct ClampedGrid {
    nx: usize,
    h: f64,
    dt: f64,
    nodes: Vec<usize>,
    mass: Vec<f64>,
    q: Vec<f64>,
    v: Vec<f64>,
    memory: Vec<f64>,
    work: Vec<f64>,
    pending: Vec<[f64; 4]>,
    k: [f64; 3],
    visc: [f64; 2],
    nu: f64,
    thickness: f64,
    reference_mass: f64,
    sections: Vec<Section>,
    impedance: f64,
    retention: f64,
    strips: Vec<([(usize, f64); 12], f64)>,
    lines: Vec<([usize; 3], f64)>,
}

// A thickness profile across x. The neighbours share the same
// twisting and loss coefficients at the half steps. Apply second
// differences on both sides of D(x) to conserve bending work.
#[derive(Clone, Copy)]
struct Section {
    x: [f64; 3],
    y: f64,
    mixed: [f64; 3],
    drag: [f64; 3],
}

impl Section {
    fn new([x, y, xy]: [f64; 3], [vx, vy]: [f64; 2], nu: f64, [a, b, c]: [f64; 3]) -> Self {
        let (l, r) = (0.5 * (a + b), 0.5 * (b + c));
        let [aa, bb, cc] = [a, b, c].map(|u| u.powi(3));
        let cross = x * nu;
        let shear = xy - 2. * cross;
        let (s, t) = (shear * l.powi(3), shear * r.powi(3));
        Self {
            x: [x * aa, -2. * x * bb, x * cc],
            y: y * bb,
            mixed: [
                cross * (aa + bb) + s,
                -4. * cross * bb - s - t,
                cross * (cc + bb) + t,
            ],
            drag: [vx * l * l, vy * b * b, vx * r * r],
        }
    }

    #[inline]
    fn load(self, i: usize, n: usize, q: &[f64], v: &[f64]) -> (f64, f64) {
        let dx = |j: usize| q[j - 1] + q[j + 1] - 2. * q[j];
        let dy = |j: usize| q[j - n] + q[j + n] - 2. * q[j];
        let [l, m, r] = self.x;
        let [a, b, c] = self.mixed;
        let [u, w, z] = self.drag;
        (
            l * dx(i - 1)
                + m * dx(i)
                + r * dx(i + 1)
                + self.y * (dy(i - n) + dy(i + n) - 2. * dy(i))
                + a * dy(i - 1)
                + b * dy(i)
                + c * dy(i + 1),
            u * (v[i] - v[i - 1]) + w * (2. * v[i] - v[i + n] - v[i - n]) + z * (v[i] - v[i + 1]),
        )
    }
}

impl ClampedGrid {
    /// Assemble a uniform sheet with principal-axis loss factors. The
    /// negative velocity Laplacian gives the specified loss angle along
    /// either principal axis in the continuum limit. Dimensions include
    /// two layers of fixed nodes on every side. Start at rest.
    ///
    /// # Errors
    /// Rejects duplicates, bad halo, invalid material, nonpositive sampling
    /// intervals and a dry stencil Courant number squared of 3.5 or higher.
    pub fn new(
        [nx, ny]: [usize; 2],
        pitch_m: f64,
        dt_s: f64,
        nodes: Vec<usize>,
        material: Orthotropic,
        loss: [f64; 2],
    ) -> Result<Self, &'static str> {
        let h = pitch_m;
        let n = nx.checked_mul(ny).ok_or("grid area overflow")?;
        if nx < 5
            || ny < 5
            || nodes.is_empty()
            || n > (isize::MAX as usize) / 32
            || !(h > 0. && dt_s > 0. && dt_s.is_finite())
            || loss.iter().any(|x| *x < 0. || !x.is_finite())
        {
            return Err("invalid sheet grid, sampling or losses");
        }
        let section = material.section()?;
        let reference_mass = section.thickness * section.density * h * h;
        let (x, y) = (section.d[0], section.d[4]);
        let xy = section.d[1] + 2. * section.d[8];
        let k = [x / (h * h), y / (h * h), 2. * xy / (h * h)];
        let visc = std::array::from_fn(|j| loss[j] * ([x, y][j] * reference_mass).sqrt() / h);
        if !(reference_mass > 0. && reference_mass.is_finite() && k[0] > 0. && k[1] > 0.)
            || !k.iter().chain(&visc).all(|a| a.is_finite())
            || dt_s * dt_s * 16. * k.iter().map(|a| a.abs()).sum::<f64>() / reference_mass >= 3.5
        {
            return Err("unrepresentable sheet or excessive time step");
        }
        let mut mass = vec![0.; n];
        for &i in &nodes {
            if i >= n
                || !(2..nx - 2).contains(&(i % nx))
                || !(2..ny - 2).contains(&(i / nx))
                || mass[i] != 0.
            {
                return Err("duplicate node or missing two-layer clamp");
            }
            mass[i] = reference_mass;
        }
        Ok(Self {
            nx,
            h,
            dt: dt_s,
            mass,
            reference_mass,
            q: vec![0.; n],
            v: vec![0.; n],
            memory: vec![0.; n],
            work: vec![0.; n],
            pending: vec![[0.; 4]; nodes.len()],
            nodes,
            k,
            visc,
            nu: material.nu_yx,
            thickness: section.thickness,
            sections: vec![],
            impedance: 0.,
            retention: 0.,
            strips: vec![],
            lines: vec![],
        })
    }

    /// Active indices, in assembly order.
    #[must_use]
    pub fn nodes(&self) -> &[usize] {
        &self.nodes
    }

    /// Nodal masses [kg], including zeroes at fixed or absent nodes.
    #[must_use]
    pub fn mass(&self) -> &[f64] {
        &self.mass
    }

    /// Displacement [m], indexed by the original grid.
    #[must_use]
    pub fn displacement(&self) -> &[f64] {
        &self.q
    }

    /// Velocity [m/s], indexed by the original grid.
    #[must_use]
    pub fn velocity(&self) -> &[f64] {
        &self.v
    }

    /// Return the sheet, including the relaxing load, to rest.
    pub fn clear_motion(&mut self) {
        self.q.fill(0.);
        self.v.fill(0.);
        self.memory.fill(0.);
    }

    /// # Errors
    /// Refuses unknown, fixed or nonfinite initial conditions.
    pub fn set_motion(
        &mut self,
        node: usize,
        displacement_m: f64,
        velocity_m_s: f64,
    ) -> Result<(), &'static str> {
        if !self.active(node) || !displacement_m.is_finite() || !velocity_m_s.is_finite() {
            return Err("invalid grid motion");
        }
        self.q[node] = displacement_m;
        self.v[node] = velocity_m_s;
        Ok(())
    }

    fn active(&self, i: usize) -> bool {
        self.mass.get(i).is_some_and(|m| *m > 0.)
    }

    /// One thickness [m] per column including the halo. Bending scales
    /// cubically, velocity losses quadratically and base mass linearly.
    /// Added line masses are independent of the sheet thickness.
    ///
    /// # Errors
    /// Rejects a second profile, nonpositive thickness, unrepresentable
    /// coefficients or a local dry stencil exceeding the time step limit.
    pub fn grade(&mut self, thickness_m: &[f64]) -> Result<(), &'static str> {
        let h = self.thickness;
        let mass = self.reference_mass;
        let courant = self.dt * self.dt * 16. * self.k.iter().map(|a| a.abs()).sum::<f64>() / mass;
        if !self.sections.is_empty()
            || thickness_m.len() != self.nx
            || thickness_m.iter().any(|x| !x.is_finite() || *x <= 0.)
        {
            return Err("invalid thickness profile");
        }
        let mut sections = Vec::with_capacity(self.nodes.len());
        for &i in &self.nodes {
            let j = i % self.nx;
            let s = std::array::from_fn(|k| thickness_m[j + k - 1] / h);
            let local = self.mass[i] + mass * (s[1] - 1.);
            if !(local > 0.
                && local.is_finite()
                && courant * s.into_iter().fold(0., f64::max).powi(3) / s[1] < 3.5)
            {
                return Err("invalid tapered mass or time step");
            }
            let c = Section::new(self.k, self.visc, self.nu, s);
            if !c
                .x
                .iter()
                .chain(&c.mixed)
                .chain(&c.drag)
                .all(|a| a.is_finite())
                || !c.y.is_finite()
            {
                return Err("excessive thickness ratio");
            }
            sections.push(c);
        }
        for &i in &self.nodes {
            self.mass[i] += mass * (thickness_m[i % self.nx] / h - 1.);
        }
        self.sections = sections;
        Ok(())
    }

    /// Per-node resistance [N s/m] against motion relative to a relaxing
    /// velocity. The retention is the fraction of memory kept each step.
    ///
    /// # Errors
    /// Rejects negative or nonfinite resistance and retention outside [0,1].
    pub fn relaxing_load(&mut self, resistance: f64, retention: f64) -> Result<(), &'static str> {
        if !(resistance >= 0. && resistance.is_finite() && (0.0..=1.).contains(&retention)) {
            return Err("invalid relaxing load");
        }
        self.impedance = resistance;
        self.retention = retention;
        Ok(())
    }

    /// Conjugate normal and rolling port for a point [m] and a signed
    /// in-plane lever vector [m]. Its second coordinate is arm · grad(q).
    #[must_use]
    pub fn footprint(&self, [x, y]: [f64; 2], arm: [f64; 2]) -> Option<Footprint> {
        let (u, v) = (x / self.h, y / self.h);
        if !(0.0..(self.nx - 3) as f64).contains(&u)
            || !(0.0..(self.mass.len() / self.nx - 3) as f64).contains(&v)
        {
            return None;
        }
        let i = (v as usize + 2) * self.nx + u as usize + 2;
        let (a, b) = (u.fract(), v.fract());
        let [r, s] = arm.map(|d| d / self.h);
        let port = Footprint([
            (i, [(1. - a) * (1. - b), -r * (1. - b) - s * (1. - a)]),
            (i + 1, [a * (1. - b), r * (1. - b) - s * a]),
            (i + self.nx, [(1. - a) * b, -r * b + s * (1. - a)]),
            (i + self.nx + 1, [a * b, r * b + s * a]),
        ]);
        port.0
            .iter()
            .all(|(i, row)| self.active(*i) && row[1].is_finite())
            .then_some(port)
    }

    /// Add a discrete mass [kg] at an active station.
    ///
    /// # Errors
    /// Rejects fixed nodes, negative mass or overflow.
    pub fn add_mass(&mut self, node: usize, kg: f64) -> Result<(), &'static str> {
        if !self.active(node) || kg < 0. || !(self.mass[node] + kg).is_finite() {
            return Err("invalid nodal mass");
        }
        self.mass[node] += kg;
        Ok(())
    }

    /// Add energy k (q₀ − 2 q₁ + q₂)² / 2 at three equally spaced nodes.
    /// For a bonded beam, k [N/m] is EI times tributary length divided by
    /// the fourth power of the station spacing.
    ///
    /// # Errors
    /// Rejects irregular stations, clamped nodes and negative or nonfinite stiffness.
    pub fn add_curvature(&mut self, [a, b, c]: [usize; 3], k: f64) -> Result<(), &'static str> {
        if ![a, b, c].into_iter().all(|i| self.active(i))
            || a == b
            || a % self.nx + c % self.nx != 2 * (b % self.nx)
            || a / self.nx + c / self.nx != 2 * (b / self.nx)
            || k < 0.
            || !k.is_finite()
        {
            return Err("invalid curvature stations or stiffness");
        }
        self.lines.push(([a, b, c], k));
        Ok(())
    }

    /// Bond a line following a polyline in the mid-plane [m]. Lump each
    /// segment's mass at the nearest end nodes. Sample bending at equal
    /// intervals of arc length. Curved strips omit twist and axial strain.
    ///
    /// # Errors
    /// Rejects invalid geometry, material, unsupported attachments and
    /// excess stations before committing the mass and stiffness.
    pub fn bond_strip(
        &mut self,
        path_m: &[[f64; 2]],
        line_mass_kg_m: f64,
        rigidity_n_m2: f64,
        spacing_m: f64,
        station_budget: usize,
    ) -> Result<(), &'static str> {
        let k = rigidity_n_m2 / spacing_m.powi(3);
        if path_m.len() < 2
            || !(spacing_m > 0.
                && spacing_m.is_finite()
                && line_mass_kg_m >= 0.
                && rigidity_n_m2 >= 0.
                && k.is_finite())
        {
            return Err("invalid bonded strip");
        }
        let mut mass = self.mass.clone();
        let mut samples = Vec::new();
        let mut next = 0.;
        for pair in path_m.windows(2) {
            let [x, y] = pair[0];
            let (dx, dy) = (pair[1][0] - x, pair[1][1] - y);
            let len = dx.hypot(dy);
            if !(len > 0. && len.is_finite()) {
                return Err("invalid strip segment");
            }
            for &[px, py] in pair {
                let (u, v) = (px / self.h, py / self.h);
                if !(0.0..(self.nx - 3) as f64).contains(&u)
                    || !(0.0..(mass.len() / self.nx - 3) as f64).contains(&v)
                {
                    return Err("strip end outside grid");
                }
                let i = (v.round() as usize + 2) * self.nx + u.round() as usize + 2;
                if !self.active(i) {
                    return Err("unsupported strip end");
                }
                mass[i] += 0.5 * line_mass_kg_m * len;
                if !mass[i].is_finite() {
                    return Err("strip mass overflow");
                }
            }
            while next < len {
                if samples.len() == station_budget {
                    return Err("strip station budget exceeded");
                }
                let p = [x + dx * next / len, y + dy * next / len];
                samples.push(
                    self.footprint(p, [0.; 2])
                        .ok_or("unsupported strip station")?,
                );
                next += spacing_m;
            }
            next -= len;
        }
        self.mass = mass;
        for triple in samples.windows(3) {
            let weights = std::array::from_fn(|j| {
                let (i, [w, _]) = triple[j / 4].0[j % 4];
                (i, w * [1., -2., 1.][j / 4])
            });
            self.strips.push((weights, k));
        }
        Ok(())
    }

    /// Take a velocity-first step. On entry, the active rows of the
    /// buffer contain nodal forces [N]. On success these same rows hold
    /// acceleration [m/s²]. Extra receiver channels are untouched.
    ///
    /// # Errors
    /// A short buffer or nonfinite response leaves motion and input intact.
    #[inline]
    pub fn advance(&mut self, loads: &mut [f64]) -> Result<(), &'static str> {
        let input = loads
            .get_mut(..self.mass.len())
            .ok_or("short force buffer")?;
        let force_buffer = &mut self.work;
        force_buffer.copy_from_slice(input);
        let [kx, ky, kxy] = self.k;
        let [cx, cy] = self.visc;
        let n = self.nx;
        let q = &self.q;
        let v = &self.v;
        for &([a, b, c], k) in &self.lines {
            let force = k * (q[a] - 2. * q[b] + q[c]);
            force_buffer[a] -= force;
            force_buffer[b] += 2. * force;
            force_buffer[c] -= force;
        }
        for (stencil, k) in &self.strips {
            let force = k * stencil.iter().map(|&(i, w)| q[i] * w).sum::<f64>();
            for &(i, w) in stencil {
                force_buffer[i] -= w * force;
            }
        }
        for (j, &i) in self.nodes.iter().enumerate() {
            let (elastic, drag) = if self.sections.is_empty() {
                let xx = q[i + 1] + q[i - 1];
                let yy = q[i + n] + q[i - n];
                let xy = q[i + n + 1] + q[i + n - 1] + q[i - n + 1] + q[i - n - 1];
                let elastic = kx * (q[i + 2] + q[i - 2] - 4. * xx + 6. * q[i])
                    + ky * (q[i + 2 * n] + q[i - 2 * n] - 4. * yy + 6. * q[i])
                    + kxy * (xy - 2. * (xx + yy) + 4. * q[i]);
                let drag =
                    cx * (2. * v[i] - v[i + 1] - v[i - 1]) + cy * (2. * v[i] - v[i + n] - v[i - n]);
                (elastic, drag)
            } else {
                self.sections[j].load(i, n, q, v)
            };
            let rel = v[i] - self.memory[i];
            let memory = self.memory[i] + (1. - self.retention) * rel;
            let a = (force_buffer[i] - elastic - drag - self.impedance * rel) / self.mass[i];
            let speed = v[i] + self.dt * a;
            let position = q[i] + self.dt * speed;
            if !position.is_finite() || !memory.is_finite() {
                return Err("nonfinite grid step");
            }
            self.pending[j] = [position, speed, memory, a];
        }
        for (&i, &[q, v, m, a]) in self.nodes.iter().zip(&self.pending) {
            self.q[i] = q;
            self.v[i] = v;
            self.memory[i] = m;
            input[i] = a;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const PLATE: Orthotropic = Orthotropic {
        thickness_m: 0.003,
        density_kg_m3: 900.,
        e_y_pa: 2e9,
        ex_over_ey: 0.65,
        gxy_over_ey: 0.18,
        nu_yx: 0.23,
    };
    const DT: f64 = 1e-5;

    fn cover() -> ClampedGrid {
        let nodes = (2..9)
            .flat_map(|y| (2..9).map(move |x| 11 * y + x))
            .collect();
        ClampedGrid::new([11, 11], 0.1, DT, nodes, PLATE, [0.; 2]).unwrap()
    }

    #[test]
    fn g1_plate_section_and_point_response() {
        let mut sheet = cover();
        let section =
            PlateSection::orthotropic_plane_stress(1.3e9, 2e9, 0.65 * 0.23, 0.36e9, 0.003, 900.)
                .unwrap();
        let m = 0.003 * 900. * 0.01;
        let d = section.d;
        // Centre of the 13-point biharmonic stencil under a static deflection.
        let expected = -(6. * (d[0] + d[4]) + 8. * (d[1] + 2. * d[8])) * 0.002 / (0.01 * m);
        sheet.set_motion(60, 0.002, 0.).unwrap();
        let mut load = [0.; 122];
        load[121] = 7.;
        sheet.advance(&mut load).unwrap();
        assert!((load[60] / expected - 1.).abs() < 1e-14);
        assert_eq!(load[121], 7.);
        assert_eq!(sheet.velocity()[60], DT * load[60]);
    }

    #[test]
    fn g3_inclined_mount_preserves_virtual_work() {
        let sheet = cover();
        let port = sheet.footprint([0.23, 0.15], [0.03, -0.04]).unwrap();
        let v: [f64; 121] =
            std::array::from_fn(|i| 0.1 * (2. * (i % 11) as f64 + 3. * (i / 11) as f64) - 1.);
        let [speed, roll] = port.sample(&v);
        assert!((speed - 0.91).abs() < 1e-14 && (roll + 0.06).abs() < 1e-14);
        let mut f = [0.; 121];
        port.load(&mut f, [2., -5.]);
        let power: f64 = f.iter().zip(v).map(|(f, v)| f * v).sum();
        assert!((power - (2. * speed - 5. * roll)).abs() < 1e-14);
    }

    #[test]
    fn g3_bonded_line_on_tapered_hatch_is_reciprocal() {
        let mut sheet = cover();
        sheet
            .grade(&std::array::from_fn::<_, 11, _>(|i| {
                0.002 + 0.0001 * i as f64
            }))
            .unwrap();
        let bare = sheet.mass().iter().sum::<f64>();
        sheet
            .bond_strip(&[[0.3, 0.1], [0.3, 0.5]], 0.2, 230., 0.08, 6)
            .unwrap();
        assert!((sheet.mass().iter().sum::<f64>() - bare - 0.08).abs() < 1e-14);
        // Rigid translation and a uniform tilt cost no bending energy
        // along a straight strip, including at off-node stations.
        assert!(!sheet.strips.is_empty());
        for (row, _) in &sheet.strips {
            for axis in 0..3 {
                let affine: f64 = row
                    .iter()
                    .map(|&(i, w)| w * [1, i % sheet.nx, i / sheet.nx][axis] as f64)
                    .sum();
                assert!(affine.abs() < 1e-10);
            }
        }
        let mut cross = |a, b| {
            sheet.clear_motion();
            sheet.set_motion(a, 1., 0.).unwrap();
            let mut f = [0.; 121];
            sheet.advance(&mut f).unwrap();
            f[b] * sheet.mass()[b]
        };
        let k = cross(60, 71);
        assert!(k.abs() > 1. && (cross(71, 60) / k - 1.).abs() < 1e-13);
    }

    #[test]
    fn g0_refusals_leave_the_structure_and_motion_unchanged() {
        let mut sheet = cover();
        let before = sheet.mass().to_vec();
        assert!(
            sheet
                .bond_strip(&[[0.05, 0.1], [0.4, 0.4]], 0.2, 10., 0.01, 2)
                .is_err()
        );
        assert!(sheet.add_curvature([60, 61, 63], 1.).is_err());
        assert!(sheet.footprint([1., 0.], [0.; 2]).is_none());
        assert!(sheet.grade(&[f64::MAX; 11]).is_err());
        assert_eq!(sheet.mass(), before);
        let mut f = [0.; 121];
        f[60] = 1.;
        f[96] = f64::MAX;
        assert!(sheet.advance(&mut f).is_err());
        assert_eq!(f[60], 1.);
        assert!(sheet.velocity().iter().all(|v| *v == 0.));
    }

    #[test]
    fn g1_planed_panel_in_cylindrical_bending() {
        // A tapered access cover, shelving panel or clamped partition.
        // Constant curvature 2 across the grain, no twist. Taking the
        // second difference of D ∝ (1 + ax)^3 at x=0 gives 6 a².
        let a = 0.07;
        let s = Section::new([10., 12., 8.], [2., 3.], 0.3, [1. - a, 1., 1. + a]);
        let q: [f64; 49] = std::array::from_fn(|j| (j as f64 % 7. - 3.).powi(2));
        let (elastic, drag) = s.load(24, 7, &q, &[1.; 49]);
        assert!((elastic - 120. * a * a).abs() < 1e-12 && drag == 0.);
        let z = [0.; 49];
        let mut left = z;
        let mut right = z;
        left[24] = 1.;
        right[32] = 1.;
        let neighbour = Section::new([10., 12., 8.], [2., 3.], 0.3, [1., 1. + a, 1. + 2. * a]);
        assert_eq!(
            s.load(24, 7, &right, &z).0,
            neighbour.load(32, 7, &left, &z).0
        );
    }
}
