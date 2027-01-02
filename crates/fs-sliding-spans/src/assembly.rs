//! The first 18 scalars describe the supports and sliding material. Each wire
//! contributes ten propagation coefficients and eight mounting / loss values.
//! Each remaining row is one mass-normalized mode on the two sets of ports.
//! All quantities are SI. No pitch, audio waveform or device ID enters here.

use super::{RATE, moving_span::MovingSpan, string};

pub const SLOTS: usize = 4;
pub const MAX_MODES: usize = 2048;
const HEADER: usize = 18;
pub const CAPACITY: usize = HEADER + 18 * SLOTS + 10 * MAX_MODES;

/// A simply supported moving band of identical circular fibres. The two
/// quadrature strips each have the mass, preload and count specified here.
#[derive(Clone, Copy, Debug)]
pub struct Band {
    pub length_m: f64,
    pub width_m: f64,
    pub strip_mass_kg: f64,
    pub density_kg_m3: f64,
    pub strip_tension_n: f64,
    pub fibres_per_strip: usize,
    pub young_pa: f64,
    pub viscosity_pa_s: f64,
    pub quality: f64,
    pub retained_modes: usize,
    pub flattening_load_n: f64,
}

/// Uniform rigid pivoting bar supporting the return legs.
#[derive(Clone, Copy, Debug)]
pub struct Pivot {
    pub length_m: f64,
    pub volume_m3: f64,
    pub density_kg_m3: f64,
}

/// Each cable crosses the band, acts on a flexible support and returns
/// to the pivot. An optional sleeve lies between that support and pivot.
/// To omit twist, set its speed, surface impedance and quality to zero together.
#[derive(Clone, Copy, Debug)]
pub struct Cable {
    pub length_m: f64,
    pub tension_n: f64,
    pub kg_per_m: f64,
    pub bending_rigidity_nm2: f64,
    /// Shares of the stretching and the bending energy that the material
    /// loses per radian of a cycle.
    pub tension_loss_factor: f64,
    pub bending_loss_factor: f64,
    pub distance_to_support_m: f64,
    pub torsional_wave_speed_m_s: f64,
    pub torsional_impedance_referred_to_surface_ns_m: f64,
    pub twist_quality: f64,
    pub offset_along_band_m: f64,
    pub return_length_m: f64,
    /// Distance from the support in metres and mass in kg.
    pub sleeve: Option<(f64, f64)>,
    pub pivot_reflectivity: f64,
    pub anchor_reflectivity: f64,
    /// Weight on each neighbour in the three-point diffusive loss stencil.
    pub spreading: f64,
}

/// One half of a two-point quadrature across a band of unbonded filaments.
/// Geometry and material are shared by the axial and transverse equations.
#[derive(Clone, Copy)]
pub(crate) struct Strip {
    pub length: f64,
    pub width: f64,
    pub mass: f64,
    pub tension: f64,
    pub area: f64,
    pub modulus: f64,
    pub viscosity: f64,
    pub rigidity: f64,
    pub quality: f64,
    pub modes: usize,
    pub inertia: f64,
}

impl Strip {
    fn read(row: &[f64]) -> Result<Self, Invalid> {
        let &[
            length,
            width,
            mass,
            density,
            tension,
            filaments,
            modulus,
            viscosity,
            quality,
            modes,
        ] = row
        else {
            return Err(Invalid::Size);
        };
        if row.iter().any(|&v| v <= 0.)
            || filaments.fract() != 0.
            || modes.fract() != 0.
            || modes > 512.
        {
            return Err(Invalid::Strip);
        }
        let area = mass / (density * length);
        // Independent bending adds the moments of the individual fibres.
        let rigidity = modulus * area.powi(2) / (4. * std::f64::consts::PI * filaments);
        let modes = modes as usize;
        let inertia = 2. * RATE * mass / 3.;
        if !area.is_normal()
            || !inertia.is_normal()
            || !rigidity.is_normal()
            || !MovingSpan::resolved(RATE, length, mass, tension, rigidity, quality, modes)
        {
            return Err(Invalid::Strip);
        }
        Ok(Self {
            length,
            width,
            mass,
            tension,
            area,
            modulus,
            viscosity,
            rigidity,
            quality,
            modes,
            inertia,
        })
    }

    pub fn span(self) -> MovingSpan {
        MovingSpan::new(
            RATE,
            self.length,
            self.mass,
            self.tension,
            self.rigidity,
            self.quality,
            self.modes,
        )
    }

    pub fn edge(self) -> f64 {
        self.width * 0.5 * string::GAUSS
    }
}

/// The stops and the band share the available length. As the stop
/// travels towards the support the band's workspace narrows with it.
#[derive(Clone, Copy)]
pub(crate) struct Travel {
    pub limit: f64,
    pub near_m: f64,
    pub clearance_m: f64,
}

#[derive(Clone, Copy)]
pub(crate) struct Supports {
    pub count: usize,
    pub board: f64,
    pub spacing: f64,
    pub slope: f64,
    pub pivot: f64,
    pub volume: f64,
    pub density: f64,
    pub load: f64,
    /// Farthest contact asked for (m). Zero for the band's own range.
    pub far: f64,
    pub travel: Option<Travel>,
}

impl Supports {
    pub fn near(self) -> f64 {
        self.travel
            .map_or(0.018 * self.station_scale(), |r| r.near_m)
    }

    /// Lower bound on speaking fraction including the wrist excursion.
    pub fn shortest(self) -> f64 {
        self.travel
            .map_or(0.45, |r| (-r.limit / 12.).exp2() - 0.006 / self.board)
    }

    pub fn return_leg(self, length: f64) -> f64 {
        self.travel
            .map_or(0.45 * length - self.farthest(), |r| r.clearance_m)
    }

    // How far from the support the contact can go.
    pub fn farthest(self) -> f64 {
        self.far.max(0.042 * self.station_scale())
    }

    // Preserve the original stroke on short boards. On longer boards
    // maintain the same fraction of speaking length at the contact.
    pub fn station_scale(self) -> f64 {
        (self.board / 0.328).max(1.)
    }
}

#[derive(Default, Clone, Copy)]
pub(crate) struct Wire {
    pub propagation: [f64; 10],
    pub offset: f64,
    pub after: f64,
    pub station: f64,
    pub mass: f64,
    pub tail_return: f64,
    pub open_return: f64,
    pub pad_return: f64,
    pub spreading: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Invalid {
    Size,
    NonFinite,
    Supports,
    Drive,
    Strip,
    Wire(usize),
    Mode(usize),
    Singular,
}

#[derive(Clone)]
pub(crate) struct Assembly {
    pub supports: Supports,
    pub strip: Strip,
    pub wires: [Wire; SLOTS],
}

impl Assembly {
    pub fn mechanical(band: Band, pivot: Pivot, cables: &[Cable]) -> Result<Self, Invalid> {
        if cables.is_empty() || cables.len() > SLOTS {
            return Err(Invalid::Size);
        }
        let mut rows = [0.; HEADER + 18 * SLOTS];
        rows[..HEADER].copy_from_slice(&[
            cables.len() as f64,
            0.,
            0.,
            0.,
            pivot.length_m,
            pivot.volume_m3,
            pivot.density_kg_m3,
            band.flattening_load_n,
            band.length_m,
            band.width_m,
            band.strip_mass_kg,
            band.density_kg_m3,
            band.strip_tension_n,
            band.fibres_per_strip as f64,
            band.young_pa,
            band.viscosity_pa_s,
            band.quality,
            band.retained_modes as f64,
        ]);
        for (line, row) in cables.iter().zip(rows[HEADER..].as_chunks_mut::<18>().0) {
            let (station, mass) = line.sleeve.unwrap_or((0., 0.));
            if line.sleeve.is_some() && mass <= 0. {
                return Err(Invalid::Supports);
            }
            *row = [
                line.length_m,
                line.tension_n,
                line.kg_per_m,
                line.bending_rigidity_nm2,
                line.tension_loss_factor,
                line.bending_loss_factor,
                line.distance_to_support_m,
                line.torsional_wave_speed_m_s / (2. * line.length_m),
                line.torsional_impedance_referred_to_surface_ns_m,
                line.twist_quality,
                line.offset_along_band_m,
                line.return_length_m,
                station,
                mass,
                line.pivot_reflectivity,
                line.anchor_reflectivity,
                line.anchor_reflectivity,
                line.spreading,
            ];
        }
        Self::read(&rows[..HEADER + 18 * cables.len()], false).map(|(assembly, _)| assembly)
    }

    pub fn read(card: &[f64], player: bool) -> Result<(Self, &[f64]), Invalid> {
        if !(HEADER..=CAPACITY).contains(&card.len()) {
            return Err(Invalid::Size);
        }
        if !card.iter().all(|x| x.is_finite()) {
            return Err(Invalid::NonFinite);
        }
        let count = card[0] as usize;
        if !(1..=SLOTS).contains(&count) || count as f64 != card[0] {
            return Err(Invalid::Supports);
        }
        let supports = Supports {
            count,
            board: card[1],
            spacing: card[2],
            slope: card[3],
            pivot: card[4],
            volume: card[5],
            density: card[6],
            load: card[7],
            far: 0.,
            travel: None,
        };
        // Finite travel of this hand, not a limit on the wave equation.
        if player
            && (!(0. ..=1.15).contains(&supports.board)
                || supports.board == 0.
                || !(0. ..=0.013).contains(&supports.spacing)
                || supports.slope < 0.
                || supports.slope > 0.1)
            || card[4..8].iter().any(|&x| x <= 0.)
            || !(supports.volume * supports.density * RATE).is_finite()
            || !(1. / supports.pivot).is_finite()
        {
            return Err(Invalid::Supports);
        }
        let strip = Strip::read(&card[8..HEADER])?;
        if player && strip.length < 0.50 {
            return Err(Invalid::Strip);
        }
        let start = HEADER + 18 * count;
        let modes = card.get(start..).ok_or(Invalid::Size)?;
        if player
            && (modes.is_empty() || !modes.len().is_multiple_of(10) || modes.len() / 10 > MAX_MODES)
        {
            return Err(Invalid::Size);
        }
        let mut wires = [Wire::default(); SLOTS];
        for (i, row) in card[HEADER..start].as_chunks::<18>().0.iter().enumerate() {
            let wire = Wire {
                propagation: row[..10].try_into().unwrap(),
                offset: row[10],
                after: row[11],
                station: row[12],
                mass: row[13],
                tail_return: row[14],
                open_return: row[15],
                pad_return: row[16],
                spreading: row[17],
            };
            if row[0] <= 0.
                || row[1] <= 0.
                || row[2] <= 0.
                || row[3] < 0.
                || row[4] < 0.
                || row[5] < 0.
                || row[6] <= 0.
                || (row[7..10] != [0.; 3] && row[7..10].iter().any(|&x| x <= 0.))
                || wire.offset.abs() >= if player { 0.055 } else { strip.length }
                || wire.station < 0.
                || wire.station >= wire.after
                || wire.mass < 0.
                || (wire.mass == 0.) != (wire.station == 0.)
                || !(wire.mass * RATE).is_finite()
                || row[14..17].iter().any(|x| !(0. ..=1.).contains(x))
                || !(0. ..=0.5).contains(&wire.spreading)
                || !string::resolved(&wire, strip, supports)
            {
                return Err(Invalid::Wire(i));
            }
            wires[i] = wire;
        }
        Ok((
            Self {
                supports,
                strip,
                wires,
            },
            modes,
        ))
    }

    pub fn check_modes(&self, modes: &[f64]) -> Result<(), Invalid> {
        let count = self.supports.count;
        if modes.is_empty() || !modes.len().is_multiple_of(10) || modes.len() / 10 > MAX_MODES {
            return Err(Invalid::Size);
        }
        for (i, m) in modes.as_chunks::<10>().0.iter().enumerate() {
            if m[0] <= 0.
                || m[0] >= std::f64::consts::PI * RATE
                || m[1] < 0.
                || (count..SLOTS).any(|j| m[2 + j] != 0. || m[6 + j] != 0.)
            {
                return Err(Invalid::Mode(i));
            }
        }
        Ok(())
    }
}
