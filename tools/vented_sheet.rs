//! Lay out the circular grille on this sheet and record the cavity probes.
use super::{DT, Grid};
#[path = "../crates/fs-aeroac/src/panel_load.rs"]
mod panel_load;
use panel_load::{PanelCell, PanelLoad, Plenum};

pub struct Air {
    load: PanelLoad,
    pressure_squares: Vec<f64>,
}

impl Air {
    pub fn new(g: &Grid, p: &[f64; 25], box_data: [f64; 5], mutual: bool) -> Self {
        let [depth, x, y, r, porosity] = box_data;
        assert!(r > 0. && porosity > 0. && porosity <= 1.);
        let sites = g
            .sheet
            .nodes()
            .iter()
            .map(|&node| {
                let ix = node % g.nx - 2;
                let iy = node / g.nx - 2;
                let inside = (ix as f64 * g.h - x).hypot(iy as f64 * g.h - y) < r;
                PanelCell {
                    xy: [ix - 1, iy - 1],
                    node,
                    porosity: if inside { porosity } else { 0. },
                }
            })
            .collect();
        let load = PanelLoad::new(
            Plenum {
                pitch_m: g.h,
                depth_m: depth,
                tile_width: 4,
                wall_thickness_m: p[5],
                density_kg_m3: p[22],
                sound_speed_m_s: p[23],
                viscosity_pa_s: p[24],
                dt_s: DT,
                baffled: mutual,
            },
            sites,
        )
        .expect("vented sheet assembly");
        let (total, open_area, vent_mass) = load.geometry();
        assert!(open_area > 0.);
        let count = load.pressures_pa().len();
        eprintln!(
            "{count} cavity cells, {total:.6} m³, {open_area:.6} m² open, plug {vent_mass:.7} kg"
        );
        Self {
            load,
            pressure_squares: vec![0.; count],
        }
    }

    pub fn couple(&mut self, g: &mut Grid) {
        self.load
            .couple(g.sheet.velocity(), &mut g.f)
            .expect("sheet motion");
        for (sum, p) in self
            .pressure_squares
            .iter_mut()
            .zip(self.load.pressures_pa())
        {
            *sum += p * p;
        }
    }

    pub fn advance(&mut self, g: &Grid) {
        self.load
            .advance(g.sheet.velocity())
            .expect("advanced sheet motion");
    }

    pub fn radiators(&self, g: &mut Grid) {
        self.load.radiators(&mut g.f).expect("sheet acceleration");
    }

    pub fn save(&mut self, f: &mut impl std::io::Write) {
        super::floats(f, &[self.load.flux_m3_s(), self.load.exterior_work_j()]);
        for (p, sum) in self.load.pressures_pa().zip(&mut self.pressure_squares) {
            super::floats(f, &[p, (*sum / 800.).sqrt()]);
            *sum = 0.;
        }
    }
}
