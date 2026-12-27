//! What the page can call. Numbers cross as flat arrays in the module's memory,
//! and refusals as thrown strings.

use crate::compactor::Job;
use crate::flare::{Flare, Stack};
use crate::gulls::Gull;
use crate::trees::Stand;
use crate::unload::{Trailer, Unload};
use fs_runtime::landfill::Machine as LiveMachine;
use wasm_bindgen::prelude::*;

/// See [`crate::flank`].
#[wasm_bindgen]
pub fn flank(
    teeth: usize,
    module_m: f64,
    pressure_rad: f64,
    internal: bool,
    steps: usize,
) -> Result<Vec<f64>, String> {
    crate::flank(teeth, module_m, pressure_rad, internal, steps)
}

/// The numbers [`Machine::step`] gives, in order.
const NAMES: &str = "x,y,z,r00,r01,r02,r10,r11,r12,r20,r21,r22,\
rock,rl,rr,steer,fl,fr,blade,crank,shaft,\
engineRpm,engineTorque,turbineRpm,shaftTorque,fuel,speed,slip,\
loadRl,loadRr,loadFl,loadFr,peakStress,steerPressure,liftPressure,pass,lane,lift,\
engineWork,compactionWork,shearWork,fuelBurned,density0,density1,density2";

/// A compactor and the waste under it.
#[wasm_bindgen]
pub struct Machine {
    inner: LiveMachine,
    out: Vec<f32>,
    heights: Vec<f32>,
    densities: Vec<f32>,
}

#[wasm_bindgen]
impl Machine {
    #[wasm_bindgen(constructor)]
    pub fn new(
        lift_m: f64,
        grade: f64,
        passes: usize,
        cell_m: f64,
        seed: u32,
    ) -> Result<Machine, String> {
        let job = Job {
            lift_m,
            grade,
            passes,
            cell_m,
            seed,
            ..Job::default()
        };
        let mut machine = Self {
            inner: LiveMachine::new(job)?,
            out: Vec::new(),
            heights: Vec::new(),
            densities: Vec::new(),
        };
        machine.read();
        Ok(machine)
    }

    pub fn names() -> String {
        NAMES.to_string()
    }

    /// Columns along `x` and `y`, their side, and the corner they start from.
    pub fn grid(&self) -> Vec<f64> {
        let g = self.inner.ground().grid();
        vec![
            g.cells[0] as f64,
            g.cells[1] as f64,
            g.cell_m,
            g.origin_m[0],
            g.origin_m[1],
        ]
    }

    /// Advance by `dt` seconds of the machine's time and return where the
    /// numbers named by [`Machine::names`] sit in memory.
    pub fn step(&mut self, dt: f64) -> Result<*const f32, String> {
        self.inner.step(dt)?;
        self.read();
        Ok(self.out.as_ptr())
    }

    fn read(&mut self) {
        let (pose, joints) = self.inner.pose();
        let p = pose.translation();
        let g = self.inner.gauges();
        let turned = pose.rotation().matrix().m;
        let loads = g.support_n;
        let row = [p.x, p.y, p.z]
            .into_iter()
            .chain(turned)
            .chain(joints.iter().copied())
            .chain([
                self.inner.shaft_rad,
                g.engine_rpm,
                g.engine_torque_nm,
                g.turbine_rpm,
                g.shaft_torque_nm,
                g.fuel_l_h,
                g.speed_m_s,
                g.slip,
            ])
            .chain(loads)
            .chain([
                g.peak_stress_pa,
                g.steer_pa,
                g.lift_pa,
                g.pass as f64,
                g.lane as f64,
                g.lift as f64,
                g.engine_work_j,
                g.compaction_work_j,
                g.shear_work_j,
                g.fuel_kg,
                self.inner.lane_density(0),
                self.inner.lane_density(1),
                self.inner.lane_density(2),
            ]);
        self.out.clear();
        self.out.extend(row.map(|v| v as f32));
    }

    /// Height of every column's surface [m], along `x` first.
    pub fn heights(&mut self) -> *const f32 {
        let ground = self.inner.ground();
        let [nx, ny] = ground.grid().cells;
        self.heights.clear();
        for j in 0..ny {
            self.heights
                .extend((0..nx).map(|i| ground.surface_m(i, j) as f32));
        }
        self.heights.as_ptr()
    }

    /// Density of every column [kg/m^3], in the same order.
    pub fn densities(&mut self) -> *const f32 {
        let ground = self.inner.ground();
        let [nx, ny] = ground.grid().cells;
        self.densities.clear();
        for j in 0..ny {
            self.densities
                .extend((0..nx).map(|i| ground.density_kg_m3(i, j) as f32));
        }
        self.densities.as_ptr()
    }
}

/// Trees in the wind, which blows along `+x`.
#[wasm_bindgen]
pub struct Trees {
    inner: Stand,
}

#[wasm_bindgen]
impl Trees {
    /// Thirteen numbers a tree: see [`crate::trees::Tree`] for their order.
    #[wasm_bindgen(constructor)]
    pub fn new(trees: &[f64], speed_10m: f64, seed: u32) -> Result<Trees, String> {
        Ok(Self {
            inner: Stand::new(trees, speed_10m, seed)?,
        })
    }
    /// Upwind terrain roughness length in metres. Wind speed is at 10 m.
    #[wasm_bindgen(js_name = atSite)]
    pub fn at_site(
        trees: &[f64],
        speed_10m: f64,
        roughness_m: f64,
        seed: u32,
    ) -> Result<Trees, String> {
        Ok(Self {
            inner: Stand::at_site(trees, speed_10m, roughness_m, seed)?,
        })
    }
    pub fn hertz(&self, tree: usize) -> f64 {
        self.inner.hertz(tree)
    }
    /// Advance by `dt` seconds and return where the tips' displacements sit:
    /// along and across the wind for each tree [m].
    pub fn step(&mut self, dt: f64) -> Result<*const f32, String> {
        self.inner.step(dt)?;
        Ok(self.inner.tips.as_ptr())
    }
}

/// An enclosed flare.
#[wasm_bindgen]
pub struct Burner {
    inner: Flare,
}

#[wasm_bindgen]
impl Burner {
    #[wasm_bindgen(constructor)]
    pub fn new(
        inside_diameter_m: f64,
        height_m: f64,
        damper_m2: f64,
        burners: usize,
        burner_diameter_m: f64,
        methane: f64,
        carbon_dioxide: f64,
    ) -> Result<Burner, String> {
        let stack = Stack {
            inside_diameter_m,
            height_m,
            damper_m2,
            burners,
            burner_diameter_m,
        };
        Ok(Self {
            inner: Flare::new(stack, methane, carbon_dioxide)?,
        })
    }
    /// Temperature [K], damper opening, air ratio, heat [MW], flame height [m],
    /// gas speed [m/s], time in the stack [s] and dry oxygen share.
    pub fn hold(&self, gas_m3_s: f64, set_k: f64) -> Result<Vec<f64>, String> {
        let b = self.inner.hold(gas_m3_s, set_k)?;
        Ok(vec![
            b.kelvin,
            b.opening,
            b.air_ratio,
            b.megawatts,
            b.flame_m,
            b.speed_m_s,
            b.seconds,
            b.oxygen,
        ])
    }
}

/// A walking-floor trailer emptying itself.
#[wasm_bindgen]
pub struct Floor {
    inner: Unload,
}

#[wasm_bindgen]
impl Floor {
    /// The numbers of [`Trailer`], in its order.
    #[wasm_bindgen(constructor)]
    pub fn new(trailer: &[f64]) -> Result<Floor, String> {
        let &[
            bore_m,
            rod_m,
            stroke_m,
            group_kg,
            length,
            width,
            height,
            load_kg_m3,
        ] = trailer
        else {
            return Err(format!("a trailer is 8 numbers, not {}", trailer.len()));
        };
        let trailer = Trailer {
            bore_m,
            rod_m,
            stroke_m,
            group_kg,
            load_length_m: length,
            load_width_m: width,
            load_height_m: height,
            load_kg_m3,
        };
        Ok(Self {
            inner: Unload::new(trailer)?,
        })
    }
    /// Advance by `dt` seconds. Gives how far each slat group is drawn back [m],
    /// how far the load has moved [m], the load left [kg] and the oil pressure
    /// [Pa].
    pub fn step(&mut self, dt: f64) -> Result<Vec<f64>, String> {
        let r = self.inner.step(dt)?;
        let [a, b, c] = r.drawn_m;
        Ok(vec![a, b, c, r.carried_m, r.load_kg, r.pressure_pa])
    }
}

/// How a gull flies. `bird` is mass [kg], span [m], wing area [m^2] and the
/// share of its span it keeps on the upstroke, `outline` its chords from
/// shoulder to tip, and `flight` airspeed [m/s], beats a second, load factor and
/// climb [m/s].
///
/// Gives half the stroke angle [rad], incidence [rad], twist, muscle power [W],
/// the sink of the glide between beats [m/s], and then the body's height through
/// one beat [m], which starts level on the way up.
#[wasm_bindgen]
pub fn gull(bird: &[f64], outline: &[f64], flight: &[f64]) -> Result<Vec<f64>, String> {
    let (&[mass_kg, span_m, area_m2, upstroke_span], &[airspeed, beats, load, climb]) =
        (bird, flight)
    else {
        return Err("a gull and its flight are 4 numbers each".to_string());
    };
    let gull = Gull {
        mass_kg,
        span_m,
        area_m2,
        upstroke_span,
        outline: outline.to_vec(),
    };
    let (beat, sink) = gull.flight(airspeed, beats, load, climb)?;
    let mut out = vec![
        beat.half_stroke_rad,
        beat.incidence_rad,
        beat.twist,
        beat.power.muscle_w,
        sink,
    ];
    out.extend(beat.bob_m);
    Ok(out)
}
