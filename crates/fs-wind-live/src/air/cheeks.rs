//! Extra oral storage and posterior tongue/velum contact. Cine MRI,
//! PMID 25234541, establishes the sequence. Areas, masses, compliance
//! and muscle recruitment are estimates for this player.
use super::{Storage,quadratic};

#[derive(Clone,Copy)]
pub(super) struct Seal{
    pub index:usize,
    loss:f64,
    shut:bool,
}

impl Seal{
    pub const OPEN:Self=Self{index:usize::MAX,loss:0.,shut:false};

    // Implicit loss at the new flux so an occluded port goes to rest,
    // without trapezoidal sign alternation at infinite resistance.
    pub fn change(self,q:&Storage,free:f64)->f64{
        if self.shut{return -q.y}
        quadratic(q.y+free,1.,q.gain*self.loss)-q.y
    }
}

#[derive(Default)]
pub(super) struct Pocket{
    position:f64,
    speed:f64,
    reference:f64,
    inflation:f64,
    closure:f64,
    nostrils:f64,
    intake:f64,
    used:f64,
    muscle:f64,
}
impl Pocket{
    const AREA:f64=0.0024; // two cheeks of 12 cm²
    const STROKE:f64=0.017;
    const MASS:f64=0.020;
    const K:f64=320.;

    #[cfg(feature="fine-grid")]
    pub fn activate(&mut self,pressure:f64,controls:[f64;3],dt:f64){
        let [inflate,close,sniff]=controls;
        self.reference=pressure;
        self.inflation+=(inflate-self.inflation)*(dt/0.028);
        self.closure+=(close-self.closure).clamp(-32.*dt,32.*dt);
        self.nostrils+=(sniff-self.nostrils).clamp(-24.*dt,24.*dt);
    }

    pub fn seal(&self,index:usize,area:f64,half_density:f64)->Seal{
        if self.closure==0.{return Seal::OPEN}
        let shut=self.closure>=1.;
        let loss=if shut{0.}else{
            let contraction=self.closure/(1.-self.closure);
            half_density*(contraction/area).powi(2)
        };
        Seal{index,loss,shut}
    }

    /// Coupled shunt on the last oral volume. Positive flow expands the
    /// cheeks and removes air from the duct. During the squeeze the
    /// buccinators take up the falling elastic load as the wall recedes.
    /// The pressure and flux follow from the wall and air dynamics.
    /// Return displaced flow (m³/s) and the extra mid-step gas volume (m³).
    pub fn step(&mut self,p:f64,glottal:f64,dt:f64)->(f64, f64){
        let preload=self.reference*Self::AREA;
        let ready=Self::K*0.0145;
        // The buccinators normally oppose most of the static load. Ease
        // them to charge the reservoir. A weak breath may fail to fill it.
        // A muscle can draw the cheek in but cannot push it out.
        let brace=(1.-self.inflation)*0.8*preload+self.inflation*(preload-ready).max(0.);
        let elastic=Self::K*self.position;
        let squeeze=(preload-elastic+0.10).max(0.);
        self.muscle=brace+(squeeze-brace)*self.closure;
        let damping=12.+45.*self.inflation*(1.-self.closure)-6.5*self.closure;
        let drive=preload+Self::AREA*p-elastic-self.muscle;
        self.speed+=dt*(drive-damping*self.speed)/Self::MASS;
        let dx=(dt*self.speed).clamp(-self.position,Self::STROKE-self.position);
        self.position+=dx;
        self.speed=dx/dt;

        // Separate quasi-steady inspiratory path, disconnected from
        // the pressurised mouth. Nasal flow 670 mL/s at 150 Pa (AWMF
        // 061-009, p.31), orifice scaling to 600 Pa peak suction. A
        // relaxed rest between phrases permits ordinary replenishment.
        let inspiration=if self.closure>=1.{self.nostrils}
            else if self.reference==0.{0.5}else{0.};
        self.intake=(0.00134*inspiration).min(self.used/dt);
        self.used=(self.used+dt*(glottal-self.intake)).max(0.);
        (Self::AREA*self.speed, Self::AREA*(self.position - 0.5*dx))
    }

    #[cfg(feature="fine-grid")]
    pub fn probe(&self,through:f64)->[f64;6]{
        [Self::AREA*self.position*1e6,-Self::AREA*self.speed*1e6,self.closure,
         through*1e6,self.intake*1e6,self.used*1e6]
    }
}

#[test]
fn g3_inflated_cheeks_add_air_compliance_at_the_reed_port() {
    use super::{Gas, Tract, Voicing};
    let gas = Gas::room();
    let dt = crate::DT;
    // Start at force balance, then drive the wall both ways. The reed
    // draw and the change in volume share one pressure increment.
    for (position, force) in [(0., 0.), (0.010, 0.), (0.014, 0.), (0.010, 1.), (0.010, -1.)] {
        let mut tract = Tract::new(gas, dt, Voicing::Open, true).unwrap();
        let cell = tract.cells[tract.outlet].gain;
        tract.pocket = Some(Pocket {
            position,
            reference: (Pocket::K * position + force) / Pocket::AREA,
            inflation: 1.,
            ..Pocket::default()
        });
        let (free, z) = tract.prepare(dt);
        let dx = dt * dt * force / Pocket::MASS;
        let compliance = dt / cell + (position + 0.5 * dx) * Pocket::AREA / gas.bulk;
        let draw = 40e-6;
        let dp = -(dt * draw + dx * Pocket::AREA) / compliance;
        assert!((free - z * draw - 0.5 * dp).abs() < 1e-10);
        tract.accept(draw);
        assert!((tract.cells[tract.outlet].y - dp).abs() < 1e-10);
    }
}
