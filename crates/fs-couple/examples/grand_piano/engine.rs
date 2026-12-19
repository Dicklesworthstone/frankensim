//! Prepared reciprocal strings/board, hysteretic/viscoelastic felt and hammers.
//! Both the point-mass coupon image and geometry-derived flexible shanks remain
//! available. note_on supplies a post-escapement velocity; jack_on instead drives
//! the shank through its physical jack port and disengages at let-off.
//! The backcheck/rest stop is idealized, not a full grand-action reconstruction.
use fs_material::{Uniaxial, WoolFelt};
use fs_material::visco::GeneralizedMaxwell;
use fs_couple::render::plate::impact::cavity::{CavityCoupling, exchange::PreparedCavityExchange};
use super::{felt,geometry::Course,linear::{Bank,BoardMode,dampers,hammer_footprint}};
#[path = "felt_relaxation.rs"]
mod relaxation;
#[path = "hammer_shank.rs"]
mod shank;
pub use shank::Geometry as ShankGeometry;
#[path = "radiation.rs"]
pub mod radiation;
#[path = "hammer_contact_engine.rs"]
mod contact_solver;
#[path = "string_engine.rs"]
mod string_mechanics;
#[path = "felt_dampers.rs"]
pub mod felt_dampers;

/// Complete choice of one damper image through the existing input frontdoor.
/// Material and geometry admission remains with each physical owner.
pub enum DamperSpecification {
    Viscous(dampers::Specification),
    Felt(felt_dampers::Specification),
}
impl DamperSpecification {
    pub fn read(text: &str, courses: &[Course]) -> Result<Self, String> {
        let header = text.lines().map(|line| line.split('#').next().unwrap_or("").trim())
            .find(|line| !line.is_empty());
        if header == Some(felt_dampers::HEADER) {
            felt_dampers::Specification::read(text, courses).map(Self::Felt)
        } else {
            dampers::Specification::read(text, courses).map(Self::Viscous)
        }
    }
    pub fn load(path: &str, courses: &[Course]) -> Result<Self, String> {
        use std::io::Read;
        let mut text = String::new();
        std::fs::File::open(path).map_err(|e| format!("{path}: {e}"))?
            .take(1024*1024+1).read_to_string(&mut text).map_err(|e| format!("{path}: {e}"))?;
        Self::read(&text, courses)
    }
    pub fn estimated(courses: &[Course]) -> Result<Self, String> {
        dampers::Specification::estimated(courses).map(Self::Viscous)
    }
}

const CATCH_DISTANCE: f64 = 0.020; // idealized backcheck/rest gap
const LET_OFF_DISTANCE: f64 = 0.0015; // Chabassier/Durufle JSV 2014 Table 3

#[derive(Debug,Clone,Copy)]
pub enum Error {
    InvalidControl, UnknownKey, NotRearmed, NoConvergence,
    Contact(&'static str), NonFinite, Energy { defect_j:f64 },
}
impl std::fmt::Display for Error {
    fn fmt(&self,f:&mut std::fmt::Formatter<'_>)->std::fmt::Result {
        match self {
            Self::InvalidControl=>write!(f,"control outside its finite admitted range"),
            Self::UnknownKey=>write!(f,"key is not present in the admitted scale"),
            Self::NotRearmed=>write!(f,"hammer/key has not returned for another strike"),
            Self::NoConvergence=>write!(f,"coupled contact solve exhausted 32 sweeps"),
            Self::Contact(s)=>write!(f,"{s}"),Self::NonFinite=>write!(f,"nonfinite or excessive mechanical state"),
            Self::Energy{defect_j}=>write!(f,"mechanical work/energy defect {defect_j:e} J"),
        }
    }
}
impl std::error::Error for Error {}

#[derive(Clone,Copy,Debug,Default)]
struct Jack { peak_n:f64, duration_s:f64, elapsed_s:f64 }
#[derive(Clone,Copy,Debug)]
struct Hammer { motion:shank::State, active:bool, held:bool, latched:bool, on_rest:bool, jack:Jack }
#[derive(Clone,Debug)]
struct Contact { state:felt::State,memory:relaxation::Memory,overlap:f64,force:f64,enabled:bool }

#[derive(Clone,Copy,Debug,Default)]
pub struct Accounting {
    pub input_work_j:f64,
    /// Total felt dissipation: permanent crush plus reversible-branch viscosity.
    pub felt_loss_j:f64,
    /// The viscous subset of felt_loss_j; NOT added a second time to the total.
    pub felt_relaxation_loss_j:f64,
    pub shank_loss_j:f64,
    pub modal_loss_j:f64,
    /// Dissipation in the passive acoustic realization, not wood/felt loss.
    pub radiation_loss_j:f64,
    /// Explicit cavity momentum drag, separate from exterior radiation loss.
    pub cavity_loss_j:f64,
    pub damper_loss_j:f64,
    /// Prony relaxation subset of damper_loss_j, not an additional loss.
    pub damper_relaxation_loss_j:f64,
    /// Signed prescribed-pad work, already included in input_work_j.
    pub damper_actuator_work_j:f64,
    pub catch_loss_j:f64,
    pub max_balance_error_j:f64,
}
impl Accounting {
    pub fn dissipated_j(self)->f64 {self.felt_loss_j+self.shank_loss_j+self.modal_loss_j+self.radiation_loss_j+self.cavity_loss_j+self.damper_loss_j+self.catch_loss_j}
}

/// External linear-bank stepper for contact steps (`render-gpu-piano`).
/// Replaces `Bank::{energy, damp, predict, finish, commit}` while keeping
/// the instrument's own hammer, felt contact solve, catch, and energy ledger.
#[allow(dead_code)] // used by apps/instrument-lab/render-gpu-piano
pub trait ContactBank {
    fn energy_j(&self) -> f64;
    fn damp_half(&mut self, reverse: bool) -> Result<f64, String>;
    fn predict(&mut self, free_contact: &mut [f64]);
    fn finish(&mut self, forces: &[f64], next_contact_pos: &mut [f64]) -> Result<f64, ()>;
    fn commit(&mut self);
    fn read_board_v(&self, board_v: &mut [f64]);
    fn checkpoint(&mut self);
    fn restore(&mut self);
}

/// Authoritative non-bank state of an unpublished external stretch. The bank's
/// q/v checkpoint is owned by the external stepper; prepared trial scratch is
/// rebuilt from these hammer/contact states on the next mechanics step.
#[derive(Debug)]
pub struct ExternalHammerCheckpoint {
    hammers:Vec<Hammer>,contacts:Vec<Contact>,accounting:Accounting,
}

pub struct Instrument {
    pub bank:Bank,
    courses:Vec<Course>,laws:Vec<WoolFelt>,hammers:Vec<Hammer>,contacts:Vec<Contact>,
    hammer_models:Vec<shank::Prepared>,
    creep:Vec<relaxation::Prepared>,
    // Actual per-site areas: unison allocation times longitudinal quadrature.
    contact_areas:Vec<f64>,
    // Immutable authored contact geometry. Static recession is excluded from
    // the force/displacement projection but included in every felt overlap.
    contact_thickness_m:Vec<f64>,contact_recession_m:Vec<f64>,contact_hammer_projection:Vec<f64>,
    source_rate_n_s_m_p:Vec<f64>,
    contact_solver:Option<contact_solver::Prepared>,
    spatial_dampers:Option<dampers::Prepared>,
    felt_dampers:Option<felt_dampers::Prepared>,
    /// Supplied lateral/vertical viscous drag ratio for each complete course.
    transverse_damper_ratio:Option<Vec<f64>>,
    radiation:Option<radiation::Prepared>,
    cavity:Option<PreparedCavityExchange>,
    output_rate:u32,substeps:usize,sustain:f64,sostenuto:bool,una_corda:bool,
    /// Point-image controls only. A spatial specification owns its pad/free
    /// break and individual drag values instead. Neither is verified Model D data.
    pub last_damped_midi:u8,
    pub damper_drag_ns_m:f64,
    pub accounting:Accounting,
    contact_h:Vec<f64>,force:Vec<f64>,gap:Vec<f64>,active:Vec<usize>,
    hammer_free:Vec<f64>,hammer_next:Vec<Hammer>,jack_force:Vec<f64>,rest_force:Vec<f64>,
    saved_q:Vec<f64>,saved_v:Vec<f64>,saved_hammers:Vec<Hammer>,saved_contacts:Vec<Contact>,
}

impl Instrument {
    pub fn new(courses:Vec<Course>,board:&[BoardMode],rate:u32,substeps:usize,
        modes_per_string:usize,damping:bool)->Result<Self,String> {
        Self::new_with_felt(courses,board,rate,substeps,modes_per_string,damping,
            felt::demonstration_law()?,&relaxation::demonstration_prony())
    }

    /// Uniform-material, point-mass front door retained for coupon comparisons.
    #[allow(clippy::too_many_arguments)]
    pub fn new_with_felt(courses:Vec<Course>,board:&[BoardMode],rate:u32,substeps:usize,
        modes_per_string:usize,damping:bool,law:WoolFelt,prony:&GeneralizedMaxwell)->Result<Self,String> {
        let materials=(0..courses.len()).map(|_|(law.clone(),GeneralizedMaxwell {
            e_inf:prony.e_inf,terms:prony.terms.clone(),
        })).collect();
        Self::new_with_course_felts(courses,board,rate,substeps,modes_per_string,damping,materials)
    }

    /// One material card per course, with the original point-mass hammer image.
    /// Unison members share a material, never their internal contact histories.
    #[allow(clippy::too_many_arguments)]
    pub fn new_with_course_felts(courses:Vec<Course>,board:&[BoardMode],rate:u32,substeps:usize,
        modes_per_string:usize,damping:bool,materials:Vec<(WoolFelt,GeneralizedMaxwell)>)->Result<Self,String> {
        Self::build(courses,board,rate,substeps,modes_per_string,damping,materials,None)
    }

    /// Geometry-derived rigid rotation plus Timoshenko static bending reduction.
    /// Head masses and felt cards are per-course; the shank geometry is supplied.
    #[allow(clippy::too_many_arguments)]
    pub fn new_with_course_shanks(courses:Vec<Course>,board:&[BoardMode],rate:u32,substeps:usize,
        modes_per_string:usize,damping:bool,materials:Vec<(WoolFelt,GeneralizedMaxwell)>,
        geometry:ShankGeometry)->Result<Self,String> {
        Self::build(courses,board,rate,substeps,modes_per_string,damping,materials,Some(geometry))
    }

    #[allow(clippy::too_many_arguments)]
    fn build(courses:Vec<Course>,board:&[BoardMode],rate:u32,substeps:usize,
        modes_per_string:usize,damping:bool,materials:Vec<(WoolFelt,GeneralizedMaxwell)>,
        shank_geometry:Option<ShankGeometry>)->Result<Self,String> {
        Self::new_with_contact_geometry(courses,board,rate,substeps,modes_per_string,damping,
            materials,shank_geometry,None)
    }

    /// Demonstration felt/Prony material with explicit longitudinal contact
    /// geometry. This changes neither the scale's total felt area nor its mass.
    #[allow(clippy::too_many_arguments)]
    pub fn new_with_footprints(courses:Vec<Course>,board:&[BoardMode],rate:u32,substeps:usize,
        modes_per_string:usize,damping:bool,footprints:&hammer_footprint::Specification)->Result<Self,String> {
        Self::new_with_demonstration_geometry(courses,board,rate,substeps,modes_per_string,damping,
            Some(footprints),None)
    }

    /// The existing demonstration materials with explicitly projected string
    /// directions. Geometry changes neither material cards nor hammer area.
    #[allow(clippy::too_many_arguments)]
    pub fn new_with_demonstration_geometry(courses:Vec<Course>,board:&[BoardMode],rate:u32,substeps:usize,
        modes_per_string:usize,damping:bool,footprints:Option<&hammer_footprint::Specification>,
        secondary:Option<(&[Vec<f64>],&[f64])>)->Result<Self,String> {
        let law=felt::demonstration_law()?;let prony=relaxation::demonstration_prony();
        let materials=(0..courses.len()).map(|_|(law.clone(),GeneralizedMaxwell {
            e_inf:prony.e_inf,terms:prony.terms.clone(),
        })).collect();
        Self::new_with_transverse_contact_geometry(courses,board,rate,substeps,modes_per_string,damping,
            materials,None,footprints,secondary)
    }

    /// Complete cold physical construction. Every footprint site has separate
    /// existing felt/crush/Prony history, but all sites of one key share its ONE
    /// original hammer inertia and shank. No active material/geometry replacement.
    /// None retains the original contact image and arithmetic.
    #[allow(clippy::too_many_arguments)]
    pub fn new_with_contact_geometry(courses:Vec<Course>,board:&[BoardMode],rate:u32,substeps:usize,
        modes_per_string:usize,damping:bool,materials:Vec<(WoolFelt,GeneralizedMaxwell)>,
        shank_geometry:Option<ShankGeometry>,footprints:Option<&hammer_footprint::Specification>)->Result<Self,String> {
        Self::new_with_transverse_contact_geometry(courses,board,rate,substeps,modes_per_string,damping,
            materials,shank_geometry,footprints,None)
    }

    /// Two transverse directions on one board and one hammer per key. The
    /// optional pair contains complete bare-board lateral bridge rows and
    /// explicit lateral/vertical damper ratios in [0,10], course order.
    /// The source geometry owns direction/orthogonality; no bridge ratio or
    /// lateral drag is inferred from the vertical mode or a material name.
    /// A supplied fixed face normal may load both planes, with the original
    /// total area, trajectory and shank mass. None retains the one-plane image.
    #[allow(clippy::too_many_arguments)]
    pub fn new_with_transverse_contact_geometry(courses:Vec<Course>,board:&[BoardMode],rate:u32,substeps:usize,
        modes_per_string:usize,damping:bool,materials:Vec<(WoolFelt,GeneralizedMaxwell)>,
        shank_geometry:Option<ShankGeometry>,footprints:Option<&hammer_footprint::Specification>,
        secondary:Option<(&[Vec<f64>],&[f64])>)->Result<Self,String> {
        Self::new_with_string_damping(courses,board,rate,substeps,modes_per_string,damping,
            materials,shank_geometry,footprints,secondary,false)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new_with_string_damping(courses:Vec<Course>,board:&[BoardMode],rate:u32,substeps:usize,
        modes_per_string:usize,damping:bool,materials:Vec<(WoolFelt,GeneralizedMaxwell)>,
        shank_geometry:Option<ShankGeometry>,footprints:Option<&hammer_footprint::Specification>,
        secondary:Option<(&[Vec<f64>],&[f64])>,rt0425_string_damping:bool)->Result<Self,String> {
        if secondary.is_some_and(|(_,ratios)| ratios.len()!=courses.len()
            || ratios.iter().any(|r|!r.is_finite() || !(0.0..=10.0).contains(r))) {
            return Err("two-plane piano needs explicit finite lateral damper ratios for every course".into());
        }
        let transverse_damper_ratio=secondary.map(|(_,ratios)|ratios.to_vec());
        if !(8_000..=192_000).contains(&rate)||!(1..=16).contains(&substeps){return Err("invalid rate/substep budget".into());}
        if materials.len()!=courses.len() {return Err("one felt/Prony card is required for every course".into());}
        let mut laws=Vec::with_capacity(materials.len());
        let mut spectra=Vec::with_capacity(materials.len());
        for (law,prony) in materials {
            if [law.f_ref,law.eps_ref,law.p,law.q,law.crush_fraction,law.eps_densify].iter().any(|x|!x.is_finite()) {
                return Err("nonfinite felt material card".into());
            }
            WoolFelt::new(law.f_ref,law.eps_ref,law.p,law.q,law.crush_fraction,law.eps_densify).map_err(|e|e.to_string())?;
            spectra.push(relaxation::Spectrum::from_prony(&prony)?);laws.push(law);
        }
        let mechanics_rate=rate.checked_mul(substeps as u32).ok_or("mechanics rate overflow")?;
        let bank=match footprints {
            Some(spec)=>Bank::new_with_hammer_footprints_and_string_damping(&courses,board,mechanics_rate,
                0.45*f64::from(rate),modes_per_string,damping,spec,secondary.map(|s|s.0),rt0425_string_damping)?,
            None=>Bank::new_with_string_damping(&courses,board,mechanics_rate,0.45*f64::from(rate),
                modes_per_string,damping,secondary.map(|s|s.0),rt0425_string_damping)?,
        };
        let contact_solver=contact_solver::Prepared::new(&bank,&courses)?;
        let nc=bank.contact_strings.len();let dt=1.0/f64::from(mechanics_rate);
        let contact_areas:Vec<f64>=bank.contact_strings.iter().enumerate().map(|(i,&si)| {
            let c=&courses[bank.strings[si].course];
            (c.felt_area_m2/c.unison as f64)*bank.contact_area_fraction(i)
        }).collect();
        if contact_areas.iter().any(|a|!a.is_finite()||*a<=0.0) {
            return Err("hammer contact area is not finite positive".into());
        }
        let contact_thickness_m:Vec<f64>=bank.contact_strings.iter().enumerate().map(|(i,&si)|
            bank.contact_felt_thickness_m(i).unwrap_or(courses[bank.strings[si].course].felt_thickness_m)).collect();
        let contact_recession_m:Vec<f64>=(0..nc).map(|i|bank.contact_recession_m(i)).collect();
        let contact_hammer_projection:Vec<f64>=(0..nc).map(|i|bank.contact_hammer_projection(i)).collect();
        for (i,&si) in bank.contact_strings.iter().enumerate() {
            let thickness=contact_thickness_m[i];let recession=contact_recession_m[i];
            let maximum=thickness*laws[bank.strings[si].course].eps_densify;
            let volume=contact_areas[i]*thickness;
            if !thickness.is_finite()||thickness<=0.0||!recession.is_finite()||recession<0.0
                || !maximum.is_finite()||maximum<=0.0||!volume.is_finite()||volume<=0.0
                || !((-CATCH_DISTANCE-recession)/thickness).is_finite() {
                return Err("hammer site thickness, recession or derived felt volume/strain is unrepresentable".into());
            }
        }
        let creep=bank.contact_strings.iter().enumerate().map(|(i,&si)| {
            let ci=bank.strings[si].course;
            spectra[ci].prepare(contact_areas[i],contact_thickness_m[i],dt)
        }).collect::<Result<Vec<_>,_>>()?;
        let hammer_models=courses.iter().map(|c| match shank_geometry {
            Some(g)=>shank::Prepared::from_geometry(g,c.hammer_mass_kg,mechanics_rate),
            None=>shank::Prepared::point_mass(c.hammer_mass_kg,mechanics_rate),
        }).collect::<Result<Vec<_>,_>>()?;
        let hammers:Vec<_>=hammer_models.iter().map(|p|Hammer {
            motion:p.rest(CATCH_DISTANCE),active:false,held:false,latched:false,on_rest:true,jack:Jack::default(),
        }).collect();
        let contacts:Vec<_>=bank.contact_strings.iter().enumerate().map(|(i,&si)| Contact {
            state:laws[bank.strings[si].course].initial_state(),memory:relaxation::Memory::default(),
            overlap:-CATCH_DISTANCE*contact_hammer_projection[i]-contact_recession_m[i],force:0.0,enabled:true,
        }).collect();
        let mut contact_h=bank.contact_compliance.clone();
        for i in 0..nc {for j in 0..nc {
            let ci=bank.strings[bank.contact_strings[i]].course;
            let cj=bank.strings[bank.contact_strings[j]].course;
            if ci==cj {contact_h[i*nc+j]+=contact_hammer_projection[i]*contact_hammer_projection[j]*hammer_models[ci].compliance();}
        }}
        Ok(Self {saved_q:bank.q.clone(),saved_v:bank.v.clone(),saved_hammers:hammers.clone(),
            saved_contacts:contacts.clone(),hammer_next:hammers.clone(),hammer_free:vec![0.0;courses.len()],
            jack_force:vec![0.0;courses.len()],rest_force:vec![0.0;courses.len()],
            source_rate_n_s_m_p:vec![0.0;nc],
            bank,courses,laws,hammers,contacts,hammer_models,creep,contact_areas,contact_thickness_m,contact_recession_m,contact_hammer_projection,contact_solver,spatial_dampers:None,felt_dampers:None,transverse_damper_ratio,radiation:None,cavity:None,output_rate:rate,substeps,sustain:0.0,
            sostenuto:false,una_corda:false,last_damped_midi:88,damper_drag_ns_m:0.4,
            accounting:Accounting::default(),contact_h,force:vec![0.0;nc],gap:vec![0.0;nc],
            active:Vec::with_capacity(nc)})
    }

    pub fn sample_rate(&self)->u32{self.output_rate}
    /// Admit the published per-string R_H only with its conservative K_H law.
    /// A finite footprint distributes each string's coefficient over its sites.
    pub fn configure_source_hammer_dissipation(&mut self, per_course:&[f64])->Result<(),String>{
        if self.bank.contact_strings.iter().enumerate().any(|(i,&si)|
            self.contact_thickness_m[i]!=self.courses[self.bank.strings[si].course].felt_thickness_m) {
            return Err("published R_H is a penetration-based source coefficient and requires the original uniform felt thickness; varying profile thickness needs explicit local rate data".into());
        }
        if per_course.len()!=self.courses.len()
            || per_course.iter().any(|r|!r.is_finite()||*r<=0.0)
            || self.accounting.input_work_j!=0.0
            || self.hammers.iter().any(|h|h.active||h.held)
            || self.laws.iter().any(|l|l.crush_fraction!=0.0||l.q!=l.p)
            || self.creep.iter().any(|c|c.compliance()!=0.0)
            || self.source_rate_n_s_m_p.iter().any(|r|*r!=0.0) {
            return Err("source hammer dissipation requires unplayed conservative K_H cards and no Prony memory".into());
        }
        for (i,&si) in self.bank.contact_strings.iter().enumerate(){
            let ci=self.bank.strings[si].course;let c=self.courses[ci];
            self.source_rate_n_s_m_p[i]=per_course[ci]
                *self.contact_areas[i]*c.unison as f64/c.felt_area_m2;
        }
        Ok(())
    }
    /// Replace physical wood loss with a complete viscous operator in the
    /// original mass-normalized board coordinates. The bank owns its loaded
    /// projection and dissipative flow. Preparation changes no motion or felt
    /// history, and cannot replace a running instrument's material law.
    pub fn configure_bare_board_damping(&mut self,c:&[f64])->Result<(),String>{
        if self.accounting.input_work_j!=0.0 || self.hammers.iter().any(|h|h.active||h.held)
            || self.bank.q.iter().chain(&self.bank.v).any(|x|*x!=0.0) {
            return Err("bare-board damping must be prepared before piano excitation".into());
        }
        self.bank.configure_bare_board_damping(c).map(|_|())
    }
    /// Attach before any excitation. Rows must already be in this bank's
    /// complete mass-loaded basis. No state-reset/replacement while playing.
    pub fn configure_radiation(&mut self,model:&radiation::Model)->Result<(),String>{
        self.require_cold_radiation()?;
        let prepared=radiation::Prepared::new(model,self.bank.rate,self.bank.board_count)?;
        self.radiation=Some(prepared);Ok(())
    }
    /// Retain every mechanical coordinate while attaching a smaller passive
    /// acoustic model through orthonormal rows in this exact loaded basis.
    pub fn configure_projected_radiation(&mut self,model:&radiation::Model,
        basis:&radiation::PortBasis)->Result<(),String>{
        self.require_cold_radiation()?;
        if basis.board_ports()!=self.bank.board_count {
            return Err("radiation basis does not cover the complete loaded board".into());
        }
        let prepared=radiation::Prepared::new_projected(model,self.bank.rate,basis)?;
        self.radiation=Some(prepared);Ok(())
    }
    fn require_cold_radiation(&self)->Result<(),String>{
        if self.radiation.is_some() || self.accounting.input_work_j!=0.
            || self.bank.q.iter().chain(&self.bank.v).any(|v|*v!=0.)
            || self.hammers.iter().any(|h|h.active||h.held) {
            return Err("radiation must be prepared once, before piano excitation".into());
        }
        Ok(())
    }
    pub fn radiation_energy_j(&self)->f64 {
        self.radiation.as_ref().map_or(0.,radiation::Prepared::energy)
    }
    pub fn has_radiation(&self)->bool {self.radiation.is_some()}
    /// Attach a geometry-derived cavity in the complete loaded board basis.
    /// Uniform compression and standing-wave storage remain in the shared
    /// mechanical clock; this is not a pressure output filter. The physical
    /// card must be admitted before any excitation or acoustic state exists.
    pub fn configure_cavity(&mut self,model:&CavityCoupling)->Result<(),String>{
        if self.cavity.is_some() || self.accounting.input_work_j!=0.0
            || self.bank.q.iter().chain(&self.bank.v).any(|v|*v!=0.0)
            || self.hammers.iter().any(|h|h.active||h.held)
            || model.structural_modes()!=self.bank.board_count {
            return Err("cavity must be prepared once in the loaded board basis, before piano excitation".into());
        }
        let prepared=model.prepare_exchange(self.bank.rate,fs_phs::PortExchangeBudget {
            max_left:super::linear::MAX_BOARD_MODES,max_right:8,
            max_setup_terms:64*1024*1024,maximum_dt_coupling:0.125,
        }).map_err(|e|e.to_string())?;
        self.cavity=Some(prepared);Ok(())
    }
    pub fn cavity_energy_j(&self)->f64 {
        self.cavity.as_ref().map_or(0.0,PreparedCavityExchange::energy)
    }
    pub fn has_cavity(&self)->bool {self.cavity.is_some()}
    /// Number of independent hammer/felt sites, not number of strings or voices.
    pub fn hammer_contact_count(&self)->usize{self.contacts.len()}
    /// Cold preparation in the existing loaded basis. Publish only on complete
    /// admission; configuring a viscous law neither stores energy nor resets
    /// ongoing string, board, hammer or felt history. This is not a hot control.
    pub fn configure_dampers(&mut self,spec:&dampers::Specification)->Result<(),String>{
        if self.felt_dampers.is_some() {
            return Err("a felt damper owner is already prepared; its history cannot be replaced by drag".into());
        }
        let prepared=dampers::Prepared::new_with_transverse_drag(spec,&self.courses,&self.bank,
            self.transverse_damper_ratio.as_deref())?;
        self.spatial_dampers=Some(prepared);Ok(())
    }
    pub fn configure_damper_spec(&mut self,spec:&DamperSpecification)->Result<(),String>{
        match spec {
            DamperSpecification::Viscous(spec)=>self.configure_dampers(spec),
            DamperSpecification::Felt(spec)=>self.configure_felt_dampers(spec),
        }
    }
    /// Attach supplied unloaded finite-gap pads once, before excitation. The
    /// original viscous images and this contact image cannot be stacked.
    pub fn configure_felt_dampers(&mut self,spec:&felt_dampers::Specification)->Result<(),String>{
        if self.felt_dampers.is_some() || self.spatial_dampers.is_some()
            || self.accounting.input_work_j!=0.0
            || self.hammers.iter().any(|h|h.active||h.held||h.latched)
            || self.bank.q.iter().chain(&self.bank.v).any(|x|*x!=0.0) {
            return Err("felt dampers must be prepared once, before piano excitation or another damper image".into());
        }
        let prepared=felt_dampers::Prepared::new(spec,&self.courses,&self.bank)?;
        self.bank.prepare_external_force();
        self.felt_dampers=Some(prepared);
        Ok(())
    }
    /// The bank and damper images an external contact-free stepper needs (render-gpu-piano), or None
    /// when this instrument uses something it does not model (felt dampers, point-drag dampers,
    /// exterior radiation, cavity, string stretching, hammer footprints). Images use the mechanics rate.
    #[allow(dead_code)] // used by apps/instrument-lab/render-gpu-piano
    pub fn gpu_images(&mut self)->Option<(super::linear::BankImage,Option<dampers::DamperImage>)>{
        if self.felt_dampers.is_some()||self.radiation.is_some()||self.cavity.is_some()
            ||(self.spatial_dampers.is_none()&&self.damper_drag_ns_m!=0.0) {return None;}
        let bank=self.bank.gpu_image()?;
        Some((bank,self.damper_image()))
    }

    /// The spatial dampers' superposed pass for the present pedal (`gpu_images`), None without them.
    #[allow(dead_code)] // used by apps/instrument-lab/render-gpu-piano
    pub fn damper_image(&mut self)->Option<dampers::DamperImage>{
        let dt=1.0/f64::from(self.bank.rate);
        let sustain=self.sustain;
        self.spatial_dampers.as_mut().map(|d|d.gpu_image(sustain,0.5*dt))
    }

    /// Mechanics steps the hammers can take with no contact possible, at most `max`: every active
    /// hammer, flying free, stays more than `clearance_m` below each enabled contact site wherever its
    /// string is within `margin` times `Bank::contact_amplitude_bound`. A planner for an external
    /// stepper: it simulates copies and changes nothing. The exact guard is `advance_hammers_external`.
    /// (`&mut` only for the hammer models' trial scratch, which every `advance` restores.)
    #[allow(dead_code)] // used by apps/instrument-lab/render-gpu-piano
    pub fn contact_free_steps(&mut self,max:usize,clearance_m:f64,margin:f64)->usize{
        if !self.hammers.iter().any(|h|h.active) {return max;}
        let dt=1.0/f64::from(self.bank.rate);
        let bounds:Vec<f64>=(0..self.contacts.len()).map(|c|margin*self.bank.contact_amplitude_bound(c)).collect();
        let mut hammers=self.hammers.clone();
        for step in 0..max {
            for (i,h) in hammers.iter_mut().enumerate() {
                if !h.active {continue;}
                let p=&mut self.hammer_models[i];
                let y=p.position(&h.motion);
                let mut jack=0.0;
                if y>=-LET_OFF_DISTANCE||h.jack.elapsed_s>=h.jack.duration_s {h.jack.peak_n=0.0;}
                if h.jack.peak_n>0.0 {
                    let phase=std::f64::consts::PI*(h.jack.elapsed_s+0.5*dt).min(h.jack.duration_s)/h.jack.duration_s;
                    jack=h.jack.peak_n*fs_math::det::sin(phase).powi(2);
                    h.jack.elapsed_s+=dt;
                }
                let Ok((free,_))=p.advance(&h.motion,0.0,jack) else {return step};
                let mut rest=0.0;
                let mut position=p.position(&free);
                if h.on_rest {
                    if position< -CATCH_DISTANCE {rest=(-CATCH_DISTANCE-position)/p.compliance();position=-CATCH_DISTANCE;}
                    else {h.on_rest=false;}
                }
                for c in 0..self.contacts.len() {
                    if self.bank.strings[self.bank.contact_strings[c]].course!=i || !self.contacts[c].enabled {continue;}
                    let gap=self.contact_hammer_projection[c]*position+bounds[c]-self.contact_recession_m[c];
                    if gap> -clearance_m {return step;}
                }
                let Ok((motion,_))=p.advance(&h.motion,rest,jack) else {return step};
                h.motion=motion;
            }
        }
        max
    }

    /// The controls of the spatial dampers: per course whether a held key or a sostenuto latch lifts
    /// its dampers, and the sustain pedal (an external stepper rebuilds its damper image on change).
    #[allow(dead_code)] // used by apps/instrument-lab/render-gpu-piano
    pub fn damper_controls(&self)->(Vec<bool>,f64){
        (self.hammers.iter().map(|h|h.held||h.latched).collect(),self.sustain)
    }

    /// Number of mechanics steps in one complete output frame.
    #[allow(dead_code)] // used by apps/instrument-lab/render-gpu-piano
    pub fn mechanics_substeps(&self)->usize {self.substeps}

    #[allow(dead_code)] // used by apps/instrument-lab/render-gpu-piano
    pub fn checkpoint_external_hammers(&self)->ExternalHammerCheckpoint {
        ExternalHammerCheckpoint {hammers:self.hammers.clone(),contacts:self.contacts.clone(),accounting:self.accounting}
    }

    #[allow(dead_code)] // used by apps/instrument-lab/render-gpu-piano
    pub fn restore_external_hammers(&mut self,saved:&ExternalHammerCheckpoint) {
        self.hammers.copy_from_slice(&saved.hammers);
        self.contacts.clone_from_slice(&saved.contacts);
        self.accounting=saved.accounting;
    }

    /// Replay exactly one output frame against mechanics-rate contact positions.
    /// Any refused substep restores the entire frame, including jack time, felt
    /// history and all work/loss entries, so the CPU can retry that frame once.
    #[allow(dead_code)] // used by apps/instrument-lab/render-gpu-piano
    pub fn advance_hammers_external_frame(&mut self,positions:&[f64],clearance_m:f64)->Result<Option<[f64;5]>,Error>{
        let nc=self.contacts.len();
        if positions.len()!=self.substeps*nc {return Err(Error::InvalidControl);}
        if self.substeps==1 {
            return self.advance_hammers_external(positions,clearance_m);
        }
        self.saved_hammers.copy_from_slice(&self.hammers);
        self.saved_contacts.clone_from_slice(&self.contacts);
        let saved=self.accounting;
        let mut energy=[0.0;5];
        for step in 0..self.substeps {
            match self.advance_hammers_external(&positions[step*nc..(step+1)*nc],clearance_m) {
                Ok(Some(part))=>{
                    for (total,value) in energy.iter_mut().zip(part) {*total+=value;}
                }
                refused=>{
                    self.hammers.copy_from_slice(&self.saved_hammers);
                    self.contacts.clone_from_slice(&self.saved_contacts);
                    self.accounting=saved;
                    return refused;
                }
            }
        }
        Ok(Some(energy))
    }

    /// Replay a whole contact-free stretch of `steps` mechanics steps (a multiple of `substeps`).
    /// Inactive hammers whose contacts stay separated for the entire stretch advance their zero-force
    /// Kelvin creep memory analytically once at the end of `taken` steps instead of per step; active
    /// hammers and any contact that starts compressed or approaches separation step frame-by-frame
    /// with full frame-atomic rollback.
    #[allow(dead_code)] // used by apps/instrument-lab/render-gpu-piano
    pub fn advance_hammers_external_stretch(
        &mut self,
        positions: &[f64],
        steps: usize,
        clearance_m: f64,
    ) -> Result<(usize, [f64; 5]), Error> {
        let nc = self.contacts.len();
        if steps == 0 {
            return Ok((0, [0.0; 5]));
        }
        if !steps.is_multiple_of(self.substeps) || positions.len() != steps * nc {
            return Err(Error::InvalidControl);
        }
        let dt = 1.0 / f64::from(self.bank.rate);
        let zero_mem = [0.0; relaxation::MAX_TERMS];
        let mut fast_inactive = vec![false; nc];
        let mut rest_limit = vec![0.0; nc];
        let mut slow_contacts = Vec::new();
        for i in 0..nc {
            let ci = self.bank.strings[self.bank.contact_strings[i]].course;
            if !self.hammers[ci].active && self.contacts[i].overlap <= 0.0 {
                let y = self.hammer_models[ci].position(&self.hammers[ci].motion);
                let lim = self.contact_hammer_projection[i] * y - self.contact_recession_m[i];
                let mut always_clear = true;
                for s in 0..steps {
                    if !((lim - positions[s * nc + i]) <= 0.0) {
                        always_clear = false;
                        break;
                    }
                }
                if always_clear {
                    fast_inactive[i] = true;
                    rest_limit[i] = lim;
                    continue;
                }
            }
            slow_contacts.push(i);
        }
        let any_active_start = self.hammers.iter().any(|h| h.active);
        let mut energy = [0.0; 5];
        let mut taken = steps;
        self.force.fill(0.0);
        if any_active_start || !slow_contacts.is_empty() {
            for frame_start in (0..steps).step_by(self.substeps) {
                let saved_acc = self.accounting;
                if self.substeps > 1 {
                    self.saved_hammers.copy_from_slice(&self.hammers);
                    self.saved_contacts.clone_from_slice(&self.contacts);
                }
                let mut frame_energy = [0.0; 5];
                let mut accepted = true;
                for s in frame_start..frame_start + self.substeps {
                    let pos = &positions[s * nc..(s + 1) * nc];
                    let any_active = self.hammers.iter().any(|h| h.active);
                    let mut shank_loss = 0.0;
                    let mut jack_work = 0.0;
                    if any_active {
                        self.hammer_next.copy_from_slice(&self.hammers);
                        self.jack_force.fill(0.0);
                        self.rest_force.fill(0.0);
                        for i in 0..self.hammer_next.len() {
                            let h = &mut self.hammer_next[i];
                            let p = &mut self.hammer_models[i];
                            let y = p.position(&h.motion);
                            self.hammer_free[i] = y;
                            if !h.active {
                                continue;
                            }
                            if y >= -LET_OFF_DISTANCE || h.jack.elapsed_s >= h.jack.duration_s {
                                h.jack.peak_n = 0.0;
                            }
                            if h.jack.peak_n > 0.0 {
                                let phase = std::f64::consts::PI
                                    * (h.jack.elapsed_s + 0.5 * dt).min(h.jack.duration_s)
                                    / h.jack.duration_s;
                                self.jack_force[i] =
                                    h.jack.peak_n * fs_math::det::sin(phase).powi(2);
                                h.jack.elapsed_s += dt;
                            }
                            let (free, _) = p
                                .advance(&h.motion, 0.0, self.jack_force[i])
                                .map_err(Error::Contact)?;
                            self.hammer_free[i] = p.position(&free);
                            if h.on_rest {
                                if self.hammer_free[i] < -CATCH_DISTANCE {
                                    self.rest_force[i] =
                                        (-CATCH_DISTANCE - self.hammer_free[i]) / p.compliance();
                                    self.hammer_free[i] = -CATCH_DISTANCE;
                                } else {
                                    h.on_rest = false;
                                }
                            }
                        }
                        for &c in &slow_contacts {
                            let ci = self.bank.strings[self.bank.contact_strings[c]].course;
                            if !self.hammer_next[ci].active || !self.contacts[c].enabled {
                                continue;
                            }
                            let gap = self.contact_hammer_projection[c] * self.hammer_free[ci]
                                - pos[c]
                                - self.contact_recession_m[c];
                            let start = self.contacts[c].overlap
                                - self.creep[c].deformation(&self.contacts[c].memory);
                            if gap > -clearance_m || start > 0.0 {
                                accepted = false;
                                break;
                            }
                        }
                        if !accepted {
                            break;
                        }
                        for (i, h) in self.hammer_next.iter_mut().enumerate() {
                            if h.active {
                                let model = &mut self.hammer_models[i];
                                let (motion, loss) = model
                                    .advance(
                                        &self.hammers[i].motion,
                                        self.rest_force[i],
                                        self.jack_force[i],
                                    )
                                    .map_err(Error::Contact)?;
                                jack_work += self.jack_force[i]
                                    * (model.jack_position(&motion)
                                        - model.jack_position(&self.hammers[i].motion));
                                shank_loss += loss;
                                h.motion = motion;
                            }
                        }
                    }
                    let hammer_src = if any_active {
                        &self.hammer_next
                    } else {
                        &self.hammers
                    };
                    let mut felt_loss = 0.0;
                    let mut relaxation_loss = 0.0;
                    for &i in &slow_contacts {
                        let ci = self.bank.strings[self.bank.contact_strings[i]].course;
                        let end = self.contact_hammer_projection[i]
                            * self.hammer_models[ci].position(&hammer_src[ci].motion)
                            - pos[i]
                            - self.contact_recession_m[i];
                        let old = &self.contacts[i];
                        let mem_zero = old.memory.0 == zero_mem;
                        if mem_zero && old.overlap <= 0.0 && end <= 0.0 {
                            self.contacts[i].overlap = end;
                            self.contacts[i].force = 0.0;
                            continue;
                        }
                        let thickness = self.contact_thickness_m[i];
                        let material = &self.creep[i];
                        let (memory, viscous) = if mem_zero {
                            (old.memory, 0.0)
                        } else {
                            material
                                .try_advance(&old.memory, 0.0)
                                .map_err(Error::Contact)?
                        };
                        relaxation_loss += viscous;
                        felt_loss += viscous;
                        if old.enabled && (old.overlap > 0.0 || end > 0.0) {
                            let start_elastic = old.overlap - material.deformation(&old.memory);
                            let end_elastic = end - material.deformation(&memory);
                            let state =
                                self.laws[ci].update_state(end_elastic / thickness, &old.state);
                            let volume = self.contact_areas[i] * thickness;
                            let delta = volume
                                * (felt::stored(&self.laws[ci], end_elastic / thickness, &state)
                                    - felt::stored(
                                        &self.laws[ci],
                                        start_elastic / thickness,
                                        &old.state,
                                    ));
                            let contact_loss = -delta;
                            if self.source_rate_n_s_m_p[i] > 0.0 {
                                relaxation_loss += contact_loss;
                            }
                            felt_loss += contact_loss;
                            self.contacts[i].state = state;
                        }
                        self.contacts[i].memory = memory;
                        self.contacts[i].overlap = end;
                        self.contacts[i].force = 0.0;
                    }
                    let mut catch_loss = 0.0;
                    if any_active {
                        self.hammers.copy_from_slice(&self.hammer_next);
                        for i in 0..self.hammers.len() {
                            let h = self.hammers[i];
                            if !h.active {
                                continue;
                            }
                            let model = &self.hammer_models[i];
                            let landed = model.position(&h.motion) < -CATCH_DISTANCE - 1e-10
                                && model.velocity(&h.motion) < 0.0;
                            if landed || (h.on_rest && h.jack.peak_n == 0.0) {
                                let clear = (0..nc)
                                    .filter(|&c| {
                                        self.bank.strings[self.bank.contact_strings[c]].course == i
                                    })
                                    .all(|c| self.contacts[c].overlap <= 0.0);
                                if clear {
                                    let rest = model.rest(CATCH_DISTANCE);
                                    catch_loss += model.energy(&h.motion, CATCH_DISTANCE)
                                        - model.energy(&rest, CATCH_DISTANCE);
                                    self.hammers[i].motion = rest;
                                    self.hammers[i].on_rest = true;
                                    self.hammers[i].active = h.jack.peak_n > 0.0;
                                    let y = self.hammer_models[i]
                                        .position(&self.hammers[i].motion);
                                    for c in 0..nc {
                                        if self.bank.strings[self.bank.contact_strings[c]].course
                                            == i
                                        {
                                            self.contacts[c].overlap =
                                                self.contact_hammer_projection[c] * y
                                                    - pos[c]
                                                    - self.contact_recession_m[c];
                                            self.contacts[c].force = 0.0;
                                        }
                                    }
                                }
                            }
                        }
                    }
                    self.accounting.input_work_j += jack_work;
                    self.accounting.shank_loss_j += shank_loss;
                    self.accounting.felt_loss_j += felt_loss;
                    self.accounting.felt_relaxation_loss_j += relaxation_loss;
                    self.accounting.catch_loss_j += catch_loss;
                    frame_energy[0] += jack_work;
                    frame_energy[1] += shank_loss;
                    frame_energy[2] += felt_loss;
                    frame_energy[3] += relaxation_loss;
                    frame_energy[4] += catch_loss;
                }
                if !accepted {
                    if self.substeps > 1 {
                        self.hammers.copy_from_slice(&self.saved_hammers);
                        self.contacts.clone_from_slice(&self.saved_contacts);
                        self.accounting = saved_acc;
                    }
                    taken = frame_start;
                    break;
                }
                for (total, value) in energy.iter_mut().zip(frame_energy) {
                    *total += value;
                }
            }
        }
        if taken > 0 {
            let last_pos = &positions[(taken - 1) * nc..taken * nc];
            let mut fast_felt = 0.0;
            let mut fast_relax = 0.0;
            for i in 0..nc {
                if !fast_inactive[i] {
                    continue;
                }
                let old_mem = self.contacts[i].memory;
                if old_mem.0 != zero_mem {
                    let (memory, viscous) = self.creep[i]
                        .try_advance_zero_force_steps(&old_mem, taken)
                        .map_err(Error::Contact)?;
                    self.contacts[i].memory = memory;
                    fast_relax += viscous;
                    fast_felt += viscous;
                }
                self.contacts[i].overlap = rest_limit[i] - last_pos[i];
                self.contacts[i].force = 0.0;
            }
            self.accounting.felt_loss_j += fast_felt;
            self.accounting.felt_relaxation_loss_j += fast_relax;
            energy[2] += fast_felt;
            energy[3] += fast_relax;
        }
        Ok((taken, energy))
    }

    /// The hammer half of one contact-free mechanics step whose bank an external stepper advanced
    /// (render-gpu-piano): jack, free flight, rest support, zero contact force, felt memory, overlap
    /// and catch, from `positions` (each contact's string position after the step, which with zero
    /// contact force is also its predicted free position). A transcription of `mechanics_step` with
    /// every contact force zero; keep the two in step. Ok(None), changing nothing, when a contact
    /// could engage (gap above `-clearance_m`, or felt still compressed at the start): that step
    /// belongs to the CPU. Returns the step's
    /// (jack work, shank, felt, felt relaxation, catch) energies, also added to the ledger.
    #[allow(dead_code)] // used by apps/instrument-lab/render-gpu-piano
    pub fn advance_hammers_external(&mut self,positions:&[f64],clearance_m:f64)->Result<Option<[f64;5]>,Error>{
        let dt=1.0/f64::from(self.bank.rate);let nc=self.contacts.len();
        if positions.len()!=nc {return Err(Error::InvalidControl);}
        let any_active=self.hammers.iter().any(|h|h.active);
        let mut shank_loss=0.0;let mut jack_work=0.0;
        if any_active {
            // Stage hammer free-flight updates in `hammer_next` so refusal leaves `self.hammers`
            // untouched without allocating or restoring a snapshot.
            self.hammer_next.copy_from_slice(&self.hammers);
            self.jack_force.fill(0.0);self.rest_force.fill(0.0);
            for i in 0..self.hammer_next.len() {
                let h=&mut self.hammer_next[i];let p=&mut self.hammer_models[i];
                let y=p.position(&h.motion);self.hammer_free[i]=y;
                if !h.active {continue;}
                if y>=-LET_OFF_DISTANCE||h.jack.elapsed_s>=h.jack.duration_s {h.jack.peak_n=0.0;}
                if h.jack.peak_n>0.0 {
                    let phase=std::f64::consts::PI*(h.jack.elapsed_s+0.5*dt).min(h.jack.duration_s)/h.jack.duration_s;
                    self.jack_force[i]=h.jack.peak_n*fs_math::det::sin(phase).powi(2);
                    h.jack.elapsed_s+=dt;
                }
                let (free,_)=p.advance(&h.motion,0.0,self.jack_force[i]).map_err(Error::Contact)?;
                self.hammer_free[i]=p.position(&free);
                if h.on_rest {
                    if self.hammer_free[i]< -CATCH_DISTANCE {
                        self.rest_force[i]=(-CATCH_DISTANCE-self.hammer_free[i])/p.compliance();
                        self.hammer_free[i]=-CATCH_DISTANCE;
                    } else {h.on_rest=false;}
                }
            }
            // The contact solve of mechanics_step gives exactly zero force only when the felt is free at
            // both ends of the step: the hammer ends below the string, and it starts with no elastic
            // compression left (just after a contact the felt can still be compressed).
            for c in 0..nc {
                let ci=self.bank.strings[self.bank.contact_strings[c]].course;
                if !self.hammer_next[ci].active||!self.contacts[c].enabled {continue;}
                let gap=self.contact_hammer_projection[c]*self.hammer_free[ci]-positions[c]-self.contact_recession_m[c];
                let start=self.contacts[c].overlap-self.creep[c].deformation(&self.contacts[c].memory);
                if gap> -clearance_m||start>0.0 {
                    return Ok(None);
                }
            }
            for (i,h) in self.hammer_next.iter_mut().enumerate(){if h.active {
                let model=&mut self.hammer_models[i];
                let (motion,loss)=model.advance(&self.hammers[i].motion,self.rest_force[i],self.jack_force[i]).map_err(Error::Contact)?;
                jack_work+=self.jack_force[i]*(model.jack_position(&motion)-model.jack_position(&self.hammers[i].motion));
                shank_loss+=loss;h.motion=motion;
            }}
        }
        self.force.fill(0.0);
        let hammer_src=if any_active {&self.hammer_next} else {&self.hammers};
        let mut felt_loss=0.0;let mut relaxation_loss=0.0;
        let zero_mem=[0.0;relaxation::MAX_TERMS];
        for i in 0..nc {
            let ci=self.bank.strings[self.bank.contact_strings[i]].course;
            let end=self.contact_hammer_projection[i]*self.hammer_models[ci].position(&hammer_src[ci].motion)-positions[i]-self.contact_recession_m[i];
            let old=&self.contacts[i];
            let mem_zero=old.memory.0==zero_mem;
            if mem_zero && old.overlap<=0.0 && end<=0.0 {
                // Zero creep memory under zero force remains identically zero with zero viscous
                // dissipation, and non-positive strain leaves WoolFelt state and energy identically
                // zero/unchanged.
                self.contacts[i].overlap=end;
                self.contacts[i].force=0.0;
                continue;
            }
            let thickness=self.contact_thickness_m[i];
            let material=&self.creep[i];
            let (memory,viscous)=if mem_zero {
                (old.memory,0.0)
            } else {
                material.try_advance(&old.memory,0.0).map_err(Error::Contact)?
            };
            relaxation_loss+=viscous;felt_loss+=viscous;
            if old.enabled && (old.overlap>0.0 || end>0.0) {
                let start_elastic=old.overlap-material.deformation(&old.memory);
                let end_elastic=end-material.deformation(&memory);
                let state=self.laws[ci].update_state(end_elastic/thickness,&old.state);
                let volume=self.contact_areas[i]*thickness;
                let delta=volume*(felt::stored(&self.laws[ci],end_elastic/thickness,&state)
                    -felt::stored(&self.laws[ci],start_elastic/thickness,&old.state));
                let contact_loss=-delta;
                if self.source_rate_n_s_m_p[i]>0.0 {relaxation_loss+=contact_loss;}
                felt_loss+=contact_loss;
                self.contacts[i].state=state;
            }
            self.contacts[i].memory=memory;
            self.contacts[i].overlap=end;self.contacts[i].force=0.0;
        }
        let mut catch_loss=0.0;
        if any_active {
            self.hammers.copy_from_slice(&self.hammer_next);
            for i in 0..self.hammers.len(){
                let h=self.hammers[i];
                if !h.active {continue;}
                let model=&self.hammer_models[i];
                let landed=model.position(&h.motion)< -CATCH_DISTANCE-1e-10&&model.velocity(&h.motion)<0.0;
                if landed||(h.on_rest&&h.jack.peak_n==0.0) {
                    let clear=(0..nc).filter(|&c|self.bank.strings[self.bank.contact_strings[c]].course==i)
                        .all(|c|self.contacts[c].overlap<=0.0);
                    if clear {
                        let rest=model.rest(CATCH_DISTANCE);
                        catch_loss+=model.energy(&h.motion,CATCH_DISTANCE)-model.energy(&rest,CATCH_DISTANCE);
                        self.hammers[i].motion=rest;self.hammers[i].on_rest=true;
                        self.hammers[i].active=h.jack.peak_n>0.0;
                        let y=self.hammer_models[i].position(&self.hammers[i].motion);
                        for c in 0..nc {if self.bank.strings[self.bank.contact_strings[c]].course==i {
                            self.contacts[c].overlap=self.contact_hammer_projection[c]*y-positions[c]-self.contact_recession_m[c];
                            self.contacts[c].force=0.0;
                        }}
                    }
                }
            }
        }
        self.accounting.input_work_j+=jack_work;self.accounting.shank_loss_j+=shank_loss;
        self.accounting.felt_loss_j+=felt_loss;self.accounting.felt_relaxation_loss_j+=relaxation_loss;
        self.accounting.catch_loss_j+=catch_loss;
        Ok(Some([jack_work,shank_loss,felt_loss,relaxation_loss,catch_loss]))
    }

    /// Add the modal and damper losses of steps an external stepper took to the ledger.
    #[allow(dead_code)] // used by apps/instrument-lab/render-gpu-piano
    pub fn absorb_external_losses(&mut self,modal_loss:f64,damper_loss:f64){
        self.accounting.modal_loss_j+=modal_loss;self.accounting.damper_loss_j+=damper_loss;
    }

    /// The contact-free part of one mechanics step on the CPU, the oracle an external stepper is
    /// checked against: damp, predict, finish with zero contact forces, commit, damp. Hammers, contacts
    /// and the energy ledger are not touched. Returns (modal loss, damper loss) of the step.
    #[allow(dead_code)] // used by apps/instrument-lab/render-gpu-piano
    pub fn step_linear_reference(&mut self)->Result<(f64,f64),Error>{
        let dt=1.0/f64::from(self.bank.rate);
        let mut damper_loss=self.damp(0.5*dt,false)?;
        self.bank.predict();
        let zeros=vec![0.0;self.bank.contact_strings.len()];
        self.bank.finish(&zeros);
        self.bank.commit();
        damper_loss+=self.damp(0.5*dt,true)?;
        Ok((self.bank.last_modal_loss_j,damper_loss))
    }

    /// Carry the spatial dampers' flows on reduced coordinates (`--fast-dampers`; see
    /// `dampers::Prepared::apply_reduced`). False when no spatial dampers are configured.
    pub fn use_reduced_dampers(&mut self)->bool{
        match &mut self.spatial_dampers {Some(d)=>{d.use_reduced();true} None=>false}
    }
    pub fn felt_damper_resolution(&self)->Option<(usize,usize)>{
        self.felt_dampers.as_ref().map(felt_dampers::Prepared::resolution)
    }
    /// Read-only physical contact and travel observations; no extra advancement.
    pub fn felt_dampers(&self)->Option<&felt_dampers::Prepared>{self.felt_dampers.as_ref()}
    pub fn damper_energy_j(&self)->f64 {
        self.felt_dampers.as_ref().map_or(0.0,felt_dampers::Prepared::energy)
    }
    /// None is the original point image; Some counts actual retained string
    /// pads and quadrature stations, including a valid all-free specification.
    pub fn damper_resolution(&self)->Option<(usize,usize)>{
        self.spatial_dampers.as_ref().map(|d|(d.string_count(),d.cell_count()))
    }
    pub fn set_sustain(&mut self,value:f64)->Result<(),Error>{
        if !value.is_finite()||!(0.0..=1.0).contains(&value){return Err(Error::InvalidControl);}
        self.sustain=value;Ok(())
    }
    pub fn set_una_corda(&mut self,on:bool){self.una_corda=on;}
    pub fn set_sostenuto(&mut self,on:bool){
        if on&&!self.sostenuto {
            for (ci,h) in self.hammers.iter_mut().enumerate() {
                // The rod can catch dampers raised by sustain as well as keys
                // (Steinway Technical Reference, Grand Dampers, p. 8, step 1).
                // Moving felt pads must have actually completed their lift;
                // a new pedal target is not an instantaneous geometry change.
                h.latched=if let Some(dampers)=&self.felt_dampers {
                    dampers.is_fully_lifted(ci)
                } else {h.held||self.sustain==1.0};
            }
        }
        if !on {for h in &mut self.hammers {h.latched=false;}}
        self.sostenuto=on;
    }
    fn key_index(&self,midi:u8)->Result<usize,Error>{self.courses.iter().position(|c|c.midi==midi).ok_or(Error::UnknownKey)}
    fn arm(&mut self,ci:usize)->f64 {
        let mut launch:f64=-0.002;let mut member=0;let mut previous_string=None;
        for c in 0..self.contacts.len(){
            let si=self.bank.contact_strings[c];
            if self.bank.strings[si].course!=ci {continue;}
            // Una corda selects physical strings, not a fraction of one face's
            // quadrature sites. All sites on the same string move together.
            if previous_string.is_some_and(|previous|previous!=si){member+=1;}
            previous_string=Some(si);
            let count=if self.una_corda{self.courses[ci].unison.saturating_sub(1).max(1)}else{self.courses[ci].unison};
            self.contacts[c].enabled=member<count;
            if self.contacts[c].enabled {
                let x=self.bank.contact_position(c,&self.bank.q);
                let free=self.laws[ci].eps_residual(&self.contacts[c].state)*self.contact_thickness_m[c]
                    +self.creep[c].deformation(&self.contacts[c].memory);
                let mut clear=x+free-0.002;
                if self.contact_recession_m[c]!=0.0 {clear+=self.contact_recession_m[c];}
                if self.contact_hammer_projection[c]!=1.0 {
                    // Keep the 2 mm launch clearance along the existing crown
                    // trajectory, projecting only the physical contact plane.
                    clear=(x+free+self.contact_recession_m[c])/self.contact_hammer_projection[c]-0.002;
                }
                launch=launch.min(clear);
            }
        }
        launch
    }
    fn reset_overlaps(&mut self,ci:usize) {
        let y=self.hammer_models[ci].position(&self.hammers[ci].motion);
        for c in 0..self.contacts.len(){if self.bank.strings[self.bank.contact_strings[c]].course==ci {
            self.contacts[c].overlap=self.contact_hammer_projection[c]*y-self.bank.contact_position(c,&self.bank.q)-self.contact_recession_m[c];self.contacts[c].force=0.0;
        }}
    }

    /// Post-escapement SI crown velocity. No preset spectrum or gain envelope.
    pub fn note_on(&mut self,midi:u8,hammer_velocity_m_s:f64)->Result<(),Error>{
        if !hammer_velocity_m_s.is_finite()||hammer_velocity_m_s<=0.0||hammer_velocity_m_s>8.0 {
            return Err(Error::InvalidControl);
        }
        let ci=self.key_index(midi)?;
        if self.hammers[ci].active||self.hammers[ci].held{return Err(Error::NotRearmed);}
        let before=self.energy_j();let launch=self.arm(ci);
        self.hammers[ci].motion=self.hammer_models[ci].launch(launch,hammer_velocity_m_s);
        self.hammers[ci].held=true;self.hammers[ci].active=true;self.hammers[ci].on_rest=false;
        self.hammers[ci].jack=Jack::default();self.reset_overlaps(ci);
        self.accounting.input_work_j+=self.energy_j()-before;Ok(())
    }

    /// Push the published jack station with F=A*sin(pi*t/duration)^2, starting
    /// from rest. Table 3 examples: (70 N,7 ms) and (30 N,100 ms). Force ceases
    /// at the earlier of pulse end or 1.5 mm let-off, resolved to one mechanical
    /// substep. This is a force-driven action fragment, not a key-velocity alias.
    pub fn jack_on(&mut self,midi:u8,peak_n:f64,duration_s:f64)->Result<(),Error> {
        if !peak_n.is_finite()||!(0.0..=200.0).contains(&peak_n)||peak_n==0.0
            || !duration_s.is_finite()||!(0.001..=0.2).contains(&duration_s) {return Err(Error::InvalidControl);}
        let ci=self.key_index(midi)?;
        if !self.hammer_models[ci].is_flexible() {return Err(Error::Contact("jack drive needs a geometry-derived shank"));}
        if self.hammers[ci].active||self.hammers[ci].held {return Err(Error::NotRearmed);}
        let before=self.energy_j();self.arm(ci);
        self.hammers[ci].motion=self.hammer_models[ci].rest(CATCH_DISTANCE);
        self.hammers[ci].held=true;self.hammers[ci].active=true;self.hammers[ci].on_rest=true;
        self.hammers[ci].jack=Jack{peak_n,duration_s,elapsed_s:0.0};self.reset_overlaps(ci);
        self.accounting.input_work_j+=self.energy_j()-before;Ok(())
    }

    /// Depress a key without a strike: lift its existing dampers and make it
    /// eligible for sostenuto capture. This idealized control does no modeled
    /// work, does not reposition/relaunch a hammer, and preserves all contact
    /// histories and ringing motion. Repeating it is idempotent. note_off
    /// releases the hold; the normal hammer/key rearming rules still apply.
    pub fn silent_key_down(&mut self,midi:u8)->Result<(),Error>{
        let i=self.key_index(midi)?;self.hammers[i].held=true;Ok(())
    }
    pub fn note_off(&mut self,midi:u8)->Result<(),Error>{
        let i=self.key_index(midi)?;self.hammers[i].held=false;self.hammers[i].jack.peak_n=0.0;Ok(())
    }

    pub fn energy_j(&self)->f64 {
        self.energy_j_with_bank(self.bank.energy())
    }

    fn energy_j_with_bank(&self,bank_energy:f64)->f64 {
        let mut e=bank_energy+self.radiation_energy_j()+self.cavity_energy_j()+self.damper_energy_j();
        for (h,p) in self.hammers.iter().zip(&self.hammer_models) {e+=p.energy(&h.motion,CATCH_DISTANCE);}
        let zero_mem=[0.0;relaxation::MAX_TERMS];
        for (i,p) in self.contacts.iter().enumerate(){
            let mem_zero=p.memory.0==zero_mem;
            if !mem_zero {e+=self.creep[i].stored(&p.memory);}
            if p.enabled && p.overlap>0.0 {
                let ci=self.bank.strings[self.bank.contact_strings[i]].course;let thickness=self.contact_thickness_m[i];
                let elastic=p.overlap-if mem_zero {0.0} else {self.creep[i].deformation(&p.memory)};
                if elastic>0.0 {
                    e+=self.contact_areas[i]*thickness
                        *felt::stored(&self.laws[ci],elastic/thickness,&p.state);
                }
            }
        }
        e
    }

    fn damp(&mut self,dt:f64,reverse:bool)->Result<f64,Error>{
        // The finite-gap owner supplies actual contact forces in mechanics.
        // Even explicit free rows must remain free of the fallback drag image.
        if self.felt_dampers.is_some() {return Ok(0.0);}
        if let Some(dampers)=&mut self.spatial_dampers {
            let hammers=&self.hammers;
            let lifted=|ci:usize|hammers[ci].held||hammers[ci].latched;
            let applied=if dampers.is_reduced() {dampers.apply_reduced(&mut self.bank.v,dt,self.sustain,lifted)}
                else {dampers.apply(&mut self.bank.v,dt,self.sustain,lifted)};
            return applied.map_err(Error::Contact);
        }
        if !self.damper_drag_ns_m.is_finite()||self.damper_drag_ns_m<0.0{return Err(Error::InvalidControl);}
        let mut loss=0.0;
        // Shared-board rank-one flows do not commute. Reverse the second
        // damping half-step around mechanics to obtain a full palindrome,
        // retaining second order with one update per port in each half-step.
        // The spatial image above already composes a palindrome internally.
        let strings=self.bank.strings.len();
        for index in 0..strings{
            let si=if reverse{strings-1-index}else{index};
            let ci=self.bank.strings[si].course;let h=self.hammers[ci];
            if !self.bank.strings[si].duplex&&!h.held&&!h.latched&&self.courses[ci].midi<=self.last_damped_midi {
                let ratio=if self.bank.strings[si].polarization==0 {1.} else {
                    *self.transverse_damper_ratio.as_ref().and_then(|r|r.get(ci)).ok_or(Error::InvalidControl)?
                };
                let drag=self.damper_drag_ns_m*(1.0-self.sustain).powi(2)*ratio;
                if !drag.is_finite() {return Err(Error::InvalidControl);}
                loss+=self.bank.damp_string(si,drag,dt);
            }
        }
        Ok(loss)
    }

    fn mechanics_step(&mut self)->Result<(),Error>{
        let dt=1.0/f64::from(self.bank.rate);let nc=self.contacts.len();
        let before=self.energy_j();
        let mut radiation_loss=if let Some(air)=&mut self.radiation {
            air.before(&mut self.bank.v[self.bank.modes.len()..]).map_err(Error::Contact)?
        } else {0.};
        // Symmetric nesting preserves the order when both air owners are
        // selected: exterior / cavity / mechanics / cavity / exterior.
        let mut cavity_loss=if let Some(air)=&mut self.cavity {
            air.before(&mut self.bank.v[self.bank.modes.len()..])
                .map_err(|_|Error::Contact("cavity exchange failed finite/energy admission"))?
        } else {0.};
        let mut damper_loss=self.damp(0.5*dt,false)?;
        if let Some(dampers)=&mut self.felt_dampers {
            let hammers=&self.hammers;
            dampers.begin_step(self.sustain,|ci|hammers[ci].held||hammers[ci].latched)
                .map_err(Error::Contact)?;
            self.bank.set_external_force(dampers.generalized_force()).map_err(Error::Contact)?;
        }
        self.bank.begin_string_stretching_step();
        self.bank.predict();self.active.clear();
        self.jack_force.fill(0.0);self.rest_force.fill(0.0);
        for i in 0..self.hammers.len() {
            let h=&mut self.hammers[i];let p=&mut self.hammer_models[i];
            let y=p.position(&h.motion);self.hammer_free[i]=y;
            if !h.active {continue;}
            if y>=-LET_OFF_DISTANCE||h.jack.elapsed_s>=h.jack.duration_s {h.jack.peak_n=0.0;}
            if h.jack.peak_n>0.0 {
                let phase=std::f64::consts::PI*(h.jack.elapsed_s+0.5*dt).min(h.jack.duration_s)/h.jack.duration_s;
                self.jack_force[i]=h.jack.peak_n*fs_math::det::sin(phase).powi(2);
                h.jack.elapsed_s+=dt;
            }
            let (free,_)=p.advance(&h.motion,0.0,self.jack_force[i]).map_err(Error::Contact)?;
            self.hammer_free[i]=p.position(&free);
            if h.on_rest {
                if self.hammer_free[i]< -CATCH_DISTANCE {
                    // Work-conjugate unilateral support: the crown stays on
                    // the rest, so its reaction does zero work, not a clamp.
                    self.rest_force[i]=(-CATCH_DISTANCE-self.hammer_free[i])/p.compliance();
                    self.hammer_free[i]=-CATCH_DISTANCE;
                } else {h.on_rest=false;}
            }
        }
        self.solve_string_contact_step()?;
        if self.bank.next_q.iter().chain(&self.bank.next_v).any(|x|!x.is_finite()||x.abs()>1e5){return Err(Error::NonFinite);}
        self.hammer_next.copy_from_slice(&self.hammers);
        let mut shank_loss=0.0;let mut jack_work=0.0;
        for (i,h) in self.hammer_next.iter_mut().enumerate(){if h.active {
            let force=(0..nc).filter(|&c|self.bank.strings[self.bank.contact_strings[c]].course==i).map(|c|self.contact_hammer_projection[c]*self.force[c]).sum::<f64>();
            let model=&mut self.hammer_models[i];
            let (motion,loss)=model.advance(&self.hammers[i].motion,self.rest_force[i]-force,
                self.jack_force[i]).map_err(Error::Contact)?;
            jack_work+=self.jack_force[i]*(model.jack_position(&motion)-model.jack_position(&self.hammers[i].motion));
            shank_loss+=loss;h.motion=motion;
        }}
        let mut felt_loss=0.0;let mut relaxation_loss=0.0;
        for i in 0..nc {
            let ci=self.bank.strings[self.bank.contact_strings[i]].course;let thickness=self.contact_thickness_m[i];
            let end=self.contact_hammer_projection[i]*self.hammer_models[ci].position(&self.hammer_next[ci].motion)-self.bank.contact_position(i,&self.bank.next_q)-self.contact_recession_m[i];
            let material=&self.creep[i];let old=&self.contacts[i];
            let (memory,viscous)=material.try_advance(&old.memory,self.force[i]).map_err(Error::Contact)?;
            relaxation_loss+=viscous;felt_loss+=viscous;
            if old.enabled {
                let start_elastic=old.overlap-material.deformation(&old.memory);
                let end_elastic=end-material.deformation(&memory);
                if end/thickness>self.laws[ci].eps_densify+1e-10 {
                    return Err(Error::Contact("total felt densification bound exceeded"));
                }
                let state=self.laws[ci].update_state(end_elastic/thickness,&old.state);
                let volume=self.contact_areas[i]*thickness;
                let delta=volume*(felt::stored(&self.laws[ci],end_elastic/thickness,&state)
                    -felt::stored(&self.laws[ci],start_elastic/thickness,&old.state));
                let contact_loss=self.force[i]*(end_elastic-start_elastic)-delta;
                if self.source_rate_n_s_m_p[i]>0.0 {
                    if contact_loss < -1e-12 { return Err(Error::Energy{defect_j:contact_loss}); }
                    relaxation_loss+=contact_loss;
                }
                felt_loss+=contact_loss;
                self.contacts[i].state=state;
            }
            self.contacts[i].memory=memory;
            self.contacts[i].overlap=end;self.contacts[i].force=self.force[i];
        }
        let (contact_damper_loss,damper_relaxation_loss,damper_work)=if let Some(dampers)=&mut self.felt_dampers {
            dampers.accept(&self.bank.next_q).map_err(Error::Contact)?
        }else{(0.0,0.0,0.0)};
        damper_loss+=contact_damper_loss;
        self.hammers.copy_from_slice(&self.hammer_next);self.bank.commit();
        let mut catch_loss=0.0;
        for i in 0..self.hammers.len(){
            let h=self.hammers[i];let model=&self.hammer_models[i];
            let landed=model.position(&h.motion)< -CATCH_DISTANCE-1e-10&&model.velocity(&h.motion)<0.0;
            if h.active&&(landed||(h.on_rest&&h.jack.peak_n==0.0)) {
                let clear=(0..nc).filter(|&c|self.bank.strings[self.bank.contact_strings[c]].course==i)
                    .all(|c|self.contacts[c].overlap<=0.0);
                if clear {
                    let rest=model.rest(CATCH_DISTANCE);
                    catch_loss+=model.energy(&h.motion,CATCH_DISTANCE)-model.energy(&rest,CATCH_DISTANCE);
                    self.hammers[i].motion=rest;self.hammers[i].on_rest=true;
                    self.hammers[i].active=h.jack.peak_n>0.0;self.reset_overlaps(i);
                }
            }
        }
        damper_loss+=self.damp(0.5*dt,true)?;
        if let Some(air)=&mut self.cavity {
            cavity_loss+=air.after(&mut self.bank.v[self.bank.modes.len()..])
                .map_err(|_|Error::Contact("cavity exchange failed finite/energy admission"))?;
        }
        if let Some(air)=&mut self.radiation {
            radiation_loss+=air.after(&mut self.bank.v[self.bank.modes.len()..]).map_err(Error::Contact)?;
        }
        let modal_loss=self.bank.last_modal_loss_j;
        let after=self.energy_j();let balance=after-before+felt_loss+shank_loss+modal_loss+radiation_loss+cavity_loss+damper_loss+catch_loss-jack_work-damper_work;
        let tolerance=1e-9+1e-8*before.abs().max(after.abs());
        if !after.is_finite()||after>100.0{return Err(Error::NonFinite);}
        if balance.abs()>tolerance||felt_loss< -tolerance||shank_loss< -tolerance||modal_loss< -tolerance||radiation_loss< -tolerance||cavity_loss< -tolerance||damper_loss< -tolerance||catch_loss< -tolerance {
            return Err(Error::Energy{defect_j:balance});
        }
        self.accounting.input_work_j+=jack_work+damper_work;self.accounting.shank_loss_j+=shank_loss;
        self.accounting.damper_actuator_work_j+=damper_work;
        self.accounting.damper_relaxation_loss_j+=damper_relaxation_loss;
        self.accounting.felt_loss_j+=felt_loss;self.accounting.felt_relaxation_loss_j+=relaxation_loss;
        self.accounting.modal_loss_j+=modal_loss;
        self.accounting.radiation_loss_j+=radiation_loss;
        self.accounting.cavity_loss_j+=cavity_loss;
        self.accounting.damper_loss_j+=damper_loss;self.accounting.catch_loss_j+=catch_loss;
        self.accounting.max_balance_error_j=self.accounting.max_balance_error_j.max(balance.abs());
        Ok(())
    }

    /// Transactional audio sample, including jack timing and bending state.
    /// Prepared modal scratch is always restored from authoritative motion on
    /// each trial. No allocation is required to predict, accept or roll back.
    pub fn step(&mut self)->Result<f64,Error>{self.step_observed(None)}

    pub fn board_trace_len(&self)->usize {self.substeps*self.bank.board_count}

    /// Capture every substep's loaded-board end velocity, interleaved by mode.
    /// Only consume the trace on Ok: a refused step may overwrite this caller's
    /// scratch buffer, but restores all authoritative mechanical/material state.
    pub fn step_with_board_trace(&mut self,trace:&mut[f64])->Result<f64,Error>{
        if trace.len()!=self.board_trace_len(){return Err(Error::InvalidControl);}
        self.step_observed(Some(trace))
    }

    /// Transactional output frame using an external linear bank (`ContactBank`, e.g.
    /// multi-core phase emulator in `render-gpu-piano`) for the bank's damp/predict/finish/commit
    /// phases while keeping the instrument's own hammer dynamics, felt contact solve, catch,
    /// and energy-ledger gate. Only valid for configurations admitted by `gpu_images()`.
    #[allow(dead_code)] // used by apps/instrument-lab/render-gpu-piano
    pub fn step_with_board_trace_external(&mut self,trace:&mut[f64],bank:&mut dyn ContactBank)->Result<(),Error>{
        if trace.len()!=self.board_trace_len(){return Err(Error::InvalidControl);}
        if self.felt_dampers.is_some()||self.radiation.is_some()||self.cavity.is_some()
            ||(self.spatial_dampers.is_none()&&self.damper_drag_ns_m!=0.0) {
            return Err(Error::InvalidControl);
        }
        bank.checkpoint();
        self.saved_hammers.copy_from_slice(&self.hammers);
        self.saved_contacts.clone_from_slice(&self.contacts);
        let saved=self.accounting;let modal=self.bank.last_modal_loss_j;
        let r=self.bank.board_count;
        for substep in 0..self.substeps {
            if let Err(error)=self.mechanics_step_external(bank){
                bank.restore();
                self.hammers.copy_from_slice(&self.saved_hammers);
                self.contacts.clone_from_slice(&self.saved_contacts);
                self.accounting=saved;self.bank.last_modal_loss_j=modal;
                return Err(error);
            }
            bank.read_board_v(&mut trace[substep*r..(substep+1)*r]);
        }
        Ok(())
    }

    fn mechanics_step_external(&mut self,bank:&mut dyn ContactBank)->Result<(),Error>{
        let dt=1.0/f64::from(self.bank.rate);let nc=self.contacts.len();
        let before=self.energy_j_with_bank(bank.energy_j());
        let mut damper_loss=bank.damp_half(false).map_err(|_|Error::Contact("external damper half-step failed"))?;
        bank.predict(&mut self.bank.free_contact);
        self.active.clear();
        self.jack_force.fill(0.0);self.rest_force.fill(0.0);
        for i in 0..self.hammers.len() {
            let h=&mut self.hammers[i];let p=&mut self.hammer_models[i];
            let y=p.position(&h.motion);self.hammer_free[i]=y;
            if !h.active {continue;}
            if y>=-LET_OFF_DISTANCE||h.jack.elapsed_s>=h.jack.duration_s {h.jack.peak_n=0.0;}
            if h.jack.peak_n>0.0 {
                let phase=std::f64::consts::PI*(h.jack.elapsed_s+0.5*dt).min(h.jack.duration_s)/h.jack.duration_s;
                self.jack_force[i]=h.jack.peak_n*fs_math::det::sin(phase).powi(2);
                h.jack.elapsed_s+=dt;
            }
            let (free,_)=p.advance(&h.motion,0.0,self.jack_force[i]).map_err(Error::Contact)?;
            self.hammer_free[i]=p.position(&free);
            if h.on_rest {
                if self.hammer_free[i]< -CATCH_DISTANCE {
                    self.rest_force[i]=(-CATCH_DISTANCE-self.hammer_free[i])/p.compliance();
                    self.hammer_free[i]=-CATCH_DISTANCE;
                } else {h.on_rest=false;}
            }
        }
        self.solve_contacts_only()?;
        let modal_loss=bank.finish(&self.force,&mut self.bank.free_contact).map_err(|()|Error::NonFinite)?;
        self.bank.last_modal_loss_j=modal_loss;
        self.hammer_next.copy_from_slice(&self.hammers);
        let mut shank_loss=0.0;let mut jack_work=0.0;
        for (i,h) in self.hammer_next.iter_mut().enumerate(){if h.active {
            let force=(0..nc).filter(|&c|self.bank.strings[self.bank.contact_strings[c]].course==i).map(|c|self.contact_hammer_projection[c]*self.force[c]).sum::<f64>();
            let model=&mut self.hammer_models[i];
            let (motion,loss)=model.advance(&self.hammers[i].motion,self.rest_force[i]-force,
                self.jack_force[i]).map_err(Error::Contact)?;
            jack_work+=self.jack_force[i]*(model.jack_position(&motion)-model.jack_position(&self.hammers[i].motion));
            shank_loss+=loss;h.motion=motion;
        }}
        let mut felt_loss=0.0;let mut relaxation_loss=0.0;
        let zero_mem=[0.0;relaxation::MAX_TERMS];
        for i in 0..nc {
            let ci=self.bank.strings[self.bank.contact_strings[i]].course;
            let end=self.contact_hammer_projection[i]*self.hammer_models[ci].position(&self.hammer_next[ci].motion)-self.bank.free_contact[i]-self.contact_recession_m[i];
            let old=&self.contacts[i];
            let mem_zero=old.memory.0==zero_mem;
            if self.force[i]==0.0 && mem_zero && old.overlap<=0.0 && end<=0.0 {
                self.contacts[i].overlap=end;self.contacts[i].force=0.0;
                continue;
            }
            let thickness=self.contact_thickness_m[i];
            let material=&self.creep[i];
            let (memory,viscous)=if self.force[i]==0.0 && mem_zero {
                (old.memory,0.0)
            } else {
                material.try_advance(&old.memory,self.force[i]).map_err(Error::Contact)?
            };
            relaxation_loss+=viscous;felt_loss+=viscous;
            if old.enabled && (self.force[i]>0.0 || old.overlap>0.0 || end>0.0) {
                let start_elastic=old.overlap-material.deformation(&old.memory);
                let end_elastic=end-material.deformation(&memory);
                if end/thickness>self.laws[ci].eps_densify+1e-10 {
                    return Err(Error::Contact("total felt densification bound exceeded"));
                }
                let state=self.laws[ci].update_state(end_elastic/thickness,&old.state);
                let volume=self.contact_areas[i]*thickness;
                let delta=volume*(felt::stored(&self.laws[ci],end_elastic/thickness,&state)
                    -felt::stored(&self.laws[ci],start_elastic/thickness,&old.state));
                let contact_loss=self.force[i]*(end_elastic-start_elastic)-delta;
                if self.source_rate_n_s_m_p[i]>0.0 {
                    if contact_loss < -1e-12 { return Err(Error::Energy{defect_j:contact_loss}); }
                    relaxation_loss+=contact_loss;
                }
                felt_loss+=contact_loss;
                self.contacts[i].state=state;
            }
            self.contacts[i].memory=memory;
            self.contacts[i].overlap=end;self.contacts[i].force=self.force[i];
        }
        self.hammers.copy_from_slice(&self.hammer_next);bank.commit();
        let mut catch_loss=0.0;
        for i in 0..self.hammers.len(){
            let h=self.hammers[i];
            if !h.active {continue;}
            let model=&self.hammer_models[i];
            let landed=model.position(&h.motion)< -CATCH_DISTANCE-1e-10&&model.velocity(&h.motion)<0.0;
            if landed||(h.on_rest&&h.jack.peak_n==0.0) {
                let clear=(0..nc).filter(|&c|self.bank.strings[self.bank.contact_strings[c]].course==i)
                    .all(|c|self.contacts[c].overlap<=0.0);
                if clear {
                    let rest=model.rest(CATCH_DISTANCE);
                    catch_loss+=model.energy(&h.motion,CATCH_DISTANCE)-model.energy(&rest,CATCH_DISTANCE);
                    self.hammers[i].motion=rest;self.hammers[i].on_rest=true;
                    self.hammers[i].active=h.jack.peak_n>0.0;
                    let y=self.hammer_models[i].position(&self.hammers[i].motion);
                    for c in 0..nc {if self.bank.strings[self.bank.contact_strings[c]].course==i {
                        self.contacts[c].overlap=self.contact_hammer_projection[c]*y-self.bank.free_contact[c]-self.contact_recession_m[c];
                        self.contacts[c].force=0.0;
                    }}
                }
            }
        }
        damper_loss+=bank.damp_half(true).map_err(|_|Error::Contact("external damper half-step failed"))?;
        let after=self.energy_j_with_bank(bank.energy_j());
        let balance=after-before+felt_loss+shank_loss+modal_loss+damper_loss+catch_loss-jack_work;
        let tolerance=1e-9+1e-8*before.abs().max(after.abs());
        if !after.is_finite()||after>100.0{return Err(Error::NonFinite);}
        if balance.abs()>tolerance||felt_loss< -tolerance||shank_loss< -tolerance||modal_loss< -tolerance||damper_loss< -tolerance||catch_loss< -tolerance {
            return Err(Error::Energy{defect_j:balance});
        }
        self.accounting.input_work_j+=jack_work;self.accounting.shank_loss_j+=shank_loss;
        self.accounting.felt_loss_j+=felt_loss;self.accounting.felt_relaxation_loss_j+=relaxation_loss;
        self.accounting.modal_loss_j+=modal_loss;
        self.accounting.damper_loss_j+=damper_loss;self.accounting.catch_loss_j+=catch_loss;
        self.accounting.max_balance_error_j=self.accounting.max_balance_error_j.max(balance.abs());
        Ok(())
    }
    fn step_observed(&mut self,mut trace:Option<&mut[f64]>)->Result<f64,Error>{
        self.saved_q.copy_from_slice(&self.bank.q);self.saved_v.copy_from_slice(&self.bank.v);
        self.bank.checkpoint_longitudinal();
        if let Some(dampers)=&mut self.felt_dampers {dampers.checkpoint();}
        self.saved_hammers.copy_from_slice(&self.hammers);self.saved_contacts.clone_from_slice(&self.contacts);
        let saved=self.accounting;let modal=self.bank.last_modal_loss_j;
        if let Some(air)=&mut self.radiation {air.checkpoint();}
        if let Some(air)=&mut self.cavity {air.checkpoint();}
        let mut average=0.0;
        for substep in 0..self.substeps {
            if let Err(error)=self.mechanics_step(){
                self.bank.q.copy_from_slice(&self.saved_q);self.bank.v.copy_from_slice(&self.saved_v);
                self.bank.restore_longitudinal();
                if let Some(dampers)=&mut self.felt_dampers {
                    dampers.restore();
                }
                self.hammers.copy_from_slice(&self.saved_hammers);self.contacts.clone_from_slice(&self.saved_contacts);
                if let Some(air)=&mut self.radiation {air.restore();}
                if let Some(air)=&mut self.cavity {air.restore();}
                self.accounting=saved;self.bank.last_modal_loss_j=modal;
                if let Some(dampers)=&self.felt_dampers {
                    self.bank.set_external_force(dampers.generalized_force()).map_err(Error::Contact)?;
                }
                return Err(error);
            }
            if let Some(buffer)=trace.as_deref_mut(){
                let r=self.bank.board_count;
                buffer[substep*r..(substep+1)*r].copy_from_slice(&self.bank.v[self.bank.modes.len()..]);
            }
            average+=self.bank.volume_velocity();
        }
        // Diagnostic box decimation; physical pressure consumes the full trace.
        Ok(average/self.substeps as f64)
    }
}

/// Small real instrument/receiver fixture shared with the external stepper's tests.
#[cfg(test)]
pub(crate) fn external_step_test_stream(substeps:usize,score:&str,frames:u64)->super::audio::AudioStream {
    let courses=vec![super::geometry::demonstration_scale().unwrap()[48]];
    let board=super::board::demonstration();
    let surface=[super::board_geometry::SurfaceSample {position_m:[0.0;3],area_m2:0.2,
        mode_shape:board.iter().map(|b|b.volume/0.2).collect()}];
    let materials=vec![(felt::demonstration_law().unwrap(),relaxation::demonstration_prony())];
    let mut piano=Instrument::new_with_string_damping(courses.clone(),&board,48_000,substeps,8,true,
        materials,Some(ShankGeometry::published()),None,None,true).unwrap();
    piano.configure_dampers(&dampers::Specification::estimated(&courses).unwrap()).unwrap();
    piano.use_reduced_dampers();
    let performance=super::performance::Performance::read(score,&[69],frames).unwrap();
    let mut stream=super::audio::AudioStream::new(piano,performance,Some(&surface),[0.0,0.0,1.0],
        fs_bem::helmholtz::Medium::air(),1.0).unwrap();
    stream.disable_accelerator();
    stream.set_horizon(frames);
    stream
}

#[cfg(test)]
#[path = "hammer_footprint_engine_tests.rs"]
mod footprint_tests;

#[cfg(test)]
#[path = "radiation_engine_tests.rs"]
mod radiation_tests;

#[cfg(test)]
#[path = "cavity_engine_tests.rs"]
mod cavity_tests;

#[cfg(test)]
#[path = "damper_engine_tests.rs"]
mod damper_tests;

#[cfg(test)]
#[path = "felt_damper_engine_tests.rs"]
mod felt_damper_tests;

#[cfg(test)]
#[path = "silent_key_engine_tests.rs"]
mod silent_key_tests;

#[cfg(test)]
mod tests {
    use super::*;
    fn instrument()->Instrument{
        let scale=super::super::geometry::demonstration_scale().unwrap();
        Instrument::new(vec![scale[48]],&super::super::board::demonstration(),48_000,4,12,true).unwrap()
    }
    #[test]
    fn dense_board_loss_is_cold_and_closes_the_complete_strike_work(){
        let mut p=instrument();let r=p.bank.board_count;
        let mut c=vec![2.0;r*r];
        for i in 0..r {c[i*r+i]+=4.0;}
        p.configure_bare_board_damping(&c).unwrap();
        assert!(p.configure_bare_board_damping(&c).is_err());
        assert_eq!(p.energy_j(),0.0);assert_eq!(p.accounting.input_work_j,0.0);
        p.note_on(69,2.0).unwrap();
        for _ in 0..1500 {p.step().unwrap();}
        assert!(p.accounting.modal_loss_j>0.0 && p.accounting.felt_loss_j>0.0);
        let before=p.energy_j();let q=p.bank.q.clone();let v=p.bank.v.clone();
        assert!(p.configure_bare_board_damping(&c).is_err());
        assert_eq!(p.energy_j(),before);assert_eq!(p.bank.q,q);assert_eq!(p.bank.v,v);
        assert!((p.accounting.input_work_j-p.energy_j()-p.accounting.dissipated_j()).abs()<1e-7);
        let mut silent=instrument();silent.silent_key_down(69).unwrap();
        assert!(silent.configure_bare_board_damping(&c).is_err());
        silent.note_off(69).unwrap();silent.configure_bare_board_damping(&c).unwrap();
    }
    #[test]
    fn real_contact_is_passive_audible_and_replayable(){
        let mut a=instrument();let mut b=instrument();
        a.note_on(69,3.0).unwrap();b.note_on(69,3.0).unwrap();
        let mut peak:f64=0.0;
        for _ in 0..4800{let x=a.step().unwrap();let y=b.step().unwrap();assert_eq!(x.to_bits(),y.to_bits());peak=peak.max(x.abs());}
        assert!(peak>1e-10);assert!(a.accounting.felt_loss_j>0.0);
        assert!(a.accounting.felt_relaxation_loss_j>0.0);
        assert!(a.accounting.felt_loss_j>=a.accounting.felt_relaxation_loss_j);
        let balance=a.accounting.input_work_j-a.accounting.dissipated_j()-a.energy_j();
        assert!(balance.abs()<1e-7,"{balance:e}");
    }
    #[test]
    fn published_a4_rate_contact_closes_work_on_three_strings(){
        let c=super::super::steinway_scale::courses().unwrap()[48];
        assert_eq!(c.midi,69);assert_eq!(c.unison,3);
        let material=super::super::steinway_scale::hammer_material_rt0425_damped(&c).unwrap();
        let rate=super::super::steinway_scale::hammer_relaxation_rt0425(69).unwrap();
        let mut p=Instrument::new_with_contact_geometry(vec![c],
            &super::super::board::demonstration(),48_000,4,12,true,vec![material],
            Some(ShankGeometry::published()),None).unwrap();
        p.configure_source_hammer_dissipation(&[rate]).unwrap();
        assert!(p.configure_source_hammer_dissipation(&[rate]).is_err());
        for r in &p.source_rate_n_s_m_p {assert!((*r/rate-1.0).abs()<1e-12);}
        p.note_on(69,2.48).unwrap();
        let mut contact_ticks=0;
        for _ in 0..2400 {
            p.step().unwrap();
            if p.contacts.iter().any(|c|c.force>1e-5) {contact_ticks+=1;}
        }
        eprintln!("A4 source R_H contact frames {contact_ticks}");
        assert!(contact_ticks>0 && contact_ticks<2400,"contact ticks {contact_ticks}");
        assert!(p.accounting.felt_relaxation_loss_j>0.0);
        let balance=p.accounting.input_work_j-p.energy_j()-p.accounting.dissipated_j();
        assert!(balance.abs()<1e-7,"{balance:e}");
    }
    #[test]
    fn invalid_controls_and_failed_samples_preserve_state(){
        let mut p=instrument();assert!(p.note_on(69,f64::NAN).is_err());assert!(p.set_sustain(1.1).is_err());
        p.note_on(69,2.0).unwrap();
        for _ in 0..200 {p.step().unwrap();}
        let before=p.energy_j();let q=p.bank.q.clone();let memory=p.contacts[0].memory;
        p.damper_drag_ns_m=f64::NAN;assert!(p.step().is_err());assert_eq!(p.energy_j(),before);
        assert_eq!(p.bank.q,q);assert_eq!(p.contacts[0].memory,memory);
    }
    #[test]
    fn sostenuto_captures_only_keys_held_on_its_rising_edge(){
        let mut p=instrument();p.set_sostenuto(true);p.note_on(69,1.0).unwrap();
        assert!(!p.hammers[0].latched);p.set_sostenuto(false);p.set_sostenuto(true);
        assert!(p.hammers[0].latched);p.note_off(69).unwrap();assert!(p.hammers[0].latched);
        p.set_sostenuto(false);assert!(!p.hammers[0].latched);
    }
    #[test]
    fn airborne_felt_recovers_without_erasing_permanent_crush(){
        let mut p=instrument();p.note_on(69,3.0).unwrap();let mut peak:f64=0.0;
        for _ in 0..4800 {
            p.step().unwrap();peak=peak.max(p.creep[0].deformation(&p.contacts[0].memory));
        }
        assert!(peak>1e-7);
        assert!(p.creep[0].deformation(&p.contacts[0].memory)<peak*1e-4);
        assert!(p.contacts[0].state.eps_max>0.0);
    }
    #[test]
    fn empty_prony_keeps_the_rate_independent_image_available(){
        let scale=super::super::geometry::demonstration_scale().unwrap();
        let card=GeneralizedMaxwell::new(5e6,vec![]).unwrap();
        let mut p=Instrument::new_with_felt(vec![scale[48]],&super::super::board::demonstration(),
            48_000,4,12,true,felt::demonstration_law().unwrap(),&card).unwrap();
        p.note_on(69,2.0).unwrap();for _ in 0..1000 {p.step().unwrap();}
        assert!(p.accounting.felt_loss_j>0.0);assert_eq!(p.accounting.felt_relaxation_loss_j,0.0);
    }
    #[test]
    fn independent_course_materials_keep_contact_history_and_close_energy(){
        let scale=super::super::geometry::demonstration_scale().unwrap();
        let courses=vec![scale[27],scale[48]];
        let first=felt::demonstration_law().unwrap();let mut second=first.clone();second.f_ref*=2.0;
        let mut p=Instrument::new_with_course_felts(courses.clone(),&super::super::board::demonstration(),
            48_000,4,12,true,vec![(first,relaxation::demonstration_prony()),
                (second,relaxation::demonstration_prony())]).unwrap();
        assert_eq!(p.laws[1].f_ref,2.0*p.laws[0].f_ref);
        p.note_on(courses[0].midi,2.0).unwrap();p.note_on(courses[1].midi,2.0).unwrap();
        for _ in 0..2400 {p.step().unwrap();}
        for course in 0..2 {
            assert!(p.bank.contact_strings.iter().enumerate().any(|(i,&s)|
                p.bank.strings[s].course==course&&p.contacts[i].state.eps_max>0.0));
        }
        assert!((p.accounting.input_work_j-p.accounting.dissipated_j()-p.energy_j()).abs()<1e-7);
        assert!(Instrument::new_with_course_felts(courses,&super::super::board::demonstration(),
            48_000,4,12,true,vec![]).is_err());
    }
    #[test]
    fn jack_touch_drives_contact_disengages_and_preserves_energy_and_rollback() {
        let c=super::super::geometry::demonstration_scale().unwrap()[48];
        for (peak,duration) in [(70.0,0.007),(30.0,0.1)] {
            let mut p=Instrument::new_with_course_shanks(vec![c],&super::super::board::demonstration(),
                48_000,4,12,true,vec![(felt::demonstration_law().unwrap(),relaxation::demonstration_prony())],
                ShankGeometry::published()).unwrap();
            p.jack_on(69,peak,duration).unwrap();
            for _ in 0..120 {p.step().unwrap();}
            let motion=p.hammers[0].motion;let elapsed=p.hammers[0].jack.elapsed_s;let input=p.accounting.input_work_j;
            p.damper_drag_ns_m=f64::NAN;assert!(p.step().is_err());
            assert_eq!(p.hammers[0].motion,motion);assert_eq!(p.hammers[0].jack.elapsed_s,elapsed);
            assert_eq!(p.accounting.input_work_j,input);p.damper_drag_ns_m=0.4;
            for _ in 0..7200 {p.step().unwrap();}
            assert!(p.contacts.iter().any(|c|c.state.eps_max>0.0));
            assert_eq!(p.hammers[0].jack.peak_n,0.0);
            assert!(p.accounting.input_work_j>0.0);assert!(p.accounting.shank_loss_j>0.0);
            assert!((p.accounting.input_work_j-p.energy_j()-p.accounting.dissipated_j()).abs()<1e-7);
        }
        assert!(instrument().jack_on(69,70.0,0.007).is_err());
    }
    #[test]
    fn observed_step_preserves_dynamics_and_every_substep_velocity() {
        let mut a=instrument();let mut b=instrument();
        a.note_on(69,2.0).unwrap();b.note_on(69,2.0).unwrap();
        let r=a.bank.board_count;let mut trace=vec![0.0;a.board_trace_len()];
        for _ in 0..1000 {
            let volume=a.step_with_board_trace(&mut trace).unwrap();let mut average=0.0;
            for substep in 0..b.substeps {
                b.mechanics_step().unwrap();average+=b.bank.volume_velocity();
                assert_eq!(&trace[substep*r..(substep+1)*r],&b.bank.v[b.bank.modes.len()..]);
            }
            assert_eq!(volume,average/b.substeps as f64);
            assert_eq!(a.bank.q,b.bank.q);assert_eq!(a.bank.v,b.bank.v);
            assert_eq!(a.accounting.felt_loss_j,b.accounting.felt_loss_j);
        }
    }
    #[test]
    fn observed_step_rejects_bad_shape_and_keeps_mechanical_rollback() {
        let mut p=instrument();p.note_on(69,2.0).unwrap();
        let q=p.bank.q.clone();let v=p.bank.v.clone();let energy=p.energy_j();
        assert!(p.step_with_board_trace(&mut[]).is_err());
        assert_eq!(p.bank.q,q);assert_eq!(p.bank.v,v);assert_eq!(p.energy_j(),energy);
        let mut trace=vec![0.0;p.board_trace_len()];p.damper_drag_ns_m=f64::NAN;
        assert!(p.step_with_board_trace(&mut trace).is_err());
        assert_eq!(p.bank.q,q);assert_eq!(p.bank.v,v);assert_eq!(p.energy_j(),energy);
    }
}

#[cfg(test)]
#[path="polarization_engine_tests.rs"]
mod polarization_tests;

#[cfg(test)]
#[path="longitudinal_engine_tests.rs"]
mod longitudinal_tests;
