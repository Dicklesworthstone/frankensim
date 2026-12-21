//! Reduced mechanics at a wind player's contacts. The score requests
//! muscle gestures. A vent sees only clearance integrated around its lip.
//! SI throughout except in the explicitly labelled observer arrays.
//!
//! Each digit has three massive links. Synergistic grasp projects three
//! joint rotations onto a single curl coordinate. A second coordinate
//! spreads the fingers at the metacarpals. Palm bases are held fixed.
//! The thumb uses CMC, MCP and IP instead of MCP, PIP and DIP.
//! This is a constrained mechanism, not three independent torque commands.
//! See data/instruments/phrases/duduk.md for sources and assumptions.
#[cfg(feature = "direct-contact")]
pub mod bare;

use crate::{Refusal, Sample, Voice, SAMPLE_RATE};
use fs_biomech::airway::{AdultAirway, Thorax, buccal};
use fs_biomech::pinch::Pinch;
use fs_biomech::pulp::FINGERTIP;
use std::f64::consts::PI;

const STEP: usize = 12;
const DT: f64 = STEP as f64 / SAMPLE_RATE as f64;
const RAYS: usize = 12;
const N: usize = 10;
pub const OBSERVATIONS: usize = N*11 + 30;

// Compression in series. Stratum corneum, epidermis, dermis, fat pad.
// Nominal moduli from doi:10.1371/journal.pone.0269722, table 2.
// Thicknesses estimated here. A densifying foundation over rigid bone,
// with compression-rate dependent loss. No tensile adhesive force.
fn pressure(d:f64, speed:f64)->f64 {
    let compliance:f64=FINGERTIP.iter().map(|l|l.thickness_m/l.modulus_pa).sum();
    let strain=d/FINGERTIP[3].thickness_m;
    d/compliance*(1.+2.*strain*strain)*(1.+3.*speed).max(0.)
}

#[derive(Clone,Copy)]
struct Linkage {
    // Base, fixed direction, side, lengths, rest orientations and
    // angular Jacobian. X points down the instrument, Z at the fingers.
    origin:[f64;3],
    plane:[f64;2],
    side:f64,
    lengths:[f64;3],
    pose:[f64;3],
    axis:[f64;3],
    scale:f64,
    reach:f64,
    lever:f64,
    lift:f64,
    flex:f64,
    ext:f64,
    // Curvature of finger pulp and cylindrical wall evaluated at the rim.
    sectors:[[f64;3];RAYS],
    area:f64,
    width:f64,
    surface:f64,
    rise:f64,
}

#[derive(Clone,Copy,Default)]
struct Curl{
    q:f64, speed:f64, command:f64, flex:f64, ext:f64, passive:f64,
    clearance:f64, force:f64, compression:f64, coverage:f64,
    spread:f64, lateral_rate:f64, abduction:f64, reaction:f64, seated:u16,
    extension:f64,flank:f64,
}

struct Pose{
    reach:f64, depth:f64, arm:f64, inertia:f64, bias:f64,
    lateral:f64, coupling:f64, reach_rate:f64,
    joints:[[f64;4];4],
}

impl Linkage{
    fn pose_at(&self,q:f64)->Pose{
        let (mut reach,mut depth,mut arm)=(0.,0.,0.);
        let (mut vx,mut ax,mut az)=(0.,0.,0.);
        // Reflect a small amount of tendon/muscle inertia at the knuckle.
        let (mut inertia,mut bias)=(0.000016,0.);
        let (mut lateral,mut coupling)=(0.000016,0.);
        let mut joints=[[0.;4];4];
        for i in 0..3{
            let a=self.axis[i];
            let (sn,cs)=(self.pose[i]+a*q).sin_cos();
            let x=self.lengths[i]*cs;
            let z=self.lengths[i]*sn;
            let mass=[0.018,0.008,0.005][i]*self.scale.powi(3);
            let (v,w)=(vx-0.5*z*a,arm+0.5*x*a);
            inertia+=mass*(v*v+w*w+(self.lengths[i]*a).powi(2)/12.);
            // The transverse radius changes with curl. Half its inertia
            // derivative enters both rows of the Lagrange equation.
            lateral+=mass*((reach+0.5*x).powi(2)+x*x/12.);
            coupling+=mass*((reach+0.5*x)*v-x*z*a/12.);
            // 1/2 dM/dq for the velocity-squared term.
            bias+=mass*(v*(ax-0.5*x*a*a)+w*(az-0.5*z*a*a));
            vx-=z*a; arm+=x*a; ax-=x*a*a; az-=z*a*a;
            reach+=x;depth+=z;
            joints[i+1]=[reach,depth,vx,arm];
        }
        Pose{reach,depth,arm,inertia,bias,lateral,coupling,reach_rate:vx,joints}
    }

    // Pollard & Gilbert 2002, figs 8 and 9. The distal contact point
    // precedes the nail tip. Scale the index template for the other rays.
    fn new(id:usize, target:[f64;3], base_x:f64, side:f64, radius:f64, rise:f64)->Self{
        let thumb=id==0;
        let scale=[1.,1.,1.075,0.996,0.82][id];
        let lengths=if thumb {[0.033,0.029,0.017]} else {
            [0.047,0.0257,0.0154].map(|v|v*scale)
        };
        let pose=if thumb {[-0.18,0.07,0.30]}else{[-0.36,0.19,0.51]};
        let (a,b,c)=if thumb {(0.58,0.68,0.42)}else{(0.72,0.57,0.32)};
        let mut l=Self{origin:[0.;3], plane:[0.;2], side,lengths,pose,
            axis:[a,a+b,a+b+c],scale,reach:0.,lever:0.,
            // Full excursions beyond the area-saturating stroke.
            // In the film at 26.5 s the right middle finger is well
            // clear of its neighbours. Amplitudes estimated in mm.
            lift:if target[1]<0. && id==2 {0.020}else{[0.,0.007,0.011,0.006,0.004][id]},
            flex:scale*(0.0111*a+0.0079*b+0.0041*c),
            ext:scale*(0.0086*a+0.0026*b+0.0019*c),
            sectors:[[0.;3];RAYS],area:PI*radius*radius,width:0.,surface:target[2],rise};
        let home=l.pose_at(0.);
        l.reach=home.reach;
        l.lever=home.arm;
        let dx=(target[0]-base_x)/home.reach;
        assert!(dx.abs()<0.65,"grip exceeds available finger span");
        let dy=-(1.-dx*dx).sqrt()*target[1];
        l.plane=[dx,dy];
        l.origin=[base_x,-dy*l.reach,side*(target[2]+0.0076+home.depth)];
        // Clearance at angle phi = normal height + rim relief
        // + elliptical pulp sag, with tangential slip of the centre.
        for (i,sector) in l.sectors.iter_mut().enumerate(){
            let (sn,cs)=(2.*PI*i as f64/RAYS as f64).sin_cos();
            let along=radius*(cs*dx+sn*dy);
            let across=radius*(cs*dy-sn*dx);
            let relief=target[2]-(target[2].powi(2)-(radius*sn).powi(2)).sqrt();
            *sector=[l.reach+along,across,relief];
        }
        l.width=2.*PI*radius*0.002/RAYS as f64;
        l
    }

    pub fn coordinates(self)->[f64;15]{
        let [x,y,z]=self.origin;let [u,v]=self.plane;
        let [a,b,c]=self.lengths;let [i,j,k]=self.pose;
        let [r,s,t]=self.axis;
        [x,y,z,u,v,self.side,a,b,c,i,j,k,r,s,t]
    }

    // Equal-area clearance around the actual hole. Partial cover may
    // contact the rim on one side while the opposite side still vents.
    fn rim(&self, c:&mut Curl, d:f64, pose:&Pose)->f64{
        let mut open=0.;
        let mut correction=0.;
        let reach=pose.reach;
        let (sn,cs)=c.spread.sin_cos();
        let (a,b)=(0.016*self.scale,0.012*self.scale);
        for (j,[along,across,relief]) in self.sectors.into_iter().enumerate(){
            let x=along*cs+across*sn-reach;
            let y=across*cs-along*sn;
            let h=relief+0.5*(x*x/a+y*y/b)-d;
            if h<0. {
                let dh=y*(x/a-(reach+x)/b);
                // Changing curl brings the pad down AND draws it across
                // the hole. Both derivatives of the gap enter the rate
                // of compression and the transpose force map.
                let slip=x/a*pose.reach_rate;
                let closing=(pose.arm+slip)*c.speed-dh*c.lateral_rate;
                let force=self.width*pressure(-h,closing);
                correction-=slip*force;
                c.compression=c.compression.max(-h);
                c.force+=force;
                c.reaction+=dh*force;
                c.seated|=1<<j;
                c.coverage+=1./RAYS as f64;
            }else{open+=h;}
        }
        c.clearance=(open/(RAYS as f64*self.rise)).min(1.);
        correction
    }
}

#[derive(Default,Clone,Copy)]
struct Load{normal:f64, curl:f64, splay:f64, web:f64}

type Vector=[f64;3];
fn difference(a:Vector,b:Vector)->Vector{std::array::from_fn(|i|a[i]-b[i])}
fn dot(a:Vector,b:Vector)->f64{a[0]*b[0]+a[1]*b[1]+a[2]*b[2]}

#[derive(Clone,Copy)]
struct AxisPoint{
    centre:Vector, curl:Vector, splay:Vector, radius:f64,
}

impl AxisPoint{
    fn between(self,b:Self,t:f64)->Self{
        let interp=|a:Vector,b:Vector|std::array::from_fn(|i|a[i]+t*(b[i]-a[i]));
        Self{centre:interp(self.centre,b.centre),curl:interp(self.curl,b.curl),
            splay:interp(self.splay,b.splay),radius:self.radius+t*(b.radius-self.radius)}
    }
}

struct FingerAxis{
    points:[AxisPoint;4],
    lengths:Vector,
    rates:[f64;2],
}

impl FingerAxis{
    fn new(f:&Linkage,p:&Pose,c:&Curl)->Self{
        let (sn,cs)=c.spread.sin_cos();
        let [a,b]=f.plane;
        let (u,v)=(a*cs+b*sn,b*cs-a*sn);
        let points=std::array::from_fn(|i|{
            let [r,h,dr,dh]=p.joints[i];
            let [x,y,z]=f.origin;
            AxisPoint{centre:[x+u*r,y+v*r,z-h],curl:[u*dr,v*dr,-dh],splay:[v*r,-u*r,0.],
                radius:[0.0101,0.00892,0.00787,0.00713][i]*f.scale.sqrt()}
        });
        Self{points,lengths:f.lengths,rates:[c.speed,c.lateral_rate]}
    }

    fn nearest(&self,x:Vector)->AxisPoint{
        let mut nearest=self.points[0];
        let mut dist=f64::INFINITY;
        for j in 0..3{
            let a=self.points[j];
            let b=self.points[j+1];
            let line=difference(b.centre,a.centre);
            let s=(dot(line,difference(x,a.centre))/self.lengths[j].powi(2)).clamp(0.,1.);
            let p=a.between(b,s);
            let d=difference(x,p.centre);
            if dot(d,d)<dist{dist=dot(d,d);nearest=p;}
        }
        nearest
    }
}

// Integrate along the flank of each adjacent pair once. Use the same
// skin and pulp on either side, sharing overlap equally. The approximate
// transverse contact band is the chord on the reduced radius. Projection
// back through BOTH Jacobians preserves the power of the action/reaction
// pair. The proximal quarter of the first link lies in the finger web.
fn neighbours(a:&FingerAxis,b:&FingerAxis,la:&mut Load,lb:&mut Load){
    for (j,t,portion) in [(0,0.4375,0.375),(0,0.8125,0.375),(1,0.25,0.5),
                         (1,0.75,0.5),(2,0.25,0.5),(2,0.75,0.5)]{
        let x=a.points[j].between(a.points[j+1],t);
        let y=b.nearest(x.centre);
        let offset=difference(x.centre,y.centre);
        let dist2=dot(offset,offset);
        let sum=x.radius+y.radius;
        if dist2>=sum*sum||dist2==0.{continue}
        let dist=dist2.sqrt();
        let normal=offset.map(|v|v/dist);
        let projection=|p:AxisPoint|[dot(p.curl,normal),dot(p.splay,normal)];
        let ja=projection(x);
        let jb=projection(y);
        let velocity=|j:[f64;2],f:&FingerAxis|j[0]*f.rates[0]+j[1]*f.rates[1];
        let closing=velocity(jb,b)-velocity(ja,a);
        let depth=sum-dist;
        let width=2.*(2.*x.radius*y.radius*depth/sum).sqrt();
        // Mean indentation of the parabolic strip is 2/3 of its peak.
        let force=pressure(depth/3.,closing/2.)*width*portion*a.lengths[j];
        la.normal+=force;lb.normal+=force;
        la.curl+=force*ja[0];lb.curl-=force*jb[0];
        la.splay+=force*ja[1];lb.splay-=force*jb[1];
    }
}

// Positive rotation brings the thumb plate towards the body and lifts
// the pad. Moment arms, stops and pad translation share the same pivot
// as the model in the viewer. The spring holds the pad shut at rest.
#[derive(Default)]
struct Rocker{angle:f64,omega:f64,inertia:f64,torque:f64}

impl Rocker{
    const IN:f64=0.027;
    const OUT:f64=0.038;
    fn step(&mut self,thumb:f64,reaction:f64,rise:f64)->f64{
        let theta=self.angle;
        self.torque=(Self::IN*thumb+reaction*Self::OUT)*theta.cos()
            -0.0027-0.047*theta-0.00084*self.omega;
        self.omega+=DT*self.torque/self.inertia;
        self.angle+=DT*self.omega;
        let stop=(rise/Self::OUT).asin();
        if self.angle<=0.||self.angle>=stop{
            self.angle=self.angle.clamp(0.,stop);
            self.omega=0.; // inelastic padded stops
        }
        Self::OUT*self.angle.sin()/rise
    }
}

enum Touch<'a>{
    Rim,
    Lever(&'a mut Rocker),
    Rest(f64),
}

impl Curl{
    fn step(&mut self,f:&Linkage,p:&Pose,intent:f64,air:f64,touch:Touch<'_>,contact:Load){
        self.flank=contact.normal;
        let d=p.depth+0.0076-f.side*f.origin[2];
        let rate=p.arm*self.speed;
        let mut lift_force=air*f.area;
        let mut moment=contact.curl;
        self.force=0.;self.compression=0.;self.coverage=0.;self.reaction=contact.splay;self.seated=0;
        let wish=match touch{
            Touch::Rim=>{
                // The local wall radius is measured at the knuckle's
                // home offset, including the pad thickness.
                moment+=f.rim(self,d+f.surface,p);
                lift_force*=1.-self.clearance;
                // Ease high after the release. A short embellishment
                // need not extend as far as a sustained opening.
                let lift=f.lift*intent.powi(8);
                let time=if lift>self.extension{0.083}else{0.013};
                self.extension+=DT*(lift-self.extension)/time;
                0.0056-0.0136*intent-self.extension
            }
            Touch::Lever(key)=>{
                let depression=Rocker::IN*key.angle.sin();
                self.compression=(d+f.surface-depression).max(0.);
                self.force=86e-6*pressure(self.compression,rate-Rocker::IN*key.omega*key.angle.cos());
                self.coverage=if self.force>0.{1.}else{0.};
                self.clearance=key.step(self.force,lift_force,f.rise).clamp(0.,1.);
                lift_force=0.;
                // A small free distance at the closed stop.
                -0.001+0.0065*intent
            }
            Touch::Rest(travel)=>{
                self.compression=(d+f.surface).max(0.);
                self.force=92e-6*pressure(self.compression,rate);
                self.coverage=if self.force>0.{1.}else{0.};
                lift_force=0.;
                travel
            }
        };

        // Antagonistic pull-only, series-elastic flexor and extensor.
        // Equal co-contraction moments at the desired curl. Neural drive
        // has finite activation time, even on the shortest grace.
        let demand=wish/f.lever;
        let tau=if demand>self.command{0.007}else{0.009};
        self.command+=(demand-self.command)*(DT/tau);
        let excursion=self.command-self.q;
        let series=24_000.;
        self.flex=(2.35+series*f.flex*excursion).max(0.);
        self.ext=(2.35*f.flex/f.ext-series*f.ext*excursion).max(0.);
        let active=f.flex*self.flex-f.ext*self.ext;
        // Collateral and volar restraints plus the adjoining extensor web.
        let end_range=self.q-self.q.clamp(if f.side<0.{-0.12}else{-0.305},0.11);
        self.passive=-0.19*self.q-7.*end_range+contact.web;
        let stiffness=series*(f.flex*f.flex+f.ext*f.ext)+0.19;
        let drag=1.77*(p.inertia*stiffness).sqrt();
        let torque=moment+active+self.passive-p.arm*(self.force+lift_force)-drag*self.speed;
        // Opposed interossei at a 6 mm arm. On partial strokes the pulp
        // rolls to one side. Full stops need no lateral command.
        let centrifugal=p.coupling*self.lateral_rate*self.lateral_rate;
        if f.side>0. {
            let aim=0.050*4.*intent*(1.-intent);
            self.abduction+=DT*(aim-self.abduction)/0.011;
            let stiffness=2.*series*0.006f64.powi(2);
            let drive=stiffness*(self.abduction-self.spread);
            let restraint=0.14*self.spread+3.*(self.spread-self.spread.clamp(-0.09,0.09));
            let drag=1.84*(p.lateral*(stiffness+0.14)).sqrt();
            let cross=2.*p.coupling*self.speed*self.lateral_rate;
            self.lateral_rate+=DT*(drive+self.reaction-restraint-drag*self.lateral_rate-cross)/p.lateral;
            self.spread+=DT*self.lateral_rate;
        }
        self.speed+=DT*(torque-p.bias*self.speed*self.speed+centrifugal)/p.inertia;
        self.q+=DT*self.speed;
    }
}

// Recruitment of a finite population makes a held contraction fluctuate.
// Each motor unit excites a twitch t exp(-t/tau) with unit DC gain at the
// mean firing rate. Blair, Exp Neurol (1988), PMID 3338522, reports 16–90
// ms contraction times and variable interspike intervals. Population,
// spread and mean interval below are estimates, not measured on a player.
const UNITS:usize=160;
struct Recruitment {
    ticks:[u16;UNITS], count:[u32;UNITS], identity:u64, decay:f64,
    excited:f64, tension:f64,
}
impl Recruitment{
    const MEAN:u16=180; // 45 ms
    fn new(identity:u64,peak:f64)->Self{
        Self{
            ticks:std::array::from_fn(|i|1+(i*Self::MEAN as usize/UNITS) as u16),
            count:[0;UNITS], identity, decay:(-DT/peak).exp(), excited:0., tension:0.,
        }
    }
    fn contract(&mut self,effort:f64)->f64{
        let mut firing=0;
        for (unit,timer) in self.ticks.iter_mut().enumerate(){
            *timer-=1;
            if *timer==0{
                // Counter keyed by lip, motor unit and that unit's spike.
                let n=self.count[unit];
                self.count[unit]=n.wrapping_add(1);
                let k=(self.identity<<48)|(unit as u64)<<32|n as u64;
                let mut z=k.wrapping_mul(0x9e37_79b9_7f4a_7c15);
                z=(z^(z>>30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
                z=(z^(z>>27)).wrapping_mul(0x94d0_49bb_1331_11eb);
                z^=z>>31;
                *timer=Self::MEAN-76+(((z>>32)*153)>>32) as u16;
                firing+=1;
            }
        }
        // Two first-order compartments in series. Preserve the integral
        // of each twitch independent of the update interval.
        let activation=effort*firing as f64*(Self::MEAN as f64/UNITS as f64);
        let alpha=1.-self.decay;
        self.tension+=alpha*(self.excited-self.tension);
        self.excited+=alpha*(activation-self.excited);
        self.tension
    }
}

// The acoustic reed already includes the inertia and damping of tissue at
// acoustic frequencies. Resolve *slow* lip preload separately. Each lip is
// pushed against its blade by muscle, with a mobile normal mass and a soft
// contact. Insertion changes the vibrating length. No pitch feedback.
struct Mouth{
    free_gap:f64, bridle:f64,
    contact:Pinch, lever:f64, tonic:f64, roll:f64, roll_rate:f64, gap:f64, mean:f64,
    elevators:Recruitment,depressors:Recruitment,
}
impl Mouth{
    fn new(rest:f64,body:&AdultAirway)->Option<Self>{
        let lever=body.mandible_lever_m;
        Some(Self{
            contact:Pinch::new(lever,body.tongue_rest_gap_m,0.)?,lever,tonic:0.,roll:0.,roll_rate:0.,
            free_gap:rest,bridle:rest,gap:rest,mean:rest,elevators:Recruitment::new(1,0.016),
            depressors:Recruitment::new(2,0.027),
        })
    }
    fn step(&mut self,unloaded:f64,k:f64,goal:[f64;3],observed:f64,mouth_pa:f64){
        let [gap,roll,tongue]=goal;
        // Relative aperture motion is twice one blade's displacement.
        // 60% mode participation at the centre of the lip contact.
        const ARM:f64=0.60;
        self.mean+=(observed-self.mean)*(DT/0.009);
        // Same muscle effort on a stiffer blade. The score is in
        // cane-equivalent opening, referenced to the unloaded cane card.
        let target=(unloaded-gap).max(0.)*1620.*(1.+1.915*roll)/ARM;
        self.tonic+=(target-self.tonic)*(DT/0.042);
        let displacement=0.5*ARM*(unloaded-self.mean);
        // Upper lip bears the slow part of the squeeze. The mobile
        // lower lip supplies the remainder, including the vibrato.
        let upper=self.depressors.contract(self.tonic);
        let lower=self.elevators.contract((2.*target-self.tonic).max(0.));
        // Lower incisors follow the requested half closure. The tongue
        // encounters the tip at its last measured position. It must
        // cross the remaining space before it can load the moving blade.
        let angle=0.5*(unloaded-gap)/self.lever;
        let tip=0.5*(unloaded-observed);
        // Air inside the lip seal pushes both cushions out. The player
        // braces against a steady load, with a delay on attacks and lifts.
        // Use the last completed pressure interval upstream of the reed,
        // including the cheek reservoir while the tongue seals the throat.
        let brace=self.contact.brace(DT,mouth_pa);
        self.contact.advance(DT,angle,[upper+brace,lower+brace],tongue,[displacement,displacement,tip]);
        self.roll_rate+=DT*(24_000.*(roll-self.roll)-262.*self.roll_rate);
        self.roll=(self.roll+DT*self.roll_rate).clamp(0.,1.);
        let force=0.5*(self.contact.lower.force+self.contact.upper.force);
        // The bridle shifts the spring's rest position. The lips still
        // act from the same anchor and receive the same muscle command.
        // Allow 150 ms to move the regulator across its full trial
        // range. A slider jump should not strike the blades.
        crate::slew(&mut self.free_gap,self.bridle,400e-6*DT);
        self.gap=(self.free_gap-ARM*force/(k*(1.+1.915*self.roll))).max(0.);
    }
}
/// A player for two banks of four vents, an opposed upper thumb
/// and a lower thumb rest or key. The unkeyed bottom vent is a knee hole.
pub struct Player {
    pub voice: Voice,
    hand:[Linkage;N], digits:[Curl;N], key:Option<Rocker>,
    knee:[f64;2],
    lips:Mouth,
    lungs:Thorax, used:f64, ceiling:f64,
    intake:crate::intake::Intake, nasal_area:f64,
    breathing:[f64;3],
    goal:[f64;3],
    target:[f64;N],
    from:[f64;N], to:[f64;N],
    load:[f64;N], mean_gap:f64, mouth_sum:f64,
    phase:usize,
}
impl Player{
    /// Set up a fixed, supported grasp using the actual hole positions.
    /// A lever is optional. Its relative stock density scales its inertia.
    pub(super) fn new(voice:Voice,lever:Option<f64>)->Result<Self,Refusal>{
        let p=&voice.geometry;
        if p.ports!=N || p.pinched.is_none() || lever.is_some_and(|x|!(0.3..=3.).contains(&x)){
            return Err(Refusal::Pads);
        }
        let thumb=usize::from(p.holes[1].azimuth>PI/2.);
        let xs:[f64;N]=std::array::from_fn(|i|p.holes[i].x);
        let left=0.5*(xs[1-thumb]+xs[4]);
        let right=0.5*(xs[5]+xs[8]);
        let hand=std::array::from_fn(|i|{
            let lower=i>=5;
            let id=if lower{(i-4)%5}else if i==thumb{0}else{i.max(1)};
            let side=if id==0{-1.}else{1.};
            let h=p.holes[i];
            let centre=if lower{right}else{left};
            let base_x=centre+if id==0{-0.022}else{(id as f64-2.5)*0.020};
            let (x,surface)=match (i,lever){
                (9,Some(_))=>(xs[9]-Rocker::OUT-Rocker::IN,0.01835),
                (9,None)=>(right-0.012,h.bore+h.chimney),
                _=>(xs[i],h.bore+h.chimney)
            };
            let origin_x=if id==0{base_x.clamp(x-0.033,x+0.033)}else{base_x};
            Linkage::new(id,[x,if lower{-1.}else{1.},surface],origin_x,side,h.radius,h.rise)
        });
        let free=p.reed[0];
        let mut body=AdultAirway::load().ok_or(Refusal::Pressure)?;
        // The cheek reservoir's accounting begins after a full breath.
        body.chest.initial=body.chest.capacity;
        let lungs=Thorax::new(body.chest).ok_or(Refusal::Pressure)?;
        // Equivalent orifice at the buccal card's 600 Pa suction.
        let nasal_area=buccal::INSPIRATION*(1.204_f64/1200.).sqrt()/0.65;
        let mut intake=crate::intake::Intake::new();
        // A compact facial source at the inlet, for the two fixed mics.
        intake.position([p.length+crate::Setup::default().microphone_m,p.length.hypot(0.45)]);
        Ok(Self{
            voice,hand,digits:[Curl::default();N],key:lever.map(|density|Rocker{
                inertia:4.1e-6*density,..Rocker::default()
            }),knee:[0.;2],lips:Mouth::new(free,&body).ok_or(Refusal::Tongue)?,
            ceiling:lungs.limit(),lungs,used:0.,intake,nasal_area,
            goal:[free,0.,0.],breathing:[0.;3],target:[0.;N],from:[0.;N],to:[0.;N],load:[0.;N],
            mean_gap:free*STEP as f64,mouth_sum:0.,phase:0,
        })
    }

    /// Geometry for forward kinematics in the viewer. One row per digit.
    pub fn skeleton(&self)->[[f64;15];N]{self.hand.map(Linkage::coordinates)}

    /// Set the unloaded slit in metres. The trial spans ±10% of the
    /// nominal 0.30 mm. The manual adjustment moves at up to 400 µm/s.
    pub fn set_bridle(&mut self, free_gap_m: f64) -> Result<(), Refusal> {
        if !(270e-6..=330e-6).contains(&free_gap_m) {
            return Err(Refusal::Opening);
        }
        self.lips.bridle = free_gap_m;
        Ok(())
    }

    /// Bits and partial stroke describe neural targets. None of these
    /// positions or times is imposed on the air column.
    pub fn command(&mut self,mask:u32,breath:f64,gap:f64,tongue:f64,roll:f64,shade:Option<(usize,f64)>)->Result<(),Refusal>{
        if !(0.0..=1.0).contains(&roll){return Err(Refusal::Reed)}
        if let Some((i,u))=shade && (i>=N || mask&(1<<i)==0 || !(0.0..=1.0).contains(&u)){
            return Err(Refusal::Pads);
        }
        self.voice.gesture(mask,breath,gap,tongue)?;
        self.goal=[gap,roll,tongue];
        for (i,t) in self.target.iter_mut().enumerate(){*t=f64::from(mask>>i&1);}
        if let Some((i,u))=shade{self.target[i]=u;}
        Ok(())
    }

    /// Cheek preparation, posterior tongue elevation, nasal effort.
    /// Only complete tongue/velum contact isolates the inspiratory path.
    pub fn breathe(&mut self,controls:[f64;3])->Result<(),Refusal>{
        if !controls.iter().all(|c|(0.0..=1.).contains(c)){return Err(Refusal::Pressure)}
        self.breathing=controls;
        Ok(())
    }

    fn chest(&mut self,dt:f64){
        // Use the same integrated glottal flow as the cheek reservoir,
        // including nasal intake. Flow at the blades would also spend
        // air stored in the cheeks a second time during the seal.
        let [_,_,_,_,intake_ml,used_ml]=self.voice.tract.cheek_state();
        let intake=intake_ml*1e-6;
        let used=used_ml*1e-6;
        let out=(used-self.used)/dt+intake;
        self.lungs.advance(dt,out,intake,self.voice.pressure,self.nasal_area);
        self.used=used;
        self.ceiling=self.lungs.limit();
    }

    /// Recover while a live solver is asleep after its release tail.
    /// Eight seconds at quiet intake exceeds this adult's vital capacity.
    /// Advance only the slow respiratory state during that silent gap.
    pub fn rest(&mut self,seconds:f64)->Result<(),Refusal>{
        if !(0.0..=8.0).contains(&seconds) || self.voice.target!=0. || self.voice.pressure!=0. {
            return Err(Refusal::Pressure);
        }
        // The browser reports whole sample intervals. Ignore sub-sample
        // times before dividing by the elapsed interval.
        if seconds<1./SAMPLE_RATE as f64{return Ok(())}
        let steps=(seconds/DT).ceil() as usize;
        let dt=seconds/steps as f64;
        for _ in 0..steps {
            self.voice.tract.quiet_intake(dt);
            self.chest(dt);
        }
        Ok(())
    }

    fn move_player(&mut self){
        self.chest(DT);
        self.voice.tract.breathe(self.voice.pressure.min(self.ceiling),self.voice.target,self.breathing,DT);
        self.from=self.to;
        let poses:[Pose;N]=std::array::from_fn(|i|self.hand[i].pose_at(self.digits[i].q));
        let mut contacts=[Load::default();N];
        for bank in [0,5]{
            let mut last:Option<usize>=None;
            for i in bank..bank+5{
                if self.hand[i].side<0.{continue}
                if let Some(j)=last{
                    let (before,after)=contacts.split_at_mut(i);
                    let web=0.036*(self.digits[i].q-self.digits[j].q);
                    before[j].web+=web;
                    after[0].web-=web;
                    neighbours(&FingerAxis::new(&self.hand[j],&poses[j],&self.digits[j]),
                               &FingerAxis::new(&self.hand[i],&poses[i],&self.digits[i]),
                               &mut before[j],&mut after[0]);
                }
                last=Some(i);
            }
        }
        for i in 0..N{
            let touch=if i!=9{Touch::Rim}else if let Some(k)=&mut self.key{Touch::Lever(k)}else{Touch::Rest(0.002)};
            self.digits[i].step(&self.hand[i],&poses[i],self.target[i],self.load[i]/STEP as f64,touch,contacts[i]);
            self.to[i]=self.digits[i].clearance;
            self.load[i]=0.;
        }
        if self.key.is_none(){
            // The standard tuning hole has no key connecting it to a
            // thumb. Approximate the slower approach to a clothed knee
            // by one spring-supported mass normal to that hole.
            let [x,v]=self.knee;
            let goal=0.009*self.target[9]-0.001;
            let a=2500.*(goal-x)-94.*v-9000.*x.min(0.);
            self.knee[1]+=a*DT;self.knee[0]+=self.knee[1]*DT;
            self.to[9]=(self.knee[0]/self.hand[9].rise).clamp(0.,1.);
        }
        let p=&self.voice.geometry;
        let observed=self.mean_gap/STEP as f64;
        self.lips.step(p.reed[0],p.reed[4],self.goal,observed,self.mouth_sum/STEP as f64);
        self.mean_gap=0.;
        self.mouth_sum=0.;
    }

    /// Equivalent free-field volume source (m³/s) for room observers.
    /// A half-space source radiates twice the pressure of a monopole.
    /// Expansion of the chest cancels the mean inflow.
    pub fn nasal_source(&self)->f64 {2.*self.intake.acoustic_flow()}

    pub fn sample(&mut self)->Result<Sample,Refusal>{self.advance::<true>()}
    pub(super) fn advance<const EXTRA:bool>(&mut self)->Result<Sample,Refusal>{
        if self.voice.failed{return Err(Refusal::NonConvergent)}
        if self.phase==0{self.move_player()}
        let v=&mut self.voice;
        let t=(self.phase+1) as f64/STEP as f64;
        for i in 0..N{
            v.lifts[i]=self.from[i]+(self.to[i]-self.from[i])*t;
        }
        v.target_opening=self.lips.gap;
        v.target_support=self.lips.roll;
        // Apply only the reaction. The tip mass already limits approach
        // and release, so the direct gesture slew would delay it twice.
        v.tongue=self.lips.contact.load;
        v.tongue_target=v.tongue;
        // Keep the requested head across ticks. A refill can restore
        // support without a new key press or pressure controller event.
        let requested=v.target;
        v.target=requested.min(self.ceiling);
        v.pressure=v.pressure.min(self.ceiling);
        let result=v.propagate::<EXTRA>(None,|_,_,_|{});
        v.target=requested;
        let mut s=result?;
        // Advance through closure so sound in flight reaches the listener.
        // Only the exterior receivers hear the separate inspiratory path.
        let incoming=v.tract.cheek_state()[4]*1e-6;
        let [front,side]=self.intake.radiate(incoming,self.nasal_area,true);
        s.microphone+=front;
        s.broadside+=side;
        self.mean_gap+=s.reed.gap;
        self.mouth_sum+=s.mouth;
        for (i,p) in self.load.iter_mut().enumerate(){*p+=v.chimney_pressure(i);}
        self.phase=(self.phase+1)%STEP;
        Ok(s)
    }

    /// Curls (rad), maximum compression (mm), seated fraction,
    /// contact force, two tendon tensions (N), passive torque (mN m),
    /// normal velocity (m/s), followed by player and lever details.
    /// Then cheek volume (mL), discharge (mL/s), seal (0..1),
    /// posterior flow, nasal intake (mL/s) and unreplaced breath (mL).
    /// Each digit ends with two further observations, spread (rad)
    /// and the twelve actual seated sectors, bit 0 toward the foot.
    /// Ten adjacent digit loads (N), then tongue clearance and excursion
    /// (mm), jaw angle (rad), upper and lower dental support (N) and
    /// intended tongue load (N). Column 91 is the delivered force (N).
    /// Finally left and right air above residual (L), diaphragm descent
    /// from rest (mm), muscle pressure, pressure limit and request (Pa).
    pub fn observe(&self)->[f32;OBSERVATIONS]{
        let mut row=[0.;OBSERVATIONS];
        for (i,c) in self.digits.iter().enumerate(){
            row[8*i..8*i+8].copy_from_slice(&[c.q,c.compression*1e3,c.coverage,c.force,c.flex,c.ext,
                1e3*c.passive,self.hand[i].lever*c.speed].map(|x|x as f32));
        }
        let m=&self.lips;
        let c=&m.contact;
        row[80..92].copy_from_slice(&[c.lower.inward*1e3,c.lower.compression*1e3,c.lower.force,m.mean*1e6,m.roll,
            self.key.as_ref().map_or(0.,|k|k.angle),self.key.as_ref().map_or(0.,|k|k.torque*1e3),
            self.knee[0]*1e3,c.upper.inward*1e3,c.upper.compression*1e3,c.upper.force,c.load].map(|x|x as f32));
        row[92..98].copy_from_slice(&self.voice.tract.cheek_state().map(|x|x as f32));
        for (i,c) in self.digits.iter().enumerate(){
            row[98+2*i]=c.spread as f32;
            row[99+2*i]=c.seated as f32;
            row[118+i]=c.flank as f32;
        }
        row[128..134].copy_from_slice(&[c.clearance*1e3,c.tongue.x*1e3,c.jaw.x,
            c.teeth[0],c.teeth[1],self.goal[2]].map(|x|x as f32));
        let l=&self.lungs;
        row[134..].copy_from_slice(&[l.left*1e3,l.right*1e3,l.descent()*1e3,
            l.muscle,self.ceiling,self.voice.target].map(|x|x as f32));
        row
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::profile::{DUDUK_LOW, duduk_player};

    #[test]
    fn g0_duduk_rim_and_sprung_key_follow_the_hand() {
        let mut player = duduk_player(DUDUK_LOW).unwrap();
        let mut move_hand = |mask, shade| {
            player.command(mask, 0., 300e-6, 0., 0., shade).unwrap();
            let initial = *player.voice.lifts();
            for _ in 0..4800 {
                player.sample().unwrap();
            }
            let state = player.observe();
            assert!(state.iter().all(|v| v.is_finite()));
            for i in 0..9 {
                let seated = state[99 + 2*i] as u16;
                assert_eq!(seated >> RAYS, 0);
                let fraction = seated.count_ones() as f32 / RAYS as f32;
                assert!((state[8*i+2] - fraction).abs() < 1e-6);
            }
            (initial, *player.voice.lifts(), state)
        };
        let (_, closed, fingers) = move_hand(0, None);
        assert_eq!(&closed[..N], &[0.; N]);
        assert!(fingers[6*8+1] > 0. && fingers[6*8+3] > 0.);
        let (initial, partial, shaded) = move_hand(960, Some((6, 0.301)));
        assert_eq!(initial, closed);
        assert!(partial[6] > 0. && partial[6] < 1.);
        assert!(partial[9] > 0. && shaded[85] > 0. && shaded[9*8+3] > 0.);
        let (_, open, _) = move_hand(960, None);
        assert!(open[6] > partial[6]);
        let (_, back, _) = move_hand(0, None);
        assert_eq!(&back[..N], &[0.; N]);
    }

    #[test]
    fn g3_pressure_unloads_both_lips_until_the_muscles_brace() {
        let body = AdultAirway::load().unwrap();
        let mut resting = Mouth::new(300e-6, &body).unwrap();
        let mut loaded = Mouth::new(300e-6, &body).unwrap();
        let mut step = |pressure| {
            let goal = [224e-6, 0.05, 0.];
            resting.step(300e-6, 1620., goal, 200e-6, 0.);
            loaded.step(300e-6, 1620., goal, 200e-6, pressure);
            [
                resting.contact.upper.force - loaded.contact.upper.force,
                resting.contact.lower.force - loaded.contact.lower.force,
                loaded.gap - resting.gap,
            ]
        };
        for _ in 0..1200 {
            assert_eq!(step(0.), [0.; 3]);
        }
        for _ in 0..20 {
            step(1000.);
        }
        let onset = step(1000.);
        assert!(onset.iter().all(|&v| v > 0.), "{onset:?}");
        for _ in 0..1000 {
            step(1000.);
        }
        let sustained = step(1000.);
        for i in 0..3 {
            assert!(sustained[i].abs() < onset[i] * 0.001, "{sustained:?}");
        }
        for _ in 0..20 {
            step(0.);
        }
        assert!(step(0.).iter().all(|&v| v < 0.));
    }

    #[test]
    fn g3_duduk_tongue_reaches_a_moving_blade_before_loading_it() {
        let mut p = duduk_player(DUDUK_LOW).unwrap();
        p.command(896, 1800., 224e-6, 0.17, 0.051, None).unwrap();
        let mut first = None;
        let mut pressure = 0.;
        for n in 0..1440 {
            if n % STEP == 0 {
                pressure = 0.;
            }
            pressure += p.sample().unwrap().mouth;
            assert_eq!(p.mouth_sum, pressure);
            let row = p.observe();
            assert_eq!(row[133], 0.17);
            assert!(row[128] >= 0. && row[91] >= 0. && row[128] * row[91] == 0.);
            assert_eq!(row[91], p.voice.tongue as f32);
            if n == 0 {
                assert!(row[128] > 0. && row[129] > 0.);
            }
            if row[91] > 0. {
                first.get_or_insert(n);
            }
        }
        assert!(matches!(first, Some(1..)));
        assert!(pressure > 0.);
        let held = p.observe();
        assert!(held[130] > 0. && held[91] > 0.);
        // The exact same motor effort finds less resistance when the
        // surface moves away. The tip follows the load after release.
        let body = AdultAirway::load().unwrap();
        let mut a = Mouth::new(300e-6, &body).unwrap();
        let mut b = Mouth::new(300e-6, &body).unwrap();
        for _ in 0..120 {
            a.step(300e-6, 1620., p.goal, 300e-6, 0.);
            b.step(300e-6, 1620., p.goal, 100e-6, 0.);
        }
        assert!(a.contact.load > b.contact.load && b.contact.load > 0.);
        p.command(896, 1800., 224e-6, 0., 0.051, None).unwrap();
        for _ in 0..1440 {
            p.sample().unwrap();
        }
        let free = p.observe();
        assert_eq!(free[91], 0.);
        assert!(free[128] > 5. && free[129] < held[129]);
    }

    #[test]
    fn g3_duduk_short_breath_limits_pressure_then_recovers() {
        let mut p = duduk_player(DUDUK_LOW).unwrap();
        let mut chest = AdultAirway::load().unwrap().chest;
        chest.initial = 0.00025;
        p.lungs = Thorax::new(chest).unwrap();
        p.command(896, 1800., 224e-6, 0., 0.051, None).unwrap();
        let mut peak = 0_f64;
        for _ in 0..7200 {
            let s = p.sample().unwrap();
            peak = peak.max(s.breath);
            assert!(s.breath <= p.ceiling);
        }
        let short = p.observe();
        assert!(p.rest(1.).is_err());
        assert_eq!(short,p.observe());
        assert!(peak > 0. && peak < short[139] as f64);
        assert!(short[97] > 0.);
        assert!(((short[134] + short[135]) * 1000. + short[97] - 250.).abs() < 0.05);
        p.command(896, 0., 224e-6, 0., 0.051, None).unwrap();
        for _ in 0..9600 {
            p.sample().unwrap();
        }
        let rested = p.observe();
        assert!(rested[97] < short[97] && rested[136] > short[136]);
        assert!(rested[138] > short[138]);
    }

    #[test]
    fn g3_exhausted_expiration_is_not_a_rest() {
        let mut p = duduk_player(DUDUK_LOW).unwrap();
        p.command(896, 1800., 224e-6, 0., 0.051, None).unwrap();
        for _ in 0..7200 {
            p.sample().unwrap();
        }
        assert!(p.observe()[97] > 0.);
        // Repeat the end of a long expiration without spending a full
        // breath in the test. The reed is still connected to the throat.
        let mut chest = AdultAirway::load().unwrap().chest;
        chest.initial = 0.0001;
        p.lungs = Thorax::new(chest).unwrap();
        for _ in 0..8 {
            for _ in 0..STEP {
                assert_eq!(p.sample().unwrap().breath, 0.);
            }
            assert_eq!(p.observe()[96], 0., "unsolicited nasal refill");
        }
        p.command(896, 0., 224e-6, 0., 0.051, None).unwrap();
        p.sample().unwrap();
        assert!(p.observe()[96] > 0.);

        // With no residual waves, releasing the brace cannot fill the
        // cheeks from a desired pressure that the chest cannot deliver.
        let mut dry = duduk_player(DUDUK_LOW).unwrap();
        dry.lungs = Thorax::new(chest).unwrap();
        dry.command(896, 1800., 224e-6, 0., 0.051, None).unwrap();
        dry.breathe([1., 0., 0.]).unwrap();
        for _ in 0..2400 {
            assert_eq!(dry.sample().unwrap().breath, 0.);
        }
        assert_eq!(dry.observe()[92], 0.);
    }

    #[test]
    fn g3_duduk_quiet_rest_replenishes_only_air_already_spent() {
        let mut p = duduk_player(DUDUK_LOW).unwrap();
        p.command(896, 1800., 224e-6, 0., 0.051, None).unwrap();
        for _ in 0..14400 {
            p.sample().unwrap();
        }
        p.command(896, 0., 224e-6, 0., 0.051, None).unwrap();
        for _ in 0..4800 {
            if p.voice.pressure==0. {break}
            p.sample().unwrap();
        }
        assert_eq!(p.voice.pressure,0.);
        let before = p.observe();
        for invalid in [f64::NAN,-0.01,8.1] {
            assert!(p.rest(invalid).is_err());
            assert_eq!(before,p.observe());
        }
        p.rest(0.01).unwrap();
        let after = p.observe();
        // First 10 ms are on the rising limb. The sum over forty
        // constant increments is the trapezoid shifted by half a tick.
        let rate = buccal::INSPIRATION * buccal::NOSTRIL_RATE * 1e6;
        let expected = 0.01 * (before[96] + (rate * (0.01 + DT) / 2.) as f32);
        assert!((before[97]-after[97]-expected).abs() < 0.001);
        assert!(after[136] > before[136]);
        p.rest(8.).unwrap();
        let full = p.observe();
        assert_eq!(full[97],0.);
        assert!((full[134]+full[135]-5.).abs() < 1e-6);
    }

    #[test]
    fn g3_duduk_isolates_the_inhale_and_spends_stored_air() {
        let mut p = duduk_player(DUDUK_LOW).unwrap();
        p.command(896, 1800., 224e-6, 0., 0.051, None).unwrap();
        // Asking for nasal suction before the seal cannot divert the jet.
        p.breathe([1., 0., 1.]).unwrap();
        for _ in 0..19200 {
            p.sample().unwrap();
        }
        let filled = p.observe();
        assert_eq!(filled[96], 0.);
        assert_eq!(p.nasal_source(), 0.);
        assert!(filled[92] > 0. && filled[92] <= 40.8);
        p.breathe([1., 1., 1.]).unwrap();
        let mut sum = 0.;
        let mut squares = 0.;
        let mut intake = 0.;
        let mut peak = 0_f64;
        for i in 0..7200 {
            let s = p.sample().unwrap();
            let source = p.nasal_source();
            assert!(source.is_finite());
            peak = peak.max(source.abs());
            if i >= 2400 {
                sum += s.inlet;
                squares += s.inlet * s.inlet;
                if i % STEP == 0 {
                    let state = p.observe();
                    assert_eq!(state[94], 1.);
                    assert_eq!(state[95], 0.);
                    intake += state[96];
                }
            }
        }
        let refilled = p.observe();
        assert!(intake > 0. && refilled[92] < filled[92]);
        assert!(peak > 0., "no radiation during the nasal refill");
        assert!(refilled[134] + refilled[135] > filled[134] + filled[135]);
        assert!(refilled[136] > filled[136]);
        let variance = squares / 4800. - (sum / 4800.).powi(2);
        assert!(variance > 1., "reed lost the note during the seal");
    }

    #[test]
    fn g3_duduk_bridle_changes_the_spring_under_identical_breath_and_lips() {
        let mut narrow = duduk_player(DUDUK_LOW).unwrap();
        let mut wide = duduk_player(DUDUK_LOW).unwrap();
        narrow.set_bridle(270e-6).unwrap();
        wide.set_bridle(330e-6).unwrap();
        for p in [&mut narrow, &mut wide] {
            p.command(896, 1800., 224e-6, 0., 0.051, None).unwrap();
        }
        let mut acoustic_difference = 0.;
        for frame in 0..9600 {
            let a = narrow.sample().unwrap();
            let b = wide.sample().unwrap();
            if frame == 2399 {
                assert!((narrow.lips.free_gap-280e-6).abs() < 1e-7);
                assert!((wide.lips.free_gap-320e-6).abs() < 1e-7);
            }
            acoustic_difference += (a.inlet - b.inlet).powi(2);
        }
        assert_eq!(narrow.lips.free_gap, 270e-6);
        assert_eq!(wide.lips.free_gap, 330e-6);
        assert_eq!(narrow.lips.tonic, wide.lips.tonic);
        assert_eq!(narrow.lips.roll, wide.lips.roll);
        assert!(narrow.lips.gap < wide.lips.gap);
        assert!(acoustic_difference / 9600. > 1.);
    }

    #[test]
    fn g5_duduk_rejected_commands_leave_live_probes_unchanged() {
        let mut reference = duduk_player(DUDUK_LOW).unwrap();
        let mut played = duduk_player(DUDUK_LOW).unwrap();
        reference.voice.observe_outlets();
        for p in [&mut reference, &mut played] {
            p.command(896, 1800., 224e-6, 0., 0.051, None).unwrap();
        }
        played.set_bridle(300e-6).unwrap();
        for gap in [f64::NAN, f64::INFINITY, 269e-6, 331e-6] {
            assert!(played.set_bridle(gap).is_err());
        }
        assert!(played.breathe([1., f64::NAN, 0.]).is_err());
        assert!(played.command(0, 0., 300e-6, 0., 0., Some((6, 0.3))).is_err());
        let mut work = 0.;
        for _ in 0..4800 {
            let a = reference.sample().unwrap();
            let b = played.advance::<false>().unwrap();
            assert_eq!(a.microphone, b.microphone);
            assert_eq!(a.power, b.power);
            work += b.power[2];
        }
        assert!(work > 0.);
        assert_eq!(reference.observe(), played.observe());
    }
}
