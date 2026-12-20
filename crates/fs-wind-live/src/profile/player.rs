//! Reduced mechanics at a wind player's contacts. The score requests
//! muscle gestures. A vent sees only clearance integrated around its lip.
//! SI throughout except in the explicitly labelled observer arrays.
//!
//! Each digit has three massive links. Synergistic grasp projects three
//! joint rotations onto a single curl coordinate. Abduction and the palm
//! base stay fixed for the grip. The thumb uses CMC, MCP and IP instead.
//! This is a constrained mechanism, not three independent torque commands.
//! See data/instruments/phrases/duduk.md for sources and assumptions.
use crate::{Refusal, Sample, Voice, SAMPLE_RATE};
use std::f64::consts::PI;

const STEP: usize = 12;
const DT: f64 = STEP as f64 / SAMPLE_RATE as f64;
const RAYS: usize = 12;
const N: usize = 10;
pub const OBSERVATIONS: usize = N*8 + 12;

// Compression in series. Stratum corneum, epidermis, dermis, fat pad.
// Nominal moduli from doi:10.1371/journal.pone.0269722, table 2.
// Thicknesses estimated here. A densifying foundation over rigid bone,
// with compression-rate dependent loss. No tensile adhesive force.
const LAYERS: [(f64,f64);4] = [
    (0.0002,1e6),(0.00032,140e3),(0.00085,80e3),(0.0051,34e3)
];
fn pressure(d:f64, speed:f64)->f64 {
    let compliance:f64=LAYERS.iter().map(|(h,e)| h/e).sum();
    let strain=d/LAYERS[3].0;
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
    flex:f64,
    ext:f64,
    // Curvature of finger pulp and cylindrical wall evaluated at the rim.
    sectors:[[f64;2];RAYS],
    area:f64,
    width:f64,
    surface:f64,
    rise:f64,
}

#[derive(Clone,Copy,Default)]
struct Curl{
    q:f64, speed:f64, command:f64, flex:f64, ext:f64, passive:f64,
    clearance:f64, force:f64, compression:f64, coverage:f64,
}

struct Pose{
    reach:f64, depth:f64, arm:f64, inertia:f64, bias:f64,
}

impl Linkage{
    fn pose_at(&self,q:f64)->Pose{
        let (mut reach,mut depth,mut arm)=(0.,0.,0.);
        let (mut vx,mut ax,mut az)=(0.,0.,0.);
        // Reflect a small amount of tendon/muscle inertia at the knuckle.
        let (mut inertia,mut bias)=(0.000016,0.);
        for i in 0..3{
            let a=self.axis[i];
            let (sn,cs)=(self.pose[i]+a*q).sin_cos();
            let x=self.lengths[i]*cs;
            let z=self.lengths[i]*sn;
            let mass=[0.018,0.008,0.005][i]*self.scale.powi(3);
            let (v,w)=(vx-0.5*z*a,arm+0.5*x*a);
            inertia+=mass*(v*v+w*w+(self.lengths[i]*a).powi(2)/12.);
            // 1/2 dM/dq for the velocity-squared term.
            bias+=mass*(v*(ax-0.5*x*a*a)+w*(az-0.5*z*a*a));
            vx-=z*a; arm+=x*a; ax-=x*a*a; az-=z*a*a;
            reach+=x;depth+=z;
        }
        Pose{reach,depth,arm,inertia,bias}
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
            flex:scale*(0.0111*a+0.0079*b+0.0041*c),
            ext:scale*(0.0086*a+0.0026*b+0.0019*c),
            sectors:[[0.;2];RAYS],area:PI*radius*radius,width:0.,surface:target[2],rise};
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
            *sector=[along,relief+across*across/(2.*0.012*scale)];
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
    fn rim(&self, c:&mut Curl, d:f64, slip:f64, velocity:f64){
        let mut open=0.;
        for [offset,sag] in self.sectors{
            let h=sag+(offset-slip).powi(2)/(2.*0.016*self.scale)-d;
            if h<0. {
                c.compression=c.compression.max(-h);
                c.force+=self.width*pressure(-h,velocity);
                c.coverage+=1./RAYS as f64;
            }else{open+=h;}
        }
        c.clearance=(open/(RAYS as f64*self.rise)).min(1.);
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
    Rest,
}

impl Curl{
    fn step(&mut self,f:&Linkage,intent:f64,air:f64,touch:Touch<'_>,web:f64){
        let p=f.pose_at(self.q);
        let d=p.depth+0.0076-f.side*f.origin[2];
        let rate=p.arm*self.speed;
        let mut lift_force=air*f.area;
        self.force=0.;self.compression=0.;self.coverage=0.;
        let wish=match touch{
            Touch::Rim=>{
                // The local wall radius is measured at the knuckle's
                // home offset, including the pad thickness.
                f.rim(self,d+f.surface,p.reach-f.reach,rate);
                lift_force*=1.-self.clearance;
                0.0056-0.0136*intent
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
            Touch::Rest=>{
                self.compression=(d+f.surface).max(0.);
                self.force=92e-6*pressure(self.compression,rate);
                self.coverage=if self.force>0.{1.}else{0.};
                lift_force=0.;
                0.002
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
        let end_range=self.q-self.q.clamp(-0.12,0.11);
        self.passive=-0.19*self.q-7.*end_range+0.036*web;
        let stiffness=series*(f.flex*f.flex+f.ext*f.ext)+0.19;
        let drag=1.77*(p.inertia*stiffness).sqrt();
        let torque=active+self.passive-p.arm*(self.force+lift_force)-drag*self.speed;
        self.speed+=DT*(torque-p.bias*self.speed*self.speed)/p.inertia;
        self.q+=DT*self.speed;
    }
}

// The acoustic reed already includes the inertia and damping of tissue at
// acoustic frequencies. Resolve *slow* lip preload separately. Each lip is
// pushed against its blade by muscle, with a mobile normal mass and a soft
// contact. Insertion changes the vibrating length. No pitch feedback.
#[derive(Default)]
struct Lip {
    inward:f64, speed:f64, compression:f64, force:f64,
}

impl Lip {
    fn step(&mut self,muscle:f64,blade:f64,mass:f64){
        // Initial tissue modulus, 16-subject aspiration study (PMID
        // 25186433). The upper lip uses the lower lip as a proxy.
        const K:f64=33_700.*(0.018*0.005)/0.006;
        self.compression=(self.inward-blade).max(0.);
        self.force=K*self.compression;
        self.speed+=DT*(muscle-self.force-2.9*self.speed)/mass;
        self.inward+=DT*self.speed;
    }
}

#[derive(Default)]
struct Mouth{
    upper:Lip, lower:Lip, tonic:f64, roll:f64, roll_rate:f64, gap:f64, mean:f64, tongue:f64,
}
impl Mouth{
    fn step(&mut self,unloaded:f64,k:f64,goal:[f64;3],observed:f64){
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
        self.upper.step(self.tonic,displacement,0.004);
        self.lower.step((2.*target-self.tonic).max(0.),displacement,0.005);
        self.roll_rate+=DT*(24_000.*(roll-self.roll)-262.*self.roll_rate);
        self.roll=(self.roll+DT*self.roll_rate).clamp(0.,1.);
        let force=0.5*(self.lower.force+self.upper.force);
        self.gap=(unloaded-ARM*force/(k*(1.+1.915*self.roll))).max(0.);
        self.tongue+=(tongue-self.tongue)*(DT/0.004);
    }
}
/// A player for two banks of four vents, an opposed upper thumb
/// and a lower thumb rest or key. The unkeyed bottom vent is a knee hole.
pub struct Player {
    pub voice: Voice,
    hand:[Linkage;N], digits:[Curl;N], key:Option<Rocker>,
    knee:[f64;2],
    lips:Mouth,
    goal:[f64;3],
    target:[f64;N],
    from:[f64;N], to:[f64;N],
    load:[f64;N], mean_gap:f64,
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
        Ok(Self{
            voice,hand,digits:[Curl::default();N],key:lever.map(|density|Rocker{
                inertia:4.1e-6*density,..Rocker::default()
            }),knee:[0.;2],lips:Mouth{gap:free,mean:free,..Mouth::default()},
            goal:[free,0.,0.],target:[0.;N],from:[0.;N],to:[0.;N],load:[0.;N],
            mean_gap:0.,phase:0,
        })
    }

    /// Geometry for forward kinematics in the viewer. One row per digit.
    pub fn skeleton(&self)->[[f64;15];N]{self.hand.map(Linkage::coordinates)}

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

    fn move_player(&mut self){
        self.from=self.to;
        let q=self.digits.map(|c|c.q);
        for i in 0..N{
            let touch=if i!=9{Touch::Rim}else if let Some(k)=&mut self.key{Touch::Lever(k)}else{Touch::Rest};
            let member=|j:usize|self.hand[j].side>0. && (j<5)==(i<5);
            let mut web=0.;
            if member(i){
                for j in [i.saturating_sub(1),(i+1).min(N-1)]{
                    if member(j){web+=q[j]-q[i];}
                }
            }
            self.digits[i].step(&self.hand[i],self.target[i],self.load[i]/STEP as f64,touch,web);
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
        let observed=if self.mean_gap==0.{p.reed[0]}else{self.mean_gap/STEP as f64};
        self.lips.step(p.reed[0],p.reed[4],self.goal,observed);
        self.mean_gap=0.;
    }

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
        v.tongue_target=self.lips.tongue;
        let s=v.propagate::<EXTRA>(None,|_,_,_|{})?;
        self.mean_gap+=s.reed.gap;
        for (i,p) in self.load.iter_mut().enumerate(){*p+=v.chimney_pressure(i);}
        self.phase=(self.phase+1)%STEP;
        Ok(s)
    }

    /// Curls (rad), maximum compression (mm), seated fraction,
    /// contact force, two tendon tensions (N), passive torque (mN m),
    /// normal velocity (m/s), followed by player and lever details.
    pub fn observe(&self)->[f32;OBSERVATIONS]{
        let mut row=[0.;OBSERVATIONS];
        for (i,c) in self.digits.iter().enumerate(){
            row[8*i..8*i+8].copy_from_slice(&[c.q,c.compression*1e3,c.coverage,c.force,c.flex,c.ext,
                1e3*c.passive,self.hand[i].lever*c.speed].map(|x|x as f32));
        }
        let m=&self.lips;
        row[80..].copy_from_slice(&[m.lower.inward*1e3,m.lower.compression*1e3,m.lower.force,m.mean*1e6,m.roll,
            self.key.as_ref().map_or(0.,|k|k.angle),self.key.as_ref().map_or(0.,|k|k.torque*1e3),
            self.knee[0]*1e3,m.upper.inward*1e3,m.upper.compression*1e3,m.upper.force,m.tongue].map(|x|x as f32));
        row
    }
}
