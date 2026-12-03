//! Cold geometry -> BEM -> fixed-receiver filters, then observed acceleration -> Pa.
//!
//! This example is composition, not another BEM, constitutive law or integrator.
//! The fixed receiver is evaluated BEFORE vector fitting: one proper filter per
//! generalized acceleration, not an entire SH bank for a stationary microphone.
//! A moving receiver needs the existing broadband directional source instead.
//!
//! Exterior acoustics is linear, one-way and evaluated on undeformed geometry.
//! A finite-distance receiver uses the existing exterior Green representation;
//! the far-field approximation remains a separate explicit option. Radiation
//! loading, air absorption, room reflections and stand/stick radiation are NOT
//! modeled. Fit error is checked only in the declared 40..1640 Hz band. Neither
//! that check nor successful WAV export certifies a full-band physical instrument.
use super::{Error, Experiment};
use fs_bem::helmholtz::{Formulation, Medium, RadiationSolution,
    exterior_pressure_at_points_integrated as exterior_pressure_at_points,
    far_field_integrated as far_field, solve_radiation_batch};
use fs_bem::panel3d::SpherePanels;
use fs_couple::pcm_wav::decimate::Decimator;
use fs_exec::CancelGate;
use fs_math::{c64::C64, det};
use fs_plate::{ModePair, shell::head::TensionedDisk};
use fs_plate::shell::reduction::radiation::ShellRadiationSurface;
use fs_vfit::discretize::{DelayedFilter, DigitalFilter, DiscreteStateSpace, DiscreteStateSpaceRuntime, bilinear_state_space};
use fs_vfit::vf::{FitOptions, WeightPreset, vector_fit_transfer};
use std::collections::BTreeMap;

pub const OUTPUT_RATE: u32 = 48_000;
pub const SUBSTEPS: usize = 16;
pub const MECHANICAL_DT: f64 = 1.0 / (OUTPUT_RATE as f64 * SUBSTEPS as f64);
const MAX_PANELS: usize = 2048;
const MAX_INPUTS: usize = 63;
const MAX_RELATIVE_ERROR: f64 = 0.15;
const MAX_RMS_ERROR: f64 = 0.05;

/// Explicit prescribed-neck-flow source on the same closed exterior mesh.
#[path = "aperture.rs"]
pub mod aperture;
#[path="paired_radiation.rs"]
mod paired_radiation;
#[path="chamber/boundary.rs"]
mod chamber_boundary;

/// Circular mouths on the unrolled cylinder, including across facet seams.
#[path = "curved_aperture.rs"]
pub mod curved_aperture;

/// Geometry-aware close microphones and ideal directional response.
#[path = "receivers.rs"]
pub mod receivers;

/// A stationary point in the boundary's geometry frame, measured in metres.
#[derive(Debug, Clone, Copy)]
pub enum Receiver {
    /// Directional asymptotic pressure, with an explicit 1/r factor.
    FarField([f64;3]),
    /// Actual exterior pressure at the point; no extra distance gain is applied.
    FinitePoint([f64;3]),
    /// Actual triangle clearance and adaptively integrated pressure/velocity.
    NearField(receivers::Microphone),
}
impl Receiver {
    fn position(self)->[f64;3] {
        match self {Self::FarField(p)|Self::FinitePoint(p)=>p,Self::NearField(m)=>m.position_m()}
    }
    fn propagation(self,radius:f64,medium:Medium,dt:f64)->Result<(f64,f64),Error> {
        if matches!(self,Self::NearField(_)) {
            return Err("near-field propagation requires the actual admitted triangle geometry".into());
        }
        let range=self.position().iter().map(|x|x*x).sum::<f64>().sqrt();
        let delay=(range-radius)/medium.sound_speed;
        // A conservative enclosing-sphere rule excludes the body and leaves
        // an actual propagation interval for the existing >=2-sample delay.
        // It does not admit every geometrically exterior close microphone.
        if !dt.is_finite() || dt<=0.0 || !medium.sound_speed.is_finite() || medium.sound_speed<=0.0
            || !range.is_finite() || !radius.is_finite() || radius<=0.0
            || !delay.is_finite() || delay<2.0*dt
            || matches!(self,Self::FarField(_)) && range<10.0*radius {
            return Err("receiver must lie outside the enclosing sphere with at least two propagation samples; far field additionally needs ten source radii".into());
        }
        Ok((delay,match self {Self::FarField(_)=>1.0/range,Self::FinitePoint(_)=>1.0,Self::NearField(_)=>unreachable!("admitted above")}))
    }
}

/// Arbitrary closed exterior triangles, prescribed modal normal velocities and
/// explicit addresses in ImpactSystem's interleaved q/v state. No instrument
/// name enters the acoustic solve. The striker is deliberately not a source.
pub struct Boundary {
    triangles: Vec<[[f64; 3]; 3]>,
    weights: Vec<Vec<f64>>,
    state_modes: Vec<usize>,
}
impl Boundary {
    /// Mechanical coordinate addresses observed by this boundary; never output channels.
    pub(super) fn state_modes(&self) -> &[usize] { &self.state_modes }

    pub fn shell(surface: &ShellRadiationSurface, first_mode: usize) -> Result<Self, Error> {
        let count = surface.normal_velocity_weights().len();
        let end=first_mode.checked_add(count).ok_or("shell acoustic mode address overflow")?;
        if count==0 || count>MAX_INPUTS || end>64 || surface.triangles().len()>MAX_PANELS {
            return Err("shell acoustic boundary exceeds its mode/panel limits".into());
        }
        Ok(Self { triangles: surface.triangles().to_vec(), weights: surface.normal_velocity_weights().to_vec(),
            state_modes: (first_mode..end).collect() })
    }

    /// Two actual film meshes, rigid bearing-edge annuli and a rigid outer shell.
    /// Both mechanical head coordinates are positive DOWNWARD; global z is up.
    /// Thus top normal velocity is -w_dot, bottom normal velocity is +w_dot.
    /// Meshes must match at this reference seam; no remeshing/interpolation hides
    /// a different physical surface. Rim and shell motion is explicitly zero.
    pub fn drum(films: &[TensionedDisk], modes: &[Vec<ModePair>], depth: f64, outer_radius: f64) -> Result<Self, Error> {
        Self::drum_with_barrel(films,modes,depth,outer_radius,None)
    }

    /// With an elastic barrel, the bearing annuli join the actual positive
    /// skin at its clamped end rings. Only that OUTER skin radiates; its inner
    /// skin works against the separate enclosed pressure field.
    pub fn drum_with_barrel(films: &[TensionedDisk], modes: &[Vec<ModePair>], depth: f64,
        outer_radius: f64, barrel: Option<(usize,&super::barrel::Prepared)>) -> Result<Self, Error> {
        if films.len()!=2 || modes.len()!=2 || films[0].mesh.nodes!=films[1].mesh.nodes
            || films[0].mesh.tris!=films[1].mesh.tris || !depth.is_finite() || depth<=0.0
            || !outer_radius.is_finite() || outer_radius<=films[0].spec.radius_m
        { return Err("drum exterior needs two matching films, positive depth and an outer radius beyond their span".into()); }
        let mesh=&films[0].mesh; let n=mesh.nodes.len();
        let head_count=modes[0].len().checked_add(modes[1].len()).ok_or("drum mode count overflow")?;
        let count=head_count.checked_add(barrel.map_or(0,|(_,b)|b.mode_count())).ok_or("drum source count overflow")?;
        if count==0 || count>MAX_INPUTS || modes.iter().zip(films).any(|(ms,film)| ms.iter().any(|m|
            m.phi.len()!=film.model.free || m.phi.iter().any(|v| !v.is_finite()))) {
            return Err("drum radiation modes must match their film pencils and input budget".into());
        }
        let mut uses=BTreeMap::<(usize,usize),Vec<(usize,usize)>>::new();
        for tri in &mesh.tris { for a in 0..3 {
            let (i,j)=(tri[a],tri[(a+1)%3]); uses.entry((i.min(j),i.max(j))).or_default().push((i,j));
        }}
        let edges:Vec<_>=uses.values().filter(|e|e.len()==1).map(|e|e[0]).collect();
        if edges.len()<3 { return Err("drum film has no boundary loop".into()); }
        let mut rim:Vec<_>=edges.iter().flat_map(|&(a,b)|[a,b]).collect(); rim.sort_unstable(); rim.dedup();
        if let Some((first,shell))=barrel {
            if shell.radius_m!=films[0].spec.radius_m || shell.outer_radius_m!=outer_radius
                || shell.depth_m!=depth || shell.azimuths!=rim.len() || first<=head_count
                || first.checked_add(shell.mode_count()).is_none() {
                return Err("barrel radiation needs matching drum geometry and a separate structural range".into());
            }
        }
        // Long axial strips would underresolve BEM even when the films are fine.
        let requested_axial=(depth/(2.0*std::f64::consts::PI*outer_radius/rim.len() as f64)).ceil().max(1.0);
        if !requested_axial.is_finite() || requested_axial>MAX_PANELS as f64 {
            return Err("drum axial subdivision exceeds its explicit panel budget".into());
        }
        let axial=barrel.map_or(requested_axial as usize,|(_,b)|b.axial_intervals);
        let panels=mesh.tris.len().checked_mul(2).and_then(|x|edges.len().checked_mul(4+2*axial).and_then(|r|x.checked_add(r)))
            .ok_or("drum exterior panel count overflow")?;
        if panels>MAX_PANELS { return Err("drum exterior exceeds its explicit panel budget".into()); }
        let mut points:Vec<_>=mesh.nodes.iter().map(|&(x,y)|[x,y,0.5*depth])
            .chain(mesh.nodes.iter().map(|&(x,y)|[x,y,-0.5*depth])).collect();
        let mut rings=Vec::new();
        let mut shell_indices=barrel.map(|(_,b)|vec![0;b.outer_positions.len()]);
        for level in 0..=axial {
            let mut ring=BTreeMap::new();
            for (angular,&i) in rim.iter().enumerate() {
                let (x,y)=mesh.nodes[i]; let r=x.hypot(y);
                if (r-films[0].spec.radius_m).abs()>1e-10*films[0].spec.radius_m {
                    return Err("drum exterior requires one circular film boundary".into());
                }
                ring.insert(i,points.len());
                if let Some((_,shell))=barrel {
                    // The head generator uses this same angular ordering.
                    // Refuse mismatches instead of interpolating a different rim.
                    let theta=core::f64::consts::TAU*angular as f64/shell.azimuths as f64;
                    if (x/r-theta.cos()).hypot(y/r-theta.sin())>1e-10 {
                        return Err("barrel and head azimuthal seams disagree".into());
                    }
                    let source=(axial-level)*shell.azimuths+angular;
                    shell_indices.as_mut().expect("barrel index map")[source]=points.len();
                    points.push(shell.outer_positions[source]);
                } else {
                    points.push([outer_radius*x/r,outer_radius*y/r,depth*(0.5-level as f64/axial as f64)]);
                }
            }
            rings.push(ring);
        }
        let mut indices=Vec::with_capacity(panels);
        for &tri in &mesh.tris { indices.push(tri); }
        for &tri in &mesh.tris { indices.push([tri[2]+n,tri[1]+n,tri[0]+n]); }
        for &(a,b) in &edges {
            let (ta,tb)=(rings[0][&a],rings[0][&b]);
            indices.extend([[a,ta,tb],[a,tb,b]]);
            let (ba,bb)=(rings[axial][&a],rings[axial][&b]);
            indices.extend([[a+n,bb,ba],[a+n,b+n,bb]]);
            for level in 0..if barrel.is_some(){0}else{axial} {
                let (ta,tb,ba,bb)=(rings[level][&a],rings[level][&b],rings[level+1][&a],rings[level+1][&b]);
                indices.extend([[ta,ba,bb],[ta,bb,tb]]);
            }
        }
        let shell_first=indices.len();
        if let Some((_,shell))=barrel {
            let map=shell_indices.as_ref().expect("barrel index map");
            indices.extend(shell.triangles.iter().map(|t|t.map(|i|map[i])));
        }
        check_closed(&indices)?;
        let triangles:Vec<_>=indices.iter().map(|t|t.map(|i|points[i])).collect();
        let mut weights=vec![vec![0.0;panels];count]; let mut at=0;
        for head in 0..2 {
            for mode in &modes[head] {
                for (f,tri) in mesh.tris.iter().enumerate() {
                    let shape=tri.iter().map(|&i|films[head].model.dof_map[3*i].map_or(0.0,|k|mode.phi[k])/3.0).sum::<f64>();
                    weights[at][head*mesh.tris.len()+f]=if head==0 {-shape}else{shape};
                }
                at+=1;
            }
        }
        let mut state_modes:Vec<_>=(1..=head_count).collect();
        if let Some((first,shell))=barrel {
            for (target,source) in weights[head_count..].iter_mut().zip(&shell.outer_weights) {
                target[shell_first..].copy_from_slice(source);
            }
            state_modes.extend(first..first+shell.mode_count());
        }
        Ok(Self {triangles,weights,state_modes})
    }
}
fn check_closed(tris:&[[usize;3]])->Result<(),Error> {
    let mut edges=BTreeMap::<(usize,usize),Vec<(usize,usize)>>::new();
    for t in tris { for i in 0..3 {
        let (a,b)=(t[i],t[(i+1)%3]); edges.entry((a.min(b),a.max(b))).or_default().push((a,b));
    }}
    if edges.values().any(|e| e.len()!=2 || e[0]!=(e[1].1,e[1].0)) {
        return Err("drum acoustic boundary is not consistently closed".into());
    }
    Ok(())
}

/// e^{-i omega t}: acceleration=-i omega velocity, so velocity=i acceleration/omega.
fn acceleration_fields(weights:&[Vec<f64>],omega:f64)->Vec<Vec<C64>> {
    weights.iter().map(|row|row.iter().map(|v|C64::new(0.0,v/omega)).collect()).collect()
}
fn zero_filter(dt:f64)->DiscreteStateSpace {
    DiscreteStateSpace{n:0,a:vec![],b:vec![],c:vec![],d:0.0,e_leftover:0.0,t_s:dt}
}
/// Fit only even-index samples. Odd frequencies are never supplied to fs-vfit.
fn fit_observer(omega:&[f64],values:&[C64],dt:f64,order:usize)->Result<(DiscreteStateSpace,f64,f64),Error> {
    if omega.len()!=values.len() || omega.len()<5 || !dt.is_finite() || dt<=0.0
        || omega.iter().enumerate().any(|(i,w)| !w.is_finite() || *w<=0.0 || *w*dt>=std::f64::consts::PI
            || (i>0 && *w<=omega[i-1]))
        || values.iter().any(|v|!v.re.is_finite() || !v.im.is_finite()) {
        return Err("observer samples must be finite, ordered and below Nyquist".into());
    }
    let training=values.iter().step_by(2);
    let anchor=training.clone().max_by(|a,b|a.abs().total_cmp(&b.abs())).unwrap();
    let magnitude=anchor.abs();
    if magnitude==0.0 {
        if values.iter().skip(1).step_by(2).any(|v| v.re!=0.0 || v.im!=0.0) {
            return Err("observer holdout refused: zero training response with nonzero withheld response".into());
        }
        return Ok((zero_filter(dt),0.0,0.0));
    }
    if !magnitude.is_finite() {return Err("observer response scale overflow".into());}
    // Canonicalize physical polarity as well as amplitude before pole fitting.
    // Opposite surface/microphone rows must not choose a different numerical
    // transfer merely because the normalized least-squares data changed sign.
    // Restore this SIGNED scale on C and D; error denominators stay positive.
    let sign=if anchor.re.abs()>=anchor.im.abs(){anchor.re}else{anchor.im};
    let scale=magnitude.copysign(sign);
    let frequencies:Vec<_>=omega.iter().step_by(2).map(|w|2.0/dt*det::tan(w*dt/2.0)).collect();
    // Conjugate for the fit owner's s=+i omega convention. A pressure
    // observer has signed feedthrough, so one unconstrained fit suffices.
    let response:Vec<_>=training.map(|v|C64::new(v.re/scale,-v.im/scale)).collect();
    let fit=vector_fit_transfer(&frequencies,&response,&FitOptions{order,iterations:12,
        weights:WeightPreset::Uniform,fit_d:true,fit_e:false})?;
    if !fit.model.is_stable() || fit.model.e!=0.0 || !fit.report.weighted_rms.is_finite() {
        return Err("observer fit must be stable, finite and proper".into());
    }
    let mut filter=bilinear_state_space(&fit.model,dt,0.0)?;
    for c in &mut filter.c {*c*=scale;} filter.d*=scale;
    filter.try_runtime()?;
    // The withheld frequencies audit the frozen filter and use the training
    // amplitude as their reference, including when a withheld peak is larger.
    let mut maximum=0.0_f64;
    let mut square=0.0;
    for i in (1..omega.len()).step_by(2) {
        let error=(filter.eval(omega[i])?.conj()-values[i]).abs()/magnitude;
        if !error.is_finite() {return Err("observer held-out error is nonfinite".into());}
        maximum=maximum.max(error);
        square+=error*error;
    }
    let rms=(square/(omega.len()/2) as f64).sqrt();
    if maximum>MAX_RELATIVE_ERROR || rms>MAX_RMS_ERROR {
        return Err(format!("observer holdout refused: max={maximum}, rms={rms}; limits={MAX_RELATIVE_ERROR}/{MAX_RMS_ERROR}; refine the declared bake, do not bypass the gate").into());
    }
    Ok((filter,maximum,rms))
}

struct Bake {
    filters:Vec<DiscreteStateSpace>,
    range_m:f64,
    medium:Medium,
    propagation_delay_s:f64,
    pressure_gain:f64,
}
// In negative-time phasors this factor DELAYS the transfer by radius/c.
// F alone is referenced to the origin and can contain advance from the near
// side of the surface. Delay it to the enclosing sphere before a causal fit;
// the explicit propagation line then travels only (range-radius)/c.
fn shift_to_enclosing_sphere(amplitude:C64,omega:f64,source_delay_s:f64)->C64 {
    let phase=omega*source_delay_s;
    amplitude*C64::new(det::cos(phase),det::sin(phase))
}
// The finite-point owner returns Pa INCLUDING propagation and spreading.
// Peel only a lower bound on travel time, not its 1/r magnitude or reactive
// near-field terms. The proper causal fit realizes the remaining response.
fn receiver_response(surface:&SpherePanels,solution:&RadiationSolution,medium:Medium,
    receiver:Receiver,radius:f64,propagation_delay_s:f64)->Result<C64,Error> {
    let omega=solution.k*medium.sound_speed;
    Ok(match receiver {
        Receiver::FarField(position)=>shift_to_enclosing_sphere(
            far_field(surface,solution,medium,&[position])[0],omega,radius/medium.sound_speed),
        Receiver::FinitePoint(position)=>shift_to_enclosing_sphere(
            exterior_pressure_at_points(surface,solution,medium,&[position])?[0],omega,-propagation_delay_s),
        Receiver::NearField(_)=>return Err("near-field response requires its prepared spatial quadrature".into()),
    })
}
/// Shared one/two-receiver preparation and rendering over the same source.
#[path = "stereo.rs"]
pub mod stereo;

struct Observer<'a> { filters:Vec<DiscreteStateSpaceRuntime<'a>>, delay:Option<DelayedFilter>, pressure_gain:f64 }
impl Bake {
    fn runtime(&self)->Result<Observer<'_>,Error> {
        let dt=self.filters.first().ok_or("empty observer bank")?.t_s;
        let delay=if self.propagation_delay_s==0.0 {None}else{
            Some(DelayedFilter::new(self.propagation_delay_s/dt,DigitalFilter {
                sections:vec![],direct:1.0,t_s:dt,prewarp:0.0,
            })?)
        };
        Ok(Observer {filters:self.filters.iter().map(DiscreteStateSpace::try_runtime).collect::<Result<_,_>>()?,
            delay,pressure_gain:self.pressure_gain})
    }
}
impl Observer<'_> {
    // A rendering error is terminal for this example: discard the candidate WAV
    // and this observer. No cross-owner rollback/retry claim is made here.
    fn step(&mut self,accelerations:&[f64])->Result<f64,Error> {
        if accelerations.len()!=self.filters.len() || accelerations.iter().any(|a|!a.is_finite()) {
            return Err("observer acceleration input mismatch".into());
        }
        let mut amplitude=0.0;
        for (filter,&a) in self.filters.iter_mut().zip(accelerations) {amplitude+=filter.step(a)?;}
        if !amplitude.is_finite() {return Err("observer modal sum overflow".into());}
        let pressure=amplitude*self.pressure_gain;
        if !pressure.is_finite() {return Err("observer pressure scaling overflow".into());}
        Ok(match &mut self.delay {Some(delay)=>delay.push(pressure)?,None=>pressure})
    }
}

/// Offline reference export; all expensive geometry/BEM/fitting precedes the
/// observed samples. Mechanics still uses the allocating implicit fs-phs owner.
/// No native wall-clock or callback allocation bound is asserted.
pub fn render(experiment:&mut Experiment,frames:usize,full_scale_pa:f64,receiver:Receiver)->Result<Vec<u8>,Error> {
    stereo::render_receivers(experiment,frames,full_scale_pa,&[receiver])
}

#[cfg(test)]
mod tests {
    use super::*;
    use fs_plate::shell::{head::TensionedDiskSpec,profile::ProfileBudget};
    fn film()->TensionedDisk {
        TensionedDisk::new(TensionedDiskSpec{radius_m:0.1,thickness_m:0.0002,young_pa:4e9,poisson:0.38,
            density_kg_m3:1390.,tension_n_m:1000.,radial_intervals:2,azimuths:8},
            ProfileBudget{max_nodes:100,max_triangles:200,max_feature_evaluations:0}).unwrap()
    }
    fn shape(f:&TensionedDisk)->ModePair {
        let mut phi=vec![0.0;f.model.free];
        for (i,&(x,y)) in f.mesh.nodes.iter().enumerate() {if let Some(k)=f.model.dof_map[3*i] {
            phi[k]=1.0-(x*x+y*y)/f.spec.radius_m.powi(2);
        }}
        // A synthetic kinematic fixture, deliberately not an eigensolve claim.
        ModePair{lambda:1.0,phi,residual:0.0,interval:(1.0,1.0)}
    }
    #[test]
    fn drum_exterior_uses_opposite_head_normals_and_real_outer_shell() {
        let films=[film(),film()]; let modes=vec![vec![shape(&films[0])],vec![shape(&films[1])]];
        let b=Boundary::drum(&films,&modes,0.12,0.11).unwrap();
        let s=SpherePanels::from_triangles(b.triangles.clone()).unwrap();
        assert_eq!(b.state_modes,vec![1,2]);
        for head in 0..2 {
            let flux:f64=b.weights[head].iter().zip(s.areas()).map(|(b,a)|b*a).sum();
            let expected=(if head==0 {-1.0}else{1.0})*films[head].modal_area(&modes[head][0].phi).unwrap();
            assert!((flux-expected).abs()<1e-14);
        }
        let moving=2*films[0].mesh.tris.len();
        assert!(b.weights.iter().all(|row|row[moving..].iter().all(|v|*v==0.0)));
        let volume:f64=s.centroids().iter().zip(s.normals()).zip(s.areas())
            .map(|((p,n),a)|p.iter().zip(n).map(|(p,n)|p*n).sum::<f64>()*a/3.0).sum();
        let expected=4.0*0.11_f64.powi(2)*(std::f64::consts::PI/4.0).sin()*0.12;
        assert!((volume-expected).abs()<1e-14);
    }
    #[test]
    fn elastic_barrel_radiates_its_real_outer_skin_after_a_complete_wire_prefix() {
        let films=[film(),film()];let modes=vec![vec![shape(&films[0])],vec![shape(&films[1])]];
        let drum=crate::drum_spec::Spec {radius_m:0.1,outer_radius_m:0.11,depth_m:0.12,
            azimuths:8,radial_intervals:2,..crate::drum_spec::Spec::reference()};
        let material=crate::barrel::Spec {material:crate::barrel::Material::Isotropic {young_pa:2e7,poisson:0.3},density_kg_m3:1000.0,
            damping_ratio:0.0,axial_intervals:2,band_hz:[0.0,100000.0]};
        let shell=material.prepare(&drum,1e-7,false).unwrap();
        let b=Boundary::drum_with_barrel(&films,&modes,drum.depth_m,drum.outer_radius_m,Some((164,&shell))).unwrap();
        let surface=SpherePanels::from_triangles(b.triangles.clone()).unwrap();
        assert_eq!(&b.state_modes[..2],&[1,2]);
        assert_eq!(&b.state_modes[2..],(164..164+shell.mode_count()).collect::<Vec<_>>());
        let head_panels=2*films[0].mesh.tris.len();
        let shell_first=b.triangles.len()-shell.triangles.len();
        assert!(b.weights[2..].iter().all(|row|row[..shell_first].iter().all(|v|*v==0.0)),
            "clamped bearing annuli and heads must not become shell radiators");
        assert!(b.weights[..2].iter().all(|row|row[head_panels..].iter().all(|v|*v==0.0)));
        assert!(b.weights[2..].iter().flatten().any(|v|v.abs()>1e-8));
        // A positive generalized breathing displacement must have outward
        // swept volume on BOTH skins, even though only the outer skin radiates.
        let breathing=(0..shell.mode_count()).max_by(|&a,&b|
            shell.compression_areas()[a].abs().total_cmp(&shell.compression_areas()[b].abs())).unwrap();
        let outer_flow:f64=b.weights[2+breathing].iter().zip(surface.areas()).map(|(w,a)|w*a).sum();
        assert!(outer_flow*(-shell.compression_areas()[breathing])>0.0);
        // The end directors have a finite-facet radius error. The annuli must
        // share their actual vertices, instead of creating a second cylinder.
        let end_vertices=shell.outer_positions[..shell.azimuths].iter()
            .chain(&shell.outer_positions[shell.axial_intervals*shell.azimuths..]);
        for point in end_vertices {
            assert!(b.triangles[head_panels..shell_first].iter().flatten().any(|p|p==point));
        }
        assert!(Boundary::drum_with_barrel(&films,&modes,drum.depth_m,drum.outer_radius_m,Some((2,&shell))).is_err());
    }
    #[test]
    fn acceleration_to_bem_velocity_preserves_the_time_convention() {
        let fields=acceleration_fields(&[vec![2.,-3.,0.]],10.0);
        for (&v,w) in fields[0].iter().zip([2.,-3.,0.]) {
            assert!((v*C64::new(0.,-10.)-C64::from_re(w)).abs()<1e-15);
        }
    }
    #[test]
    fn fixed_observer_fit_retains_phase_and_direct_feedthrough() {
        let original=DiscreteStateSpace{n:2,a:vec![0.95,0.,0.,0.7],b:vec![0.2,0.1],c:vec![0.3,-0.4],
            d:0.1,e_leftover:0.,t_s:1./48000.};
        let omega:Vec<_>=(0..41).map(|i|2.*std::f64::consts::PI*(40.+40.*i as f64)).collect();
        let values:Vec<_>=omega.iter().map(|w|original.eval(*w).unwrap().conj()).collect();
        let (f,max,rms)=fit_observer(&omega,&values,original.t_s,2).unwrap();
        assert!(max<1e-5 && rms<1e-5);
        for w in [300.,1900.,7000.] {assert!((f.eval(w).unwrap()-original.eval(w).unwrap()).abs()<1e-5);}

        let mut changed=values.clone();
        let training_peak=values.iter().step_by(2).map(|v|v.abs()).fold(0.0_f64,f64::max);
        changed[1]=changed[1].scale(1.04*training_peak/changed[1].abs());
        assert!(changed[1].abs()>training_peak);
        let (rechecked,changed_max,changed_rms)=fit_observer(&omega,&changed,original.t_s,2).unwrap();
        assert_eq!(rechecked.n,f.n);
        for (a,b) in rechecked.a.iter().chain(&rechecked.b).chain(&rechecked.c)
            .zip(f.a.iter().chain(&f.b).chain(&f.c)) {
            assert_eq!(a.to_bits(),b.to_bits());
        }
        assert_eq!(rechecked.d.to_bits(),f.d.to_bits());
        assert!(changed_max>max && changed_rms>rms);

        changed[1]=changed[1].scale(100.0);
        assert!(fit_observer(&omega,&changed,original.t_s,2).is_err(),"held-out data must reject, never enter fitting");
    }
    #[test]
    fn zero_observer_still_audits_withheld_frequencies() {
        let omega=[1.0,2.0,3.0,4.0,5.0];
        let mut values=[C64::from_re(0.0);5];
        let (filter,maximum,rms)=fit_observer(&omega,&values,1e-3,2).unwrap();
        assert_eq!((filter.n,filter.d,maximum,rms),(0,0.0,0.0,0.0));
        values[1]=C64::from_re(1e-6);
        let error=fit_observer(&omega,&values,1e-3,2).unwrap_err();
        assert!(error.to_string().contains("zero training response"));
    }
    #[test]
    fn enclosing_sphere_shift_and_remaining_propagation_preserve_total_phase() {
        let source=C64::new(0.3,-0.7);
        for omega in [1.0,200.0,9000.0] {
            let shifted=shift_to_enclosing_sphere(source,omega,0.0006);
            let propagated=shift_to_enclosing_sphere(shifted,omega,0.006-0.0006);
            let expected=shift_to_enclosing_sphere(source,omega,0.006);
            assert!((propagated-expected).abs()<1e-13);
        }
    }
    #[test]
    fn pressure_delay_and_range_are_applied_exactly_once() {
        let mut filter=zero_filter(0.001); filter.d=2.0;
        let baked=Bake{filters:vec![filter],range_m:2.0,medium:Medium{density:1.2,sound_speed:100.0},propagation_delay_s:0.02,pressure_gain:0.5};
        let mut r=baked.runtime().unwrap();
        for i in 0..30 {
            let y=r.step(&[if i==0 {1.0}else{0.0}]).unwrap();
            assert_eq!(y,if i==20 {1.0}else{0.0});
        }
    }

    #[test]
    fn finite_point_delay_does_not_apply_a_second_distance_gain() {
        let mut filter=zero_filter(0.001); filter.d=4.0;
        let baked=Bake{filters:vec![filter],range_m:2.0,medium:Medium{density:1.2,sound_speed:100.0},
            propagation_delay_s:0.02,pressure_gain:1.0};
        let mut r=baked.runtime().unwrap();
        for i in 0..30 {
            assert_eq!(r.step(&[if i==0 {1.0}else{0.0}]).unwrap(),if i==20 {4.0}else{0.0});
        }
    }
    #[test]
    fn finite_receiver_admission_is_distinct_from_far_field() {
        let medium=Medium{density:1.2,sound_speed:343.0}; let dt=1.0/48000.0;
        let position=[0.08,0.05,0.35];
        let (delay,gain)=Receiver::FinitePoint(position).propagation(0.2,medium,dt).unwrap();
        assert!(delay>2.0*dt); assert_eq!(gain,1.0);
        assert!(Receiver::FarField(position).propagation(0.2,medium,dt).is_err());
        for p in [[0.0;3],[f64::NAN,0.0,0.0],[0.201,0.0,0.0]] {
            assert!(Receiver::FinitePoint(p).propagation(0.2,medium,dt).is_err());
        }
    }
    #[test]
    fn finite_point_uses_the_existing_green_representation_and_peels_only_delay() {
        let nodes=[[0.01,0.01,0.01],[0.01,-0.01,-0.01],[-0.01,0.01,-0.01],[-0.01,-0.01,0.01]];
        let mut triangles=Vec::new();
        for t in [[0,1,2],[0,3,1],[0,2,3],[1,3,2]] {
            let mut p=t.map(|i|nodes[i]);
            let a=[p[1][0]-p[0][0],p[1][1]-p[0][1],p[1][2]-p[0][2]];
            let b=[p[2][0]-p[0][0],p[2][1]-p[0][1],p[2][2]-p[0][2]];
            let n=[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]];
            if n.iter().zip(p[0]).map(|(n,p)|n*p).sum::<f64>()<0.0 {p.swap(1,2);}
            triangles.push(p);
        }
        let surface=SpherePanels::from_triangles(triangles).unwrap();
        let medium=Medium{density:1.2,sound_speed:343.0};
        let velocity:Vec<_>=surface.normals().iter().map(|n|C64::from_re(n[2])).collect();
        let solution=fs_bem::helmholtz::solve_radiation(&surface,5.0,medium,&velocity,Formulation::PlainCbie).unwrap();
        let receiver=Receiver::FinitePoint([0.0,0.0,0.04]); let radius=0.02;
        let (delay,gain)=receiver.propagation(radius,medium,1.0/48000.0).unwrap();
        let raw=exterior_pressure_at_points(&surface,&solution,medium,&[receiver.position()]).unwrap()[0];
        let residual=receiver_response(&surface,&solution,medium,receiver,radius,delay).unwrap();
        let reconstructed=shift_to_enclosing_sphere(residual,solution.k*medium.sound_speed,delay).scale(gain);
        assert!((reconstructed-raw).abs()<1e-13*raw.abs().max(1.0));
        assert!(raw.abs()>1e-8,"translating boundary must emit a nonzero pressure field");
    }
}
