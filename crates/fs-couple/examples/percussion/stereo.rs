//! One source, one mechanical/decimation clock, one or two physical receivers.
//! BEM boundary solves are shared; receiver response, fitting, delays and filter
//! histories remain independent. Mono uses this same path with one receiver.
//! FRANKENSIM_BEM_THREADS=1..64 selects cold frequency workers (default 1).
//! Additional workers each need a dense frequency workspace; the static
//! geometry is shared, and mechanical/PCM clocks and acoustic gates are unchanged.
use super::*;
use fs_bem::helmholtz::PreparedCbieGeometry;
use fs_couple::pcm_wav::encode_pcm16_wav_interleaved;

#[path = "observer_fit.rs"]
mod observer_fit;

#[path = "radiation_sweep.rs"]
mod radiation_sweep;

#[path = "radiation_spec.rs"]
pub mod radiation_spec;

#[path = "radiation_cache.rs"]
pub mod cache;

#[path = "radiation_feedback.rs"]
pub mod feedback;

/// Same comma-separated SI position syntax as grand_piano. Remove only this
/// option, transactionally: bad/duplicate input leaves all arguments unchanged.
pub fn option(args:&mut Vec<String>)->Result<Option<[f64;3]>,Error> {
    let mut matches=args.iter().enumerate().filter(|(_,a)|a.as_str()=="--microphone-right");
    let Some((index,_))=matches.next() else {return Ok(None);};
    if matches.next().is_some() {return Err("--microphone-right may be supplied only once".into());}
    let text=args.get(index+1).ok_or("--microphone-right needs x_m,y_m,z_m")?;
    let values=text.split(',').map(str::parse::<f64>).collect::<Result<Vec<_>,_>>()?;
    if values.len()!=3 || values.iter().any(|x|!x.is_finite()) {
        return Err("--microphone-right needs three finite comma-separated metre coordinates".into());
    }
    let position=[values[0],values[1],values[2]];
    args.drain(index..index+2);
    Ok(Some(position))
}
pub fn admit_command(right:Option<[f64;3]>,command:&str)->Result<(),Error> {
    if right.is_some() && !matches!(command,"splash-mic"|"drum-mic"|"drum-stretch-mic"|
        "drum-modal-mic"|"snare-mic"|"snare-off-mic") {
        return Err("--microphone-right requires a finite-point -mic command; no implicit CSV/far-field conversion".into());
    }
    Ok(())
}

fn bake_receivers(boundary:&Boundary,receivers:&[Receiver],medium:Medium)->Result<Vec<Bake>,Error> {
    bake_receivers_with_spec(boundary,receivers,radiation_spec::Spec::default(),medium,&CancelGate::new_clock_free())
}

fn bake_receivers_with_spec(boundary:&Boundary,receivers:&[Receiver],spec:radiation_spec::Spec,
    medium:Medium,gate:&CancelGate)->Result<Vec<Bake>,Error> {
    Ok(bake_scene_with_spec(boundary,receivers,spec,medium,gate,false)?.0)
}

/// Choose one operator for the whole band, using the actual closed boundary.
/// The exterior Neumann CBIE's irregular frequencies are interior Dirichlet
/// eigenvalues. If the enclosed domain fits in a slab of width h, extension by
/// zero and the one-dimensional Dirichlet Poincare inequality give
/// integral |grad u|^2 >= (pi/h)^2 integral |u|^2. Thus k_max*h < pi excludes
/// every interior resonance in the band, even for a wide, thin shell.
///
/// This excludes continuum resonances only: mesh resolution, numerical power
/// and observer-fit gates still apply. A failed bound keeps Burton-Miller;
/// never switch formulations between frequency samples to hide a bad solve.
fn band_formulation(surface:&SpherePanels,k_max:f64)->Formulation {
    let Some(triangles)=surface.triangles() else {return Formulation::BurtonMiller;};
    if !k_max.is_finite() || k_max<=0.0 || triangles.is_empty() {
        return Formulation::BurtonMiller;
    }
    let mut lower=[f64::INFINITY;3];let mut upper=[f64::NEG_INFINITY;3];
    for point in triangles.iter().flatten() { for axis in 0..3 {
        if !point[axis].is_finite() {return Formulation::BurtonMiller;}
        lower[axis]=lower[axis].min(point[axis]);upper[axis]=upper[axis].max(point[axis]);
    }}
    // Outward rounding makes both the containment width and k*h conservative.
    // PI.next_down() lies strictly below pi; equality never earns admission.
    let width=(0..3).map(|axis|(upper[axis]-lower[axis]).next_up()).fold(f64::INFINITY,f64::min);
    if width.is_finite() && width>0.0 && (k_max*width).next_up()<core::f64::consts::PI.next_down() {
        Formulation::PlainCbie
    }else{Formulation::BurtonMiller}
}

/// A source that radiates almost nothing (a high-order pattern far below
/// coincidence) has a true surface power many orders below its reactive
/// exchange. The dense solve returns each panel pressure only to about
/// `n*eps*cond` relative accuracy, so the summed real power then carries an
/// error of that fraction of the APPARENT power `1/2 SUM |p||v|A`. A negative
/// sum inside that floor is solve noise, not evidence of a non-passive field;
/// the dot-product roundoff enclosure alone cannot see it. Anything larger
/// still refuses. `condition_lower_bound` underestimates the true condition
/// number, which can only make this floor smaller, i.e. stricter.
fn negative_beyond_solve_floor(solution:&fs_bem::helmholtz::RadiationSolution)->bool {
    let upper=solution.radiated_power_roundoff_interval.1;
    if upper>=0.0 {return false;}
    let apparent=solution.power_diagnostics.apparent_power;
    let floor=(solution.pressure.len() as f64)*f64::EPSILON
        *solution.condition_lower_bound*apparent;
    !(floor.is_finite() && apparent.is_finite() && -upper<=floor)
}

// The same BEM fields feed both pressure observers and (when selected) the
// complete force/velocity matrix. One-way callers never construct a load.
fn bake_scene_with_spec(boundary:&Boundary,receivers:&[Receiver],spec:radiation_spec::Spec,
    medium:Medium,gate:&CancelGate,load:bool)->Result<(Vec<Bake>,Option<feedback::Model>),Error> {
    bake_scene_image(boundary,receivers,spec,medium,gate,load,false)
}

// Preparation is shared with the collocation image, but a reciprocal source
// must keep its own P1/P0 pressure representation all the way to each receiver.
// Never manufacture a P0 RadiationSolution from its area-mean work traces.
fn reciprocal_geometry<'a>(surface:&'a SpherePanels,k_max:f64,spec:radiation_spec::Spec,
    sources:usize,samples:usize,gate:&CancelGate)->Result<fs_bem::reciprocal_radiation::Prepared<'a>,Error> {
    if samples==0 {return Err("reciprocal radiation needs a nonempty frequency grid".into());}
    let triangles=surface.triangles().ok_or("reciprocal radiation needs actual triangles")?;
    let mut low=[f64::INFINITY;3];let mut high=[f64::NEG_INFINITY;3];
    for p in triangles.iter().flatten() {for d in 0..3 {low[d]=low[d].min(p[d]);high[d]=high[d].max(p[d]);}}
    let width:[f64;3]=core::array::from_fn(|i|(high[i]-low[i]).next_up());
    let diameter=width[0].hypot(width[1]).hypot(width[2]);
    let angular_refinement=(0..=2_u32).find(|r|k_max*diameter<=4.0*f64::from(1_u32<<*r))
        .ok_or("reciprocal acoustic band exceeds the angular quadrature budget")?;
    let per_frequency=spec.max_dense_work/(samples as u64);
    let geometry=fs_bem::reciprocal_radiation::Prepared::new(surface,k_max,
        fs_bem::reciprocal_radiation::Budget {maximum_unknowns:4096,
            maximum_cache_bytes:256*1024*1024,maximum_work:per_frequency,angular_refinement},
        ||gate.is_requested())?;
    let work=geometry.frequency_work(sources)?;
    if work>per_frequency {return Err("reciprocal radiation sweep exceeds the declared work budget".into());}
    eprintln!("reciprocal P1/P0 radiation: unknowns={}, cache_bytes={}, angular_refinement={angular_refinement}, sweep_work_units={}; variational source and observation, no impedance repair",
        geometry.unknowns(),geometry.cache_bytes(),work*samples as u64);
    Ok(geometry)
}

// Only small, owned response rows cross threads. No geometry, quadrature,
// LU factorization, or non-Send example error escapes its frequency solve.
struct FrequencySample {
    values: Vec<Vec<C64>>,
    impedance: Option<Vec<C64>>,
    ppw: f64,
    condition: f64,
    backward_residual: f64,
    flux_defect: f64,
    cache_row: Vec<u8>,
}

#[allow(clippy::too_many_arguments)]
fn bake_scene_image(boundary:&Boundary,receivers:&[Receiver],spec:radiation_spec::Spec,
    medium:Medium,gate:&CancelGate,load:bool,reciprocal:bool)->Result<(Vec<Bake>,Option<feedback::Model>),Error> {
    if gate.is_requested() {return Err("radiation preparation cancelled".into());}
    bake_scene_image_with_threads(boundary,receivers,spec,medium,gate,load,reciprocal,
        radiation_sweep::threads_from_env()?)
}

// Explicit worker count keeps tests independent of process-global environment
// mutation. Every production front door selects it once, before preparation.
// `medium` is the exterior gas: the instrument's declared ambient (see `ambient`).
#[allow(clippy::too_many_arguments)]
fn bake_scene_image_with_threads(boundary:&Boundary,receivers:&[Receiver],spec:radiation_spec::Spec,
    medium:Medium,gate:&CancelGate,load:bool,reciprocal:bool,threads:usize)->Result<(Vec<Bake>,Option<feedback::Model>),Error> {
    bake_scene(boundary,receivers,spec,medium,gate,load,reciprocal,threads,None)
}

#[allow(clippy::too_many_arguments)]
fn bake_scene(boundary:&Boundary,receivers:&[Receiver],spec:radiation_spec::Spec,
    medium:Medium,gate:&CancelGate,load:bool,reciprocal:bool,threads:usize,dir:Option<&std::path::Path>)
    ->Result<(Vec<Bake>,Option<feedback::Model>),Error> {
    if gate.is_requested() {return Err("radiation preparation cancelled".into());}
    // A vent can require the reciprocal image independently of file selection.
    // Ordinary one-way and loaded sources can now select it as well. Never
    // reinterpret a refused collocation solution or switch after a failed fit.
    let reciprocal=reciprocal || spec.image==radiation_spec::Image::Reciprocal;
    if load {feedback::admit_boundary(boundary,spec)?;}
    let count=boundary.weights.len();let panels=boundary.triangles.len();
    let (prepared_panels,work)=spec.work(panels,count,receivers.len())?;
    if !(1..=2).contains(&receivers.len()) || count==0 || count>MAX_INPUTS
        || count!=boundary.state_modes.len() || panels==0 || panels>spec.max_panels
        || boundary.weights.iter().any(|b|b.len()!=panels || b.iter().any(|v|!v.is_finite())) {
        return Err("exterior radiation exceeds its receiver/shape/work contract".into());
    }
    let radius=boundary.triangles.iter().flatten().map(|p|p.iter().map(|x|x*x).sum::<f64>().sqrt())
        .fold(0.0_f64,f64::max);
    let dt=1.0/f64::from(OUTPUT_RATE);
    let refined=curved_aperture::uniform_refinement(boundary,spec.subdivisions,spec.max_panels,gate)?;
    let surface=SpherePanels::from_triangles(refined.triangles.clone())?;
    // Admit EVERY receiver against the actual boundary before a source solve.
    // Legacy finite/far fields retain their original formulas and timing.
    let observations=receivers::Scene::new(&surface,receivers,radius,medium,dt,gate)?;
    let mut baked=Vec::with_capacity(receivers.len());
    for (channel,&receiver) in receivers.iter().enumerate() {
        let range_m=receiver.position().iter().map(|x|x*x).sum::<f64>().sqrt();
        baked.push(Bake {filters:Vec::with_capacity(count),range_m,medium,
            propagation_delay_s:observations.delay(channel),pressure_gain:observations.gain(channel)});
    }
    let omega=spec.frequencies()?;
    let mut values=vec![vec![vec![C64::new(0.0,0.0);omega.len()];count];receivers.len()];
    let mut impedances=if load {vec![vec![C64::ZERO;count*count];omega.len()]}else{Vec::new()};
    eprintln!("radiation preparation: source_panels={panels}, prepared_panels={prepared_panels}, subdivisions={}, dense_work_units={work}, band_hz={:?}; same polyhedral source geometry, no mechanical refinement",spec.subdivisions,spec.band_hz);
    let mut ppw=f64::INFINITY;let mut condition=0.0_f64;
    // The old enclosing-radius cutoff forced thin cymbals onto the centroid
    // Burton-Miller arm even far below their first interior resonance. That arm
    // has a documented low-frequency negative-resistance error; CBIE also owns
    // the actual triangle quadrature needed by their closely spaced faces.
    let formulation=band_formulation(&surface,omega[omega.len()-1]/medium.sound_speed);
    // Cache only the frequency-independent triangle integrals. The existing
    // panel budget also bounds this extra storage (16 * max_panels^2 bytes).
    // Preflight the highest frequency before allocating/integrating that table;
    // each frequency retains its own dynamic quadrature, matrix and shared LU.
    let geometry=if !reciprocal && formulation==Formulation::PlainCbie {
        let bytes=spec.max_panels.checked_mul(spec.max_panels)
            .and_then(|n|n.checked_mul(core::mem::size_of::<(f64,f64)>()))
            .ok_or("radiation static-geometry cache budget overflow")?;
        let prepared=PreparedCbieGeometry::new_with_cancel(&surface,
            omega[omega.len()-1]/medium.sound_speed,bytes,||gate.is_requested())?;
        eprintln!("radiation static geometry: cache_bytes={}, byte_budget={bytes}; reused across all {} frequency operators",prepared.cache_bytes(),omega.len());
        Some(prepared)
    }else{None};
    let reciprocal=if reciprocal {Some(reciprocal_geometry(&surface,
        omega[omega.len()-1]/medium.sound_speed,spec,count,omega.len(),gate)?)}else{None};
    let reciprocal_observations=reciprocal.as_ref().map(|source|observations.reciprocal(source,gate)).transpose()?;
    let width=reciprocal.as_ref().map_or(prepared_panels,|g|g.unknowns());
    let (cached,mut pending)=match dir {
        None=>(None,None),
        Some(dir)=>{
            let sweep=cache::Sweep::open(dir,&refined,spec,reciprocal.is_some(),formulation,
                medium,width,omega.len(),gate)?;
            if sweep.hit {(Some(sweep),None)}else{(None,Some(sweep))}
        }
    };
    let capture=pending.is_some();
    let mut cache_result=Ok(());
    let mut maximum_backward_residual=0.0_f64;let mut maximum_flux_defect=0.0_f64;
    // Highest frequency stays first and alone. Remaining samples may run in
    // parallel, but their values and diagnostics merge in original serial order.
    radiation_sweep::run(omega.len(),threads,|index| -> Result<FrequencySample,Error> {
        if gate.is_requested() {return Err("radiation preparation cancelled".into());}
        let mut sample=FrequencySample {
            values:vec![vec![C64::ZERO;count];receivers.len()],impedance:None,
            ppw:f64::INFINITY,condition:0.0,backward_residual:0.0,flux_defect:0.0,
            cache_row:Vec::new(),
        };
        let w=omega[index];let k=w/medium.sound_speed;
        let fields=acceleration_fields(&refined.weights,w);
        let field_refs:Vec<&[C64]>=fields.iter().map(Vec::as_slice).collect();
        if let Some(geometry)=&reciprocal {
            // A close/directional receiver integrates the full P1/P0 field,
            // shared across all sources. Invalid quadrature refuses cold.
            let observation=reciprocal_observations.as_ref().ok_or("missing reciprocal receiver scene")?.prepare(k,gate)?;
            let solutions=if let Some(cache)=&cached {
                geometry.restore_batch(k,medium,&field_refs,cache.row(index),||gate.is_requested())?
            }else{geometry.solve_batch(k,medium,&field_refs,||gate.is_requested())?};
            if solutions.len()!=count {return Err("BEM source batch lost a mechanical input".into());}
            for (input,solution) in solutions.iter().enumerate() {
                sample.ppw=sample.ppw.min(solution.panels_per_wavelength);
                sample.backward_residual=sample.backward_residual.max(solution.backward_residual);
                sample.flux_defect=sample.flux_defect.max(solution.flux_balance);
                if capture {cache::encode(&mut sample.cache_row,solution.backward_residual,solution.coefficients());}
                for channel in 0..receivers.len() {
                    if gate.is_requested() {return Err("reciprocal observation cancelled".into());}
                    sample.values[channel][input]=observation.response(channel,solution)?;
                }
            }
            if load {
                let traces:Vec<&[C64]>=solutions.iter().map(|s|s.pressure.as_slice()).collect();
                sample.impedance=Some(feedback::project_pressures(&surface,&refined.weights,&traces,w)?);
            }
            return Ok(sample);
        }
        // Independent bounded receiver quadrature, prepared ONCE per frequency.
        let observation=observations.prepare(k,gate)?;
        // Geometry, factorization and all source-mode solves are independent of
        // the observation point. Do not repeat them per microphone.
        let solutions=if let Some(cache)=&cached {
            fs_bem::helmholtz::restore_radiation_batch(&surface,k,medium,&field_refs,cache.row(index))?
        }else if let Some(prepared)=&geometry {
            prepared.solve_batch(k,medium,&field_refs)?
        }else{solve_radiation_batch(&surface,k,medium,&field_refs,formulation)?};
        if solutions.len()!=count {return Err("BEM source batch lost a mechanical input".into());}
        for (input,solution) in solutions.iter().enumerate() {
            if !solution.radiated_power_roundoff_interval.1.is_finite()
                || !solution.panels_per_wavelength.is_finite()
                || !solution.condition_lower_bound.is_finite()
                || negative_beyond_solve_floor(solution) {
                return Err(format!("BEM reports invalid diagnostics or negative radiation power beyond roundoff at {} Hz, input {input}, formulation {formulation:?}: power_interval={:?}, panels_per_wavelength={}, condition_lower_bound={}; refine the acoustic solve",
                    w/core::f64::consts::TAU,solution.radiated_power_roundoff_interval,
                    solution.panels_per_wavelength,solution.condition_lower_bound).into());
            }
            sample.ppw=sample.ppw.min(solution.panels_per_wavelength);sample.condition=sample.condition.max(solution.condition_lower_bound);
            if capture {cache::encode(&mut sample.cache_row,solution.condition_lower_bound,&solution.pressure);}
            for channel in 0..receivers.len() {
                sample.values[channel][input]=observation.response(channel,solution)?;
            }
        }
        if load {sample.impedance=Some(feedback::project(&surface,&refined.weights,&solutions,w)?);}
        Ok(sample)
    },|index,sample| {
        if let Some(cache)=&mut pending && cache_result.is_ok() {
            cache_result=cache.record(index,&sample.cache_row);
        }
        ppw=ppw.min(sample.ppw);condition=condition.max(sample.condition);
        maximum_backward_residual=maximum_backward_residual.max(sample.backward_residual);
        maximum_flux_defect=maximum_flux_defect.max(sample.flux_defect);
        for (channel,row) in sample.values.into_iter().enumerate() {
            for (input,value) in row.into_iter().enumerate() {values[channel][input][index]=value;}
        }
        if let Some(impedance)=sample.impedance {impedances[index]=impedance;}
    })?;
    cache_result?;
    let fitted=if load {
        if gate.is_requested() {return Err("radiation load fitting cancelled".into());}
        let f=feedback::fit::fit(&omega,&impedances,count)?;
        eprintln!("passive radiation fit: ports={}, poles={}, complex_peak/RMS={}/{}, resistance_peak/RMS={}/{}; complete signed matrices, independent held-out samples, no rank truncation",
            count,f.model.poles.len(),f.peak_error,f.rms_error,f.resistance_peak_error,f.resistance_rms_error);
        Some(f.model)
    }else{None};
    for (channel,bake) in baked.iter_mut().enumerate() {
        let mut maximum=0.0_f64;let mut rms=0.0_f64;
        for row in &values[channel] {
            if gate.is_requested() {return Err("radiation fitting cancelled".into());}
            let (filter,report)=observer_fit::fit(&omega,row,dt,spec.max_order)?;
            maximum=maximum.max(report.audit_maximum);rms=rms.max(report.audit_rms);
            eprintln!("observer fit: selected_order={}, attempts={}, selection_max={}, selection_rms={}, independent_audit_max={}, independent_audit_rms={}",
                report.order,report.attempts,report.selection_maximum,report.selection_rms,report.audit_maximum,report.audit_rms);
            bake.filters.push(filter);
        }
        eprintln!("receiver {channel} BEM bake: panels={prepared_panels}, inputs={count}, band_hz={:?}, training={}, order_selection={}, independent_audit={}, min_panels_per_wavelength={ppw}, max_error={maximum}, worst_input_rms={rms}",
            spec.band_hz,spec.training_intervals+1,spec.training_intervals,2*spec.training_intervals);
        if reciprocal.is_some() {
            eprintln!("reciprocal source diagnostics: maximum_backward_residual={maximum_backward_residual}, maximum_flux_defect={maximum_flux_defect}; no condition-number bound claimed");
        }else{eprintln!("collocation condition_lower_bound_max={condition}");}
        eprintln!("receiver={:?}; independent causal filters from shared source solves; linear undeformed acoustics, passive_feedback={load}; propagation_delay_s={}, pressure_gain={}",
            receivers[channel],bake.propagation_delay_s,bake.pressure_gain);
    }
    if let Some(cache)=pending {cache.publish(gate)?;}
    Ok((baked,fitted))
}

fn admit_render(experiment:&Experiment,frames:usize,full_scale_pa:f64)->Result<(),Error> {
    let boundary=experiment.acoustics.as_ref().ok_or("missing acoustic boundary")?;
    if frames==0 || frames>480000 || !full_scale_pa.is_finite() || full_scale_pa<=0.0
        || boundary.state_modes.is_empty() || boundary.state_modes.len()>MAX_INPUTS
        || boundary.state_modes.iter().any(|&k|k>=experiment.force.len()
            || k>=experiment.system.state().len()/2) {
        return Err("pressure export requires bounded frames, finite positive full-scale and valid state addresses".into());
    }
    Ok(())
}

pub(crate) fn render_receivers(experiment:&mut Experiment,frames:usize,full_scale_pa:f64,
    receivers:&[Receiver])->Result<Vec<u8>,Error> {
    render_receivers_with_spec(experiment,frames,full_scale_pa,receivers,
        radiation_spec::Spec::default(),&CancelGate::new_clock_free())
}

pub(crate) fn render_receivers_with_spec(experiment:&mut Experiment,frames:usize,full_scale_pa:f64,
    receivers:&[Receiver],spec:radiation_spec::Spec,gate:&CancelGate)->Result<Vec<u8>,Error> {
    render_cached(experiment,frames,full_scale_pa,receivers,spec,None,gate)
}

pub(crate) fn render_cached(experiment:&mut Experiment,frames:usize,full_scale_pa:f64,
    receivers:&[Receiver],spec:radiation_spec::Spec,dir:Option<&std::path::Path>,gate:&CancelGate)->Result<Vec<u8>,Error> {
    admit_render(experiment,frames,full_scale_pa)?;
    spec.admit_necks(experiment)?;
    if gate.is_requested() {return Err("radiation preparation cancelled".into());}
    let (baked,_)=bake_scene(experiment.acoustics.as_ref().unwrap(),receivers,spec,
        experiment.ambient.medium(),gate,false,false,radiation_sweep::threads_from_env()?,dir)?;
    if gate.is_requested() {return Err("radiation preparation cancelled before mechanics".into());}
    render_baked_with_gate(experiment,frames,full_scale_pa,baked.as_slice(),gate)
}

// Private so callers cannot replace geometry/BEM admission with an authored
// transfer. Tests can isolate frame plumbing with explicitly labeled fixtures.
fn render_baked(experiment:&mut Experiment,frames:usize,full_scale_pa:f64,baked:&[Bake])->Result<Vec<u8>,Error> {
    render_baked_with_gate(experiment,frames,full_scale_pa,baked,&CancelGate::new_clock_free())
}
fn render_baked_with_gate(experiment:&mut Experiment,frames:usize,full_scale_pa:f64,
    baked:&[Bake],gate:&CancelGate)->Result<Vec<u8>,Error> {
    admit_render(experiment,frames,full_scale_pa)?;
    let boundary=experiment.acoustics.as_ref().unwrap();
    let count=boundary.state_modes.len();let channels=baked.len();
    if !(1..=2).contains(&channels) || baked.iter().any(|b|b.filters.len()!=count
        || b.filters.iter().any(|f|f.t_s.to_bits()!=(1.0/f64::from(OUTPUT_RATE)).to_bits())) {
        return Err("receiver bank must retain the full source basis and output clock".into());
    }
    let mut observers=baked.iter().map(Bake::runtime).collect::<Result<Vec<_>,_>>()?;
    let mut decimator=Decimator::new(SUBSTEPS,count)?;
    let mut block=vec![0.0;SUBSTEPS*count];
    let x=experiment.system.state();
    let mut previous:Vec<f64>=boundary.state_modes.iter().map(|&k|x[2*k+1]).collect();
    let mut pressure=Vec::with_capacity(frames*channels);
    for _ in 0..frames {
        for frame in block.chunks_exact_mut(count) {
            experiment.system.step(&experiment.force,gate)?;
            let x=experiment.system.state();
            for ((sample,previous),&k) in frame.iter_mut().zip(&mut previous).zip(&boundary.state_modes) {
                let velocity=x[2*k+1];*sample=(velocity-*previous)/MECHANICAL_DT;*previous=velocity;
            }
        }
        // ONE complete mechanics block and decimator state for every receiver.
        // Neither observation can advance contact, a force program or gas time.
        let acceleration=decimator.preview(&block)?;
        let mut frame=[0.0;2];
        for (value,observer) in frame.iter_mut().zip(&mut observers) {*value=observer.step(acceleration)?;}
        decimator.commit();pressure.extend_from_slice(&frame[..channels]);
    }
    // This offline front door publishes nothing on any mechanics/observer/PCM
    // error. Accepted mechanics may have advanced: discard on failure, no retry.
    let (wav,clips)=encode_pcm16_wav_interleaved(&pressure,OUTPUT_RATE,channels as u16,full_scale_pa)?;
    let peak=pressure.iter().map(|p|p.abs()).fold(0.0_f64,f64::max);
    eprintln!("pressure WAV: frames={frames}, channels={channels}, rate_hz={OUTPUT_RATE}, full_scale_pa={full_scale_pa}, clips={clips}, peak_pa={peak}, decimator_delay_frames={}; no channel normalization; acceleration is step-average tagged at step end",decimator.delay_output_frames());
    for (channel,bake) in baked.iter().enumerate() {
        eprintln!("receiver {channel} origin_range_m={}, explicit_delay_s={}; other propagation remains in the fitted transfer",bake.range_m,bake.propagation_delay_s);
    }
    Ok(wav)
}

#[cfg(test)]
#[path = "stereo_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "reciprocal_playback_tests.rs"]
mod reciprocal_playback_tests;

#[cfg(test)]
#[path = "radiation_sweep/bem_tests.rs"]
mod parallel_bem_tests;
