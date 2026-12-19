//! Prepared block-output composition. Geometry, eigensolves, file parsing and
//! allocation happen before construction, never in the successful block loop.
//! The same sample path serves offline WAV rendering and a host audio callback.
//! No audio-device backend or measured real-time deadline is implied here.
use super::{board_geometry::SurfaceSample, engine::Instrument, microphone::{Microphone, Placement},
    performance::Performance};
use fs_bem::helmholtz::Medium;

#[derive(Debug)]
pub struct BlockError {
    /// Successfully emitted frames in THIS block; the remainder is silenced.
    pub completed_frames: usize,
    /// Absolute audio sample at which the failure occurred.
    pub sample: u64,
    pub message: String,
}
impl std::fmt::Display for BlockError {
    fn fmt(&self, f:&mut std::fmt::Formatter<'_>)->std::fmt::Result {
        write!(f,"audio sample {} after {} frames in block: {}",self.sample,self.completed_frames,self.message)
    }
}
impl std::error::Error for BlockError {}

/// An external stepper for contact-free stretches (render-gpu-piano): it may take up to `frames`
/// complete output frames of `instrument` at once, writing each frame's board trace (`board_trace_len`
/// mechanics-rate values, grouped by substep and then board mode)
/// into `traces`, and leaves the instrument as CPU steps would have (its hammers stepped, its bank
/// state loaded back). It returns complete output frames; 0 hands the next frame to the CPU.
pub trait Accelerator {
    fn advance(&mut self, instrument: &mut Instrument, frames: usize, traces: &mut [f64]) -> Result<usize, String>;
    /// Optionally step one output frame (e.g. a hammer-contact frame after `advance` returns 0)
    /// using an external bank while keeping the instrument's contact solver and energy ledger.
    /// Returns `Ok(true)` if the frame was stepped into `trace`, `Ok(false)` to fall back to CPU.
    fn step_contact_frame(&mut self, _instrument: &mut Instrument, _trace: &mut [f64]) -> Result<bool, String> {
        Ok(false)
    }
}

/// Builds the accelerator for a configured instrument (None: render on the CPU).
pub type AcceleratorFactory = fn(&mut Instrument) -> Option<Box<dyn Accelerator>>;
static ACCELERATOR: std::sync::OnceLock<AcceleratorFactory> = std::sync::OnceLock::new();

/// Install the accelerator every stream built afterwards uses (a host such as render-gpu-piano that
/// compiles these sources). Without one, streams step on the CPU exactly as before.
#[allow(dead_code)] // used by apps/instrument-lab/render-gpu-piano
pub fn register_accelerator(factory: AcceleratorFactory) { let _ = ACCELERATOR.set(factory); }

pub struct AudioStream {
    instrument: Instrument, microphone: Option<Microphone>, right_microphone: Option<Microphone>, score: Performance,
    board_trace: Vec<f64>, diagnostic_gain: f64, sample: u64, failed: bool,
    accelerator: Option<Box<dyn Accelerator>>, traces: Vec<f64>, pending: std::collections::VecDeque<usize>,
    horizon: Option<u64>,
}
impl AudioStream {
    /// A surface selects physical multirate pressure; None selects the existing
    /// explicitly diagnostic volume observer. Gain affects ONLY the latter.
    pub fn new(instrument:Instrument, score:Performance, surface:Option<&[SurfaceSample]>,
        position_m:[f64;3], medium:Medium, diagnostic_gain:f64)->Result<Self,String> {
        Self::with_receivers(instrument, score, surface, Placement::omni(position_m), None, medium, diagnostic_gain)
    }

    /// Each microphone observes the same accepted mechanics trace.
    pub fn with_receivers(instrument: Instrument, score: Performance, surface: Option<&[SurfaceSample]>,
        left: Placement, right: Option<Placement>, medium: Medium, diagnostic_gain: f64) -> Result<Self,String> {
        if surface.is_none() && (right.is_some() || left.pattern.pressure_fraction() < 1.0) {
            return Err("spatial microphones require a geometric soundboard surface".into());
        }
        if !diagnostic_gain.is_finite() || diagnostic_gain<=0.0 {
            return Err("diagnostic observer gain must be finite and positive".into());
        }
        let prepare = |surface: &[SurfaceSample], placement| Microphone::placed(surface, &instrument.bank,
            instrument.sample_rate(), placement, medium);
        let microphone = surface.map(|s| prepare(s, left)).transpose()?;
        let right_microphone = surface.zip(right).map(|(s, mic)| prepare(s, mic)).transpose()?;
        let board_trace=vec![0.0;instrument.board_trace_len()];
        let mut instrument=instrument;
        let accelerator=ACCELERATOR.get().and_then(|f|f(&mut instrument));
        Ok(Self{instrument,microphone,right_microphone,score,board_trace,diagnostic_gain,sample:0,failed:false,
            accelerator,traces:Vec::new(),pending:std::collections::VecDeque::new(),horizon:None})
    }
    /// Two physical Rayleigh receivers of ONE instrument and ONE control clock.
    /// The complete substep trace is computed once, then observed independently
    /// at each position. Construction is cold; no synthetic stereo gain is used.
    pub fn new_stereo(instrument:Instrument, score:Performance, surface:&[SurfaceSample],
        positions_m:[[f64;3];2], medium:Medium)->Result<Self,String> {
        let [left,right] = positions_m.map(Placement::omni);
        Self::with_receivers(instrument, score, Some(surface), left, Some(right), medium, 1.0)
    }
    pub fn channels(&self)->usize {if self.right_microphone.is_some() {2}else{1}}
    pub fn stereo_microphones(&self)->Option<[&Microphone;2]> {
        Some([self.microphone.as_ref()?,self.right_microphone.as_ref()?])
    }
    pub fn instrument(&self)->&Instrument {&self.instrument}
    /// Step every later frame on the CPU (frames an accelerator already computed still play out). An
    /// accelerator runs the instrument ahead of the output clock by up to one stretch, so a caller that
    /// observes or changes the instrument between frames needs this before it starts.
    pub fn disable_accelerator(&mut self) { self.accelerator=None; }
    /// Per-stream injection avoids changing the process-global factory in tests.
    #[cfg(test)]
    pub fn set_test_accelerator(&mut self,accelerator:Box<dyn Accelerator>) {
        assert!(self.pending.is_empty());self.accelerator=Some(accelerator);
    }
    /// The last frame this stream will be asked for: an accelerator never steps the instrument past it,
    /// so the instrument's final state (and its energy report) is that of the last rendered frame.
    pub fn set_horizon(&mut self, frames: u64) { self.horizon=Some(frames); }
    /// Host gesture updates may be applied between blocks. Scheduled gestures
    /// remain sample-accurate inside blocks and use the same physical controls.
    /// With an accelerator the instrument can be ahead of the output clock: see `disable_accelerator`.
    pub fn instrument_mut(&mut self)->&mut Instrument {&mut self.instrument}
    pub fn microphone(&self)->Option<&Microphone> {self.microphone.as_ref()}
    pub fn sample_position(&self)->u64 {self.sample}

    fn next_frame(&mut self)->Result<[f64;2],String> {
        self.score.dispatch(self.sample,&mut self.instrument)?;
        // an accelerator steps contact-free stretches up to the next control event; its traces are
        // consumed one frame at a time below, exactly where a CPU step's trace would be
        if self.pending.is_empty() && self.microphone.is_some() {
            if let Some(accelerator)=&mut self.accelerator {
                let mut until=self.score.next_event_sample().map_or(4096,|e|e.saturating_sub(self.sample).min(4096));
                if let Some(h)=self.horizon {until=until.min(h.saturating_sub(self.sample));}
                let until=until as usize;
                if until>1 {
                    let len=self.board_trace.len();
                    self.traces.resize(until*len,0.0);
                    let done=accelerator.advance(&mut self.instrument,until,&mut self.traces)?;
                    self.pending.extend(0..done);
                }
            }
        }
        let volume=if let Some(k)=self.pending.pop_front() {
            let len=self.board_trace.len();
            self.board_trace.copy_from_slice(&self.traces[k*len..(k+1)*len]);
            if self.pending.is_empty() {self.traces.clear();}
            Ok(0.0)
        } else if self.microphone.is_some() {
            let stepped=match &mut self.accelerator {
                Some(acc)=>acc.step_contact_frame(&mut self.instrument,&mut self.board_trace)?,
                None=>false,
            };
            if stepped {
                Ok(0.0)
            } else {
                self.instrument.step_with_board_trace(&mut self.board_trace).map_err(|e|e.to_string())
            }
        } else {self.instrument.step().map_err(|e|e.to_string())}?;
        let pressure=match &mut self.microphone {
            Some(mic)=>mic.step_trace(&self.board_trace)?,
            None=>self.diagnostic_gain*volume,
        };
        let right=match &mut self.right_microphone {
            Some(mic)=>mic.step_trace(&self.board_trace)?,
            None=>0.0,
        };
        if !pressure.is_finite() || !right.is_finite() {return Err("audio observer overflow".into());}
        self.sample+=1;
        Ok([pressure,right])
    }

    /// Arbitrary block sizes, including zero. Controls and histories never reset
    /// at a block boundary. No allocation, locks, files or logging on success.
    /// On failure, the successful prefix remains valid, the rest becomes zero,
    /// and the stream latches failed. Reconstruct to recover: an observer failure
    /// can follow an accepted mechanics step, so resuming would misalign clocks.
    pub fn render_block(&mut self, output:&mut[f64])->Result<(),BlockError> {
        if output.is_empty() {return Ok(());}
        if self.channels()!=1 {
            output.fill(0.0);
            return Err(BlockError{completed_frames:0,sample:self.sample,
                message:"stereo stream needs render_interleaved_block; implicit downmix is refused".into()});
        }
        self.render_interleaved_block(output)
    }

    /// Frame-interleaved output: L,R,L,R for stereo, unchanged samples for mono.
    /// A partial frame refuses BEFORE events/mechanics, without faulting the
    /// stream. An execution failure publishes no part of the failed frame and
    /// latches the stream, including when the second receiver failed after the
    /// first advanced. completed_frames and sample are always FRAME counts.
    /// Successful stepping allocates nothing in this host.
    pub fn render_interleaved_block(&mut self, output:&mut[f64])->Result<(),BlockError> {
        if output.is_empty() {return Ok(());}
        let channels=self.channels();
        if output.len()%channels!=0 {
            output.fill(0.0);
            return Err(BlockError{completed_frames:0,sample:self.sample,
                message:"audio buffer ends inside a channel frame".into()});
        }
        let frames=output.len()/channels;
        if self.failed || self.sample.checked_add(frames as u64).is_none() {
            output.fill(0.0);self.failed=true;
            return Err(BlockError{completed_frames:0,sample:self.sample,
                message:"stream is faulted or its sample clock would overflow".into()});
        }
        if frames > 256 && self.accelerator.is_some() && self.microphone.is_some() {
            return self.render_interleaved_block_pipelined(output, frames, channels);
        }
        for i in 0..frames {
            match self.next_frame() {
                Ok(values)=>output[i*channels..(i+1)*channels].copy_from_slice(&values[..channels]),
                Err(message)=>{
                    output[i*channels..].fill(0.0);self.failed=true;
                    return Err(BlockError{completed_frames:i,sample:self.sample,message});
                }
            }
        }
        Ok(())
    }

    /// Overlap microphone Rayleigh filtering on a scoped thread with accelerated GPU/contact
    /// mechanics stretches. Produces bit-for-bit identical pressure samples while hiding
    /// microphone filtering behind GPU stretch execution.
    fn render_interleaved_block_pipelined(
        &mut self,
        output: &mut [f64],
        frames: usize,
        channels: usize,
    ) -> Result<(), BlockError> {
        let trace_len = self.board_trace.len();
        let start_sample = self.sample;
        let horizon = self.horizon;
        let instrument = &mut self.instrument;
        let score = &mut self.score;
        let accelerator = self.accelerator.as_deref_mut().expect("checked is_some");
        let left_mic = self.microphone.as_mut().expect("checked is_some");
        let right_mic = &mut self.right_microphone;
        let board_trace = &mut self.board_trace;
        let pending = &mut self.pending;
        let pending_traces = &mut self.traces;

        let (tx_work, rx_work) = std::sync::mpsc::sync_channel::<(Vec<f64>, usize)>(2);
        let (tx_free, rx_free) = std::sync::mpsc::sync_channel::<Vec<f64>>(4);

        let (mech_err, mic_res) = std::thread::scope(|scope| {
            let out_slice = &mut *output;
            let mic_handle = scope.spawn(move || -> Result<usize, (usize, String)> {
                let mut written = 0usize;
                while let Ok((buf, count)) = rx_work.recv() {
                    for f in 0..count {
                        let slice = &buf[f * trace_len..(f + 1) * trace_len];
                        let left = left_mic.step_trace(slice).map_err(|e| (written, e))?;
                        let right = match right_mic {
                            Some(mic) => mic.step_trace(slice).map_err(|e| (written, e))?,
                            None => 0.0,
                        };
                        if !left.is_finite() || !right.is_finite() {
                            return Err((written, "audio observer overflow".into()));
                        }
                        out_slice[written * channels] = left;
                        if channels == 2 {
                            out_slice[written * channels + 1] = right;
                        }
                        written += 1;
                    }
                    let _ = tx_free.try_send(buf);
                }
                Ok(written)
            });

            let mut produced = 0usize;
            let mut mech_err: Option<(usize, String)> = None;
            let mut contact_buf = Vec::new();
            let mut contact_count = 0usize;

            let flush_contact = |buf: &mut Vec<f64>, count: &mut usize, tx: &std::sync::mpsc::SyncSender<(Vec<f64>, usize)>, rx: &std::sync::mpsc::Receiver<Vec<f64>>| -> bool {
                if *count == 0 {
                    return true;
                }
                let mut next = rx.try_recv().unwrap_or_default();
                next.clear();
                let batch = std::mem::replace(buf, next);
                let n = *count;
                *count = 0;
                tx.send((batch, n)).is_ok()
            };

            // First drain any traces already buffered in `self.pending` from a prior small block.
            if !pending.is_empty() {
                let take = pending.len().min(frames);
                let mut batch = Vec::with_capacity(take * trace_len);
                for _ in 0..take {
                    let k = pending.pop_front().expect("non-empty pending");
                    batch.extend_from_slice(&pending_traces[k * trace_len..(k + 1) * trace_len]);
                }
                if pending.is_empty() {
                    pending_traces.clear();
                }
                produced += take;
                if tx_work.send((batch, take)).is_err() {
                    produced = frames; // mic thread already faulted
                }
            }

            while produced < frames {
                let sample_now = start_sample + produced as u64;
                if let Err(msg) = score.dispatch(sample_now, instrument) {
                    let _ = flush_contact(&mut contact_buf, &mut contact_count, &tx_work, &rx_free);
                    mech_err = Some((produced, msg));
                    break;
                }
                let mut until = score
                    .next_event_sample()
                    .map_or(4096, |e| e.saturating_sub(sample_now).min(4096));
                if let Some(h) = horizon {
                    until = until.min(h.saturating_sub(sample_now));
                }
                let max_stretch = (until as usize).min(frames - produced);
                if max_stretch > 1 {
                    if !flush_contact(&mut contact_buf, &mut contact_count, &tx_work, &rx_free) {
                        break;
                    }
                    let mut buf = rx_free.try_recv().unwrap_or_default();
                    buf.resize(max_stretch * trace_len, 0.0);
                    match accelerator.advance(instrument, max_stretch, &mut buf) {
                        Ok(done) if done > 0 => {
                            produced += done;
                            if tx_work.send((buf, done)).is_err() {
                                break;
                            }
                            continue;
                        }
                        Ok(_) => {
                            if contact_buf.capacity() < buf.capacity() {
                                buf.clear();
                                contact_buf = buf;
                            }
                        }
                        Err(msg) => {
                            mech_err = Some((produced, msg));
                            break;
                        }
                    }
                }
                let step_res = match accelerator.step_contact_frame(instrument, board_trace) {
                    Ok(true) => Ok(()),
                    Ok(false) => instrument
                        .step_with_board_trace(board_trace)
                        .map(|_| ())
                        .map_err(|e| e.to_string()),
                    Err(msg) => Err(msg),
                };
                if let Err(msg) = step_res {
                    let _ = flush_contact(&mut contact_buf, &mut contact_count, &tx_work, &rx_free);
                    mech_err = Some((produced, msg));
                    break;
                }
                contact_buf.extend_from_slice(board_trace);
                contact_count += 1;
                produced += 1;
                if contact_count >= 64
                    && !flush_contact(&mut contact_buf, &mut contact_count, &tx_work, &rx_free)
                {
                    break;
                }
            }
            let _ = flush_contact(&mut contact_buf, &mut contact_count, &tx_work, &rx_free);
            drop(tx_work);
            let mic_res = mic_handle.join().expect("microphone worker thread panicked");
            (mech_err, mic_res)
        });

        match mic_res {
            Err((failed_at, message)) => {
                output[failed_at * channels..].fill(0.0);
                self.failed = true;
                self.sample = start_sample + failed_at as u64;
                Err(BlockError {
                    completed_frames: failed_at,
                    sample: self.sample,
                    message,
                })
            }
            Ok(written) => {
                if let Some((failed_at, message)) = mech_err {
                    let done = written.min(failed_at);
                    output[done * channels..].fill(0.0);
                    self.failed = true;
                    self.sample = start_sample + done as u64;
                    Err(BlockError {
                        completed_frames: done,
                        sample: self.sample,
                        message,
                    })
                } else {
                    self.sample = start_sample + written as u64;
                    Ok(())
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn stream(score:&str, physical:bool)->AudioStream {
        let course=super::super::geometry::demonstration_scale().unwrap()[48];
        let board=super::super::board::demonstration();
        let surface=[SurfaceSample{position_m:[0.0;3],area_m2:0.2,
            mode_shape:board.iter().map(|b|b.volume/0.2).collect()}];
        let piano=Instrument::new(vec![course],&board,48_000,4,8,true).unwrap();
        let performance=Performance::read(score,&[69],100_000).unwrap();
        AudioStream::new(piano,performance,physical.then_some(&surface[..]),[0.,0.,1.],Medium::air(),1000.).unwrap()
    }
    #[test]
    fn arbitrary_blocks_reproduce_the_same_physical_pressure_and_control_timing() {
        let score="sample,event,key,value\n0,note_on,69,2\n255,sustain,0,1\n511,note_off,69,0\n768,sustain,0,0\n";
        for physical in [false,true] {
            let mut a=stream(score,physical);let mut b=stream(score,physical);
            let mut whole=vec![0.0;1600];a.render_block(&mut whole).unwrap();
            let mut split=vec![0.0;1600];let mut start=0;
            for size in [1,7,64,0,127,13,256].into_iter().cycle() {
                let end=(start+size).min(split.len());b.render_block(&mut split[start..end]).unwrap();
                start=end;if start==split.len(){break;}
            }
            assert_eq!(whole,split);assert!(whole.iter().any(|x|x.abs()>1e-10));
            assert_eq!(a.sample_position(),1600);assert_eq!(a.instrument.bank.q,b.instrument.bank.q);
            assert_eq!(a.instrument.bank.v,b.instrument.bank.v);
        }
    }
    #[test]
    fn failure_keeps_the_valid_prefix_and_silences_the_rest_without_resuming_time() {
        let mut a=stream("sample,event,key,value\n0,note_on,69,2\n5,note_on,69,2\n",true);
        let mut block=[f64::NAN;32];let error=a.render_block(&mut block).unwrap_err();
        assert_eq!(error.completed_frames,5);assert_eq!(error.sample,5);
        assert!(block.iter().all(|v|v.is_finite()));assert!(block[5..].iter().all(|v|*v==0.0));
        let q=a.instrument.bank.q.clone();let v=a.instrument.bank.v.clone();
        assert!(a.render_block(&mut block).is_err());assert_eq!(a.sample_position(),5);
        assert_eq!(a.instrument.bank.q,q);assert_eq!(a.instrument.bank.v,v);
        assert!(block.iter().all(|v|*v==0.0));
    }
    #[test]
    fn empty_callbacks_consume_no_events_and_preserve_prepared_buffers() {
        let mut a=stream("sample,event,key,value\n64,note_on,69,2\n",true);
        let trace=a.board_trace.as_ptr();a.render_block(&mut[]).unwrap();assert_eq!(a.sample_position(),0);
        a.render_block(&mut[0.0;64]).unwrap();assert_eq!(a.instrument.accounting.input_work_j,0.0);
        a.render_block(&mut[0.0;1]).unwrap();assert!(a.instrument.accounting.input_work_j>0.0);
        assert_eq!(trace,a.board_trace.as_ptr());
    }
}

#[cfg(test)]
#[path = "stereo_tests.rs"]
mod stereo_tests;
