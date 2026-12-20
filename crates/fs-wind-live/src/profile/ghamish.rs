//! Live low E duduk. One persistent state per Wasm instance, no raw inputs.
//! Only the exported symbol attributes require the unsafe-code allowance.
use super::*;
use crate::{Voice,CELLS,BLOCK};
use std::cell::RefCell;
struct Live {
    voice: Voice,
    packet: [f32;3*BLOCK+6+96],
}
thread_local! {
    static LIVE:RefCell<Option<Live>>=const {RefCell::new(None)};
}

#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub extern "C" fn duduk_open()->usize{
    let Ok(voice)=Voice::build::<false>(duduk_setup(DUDUK_LOW)) else {return 0};
    LIVE.with_borrow_mut(|l|*l=Some(Live{voice,packet:[0.;3*BLOCK+6+96]}));
    BLOCK
}

#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub extern "C" fn duduk_play(mask:u32,pa:f64,gap_um:f64,support:f64,tongue:f64,shade:f64)->*const f32{
    LIVE.with_borrow_mut(|l|{
        let Live{voice:v,packet}=l.as_mut()?;
        if !(0.0..=1.0).contains(&support)||!(0.0..=1.0).contains(&shade){return None;}
        v.gesture(mask,pa,gap_um*1e-6,tongue).ok()?;
        v.lip_support(support).ok()?;
        if mask & 64 != 0 && shade < 1. {v.shade(6,shade).ok()?;}
        for n in 0..BLOCK{
            let s=v.integrate::<false>(None,|_,_,_|{}).ok()?;
            packet[n]=(s.microphone/2.) as f32;
            packet[BLOCK+n]=s.inlet as f32;
            packet[2*BLOCK+n]=(s.reed.gap*1e6) as f32;
            if n+1==BLOCK{
                let r=s.reed;
                let [_,_,_,rest,load,_]=v.section(r.gap);
                packet[3*BLOCK..3*BLOCK+6].copy_from_slice(&[r.gap*1e6,r.velocity,s.inlet,r.jet*1e6,r.contact*1000.,s.mouth].map(|x|x as f32));
                let row=&mut packet[3*BLOCK+6..];
                row[..8].copy_from_slice(&[s.breath,rest*1e6,load,r.swept*1e6,r.pressure_force,r.spring,r.damping,r.tongue].map(|x|x as f32));
                for i in 0..10{
                    row[11+i]=v.lifts()[i] as f32;
                    row[21+i]=(v.outlet(i)*1e6) as f32;
                }
                row[31]=(s.bell_flow*1e6) as f32;
                for i in 0..32{
                    row[32+i]=v.pressure((i*CELLS+15)/31) as f32;
                    row[64+i]=(v.axial_flow((i*(CELLS-1)+15)/31)*1e6) as f32;
                }
            }
        }
        Some(packet.as_ptr())
    }).unwrap_or(std::ptr::null())
}
