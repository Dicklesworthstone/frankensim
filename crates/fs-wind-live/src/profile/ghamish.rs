//! Live low E duduk. One persistent state per Wasm instance, no raw inputs.
//! Only the exported symbol attributes require the unsafe-code allowance.
#![cfg(not(any(feature = "valve-player", feature = "folded-player")))]
use super::*;
use crate::{Voice,CELLS,BLOCK};
use std::cell::RefCell;
const PACKET:usize=3*BLOCK+6+96+player::OBSERVATIONS+41;
struct Live {
    person: player::Player,
    packet: [f32;PACKET],
    cursor: usize,
}
thread_local! {
    static LIVE:RefCell<Option<Live>>=const {RefCell::new(None)};
}

#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub extern "C" fn duduk_open()->usize{
    let Ok(voice)=Voice::build::<false>(duduk_setup(DUDUK_LOW)) else {return 0};
    let Ok(person)=player::Player::new(voice,Some(1.)) else {return 0};
    LIVE.with_borrow_mut(|l|*l=Some(Live{person,packet:[0.;PACKET],cursor:0}));
    BLOCK
}

#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub extern "C" fn duduk_bridle(free_gap_um: f64) -> u32 {
    LIVE.with_borrow_mut(|live| {
        u32::from(live.as_mut().is_some_and(|v| v.person.set_bridle(free_gap_um / 1e6).is_ok()))
    })
}

#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub extern "C" fn duduk_rest(seconds:f64)->u32{
    LIVE.with_borrow_mut(|live|u32::from(live.as_mut().is_some_and(|v|
        v.cursor==0 && v.person.rest(seconds).is_ok()
    )))
}

#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub extern "C" fn duduk_play(mask:u32,pa:f64,gap_um:f64,support:f64,tongue:f64,shade:f64)->*const f32{
    duduk_span(0,BLOCK,mask,pa,gap_um,support,tongue,shade,0.,0.,0.)
}

/// Append [start, end) to the current 128-frame block. Only the call
/// ending at BLOCK publishes a complete block and its final observations.
/// Reject missing or overlapping frames before changing the player's pose.
/// The three additional muscle commands are fractions, as in Player::breathe.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub extern "C" fn duduk_span(
    start:usize,end:usize,mask:u32,pa:f64,gap_um:f64,support:f64,tongue:f64,shade:f64,
    cheeks:f64,seal:f64,inhale:f64,
)->*const f32{
    LIVE.with_borrow_mut(|l|{
        let Live{person,packet,cursor}=l.as_mut()?;
        if start!=*cursor || end<=start || end>BLOCK{return None;}
        if ![support,shade,cheeks,seal,inhale].iter().all(|x|(0.0..=1.0).contains(x)){return None;}
        // Hole zero is nearest the reed. Shade the first open pad in the
        // chart, including the extension key. A closed tube has no such pad.
        let partial=if shade==1.{None}
            else if mask!=0{Some((mask.trailing_zeros() as usize,shade))}
            else{return None};
        person.command(mask,pa,gap_um*1e-6,tongue,support,partial).ok()?;
        person.breathe([cheeks,seal,inhale]).ok()?;
        for n in start..end{
            let s=person.advance::<false>().ok()?;
            packet[n]=(s.microphone/2.) as f32;
            packet[BLOCK+n]=s.inlet as f32;
            packet[2*BLOCK+n]=(s.reed.gap*1e6) as f32;
            if n+1==BLOCK{
                let v=&person.voice;
                let r=s.reed;
                let [_,_,_,rest,load,_]=v.section(r.gap);
                packet[3*BLOCK..3*BLOCK+6].copy_from_slice(&[r.gap*1e6,r.velocity,s.inlet,r.jet*1e6,r.contact*1000.,s.mouth].map(|x|x as f32));
                let row=&mut packet[3*BLOCK+6..];
                row[..8].copy_from_slice(&[s.breath,rest*1e6,load,r.swept*1e6,r.pressure_force,r.spring,r.damping,r.tongue].map(|x|x as f32));
                row[8..11].copy_from_slice(&s.power.map(|p|p as f32));
                for i in 0..10{
                    row[11+i]=v.lifts()[i] as f32;
                    row[21+i]=(v.outlet(i)*1e6) as f32;
                }
                row[31]=(s.bell_flow*1e6) as f32;
                for i in 0..32{
                    row[32+i]=v.pressure((i*CELLS+15)/31) as f32;
                    row[64+i]=(v.axial_flow((i*(CELLS-1)+15)/31)*1e6) as f32;
                }
                let end=96+player::OBSERVATIONS;
                row[96..end].copy_from_slice(&person.observe());
                let tract=v.airway();
                row[end]=(tract.glottis_flow_m3_s*1e6) as f32;
                for (out,(_,p)) in row[end+1..].iter_mut().zip(tract.oral()){*out=p as f32;}
            }
        }
        *cursor=if end==BLOCK {0} else {end};
        Some(packet.as_ptr())
    }).unwrap_or(std::ptr::null())
}
