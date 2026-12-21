//! Stream a player score at the control clock. Each row gives the number
//! of frames, open mask, pressure (Pa), rest gap (µm), tongue (N), lip
//! support, hole to shade (zero based) and its fractional travel.
//! Optional final three controls request cheek inflation, posterior
//! tongue closure and nasal inspiration.
use fs_wind_live::{profile::*,room::*,CELLS,SAMPLE_RATE};
use std::{fs::File,path::Path};
use std::io::{self,Write,BufWriter};

fn file(dir:&Path,name:&str)->BufWriter<File>{
    BufWriter::with_capacity(1024*1024,File::create_new(dir.join(name)).unwrap())
}

fn room(dir:&Path,p:&Profile,space:&str){
    let mut f=file(dir,"room.f32");
    let mut spec=RoomSpec::small_club();
    spec.scatter_sigma=0.;
    // Four estimates, fixed listener and outlet positions in every one.
    // A side wall coefficient of zero removes its entire image family.
    let (size,walls)=match space{
        "recital"=>([8.6,12.7,5.7],[[0.84_f64.sqrt();2],[0.84_f64.sqrt();2],[0.90_f64.sqrt(),0.78_f64.sqrt()]]),
        "stage"=>([14.,18.,7.],[[0.,0.],[0.62,0.],[0.95,0.48]]),
        "hall"=>([14.4,22.1,8.7],[[0.92,0.94],[0.88,0.77],[0.91,0.89]]),
        "studio"=>([7.,7.,3.6],[[0.64,0.70],[0.65,0.52],[0.83,0.59]]),
        _=>panic!("expected recital, stage, hall or studio")
    };
    spec.size_m=size;
    spec.wall_reflection=walls;
    spec.provenance=format!("estimated {space}");
    let mut geo=file(dir,"shape.tsv");
    for h in &p.holes[..p.ports] {
        writeln!(geo,"{}\t{}\t{}\t{}\t{}",h.x,h.radius,h.chimney,h.bore,h.azimuth).unwrap();
    }
    writeln!(geo,"{}\t{}\t0\t0\t0",p.length,p.pieces[0].r1).unwrap();
    // x along the instrument, y towards the audience. Keep the three
    // close pairs and move a fourth down the centre line of the hall.
    let mut dry=file(dir,"direct.f32");
    let mut audience=file(dir,"audience.f32");
    let back=8.75_f64.min(size[1]-0.5);
    let pairs=[(-1.,3.9),(0.,3.9),(1.,3.9),(0.,back)];
    for (pair,(seat,depth)) in pairs.into_iter().enumerate() {
        let output=if pair==3{&mut audience}else{&mut f};
        for ear in [-0.085,0.085] {
            let mic=MicPlacement{position_m:[4.3+seat+ear,depth,1.35],polar:MicPolar::omni()};
            // Same order as flow.f32. The last path starts at the
            // player's face, modelled as compact at the reed tip.
            for i in 0..p.ports+2{
                let [x,y,z]=if i<p.ports{p.holes[i].centre()}
                    else if i==p.ports{[p.length,0.,0.]}else{[0.;3]};
                let source=SourcePlacement{position_m:[4.3+x-p.length/2.,2.75+y,1.18+z],directivity:None};
                let ir=compute_room_impulse(&spec,source,mic,SAMPLE_RATE as u32,7).unwrap();
                let mut response=ir.reflected_ir;
                if pair==1{
                    for value in ir.direct_ir.iter().copied().chain(std::iter::repeat(0.)).take(response.len()){
                        dry.write_all(&(value as f32).to_le_bytes()).unwrap();
                    }
                }
                for (r,d) in response.iter_mut().zip(ir.direct_ir){*r+=d;}
                for r in response{output.write_all(&(r as f32).to_le_bytes()).unwrap();}
            }
        }
    }
}

fn main() {
    let mut args=std::env::args().skip(1);
    let version=args.next().expect("expected an instrument");
    let card=match version.as_str() {
        "low"=>DUDUK_LOW, "gold"=>DUDUK_GOLD,"a"=>DUDUK,
        _=>panic!("expected low, a or gold")
    };
    let mut player=duduk_player(card).unwrap();
    let mut capture=args.next().map(|s|{
        let dir=Path::new(&s);
        writeln!(file(dir,"instrument.txt"),"{version}").unwrap();
        let mut anatomy=file(dir,"grip.tsv");
        for joint in player.skeleton(){
            for value in joint{write!(anatomy,"{value}\t").unwrap();}
            writeln!(anatomy).unwrap();
        }
        let v=&mut player.voice;
        room(dir,&v.geometry,args.next().as_deref().unwrap_or("hall"));
        v.observe_outlets();
        let load=v.airway();
        let mut profile=file(dir,"vocal.tsv");
        writeln!(profile,"{}\t{}\t{}",load.length_m,load.lower_length_m,load.glottis_area_m2).unwrap();
        for (a,_) in load.oral(){writeln!(profile,"{a}").unwrap();}
        (file(dir,"flow.f32"),file(dir,"tip.f32"),file(dir,"bore.f32"),file(dir,"oral.f32"),file(dir,"player.f32"))
    });
    let mut frame=0usize;
    let mut out=BufWriter::new(io::stdout().lock());
    for row in io::stdin().lines() {
        let p:Vec<f64>=row.unwrap().split_whitespace().map(|s|s.parse().unwrap()).collect();
        if p.is_empty(){assert!(capture.is_none());player=duduk_player(card).unwrap();continue}
        assert!(matches!(p.len(),8|11));
        assert!(p.iter().all(|x|x.is_finite())&&p[0].fract()==0.&&(1.0..=48000.).contains(&p[0]));
        assert!(p[1].fract()==0.&&(0.0..=1023.).contains(&p[1]));
        assert!(p[6].fract()==0.&&(-1.0..=9.).contains(&p[6]));
        player.command(p[1] as u32,p[2],p[3]*1e-6,p[4],p[5],
            (p[6]>=0.).then_some((p[6] as usize,p[7]))).unwrap();
        player.breathe(if p.len()==11 {[p[8],p[9],p[10]]}else{[0.;3]}).unwrap();
        for _ in 0..p[0] as usize {
            let s=player.sample().unwrap_or_else(|e|panic!("frame {frame}: {e:?}"));
            if let Some((flux,tip,bore,oral,grip))=&mut capture{
                let v=&player.voice;
                if frame.is_multiple_of(96){
                    for value in player.observe(){grip.write_all(&value.to_le_bytes()).unwrap();}
                }
                let mut sources=[0.;11];
                v.sources(&mut sources);
                for q in sources{flux.write_all(&(q as f32).to_le_bytes()).unwrap();}
                flux.write_all(&(player.nasal_source() as f32).to_le_bytes()).unwrap();
                let r=s.reed;
                for x in [r.gap*1e6,r.velocity,s.inlet,r.jet*1e6,r.contact*1000.,s.mouth]{
                    tip.write_all(&(x as f32).to_le_bytes()).unwrap();
                }
                if frame.is_multiple_of(48){
                    let [_,_,_,rest,support,_]=v.section(r.gap);
                    let mut row=[0.;96];
                    row[..11].copy_from_slice(&[s.breath,rest*1e6,support,r.swept*1e6,
                        r.pressure_force,r.spring,r.damping,r.tongue,s.power[0],s.power[1],s.power[2]]);
                    row[11..21].copy_from_slice(&v.lifts()[..10]);
                    for i in 0..11 {row[21+i]=sources[i]*1e6;}
                    for i in 0..32{
                        row[32+i]=v.pressure((i*CELLS+15)/31);
                        row[64+i]=v.axial_flow((i*(CELLS-1)+15)/31)*1e6;
                    }
                    for x in row {bore.write_all(&(x as f32).to_le_bytes()).unwrap();}
                    let tract=v.airway();
                    for x in std::iter::once(tract.glottis_flow_m3_s*1e6).chain(tract.oral().map(|(_,p)|p)){
                        oral.write_all(&(x as f32).to_le_bytes()).unwrap();
                    }
                }
            } else {out.write_all(&(s.microphone as f32).to_le_bytes()).unwrap();}
            frame+=1;
        }
    }
    if let Some((flux,tip,bore,oral,grip))=&mut capture{
        for f in [flux,tip,bore,oral,grip]{f.flush().expect("could not finish the capture")}
    }
    out.flush().expect("could not finish the microphone stream");
}
