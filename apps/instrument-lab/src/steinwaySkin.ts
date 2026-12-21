// The pianist presses down onto flat, moving surfaces. The webs, palm,
// knuckle pads and fingers form one continuous mesh. Every ring lives in
// a local bone frame, so neither a seek nor a change of hand can flip it.
import {Vector3 as V} from "three";
import type {DigitChain,Hand} from "./celloAnatomy";
import type {Surface} from "./celloHands";
import {up,v,tau} from "./steinwayCraft";
import {clamp} from "./steinwayTrace";

const axis=(a:V,b:V)=>b.clone().sub(a).normalize();
const mix=(a:V,b:V,t:number)=>a.clone().lerp(b,t);
const cross=(a:V,b:V,s=1)=>v().crossVectors(a,b).normalize().multiplyScalar(s);
const near=(t:number,c:number,b:number)=>Math.exp(-(((t-c)/b)**2));
const tone=0xc07e60;
const width=32;
const arc=tau/width;
const half=width/2;
const rim=46;
const co=Array.from({length:width},(_,i)=>Math.cos(i*arc));
const si=Array.from({length:width},(_,i)=>Math.sin(i*arc));

function ray(c:DigitChain,s:number,i:number,centre:V,radii:number[],pad:number){
  const {origin:a,pip:b,dip:d}=c;
  const thumb=i===4;
  const directions=[axis(a,b),axis(b,d),axis(d,centre)];
  // Flexion lies in one plane. Its normal is well defined even for a
  // completely straight finger, using the free yaw in that limit.
  const across=c.across;
  const e=c.tip;
  function frame(dir:V,t:number){
    const u=across.clone();
    // Axial rotation about the thumb. The little finger turns slightly
    // inwards as it closes round a chord.
    const rotation=thumb?-.95:.024*(i-1.5)*c.probe.angles[1];
    u.applyAxisAngle(dir,s*t*rotation);
    return {u,h:cross(u,dir,s)};
  }
  return {c,a,b,d,e,centre,directions,frame,thumb,r:radii.map(q=>q*.001),pad:pad*.001};
}
type Ray=ReturnType<typeof ray>;
type Slice={p:V;u:V;h:V;w:number;r:number;groove:number;head:number;t:number};

// Tangent sections around each flexion joint. On the outside of the
// bend the skin spans a longer arc. The inside shortens into two folds.
function sections(f:Ray){
  const {a,b,d,centre,directions,frame,thumb,r,pad}=f;
  const [l,m,n]=directions as [V,V,V];
  const rows:Slice[]=[];
  const add=(p:V,t:V,w:number,h:number,roll=1,head=0,groove=0)=>{
    rows.push({p,...frame(t,roll),w,r:h,groove,head,t:0});
  };
  const base=r[1]!,tip=r[2]!;
  const diam=b.distanceTo(d);
  const mid=Math.min(.41*diam,base*1.42);
  const distal=Math.min(.39*diam,tip*1.32);
  add(mix(a,b,thumb?.55:.36),l,base*(thumb?1.13:1.05),base*(thumb?1.18:1.12),.76);
  add(mix(a,b,thumb?.63:.49),l,base*.996,base*(thumb?1.06:1.04),.88);
  function flex(p:V,from:V,to:V,len:number,r:number){
    const u=p.clone().addScaledVector(from,-len),v=p.clone().addScaledVector(to,len);
    for(const t of [0,.13,.24,.31,.35,.39,.43,.46,.49,.52,.55,.59,.64,.72,.86,1]){
      const middle=near(t,.5,.328);
      const q=mix(mix(u,p,t),mix(p,v,t),t);
      const dir=mix(from,to,t).normalize();
      const crease=.56*near(t,.35,.025)+near(t,.49,.026)+.58*near(t,.59,.026);
      add(q,dir,r*(.954+.087*middle),r*(.94+.017*middle),1,middle,crease);
    }
  }
  flex(b,l,m,mid,base);
  add(mix(b,d,.5),m,.902*base,.939*base);
  flex(d,m,n,distal,tip);
  // The distal sphere's centre, not the end of the nail, is the
  // kinematic endpoint. Sweep the pulp round that point.
  const length=d.distanceTo(centre);
  const start=rows.length;
  for(const t of [.487,.533,.59,.63,.69,.74,.78,.836,.89,.94,.973,1]){
    const scale=near(t,.88,.29);
    add(mix(d,centre,t),n,(1-scale)*tip*.934+scale*pad*1.035,
        (1-scale)*tip*.94+scale*pad);
  }
  for(let i=1;i<=12;i++){
    const t=1.569*i/12;
    add(centre.clone().addScaledVector(n,pad*Math.sin(t)),n,pad*1.035*Math.cos(t),pad*Math.cos(t));
  }
  for(let j=start;j<rows.length;j++)rows[j]!.t=1+rows[j]!.p.clone().sub(centre).dot(n)/length;
  return rows;
}

function finger(skin:Surface,nails:Surface,base:number[],f:Ray,sign:number,phase=0){
  const {c,thumb,pad}=f;
  let previous=base;
  const samples=sections(f);
  const point=v();
  const depth=c.probe.depth, load=c.probe.force;
  const on=load>0;
  const stain=load/(load+5);
  const offset=Math.sin(phase),turn=Math.cos(phase);
  for(const {p,u,h,w,r,groove,head,t} of samples){
    const loop=[];
    for(let j=0;j<width;j++){
      const x=si[j]!*offset-co[j]!*turn, y=si[j]!*turn+co[j]!*offset;
      const palmar=Math.max(0,-y),dorsal=Math.max(0,y);
      const fold=(palmar**3+.45*dorsal**4)*groove;
      const ridge=head*(.122*dorsal+.034*(1-x*x));
      const padRoll=t>0?near(t,.988,.24):0;
      const nailBed=padRoll*dorsal*dorsal;
      const height=y*(1-.05*fold)+ridge-.051*palmar*palmar*(1-head)
                  +.041*nailBed*x*x-.065*nailBed;
      point.copy(p).addScaledVector(u,w*x*(1+.041*head+.028*nailBed))
        .addScaledVector(h,r*height);
      // Project only the pressed pad onto its key, and carry displaced
      // tissue outwards in the tangent plane of the loaded skin.
      let contact=0;
      if(t && on){
        const n=c.normal;
        const dz=point.dot(n)-c.contact.dot(n);
        contact=clamp((dz+.004)/.004,0,1);
        const spread=depth*contact*.25*x;
        point.addScaledVector(u,spread).addScaledVector(n,-Math.max(0,dz+u.dot(n)*spread));
      }
      const blush=.53*head+.22*palmar+.29*padRoll-.34*stain*contact;
      const shade=(1+.025*y-.041*x*x-.17*fold-.042*groove*head+.09*stain*contact);
      loop.push(skin.vertex(point,shade,blush,tone));
    }
    skin.join(previous,loop,sign<0);
    previous=loop;
  }
  // Seat the keratin plate in the same distal sections as the nail
  // bed. Turn its rims in, with a short, pale projecting free edge.
  const mid=f.directions[2]!,{u,h}=f.frame(mid,1);
  let last:number[]|undefined;
  for(const [t,b,offset,shade] of [
    [.545,.22,-.35,.78],[.569,.43,.046,.86],[.589,.56,.245,.9],
    [.637,.64,.296,1.02],[.7,.683,.318,.98],[.83,.701,.36,.99],[.91,.712,.36,1],
    [.988,.709,.362,1.01],[1.045,.688,.381,1.03],[1.054,.682,.394,1.14],
    [1.082,.614,.37,1.18],[1.116,.416,.12,1.18],[1.119,.354,-.137,1]] as const){
    const loop=[];
    for(let j=0;j<24;j++){
      const y=Math.sin(j*tau/24),x=Math.cos(j*tau/24);
      const delta=(thumb?.028:.04)*x*x*(t<.8?1:-1);
      const z=t+delta;
      const a=clamp((z-1)*f.centre.distanceTo(f.d)/pad,0,1);
      const depth=pad*Math.sqrt(1-a*a);
      const ratio=near(z,.988,.24);
      const q=1-.065*ratio;
      const rise=depth*(q-.28*x*x-.026*x**4)+.001*offset
        +.00017*y-(y<0?.00074*y*y:0)-.00036*x**6;
      point.copy(f.d).lerp(f.centre,z).addScaledVector(u,x*b*pad)
        .addScaledVector(h,rise);
      if(on)point.addScaledVector(c.normal,-Math.max(0,point.dot(c.normal)-c.contact.dot(c.normal)));
      loop.push(nails.vertex(point,shade*(1-.07*x*x),0,t>=1.054?0xf2cbb4:t<.7?0xeab4a3:0xe2a296));
    }
    if(last)nails.join(last,loop,sign>0);
    last=loop;
  }
}

// Build outwards from the wrist. Each top vertex has a corresponding
// one on the palm. The radial seam opens into the thumb as the wrist
// widens, and the distal row branches into four separate finger loops.
export function keyHand(skin:Surface,nails:Surface,hand:Hand,centres:V[],sign:number,
                        radii:number[][],pads:number[]){
  const {wrist,elbow}=hand;
  const rays=hand.digits.map((c,i)=>{
    const k=(i+1)%5;
    return ray(c,sign,i,centres[i]!,radii[k]!,pads[k]!);
  });
  const thumb=rays[4]!;
  const palm=mix(rays[1]!.a,rays[2]!.a,.5);
  const forward=axis(wrist,palm),ulnar=cross(forward,up,sign);
  const top=cross(ulnar,forward,sign);
  const start=skin.mark(),nailStart=nails.mark();
  const rows:number[][]=[];
  const arm=axis(elbow,wrist);
  const attachment=9,cut=-5;
  const tendons=rays.slice(0,4).map(f=>({
    offset:f.a.clone().sub(palm).dot(ulnar), tension:f.c.probe.pulls[2]!
  }));
  const p=v();
  for(const [t,w,h,fold] of [
    [-.72,44,36,0],[-.57,39,32,0],[-.43,36,30,0],[-.26,31,24,0],
    [-.14,28,21,0],[-.092,27,19,0],[-.06,26,18,0],[-.04,26,18,1],[-.012,26,18,0],
    [.025,26.6,18.4,0],[.06,27.1,18.6,.96],[.095,28,18.8,0],[.18,30.4,19,0],
    [.263,32,19.4,0],[.36,34.4,19,0],[.438,36,18.1,0],[.52,37.4,17.4,0],
    [.6,38.2,16.7,0],[.679,39.3,16.1,0],[.746,40,15.8,0]
  ] as const){
    const middle=t<0?mix(wrist,elbow,-t):mix(wrist,palm,t);
    const tangent=mix(arm,forward,clamp((t+.16)/.46,0,1)).normalize();
    const side=ulnar.clone().addScaledVector(tangent,-tangent.dot(ulnar)).normalize();
    const normal=cross(side,tangent,sign);
    const row=[];
    for(let j=0;j<2*rim;j++){
      const angle=j*Math.PI/rim,u=-Math.cos(angle),b=Math.sin(angle);
      const pos=w*u;
      const arch=Math.max(0,t)*(3.3-6.8*u*u-2.7*u);
      const thenar=near(t,.42,.316)*near(u,-.63,.42);
      const hypothenar=near(t,.43,.44)*near(u,.682,.32);
      const lower=Math.max(0,-b),dorsal=Math.max(0,b);
      // Longitudinal channels run over the carpus and spread to the
      // metacarpal heads. Volarly, model the two eminences separately.
      let relief=0;
      if(dorsal){
        for(const q of tendons){
          const x=q.offset*(.403+.597*clamp(t,0,1));
          relief+=(1.03+1.01*q.tension/(q.tension+2.5))*near(pos,x,3.2)*near(t,.56,.58);
        }
      }
      const pisiform=near(u,.87,.19)*near(t,-.028,.09);
      const across=pos-thenar*4.7+hypothenar*.9+pisiform*1.63;
      const z=h*b+arch-thenar*(4.7+3.2*lower)-3.35*hypothenar*lower
              +dorsal*relief+.46*fold*lower;
      p.copy(middle).addScaledVector(side,across*.001).addScaledVector(normal,z*.001);
      row.push(skin.vertex(p,(1+.044*b-.058*u*u+.035*relief)*(1-.13*fold*lower),
        .23*thenar+.21*hypothenar-.08*relief+.1*pisiform,tone));
    }
    if(rows.length)skin.join(rows[rows.length-1]!,row,sign<0,rows.length>attachment?cut:undefined);
    rows.push(row);
  }
  const at=(i:number,j:number)=>rows[i]![(j+rim*2)%(rim*2)]!;
  const hole:number[]=[];
  for(let j=cut;j<cut+6;j++)hole.push(at(attachment,j));
  for(let i=0;i<10;i++)hole.push(at(attachment+i,cut+6));
  for(let j=cut+6;j>cut;j--)hole.push(at(attachment+10,j));
  for(let i=10;i>0;i--)hole.push(at(attachment+i,cut));
  // Match all boundary points to one continuously rotating thumb frame.
  // A fixed index cut creates a twist when the thumb passes underneath.
  const dir=thumb.directions[0]!;
  const {u,h}=thumb.frame(dir,.68);
  const bulb=mix(thumb.a,thumb.b,.46);
  let cos=0,sin=0;
  for(let j=0;j<width;j++){
    const delta=skin.at(hole[j]!).sub(bulb);
    const x=-delta.dot(u),y=delta.dot(h);
    cos+=x*co[j]!+y*si[j]!;
    sin+=y*co[j]!-x*si[j]!;
  }
  const phase=Math.atan2(sin,cos);
  let previous=hole;
  for(const t of [.22,.48,.73,1]){
    const row=[];
    for(let j=0;j<width;j++){
      const x=-Math.cos(phase+j*arc),y=Math.sin(phase+j*arc);
      const a=skin.at(hole[j]!);
      const b=bulb.clone().addScaledVector(u,.0133*x).addScaledVector(h,.0137*y);
      // The first dorsal interosseous runs to the radial MCP of the
      // index. Carry that web out along the first metacarpal as it opens.
      const web=near(j,19,4.2)*Math.sin(Math.PI*t);
      p.copy(a).lerp(b,t).addScaledVector(forward,.009*web)
        .addScaledVector(top,-.003*Math.sin(Math.PI*t)*Math.max(0,-y));
      row.push(skin.vertex(p,.97-.072*web,.24,tone));
    }
    skin.join(previous,row,sign<0);
    previous=row;
  }
  const thumbLoop=previous;

  const loops=Array.from({length:4},()=>new Array<number>(width));
  const startAt=[0,13,23,33],endAt=[13,23,33,46];
  const last=rows[rows.length-1]!;
  previous=last;
  for(const [distance,turn,sideMix,bulge,blend] of [
    [-.015,.055,.12,1.45,.72],[-.01,.083,.21,1.395,.57],[-.005,.18,.32,1.35,.36],
    [.0,.39,.51,1.27,.16],[.005,.66,.72,1.17,.05],[.009,.87,.89,1.084,0]
  ] as const){
    const row=[];
    for(let j=0;j<2*rim;j++){
      const dorsal=j<=rim, index=dorsal?j:2*rim-j;
      const i=index<=13?0:index<=23?1:index<=33?2:3;
      const seam=i<3 && index===endAt[i]!;
      const k=index-startAt[i]!+(i?3:0);
      function place(index:number,sector:number){
        const f=rays[index]!;
        const dir=f.directions[0]!;
        const {u,h}=f.frame(dir,.35);
        const normal=mix(top,h,turn).normalize();
        const side=mix(ulnar,u,sideMix).normalize();
        const x=-co[sector]!,y=si[sector]!;
        const r=f.r[0]!;
        const head=near(distance,-.002,.008);
        const y1=(dorsal?1:-1)*Math.pow(y,.67+.31*turn);
        const flare=(.57*head+1.1*near(distance,-.01,.01))*.001;
        const boss=dorsal?.0017*head*near(x,0,.52):-.0016*head;
        return f.a.clone().addScaledVector(mix(forward,dir,turn).normalize(),distance)
          .addScaledVector(side,x*(r+flare))
          .addScaledVector(normal,bulge*r*y1+boss);
      }
      const a=place(i,k);
      if(seam)a.lerp(place(i+1,3),.5).addScaledVector(forward,.002*turn);
      a.lerp(skin.at(last[j]!).addScaledVector(forward,distance+.021),blend);
      const id=skin.vertex(a,(dorsal?1.03:.963)*(seam?.882:1),.41*near(distance,0,.008),tone);
      row.push(id);
      loops[i]![(dorsal?k:width-k)%width]=id;
      if(seam)loops[i+1]![dorsal?3:width-3]=id;
    }
    skin.join(previous,row,sign<0);
    previous=row;
  }
  for(let i=0;i<3;i++){
    const a=skin.at(loops[i]![13]!),b=skin.at(loops[i]![19]!);
    for(let k=-2;k<=2;k++){
      const p=mix(a,b,(k+3)/6).addScaledVector(forward,.003-.00039*k*k);
      const id=skin.vertex(p,.719-.03*k,.25,tone);
      loops[i]![half+k]=id;
      loops[i+1]![(width-k)%width]=id;
    }
  }
  const end=skin.mark();
  for(let i=0;i<4;i++)finger(skin,nails,loops[i]!,rays[i]!,sign);
  finger(skin,nails,thumbLoop,thumb,sign,phase);
  skin.smooth(start,end.v);
  nails.smooth(nailStart,nailStart.v);
}

// Landmarks are drawn from the very same control paths as the sheaths.
const tendonPaths=new WeakMap<DigitChain,{extensor:V;flexor:V}>();
export const tendonPoints=(digit:DigitChain)=>tendonPaths.get(digit);

// Guide tendons on both sides of the joints. The deep flexor inserts
// distally, the superficialis divides on the middle phalanx. The extensor
// expansion has a central slip and two lateral bands. The thumb has its
// own pair of extensors and a single long flexor.
export function handTendons(surface:Surface,hand:Hand,centres:V[],sign:number,
                            radii:number[][],pads:number[]){
  const {wrist,elbow,digits}=hand;
  const palm=mix(digits[1]!.origin,digits[2]!.origin,.5);
  const across=cross(axis(wrist,palm),up,sign);
  const forearm=axis(elbow,wrist);
  const back=cross(across,forearm,sign);
  type Path=[V,number,number,number][];
  // Cut the corners of the pulley polygon. Each new pair stays in the
  // segment between two guides, including at an almost closed knuckle.
  // Keep the actual attachment and insertion fixed at each refinement.
  function round(curve:Path):Path{
    const arc:Path=[curve[0]!];
    for(let i=1;i<curve.length;i++){
      const [a,r,h,c]=curve[i-1]!,[b,w,d,l]=curve[i]!;
      for(const t of [.25,.75]){
        arc.push([mix(a,b,t),r+(w-r)*t,h+(d-h)*t,c+(l-c)*t]);
      }
    }
    arc.push(curve[curve.length-1]!);
    return arc;
  }
  const plus=(from:V,r:number,t:number)=>from.clone().addScaledVector(across,r).addScaledVector(back,t);
  for(const [i,digit] of digits.entries()){
    const index=(i+1)%5;
    const f=ray(digit,sign,i,centres[i]!,radii[index]!,pads[index]!);
    const {a,b,d,centre,thumb,frame}=f;
    const [l,m,n]=f.directions as [V,V,V];
    const s=frame(l,.8).u;
    const carpus=plus(wrist,thumb?-.022:.012*(i-1.5),0);
    const base=mix(carpus,palm,.208);
    const metacarpal=axis(base,a);
    const tunnel=(thumb?-2.:i-1.5)*.0065;
    const {depth,pulls,force}=digit.probe;
    const fat=f.pad;
    const wrap=(t:V,k:number,h:number,shift:number)=>{
      const {u,h:radial}=frame(t,1);
      return u.multiplyScalar(shift).addScaledVector(radial,h*f.r[k]!);
    };
    function strand(palmar:boolean,insertion:"distal"|"middle"|"split",band:number){
      const load=pulls[palmar?0:2]??0;
      const taut=load/(load+14);
      const light=.9+.29*taut;
      const split=insertion==="split";
      const radius=band?(thumb?.001:.00073):palmar?.00112:.0014;
      const h=palmar?(split?-.906:-.664):.73;
      const end=insertion==="distal";
      const path:Path=[];
      const knot=(q:V,w=1,d=1)=>path.push([q,radius*w,radius*d,light]);
      const guide=(q:V,t:V,j:number,r:number,shift=0,w=1)=>
        knot(q.clone().add(wrap(t,j,r,shift)),w,palmar?1:.67);
      if(!band||thumb){
        const guideAt=(i:number)=>plus(wrist,(tunnel-band*.007)*(1+i*.44),h*(.014+.004*i)).addScaledVector(forearm,-i*.113);
        knot(guideAt(1),1.47,1);
        knot(guideAt(.51),1.19,.88);
        knot(guideAt(.16));
        knot(guideAt(0));
        knot(plus(base,-band*.005,h*.015));
        if(!thumb)guide(mix(base,a,.61),metacarpal,0,h*1.2,0,1.51);
      }
      const joint=(p:V,from:V,to:V,j:number,r:number,move:number)=>{
        // A tangent fillet outside the knuckle and a pulley inside it.
        const span=f.r[j]!;
        if(palmar){
          guide(p.clone().addScaledVector(from,-span*.9),from,j,r,move,1.18);
          guide(p,mix(from,to,.5).normalize(),j,r*.96,move,1.06);
          guide(p.clone().addScaledVector(to,span*.95),to,j,r,move,1.11);
        }else{
          for(const t of [0,.23,.5,.77,1])
            guide(p,mix(from,to,t).normalize(),j,r,move,band?1.09:1.63);
        }
      };
      if(!thumb&&!band)joint(a,metacarpal,l,0,h*1.1,0);
      else if(thumb)guide(a,l,0,h,-band*.005);
      // The superficial flexor shares the tunnel with the deep one.
      // At the proximal phalanx two slips part to admit the deep tendon.
      if(split){
        guide(mix(a,b,.21),l,1,h);
        guide(mix(a,b,.37),l,1,h);
        surface.tube(round(round(path)),s,0xf1a551,10);
        return path.at(-1)![0];
      }
      if(!band||thumb)guide(mix(a,b,.5),l,1,h*.954,thumb?-band*.004:0,1.18);
      else{
        guide(mix(a,b,.37),l,1,palmar?-.906:h);
        guide(mix(a,b,.56),l,1,palmar?-.86:h,.002*band);
      }
      const offset=band*(thumb?-.003:.00365);
      joint(b,l,m,1,h*(band?.7:1),offset);
      guide(mix(b,d,end?.4:palmar?.38:.115),m,2,h*(band?.655:.92),offset);
      const landmark=path[path.length-(palmar?1:4)]![0];
      if(end){
        joint(d,m,n,2,h*.88,offset*.69);
        guide(mix(d,centre,.22),n,3,h*.61,offset*.34,1.18);
        guide(mix(d,centre,.34),n,3,h*.34,0,1.05);
      }else if(palmar){
        guide(mix(b,d,.58),m,2,h*.53,offset,.93);
        guide(mix(b,d,.63),m,2,h*.39,offset*.96,.73);
      }else{
        // Central slip at the base of the middle phalanx. On the
        // thumb this is the short extensor at the proximal phalanx.
        guide(mix(b,d,.18),m,2,h*.53,offset*.55,1.26);
      }
      const colour=palmar?(band?0xf1a551:0xce4d39):(band?0x599aaf:0x58cec3);
      surface.tube(round(round(path)),s,colour,10);
      return landmark;
    }
    const flexor=strand(true,"distal",0);
    const extensor=strand(false,thumb?"distal":"middle",0);
    tendonPaths.set(digit,{flexor,extensor});
    if(thumb){
      strand(false,"middle",1);
    }else{
      strand(true,"split",0);
      for(const side of [-1,1]){
        strand(true,"middle",side);
        strand(false,"distal",side);
      }
    }
    const station=frame(n,1);
    const pad:Path=[];
    // Fat surrounds the bony tuft. Constrain its base to the actual
    // plane of bearing and leave the outer skin's share of the dent.
    const run=centre.distanceTo(d);
    for(let j=0;j<=20;j++){
      const t=j/20,close=Math.sin(t*Math.PI);
      const tip=t>.69?Math.sqrt(Math.max(0,1-((t-.69)/.31)**2)):1;
      const taper=clamp(t*5,0,1)*(.46+.54*Math.sin(.72*t*Math.PI));
      const w=Math.max(.00004,tip*taper*(fat*.945+depth*.18));
      const p=mix(d,centre,.09+t*(.91+fat/run))
        .addScaledVector(station.h,-fat*close*(.57-.4*t));
      pad.push([p,w,w*(.61+.31*t),.87+.13*t+force/(force+12)*.15]);
    }
    surface.tube(pad,station.u,0xe9a343,18,force>0?digit:undefined);
  }
}
