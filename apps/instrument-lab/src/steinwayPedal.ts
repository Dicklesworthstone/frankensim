// Sustaining foot. The passive heel pivot, metatarsal travel and
// plantar compression use the same anatomical lever as concert_action.
// The leather, leg and internal bone outlines are anatomical context.
import * as T from "three";
import {assemble, bead, group, line, loft, material, padShade, v, type Finishes} from "./steinwayCraft";
import {Surface} from "./celloHands";
import {ankleContour,dorsalContours,metatarsalRays,toeAxis,toeDorsum} from "./anatomy/foot.ts";
import {skinMaps} from "./anatomy/hand.js";
import {oxford} from "./steinwayOxford";
import {baseY,LEVER,PEDAL_AXIS,PEDAL_X,pedalAngle,pedalProfile} from "./steinwayCabinet";
import type {Frame} from "./steinwayTrace";
import type {Layer} from "./steinwayAnatomy";

const {clamp}=T.MathUtils;
const reach=.182,heel=baseY+.032;
const rise=PEDAL_AXIS.y+.011+.011-heel;
const rear=PEDAL_AXIS.z+LEVER+reach;

export function plantar(dip:number){
  const r=Math.hypot(rise,reach);
  return Math.asin(clamp((rise-dip)/r,-1,1))-Math.atan2(rise,reach);
}

// Unloaded foot frame. Distances along the last are measured towards
// the toes. The plantar pad sits 11 mm below the metatarsal heads.
const ball=Math.sqrt(reach**2+rise**2-.021**2);
const raised=Math.atan2(rise,reach)+Math.atan2(.021,ball);
// The tissue trace measures vertical travel below the heads. The
// inclined shoe and skin instead bear on the tangent to the rolled
// crown. Project its highest point into the moving heel frame. Keep
// the simulated separation when the foot recoils off the pedal.
function soleDisplacement(angle:number,travel:number,dip:number){
  const delta=angle-pedalAngle(dip),c=Math.cos(delta),s=Math.sin(delta);
  let support=-Infinity;
  for(const [z,,top] of pedalProfile)support=Math.max(support,c*top+s*z);
  return heel-baseY+.001*support+(PEDAL_AXIS.y-heel+Math.max(0,dip-travel))*Math.cos(angle)
    +(PEDAL_AXIS.z-rear)*Math.sin(angle);
}
const ankle=v(0,.038,-.023),lateral=v(1),vertical=v(0,1);
const achillesSeat=v(0,.006,.021),heelGuide=v(0,.055,.008);
const dorsiflexorSeat=v(-.031,.006,-.108),instepGuide=v(-.011,.055,-.051);

// Transverse contours in the resting foot. Each row gives the distance
// forward, lateral offset, inferior and superior limits and half width
// in mm. The same sweep makes the tuber, necks and articular surfaces.
function tarsal(g:T.Group,bone:T.Material,rows:number[][]){
  const path=new T.CatmullRomCurve3(rows.map(([z,x,b,t])=>v(x!,(b!+t!)/2,-z!)));
  const size=new T.CatmullRomCurve3(rows.map(([z,,b,t,w])=>v(w!,(t!-b!)/2,-z!)));
  const n=(rows.length-1)*4,shell=loft(g,bone,n+1,32);
  for(let i=0;i<=n;i++){
    const p=path.getPoint(i/n).multiplyScalar(.001),r=size.getPoint(i/n);
    shell.ring(i,p,lateral.clone().negate(),vertical,.001*r.x,.001*r.y);
  }
  shell.finish();
}

function footBones(foot:T.Group){
  const bone=material(0xead7b0,.51),joint=material(0xa9cfca,.57);
  const strap=material(0xd7a85c),fascia=material(0xf0d2a6);
  const extension=material(0x65b7b4),flexion=material(0xcf6948);
  const skeleton=group(foot),soft=group(skeleton);
  // Metatarsal axes diverge in the transverse arch. The first ray
  // bears two sesamoids and has only two phalanges.
  const toes=metatarsalRays(ball,true);
  function shaft(g:T.Group,a:T.Vector3,b:T.Vector3,r:number,h:number,tuft=false){
    const axis=b.clone().sub(a).normalize();
    const normal=axis.clone().cross(lateral).normalize(),side=normal.clone().cross(axis);
    const profile=tuft?[[0,.01],[.038,.84],[.11,1.12],[.19,1.09],[.28,.91],[.45,.70],
      [.60,.71],[.76,.92],[.84,.97],[.91,.88],[.965,.57],[1,.01]] as const:
      [[0,.01],[.014,.93],[.045,1.19],[.085,1.24],[.136,1.13],[.21,.93],[.32,.75],
      [.53,.62],[.7,.65],[.79,.78],[.865,1.02],[.917,1.13],[.95,1.11],[.98,.83],[.995,.45],[1,.01]] as const;
    const link=loft(g,bone,profile.length,28);
    profile.forEach(([q,w],j)=>{
      const p=a.clone().lerp(b,q);
      p.y+=h*Math.sin(Math.PI*q);
      link.ring(j,p,side,normal,r*w,tuft?r*w*(.87-.41*q):r*w*1.08);
    });
    link.finish();
    return axis;
  }
  assemble(skeleton,g=>{
    // The talar dome sits under the ankle mortise. The calcaneus
    // extends laterally to the cuboid and back to the Achilles.
    tarsal(g,bone,[[-24,1,1,2,.1],[-21,1,-10,12,10],[-14,1,-14,16,16],[-5,1,-16,16,18],
      [9,2,-14,11,17],[21,4,-10,10,18],[31,5,-7,7,18],[40,10,-7,9,15],[48,13,-7,11,13],
      [52,14,-4,9,11],[53,14,1,2,.1]]);
    tarsal(g,bone,[[1,-1,17,18,.1],[6,-1,13,29,11],[14,-1,10,35,15],[25,0,9,37,17],
      [35,-1,9,34,18],[43,-5,7,29,14],[50,-9,5,28,14],[56,-10,6,26,14],[61,-10,14,15,.1]]);
    bead(g,joint,ankle,.017,.003,.015,24);
    tarsal(g,bone,[[56,-14,13,14,.1],[60,-14,7,25,17],[67,-13,2,29,21],[74,-12,3,28,21],
      [79,-11,6,26,19],[80,-11,15,16,.1]]);
    tarsal(g,bone,[[50,16,0,1,.1],[54,17,-7,10,12],[64,20,-10,14,12],
      [76,22,-9,13,13],[86,23,-9,12,13],[92,20,-6,10,9],[96,19,1,2,.1]]);
    for(const [x,y,z,w] of [[-23,11,109,10],[-7,14,102,6.5],[6,11,105,7]] as const)
      tarsal(g,bone,[[77,x,y,y+1,.1],[80,x,y-9,y+12,w*.89],[88,x,y-11,y+13,w],
        [z-2,x,y-10,y+9,w],[z,x,y-1,y,.1]]);
    for(const {tail,head,r,points,space} of toes){
      shaft(g,tail,head,r,.005);
      bead(g,joint,tail.clone().add(v(0,0,.0007)),r,r,.0018,20);
      for(let i=1;i<points.length;i++){
        const p=points[i-1]!,b=points[i]!,end=i===points.length-1;
        const a=p.clone().lerp(b,space/p.distanceTo(b));
        const w=r*(points.length===3?.99-.07*i:1-.14*i);
        const axis=shaft(g,a,b,w,i===1?.00065:.00019,end);
        const cap=bead(g,joint,p.clone().lerp(a,.5),w,w,space*.83,20);
        cap.quaternion.setFromUnitVectors(v(0,0,-1),axis);
      }
    }
    for(const dx of [-.004,.004])
      bead(g,bone,toes[0]!.head.clone().add(v(dx,-.010,.006)),.0038,.0034,.006,16);
  });
  // Extensor hallucis, extensor digitorum, flexor hallucis, flexor
  // digitorum. Each crosses the ankle separately. Only the latter two
  // run around the medial malleolus into the sole.
  const paths=[
    {seat:v(-.004,.047,-.058),guide:v(.005,.06,-.022),origin:v(.013,.216,-.008),mat:extension},
    {seat:v(.007,.044,-.06),guide:v(.016,.06,-.022),origin:v(.02,.33,-.009),mat:extension},
    {seat:v(-.020,.026,-.009),guide:v(-.016,.041,.015),origin:v(.016,.265,.016),mat:flexion},
    {seat:v(-.024,.025,-.016),guide:v(-.020,.041,.015),origin:v(-.01,.296,.011),mat:flexion}
  ];
  assemble(soft,g=>{
    for(const sign of [-1,1]){
      const side=.017*sign;
      line(g,strap,[v(side,.039,-.03),v(side*1.29,.023,-.041),v(side,.009,-.057)],.00235);
      line(g,strap,[v(side,.039,-.03),v(side*1.28,.016,-.022),v(side,.004,-.012)],.00255);
    }
    for(const [j,{tail,head,r,points}] of toes.entries()){
      const base=v(-.004,-.013,.006);
      line(g,fascia,[base,v(.37*tail.x,-.012,-.083),head.clone().add(v(0,-r-.003)),
        head.clone().add(v(0,-r,-.011))],.002,10,5);
      // The long tendons insert near the base of the last phalanx.
      const joints=points.slice(0,-1);
      const bridge=joints[joints.length-1]!.clone().lerp(points[points.length-1]!,.32);
      const along=(s:number)=>[...joints.map((p,i)=>p.clone().add(v(0,s*r*(1.3-.13*i)))),
        bridge.clone().add(v(0,s*r*.52))];
      const mid=tail.clone().lerp(head,.52);
      line(g,extension,[paths[j?1:0]!.seat,v(.64*tail.x,.034-.003*j,-.084),
        tail.clone().add(v(0,.013)),mid.clone().add(v(0,.013)),...along(1)],j?.00135:.0017,10,4);
      line(g,flexion,[paths[j?3:2]!.seat,v(j?-.021:-.017,.006,-.035),v(j?-.012:-.017,-.004,-.058),
        v(tail.x*.8,-.008,-.106),mid.clone().add(v(0,-.008)),...along(-1)],j?.00146:.00185,10,4);
      if(j)line(g,strap,[head,toes[j-1]!.head],.0026);
      for(const [i,p] of joints.entries())for(const k of [-1,1]){
        const u=p.clone().lerp(points[i+1]!,.35);
        const f=p.clone().add(v((1.06-.14*i)*k*r));
        u.x=f.x;
        line(g,strap,[f.clone().add(v(0,0,i?.003:.007)),f,u],i?.00087:.0013,6);
      }
    }
  });
  return {skeleton,soft,bone,joint,toes,paths};
}

// Outline the foot in the same calcaneus frame as the skeleton. The
// medial longitudinal arch lifts the sole locally, the transverse arch
// raises the instep. Keep the individual nails on the distal phalanges.
function surface(foot:T.Group,leg:T.Group,toes:ReturnType<typeof footBones>["toes"]){
  const bare=group(foot),skin=new Surface(bare,.52),tone=0xc58c73;
  const envelope=bare.children[0] as T.Mesh<T.BufferGeometry,T.MeshStandardMaterial>;
  Object.assign(envelope.material,skinMaps());
  const dorsum=dorsalContours(toes.map(ray=>ray.head));
  const profile=[[.392,1.041],[.435,.993],[.47,.983],[.49,.988],[.51,.997],[.53,1.003],
    [.546,1.008],[.563,1.01],[.579,1.009],[.595,1.005],[.611,.999],[.629,.99],
    [.647,.978],[.67,.959],[.7,.939],[.74,.934],[.785,.949],[.833,.968],[.881,.983],
    [.931,.982],[.973,.968],[1,.943],[1.032,.906],[1.06,.83],[1.086,.702],
    [1.104,.55],[1.119,.339],[1.126,.151],[1.128,.001]] as const;
  // Use the same interpolated width for the toe and the nail. Resolve
  // the small folds at both IP joints and the proximal nail margin.
  const width=(t:number)=>{
    const j=profile.findIndex(([u])=>u>=t);
    if(j<=0)return j===0?profile[0][1]:profile[profile.length-1]![1];
    const [u0,w0]=profile[j-1]!,[u1,w1]=profile[j]!;
    return T.MathUtils.lerp(w0,w1,(t-u0)/(u1-u0));
  };
  const levels=profile.flatMap(([u],j)=>{
    if(j===0)return [u];
    const a=profile[j-1]![0],n=Math.ceil((u-a)/.011);
    return Array.from({length:n},(_,i)=>T.MathUtils.lerp(a,u,(i+1)/n));
  });
  const digits=toes.map(({head,points,padRadius:r},j)=>{
    const end=points[points.length-1]!;
    const run=end.clone().sub(head);
    const x=vertical.clone().cross(run).normalize(),y=vertical;
    const centreline=toeAxis(points);
    const nail=toeDorsum(points,r);
    // The toe pad bridges over the dips either side of a joint. Its
    // fleshy underside flattens across the distal phalanx.
    const pad=(s:number)=>centreline(s).lerp(head.clone().addScaledVector(run,s),.29)
      .addScaledVector(y,-r*(.145+.063*T.MathUtils.smoothstep(s,.78,1.02)));
    const crown=j?.99:.905;
    const rows=levels.map(s=>{
      const centre=pad(s),w=width(s);
      return Array.from({length:32},(_,i)=>{
        const a=i*Math.PI/16,u=Math.cos(a),d=Math.sin(a);
        const q=centre.clone().addScaledVector(x,r*w*u*(1+.09*d*d))
          .addScaledVector(y,r*w*d*(d<0?1+.22*u*u:crown+.089*u*u));
        const {height,tint,joint}=nail.relief(s,u,d);
        q.addScaledVector(y,height);
        const shade=1+.035*d-.19*u*u-.06*joint-tint;
        return {q,shade,flush:.21+.28*joint+.27*Math.max(0,-d)+.43*Math.max(0,s-.66)};
      });
    });
    return {rows,r,x,y,pad,crown,nail};
  });
  assemble(bare,g=>{
    const nail=material(0xc78378,.31),tip=material(0xecd5bc,.42);
    for(const {r,x,y,pad,crown,nail:shape} of digits){
      const bed=[[0,.09],[.054,.346],[.105,.49],[.173,.584],[.306,.654],[.506,.683],
        [.74,.667],[.889,.644],[.939,.637]] as const;
      const edge=[[.939,.637],[.974,.611],[.99,.502],[.998,.365],[1,.025]] as const;
      for(const part of [bed,edge]){
        const plate=loft(g,part===bed?nail:tip,part.length,32);
        for(const [i,[s,w]] of part.entries()){
          const t=shape.edge-(1-s)*shape.bed;
          // Follow the crown of the same toe, with the edges tucked
          // into the folds. loft's last argument returns the full height.
          const rw=r*width(t);
          const q=pad(t).addScaledVector(y,crown*rw-.00018+.00028*s);
          plate.ring(i,q,x,y,r*w,.00053,(px,py,pz)=>{
            const u=(px-q.x)*x.x+(pz-q.z)*x.z;
            return py-u*u*(.48-.06*s+.15*(u/rw)**2)/rw;
          });
        }
        plate.finish();
      }
    }
  });
  // The skin cutaway has fill inside the case. Keep the foot's shadow
  // on the pedal, without projecting the legs and rim onto the ankle.
  bare.traverse(o=>o.receiveShadow=false);
  // One continuous envelope around shin, heel and instep. A section
  // connects its posterior (plantar) and anterior (dorsal) limits. Sweep
  // it around the ankle instead of joining two intersecting tubes.
  const shaft=[
    [460,2,2,6],[452,34,30,4],[430,47,47,0],[405,51,54,-2],[370,48,51,2],
    [320,43,47,3],[280,44,53,7],[246,47,58,12],[216,46,56,14],[178,43,53,12],
    [128,37,43,9],[84,31,35,6],[50,27,33,5],[40,26,32,4],[32,25.5,32,3]
  ] as const;
  // heel-to-toe coordinate and height at each limit, then centre
  // offset and half-width. Units here are mm.
  const steps=[
    [-23,41,57,62,0,26],[-25,32,62,59,0,27],[-27,24,66,56,0,29],
    [-30,15,70,53,0,30],[-32,7,75,50,0,30],[-32,-3,79,48,0,29],
    [-30,-12,83,46,0,28],[-26,-19,87,44,0,28],[-19,-26,91,42,1,29],
    [-10,-30.397,96,40,2,29],[-8,-30.984,97,39.6,2.2,29.2],[-6,-31.432,98,39.2,2.4,29.4],
    [-4,-31.749,99,38.8,2.6,29.6],[-2,-31.937,100,38.4,2.8,29.8],[0,-32,101,38,3,30],[12,-31,106,35.8,4,31],
    [29,-26,112,33,5,31],[49,-22,118,30,6,32],[72,-19,124,27,7,33],
    [91,-17,130,24,7,34],[109,-18,136,21,7,36],[126,-21,143,17.5,6,39],
    [143,-25,151,14,5,42],[158,-29,161,10,4,45],[172,-31.6,171,7.1,3,48],
    [178,-32,176,5.8,2,49],[184,-32,181,4.3,1,49],[190,-32,186,2.1,0,49]
  ] as const;
  // Each of the four webs replaces six sectors on each of the touching
  // toe rings. All other sectors continue directly from the forefoot.
  const count=shaft.length+steps.length,n=5*32-4*12;
  const points=new T.BufferAttribute(new Float32Array(3*count*n),3);
  const stations=Array.from({length:count},()=>({back:v(),front:v(),x:0,w:0}));
  const transform=new T.Matrix4(),toLeg=new T.Matrix4(),up=v(),across=v(),p=v(),down=v(),centre=v();
  const flush=new Float32Array(count*n);
  const smooth=new Float32Array(3*count*n);
  let lastAngle=NaN,lastDepth=NaN,lastPull=NaN;
  return (show:boolean,depth:number,pull:number)=>{
    bare.visible=show;
    if(!show||(lastAngle===foot.rotation.x&&lastDepth===depth&&lastPull===pull))return;
    lastAngle=foot.rotation.x;lastDepth=depth;lastPull=pull;
    leg.updateWorldMatrix(true,false);foot.updateWorldMatrix(true,false);
    transform.copy(foot.matrixWorld).invert().multiply(leg.matrixWorld);
    toLeg.copy(transform).invert();
    shaft.forEach(([height,width,r,z],i)=>{
      const a=stations[i]!;
      a.back.set(0,height,z+r).multiplyScalar(.001).applyMatrix4(transform);
      a.front.set(0,height,z-r).multiplyScalar(.001).applyMatrix4(transform);
      a.x=0;a.w=.001*width;
    });
    steps.forEach(([z0,h0,z1,h1,x,w],i)=>{
      const a=stations[i+shaft.length]!,t=stations[shaft.length-1]!;
      a.back.set(0,h0,-z0).multiplyScalar(.001);
      a.front.set(0,h1,-z1).multiplyScalar(.001);
      // Blend the malleoli into the current tibial frame as the forefoot
      // rotates. The lower heel stays entirely in the foot frame.
      a.back.lerp(t.back,.74*(1-T.MathUtils.smoothstep(i,-1,6)));
      a.front.lerp(t.front,.60*(1-T.MathUtils.smoothstep(i,-1,7)));
      a.w=w*.001;a.x=x*.001;
    });
    for(let j=0;j<count;j++){
      const a=stations[j]!,s=j-shaft.length;
      const f=stations[Math.min(j+1,count-1)]!,b=stations[Math.max(0,j-1)]!;
      up.subVectors(a.front,a.back).multiplyScalar(.5);
      down.addVectors(f.front,f.back).sub(b.front).sub(b.back);
      across.crossVectors(up,down).normalize();
      centre.copy(a.front).lerp(a.back,.5);
      centre.x+=a.x;
      // The heel is sampled much more densely than the arch.
      const forefoot=T.MathUtils.smoothstep(-a.front.z,.096,.151);
      const instep=T.MathUtils.smoothstep(-a.front.z,.057,.097);
      for(let i=0;i<n;i++){
        const t=2*Math.PI*i/n,c=Math.cos(t),d=Math.sin(t);
        const achilles=Math.exp(-(((s+1)/3.7)**2))*Math.max(0,-d)**3;
        const shape=1-.19*achilles;
        const widening=1+c*c*.34*forefoot;
        p.copy(centre).addScaledVector(across,a.w*c*shape).addScaledVector(up,d*widening);
        const z=-p.z;
        flush[j*n+i]=0;
        if(s>0){
          const arch=Math.exp(-(((z-.092)/.044)**2))*instep;
          p.y+=.019*arch*Math.max(c,0)**1.25*(1-d)*.67;
          // The first metatarsal and its sesamoids are more prominent
          // than the lateral border. Follow that slope into the web.
          const metatarsus=T.MathUtils.smoothstep(z,.089,.17);
          p.y+=.005*c*metatarsus*Math.max(0,d);
          p.x+=.004*Math.max(c,0)**2*arch;
          flush[j*n+i]=.34*dorsum(p,d*instep);
          // The smaller toes leave the forefoot progressively earlier.
          p.z+=.022*T.MathUtils.smoothstep(z,.138,.212)*T.MathUtils.smoothstep(p.x,.003,.038);
          // Round the lateral ball at the fifth metatarsal head, before
          // the shorter toe. Leave the plantar contact points unchanged.
          const flank=T.MathUtils.smoothstep(p.x,.025,.043)*(1-d*d)**2;
          p.x+=flank*(.00085*Math.exp(-(((z-.163)/.014)**2))
            -.0038*T.MathUtils.smoothstep(z,.156,.191));
          const w=T.MathUtils.smoothstep(-p.y,.012,.029)*(1-T.MathUtils.smoothstep(Math.abs(z-ball),.017,.051));
          p.y+=w*depth;
        }
        points.setXYZ(j*n+i,p.x,p.y,p.z);
      }
    }
    // Fair the moving transition into the shin. Stop before the heel
    // bearing and forefoot so their loaded heights stay exact.
    const stride=n*3;
    for(let pass=0;pass<3;pass++){
      smooth.set(points.array);
      for(let i=(shaft.length-5)*stride;i<(shaft.length+8)*stride;i++)
        points.array[i]=.25*(smooth[i-stride]!+smooth[i+stride]!)+.5*smooth[i]!;
      // The closely spaced heel rows describe the plantar bearing.
      // At the sides of the foot interpolate by distance along the
      // arch, across the whole cluster. An equal-weight stencil at
      // each sample leaves a ridge where the row spacing changes.
      for(let s=7;s<=19;s++){
        const j=shaft.length+s;
        const heel=s>=9&&s<=15;
        const back=heel?shaft.length+8:j-1,front=heel?shaft.length+16:j+1;
        for(let i=0;i<n;i++){
          const side=Math.cos(2*Math.PI*i/n)**4;
          if(side<.01)continue;
          const here=j*stride+3*i,a=back*stride+3*i,b=front*stride+3*i;
          const span=smooth[b+2]!-smooth[a+2]!;
          if(span>=-.001)continue;
          const t=clamp((smooth[here+2]!-smooth[a+2]!)/span,0,1);
          for(let k=0;k<2;k++){
            const line=T.MathUtils.lerp(smooth[a+k]!,smooth[b+k]!,t);
            points.array[here+k]=T.MathUtils.lerp(smooth[here+k]!,line,.51*side);
          }
        }
      }
      for(let i=(count-5)*stride;i<(count-1)*stride;i+=3){
        const weight=.25*T.MathUtils.smoothstep(smooth[i]!,.026,.042);
        if(!weight)continue;
        for(let k=i;k<i+3;k++){
          points.array[k]=smooth[k]!+weight*(smooth[k-stride]!+smooth[k+stride]!-2*smooth[k]!);
        }
      }
    }
    skin.begin();
    const start=skin.mark();
    let last:number[]=[];
    for(let j=0;j<count;j++){
      const row=[];
      for(let i=0;i<n;i++){
        p.fromBufferAttribute(points,j*n+i);
        const d=Math.sin(2*Math.PI*i/n);
        let tint=flush[j*n+i]!;
        if(j<shaft.length+20){
          p.applyMatrix4(toLeg);
          tint+=ankleContour(p,true,pull);
          p.applyMatrix4(transform);
        }
        const heelPad=T.MathUtils.smoothstep(-p.y,.006,.029);
        row.push(skin.vertex(p,.984+.059*d-.245*tint,.51*heelPad+.85*tint,tone));
      }
      if(last.length)skin.join(last,row);
      last=row;
    }
    // The shared row branches at four pairs of interdigital vertices.
    // Between each pair the two adjacent toes use the same web in
    // opposite directions. The first free ring lies beyond the web.
    const roots=toes.map(()=>new Array<number>(32));
    const ends=[13,23,33,43,56],base=last;
    const branch={v:base[0]!,k:skin.mark().k};
    for(const t of [.2,.43,.66,.817,.917,1]){
      const row=[];
      for(let i=0;i<n;i++){
        const upper=i<=n/2,m=upper?i:n-i,j=ends.findIndex(e=>m<=e);
        const k=j?m-ends[j-1]!+3:m,slot=upper?k:(32-k)%32;
        const seam=m===ends[j] && j<4;
        p.copy(digits[j]!.rows[0]![slot]!.q);
        if(seam)p.lerp(digits[j+1]!.rows[0]![upper?3:29]!.q,.5);
        const a=skin.at(base[i]!);
        p.x=T.MathUtils.lerp(a.x,p.x,t);
        p.y=T.MathUtils.lerp(a.y,p.y,t*(1.12-.12*t));
        p.z=T.MathUtils.lerp(a.z,p.z+.0045,t);
        const index=skin.vertex(p,.99-.23*t*Number(seam),.25+.18*t*Number(seam),tone);
        row.push(index);
        roots[j]![slot]=index;
        if(seam)roots[j+1]![upper?3:29]=index;
      }
      skin.join(last,row);
      last=row;
    }
    for(let j=0;j<4;j++){
      const root=roots[j]!,a=skin.at(root[13]!),b=skin.at(root[19]!);
      for(let k=-2;k<=2;k++){
        p.lerpVectors(a,b,(k+3)/6);
        p.z-=.0018-.00026*k*k;
        const index=skin.vertex(p,.743,.31,tone);
        root[16+k]=index;
        roots[j+1]![(32-k)%32]=index;
      }
    }
    const free=skin.mark();
    for(const [j,{rows}] of digits.entries()){
      last=roots[j]!;
      for(const ring of rows){
        const row=ring.map(({q,shade,flush})=>skin.vertex(q,shade,flush,tone));
        skin.join(last,row);
        last=row;
      }
    }
    skin.smooth(branch,free.v);
    // The shin and arch already have their final loaded positions.
    skin.smooth(start,start.v);
    skin.finish();
    // Bind once in the resting surface's own coordinates. The pore
    // pattern follows the same vertices through the heel rotation.
    const geometry=envelope.geometry;
    if(!geometry.hasAttribute("uv")){
      const xyz=geometry.getAttribute("position");
      const uv=new T.BufferAttribute(new Float32Array(2*xyz.count),2);
      for(let i=0;i<skin.mark().v;i++){
        const x=xyz.getX(i),y=xyz.getY(i),z=xyz.getZ(i);
        uv.setXY(i,22*x+7*z,22*(y+z));
      }
      geometry.setAttribute("uv",uv);
    }
  };
}

function lowerLeg(parent:T.Group,knee:T.Vector3){
  const leg=group(parent);
  const cloth=material(0x131e2e,.84),sock=material(0x181519,.81);
  const outfit=assemble(leg,g=>{
    const stations=[
      [-.031,.021,.025],[-.013,.026,.033],[.006,.027,.037],[.034,.028,.035],[.069,.033,.037],[.126,.042,.044]
    ];
    const cuff=[
      [.066,.044,.05],[.064,.059,.063],[.066,.061,.064],[.07,.061,.064],[.073,.059,.062],
      [.092,.058,.063],[.107,.06,.067],[.111,.061,.064],[.116,.059,.063],[.143,.06,.068],
      [.184,.062,.069],[.238,.067,.077],[.311,.063,.068],[.357,.064,.069],[.393,.071,.079],
      [.418,.077,.077],[.441,.071,.072],[.462,.06,.052],[.475,.038,.032],[.479,.002,.002]
    ];
    for(const [shape,mat] of [[stations,sock],[cuff,cloth]] as const){
      const tube=loft(g,mat,shape.length,56);
      shape.forEach(([h,w,d],i)=>{
        const shift=mat===cloth?.008*Math.sin(h!*24+.6):.011*(1-T.MathUtils.smoothstep(h!,0,.05));
        tube.ring(i,v(0,h,shift),lateral,v(0,0,-1),w!,d!);
      });
      tube.finish();
    }
    // Pressed side seam and the hem at the trouser break.
    line(g,cloth,cuff.slice(2,-2).map(([h,w])=>v(w!,h,.008*Math.sin(24*h!+.6))),.0012,6);
    const centre=v(0,.069,.006);
    line(g,cloth,Array.from({length:57},(_,i)=>centre.clone().add(v(.061*Math.cos(i*Math.PI/28),
      .003*Math.sin(i*Math.PI/14),.064*Math.sin(i*Math.PI/28)))),.001,6,1);
  });
  function pose(point:T.Vector3,aim=knee){
    const dir=aim.clone().sub(point);
    leg.position.copy(point);leg.scale.y=dir.length()/.423;
    leg.quaternion.setFromUnitVectors(vertical,dir.normalize());
  }
  return {leg,outfit,pose};
}

/** Foot and lower leg in a common parent frame. The caller places the
 * heel and shin and supplies layer compressions [m] and cable loads [N]. */
export function pedalAnatomy(leg:T.Group,foot:T.Group,shin:T.Group){
  const {skeleton,soft,bone,joint,toes,paths}=footBones(foot);
  const bare=surface(foot,shin,toes);
  const calf=assemble(shin,g=>{
    for(const s of [-1,1]){
      const tibia=s<0;
      const profile=tibia?[
        [2,-1,0,13,11],[5,-2,0,19,16],[17,-2,0,19,16],[31,-4,0,17,14],
        [55,-5,-1,14,13],[91,-6,-2,12,12],[160,-7,-3,11,12],[260,-5,-3,12,14],
        [345,-4,-1,15,17],[373,-4,0,23,20],[394,-4,0,32,21],[409,-4,0,30,20],[411,-4,0,10,10]
      ]:[
        [-19,21,6,1,1],[-15,22,5,5,8],[-8,22,5,7,10],[4,22,5,7,11],
        [18,22,6,6,9],[49,21,8,5,7],[98,21,8,4,6],[221,22,9,5,6],
        [338,23,12,6,8],[375,25,11,10,12],[386,26,11,10,12],[394,26,12,1,1]
      ];
      const shaft=loft(g,bone,profile.length,32);
      profile.forEach(([y,x,z,w,d],i)=>shaft.ring(i,v(x,y,z).multiplyScalar(.001),
        lateral,v(0,0,-1),w!*.001,d!*.001));
      shaft.finish();
      if(tibia){
        bead(g,bone,v(-.019,.003,0),.006,.015,.011,24);
        for(const x of [-.019,.011])bead(g,joint,v(x,.410,0),.015,.005,.019,24);
      }
    }
  });
  const tendonLayer=group(leg);
  const muscle=material(0xc55038),extensor=material(0x409e9b),pad=material(0xe39941);
  const achilles=loft(tendonLayer,muscle,33,28),tibialis=loft(tendonLayer,extensor,33,28);
  const longTendons=paths.map(path=>({...path,tube:loft(tendonLayer,path.mat,33,14)}));
  const pulp=bead(tendonLayer,pad,v(),.024,.004,.022,32);
  const skin=bead(tendonLayer,material(0xd18b70),v(),.023,.001,.019,32);
  const toWorld=(p:T.Vector3)=>p.applyQuaternion(foot.quaternion).add(foot.position);
  const fromShin=(p:T.Vector3)=>p.clone().applyMatrix4(shin.matrix);
  function tendon(tube:ReturnType<typeof loft>,points:T.Vector3[],profile:number[]){
    const path=new T.CatmullRomCurve3(points);
    for(let i=0;i<=32;i++){
      const dir=path.getTangent(i/32);
      const z=dir.clone().cross(lateral).normalize(),x=z.clone().cross(dir);
      const j=Math.min(7,Math.floor(i/4));
      const width=T.MathUtils.lerp(profile[j]!,profile[j+1]!,i/4-j);
      tube.ring(i,path.getPoint(i/32),x,z,width,width*.76);
    }
    tube.finish();
  }
  function show(l:Layer,barefoot:boolean,depth:number,skinM:number,pulpM:number,flexorN:number,extensorN:number){
    skeleton.visible=calf.visible=l!=="skin";
    soft.visible=tendonLayer.visible=l==="tendons";
    bare(l==="skin"&&barefoot,depth,flexorN/(flexorN+45));
    if(!tendonLayer.visible)return;
    shin.updateMatrix();
    tendon(achilles,[toWorld(achillesSeat.clone()),toWorld(heelGuide.clone()),
      fromShin(v(0,.115,.035)),fromShin(v(0,.238,.042)),fromShin(v(0,.378,.015))],
      [.005,.004,.0036,.005,.01,.019,.027,.023,.005]);
    tendon(tibialis,[toWorld(dorsiflexorSeat.clone()),toWorld(v(-.026,.029,-.09)),
      toWorld(instepGuide.clone()),fromShin(v(.004,.106,-.025)),fromShin(v(.008,.231,-.024)),
      fromShin(v(.012,.365,-.012))],[.0026,.0028,.003,.004,.004,.009,.014,.01,.004]);
    muscle.emissive.copy(muscle.color).multiplyScalar(flexorN/(flexorN+45));
    extensor.emissive.copy(extensor.color).multiplyScalar(extensorN/(extensorN+45));
    for(const {tube,seat,origin,guide} of longTendons){
      const a=toWorld(seat.clone());
      const b=fromShin(guide);
      const c=fromShin(origin);
      tendon(tube,[a,b,b.clone().lerp(c,.6),c],[.0021,.0022,.0022,.0026,.004,.007,.008,.006,.002]);
    }
    const phalanx=toWorld(v(0,-.021,-ball));
    const h=.009-pulpM,d=.002-skinM;
    pulp.position.copy(phalanx);pulp.position.y-=h/2;
    skin.position.copy(phalanx);skin.position.y-=h+d/2;
    pulp.scale.y=h*.5;skin.scale.y=d*.5;
    skin.scale.z=.019+pulpM;
    pulp.scale.z=.018+pulpM;
  }
  return {toes,toWorld,show};
}

export function pedalFoot(parent:T.Group,m:Finishes){
  const leg=group(parent),foot=group(leg);
  foot.position.set(PEDAL_X,heel,rear);
  const knee=v(.129,-.256,.077);
  const shin=lowerLeg(leg,knee);
  const shoe=group(foot),compress=oxford(shoe,m,1);
  const body=pedalAnatomy(leg,foot,shin.leg),{toes,toWorld}=body;
  // The left foot rests on the stage, or on the soft pedal in a take
  // that solves it there. Nothing drives the middle pedal.
  // Reflect the complete resting limb so the medial arch, malleoli,
  // muscle contours and toes follow the same handedness as the shoe.
  const left=group(leg),rest=group(left),otherShoe=group(rest);
  left.scale.x=-1;
  rest.position.set(.157,heel,.084);
  rest.rotation.y=-.27;
  const contact=group(leg),stage=group(left),working=group(left);
  const heels=padShade(contact,1),soles=padShade(stage,2),planted=padShade(working,1);
  // The heel bearing is stationary, including during plantar flexion.
  heels.patch(foot.position,.032,baseY,0,0,1,-1,1,-1,1);
  heels.finish();
  soles.patch(rest.position,.032,baseY,0,0,1,-1,1,-1,1);
  soles.patch(v(0,0,-.178).applyQuaternion(rest.quaternion).add(rest.position),
    .032,baseY,0,0,1,-1,1,-1,1);
  soles.finish();
  planted.patch(foot.position,.032,baseY,0,0,1,-1,1,-1,1);
  planted.finish();
  const press=oxford(otherShoe,m,1);
  const aside=rest.position.clone(),turned=rest.rotation.clone(),away=v(.178,-.258,.161);
  const otherShin=lowerLeg(left,away);
  // Mirrored coordinates: the soft pedal lies as far out as the right one.
  function otherFoot(u:Float32Array|undefined){
    stage.visible=!u;working.visible=!!u;
    if(u){
      rest.position.set(PEDAL_X,heel,rear);
      rest.rotation.set(raised+plantar(u[0]!),0,0);
    }else{
      rest.position.copy(aside);rest.rotation.copy(turned);
    }
    otherShin.pose(ankle.clone().applyQuaternion(rest.quaternion).add(rest.position),u?knee:away);
    const depth=u?soleDisplacement(rest.rotation.x,u[0]!,u[2]!):0;
    if(otherShoe.visible)press(depth);
    return depth;
  }
  let restingSkin:ReturnType<typeof surface>|undefined;
  function update(f:Frame,l:Layer,show:boolean,barefoot=false){
    leg.visible=show;
    if(!show)return;
    const u=f.foot;
    left.visible=contact.visible=l==="skin";
    otherShoe.visible=otherShin.outfit.visible=shoe.visible=shin.outfit.visible=l==="skin"&&!barefoot;
    if(left.visible&&barefoot)restingSkin??=surface(rest,otherShin.leg,toes);
    if(left.visible){
      const u=f.left,depth=otherFoot(u);
      restingSkin?.(barefoot,depth,u?u[8]!/(u[8]!+45):0);
    }else restingSkin?.(false,0,0);
    foot.rotation.x=raised+plantar(u[0]!);
    shin.pose(toWorld(ankle.clone()));
    const depth=soleDisplacement(foot.rotation.x,u[0]!,u[2]!);
    if(shoe.visible)compress(depth);
    body.show(l,barefoot,depth,u[5]!,u[6]!,u[8]!,u[9]!);
  }
  function landmarks(){
    if(!leg.visible)return;
    return {left:working.visible&&left.visible?v(0,-.006,-ball-.04).applyQuaternion(rest.quaternion).add(rest.position).multiply(v(-1,1,1)):undefined,
      heel:toWorld(v(0,.006,.018)),ankle:toWorld(ankle.clone()),
      ball:toWorld(v(0,-.021,-ball)),achilles:toWorld(heelGuide.clone()),
      tibialis:toWorld(instepGuide.clone()),hallux:toWorld(toes[0]!.points[1]!.clone())};
  }
  return {leg,update,landmarks};
}
