import * as T from "three";
import {mergeGeometries} from "three/examples/jsm/utils/BufferGeometryUtils.js";
import type {Episode,performanceData} from "./take";

export type Lens = "organ"|"keys"|"wind"|"jet"|"bore"|"work"|"air"|"spectrum";
export type Moment={lens:Lens;episode:Episode;frame:number;companion?:Episode;layer:number;live?:false};
type LivePipe=Pick<Episode,"take"|"key"|"i">&{read:(column:number,tick:number)=>number};
export type LiveFrame={lens:Lens;episode:LivePipe;frame:number;companion?:LivePipe;layer:0;live:true};
export type Display=Moment|LiveFrame;

// The overview records the END of each 10 ms interval. Tick 0 is rest.
// Keep its units and columns separate from the high-rate attack clock.
export function liveFrame({take,read}:Awaited<ReturnType<typeof performanceData>>,
                          lens:Lens,index:number,frame:number):LiveFrame {
  const pipe=(i:number):LivePipe=>({i,key:take.keys[i]!,take,read:(col,tick)=>read(i,col,tick-1)});
  const episode=pipe(index);
  const pair=lens==="bore"?take.keys.indexOf(String(+episode.key%384+(+episode.key<384?384:0))):-1;
  return {lens,episode,companion:pair<0?undefined:pipe(pair),frame,layer:0,live:true};
}

export function powerAt(pipe:LivePipe,k:number){
  const [,,width,,cut]=pipe.take.bank[pipe.key]![0];
  const flow=pipe.read(3,k),speed=flow/(width*cut);
  return {jet:pipe.read(5,k)*speed,loss:-pipe.read(6,k)*speed,bore:-pipe.read(8,k)*flow};
}
export const note=(n:number)=>["C","D♭","D","E♭","E","F","F♯","G","A♭","A","B♭","B"][n%12]!+(Math.floor(n/12)-1);
export const stops=["8′","8′","8′","2′","2′","4′","1⅓′"];
export const names=["Right · 8′","Left · 8′","Pedal · 8′","Right · 2′","Left · 2′","Pedal · 4′","Right · 1⅓′"];
export const bankOf=(k:string)=>Math.floor(+k/128);
export const pitch=(k:string)=>note(+k%128+[0,0,0,24,24,12,31][bankOf(k)]!);
const tau=2*Math.PI;
const pos="#ffc66f",neg="#4ad6fc",mint="#77f0ca";
const V=(x:number,y:number,z=0)=>new T.Vector3(x,y,z);
const signed=(n:number,dp=1)=>(n>0?"+":"")+n.toFixed(dp);
export const watt=(p:number)=>Math.abs(p)>=.001?signed(p*1000)+" mW":signed(p*1e6,0)+" μW";

// Leader lines terminate on projected geometry, even after an orbit.
// All canvas coordinates are in CSS pixels.
export function leader(c:CanvasRenderingContext2D,point:T.Vector3,x:number,y:number,
                       title:string,detail:string,tint:string,right=false) {
  const w=c.canvas.clientWidth,h=c.canvas.clientHeight;
  if(Math.abs(point.z)>1)return;
  const u=(1+point.x)*w/2,v=(1-point.y)*h/2;
  c.save();
  c.font="600 11px system-ui";const width=Math.max(c.measureText(title).width,detail.length*7.7)+21;
  if(right){
    x-=width;
    if(y+44>h-(w<500?126:156))x-=w<500?28:37;
  }
  c.strokeStyle=tint;c.lineWidth=1.1;c.globalAlpha=.83;
  c.beginPath();c.moveTo(u,v);c.lineTo(right?x-11:x+width+11,y+20);
  c.lineTo(right?x:x+width,y+20);c.stroke();
  c.globalAlpha=1;c.fillStyle=tint;
  c.beginPath();c.arc(u,v,3.4,0,tau);c.fill();
  c.fillStyle="rgba(6,16,24,.91)";c.beginPath();c.roundRect(x,y,width,44,7);c.fill();
  c.strokeStyle=tint+"59";c.stroke();c.fillStyle=tint;c.fillText(title,x+10,y+16);
  c.fillStyle="#f4f6ea";c.font="12px ui-monospace,monospace";c.fillText(detail,x+10,y+33);
  c.restore();
}

// Interpolate the signed pressure before applying the nonlinear colour
// scale. Mixing blue and amber vertices instead made the zero contour
// follow the triangle diagonals. The second axis fades the field at the rim.
function radiationColours() {
  const pixels=new Uint16Array(513*2*4);
  const edge=new T.Color(.001,.005,.011);
  for(let i=0;i<=512;i++){
    const v=(i-256)/256;
    const tint=new T.Color(0x04101a).lerp(new T.Color(v>0?0xffb246:0x0ac1ff),Math.abs(v)**.72);
    for(const [j,c] of [edge,tint].entries()){
      const k=(513*j+i)*4;
      pixels[k]=T.DataUtils.toHalfFloat(c.r);
      pixels[k+1]=T.DataUtils.toHalfFloat(c.g);
      pixels[k+2]=T.DataUtils.toHalfFloat(c.b);
      pixels[k+3]=T.DataUtils.toHalfFloat(1);
    }
  }
  const map=new T.DataTexture(pixels,513,2,T.RGBAFormat,T.HalfFloatType);
  map.minFilter=map.magFilter=T.LinearFilter;
  map.needsUpdate=true;
  return new T.MeshBasicMaterial({map,side:T.DoubleSide});
}

export function microscope(world:T.Group) {
  const brass=new T.MeshStandardMaterial({color:0xeab362,metalness:.72,roughness:.26,side:T.DoubleSide});
  const tin=new T.MeshStandardMaterial({color:0xa8b9c1,metalness:.83,roughness:.28,side:T.DoubleSide});
  const oak=new T.MeshStandardMaterial({color:0x8f4628,roughness:.42});
  const lapis=new T.MeshStandardMaterial({color:0x113642,metalness:.5,side:T.DoubleSide});
  const barrel=tin.clone();
  const field=radiationColours();
  const applied:T.Material[]=[tin,barrel,oak,brass,lapis,field];
  let token="",length=1;
  let animate:(m:Display,c:CanvasRenderingContext2D,cam:T.Camera)=>void;
  function add<M extends T.Material>(g:T.BufferGeometry,m:M,x:number,y:number,z=0){
    const obj=new T.Mesh(g,m);obj.position.set(x,y,z);world.add(obj);return obj;
  }
  function box(m:T.Material,x:number,y:number,z:number,w:number,h:number,d:number){
    add(new T.BoxGeometry(w,h,d),m,x,y,z);
  }
  // Regular indexed attributes keep the same renderer path across all
  // seven lenses. A dial, a band of pressure or a row of arrows takes
  // one draw, and the static cross sections need no per-frame uploads.
  function band(shape:T.BufferGeometry,count:number) {
    const g=mergeGeometries(Array.from({length:count},()=>shape));
    const pos=g.getAttribute("position"),unit=shape.getAttribute("position");
    const rgb=new T.BufferAttribute(new Float32Array(3*pos.count),3);
    g.setAttribute("color",rgb);
    const mesh=add(g,new T.MeshBasicMaterial({vertexColors:true}),0,0);
    mesh.frustumCulled=false;
    const point=new T.Vector3();
    return {mesh,
      place(slot:number,matrix:T.Matrix4){
        for(let i=0;i<unit.count;i++){
          point.fromBufferAttribute(unit,i).applyMatrix4(matrix);
          pos.setXYZ(slot*unit.count+i,point.x,point.y,point.z);
        }
      },
      paint(slot:number,c:T.Color){
        for(let i=0;i<unit.count;i++)rgb.setXYZ(slot*unit.count+i,c.r,c.g,c.b);
      },
      upload(geometry=true,colour=true){
        if(geometry)pos.needsUpdate=true;
        if(colour)rgb.needsUpdate=true;
      }};
  }
  function pressureColumn(ep:Episode|LivePipe,x:number,h:number,r:number) {
    const cap=ep.take.capped.includes(ep.key);
    add(new T.CylinderGeometry(r,r,h,48,1,true,Math.PI*.5,Math.PI),barrel,x,0);
    for(const s of [-1,1]){
      box(brass,x+s*r,0,.001,.035*r,h,.055*r);
      add(new T.TorusGeometry(r*1.035,r*.05,8,48).rotateX(Math.PI/2),brass,x,s*h/2);
    }
    if(cap) {
      add(new T.CylinderGeometry(r*1.08,r*1.08,r*.23,40),oak,x,h/2);
      add(new T.CylinderGeometry(r*.2,r*.19,r,20),brass,x,h/2+r*.59);
    }
    add(new T.CylinderGeometry(r,r*.31,1.48*r,40,1,true),tin,x,-h/2-r*1.25);
    // Exactly adjacent, open bands. Overlapping sidewalls used to put
    // two different pressure colours at the same depth on every seam.
    const slices=band(new T.CylinderGeometry(r*.97,r*.97,h/64,48,1,true),64);
    const arrowRadius=Math.min(r*.165,h*.018);
    const arrows=band(new T.ConeGeometry(arrowRadius,1,16),16);
    const matrix=new T.Matrix4();
    for(let j=0;j<64;j++)slices.place(j,matrix.makeTranslation(x,h*((j+.5)/64-.5),0));
    for(let j=0;j<16;j++)arrows.paint(j,new T.Color(0xfff5db));
    const rhoC=101325*Math.sqrt(1.4/(287.05*ep.take.kelvin));
    const cells=ep.take.bank[ep.key]![0][11];
    const cold=new T.Color(0x0ac1ff),warm=new T.Color(0xffb246),colour=new T.Color();
    const pressure="read" in ep?(f:number,j:number)=>ep.read(8+j,f):(f:number,j:number)=>ep.at(f,13+j);
    return (f:number,layer:number)=>{
      for(let j=0;j<64;j++){
        const k=(j+.5)/4, base=Math.floor(k), t=k-base;
        const p=pressure(f,base)*(1-t)+pressure(f,base+1)*t;
        // Velocity probes live at edge centres, not on pressure nodes.
        const e=Math.max(0,Math.min(15,k-8/cells)),u=Math.floor(e);
        const velocity="read" in ep?0:ep.at(f,30+u)*(1-e+u)+ep.at(f,30+Math.min(15,u+1))*(e-u);
        const v=(layer===0||layer===3?p:.5*(p+(layer===1?1:-1)*rhoC*velocity))/460;
        slices.paint(j,colour.setHex(0x04101a).lerp(v>0?warm:cold,Math.min(1,Math.abs(v)**.72)));
      }
      slices.upload(false);
      arrows.mesh.visible=layer===0&&!("read" in ep);
      if(!arrows.mesh.visible||"read" in ep)return;
      for(let j=0;j<16;j++){
        const v=ep.at(f,30+j),size=Math.abs(v)>.003?1:0;
        const height=h/16*Math.min(.95,Math.sqrt(Math.abs(v)));
        matrix.makeScale(size*Math.sign(v),size*Math.sign(v)*height,size);
        matrix.setPosition(x,h*(j/16+.5/cells-.5),r+arrowRadius);
        arrows.place(j,matrix);
      }
      arrows.upload(true,false);
    };
  }
  function bores(m:Display) {
    const ep=m.episode, other=m.companion;
    const l=ep.take.bank[ep.key]![0][0], l2=other?ep.take.bank[other.key]![0][0]:0;
    length=Math.max(l,l2);
    const scale=2.63/length;
    const tubes=[ep,...(other?[other]:[])].map((p,i)=>{
      const [len,r]=p.take.bank[p.key]![0], h=len*scale;
      const x=other?(i?.55:-.55):0;
      const draw=pressureColumn(p,x,h,r*scale);
      return {p,x,h,len,radius:r*scale,draw};
    });
    const peak=Math.max(...tubes.map(t=>t.p.take.walls?.[t.p.key]?.peakM??0));
    const point=new T.Vector3();
    return ({frame,layer}:Display,c:CanvasRenderingContext2D,cam:T.Camera)=>{
      const w=c.canvas.clientWidth,h=c.canvas.clientHeight;
      tubes.forEach(({p,x,h:span,len,radius,draw},i)=>{
        draw(frame,layer);
        // Separate the two profiles from the pressure column so the
        // enlarged inward stroke cannot cross the axis of a small pipe.
        if(layer===3&&peak>0&&"at" in p){
          const extent=.15/peak;
          c.save();
          for(const side of [-1,1]){
            const axis=x+side*(radius+.17);
            const project=(j:number,a:number)=>{
              point.set(axis+side*extent*a,span*(j/16-.5),0).project(cam);
              point.set((point.x+1)*w/2,(1-point.y)*h/2,0);
            };
            c.setLineDash([3,4]);c.strokeStyle="#f8fbff99";c.lineWidth=1;
            c.beginPath();
            for(const j of [0,16]){project(j,0);c.lineTo(point.x,point.y);}
            c.stroke();c.setLineDash([]);
            c.beginPath();c.strokeStyle="#fbdb8b";c.lineWidth=1.8;
            for(let j=0;j<=16;j++){project(j,p.at(frame,71+j));c.lineTo(point.x,point.y);}
            c.stroke();
            for(let j=0;j<=16;j++){
              const a=p.at(frame,71+j);
              project(j,a);c.fillStyle=a<0?neg:pos;
              c.beginPath();c.arc(point.x,point.y,j===8?4:2,0,tau);c.fill();
            }
          }
          c.restore();
        }
        const stopped=p.take.capped.includes(p.key);
        const tag=(stopped?"Stopped · ":"Open · ")+stops[bankOf(p.key)];
        const tip=V(x,span/2).project(cam);
        const right=i>0;
        leader(c,tip,right?w-12:12,right?h*.23:h*.19,tag,pitch(p.key)+" · "+Math.round(len*1000)+" mm",pos,right);
        if(layer===3&&"at" in p){
          const d=p.at(frame,79);
          const pt=V(x+(right?1:-1)*(radius+.17+.15*d/peak),0).project(cam);
          leader(c,pt,right?w-12:12,h*(right?.68:.60),"Mid-wall",signed(d*1e9,3)+" nm",mint,right);
          return;
        }
        const pt=V(x,stopped?span/2:0).project(cam);
        const pressure="read" in p?p.read(stopped?24:16,frame):p.at(frame,stopped?29:21);
        leader(c,pt,right||!other?w-12:12,right?h*.66:h*.59,
            stopped?"Cap · total":"Mid · total",signed(pressure)+" Pa",neg,right||!other);
        if(!other&&w>415)leader(c,V(x,-span/2).project(cam),12,h*.77,"Mouth flow",
          signed(1000*("read" in p?p.read(3,frame):p.at(frame,3)),2)+" L/s",mint);
      });
    };
  }

  function lip(m:Display) {
    const ep=m.episode,[,,width,slit,cut,offset,channel,wall]=ep.take.bank[ep.key]![0];
    const unit=1.78/cut, d=Math.min(1.26,width*unit), e=unit*offset;
    const foot=-.89, line=.89;
    for(const side of [-1,1]){
      const h=Math.min(channel*unit,.67);
      box(side>0?tin:brass,side*(.43+slit*unit/2),foot-h/2,0,.86,h,d);
      box(lapis,side*(.53+slit*unit/2),foot-h-.075,0,.68,.16,d-.022);
    }
    const bevel=new T.Shape();
    bevel.moveTo(e,line);bevel.lineTo(e+Math.max(.17,unit*wall),line+.39);
    bevel.lineTo(e+Math.max(.17,unit*wall),line+.80);bevel.lineTo(e,line+.80);
    bevel.closePath();
    add(new T.ExtrudeGeometry(bevel,{depth:d,bevelEnabled:false}),brass,0,0,-d/2);
    const skin=new T.MeshBasicMaterial({color:0x199fa9,side:T.DoubleSide});
    const jet=new T.PlaneGeometry(d,1,8,24);
    const sheet=add(jet,skin,0,0,0);
    sheet.frustumCulled=false;
    const fluid=Array.from({length:25},(_,i)=>{
      const obj=add(new T.SphereGeometry(1,20,12),new T.MeshBasicMaterial({color:0x59d5ed}),0,foot+i*1.78/24,d*.5+.012);
      return obj;
    });
    return ({frame,layer}:Display,c:CanvasRenderingContext2D,cam:T.Camera)=>{
      const speed="read" in ep?ep.read(1,frame):ep.at(frame,1);
      const flow="read" in ep?ep.read(2,frame):ep.at(frame,2);
      // The full performance stores every third site of the 25-site sheet.
      const centre=(i:number)=>{
        if("at" in ep)return ep.at(frame,46+i);
        const j=Math.floor(i/3),a=ep.read(25+j,frame);
        return i%3?a+(ep.read(26+j,frame)-a)*(i%3)/3:a;
      };
      const w=c.canvas.clientWidth,h=c.canvas.clientHeight;
      const p=jet.getAttribute("position");
      const sounding=speed>.02;
      sheet.visible=sounding&&layer===0;
      for(let i=0;i<=24;i++){
        const x=centre(i)*unit, y=foot+i*1.78/24;
        for(let k=0;k<=8;k++)p.setXYZ(9*(24-i)+k,x,y,d*(k/8-.5));
        // Ellipses show the Bickley half-width on the cut face.
        const dot=fluid[i]!;
        dot.visible=sheet.visible;dot.position.x=x;
        dot.scale.set((.45*slit+.08748866*cut*i/24)*unit,.026,.009);
        dot.material.color.set(x<e?0x158bc3:0xff922e);
      }
      p.needsUpdate=true;
      if(layer&&sounding){
        // Bickley sheet u/U=sech²(y/b). Trace iso-speed contours in
        // the front cut plane with positions from the convected field.
        c.save();
        for(let j=-10;j<=10;j++){
          const fraction=1/Math.cosh(j/6)**2;
          c.globalAlpha=.18+.82*fraction;
          c.lineWidth=j?1.8:3;
          c.strokeStyle=j===0?"#fffbe4":j>0?pos:neg;
          c.beginPath();
          for(let i=0;i<=24;i++){
            const b=.45*slit+.08748866*cut*i/24;
            const pt=V((centre(i)+j*b/6)*unit,foot+i*1.78/24,d*.5).project(cam);
            c.lineTo(w*(1+pt.x)*.5,h*(1-pt.y)*.5);
          }
          c.stroke();
        }
        c.restore();
      }
      leader(c,V(centre(24)*unit,line,d*.5).project(cam),12,h*.22,"Jet − lip",sounding?signed((centre(24)-offset)*1000,2)+" mm":"Wind off",neg);
      leader(c,V(e,line,d*.5).project(cam),w-12,h*.17,"Upper lip",(offset*1000).toFixed(2)+" mm",pos,true);
      leader(c,V(0,foot,d*.5).project(cam),12,h*.69,"Flue exit",speed.toFixed(1)+" m/s",mint);
      leader(c,V(centre(24)*unit,line,d*.5).project(cam),w-12,h*.51,"read" in ep?"Jet flow":"Enters bore",
        "read" in ep?(1000*flow).toFixed(2)+" L/s":flow>1e-10?(100*ep.at(frame,5)/flow).toFixed(1)+"%":"Wind off",pos,true);
    };
  }
  function work(m:Display) {
    const work=new Float64Array(m.live?0:m.episode.b-m.episode.a+1);
    if(!m.live)for(let j=0;j<work.length-1;j++)
      work[j+1]=work[j]!-m.episode.at(m.episode.a+j,8)/m.episode.take.rate;
    const ring=add(new T.TorusGeometry(.84,.049,12,96),brass,0,.15);
    add(new T.CylinderGeometry(.80,.80,.12,66).rotateX(Math.PI/2),lapis,0,.15);
    const bars=band(new T.BoxGeometry(.037,1,.046),96);
    const angle=Array.from({length:96},(_,j)=>j*tau/96);
    const matrix=new T.Matrix4(),size=V(1,1,1);
    const positive=new T.Color(pos),negative=new T.Color(neg);
    const values=new Float64Array(96);
    return (now:Display,c:CanvasRenderingContext2D,cam:T.Camera)=>{
      const {frame,layer}=now;
      const w=c.canvas.clientWidth,h=c.canvas.clientHeight;
      // Power delivered TO the bore has the opposite sign to the duct
      // force acting on the mouth plug.
      const turbulent=layer===4;
      const stride=[1,5,12,12,1][layer]!,window=96*stride;
      let peak=1e-10;
      for(let i=0;i<96;i++){
        let v=0;
        if(now.live)v=powerAt(now.episode,frame-i).bore;
        else if(turbulent)v=now.episode.at(frame-i,11);
        else for(let j=0;j<stride;j++)v-=now.episode.at(frame-i*stride-j,8);
        values[i]=v/stride;peak=Math.max(peak,Math.abs(v/stride));
      }
      const n=frame-(now.live?0:now.episode.a)+1;
      angle.forEach((a,j)=>{
        const v=values[j]!;
        const length=.005+.485*Math.abs(v)/peak,radius=.86+length/2;
        if(j*stride<n)matrix.makeRotationZ(-a).scale(size.set(1,length,1))
          .setPosition(radius*Math.sin(a),.15+radius*Math.cos(a),.10);
        else matrix.makeScale(0,0,0);
        bars.place(j,matrix);
        bars.paint(j,v>=0?positive:negative);
      });
      bars.upload();
      ring.updateMatrixWorld();
      const centre=V(0,.15,.13).project(cam);
      const x=w*(centre.x+1)/2,y=h*(1-centre.y)/2;
      if(now.live){
        const p=powerAt(now.episode,frame);
        c.save();c.textAlign="center";c.fillStyle=p.bore>=0?pos:neg;
        c.font="600 13px system-ui";c.fillText(p.bore>=0?"Into bore":"From bore",x,y-9);
        c.font="600 16px ui-monospace,monospace";c.fillText(watt(p.bore),x,y+14);c.restore();
        leader(c,V(0,1.02,.1).project(cam),12,h*.17,"Jet drive",watt(p.jet),mint);
        leader(c,V(.79,-.29,.1).project(cam),w-12,h*.67,"Vortex loss",watt(p.loss),pos,true);
        return;
      }
      const ep=now.episode;
      const mean=(work[n]!-work[Math.max(0,n-window)]!)*ep.take.rate/Math.min(n,window);
      if(turbulent){
        const power=values[0]!;
        const card=ep.take.bank[ep.key]![0];
        c.save();c.textAlign="center";c.fillStyle=power>=0?pos:neg;
        c.font="600 13px system-ui";c.fillText("Turbulence",x,y-7);
        c.font="600 16px ui-monospace,monospace";c.fillText(watt(power),x,y+16);c.restore();
        leader(c,V(-.66,.69,.1).project(cam),12,h*.17,"Jet drive",watt(ep.at(frame,7)),mint);
        leader(c,V(.79,-.29,.1).project(cam),w-12,h*.67,"Into bore",watt(-ep.at(frame,8)),pos,true);
        leader(c,V(-.48,-.54,.1).project(cam),12,h*.71,"Lip RMS",(100*card[10]).toFixed(1)+"% of local",neg);
        return;
      }
      if(layer===3){
        // Keep the history in the face of the dial, even when the camera
        // orbits. The colour comes from plug work, independent of the two
        // displayed coordinates, which are staggered in mechanical time.
        const start=Math.max(ep.a,frame-window+1);
        let p=1e-9,q=1e-12;
        for(let f=start;f<=frame;f++){
          p=Math.max(p,Math.abs(ep.at(f,13)));
          q=Math.max(q,Math.abs(ep.at(f,3)));
        }
        const proj=(u:number,v:number)=>{
          const pt=V(.54*u,.15+.54*v,.13).project(cam);
          return {x:w*(pt.x+1)/2,y:h*(1-pt.y)/2,pt};
        };
        c.save();
        c.lineWidth=1;
        c.strokeStyle="#b0daca63";
        for(const s of [-1,1]){
          const a=proj(s*1.42,0),b=proj(0,s*1.42);
          c.beginPath();c.moveTo(a.x,a.y);c.lineTo(x,y);c.lineTo(b.x,b.y);c.stroke();
        }
        let u=x,v=y;
        c.lineWidth=1.8;
        for(let f=start;f<=frame;f++){
          const pt=proj(-ep.at(f,3)/q,ep.at(f,13)/p);
          if(f>start){
            c.globalAlpha=.12+.88*(1-(frame-f)/window)**3;
            c.strokeStyle=ep.at(f,8)<=0?pos:neg;
            c.beginPath();c.moveTo(u,v);c.lineTo(pt.x,pt.y);c.stroke();
          }
          u=pt.x;v=pt.y;
        }
        c.globalAlpha=1;c.fillStyle="#ffffec";
        c.beginPath();c.arc(u,v,4,0,tau);c.fill();c.restore();
        leader(c,proj(0,1).pt,12,h*.2,"Pressure","±"+p.toFixed(1)+" Pa",mint);
        leader(c,proj(1,0).pt,w-12,h*.18,"Flow","±"+(1000*q).toFixed(2)+" L/s",pos,true);
        leader(c,proj(-1,-1).pt,12,h*.7,"Into bore",watt(-ep.at(frame,8)),neg);
        return;
      }
      c.save();c.textAlign="center";
      const into=-ep.at(frame,8);
      c.fillStyle=into>=0?pos:neg;c.font="600 13px system-ui";c.fillText(into>=0?"Into bore":"From bore",x,y-9);
      c.font="600 16px ui-monospace,monospace";c.fillText(watt(into),x,y+14);
      c.fillStyle="#cededa";c.font="11px ui-monospace,monospace";
      c.fillText(signed(work[n]!*1e6)+" μJ",x,y+36);c.restore();
      leader(c,V(-.66,.69,.1).project(cam),12,h*.17,"Jet drive",watt(ep.at(frame,7)),mint);
      leader(c,V(.79,-.29,.1).project(cam),w-12,h*.67,"Vortex loss",watt(-ep.at(frame,9)),pos,true);
      leader(c,V(-.48,-.54,.1).project(cam),12,h*.71,window/48+" ms mean",watt(mean),neg);
    };
  }

  function air(m:Display) {
    const {key,take}=m.episode;
    const [l,r]=take.bank[key]![0], stopped=take.capped.includes(key);
    const speed=Math.sqrt(1.4*287.05*take.kelvin);
    const tube=add(new T.CylinderGeometry(r/l,r/l,1,36,1,true),barrel,0,0);
    for(const s of [-1,1])add(new T.TorusGeometry(r/l,.012,7,36).rotateX(Math.PI/2),brass,0,s*.5);
    if(stopped)add(new T.CylinderGeometry(r/l*1.08,r/l*1.08,.07,36),oak,0,.5);
    // The overview resolves signed source flow, not retarded pressure.
    // Draw two fans of outward / inward arrows at the actual ports.
    if(m.live){
      const spokes=band(new T.ConeGeometry(.028,1,8),32);
      const matrix=new T.Matrix4(),scale=V(1,1,1);
      const out=new T.Color(pos),into=new T.Color(neg);
      return ({frame}:Display,c:CanvasRenderingContext2D,cam:T.Camera)=>{
        const w=c.canvas.clientWidth,h=c.canvas.clientHeight;
        for(const side of [0,1]){
          const y=side-.5,q=1000*m.episode.read(3+side,frame);
          const extent=Math.min(.72,.66*Math.sqrt(Math.abs(q)));
          for(let j=0;j<16;j++){
            const a=(j+.5)*Math.PI/8;
            const radius=.10+extent/2;
            if(!q)matrix.makeScale(0,0,0);
            else matrix.makeRotationZ(a+(q<0?Math.PI:0)).scale(scale.set(1,extent,1))
              .setPosition(-radius*Math.sin(a),y+radius*Math.cos(a),.06);
            spokes.place(16*side+j,matrix);
            spokes.paint(16*side+j,q<0?into:out);
          }
          leader(c,V(0,y,.06).project(cam),side?w-12:12,h*(side?.17:.68),
            side?stopped?"Stopped":"Open end":"Mouth",signed(q,2)+" L/s",q<0?neg:pos,!!side);
        }
        spokes.upload();
      };
    }
    const ep=m.episode;
    const grid=new T.PlaneGeometry(5.4,3.64,188,128);
    const vertices=grid.getAttribute("position");
    const uv=grid.getAttribute("uv");
    // Keep the full ±.038 relief behind the stopper and the rolled rim.
    // Only the display offset changes. Retarded distances stay in x,y.
    const planeZ=-Math.max(1.08*r/l,r/l+.012)-.042;
    add(grid,field,0,0,planeZ);
    // Both ports lie on x=0. Opposite columns share both delays and
    // the edge fade, so evaluate each pair (or centre vertex) once.
    const width=grid.parameters.widthSegments+1;
    const range:{i:number,j:number,a:number,b:number,alpha:number}[]=[];
    for(let row=0;row<vertices.count;row+=width){
      for(let i=row,j=row+width-1;i<=j;i++,j--){
        const x=vertices.getX(i), y=vertices.getY(i);
        const fade=Math.max(0,Math.min(1,(2.7-Math.abs(x))*2.5,(1.82-Math.abs(y))*3));
        const alpha=fade*fade*(3-2*fade);
        uv.setY(i,.25+.5*alpha);
        uv.setY(j,.25+.5*alpha);
        range.push({i,j,a:Math.hypot(x,y+.5)*l,b:Math.hypot(x,y-.5)*l,alpha});
      }
    }
    const density=101325/(287.05*ep.take.kelvin);
    // A separate visual estimate of the direct wave, sampled at the
    // display clock. The audio uses the original mechanical time steps.
    const factor=density*ep.take.rate/(8*Math.PI);
    // All vertices interpolate the same two centred flow differences
    // at a given delay. Keep the decoded differences at Number precision.
    function differences(col:number){
      const delta=new Float64Array(ep.b-ep.a);
      for(let k=ep.a+1;k<ep.b-1;k++)delta[k-ep.a]=ep.at(k+1,col)-ep.at(k-1,col);
      return delta;
    }
    const mouth=differences(3),end=stopped?null:differences(4);
    function pressure(t:number,d:number,delta:Float64Array){
      const f=t-d*ep.take.rate/speed,k=Math.floor(f), u=f-k;
      if(k-1<ep.a||k+2>=ep.b)return 0;
      const i=k-ep.a;
      return (delta[i]!*(1-u)+delta[i+1]!*u)*factor/Math.max(2*r,d);
    }
    return ({frame,layer}:Display,c:CanvasRenderingContext2D,cam:T.Camera)=>{
      for(const {i,j,a,b,alpha} of range){
        const p=(layer===2?0:pressure(frame,a,mouth))+(!end||layer===1?0:pressure(frame,b,end));
        const v=Math.max(-1,Math.min(1,p*l/.32));
        const u=.5+v*(256/513); // ±1 at the end texel centres
        const z=v*.038*alpha;
        uv.setX(i,u);
        vertices.setZ(i,z);
        if(i!==j){
          uv.setX(j,u);
          vertices.setZ(j,z);
        }
      }
      uv.needsUpdate=vertices.needsUpdate=true;
      const w=c.canvas.clientWidth,h=c.canvas.clientHeight;
      const mic=V(1.18,0,planeZ).project(cam);
      const d=Math.hypot(.5,1.18)*l;
      const p=(layer===2?0:pressure(frame,d,mouth))+(!end||layer===1?0:pressure(frame,d,end));
      leader(c,mic,w-12,h*.52,"At "+Math.round(d*100)+" cm",signed(1000*p,1)+" mPa",neg,true);
      leader(c,V(0,.5).project(cam),w-12,h*.20,stopped?"Closed end":"Open end",stopped?"No flow":signed(ep.at(frame,4)*1000,2)+" L/s",pos,true);
      leader(c,V(0,-.5).project(cam),12,h*.6,"Mouth",signed(ep.at(frame,3)*1000,2)+" L/s",mint);
      tube.visible=true;
    };
  }
  return (m:Display)=>{
    const id=m.episode.take.take+(m.live&&m.lens==="work"?"":m.episode.key)+m.lens+(m.live?"-score":"");
    if(id!==token){
      token=id;
      barrel.color.setHex(m.episode.take.stock==="gold"?0xffc64b:0xa8b9c1);
      for(const child of world.children)if(child instanceof T.Mesh){
        child.geometry.dispose();
        if(!applied.includes(child.material))child.material.dispose();
      }
      world.clear();
      animate=(m.lens==="air"?air:m.lens==="work"?work:m.lens==="bore"?bores:lip)(m);
    }
    return animate;
  };
}
