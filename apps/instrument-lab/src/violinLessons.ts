import {barEnd,type Cycle,type Field,type Meta,names,noteName,open,palette} from "./violinReplay";

const byId=(id:string)=>document.getElementById(id)!;
const context=(id:string)=>(byId(id) as HTMLCanvasElement).getContext("2d")!;
export const lessons:[number,string,string,number][]=[
  [1,"A chord in motion","Watch F hold on D as the bow rolls from G to open A. In Concert the ring finger takes the answering A on D. In bar two, listen to open A and E, then watch the little finger play E on A. On gold, both As need a finger.",1],
  [17,"Three notes on one bow","Follow the rise from F through G to A on the highest string. Watch the tip as the fingers change. Switch to Bow & load to spot the reversal. Compare where the two players take the E just before that rise.",8],
  [20,"How much weight can G take?","In Concert, listen to the long E and G near the end of the bar. Pin the E string. It plays the upper G. Then pin A, which plays the lower E. The player eases the load on the thinner wire to keep the notes in tune together.",1],
  [29,"Eight notes, one draw","The second beat begins a long slur. Follow the changing stops while the bow keeps moving in the same direction. The finger shortens the speaking length to raise the pitch.",5],
  [60,"One finger, two strings","Choose Concert and watch the index finger stop a fifth on G and D. As the bow reaches A, the index stays down on D. Follow the ring finger on A and listen for the middle finger taking over on C sharp.",10],
  [73,"A trill under one bow","At the end of the bar, a fingertip alternates the main note with its upper neighbour. Pin G to see the short transitions without losing sight of the lower string.",5],
  [85,"Inside the run","Groups of four quick notes share a bow. Follow the pressure through a string crossing and step across the transfer between the two strings.",1],
  [89,"An open D between two voices","Bach sets a low F and a high A around a recurring open D. Pin D and watch the same string take the bow twice in each four-note figure.",0],
  [91,"The two Ds","The F and E on the lowest string descend to D. The next D comes from the open string beside it. Compare the speaking lengths and listen to the change of colour.",5],
  [99,"A weight behind the bridge","Choose Concert. Listen for four C sharps on A in the middle of this bar. Pin G and look for the small brass weight behind the bridge. Even with the bow on A, a wave can travel down G, reflect off the weight and move the bridge again.",0],
  [121,"A sweep across the bridge","In Concert, listen to the bass at the start of three successive bars. Each time it gives way sooner to the rush above it. Watch the strain at the waist of the bridge change sign as the treble takes over.",4],
  [129,"Why change the E to hear the G?","Loop this bar and pin G. After two chords comes a lone low C. Switch between the two Matched performances. All four strings share the bridge, so even the onset of the C can change. Listen for the thin whistle on the wound setup.",1],
  [133,"D major","The return to D changes colour with F sharp. Look for a region of the top plate moving in the opposite direction to its neighbour. Isolate a mode to find a line of very little movement.",2],
  [157,"A climbing line","As the stops climb, look for a band that brightens and fades. Select it, then orbit the violin to find a direction where that resonance radiates less strongly.",7],
  [169,"Four low As","Choose Concert and switch from Notes to Bow & load. Count four amber strokes before the two high As. Watch the load fall to zero between strokes. Pin G and listen for how long the string keeps ringing after each lift.",1],
  [177,"The chorale","The same bow can excite two notes. Compare the forces on neighbouring notches. A string with no pressure from the hair can still move through its connection to the bridge.",4],
  [178,"Which voice holds?","In Concert, pin A. The finger holds D while the note above it falls from F sharp to E. Now pin E. Listen for that open string above the descending D, C sharp and B. Try the same bar in Matched · solid E and watch where the held notes end.",5],
  [181,"Across the middle string","In Concert, follow the first D on A. The bow rocks up to a high F sharp on E and back down to a low F sharp on D. Watch the load on A through both changes. In Matched · solid E, listen for where that middle voice falls away.",1],
  [197,"Rolling across three strings","Start on open D. Listen for F sharp on the A string and watch the bow reach the high D on E. Compare how long the bass lasts on each of the three rolls. Try Matched · solid E for a different attack.",5],
  [201,"Arpeggio II","The bow lingers over D, then rises to F sharp. Follow it rocking from the low pair of strings to the high pair. A reversal of the arrows under the top means energy is flowing back into the strings.",3],
  [209,"The minor returns","The opening rhythm returns in D minor. Compare the pressure wave at the front with the seat farthest away. The radiation pattern stays the same, but sound reaches each seat by a different set of paths.",6],
  [241,"Triplets","The rolling figure now groups three notes to each bow. Listen for the accent at the turn and follow its three coloured notes in the bar below the stage.",0],
  [248,"A lift without a reversal","In Concert, follow the rising scale from G onto open D. Pin D and use Next crossing. The bow keeps moving through the brief lift. Switch to Bow & load and find where the player finally reverses on the high G.",1],
  [249,"The return","After a brief space the opening harmony returns. In the next bar compare the two Matched performances. Both follow the same bow and finger movements.",1],
  [257,"One note on two strings","Start one bar earlier in Concert. The open D and the stopped D on G sound together. Watch the little finger rock on G through the change of bow. After the second stroke, both strings keep moving.",3]
];

// Two simultaneous port measurements. All six strips share the same
// saturating force axis. The RMS and bearing are raw channel statistics.
export function compareD(m:Meta,inspect:(window:number,string:number)=>void){
  const set=byId("comparisons");
  set.replaceChildren();
  const data=m.unisons??[];
  byId("unison").hidden=data.length!==3;
  for(const [j,study] of data.entries()){
    const button=document.createElement("button"),label=document.createElement("b");
    label.textContent=["Stopped on G","Open D","After the last lift"][j]!;
    button.append(label);
    button.dataset.window=String(study.index);
    for(const [k,series] of study.envelope.entries()){
      const text=document.createElement("span"),force=document.createElement("output");
      const wave=document.createElement("canvas"),ink=palette[k]!;
      text.style.color=ink;
      force.setAttribute("aria-live","off");
      force.textContent=(1000*study.rms[k]!).toFixed(1)+" mN RMS";
      text.append(names[k]+" · "+study.load[k]!.toFixed(2)+" N bow",force);
      wave.width=2*series.length;wave.height=126;
      wave.setAttribute("aria-hidden","true");
      const c=wave.getContext("2d")!;
      c.fillStyle="#82959c55";c.fillRect(0,62,wave.width,2);
      const y=(f:number)=>63-61*Math.tanh(f/.28);
      c.strokeStyle=ink;c.fillStyle=ink;c.lineWidth=2;
      c.beginPath();
      for(const [i,[lo,hi]] of series.entries()){
        c.lineTo(i*2,y((lo+hi)/2));
        c.fillRect(i*2,y(hi),2,Math.max(1,y(lo)-y(hi)));
      }
      c.stroke();button.append(text,wave);
    }
    button.onclick=()=>inspect(study.index,j===0?0:1);
    set.append(button);
  }
}

export function tour(m:Meta,go:(bar:number,view:number)=>void){
  const valid=lessons.filter(([bar])=>bar<m.bars.length);
  const buttons=valid.map(([bar,title,,view])=>{
    const button=document.createElement("button");
    const b=document.createElement("span");b.textContent="m. "+bar;
    button.append(b,title);button.onclick=()=>go(bar,view);
    byId("bookmarks").append(button);return button;
  });
  let active=-1;
  return (bar:number)=>{
    let i=valid.length-1;
    while(i>=0&&valid[i]![0]>bar)i--;
    if(i===active||i<0)return;
    const [start,title,body,view]=valid[i]!;
    active=i;
    buttons.forEach((button,k)=>button.setAttribute("aria-current",String(k===i)));
    byId("part").textContent="Bar "+start;
    byId("lesson").textContent=title;byId("text").textContent=body;
    byId("demonstrate").onclick=()=>go(start,view);
  };
}

// Cache the intersecting notes and bow plot for the current measure.
// Chords can have overlapping release times, including across a barline.
let cached:Field|undefined,measure=-1;
let notes:Meta["notes"]=[];
let plot:HTMLCanvasElement|undefined;
export function score(f:Field,bar:number,t:number,v:number,chosen:number,draw:boolean){
  const m=f.meta;
  const c=context("voices");
  const width=Math.max(740,Math.round(2*c.canvas.clientWidth));
  if(c.canvas.width!==width)c.canvas.width=width;
  const {width:w,height:h}=c.canvas;
  c.clearRect(0,0,w,h);
  const start=m.bars[bar-1]!,stop=barEnd(m,bar);
  if(cached!==f||measure!==bar){
    cached=f;measure=bar;
    notes=m.notes.filter(([a,b])=>b>start&&a<stop);
    plot=undefined;
  }
  const pad=draw?101:57;
  const x=(ms:number)=>pad+(w-pad-3)*(ms-start)/(stop-start);
  const y=(i:number)=>h*(3.5-i)/4;
  c.textBaseline="middle";c.font="500 27px 'Inter Variable',sans-serif";
  for(let i=0;i<4;i++){
    if(draw)continue;
    c.fillStyle=palette[i]!;c.fillText(names[i]!,10,y(i));
    c.fillStyle="#ffffff20";c.fillRect(57,y(i),w,i===chosen?3:1);
  }
  const chord=[];
  for(const [a,b,i,finger] of notes){
    const current=a<=t*1000&&t*1000<b;
    const ink=palette[i]!,label=noteName((m.tuning??open)[i]!+finger);
    if(current)chord.push(label);
    if(draw)continue;
    const left=x(Math.max(start,a)),width=x(Math.min(stop,b))-left;
    c.fillStyle=ink+(current?"ff":"56");
    c.beginPath();c.roundRect(left,y(i)-19,Math.max(width-4,3),38,6);c.fill();
    if(width>c.measureText(label).width+20){
      c.fillStyle=current?"#0a141b":"#ffffff";c.fillText(label,left+9,y(i)+1);
    }
  }
  let reading="";
  if(draw){
    const low=88,top=8,bottom=h-3;
    const pos=(m:number)=>low-(low-top)*m/.65;
    c.font="500 23px 'Inter Variable',sans-serif";
    for(const [text,yy] of [["Tip",top],["Frog",low],["3 N",low+31],["0 N",bottom]] as const){
      c.fillStyle="#c8d6d8";c.fillText(text,3,Math.max(14,Math.min(h-14,yy)));
      c.fillStyle="#bccdcc38";c.fillRect(pad,yy,w-pad,1.5);
    }
    if(!plot||plot.width!==w){
      plot=document.createElement("canvas");
      plot.width=w;plot.height=h;
      const g=plot.getContext("2d")!;
      g.beginPath();
      for(let i=Math.floor(start/10);i*10<stop;i++){
        const at=(i-f.first)*30,left=x(Math.max(start,i*10)),right=x(Math.min(stop,i*10+10));
        g.lineTo(left,pos(f.frames[at]!));
        let base=bottom;
        for(let k=0;k<4;k++){
          const height=f.frames[at+6+k]!*(bottom-low-31)/3;
          g.fillStyle=palette[k]!;
          g.fillRect(left,base-height,right-left+.3,height);
          base-=height;
        }
      }
      g.lineWidth=3.5;g.strokeStyle="#ffd89c";g.stroke();
    }
    c.drawImage(plot,0,0);
    const at=30*Math.min(f.frames.length/30-1,Math.floor(t*100+1e-6)-f.first);
    const distance=f.frames[at]!,load=f.frames[at+6]!+f.frames[at+7]!+f.frames[at+8]!+f.frames[at+9]!;
    reading="\n"+(distance*100).toFixed(1)+" cm · "+load.toFixed(2)+" N";
    c.fillStyle="#ffe5b7";c.beginPath();c.arc(x(Math.min(stop,t*1000)),pos(distance),7,0,Math.PI*2);c.fill();
  }
  c.fillStyle="#fff6d8";c.fillRect(x(Math.min(stop,t*1000)),1,3,h);
  byId("chord").textContent=chord.join("  ·  ")||"Rest";
  byId("travel").textContent=(Math.abs(v)<.001?"Bow at rest":(v<0?"←  ":"→  ")+Math.abs(v*100).toFixed(1)+" cm/s")+reading;
}

/** Where each recording of a take was heard. */
export const places=(m:Meta)=>[m.front?"Front · stereo":"Front row",...(m.platform?["Floor","Balcony"]:["Gallery","Side box"])];

export function plan(m:Meta,seat:number){
  const c=context("room"),{width:w,height:h}=c.canvas;
  const [a,b]=m.room, [sx,sy,sz]=m.source;
  const [mx,my,mz]=m.seats[seat]! as [number,number,number];
  const s=Math.min((w-30)/b,(h-30)/a),x=(v:number)=>w/2+(v-b/2)*s,y=(u:number)=>h/2+(u-a/2)*s;
  c.clearRect(0,0,w,h);c.fillStyle="#0a1015";c.strokeStyle="#637276";c.lineWidth=3;
  c.fillRect(x(0),y(0),b*s,a*s);
  if(m.platform){
    const [x0,x1,z0,z1]=m.platform;
    c.fillStyle="#2b2018";c.fillRect(x(z0),y(x0),(z1-z0)*s,(x1-x0)*s);
  }
  c.strokeRect(x(0),y(0),b*s,a*s);
  c.setLineDash([7,6]);
  for(const [axis,v] of [[0,0],[0,a],[1,0],[1,b]] as const){
    const image=[mx,my];image[axis]=2*v-image[axis]!;
    const t=(v-m.source[axis])/(image[axis]-m.source[axis]);
    c.strokeStyle="#c99a645e";
    c.beginPath();c.moveTo(x(sy),y(sx));
    c.lineTo(x(sy+(image[1]!-sy)*t),y(sx+(image[0]!-sx)*t));c.lineTo(x(my),y(mx));c.stroke();
  }
  c.setLineDash([]);c.strokeStyle="#f3c987";c.lineWidth=4;
  c.beginPath();c.moveTo(x(sy),y(sx));c.lineTo(x(my),y(mx));c.stroke();
  c.font="500 21px Inter, sans-serif";
  const stereo=!!m.front, names=places(m).map(name=>name.split(" ").at(-1)!);
  for(const [i,p] of [m.source,...m.seats].entries()){
    c.fillStyle=i===0?"#ffbf71":i===seat+1?"#7bedd3":"#89989d";
    c.beginPath();c.arc(x(p[1]!),y(p[0]!),8,0,Math.PI*2);c.fill();
    c.fillText(["Violin",stereo?"Pair":"Front",...names.slice(1)][i]!,Math.max(x(0)+8,x(p[1]!)-23),y(p[0]!)+(i? -20:36));
  }
  // Pickups are too close to separate at this scale. Show the actual
  // look directions projected onto the room floor at each capsule.
  if(stereo&&seat===0){
    c.strokeStyle="#7bedd3";
    for(const {point,axis} of m.capsules!)if(axis){
      c.beginPath();c.moveTo(x(point[1]!),y(point[0]!));
      c.lineTo(x(point[1]!-.7*axis[1]!),y(point[0]!-.7*axis[0]!));c.stroke();
    }
  }
  const dist=Math.hypot(mx-sx,my-sy,mz-sz);
  byId("arrival").textContent=(stereo&&seat===0?"Left mic · ":"")+dist.toFixed(2)+" m direct path · "+(1000*dist/343).toFixed(1)+" ms at 343 m/s";
}

// Keep the full-rate curves in sample coordinates for each window.
// Move the origin under the cursor instead of retracing thousands of
// points at each step. There is no filter or interpolation of the data.
const traces=new WeakMap<Cycle,Map<number,Path2D>>();

export function scopes(f:Field,sample:number,k:number,seat:number,view:number,width:number){
  const hair=view===1;
  if(f.scope.cycle)width*=16;
  byId("scopeTitle").textContent=hair?"Slip · both edges":"Bow traction";
  byId("reaction").textContent=names[k]+" · across / inward";
  const rows:[number,number,number,string,string][]=[
    [hair?9:0,hair?10:-1,hair?4:1.3,"#f7c17e",hair?"m/s":"N"],
    [1+k,5+k,1.25,palette[k]!,"N"],[12+seat,-1,.35,"#94bcff","Pa"]];
  for(const [j,[a,b,range,colour,unit]] of rows.entries()){
    const c=context("scope"+(j+1)),{width:w,height:h}=c.canvas;
    c.clearRect(0,0,w,h);
    c.fillStyle="#c8eaff24";
    for(let i=0;i<=12;i++)c.fillRect(w*i/12,3,i===6?3:1,h-6);
    c.fillRect(0,h/2,w,1);
    const sampled=(ch:number)=>f.scope.read(sample,ch);
    for(const ch of [b,a]){
      if(ch<0)continue;
      c.strokeStyle=ch===a?colour:"#8ea9d4";c.lineWidth=ch===a?2.8:1.4;
      const cycle=f.scope.cycle;
      if(cycle){
        let paths=traces.get(cycle);
        if(!paths){paths=new Map();traces.set(cycle,paths)}
        let path=paths.get(ch);
        if(!path){
          path=new Path2D();
          for(let i=cycle.start;i<cycle.end;i++)
            path.lineTo(i-cycle.start,h*(.5-.46*Math.tanh(cycle.read(i,ch)/range)));
          paths.set(ch,path);
        }
        // All scope canvases have the same height. Apply the scale to
        // the path, leaving the stroke width in device pixels.
        const segment=new Path2D();
        segment.addPath(path,{a:w/width,e:w*(.5-(sample-cycle.start)/width)});
        c.stroke(segment);
      }else{
        c.beginPath();
        for(let u=-width/2;u<=width/2;u++){
          const value=f.scope.read(sample+u,ch);
          if(Number.isFinite(value))c.lineTo(w*(.5+u/width),h*(.5-.46*Math.tanh(value/range)));
          else c.moveTo(w*(.5+u/width),h/2);
        }
        c.stroke();
      }
      if(Number.isFinite(sampled(ch))){
        c.fillStyle=c.strokeStyle;c.beginPath();c.arc(w/2,h*(.5-.46*Math.tanh(sampled(ch)/range)),5,0,Math.PI*2);c.fill();
      }
    }
    byId("value"+(j+1)).textContent=Number.isFinite(sampled(a))?
      [sampled(a),...(b<0?[]:[sampled(b)])].map(v=>v.toFixed(3)).join(" / ")+" "+unit:"…";
  }
  byId("index").textContent=f.scope.cycle?"Sample "+sample.toLocaleString("en-US")+"  ·  96 kHz":
    "Probe "+sample.toLocaleString("en-US")+"  ·  6 kHz";
}

let backdrop:{cycle:Cycle;k:number;image:HTMLCanvasElement}|undefined;

// Force vs conjugate velocity over the preceding 8 ms, with two-axis
// power over the entire 40 ms window. Physical axes shared by both takes.
export function exchange(f:Field,n:number,k:number){
  const cycle=f.scope.cycle!;
  const left=context("orbit"),right=context("exchange");
  const mint="#79e8d3",amber="#ffc078",dim="#435960";
  function grid(c:CanvasRenderingContext2D){
    const {width:w,height:h}=c.canvas;
    c.clearRect(0,0,w,h);c.fillStyle=dim;
    c.fillRect(0,h/2,w,1);c.fillRect(w/2,0,1,h);
    c.font="500 21px 'Inter Variable', sans-serif";
  }
  function dot(c:CanvasRenderingContext2D,x:number,y:number){
    c.fillStyle="#fffadc";c.beginPath();c.arc(x,y,6,0,Math.PI*2);c.fill();
  }
  const rw=Math.round(234*right.canvas.clientWidth/Math.max(1,right.canvas.clientHeight));
  if(rw>100&&right.canvas.width!==rw)right.canvas.width=rw;
  grid(left);
  const {width:w,height:h}=left.canvas;
  left.fillStyle="#79e8d30c";left.fillRect(w/2,0,w/2,h/2);left.fillRect(0,h/2,w/2,h/2);
  left.fillStyle="#adc3c6";left.fillText("↑ mm/s",w/2+8,24);left.fillText("N →",w-54,h/2-9);
  left.lineWidth=2.2;
  const x=(i:number)=>w*(.5+.48*Math.tanh(cycle.read(i,1+k)/.45));
  const y=(i:number)=>h*(.5-.44*Math.tanh(cycle.read(i,16+k)/.028));
  for(let i=Math.max(cycle.start+1,n-768);i<=n;i++){
    left.globalAlpha=1-.92*(n-i)/768;
    left.strokeStyle=cycle.read(i,1+k)*cycle.read(i,16+k)>0?mint:amber;
    left.beginPath();left.moveTo(x(i-1),y(i-1));left.lineTo(x(i),y(i));left.stroke();
  }
  left.globalAlpha=1;dot(left,x(n),y(n));
  const magnification=cycle.end-cycle.start,scale=right.canvas.width/(magnification-1);
  const power=(i:number)=>1000*(cycle.read(i,k+1)*cycle.read(i,k+16)+cycle.read(i,k+5)*cycle.read(i,k+20));
  // Only the marker moves at 1/400 speed. Preserve every signed sample
  // and integration step in the backdrop until a selection changes.
  if(backdrop?.cycle!==cycle||backdrop.k!==k||backdrop.image.width!==right.canvas.width){
    const image=document.createElement("canvas");
    image.width=right.canvas.width;image.height=h;
    const g=image.getContext("2d")!;
    grid(g);
    let energy=0;
    for(let i=cycle.start;i<cycle.end;i++){
      const p=power(i);
      energy+=p*1000/f.meta.rate;
      g.fillStyle=p>0?"#79e8d380":"#ffbe7278";
      g.fillRect((i-cycle.start)*scale,h/2,1,-h*.32*Math.tanh(p/8));
    }
    g.font="500 21px 'Inter Variable', sans-serif";
    g.fillStyle=mint;g.fillText("Into the body",12,30);
    g.fillStyle=amber;g.fillText("Back to the string",12,h-10);
    g.fillStyle="#c4d9da";g.textAlign="right";
    g.fillText("40 ms net  "+energy.toFixed(2)+" µJ",g.canvas.width-12,30);
    g.textAlign="left";
    backdrop={cycle,k,image};
  }
  right.clearRect(0,0,right.canvas.width,h);
  right.drawImage(backdrop.image,0,0);
  const cursor=scale*(n-cycle.start);
  right.fillStyle="#f9f5e7";right.fillRect(cursor,0,2,h);
  dot(right,cursor,h/2-h*.32*Math.tanh(power(n)/8));
  byId("instant").textContent=names[k]+" · "+power(n).toFixed(2)+" mW";
  byId("elapsed").textContent=((n-cycle.start)/96).toFixed(3)+" ms";
}

// Plot both spectra at the same frequencies, with absolute scales in
// their own units. Changes in microphone or material preserve the cursor.
export function bandInspector(){
  const canvas=context("partials"),range=byId("frequency") as HTMLInputElement;
  let force:Float64Array|undefined,pressure:Float64Array|undefined;
  let string=-1,mic=-1,stereo=false;
  const buttons=[byId("notchPeak"),byId("seatPeak")] as HTMLButtonElement[];
  const ink=["#79dbc8","#f6bd73"];
  function draw(){
    if(!force||!pressure||!canvas.canvas.clientWidth)return;
    const w=canvas.canvas.width=2*canvas.canvas.clientWidth,h=canvas.canvas.height=2*canvas.canvas.clientHeight;
    const x=(hz:number)=>16+(w-32)*(hz-25)/4975;
    const step=(h/2-25)/5,base=h/2;
    canvas.fillStyle="#afc4bd35";
    for(let i=-5;i<=5;i++)canvas.fillRect(0,base+i*step,w,1);
    canvas.font="20px 'JetBrains Mono', monospace";
    for(let i=0;i<=5;i++){
      canvas.fillStyle="#afc4bd35";
      const p=x(i?i*1000:25);
      canvas.fillRect(p,25,1,h-50);
      canvas.textAlign=i===0?"left":i===5?"right":"center";
      canvas.fillStyle="#adc3c6";
      canvas.fillText(i?i+" kHz":"25 Hz",p,h-4);
    }
    const hz=Number(range.value),j=hz/25-1;
    for(const [side,bands] of [force,pressure].entries()){
      const dir=side?1:-1;
      canvas.fillStyle=ink[side]!;
      const width=Math.max(2,(w-32)/199*.76);
      bands.forEach((amp,i)=>{
        const size=step*Math.max(0,Math.min(5,4+Math.log10(amp)));
        canvas.fillRect(x(25*(i+1))-width/2,base,width,dir*size);
      });
      canvas.textAlign=side?"right":"left";
      canvas.fillText(side?"↓ pressure · Pa":"↑ force · N",side?w-12:12,19);
    }
    canvas.fillStyle="#fffadc";canvas.fillRect(x(hz)-1.5,24,3,h-48);
    const value=(v:number)=>v===0?"0":(1000*v).toPrecision(3);
    const label=hz+" Hz · "+names[string]+" notch "+value(force[j]!)+" mN · "+
      [stereo?"Front L":"Front","Gallery","Box"][mic]+" "+value(pressure[j]!)+" mPa";
    byId("bin").textContent=label;
    range.setAttribute("aria-valuetext",label);
  }
  range.oninput=draw;
  new ResizeObserver(draw).observe(canvas.canvas);
  return (f:Field,k:number,seat:number)=>{
    const cycle=f.scope.cycle!;
    const a=cycle.spectrum(1+k),b=cycle.spectrum(12+seat);
    if(force===a&&pressure===b)return;
    force=a;pressure=b;string=k;mic=seat;stereo=!!f.meta.front;
    [a,b].forEach((bands,i)=>{
      const peak=Math.max(...bands),hz=(bands.indexOf(peak)+1)*25;
      const button=buttons[i]!;
      button.disabled=peak===0;
      button.textContent=(i?"Seat":names[k]+" notch")+(peak?" · "+hz+" Hz":" · silent");
      button.onclick=()=>{range.value=String(hz);draw()};
    });
    draw();
  };
}
