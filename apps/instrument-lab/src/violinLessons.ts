import {type Field,type Meta,names,noteName,open,palette} from "./violinReplay";

const byId=(id:string)=>document.getElementById(id)!;
const context=(id:string)=>(byId(id) as HTMLCanvasElement).getContext("2d")!;
export const lessons:[number,string,string,number][]=[
  [1,"A chord in motion","Watch the bow start on G and D, then roll onto D and A. The middle string holds F while two different strings take turns carrying the outer voices. Listen for the second A played with a stopped finger.",1],
  [29,"Eight notes, one draw","The second beat begins a long slur. Follow the changing stops while the bow keeps moving in the same direction. The finger shortens the speaking length to raise the pitch.",5],
  [73,"A trill under one bow","At the end of the bar, a fingertip alternates the main note with its upper neighbour. Pin G to see the short transitions without losing sight of the lower string.",5],
  [85,"Inside the run","Groups of four quick notes share a bow. Follow the pressure through a string crossing and step across the transfer between the two strings.",1],
  [89,"An open D between two voices","Bach sets a low F and a high A around a recurring open D. Pin D and watch the same string take the bow twice in each four-note figure.",0],
  [121,"A sweep across the bridge","A short bass note opens a long rushing figure. Follow the changing sign of strain at a bridge waist as the treble carries the line.",4],
  [133,"D major","The return to D changes colour with F sharp. Look for a region of the top plate moving in the opposite direction to its neighbour. Isolate a mode to find a line of very little movement.",2],
  [157,"A climbing line","As the stops climb, look for a band that brightens and fades. Select it, then orbit the violin to find a direction where that resonance radiates less strongly.",7],
  [177,"The chorale","The same bow can excite two notes. Compare the forces on neighbouring notches. A string with no pressure from the hair can still move through its connection to the bridge.",4],
  [201,"Arpeggio II","In the second extended arpeggio the shifting chords cross the bridge repeatedly. Watch the arrows beneath the top. A reversal means energy is flowing back into the string.",3],
  [209,"The minor returns","The opening rhythm returns in D minor. Compare the pressure wave at the front row with the gallery. The radiation pattern stays the same, but sound reaches each seat by a different set of paths.",6],
  [241,"Triplets","The rolling figure now groups three notes to each bow. Listen for the accent at the turn and follow its three coloured notes in the bar below the stage.",0],
  [249,"The return","After a brief space the opening harmony returns. Toggle the E string during the next bar. Both instruments follow the same bow and finger movements.",1],
  [257,"One last D","The final D is stopped on the lowest string. Pin G and compare the lifting bow with the pressure still reaching the listener. The other strings, the body and the room continue to ring.",3]
];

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

export function score(m:Meta,bar:number,t:number,v:number,chosen:number){
  const c=context("voices");
  const width=Math.max(740,Math.round(2*c.canvas.clientWidth));
  if(c.canvas.width!==width)c.canvas.width=width;
  const {width:w,height:h}=c.canvas;
  c.clearRect(0,0,w,h);
  const start=m.bars[bar-1]!,stop=m.bars[bar]!;
  const x=(ms:number)=>57+(w-60)*(ms-start)/(stop-start);
  const y=(i:number)=>h*(3.5-i)/4;
  c.textBaseline="middle";c.font="500 27px 'Inter Variable',sans-serif";
  for(let i=0;i<4;i++){
    c.fillStyle=palette[i]!;c.fillText(names[i]!,10,y(i));
    c.fillStyle="#ffffff20";c.fillRect(57,y(i),w,i===chosen?3:1);
  }
  const chord=[];
  for(const [a,b,i,finger] of m.notes){
    if(b<=start)continue;
    if(a>=stop)break;
    const current=a<=t*1000&&t*1000<b;
    const ink=palette[i]!,label=noteName(open[i]!+finger);
    if(current)chord.push(label);
    const left=x(Math.max(start,a)),width=x(Math.min(stop,b))-left;
    c.fillStyle=ink+(current?"ff":"56");
    c.beginPath();c.roundRect(left,y(i)-19,Math.max(width-4,3),38,6);c.fill();
    if(width>c.measureText(label).width+20){
      c.fillStyle=current?"#0a141b":"#ffffff";c.fillText(label,left+9,y(i)+1);
    }
  }
  c.fillStyle="#fff6d8";c.fillRect(x(Math.min(stop,t*1000)),1,3,h);
  byId("chord").textContent=chord.join("  ·  ")||"Rest";
  byId("travel").textContent=Math.abs(v)<.001?"Bow at rest":(v<0?"←  ":"→  ")+Math.abs(v*100).toFixed(1)+" cm/s";
}

export function plan(m:Meta,seat:number){
  const c=context("room"),{width:w,height:h}=c.canvas;
  const [a,b]=m.room, [sx,sy,sz]=m.source;
  const [mx,my,mz]=m.seats[seat]! as [number,number,number];
  const s=Math.min((w-30)/b,(h-30)/a),x=(v:number)=>w/2+(v-b/2)*s,y=(u:number)=>h/2+(u-a/2)*s;
  c.clearRect(0,0,w,h);c.fillStyle="#0a1015";c.strokeStyle="#637276";c.lineWidth=3;
  c.fillRect(x(0),y(0),b*s,a*s);c.strokeRect(x(0),y(0),b*s,a*s);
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
  for(const [i,p] of [m.source,...m.seats].entries()){
    c.fillStyle=i===0?"#ffbf71":i===seat+1?"#7bedd3":"#89989d";
    c.beginPath();c.arc(x(p[1]!),y(p[0]!),8,0,Math.PI*2);c.fill();
    c.fillText(["Violin","Front","Gallery"][i]!,x(p[1]!)-23,y(p[0]!)+(i? -20:36));
  }
  const dist=Math.hypot(mx-sx,my-sy,mz-sz);
  byId("arrival").textContent=dist.toFixed(2)+" m direct path · "+(1000*dist/343).toFixed(1)+" ms at 343 m/s";
}

export function scopes(f:Field,sample:number,k:number,seat:number,view:number,width:number){
  const hair=view===1;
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
      c.beginPath();
      for(let u=-width/2;u<=width/2;u++){
        const value=f.scope.read(sample+u,ch);
        if(Number.isFinite(value))c.lineTo(w*(.5+u/width),h*(.5-.46*Math.tanh(value/range)));
        else c.moveTo(w*(.5+u/width),h/2);
      }
      c.stroke();
      if(Number.isFinite(sampled(ch))){
        c.fillStyle=c.strokeStyle;c.beginPath();c.arc(w/2,h*(.5-.46*Math.tanh(sampled(ch)/range)),5,0,Math.PI*2);c.fill();
      }
    }
    byId("value"+(j+1)).textContent=Number.isFinite(sampled(a))?
      [sampled(a),...(b<0?[]:[sampled(b)])].map(v=>v.toFixed(3)).join(" / ")+" "+unit:"…";
  }
  byId("index").textContent="Probe "+sample.toLocaleString("en-US")+"  ·  6 kHz";
}
