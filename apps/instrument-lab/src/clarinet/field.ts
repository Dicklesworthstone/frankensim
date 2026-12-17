import { GRID, KEYS, POSE, ROWS, type Geometry, type Outlet } from "./engine";
import { drawOn } from "./stage";

// Display only. The two planes are pressure in Pa, sampled 1 cm apart.
const area=GRID*ROWS;
const microphones=[
  {x:100,y:15,name:"Side",value:"side"},
  {x:150,y:60,name:"Axial",value:"dry"},
];
const format=(p:number)=>Math.abs(p)<.0005?"0":(p>0?"+":"−")+Math.round(Math.abs(p)*1000);

export class FieldView {
  private raster=document.createElement("canvas");
  private paint=this.raster.getContext("2d")!;
  private image=new ImageData(GRID,ROWS);
  private scale=1;
  private left=0;
  private top=0;
  private point?:{x:number;y:number};

  private spot={x:135,y:25};
  reset() {this.spot={x:135,y:25};this.point=undefined;}
  private inspecting=false;
  inspect(active:boolean) {
    if(active!==this.inspecting) this.point=undefined;
    this.inspecting=active;
  }

  constructor(readonly canvas:HTMLCanvasElement,listen:(position:string)=>void,
    move:(x:number,z:number)=>boolean) {
    this.raster.width=GRID;this.raster.height=ROWS;
    const probe=(e:PointerEvent)=>{
      const x=Math.round((e.offsetX-this.left)/this.scale);
      const y=Math.round((e.offsetY-this.top)/this.scale);
      this.point=x>=0&&x<GRID&&y>=0&&y<ROWS?{x,y}:undefined;
    };
    canvas.onpointermove=probe;
    canvas.onpointerleave=e=>{ if(!this.inspecting && e.pointerType==="mouse") this.point=undefined; };
    const place=(x:number,y:number)=>{
      if(move(x-100,60-y)) {
        this.spot={x,y};
        this.point=undefined;
        listen("spot");
      }
    };
    canvas.onkeydown=e=>{
      const arrow=["ArrowLeft","ArrowRight","ArrowUp","ArrowDown"].indexOf(e.key);
      if(arrow<0)return;
      e.preventDefault();
      const d=(e.shiftKey?5:1)*(arrow%2===0?-1:1);
      const from=this.inspecting && this.point ? this.point : this.spot;
      const x=from.x+(arrow<2?d:0), y=from.y+(arrow>=2?d:0);
      if(this.inspecting) {
        this.point={x:Math.max(0,Math.min(GRID-1,x)),y:Math.max(0,Math.min(ROWS-1,y))};
      } else place(x,y);
    };
    canvas.onpointerup=e=>{
      if(e.button!==0)return;
      probe(e);
      // A historical slice cannot be re-recorded at a new microphone.
      // Keep the cursor on that slice even when the user moves to the scrubber.
      if(this.inspecting)return;
      for(const m of microphones) {
        if(Math.hypot(e.offsetX-this.left-this.scale*m.x,e.offsetY-this.top-this.scale*m.y)<20){
          this.point=undefined;listen(m.value);return;
        }
      }
      if(this.point)place(this.point.x,this.point.y);
    };
  }

  draw(p:Geometry,s:Float32Array,field:Float32Array,path:Outlet,position:string,body:boolean) {
    const {ctx,w,h}=drawOn(this.canvas);
    const small=w<590, header=small?44:58;
    const d=this.scale=Math.min((h-header)/ROWS,(w-8)/GRID);
    const left=this.left=(w-(GRID-1)*d)/2, top=this.top=(h+header-(ROWS-1)*d)/2;
    const X=(i:number)=>left+i*d, Y=(j:number)=>top+j*d;
    const pressure=(i:number)=>(path==="bell"?0:field[i]!)+(path==="holes"?0:field[i+area]!);
    const pixels=this.image.data;
    // Continuous, fixed compression of colour only. Values at the pins
    // and probe are the signed, unscaled pressures.
    for(let i=0;i<area;i++){
      const value=pressure(i), t=Math.abs(value)/(.21+Math.abs(value));
      pixels[4*i]=16+t*(value>0?250:94);
      pixels[4*i+1]=40+t*(value>0?153:196);
      pixels[4*i+2]=37+t*(value>0?70:179);
      pixels[4*i+3]=255;
    }
    this.paint.putImageData(this.image,0,0);
    ctx.drawImage(this.raster,left-d/2,top-d/2,GRID*d,ROWS*d);
    ctx.fillStyle="#edfff64d";
    for(let x=0;x<GRID;x+=10)for(let y=0;y<ROWS;y+=10)ctx.fillRect(X(x),Y(y),1.4,1.4);
    const font=(small?10:12)+"px 'JetBrains Mono',monospace";
    ctx.font=font;ctx.textBaseline="middle";
    function tag(x:number,y:number,line:string,active=false){
      const a=ctx.measureText(line).width+15;
      const start=Math.min(w-a-3,Math.max(3,x-a/2));
      ctx.fillStyle=active?"#e9efe4":"#081c1cea";
      ctx.beginPath();ctx.roundRect(start,y-10,a,20,5);ctx.fill();
      ctx.fillStyle=active?"#123d36":"#f5f3eb";
      ctx.fillText(line,start+7.5,y);
    }
    const axis=Y(60);
    const station=(u:number)=>X(100+100*(u-p.length));
    ctx.lineCap="round";
    ctx.strokeStyle="#102825";
    ctx.lineWidth=10*d;ctx.beginPath();ctx.moveTo(station(0),axis);ctx.lineTo(X(100),axis);ctx.stroke();
    if(!body){
      ctx.lineWidth=1.25;ctx.strokeStyle="#ecede5";ctx.fillStyle="#061616";
      ctx.beginPath();
      for(const sign of [-1,1]) {
        const pieces=p.pieces;
        for(let i=0;i<pieces.length;i++){
          const part=pieces[sign<0?i:pieces.length-1-i]!;
          const x=sign<0?part.x0:part.x1,r=sign<0?part.r0:part.r1;
          ctx.lineTo(station(x),axis+sign*d*100*r);
        }
        ctx.lineTo(station(sign<0?p.length:0),axis+sign*d*100*(sign<0?pieces.at(-1)!.r1:pieces[0]!.r0));
      }
      ctx.closePath();ctx.fill();ctx.stroke();
    }
    p.holes.forEach((hole,j)=>{
      const lift=s[KEYS+j]!;
      if(!lift)return;
      ctx.fillStyle="#f9d494";ctx.beginPath();
      ctx.arc(station(hole.x),axis-(Math.cos(hole.azimuth)>=0?1:-1)*d*4,1+1.5*lift,0,2*Math.PI);
      ctx.fill();
    });
    for(const m of microphones) {
      const x=X(m.x), y=Y(m.y), active=(position==="room"?"dry":position)===m.value;
      ctx.lineWidth=1;ctx.setLineDash([3,5]);ctx.strokeStyle="#ffffffe0";
      ctx.beginPath();ctx.moveTo(X(100),axis);ctx.lineTo(x,y);ctx.stroke();ctx.setLineDash([]);
      ctx.beginPath();ctx.arc(x,y,6,0,2*Math.PI);
      ctx.fillStyle=active?"#fff9d7":"#102825";ctx.fill();ctx.stroke();
      if(position!=="camera" || m.value!=="side")
        tag(x,y-20,m.name+" "+format(pressure(m.y*GRID+m.x))+" mPa",active);
    }
    if(position==="camera" && s[POSE+1]!>0){
      const a=s[POSE]!*100,b=s[POSE+1]!*100;
      // Some camera tracks go just beyond the raster. Draw the true
      // location in the margin and leave pressure reporting to the WAV.
      const x=X(100+a),y=Y(60-b);
      ctx.lineWidth=1.6;ctx.strokeStyle="#ffe6a2";
      ctx.beginPath();ctx.moveTo(X(100),axis);ctx.lineTo(x,y);ctx.stroke();
      ctx.beginPath();ctx.arc(x,y,8,0,2*Math.PI);ctx.stroke();
      ctx.fillStyle="#ffe6a2";ctx.beginPath();ctx.arc(x,y,4,0,2*Math.PI);ctx.fill();
      if(!this.point)tag(w*.56,Y(80),"Stand "+Math.round(Math.hypot(a,b))+" cm · "+
        Math.round(Math.atan2(b,a)*180/Math.PI)+"°",true);
    }
    if(position==="spot"){
      const {x,y}=this.spot;
      ctx.strokeStyle="#ffe6a2";
      ctx.setLineDash([3,4]);ctx.beginPath();ctx.moveTo(X(100),axis);ctx.lineTo(X(x),Y(y));ctx.stroke();ctx.setLineDash([]);
      ctx.beginPath();ctx.arc(X(x),Y(y),8,0,2*Math.PI);ctx.stroke();
      ctx.fillStyle="#ffe6a2";ctx.beginPath();ctx.arc(X(x),Y(y),4,0,2*Math.PI);ctx.fill();
      if(!this.point)tag(w*.54,Y(y>68?8:80),"Spot "+Math.round(Math.hypot(x-100,y-60))+" cm · "+
        Math.round(Math.atan2(60-y,x-100)*180/Math.PI)+"° · "+format(pressure(y*GRID+x))+" mPa",true);
    }
    ctx.fillStyle="#f4f7ed";
    ctx.fillRect(X(5),Y(79),20*d,1.5);ctx.fillText("20 cm",X(5),Y(79)-10);
    const point=this.point;
    if(point){
      const {x,y}=point, i=y*GRID+x;
      ctx.lineWidth=1;ctx.beginPath();ctx.arc(X(x),Y(y),4,0,2*Math.PI);ctx.stroke();
      const dead=Math.hypot(Math.max(0,x-100,100-p.length*100-x),y-60)<=5;
      tag(w*.5,Y(80),dead?"Inside near-field mask":
        "Bell "+format(field[i+area]!)+"  Holes "+format(field[i]!)+"  Sum "+format(field[i]!+field[i+area]!)+" mPa");
    }
    ctx.textAlign="right";ctx.fillStyle="#d2e3d9";
    ctx.fillText(small?"1.4 kHz LP":"Pressure · 1.4 kHz low-pass",w-(small?13:24),small?26:37);
    ctx.textAlign="left";
    return {axis,scale:d};
  }
}
