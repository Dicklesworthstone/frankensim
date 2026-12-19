import {blue,clamp,gold,milk,mint,muted,rose} from "./observatory.ts";
import type {Recording} from "./studyArchive.ts";
import type {Inset} from "./recitalStage.ts";
import {wavefront} from "./wavefront.ts";

export function labels(a:Recording,frame:number,probe:number,enabled:boolean,forces:boolean):Inset{
  const mm=(i:number)=>a.g[i]!*1000;
  return (c,point,w,h,view,row,home)=>{
    if(view==="radiation"&&home){
      wavefront(c,a,frame,w,h,enabled);
      return;
    }
    if(!enabled||!home)return;
    const compact=w<555;
    const px=compact?10:12;
    c.font=px+"px 'JetBrains Mono', monospace";c.textBaseline="middle";
    function path(x:number,y:number,u:number,v:number,color:string,width=1){
      c.beginPath();c.strokeStyle=color;c.lineWidth=width;c.moveTo(x,y);c.lineTo(u,v);c.stroke();
    }
    function bead(x:number,y:number,r:number,color:string){
      c.beginPath();c.arc(x,y,r,0,2*Math.PI);c.fillStyle=color;c.fill();
    }
    function text(s:string,x:number,y:number,color:string){
      c.textAlign="center";c.fillStyle=color;c.fillText(s,x,y);
    }
    function call(p:readonly [number,number],x:number,y:number,s:string,color:string){
      const width=c.measureText(s).width+18;
      x=clamp(x,width/2+7,w-width/2-7);
      const edge=clamp(p[0],x-width/2+8,x+width/2-8);
      path(p[0],p[1],edge,y,color+"c9");
      bead(...p,5,color+"49");bead(...p,2.3,color);
      c.fillStyle="#09171be6";c.strokeStyle=color+"65";c.lineWidth=.8;
      c.beginPath();c.roundRect(x-width/2,y-px*.6-6,width,px*1.2+12,5);c.fill();c.stroke();
      text(s,x,y,color);
    }
    if(view==="whistle"){
      const tip=point(0,mm(25));
      const pos=point(mm(8)*.29,0);
      call(tip,w*.17,h*(compact?.635:.55),"Jet  "+row[2]!.toFixed(1)+" m/s",gold);
      const material=a.source.wall.aurum?"14K gold":"Brass";
      call(pos,w*.4,h*.20,compact?material:(mm(11)).toFixed(2)+" mm · "+material,milk);
      const y=h*.34;
      for(let j=0;j<6;j++){
        const [x1,y1]=point(mm(28+(5-j)*4),mm(10));
        const x=w*(.55+.066*j);
        path(x,y+10,x1,y1,mint+"78");
        const r=compact?6.7:10;
        bead(x,y,r+1.6,"#0d2024");bead(x,y,r,mint);bead(x,y,r-1.4,"#0d2024");
        bead(x,y,(r-1.4)*Math.sqrt(clamp(1-row[157-j]!)),mint);
      }
      text(compact?"Closed = filled":"Finger coverage  ·  filled is shut",w*.714,y-26,mint);
      const [bx,by]=point(a.source.wall.balance,0);
      const dy=compact?12:23;
      c.beginPath();c.moveTo(bx,by+dy);c.lineTo(bx-6,by+dy+10);c.lineTo(bx+6,by+dy+10);
      c.closePath();c.fillStyle=milk;c.fill();
      text("Balance",bx,by+dy+21,milk);
      const f=point(mm(8),0);
      call(f,w*.62,h*(compact?.77:.845),"Foot  "+(row[15]!*1e6).toFixed(1)+" mL/s",blue);
    }else if(view==="holes"){
      for(let j=0;j<6;j++){
        const i=5-j,[x,y]=point(mm(28+i*4),mm(10));
        const q=row[158+i]!*1e6,open=row[152+i]!;
        const color=q<0?blue:gold,dx=compact?0:6;
        const r=compact?9:12;
        path(x,y-r,x-dx,h*.25,mint+"99");
        bead(x-dx,h*.25,r+1.5,mint);bead(x-dx,h*.25,r,"#11252b");
        text((j<3?"L":"R")+(j%3+1),x-dx,h*.25,mint);
        path(x,y+r,x,h*.74,color+"88");
        text((q>0?"+":"")+q.toFixed(compact?0:1),x,h*(compact?.75:.78),color);
        text(Math.round(100*open)+"%",x,h*(compact?.81:.85),milk);
      }
    }else if(view==="column"){
      const k=Math.floor(frame/16);
      const base=h*.74,scale=h/7000;
      const ax=(i:number)=>point(mm(8)*i/110,0)[0];
      path(ax(0),base,ax(110),base,muted+"55");
      for(const sign of [1,-1]){
        c.beginPath();c.moveTo(ax(0),base);
        for(let i=0;i<111;i++)
          c.lineTo(ax(i),base+sign*scale*a.rms(k,i));
        c.lineTo(ax(110),base);c.fillStyle=blue+"3d";c.fill();
      }
      c.beginPath();
      for(let i=0;i<111;i++)c.lineTo(ax(i),base-scale*row[16+i]!);
      c.strokeStyle=gold;c.lineWidth=1.6;c.stroke();
      for(let j=0;j<6;j++){
        const [x,y]=point(mm(28+4*j),mm(9));
        const open=row[152+j]!;
        path(x,y,x,h*.30,mint+"aa");
        bead(x,h*.30,5,mint);bead(x,h*.30,4*Math.sqrt(open),"#0c2731");
      }
      call(point(mm(8)*probe/110,0),clamp(ax(probe),w*.18,w*.76),h*.19,
        (mm(8)*probe/110).toFixed(1)+" mm  ·  "+row[16+probe]!.toFixed(1)+" Pa",gold);
      path(ax(probe),h*.5,ax(probe),base-scale*row[16+probe]!,gold+"99");
      bead(ax(probe),base-scale*row[16+probe]!,3,gold);
    }else{
      const width=mm(19),edge=mm(25),jet=edge-mm(26);
      const u=point(-width*.5,jet),v=point(width*.5,edge);
      path(u[0],u[1],v[0],u[1],milk+"70");
      // Ghosts are six consecutive measured profiles. No time interpolation.
      if(row[5]!>0)for(let i=6;i>0;i--){
        const field=a.sample(frame-i);
        if(!field)continue;
        c.beginPath();
        for(let k=0;k<25;k++)c.lineTo(...point(width*(k/24-.5),jet+field[127+k]!*1000));
        c.globalAlpha=(7-i)*.087;c.strokeStyle=mint;c.lineWidth=1.5;c.stroke();
        c.globalAlpha=1;
      }
      if(forces){
        const force=row[10]!*1000;
        const [x,y]=point(0,edge-.3);
        const length=clamp(force*9,-h*.21,h*.21);
        const color=force<0?rose:mint;
        path(x,y,x,y-length,color,3.5);
        if(Math.abs(length)>6)for(const sign of [-1,1])
          path(x,y-length,x+6*sign,y-length+Math.sign(length)*7,color,2);
        call([x,y-length],w*.64,h*.78,"Dipole  "+force.toFixed(2)+" mN",color);
      }else{
        call(point(width*.5,jet+1000*row[7]!),w*.47,h*.82,
          "Deflection  "+(row[7]!*1000).toFixed(3)+" mm",gold);
      }
      call(v,w*.78,h*.24,"Labium",mint);
      call(u,w*.19,h*.22,"Windway",milk);
      if(!compact)call(point(-width,edge-3),w*.17,h*.79,"Pocket",blue);
    }
  };
}
