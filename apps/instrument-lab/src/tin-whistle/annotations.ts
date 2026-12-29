import {blue,clamp,gold,milk,mint,muted,rose} from "./observatory.ts";
import type {Recording} from "./studyArchive.ts";
import type {Inset} from "./recitalStage.ts";
import {wavefront} from "./wavefront.ts";
import type {Overlays} from "./inspector.ts";

export function labels(a:Recording,frame:number,probe:number,enabled:boolean,work:boolean,options:Overlays,index:number,ear:number):Inset{
  const mm=(i:number)=>a.g[i]!*1000;
  return (c,point,w,h,view,row,home)=>{
    if(view==="radiation"&&home){
      wavefront(c,a,frame,w,h,enabled,options.paths,ear);
      return;
    }
    if(!home)return;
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
      if(!enabled)return;
      const width=c.measureText(s).width+18;
      x=clamp(x,width/2+7,w-width/2-7);
      const edge=clamp(p[0],x-width/2+8,x+width/2-8);
      path(p[0],p[1],edge,y,color+"c9");
      bead(...p,5,color+"49");bead(...p,2.3,color);
      c.fillStyle="#09171be6";c.strokeStyle=color+"65";c.lineWidth=.8;
      c.beginPath();c.roundRect(x-width/2,y-px*.6-6,width,px*1.2+12,5);c.fill();c.stroke();
      text(s,x,y,color);
    }
    // In the intact views put the pressure samples under the bore, along
    // its projected axis. Colour and length show signed pressure. The
    // radial flow arrows use a separate, fixed scale for all six holes.
    if((view==="whistle"||view==="holes")&&options.pulse){
      const p=point(0,0),q=point(mm(8),0);
      const norm=Math.hypot(q[0]-p[0],q[1]-p[1]);
      const dx=(p[1]-q[1])/norm,dy=(q[0]-p[0])/norm;
      const base=mm(10)*norm/mm(8)+(compact?9:15);
      for(let j=0;j<111;j++){
        const [u,v]=point(mm(8)*j/110,0);
        const x=u+dx*base,y=v+dy*base,value=row[j+16]!;
        const d=clamp(value/1000,-1,1)*(compact?10:20);
        path(x,y,x+dx*d,y+dy*d,value>0?gold+"bc":blue+"bc",compact?1.35:2.45);
      }
    }
    if((view==="whistle"||view==="holes"||view==="column")&&options.flows){
      for(let i=0;i<6;i++){
        const [x,y]=point(mm(28+i*4),mm(10));
        const f=row[158+i]!*1e6;
        const length=clamp(Math.abs(f)*.24,0,compact?22:36);
        if(length<3)continue;
        const [u,v]=point(mm(28+i*4),mm(10)+1);
        const norm=Math.hypot(u-x,v-y);
        if(norm<1e-5)continue;
        const dx=(u-x)/norm,dy=(v-y)/norm,sign=f>0?1:-1;
        const tip=sign>0?3+length:3,tx=x+tip*dx,ty=y+tip*dy;
        const color=f>0?gold:blue;
        path(x+3*dx,y+3*dy,x+(3+length)*dx,y+(3+length)*dy,color,1.7);
        for(const wing of [-1,1])path(tx,ty,tx-sign*4*dx+wing*3*dy,ty-sign*4*dy-wing*3*dx,color,1.7);
      }
    }
    if(view==="whistle"){
      if(!enabled)return;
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
      // The pressure samples run behind this word. Back it like the other labels.
      const plate=c.measureText("Balance").width+10;
      c.fillStyle="#09171be6";c.beginPath();
      c.roundRect(bx-plate/2,by+dy+21-px*.6-3,plate,px*1.2+6,4);c.fill();
      text("Balance",bx,by+dy+21,milk);
      const f=point(mm(8),0);
      call(f,w*.62,h*(compact?.77:.845),"Foot  "+(row[15]!*1e6).toFixed(1)+" mL/s",blue);
    }else if(view==="holes"){
      if(!enabled)return;
      // Projected hole spacing can be narrower than a signed reading.
      // Fan out to one fixed column per finger over a dark backing so
      // a moving palm never hides the sign or the percentage.
      const pitch=Math.min(compact?50:72,(w-16)/6);
      const centre=(point(mm(48),mm(10))[0]+point(mm(28),mm(10))[0])/2;
      const left=clamp(centre-3*pitch,8,w-8-6*pitch);
      const height=px*4,top=Math.min(h*.74,h-height-46);
      c.fillStyle="#09171bf2";c.strokeStyle="#41565c";c.lineWidth=1;
      c.beginPath();c.roundRect(left,top,6*pitch,height,6);c.fill();c.stroke();
      c.textAlign="center";
      for(let j=0;j<6;j++){
        const i=5-j,[x,y]=point(mm(28+i*4),mm(10));
        const q=row[158+i]!*1e6,open=row[152+i]!;
        const color=q<0?blue:gold,u=left+(j+.5)*pitch;
        const r=compact?9:12;
        path(x,y-r,u,h*.25,mint+"99");
        bead(u,h*.25,r+1.5,mint);bead(u,h*.25,r,"#11252b");
        text((j<3?"L":"R")+(j%3+1),u,h*.25,mint);
        path(x,y+r,u,top,color+"a8");
        if(j)path(u-pitch/2,top+6,u-pitch/2,top+height-6,"#35494f");
        c.fillStyle=color;
        c.fillText((q>0?"+":"")+q.toFixed(compact?0:1),u,top+px*1.2,pitch-5);
        text(Math.round(100*open)+"%",u,top+px*2.9,milk);
      }
    }else if(view==="column"){
      const k=Math.floor(frame/16);
      const base=h*.74,scale=h/7000;
      const ax=(i:number)=>point(mm(8)*i/110,0)[0];
      path(ax(0),base,ax(110),base,muted+"55");
      if(options.mesh)for(let i=0;i<=110;i++){
        const [x,y]=point(mm(8)*i/110,0);
        const height=mm(9)*(ax(110)-ax(0))/mm(8);
        path(x,y-height,x,y+height,i%10?"#fffae736":"#fffae7cc");
      }
      if(options.envelope)for(const sign of [1,-1]){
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
        const end=h*(options.relief?.415:.30);
        path(x,y,x,end,mint+"aa");
        bead(x,end,5,mint);bead(x,end,4*Math.sqrt(open),"#0c2731");
      }
      call(point(mm(8)*probe/110,0),clamp(ax(probe),w*.18,w*.76),h*(options.relief?.60:.19),
        (mm(8)*probe/110).toFixed(1)+" mm  ·  "+row[16+probe]!.toFixed(1)+" Pa",gold);
      path(ax(probe),h*.5,ax(probe),base-scale*row[16+probe]!,gold+"99");
      bead(ax(probe),base-scale*row[16+probe]!,3,gold);
    }else{
      const width=mm(19),edge=mm(25),jet=edge-mm(26);
      const u=point(-width*.5,jet),v=point(width*.5,edge);
      path(u[0],u[1],v[0],u[1],milk+"70");
      // Keep the spacing uniform even when a cached observer page
      // overlaps playback at the lower field rate.
      const fine=row.buffer===a.instant(index)?.buffer;
      if(options.echoes&&row[5]!>0)for(let i=6;i>0;i--){
        const field=fine?a.instant(index-i):frame>=i?a.sample(frame-i):undefined;
        if(!field)continue;
        c.beginPath();
        for(let k=0;k<25;k++)c.lineTo(...point(width*(k/24-.5),jet+field[127+k]!*1000));
        c.globalAlpha=(7-i)*.087;c.strokeStyle=mint;c.lineWidth=1.5;c.stroke();
        c.globalAlpha=1;
      }
      if(row[5]!>1e-7){
        const center=(k:number)=>jet+1000*row[127+k]!;
        if(options.width){
          // Linear spreading is the exciter's stated half-width law.
          // Its two edges here denote a velocity contour, not streamlines.
          c.beginPath();
          for(const sign of [1,-1])for(let i=0;i<=24;i++){
            const k=sign===1?i:24-i;
            const radius=mm(17)*.45+(1000*row[165]!-mm(17)*.45)*k/24;
            c.lineTo(...point(width*(k/24-.5),center(k)+sign*radius));
          }
          c.closePath();
          c.strokeStyle="#72e8cda3";c.lineWidth=1;c.stroke();
        }
        if(options.nodes)for(let k=0;k<=24;k++)
          bead(...point(width*(k/24-.5),center(k)),2.2,milk);
      }
      if(options.forces||options.net){
        for(const [col,pos] of [[10,-.14],[14,.14]] as const){
          if(col===10?!options.forces:!options.net)continue;
          const force=row[col]!*1000;
          const [x,y]=point(width*pos,edge-.3);
          const length=clamp(force*9,-h*.21,h*.21);
          const color=col===14?blue:force<0?rose:mint;
          path(x,y,x,y-length,color,2.8);
          if(Math.abs(length)>6)for(const sign of [-1,1])
            path(x,y-length,x+5*sign,y-length+Math.sign(length)*6,color,2);
          if(work)call([x,y-length],w*(col===10?.29:.72),h*.78,
            (col===10?"Edge ":"Net ")+force.toFixed(2)+" mN",color);
        }
      }
      if(!work){
        call(point(width*.5,jet+1000*row[7]!),w*.47,h*.82,
          "Deflection  "+(row[7]!*1000).toFixed(3)+" mm",gold);
      }
      call(v,w*.78,h*.24,"Labium",mint);
      call(u,w*.19,h*.22,"Windway",milk);
      if(!compact&&!work)call(point(-width,edge-3),w*.17,h*.79,"Pocket",blue);
    }
  };
}
