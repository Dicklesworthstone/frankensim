import * as T from "three";
import {assemble, bar, box, drawing, grain, group, line, loft, material, mesh, moulding,
        peg, rim, section, v, type Finishes} from "./steinwayCraft";

export const BOARD_Y=.035, FALL=.58, HINGE=-.746, LEVEL=.177, LID=34*Math.PI/180;
export const baseY=-.735;
export const near = (x:number,y:number,z:number)=>v(x-.675,BOARD_Y+z,-(y+FALL));
// The bass spine and the concave treble return. The turned tail follows
// the outline of the reconstructed plate, with a projecting lid lip.
const profile=[
  [-.778,.174],[-.778,.85],[-.778,1.72],[-.778,2.414],[-.773,2.535],
  [-.756,2.602],[-.723,2.65],[-.67,2.681],[-.596,2.7],
  [-.487,2.71],[-.331,2.71],[-.178,2.7],[-.061,2.673],
  [.039,2.618],[.106,2.525],[.149,2.387],[.187,2.102],[.224,1.805],
  [.257,1.529],[.288,1.378],[.336,1.248],[.399,1.139],[.478,1.045],
  [.578,.962],[.688,.889],[.743,.837],[.77,.779],[.778,.699],
  [.778,.435],[.778,.174],
] as const;
export function casePath(offset=0) {
  const curve=new T.CatmullRomCurve3(profile.map(([x,z])=>v(x,0,-z)));
  const points=curve.getPoints(348);
  return points.map((p,i)=>{
    const d=points[Math.min(i+1,points.length-1)]!.clone().sub(points[Math.max(0,i-1)]!).normalize();
    return [p.x+d.z*offset,p.z-d.x*offset];
  });
}

// A band that starts elsewhere than the rim keeps its end out of the
// rim's own end face, where two finishes in one plane would flicker.
function band(g:T.Object3D,m:T.Material,y:number,h:number,outer:number,inner:number,front?:number,
              edge=Math.min(.001,h*.14,Math.abs(inner-outer)*.18)) {
  const path=(offset:number)=>{
    const all=casePath(offset);if(front===undefined)return all;
    const kept=all.filter(p=>p[1]!<front-.002);
    return [[kept[0]![0]!,front],...kept,[kept.at(-1)![0]!,front]];
  };
  return section(g,m,[...path(outer),...path(inner).reverse()],y,h,edge);
}
function plaque(g:T.Group) {
  const name=drawing(1536,256,p=>{
    p.fillStyle="#0f1012";p.fillRect(0,0,1536,256);
    const gold=p.createLinearGradient(0,0,0,256);
    gold.addColorStop(0,"#c88539");gold.addColorStop(.37,"#ffe4a0");
    gold.addColorStop(.72,"#e2b055");gold.addColorStop(1,"#f5dc95");
    p.strokeStyle=p.fillStyle=gold;p.lineWidth=4;
    p.translate(768,0);p.textAlign="center";p.textBaseline="middle";
    for(const side of [-1,1]){
      p.save();p.scale(side,1);p.beginPath();p.moveTo(-2,107);
      p.bezierCurveTo(77,91,12,43,52,20);p.bezierCurveTo(65,12,71,39,53,33);
      p.moveTo(0,55);p.quadraticCurveTo(29,51,46,35);
      for(let i=0;i<5;i++){p.moveTo(7*i,55-i*2.7);p.lineTo(7*i,100-i*3);}
      p.moveTo(0,110);p.lineTo(37,110);p.stroke();p.restore();
    }
    p.font="108px Georgia,serif";
    for(const [i,c] of Array.from("FRANKENSIM").entries())p.fillText(c,(i-4.5)*113,184);
  });
  const plate=mesh(g,new T.PlaneGeometry(.195,.0325),new T.MeshBasicMaterial({map:name}),false);
  plate.position.set(0,.065,-.15986);
}

// Rounded shoulder, taper, block foot and a pair of concert rollers.
function leg(g:T.Group,m:Finishes,x:number,z:number,angle:number) {
  const root=group(g);root.position.set(x,0,z);root.rotation.y=angle;
  moulding(root,m.lacquer,[
    [-.616,.002],[-.616,.035],[-.615,.039],[-.611,.041],[-.558,.042],
    [-.554,.044],[-.551,.047],[-.548,.047],[-.544,.045],[-.541,.041],
    [-.538,.039],[-.534,.039],[-.278,.054],[-.271,.056],[-.267,.061],
    [-.263,.062],[-.257,.063],[-.249,.067],[-.242,.073],[-.235,.082],
    [-.228,.093],[-.222,.107],[-.218,.122],[-.217,.135],[-.214,.142],
    [-.211,.145],[-.2,.145],[-.198,.147],[-.195,.15],[-.179,.15],
    [-.177,.146],[-.176,.136],[-.156,.135],[-.152,.126],[-.152,.001],
  ],14,72);
  peg(root,m.brass,v(0,-.634),v(0,-.615),.034,.034,36);
  peg(root,m.bronze,v(0,-.64),v(0,-.631),.027,.032,36);
  rim(root,m.brass,v(0,-.63),.033,.0023);
  peg(root,m.brass,v(-.05,-.687,.021),v(.05,-.687,.021),.007,.007,24);
  for(const side of [-1,1]){
    const row=(u:number)=>v(side*u,-.687,.021);
    const axis=v(side);
    peg(root,m.brass,row(.014),row(.042),.0478,.0478,48);
    peg(root,m.bronze,row(.042),row(.043),.039,.039,48);
    peg(root,m.brass,row(.043),row(.044),.033,.031,48);
    rim(root,m.brass,row(.041),.045,.0027,axis);
    rim(root,m.brass,row(.044),.032,.0016,axis);
    peg(root,m.brass,row(.044),row(.048),.014,.011,24);
    peg(root,m.bronze,row(.048),row(.052),.007,.007,6);
    bar(root,m.brass,v(side*.009,-.634,0),row(.009),.009,.028,.003);
    peg(root,m.brass,row(.003),row(.013),.017,.017,28);
  }
}
export const PEDAL_X=.078;
// The pedal crown is 58 mm above the stage at rest. Keep room for
// the 18 mm throw and the projecting arm under the front of the box.
export const PEDAL_AXIS=v(0,-.688,-.417);
export const LEVER=.201;
// One forged lever, from the rod to the lip. Forward reach from
// pivot, underside, crown and half-width, in mm. The crown rolls
// against the sole as the angle between foot and pedal changes.
export const pedalProfile=[
  [-49,-1,1,.1],[-47,-7,7,8],[-43,-8,8,10],[90,-8,8,10],[104,-8,8,9],[119,-8,8,9],
  [133,-8,7.5,10],[144,-8,7.5,12],[153,-8,8,15],[162,-8.5,9.5,18],
  [174,-9,11,20],[182,-10,11.9,21.5],[189,-10.5,12.25,22],[193,-11,12.07,22],
  [197,-11.5,11.69,21.5],[201,-12,11,21],[205,-12,10,20],[209,-12,8.65,19],
  [213,-11.7,6.9,17],[217,-11,4.75,14.5],[220,-10,2.85,11.5],
  [222,-9,1.2,9],[224,-7,-.6,6],[225,-4,-3,.1]
] as const;
export const pedalAngle=(dip:number)=>Math.asin(T.MathUtils.clamp(dip/LEVER,-1,1));

function lyre(g:T.Group,m:Finishes) {
  box(g,m.lacquer,0,-.192,-.408,.26,.062,.147,.008);
  for(const s of [-1,1]){
    const strut=moulding(g,m.lacquer,[[-.652,.036],[-.632,.036],[-.629,.033],[-.627,.031],
      [-.624,.029],[-.62,.029],[-.25,.028],[-.247,.028],[-.242,.031],[-.24,.033],[-.222,.033]],10);
    strut.position.set(.094*s,0,-.405);
    const a=v(s*.095,-.568,-.436),b=v(s*.132,-.11,-.787);
    peg(g,m.ebony,a.clone().lerp(b,.01),b,.012,.012,20);
    peg(g,m.brass,a,a.clone().lerp(b,.038),.014,.014,22);
    box(g,m.lacquer,s*.119,-.688,-.396,.04,.063,.143,.003);
    for(const y of [-.664,-.709]){
      peg(g,m.bronze,v(s*.119,y,-.329),v(s*.119,y,-.32),.005,.005,16);
      box(g,m.dark,s*.119,y,-.3199,.006,.001,.0005);
    }
  }
  box(g,m.lacquer,0,-.642,-.4,.282,.025,.151,.004);
  box(g,m.ebony,0,-.655,-.401,.276,.011,.15,.002);
  box(g,m.lacquer,0,-.718,-.401,.292,.015,.165,.003);
  box(g,m.ebony,0,-.725,-.401,.298,.007,.168,.002);
  box(g,m.brass,0,-.666,-.326,.27,.015,.009,.002);
  box(g,m.brass,0,-.7125,-.326,.27,.009,.009,.002);
  for(const x of [-.117,-.039,.039,.117]){
    box(g,m.brass,x,-.689,-.326,.045,.035,.009,.0012);
    box(g,m.dark,x,-.689,-.334,.055,.036,.007,.002);
  }
}
export function cabinet(parent:T.Group,m:Finishes){
  const shell=assemble(parent,g=>{
    band(g,m.lacquer,-.153,.319,0,-.082);
    band(g,m.walnut,-.114,.277,-.0825,-.087,-.27);
    // The cap and its line keep square edges. A rounding catches the lamps
    // in a strip thinner than a pixel, which breaks into white dashes.
    band(g,m.lacquer,.163,.009,.002,-.09,undefined,0);
    band(g,m.brass,.1722,.0012,-.066,-.0682,undefined,0);
    band(g,m.ebony,-.154,.023,.003,-.083,-.1725);
    // Underbracing behind the action, keybed and front cornice.
    for(const [x,z,x1,z1] of [
      [-.636,-.6945,-.63,-2.52],[-.458,-.6945,-.247,-2.58],
      [-.2355,-.6945,-.044,-2.495],[.0977,-.6945,.177,-1.426],[.4082,-.6945,.527,-.949]] as const) {
      bar(g,m.walnut,v(x,-.053,z),v(x1,-.053,z1),.066,.123,.003);
    }
    box(g,m.lacquer,0,-.099,-.355,1.54,.113,.681,.008);
    box(g,m.lacquer,0,-.168,-.364,1.531,.046,.682,.005);
    // The black line at the foot of the rim runs on round the keybed.
    box(g,m.ebony,0,-.1425,-.355,1.564,.023,.683,.003);
    box(g,m.ebony,0,-.066,-.011,1.537,.039,.059,.005);
    // The slip stands 2.5 mm in front of the keys.
    box(g,m.lacquer,0,-.039,.00825,1.496,.026,.0135,.003);
    box(g,m.lacquer,0,-.102,-.006,1.534,.042,.043,.004);
    box(g,m.brass,0,-.044,.0153,1.408,.0012,.001);
    for(const s of [-1,1]){
      // The right block stands back to let the keyboard slide.
      box(g,m.lacquer,s<0?-.655:.65625,-.016,-.128,s<0?.084:.0815,.072,.26,.004);
      // One continuous scroll from the top of the cheek to the
      // curved fallboard. The thickness runs across the keyboard, and the
      // outer face carries the side of the case on to the front.
      const scroll=new T.Shape();
      scroll.moveTo(.016,-.088);scroll.lineTo(.016,.012);
      scroll.bezierCurveTo(.016,.022,.012,.025,0,.026);
      scroll.bezierCurveTo(-.097,.029,-.142,.047,-.149,.12);
      scroll.bezierCurveTo(-.151,.148,-.148,.169,-.176,.169);
      scroll.lineTo(-.269,.169);scroll.lineTo(-.269,-.143);
      scroll.lineTo(-.158,-.143);scroll.bezierCurveTo(-.106,-.143,-.007,-.129,.009,-.112);
      scroll.quadraticCurveTo(.016,-.105,.016,-.088);
      const cheek=section(g,m.lacquer,scroll.getPoints(18).map(p=>[p.x,-p.y]),-.0395,.079,.0026);
      cheek.quaternion.setFromRotationMatrix(new T.Matrix4().makeBasis(v(0,0,1),v(-1,0,0),v(0,-1,0)));
      cheek.position.set(s*.7395,0,0);
    }
    leg(g,m,-.604,-.357,0);leg(g,m,.604,-.357,0);leg(g,m,-.32,-2.555,-.08);
  });
  const desk=assemble(parent,g=>{
    box(g,m.lacquer,0,.059,-.177,1.388,.106,.033,.005);
    const roll=new T.Shape();
    roll.moveTo(-.162,.104);roll.bezierCurveTo(-.162,.133,-.18,.151,-.215,.151);
    roll.lineTo(-.282,.151);roll.lineTo(-.282,.126);
    roll.lineTo(-.222,.126);roll.quadraticCurveTo(-.194,.126,-.194,.104);
    // The struts begin right behind it.
    const curve=section(g,m.lacquer,roll.getPoints(24).filter(p=>p.x>-.2).map(p=>[p.x,-p.y]),-.695,1.39,.0018);
    curve.quaternion.setFromRotationMatrix(new T.Matrix4().makeBasis(v(0,0,1),v(-1,0,0),v(0,-1,0)));
    box(g,m.felt,0,.011,-.162,1.237,.009,.009,.001);
    // The shelf steps up behind its front edge to pass over the struts
    // and the bolts of their front posts.
    const shelf=section(g,m.lacquer,[[-.1855,.1515],[-.1855,.1665],[-.3025,.1665],
      [-.3025,.1645],[-.203,.1645],[-.203,.1515]].map(([z,y])=>[z!,-y!]),-.708,1.416,.003);
    shelf.quaternion.copy(curve.quaternion);
    box(g,m.brass,0,.149,-.188,1.381,.0018,.003);
    // Sliding music desk and the two adjustable brackets.
    box(g,m.ebony,0,.178,-.335,1.373,.019,.224,.004);
    box(g,m.lacquer,0,.202,-.292,.774,.019,.100,.004);
    box(g,m.dark,0,.212,-.282,.753,.003,.065,.001);
    box(g,m.lacquer,0,.213,-.247,.778,.013,.009,.003);
    const stand=group(g);
    stand.position.set(0,.206,-.31);stand.rotation.x=-.29;
    const rack=new T.Shape();
    rack.moveTo(-.367,0);rack.lineTo(.367,0);
    rack.bezierCurveTo(.354,.084,.348,.178,.36,.26);
    rack.quadraticCurveTo(.338,.273,.31,.274);
    rack.quadraticCurveTo(0,.306,-.31,.274);
    rack.quadraticCurveTo(-.338,.273,-.36,.26);
    rack.bezierCurveTo(-.348,.178,-.354,.084,-.367,0);
    const rest=section(stand,m.lacquer,rack.getPoints(22).map(p=>[p.x,-p.y]),-.009,.018,.003);
    rest.rotation.x=Math.PI/2;
    for(const s of [-1,1]){
      peg(g,m.brass,v(s*.278,.188,-.42),v(s*.278,.33,-.357),.004,.004,16);
      box(g,m.brass,s*.278,.191,-.313,.046,.006,.043,.001);
    }
    plaque(g);
  });
  // The interior of the lid has a satin finish. At grazing angles the
  // polished rim would otherwise mirror individual strings into the shot.
  const satin=material(0x191619,.38,.18);
  const lid=assemble(parent,g=>{
    // Horizontal hinge along the bass side. All lid coordinates are
    // relative to that hinge so the open lid retains its plan form.
    const cover=casePath(.009).filter(([,z])=>z!<-.594).map(([x,z])=>[x!-HINGE,z!]);
    cover.unshift([-.786-HINGE,-.59]);cover.push([.786-HINGE,-.59]);
    section(g,satin,cover,0,.027,.0025);
    const inset=casePath(-.012).filter(([,z])=>z!<-.62).map(([x,z])=>v(x!-HINGE,-.0007,z));
    line(g,m.ebony,inset,.0018,8,1);
    box(g,m.lacquer,.746,.045,-.823,1.568,.029,.459,.004);
    for(let j=0;j<8;j++){
      const x=.077+j*.19;
      box(g,m.brass,x,.03,-.609,.059,.003,.036,.001);
      peg(g,m.brass,v(x-.03,.03,-.590),v(x+.03,.03,-.590),.004,.004,18);
    }
    box(g,m.brass,1.142,-.003,-.703,.055,.009,.047,.003);
  });
  lid.position.set(HINGE,LEVEL,0);lid.rotation.z=LID;
  const prop=assemble(parent,g=>{
    // Hinged to a brass leaf on the inside of the rim.
    const a=v(.664,.15,-.688),b=v(HINGE+1.142*Math.cos(LID),LEVEL+1.142*Math.sin(LID),-.703);
    const on=(t:number)=>a.clone().lerp(b,t);
    bar(g,m.ebony,on(.01),b,.029,.026,.003);
    bar(g,m.lacquer,a,on(.26),.045,.037,.003);
    peg(g,m.brass,on(-.0015),on(.044),.021,.019,18);
    box(g,m.brass,.6885,.14,-.688,.004,.045,.05,.001);
    peg(g,m.brass,v(.684,.141,-.712),v(.684,.141,-.664),.005,.005,20);
    bar(g,m.brass,v(.684,.141,-.688),on(.02),.03,.008,.001);
    peg(g,m.brass,on(.971),on(1.0015),.015,.013,16);
    for(const z of [-.635,-1.47,-2.32]){
      peg(g,m.brass,v(HINGE,LEVEL,z),v(HINGE,LEVEL,z-.091),.007,.007,20);
      box(g,m.brass,-.779,.14,z-.045,.003,.059,.087,.001);
      for(const d of [.013,.077])peg(g,m.bronze,v(-.784,.136,z-d),v(-.78,.136,z-d),.004);
    }
  });
  const trapwork=group(parent);
  const housing=assemble(trapwork,g=>lyre(g,m));
  const pedals=[-PEDAL_X,0,PEDAL_X].map(x=>{
    const pivot=group(trapwork);
    pivot.position.copy(PEDAL_AXIS);pivot.position.x=x;
    assemble(pivot,g=>{
      const lever=loft(g,m.brass,pedalProfile.length,48);
      pedalProfile.forEach(([z,b,t,w],i)=>lever.ring(i,v(0,.0005*(b+t),.001*z),
        v(1),v(0,1),.001*w,.0005*(t-b)));
      lever.finish();
      peg(g,m.brass,v(-.019,0,0),v(.019,0,0),.014);
    });
    // Seat the pushrod over the rear arm. Its stroke is fixed by
    // the arm lengths on either side of the pivot.
    const arm=.043;
    const rod=peg(trapwork,m.brass,v(x,-.682,PEDAL_AXIS.z-arm),v(x,-.132,PEDAL_AXIS.z-arm),.0043,.0043,20);
    return (dip:number)=>{
      pivot.rotation.x=pedalAngle(dip);
      rod.position.y=-.407+arm*Math.sin(pivot.rotation.x);
      rod.position.z=PEDAL_AXIS.z-arm*Math.cos(pivot.rotation.x);
    };
  });
  return {shell,desk,lid,prop,pedals,trapwork,housing};
}

export function hall(parent:T.Group) {
  // ROOMS["recital"] in steinway_room.py. Its X is along the keyboard,
  // Y points to the tail, and Z is height above the soundboard.
  const w=23.40,d=16.10,h=9.80;
  const centre=near(w/2-3.9,d/2-6.8,-.77);
  const maple=grain(0x633d28,13,9,.62,true),dark=material(0x0c111a),
    rail=material(0x765336,.31,.6),blue=material(0x17293c,.52,.08);
  const light=new T.MeshBasicMaterial({color:0xffe1ab,toneMapped:false});
  // One repeat per four acoustic panels. Bake the light spilling past
  // the two brass strips here, leaving the moving shadows to the piano.
  const fixtures=[1.86,5.07];
  const panel=drawing(256,1024,p=>{
    const wash=p.createLinearGradient(0,0,0,1024);
    wash.addColorStop(0,"#0b1019");wash.addColorStop(.46,"#1d3449");
    wash.addColorStop(.79,"#192b3d");wash.addColorStop(1,"#080e19");
    p.fillStyle=wash;p.fillRect(0,0,256,1024);
    for(const y of fixtures){
      p.save();p.translate(128,1024*(1-y/h));p.scale(1,1.72);
      const halo=p.createRadialGradient(0,0,4,0,0,116);
      halo.addColorStop(0,"#ffcc80ac");halo.addColorStop(.32,"#f8a44c4c");
      halo.addColorStop(.72,"#bb64211a");halo.addColorStop(1,"#ae652100");
      p.fillStyle=halo;p.fillRect(-116,-116,232,232);
      p.restore();
    }
  });
  panel.wrapS=T.RepeatWrapping;
  const wall=new T.MeshBasicMaterial({map:panel,toneMapped:false});
  const shade=drawing(256,256,p=>{
    const gr=p.createRadialGradient(128,128,1,128,128,128);
    gr.addColorStop(0,"#100805c9");gr.addColorStop(.48,"#1008054d");gr.addColorStop(1,"#10080500");
    p.fillStyle=gr;p.fillRect(0,0,256,256);
  });
  function occlusion(x:number,z:number,w:number,h:number,y:number){
    const plane=mesh(parent,new T.PlaneGeometry(w,h),
      new T.MeshBasicMaterial({map:shade,transparent:true,depthWrite:false}),false);
    plane.rotation.x=-Math.PI/2;
    plane.position.set(x,y,z);
  }
  for(const [x,z] of [[-.604,-.336],[.604,-.336],[-.32,-2.534]] as const)occlusion(x,z,.28,.21,baseY+.0015);
  // A warm pool under the instrument fades to cool indirect light
  // toward the walls. Modulate the diffuse term only, so a glancing
  // reflection can still cross the shaded part of the maple.
  const boards=new T.PlaneGeometry(w,d,128,96),vertices=boards.getAttribute("position");
  const tint=new T.BufferAttribute(new Float32Array(vertices.count*3),3);
  for(let i=0;i<vertices.count;i++){
    const x=vertices.getX(i)+centre.x,z=centre.z-vertices.getY(i)+1.2;
    const pool=Math.exp(-(.14*x*x+.085*z*z));
    const shade=1-.86*Math.exp(-1.48*(x+.12)**2-.59*z*z);
    tint.setXYZ(i,(.09+1.13*pool)*shade,(.14+.88*pool)*shade,(.27+.60*pool)*shade);
  }
  boards.setAttribute("color",tint);
  maple.vertexColors=true;maple.envMapIntensity=.16;
  const floor=mesh(parent,boards,maple,false);
  floor.rotation.x=-Math.PI/2;floor.position.copy(centre);
  const ceiling=mesh(parent,new T.PlaneGeometry(w,d),dark,false);
  ceiling.rotation.x=Math.PI/2;ceiling.position.copy(centre);ceiling.position.y+=h;
  // The narrow brass reveals and lights are decorative. The image
  // sources use the plane of the panels, with no individual scatterers.
  function side(angle:number,width:number,depth:number){
    const normal=v(Math.sin(angle),0,Math.cos(angle));
    const wallGroup=assemble(parent,g=>{
      const bays=Math.round(width/2.25)*4;
      const panels=box(g,wall,0,h/2,-.045,width,h,.09);
      const uv=panels.geometry.getAttribute("uv");
      for(let i=0;i<uv.count;i++)uv.setX(i,uv.getX(i)*bays/4);
      box(g,dark,0,.13,.018,width,.26,.036);
      for(const height of [.28,3.47,6.6]){
        box(g,rail,0,height,.035,width,.018,.025);
        box(g,blue,0,height+.055,.014,width,.087,.042);
      }
      // Crossing mouldings differ by a centimetre in depth. In a close-up
      // the depth buffer resolves only 5 mm this far behind the piano.
      for(let i=1;i<bays;i++){
        const x=(i/bays-.5)*width;
        box(g,blue,x,.5*h,.030,.034,h,.062);
        box(g,rail,x+.027,.5*h,.017,.009,h,.017);
        if(i%4===2)for(const y of fixtures){
          box(g,rail,x,y,.074,.103,1.98,.062);
          box(g,light,x,y,.115,.024,1.67,.021);
        }
      }
    });
    wallGroup.position.copy(centre).addScaledVector(normal,-depth/2);
    wallGroup.rotation.y=angle;
    return (eye:T.Vector3)=>{
      wallGroup.visible=normal.dot(eye)-normal.dot(wallGroup.position)>.14;
    };
  }
  const walls=[side(0,w,d),side(Math.PI,w,d),side(Math.PI/2,d,w),side(-Math.PI/2,d,w)];
  return (eye:T.Vector3)=>{for(const show of walls)show(eye);};
}
