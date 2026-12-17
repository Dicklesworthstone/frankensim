import * as T from 'three';
import { TessellateModifier } from 'three/addons/modifiers/TessellateModifier.js';
import type { Family } from './studies';
import { TRACT } from './study-physics';

export type Part = { group: T.Group; origin: T.Vector3; offset: T.Vector3; layer: 'structure' | 'excitation' | 'air' };
export type StudyModel = { root: T.Group; parts: Part[]; apply(explode: number, cutaway: boolean, layer: string, selected?: number): void; dispose(): void };

// The board facts are transcribed from steinway_d.rs, itself an approximate
// source-derived reconstruction of Pichet's drawing, not a specimen scan.
const BOARD = [[57,100],[61,75],[89,54],[137,44],[186,41],[243,42],[285,50],[334,65],[378,90],[399,129],[410,220],[420,306],[432,391],[445,461],[456,540],[467,616],[487,671],[508,710],[550,757],[590,789],[638,825],[676,861],[677,970],[55,920],[57,730]];
const BRIDGE = [[150,153],[132,178],[128,212],[138,252],[156,300],[178,350],[197,401],[217,450],[242,500],[259,550],[287,607],[320,663],[352,718],[393,772],[431,825],[472,868],[519,905],[570,932],[624,953],[670,960]];
const RIBS = [241,328,402,481,565,648,732,816,891,969,1048,1118,1187,1254,1321,1387,1439];
// Exact profile stations from estimated-splash.profile. All values are estimated.
const SPLASH = [[.00615,.022],[.012,.0215],[.020,.020],[.039,.008],[.050,.0055],[.070,.003],[.085,.0015],[.1016,0]];

function grain(): T.CanvasTexture {
  const canvas = document.createElement('canvas'); canvas.width = 256; canvas.height = 256;
  const ctx = canvas.getContext('2d')!;
  ctx.fillStyle = '#c69a62'; ctx.fillRect(0,0,256,256);
  for (let i = 0; i < 260; i++) {
    const x = i * 1.17;
    ctx.strokeStyle = `rgba(78,44,18,${.035 + .06 * (1 + Math.sin(i * 17.19)) / 2})`;
    ctx.lineWidth = .5 + (1 + Math.sin(i * 4.73)) * .4;
    ctx.beginPath(); ctx.moveTo(x, 0); ctx.bezierCurveTo(x+3*Math.sin(i),75,x-4*Math.cos(i),180,x+Math.sin(i)*3,256); ctx.stroke();
  }
  const texture = new T.CanvasTexture(canvas); texture.colorSpace = T.SRGBColorSpace;
  texture.wrapS = texture.wrapT = T.RepeatWrapping; texture.repeat.set(2, 1);
  return texture;
}
export function buildStudyModel(family: Family, vowel: 'a' | 'u' = 'a', instrumentId = 'clarinet'): StudyModel {
  const root = new T.Group(), assembly = new T.Group(); root.add(assembly);
  const texture = grain();
  const mats = {
    wood: new T.MeshPhysicalMaterial({ color: '#744421', map: texture, roughness: .36, metalness: 0, clearcoat: .65, clearcoatRoughness: .25 }),
    spruce: new T.MeshStandardMaterial({ color: '#e2c18b', map: texture, roughness: .55 }),
    bronze: new T.MeshStandardMaterial({ color: '#d7ac69', metalness: .82, roughness: .3, side: T.DoubleSide }),
    silver: new T.MeshStandardMaterial({ color: '#d4e0dc', metalness: .87, roughness: .23 }),
    dark: new T.MeshStandardMaterial({ color: '#181a19', metalness: .06, roughness: .3 }),
    tissue: new T.MeshStandardMaterial({ color: '#b96f68', roughness: .58 }),
    air: new T.MeshStandardMaterial({ color: '#71b4ac', transparent: true, opacity: .12, side: T.DoubleSide, depthWrite: false, roughness: .3 }),
    felt: new T.MeshStandardMaterial({ color: '#e6dbc4', roughness: .95 }),
  };
  const parts: Part[] = [];
  const covers: T.Object3D[] = [];
  function part(layer: Part['layer'], offset: [number,number,number]): T.Group {
    const group = new T.Group(); assembly.add(group);
    parts.push({ group, origin: group.position.clone(), offset: new T.Vector3(...offset), layer }); return group;
  }
  function mesh(geo: T.BufferGeometry, mat: T.Material, parent: T.Object3D, pos: [number,number,number] = [0,0,0]): T.Mesh {
    const object = new T.Mesh(geo, mat); object.position.set(...pos); object.castShadow = object.receiveShadow = true; parent.add(object); return object;
  }
  function box(size: [number,number,number], mat: T.Material, parent: T.Object3D, pos: [number,number,number]): T.Mesh { return mesh(new T.BoxGeometry(...size), mat, parent, pos); }
  function rod(a: T.Vector3, b: T.Vector3, radius: number, mat: T.Material, parent: T.Object3D): T.Mesh {
    const object = mesh(new T.CylinderGeometry(radius,radius,a.distanceTo(b),12),mat,parent);
    object.position.copy(a).add(b).multiplyScalar(.5);
    object.quaternion.setFromUnitVectors(new T.Vector3(0,1,0),b.clone().sub(a).normalize()); return object;
  }
  function tube(points: T.Vector3[], radius: number, mat: T.Material, parent: T.Object3D): T.Mesh {
    return mesh(new T.TubeGeometry(new T.CatmullRomCurve3(points),Math.max(96,points.length*12),radius,24,false),mat,parent);
  }
  function flare(profile: [number,number][], mat:T.Material, parent:T.Object3D, position:[number,number,number], direction:T.Vector3, wall=.009):T.Mesh {
    // A returned inner contour gives the bell a visible lip and an open throat.
    const section=[...profile.map(([r,y])=>new T.Vector2(r,y)),...profile.slice().reverse().map(([r,y])=>new T.Vector2(Math.max(.005,r-wall),y))];
    const bell=mesh(new T.LatheGeometry(section,96),mat,parent,position);bell.quaternion.setFromUnitVectors(v(0,1,0),direction.clone().normalize());return bell;
  }
  function ring(radius: number, thickness: number, parent: T.Object3D, pos: [number,number,number], mat: T.Material = mats.silver): T.Mesh {
    const object = mesh(new T.TorusGeometry(radius,thickness,10,64),mat,parent,pos); return object;
  }
  function plate(shape: T.Shape, depth: number, mat: T.Material, parent: T.Object3D, y: number): T.Mesh {
    const object = mesh(new T.ExtrudeGeometry(shape,{depth,bevelEnabled:true,bevelThickness:.018,bevelSize:.018,bevelSegments:3,steps:1,curveSegments:32}),mat,parent,[0,y,0]);
    object.rotation.x = -Math.PI/2; return object;
  }
  const v = (x:number,y:number,z:number):T.Vector3 => new T.Vector3(x,y,z);

  if (family === 'piano') {
    const board = part('structure',[0,.5,0]), ribs = part('structure',[0,-.45,0]), strings = part('excitation',[0,.9,0]);
    const convert = (point:number[]):[number,number] => [(point[0]!-365)/280,(point[1]!-505)/280];
    const shape = new T.Shape(BOARD.map(p => new T.Vector2(...convert(p))));
    covers.push(plate(shape,.035,mats.spruce,board,.08));
    // The parallel rib stations intersect the same polygon; no decorative
    // cross-braces or inferred curved outline are substituted for its facts.
    RIBS.forEach(station => {
      const hits:number[][]=[];
      BOARD.forEach((a,i)=>{
        const b=BOARD[(i+1)%BOARD.length]!;
        const ta=a[1]!+.8*a[0]!, tb=b[1]!+.8*b[0]!;
        const u=(station-ta)/(tb-ta);
        if(Number.isFinite(u)&&u>=0&&u<=1)hits.push([a[0]!+u*(b[0]!-a[0]!),a[1]!+u*(b[1]!-a[1]!)]);
      });
      if(hits.length>=2){const a=convert(hits[0]!),b=convert(hits[1]!);rod(v(a[0],-.03,-a[1]),v(b[0],-.03,-b[1]),.025,mats.wood,ribs);}
    });
    tube(BRIDGE.map(p=>{const [x,z]=convert(p);return v(x,.18,-z);}),.035,mats.wood,board);
    // Strings here are component-location guides, not a measured string scale.
    for(let i=0;i<35;i++){
      const x=-.96+i*.052, end=.85-i*.035;
      rod(v(x,.26,-1.45),v(x+.12,.26,end),.0035,mats.bronze,strings);
      box([.024,.07,.1],mats.felt,strings,[x,.37,-.8]);
    }
    assembly.rotation.y=.35;
  } else if (family === 'bowed' || family === 'plucked') {
    const body=part('structure',[0,-.25,0]),top=part('structure',[0,.55,0]),contacts=part('excitation',[.35,.8,0]),air=part('air',[0,.1,0]);
    const outline = new T.Shape();
    if(family==='bowed'){
      // Bout ratios 159 / 104 / 197.8, length 355.5 mm (LoC Castelbarco).
      // Interpolation between those stations and the arching remain schematic.
      outline.moveTo(0,1.15);outline.bezierCurveTo(-.32,1.15,-.53,.99,-.515,.73);outline.bezierCurveTo(-.51,.55,-.43,.46,-.43,.38);outline.lineTo(-.48,.32);outline.bezierCurveTo(-.30,.35,-.28,.15,-.335,.02);outline.bezierCurveTo(-.36,-.12,-.41,-.23,-.51,-.24);outline.lineTo(-.47,-.32);outline.bezierCurveTo(-.68,-.48,-.73,-.88,-.47,-1.06);outline.bezierCurveTo(-.3,-1.19,.3,-1.19,.47,-1.06);outline.bezierCurveTo(.73,-.88,.68,-.48,.47,-.32);outline.lineTo(.51,-.24);outline.bezierCurveTo(.41,-.23,.36,-.12,.335,.02);outline.bezierCurveTo(.28,.15,.30,.35,.48,.32);outline.lineTo(.43,.38);outline.bezierCurveTo(.43,.46,.51,.55,.515,.73);outline.bezierCurveTo(.53,.99,.32,1.15,0,1.15);
    } else {
      outline.moveTo(0,1.15);outline.bezierCurveTo(-.65,1.2,-.76,.8,-.52,.43);outline.bezierCurveTo(-.28,.1,-.4,-.15,-.66,-.37);outline.bezierCurveTo(-1.01,-.8,-.76,-1.25,0,-1.25);outline.bezierCurveTo(.76,-1.25,1.01,-.8,.66,-.37);outline.bezierCurveTo(.4,-.15,.28,.1,.52,.43);outline.bezierCurveTo(.76,.8,.65,1.2,0,1.15);
      const hole=new T.Path();hole.absarc(0,.32,.19,0,Math.PI*2,true);outline.holes.push(hole);
    }
    const ribShape=outline.clone(),inner=new T.Path(outline.getPoints(64).map(p=>p.clone().multiplyScalar(.955)));ribShape.holes=[inner];
    plate(ribShape,family==='plucked'?.42:.18,mats.wood,body,family==='plucked'?-.31:-.09);
    const backOutline=outline.clone();backOutline.holes=[];
    plate(backOutline,.023,mats.wood,body,family==='plucked'?-.33:-.11);
    if(family==='bowed'){
      // A display-only arched reconstruction. Neither its arch nor thickness
      // is sold as measured geometry (the source note names those unknowns).
      const cap=new T.Group();top.add(cap);covers.push(cap);
      const arch=(x:number,z:number):number=>.14+.085*Math.max(0,1-(z/1.2)**2)*Math.max(0,1-(x/.72)**2);
      for(const sign of [-1,1]){
        const hole=new T.Path();hole.moveTo(sign*.265,.23);hole.bezierCurveTo(sign*.39,.31,sign*.34,.11,sign*.29,-.02);hole.bezierCurveTo(sign*.23,-.19,sign*.24,-.36,sign*.36,-.32);hole.bezierCurveTo(sign*.40,-.26,sign*.31,-.22,sign*.31,-.29);hole.bezierCurveTo(sign*.28,-.22,sign*.30,-.1,sign*.33,.02);hole.bezierCurveTo(sign*.4,.24,sign*.32,.35,sign*.265,.23);outline.holes.push(hole);
      }
      // Triangulate actual openings, then lift a subdivided surface. A painted
      // line on an unperforated top cannot explain the cavity coupling.
      const flat=new T.ExtrudeGeometry(outline,{depth:.018,bevelEnabled:false,curveSegments:48,steps:1});
      const geo=new TessellateModifier(.09,7).modify(flat);flat.dispose();
      geo.rotateX(-Math.PI/2);const positions=geo.getAttribute('position');
      for(let i=0;i<positions.count;i++)positions.setY(i,positions.getY(i)+arch(positions.getX(i),positions.getZ(i)));
      geo.computeVertexNormals();mesh(geo,mats.wood,cap);
      const boundary=outline.getSpacedPoints(200);
      // Purfling follows the same outer path; no extra violin outline is used.
      for(const scale of [.956,.973])tube(boundary.map(p=>v(p.x*scale,arch(p.x*scale,-p.y*scale)+.019,-p.y*scale)),.003,mats.dark,cap);
    }else covers.push(plate(outline,.025,mats.spruce,top,.11));
    // Internal members illustrate assembly roles; their locations are not data.
    if(family==='bowed'){
      box([.045,.09,1.55],mats.wood,body,[-.22,.12,.05]);rod(v(.18,-.02,.1),v(.18,.14,.1),.027,mats.wood,body);
    } else if(instrumentId==='steel-guitar'){
      for(const angle of [-.55,.55]){const brace=box([.035,.07,1.9],mats.spruce,body,[0,.11,.1]);brace.rotation.y=angle;}
    } else for(let i=-3;i<=3;i++){const brace=box([.025,.05,1.1],mats.spruce,body,[i*.11,.11,.36]);brace.rotation.y=i*.14;}
    const nut=family==='plucked'?-2.61:-2.01;
    rod(v(0,.12,-1.05),v(0,.12,nut),.075,mats.wood,body);
    const boardShape=new T.Shape([new T.Vector2(-.065,-nut-.04),new T.Vector2(.065,-nut-.04),new T.Vector2(.12,family==='plucked'?.51:.30),new T.Vector2(-.12,family==='plucked'?.51:.30)]);
    plate(boardShape,.035,mats.dark,body,.265);
    if(family==='bowed'){
      // Reference silhouette: hollow pegbox, lateral pegs, curled scroll,
      // elevated bridge, tapered tailpiece and offset chinrest (Yamaha guide).
      for(const sign of [-1,1])box([.025,.14,.41],mats.wood,body,[sign*.07,.21,-2.14]);
      const scrollPoints=Array.from({length:70},(_,i)=>{const a=i/69*Math.PI*3.8,r=.103*(1-i/90);return v(0,.23+r*Math.sin(a),-2.43+r*Math.cos(a));});
      tube(scrollPoints,.026,mats.wood,body);
      const bridge=new T.Shape();bridge.moveTo(-.17,0);bridge.lineTo(-.18,.04);bridge.lineTo(-.14,.16);bridge.quadraticCurveTo(0,.215,.14,.16);bridge.lineTo(.18,.04);bridge.lineTo(.17,0);bridge.lineTo(.07,0);bridge.quadraticCurveTo(0,.09,-.07,0);bridge.closePath();
      for(const sign of [-1,1]){const hole=new T.Path();hole.absellipse(sign*.09,.10,.032,.025,0,Math.PI*2,false,sign*.25);bridge.holes.push(hole);}
      mesh(new T.ExtrudeGeometry(bridge,{depth:.025,bevelEnabled:false,curveSegments:24}),mats.spruce,body,[0,.22,.10]);
      const tail=new T.Shape([new T.Vector2(-.11,-.45),new T.Vector2(.11,-.45),new T.Vector2(.07,-.98),new T.Vector2(-.07,-.98)]);plate(tail,.035,mats.dark,body,.23);
      if(instrumentId==='violin'||instrumentId==='viola'){const chin=mesh(new T.SphereGeometry(1,48,24),mats.dark,body,[-.28,.205,.91]);chin.scale.set(.25,.035,.17);}
      else{rod(v(0,0,1.12),v(0,0,1.78),.016,mats.silver,body);mesh(new T.SphereGeometry(.035,20,12),mats.dark,body,[0,0,1.79]);}
      for(const sign of [-1,1])rod(v(sign*.045,.25,.96),v(sign*.045,.10,1.17),.008,mats.dark,body);
    }else{
      box([.61,.07,.15],mats.wood,body,[0,.19,.58]);box([.38,.025,.03],mats.felt,body,[0,.24,.58]);
      const headShape=new T.Shape([new T.Vector2(-.13,2.62),new T.Vector2(.13,2.62),new T.Vector2(.14,3.08),new T.Vector2(-.14,3.08)]);
      if(instrumentId==='guitar')for(const x of [-.074,.074]){const slot=new T.Path();slot.absellipse(x,2.86,.032,.15,0,Math.PI*2);headShape.holes.push(slot);}
      plate(headShape,.08,mats.wood,body,.15);
      for(let i=1;i<=18;i++){const z=nut+(.58-nut)*(1-2**(-i/12));rod(v(-.07-i*.002,.308,z),v(.07+i*.002,.308,z),.004,mats.silver,body);}
      for(const r of [.196,.205,.218]){const rosette=ring(r,.004,top,[0,.145,-.32],mats.wood);rosette.rotation.x=Math.PI/2;}
    }
    const count=family==='bowed'?4:6;
    for(let i=0;i<count;i++){
      const x=(i-(count-1)/2)*.035;
      if(family==='bowed'){rod(v(x*.7,.31,-2.01),v(x,.415,.1),.0025,mats.silver,contacts);rod(v(x,.415,.1),v(x*1.5,.27,.47),.0025,mats.silver,contacts);}
      else rod(v(x*.7,.31,nut),v(x*1.5,.26,.58),.0025,mats.silver,contacts);
    }
    for(const sign of [-1,1])for(let j=0;j<(family==='bowed'?2:3);j++){const z=(family==='plucked'?-2.72:-2.04)-j*.12;rod(v(0,.25,z),v(sign*.16,.25,z),.015,family==='plucked'?mats.silver:mats.dark,body);const peg=mesh(new T.SphereGeometry(.06,24,16),family==='plucked'?mats.felt:mats.dark,body,[sign*.17,.25,z]);peg.scale.set(.45,1,.75);}
    if(family==='bowed'){
      tube([v(-1.45,.47,-.1),v(-.55,.51,-.1),v(.55,.51,-.1),v(1.45,.46,-.1)],.012,mats.wood,contacts);box([.16,.065,.06],mats.dark,contacts,[-1.25,.44,-.1]);
      for(let i=0;i<5;i++)rod(v(-1.32,.425,-.12+i*.01),v(1.42,.425,-.12+i*.01),.0015,mats.felt,contacts);
    }
    const volume=mesh(new T.SphereGeometry(1,40,24),mats.air,air,[0,family==='plucked'?-.10:-.02,0]);volume.scale.set(.55,family==='plucked'?.20:.1,1);
    assembly.rotation.y=-.3;assembly.scale.setScalar(.85);
  } else if(family==='percussion') {
    const shell=part('structure',[0,-.35,0]),head=part('structure',[0,.55,0]),strike=part('excitation',[.45,.8,0]),air=part('air',[0,0,0]);
    const drum=mesh(new T.CylinderGeometry(.9,.9,.7,80,1,true,0,Math.PI*1.65),mats.wood,shell,[-.55,0,0]);covers.push(drum);
    for(const y of [-.37,.37]){const r=ring(.92,.025,shell,[-.55,y,0]);r.rotation.x=Math.PI/2;}
    for(let i=0;i<10;i++){const angle=i/10*Math.PI*2;rod(v(-.55+.94*Math.cos(angle),-.35,.94*Math.sin(angle)),v(-.55+.94*Math.cos(angle),.35,.94*Math.sin(angle)),.025,mats.silver,shell);}
    const skin=mesh(new T.CircleGeometry(.88,80),mats.felt,head,[-.55,.39,0]);skin.rotation.x=-Math.PI/2; covers.push(skin);
    mesh(new T.CylinderGeometry(.84,.84,.62,64),mats.air,air,[-.55,0,0]);
    const profile=SPLASH.map(p=>new T.Vector2(p[0]!*11,p[1]!*11));
    mesh(new T.LatheGeometry(profile,96),mats.bronze,shell,[1.05,.9,-.2]).name='Estimated splash surface';
    rod(v(1.05,-.6,-.2),v(1.05,1.2,-.2),.016,mats.silver,shell);
    // Display etching follows the same piecewise-linear height profile. It must
    // not float above an independently invented cone or hide a culled surface.
    for(let i=0;i<22;i++){
      const radius=.08+i*.048,sourceRadius=radius/11;
      const next=SPLASH.findIndex(p=>p[0]!>=sourceRadius),a=SPLASH[Math.max(0,next-1)]!,b=SPLASH[next<0?SPLASH.length-1:next]!;
      const height=a[1]!+(b[1]!-a[1]!)*(sourceRadius-a[0]!)/(b[0]!-a[0]!);
      const r=ring(radius,.0018,shell,[1.05,.902+height*11,-.2],mats.bronze);r.rotation.x=Math.PI/2;
    }
    rod(v(-.7,.8,-.1),v(.2,1.35,.5),.018,mats.wood,strike);
    assembly.scale.setScalar(.85);
  } else if(family==='bars') {
    const bars=part('structure',[0,.5,0]),tubes=part('air',[0,-.4,0]),mallet=part('excitation',[0,1,0]);
    for(let i=0;i<7;i++){
      const x=(i-3)*.37, length=2.1-i*.105;
      const profile=new T.Shape();profile.moveTo(-length/2,0);profile.lineTo(length/2,0);profile.lineTo(length/2,-.15);profile.lineTo(length*.28,-.15);profile.quadraticCurveTo(0,-.025,-length*.28,-.15);profile.lineTo(-length/2,-.15);profile.closePath();
      const bar=mesh(new T.ExtrudeGeometry(profile,{depth:.27,bevelEnabled:true,bevelSize:.015,bevelThickness:.012,bevelSegments:3}),instrumentId==='vibraphone'?mats.silver:mats.wood,bars,[x,.7,-.13]);bar.rotation.y=Math.PI/2;
      const tube=mesh(new T.CylinderGeometry(.13,.13,.8+i*.07,48,1,true),mats.bronze,tubes,[x,.08-i*.035,0]);
      const rim=ring(.13,.012,tubes,[x,.48,0]);rim.rotation.x=Math.PI/2;
      tube.material=mats.silver;
    }
    for(const z of [-.5,.5])rod(v(-1.3,.57,z),v(1.3,.57,z),.018,mats.dark,bars);
    rod(v(.2,1.2,.1),v(1.1,1.7,.3),.017,mats.wood,mallet);mesh(new T.SphereGeometry(.11,32,20),mats.felt,mallet,[.2,1.2,.1]);
  } else if(family==='voice') {
    const airway=part('air',[0,.35,0]),source=part('excitation',[-.45,0,0]);
    const chart=TRACT[vowel];const scale=17.5, dx=chart.length/10*scale;
    chart.diameters.forEach((d,i)=>{
      const r=d/2*scale;
      const section=mesh(new T.CylinderGeometry(r,r,dx,64,1,true),mats.tissue,airway,[(i-4.5)*dx,0,0]);section.rotation.z=Math.PI/2;
      const rim=ring(r,.009,airway,[(i-5)*dx,0,0]);rim.rotation.y=Math.PI/2;
    });
    for(const z of [-.07,.07]){const fold=mesh(new T.SphereGeometry(.13,40,24),mats.tissue,source,[-1.75,0,z]);fold.scale.set(.5,1,.5);}
    assembly.rotation.z=.32;
  } else {
    const body=part('structure',[0,-.3,0]),exciter=part('excitation',[-.55,.3,0]),air=part('air',[0,.3,0]);
    const brass=family==='brass', material=brass?mats.bronze:family==='jets'?mats.silver:mats.dark;
    if(brass){
      const coiled=instrumentId==='horn'||instrumentId==='tuba';
      if(!coiled){
        // Yamaha's parts diagram: leadpipe, main slide, valve block, bell bow.
        // Relative display dimensions only; this is not a measured bore scale.
        tube([v(-1.65,.2,.16),v(-.9,.2,.16),v(.7,.2,.16),v(1.1,.16,.16),v(1.24,-.05,.16),v(1.1,-.28,.16),v(.08,-.28,.16),v(.08,-.28,.03)],.043,material,body);
        tube([v(-.38,-.28,.03),v(-.9,-.28,0),v(-1.25,-.17,0),v(-1.3,.12,0),v(-1.12,.33,0),v(-.7,.36,0),v(.55,.36,0)],.057,material,body);
        flare([[.057,0],[.063,.24],[.08,.46],[.14,.65],[.27,.8],[.43,.89]],material,body,[.54,.36,0],v(1,0,0));
        const bellLip=ring(.43,.012,body,[1.43,.36,0],material);bellLip.rotation.y=Math.PI/2;
        for(let i=0;i<3;i++){
          const x=-.38+i*.23;
          mesh(new T.CylinderGeometry(.085,.085,.66,48),mats.silver,body,[x,-.11,.03]);
          rod(v(x,.22,.03),v(x,.43,.03),.022,mats.silver,body);
          mesh(new T.CylinderGeometry(.07,.07,.018,40),mats.felt,body,[x,.44,.03]);
          for(const y of [-.445,.22]){const collar=ring(.088,.009,body,[x,y,.03],material);collar.rotation.x=Math.PI/2;}
          const reach=.15+i*.11;
          tube([v(x,-.05,-.05),v(x,-.05,-reach),v(x-.10,-.18,-reach-.05),v(x-.17,-.31,-reach),v(x,-.31,-.05)],.032,material,body);
        }
        for(const x of [-.8,.75])rod(v(x,.2,.16),v(x,.36,0),.018,mats.silver,body);
        const finger=ring(.095,.012,body,[.27,.02,.27],material);finger.rotation.y=.1;
        flare([[.04,0],[.043,.14],[.065,.22],[.085,.25]],mats.silver,exciter,[-1.64,.2,.16],v(-1,0,0),.008);
        tube([v(-1.62,.2,.16),v(.8,.2,.16),v(1.15,-.03,.16),v(.4,-.28,.16)],.032,mats.air,air);
      }else{
        const tuba=instrumentId==='tuba';
        if(tuba){
          tube([v(-.48,.65,0),v(-.48,-.65,0),v(-.36,-1.18,0),v(.1,-1.34,0),v(.65,-1.15,0),v(.77,-.75,0),v(.77,.28,0),v(.56,.36,.16),v(.36,.18,.28)],.125,material,body);
          flare([[.125,0],[.14,.35],[.18,.7],[.25,.95],[.43,1.12],[.58,1.16]],material,body,[-.48,.60,0],v(0,1,0));
          for(let i=0;i<3;i++){
            const x=-.16+i*.23,z=.04+i*.09,reach=.52-i*.16,y=.18-i*.20;
            tube([v(.36,y,.30),v(x,.2,z),v(x,.62+reach,z),v(x+.15,.75+reach,z),v(.59,.62+reach,z),v(.59,-.62,z),v(.45,-.98-i*.04,z),v(x,-.90,z),v(x,-.4,z),v(.36,y-.08,.30)],.045,material,body);
          }
          for(let i=0;i<4;i++){const y=.18-i*.20;const rotor=mesh(new T.CylinderGeometry(.075,.075,.19,40),mats.silver,body,[.36,y,.35]);rotor.rotation.x=Math.PI/2;rod(v(.36,y,.46),v(.04,y,.46),.012,mats.silver,body);const key=mesh(new T.SphereGeometry(.06,24,12),mats.felt,body,[.03,y,.46]);key.scale.set(1,.4,.5);}
          rod(v(.36,-.49,.27),v(.36,.26,.27),.06,material,body);
          tube([v(.36,-.42,.28),v(.62,-.3,.2),v(.5,.34,.2),v(.4,.58,.2),v(-.2,.62,.2),v(-1,.62,.2)],.036,material,body);
          flare([[.036,0],[.046,.13],[.09,.20]],mats.silver,exciter,[-1,.62,.2],v(-1,0,0));
        }else{
          const path=Array.from({length:110},(_,i)=>{const a=.08+i/109*Math.PI*1.96;return v(-.13+.82*Math.cos(a),.12+.82*Math.sin(a),0);});tube(path,.047,material,body);
          tube(path,.035,mats.air,air);
          for(let i=0;i<3;i++){
            const x=-.38+i*.20,z=.08+i*.06;
            tube([v(x,.22,z),v(x-.10,-.27-i*.1,z),v(x+.06,-.52-i*.1,z),v(.36,-.38-i*.1,z),v(.50,.33,z),v(.24,.61,z),v(x,.47,z),v(x,.22,z)],.032,material,body);
          }
          tube([v(.69,.18,0),v(.72,-.05,0),v(.77,-.42,0)],.065,material,body);
          flare([[.065,0],[.08,.2],[.13,.4],[.26,.62],[.53,.80]],material,body,[.77,-.42,0],v(.1,-1,.05));
          for(let i=0;i<4;i++){const x=-.43+i*.19,y=.22+i*.055;const rotor=mesh(new T.CylinderGeometry(.085,.085,.2,40),mats.silver,body,[x,y,.28]);rotor.rotation.x=Math.PI/2;rod(v(x,y,.40),v(x-.06,y+.26,.4),.009,mats.silver,body);const key=mesh(new T.SphereGeometry(.045,24,12),mats.felt,body,[x-.06,y+.28,.4]);key.scale.set(.6,1,.3);}
          tube([v(-.7,.55,0),v(-.94,.62,0),v(-1.28,.39,0)],.032,material,body);
          flare([[.032,0],[.04,.1],[.055,.16]],mats.silver,exciter,[-1.28,.39,0],v(-1,-.5,0));
        }
        if(tuba)tube([v(-.48,1.6,0),v(-.48,.65,0),v(-.48,-.65,0),v(-.36,-1.18,0),v(.1,-1.34,0),v(.65,-1.15,0),v(.77,-.75,0),v(.77,.28,0)],.09,mats.air,air);
      }
      // Anatomy markers are in the selectable exciter, not scaled human heads.
      const mouth=instrumentId==='tuba'?v(-1.25,.62,.2):instrumentId==='horn'?v(-1.47,.29,0):v(-1.99,.2,.16);
      for(const sign of [-1,1]){const lip=mesh(new T.SphereGeometry(.085,32,20),mats.tissue,exciter,[mouth.x,mouth.y+sign*.025,mouth.z]);lip.scale.set(.55,.4,1);}
      body.children.forEach(object=>{if(object instanceof T.Mesh&&(object.geometry instanceof T.TubeGeometry||object.geometry instanceof T.LatheGeometry))covers.push(object);});
    }else if(instrumentId==='saxophone'){
      // The previous straight pipe was anatomically wrong. Four distinct parts
      // follow Yamaha's front/oblique references: neck, cone, bow and bell.
      const brassMat=mats.bronze;
      const cone=mesh(new T.CylinderGeometry(.065,.16,2.25,72,1,true),brassMat,body,[-.22,.05,0]);covers.push(cone);
      tube([v(-.22,-1.07,0),v(-.18,-1.35,0),v(.10,-1.43,0),v(.40,-1.26,0),v(.46,-.95,0)],.16,brassMat,body);
      flare([[.16,0],[.18,.35],[.23,.65],[.32,.85],[.42,.98]],brassMat,body,[.46,-.97,0],v(.25,1,.18));
      tube([v(-.22,1.17,0),v(-.22,1.48,0),v(-.42,1.66,0),v(-.72,1.73,0),v(-.96,1.8,0)],.055,brassMat,body);
      const mouth=mesh(new T.CylinderGeometry(.065,.04,.36,48),mats.dark,exciter,[-1.09,1.84,0]);mouth.rotation.z=-1.28;
      box([.32,.012,.075],mats.spruce,exciter,[-1.09,1.79,0]);
      for(const x of [-1.02,-1.13]){const lig=ring(.067,.009,exciter,[x,1.83,0],brassMat);lig.rotation.z=-1.28;}
      for(let i=0;i<11;i++){
        const y=1.02-i*.19,r=.065+(1.15-y)*.041;
        const cup=mesh(new T.CylinderGeometry(.045+i*.003,.045+i*.003,.018,36),brassMat,body,[-.22,y,r+.02]);cup.rotation.x=Math.PI/2;
        rod(v(-.05,y,r+.02),v(-.22,y,r+.02),.009,brassMat,body);
        if(i<6){const pearl=mesh(new T.SphereGeometry(.033,24,12),mats.felt,body,[-.22,y,r+.034]);pearl.scale.z=.3;}
      }
      for(const x of [-.06,-.38])rod(v(x,-1.02,.13),v(x,1.1,.075),.012,brassMat,body);
      for(let i=0;i<3;i++){const y=-.76+i*.22;const guard=ring(.12,.008,body,[.46,y,.24],brassMat);guard.rotation.y=.2;}
      const airCone=mesh(new T.CylinderGeometry(.052,.15,2.25,48),mats.air,air,[-.22,.05,0]);airCone.name='Conical air column';
      assembly.rotation.z=-.12;
    }else if(instrumentId==='panpipes'){
      for(let i=0;i<9;i++){
        const length=2.8-i*.18,x=(i-4)*.23;
        const pipe=mesh(new T.CylinderGeometry(.095,.095,length,48,1,true),mats.wood,body,[x,-length/2+1.3,0]);covers.push(pipe);
        const inside=mesh(new T.CylinderGeometry(.083,.083,length-.04,32),mats.air,air,[x,-length/2+1.3,0]);
        const lip=ring(.095,.012,body,[x,1.3,0],mats.spruce);lip.rotation.x=Math.PI/2;
        mesh(new T.CylinderGeometry(.09,.09,.035,32),mats.wood,body,[x,1.3-length,0]);inside.name='closed tube air';
      }
      for(const y of [.45,.65])box([2.1,.06,.25],mats.spruce,body,[0,y,0]);
      rod(v(-.45,1.8,.05),v(-.2,1.35,0),.02,mats.air,exciter);
    }else{
      // Bore aspect ratio is the plan's 0.57 m x 7.3 mm diagnostic tube.
      const r=.0073/.57*3.4;
      const bare=instrumentId==='duduk'||instrumentId==='whistle'||instrumentId==='recorder';
      const conical=instrumentId==='saxophone'||instrumentId==='double-reed';
      const bodyMat=instrumentId==='duduk'||instrumentId==='recorder'?mats.wood:material;
      const barrel=mesh(new T.CylinderGeometry(r*1.8,conical?r*3:r*1.8,3.4,64,1,true),bodyMat,body);barrel.rotation.z=Math.PI/2;covers.push(barrel);
      const bore=mesh(new T.CylinderGeometry(r,r,3.4,48),mats.air,air);bore.rotation.z=Math.PI/2;
      for(let i=0;i<9;i++){
        const x=-1.2+i*.29;
        const cup=mesh(new T.CylinderGeometry(bare ? .026 : .052,bare ? .026 : .052,.016,32),bare?mats.dark:mats.silver,body,[x,r*1.9,.015]);
        if(!bare){rod(v(x,r*1.9,.015),v(x+.035,r*1.2,.11),.007,mats.silver,body);if(i<6){const hole=mesh(new T.CylinderGeometry(.028,.028,.018,32),mats.dark,body,[x,r*1.95,.015]);hole.position.y+=.012;const rim=ring(.034,.006,body,[x,r*1.95+.022,.015]);rim.rotation.x=Math.PI/2;}}
      }
      if(!bare)rod(v(-1.4,r*2,.08),v(1.35,r*2,.08),.012,mats.silver,body);
      if(!bare){for(const x of [-1.43,-.1,1.39]){const joint=ring(r*1.86,.008,body,[x,0,0]);joint.rotation.y=Math.PI/2;}for(const sign of [-1,1])for(let j=0;j<3;j++){const x=.76+j*.16;rod(v(x,r,.07),v(x+.04,r*1.9,sign*.14),.007,mats.silver,body);const lever=mesh(new T.SphereGeometry(.045,24,12),mats.silver,body,[x+.04,r*1.9,sign*.14]);lever.scale.set(1,.25,.65);}}
      if(family==='reeds'){
        const paired=instrumentId==='duduk'||instrumentId==='double-reed';
        if(!paired){flare([[r*1.7,0],[r*1.9,.17],[r*1.75,.32]],bodyMat,body,[-1.7,0,0],v(-1,0,0));const mouth=mesh(new T.CylinderGeometry(.055,.075,.40,48),mats.dark,exciter,[-2.17,0,0]);mouth.rotation.z=Math.PI/2;for(const x of [-2.05,-2.13]){const ligature=ring(.078,.008,exciter,[x,0,0]);ligature.rotation.y=Math.PI/2;}}
        for(const sign of paired?[-1,1]:[1]){const reed=box([paired?.43:.32,.008,instrumentId==='duduk' ? .18 : .075],mats.spruce,exciter,[paired?-1.92:-2.18,-sign*.052,0]);reed.rotation.z=-sign*.07;}
        if(instrumentId!=='duduk'){
          flare([[r*1.8,0],[r*1.9,.13],[r*2.4,.30],[r*3.3,.43]],material,body,[1.64,0,0],v(1,0,0));
        }
      }else{
        const edge=ring(.12,.02,exciter,[-1.2,.1,0]);edge.rotation.x=Math.PI/2;
        rod(v(-1.75,.46,0),v(-1.2,.16,0),.025,mats.air,exciter);
      }
    }
    if(instrumentId!=='saxophone')assembly.rotation.z=.14;assembly.rotation.y=-.15;
  }

  const partMaterials=parts.map(p=>{
    const cache=new Map<T.Material,T.MeshStandardMaterial>();
    p.group.traverse(o=>{if(o instanceof T.Mesh&&!Array.isArray(o.material)){const original=o.material as T.MeshStandardMaterial;let material=cache.get(original);if(!material){material=original.clone();cache.set(original,material);}o.material=material;}});return [...cache.values()];
  });
  return {
    root,parts,
    apply(explode,cutaway,layer,selected=-1){
      mats.air.opacity=layer==='air' ? .5 : .12;
      partMaterials.forEach((materials,i)=>materials.forEach(m=>{m.emissive.set(i===selected?'#b98a42':'#000000');m.emissiveIntensity=i===selected?.025:0;if(m.transparent)m.opacity=layer==='air'?.5:.10;}));
      for(const p of parts){p.group.position.copy(p.origin).addScaledVector(p.offset,explode);p.group.visible=(layer==='all'||p.layer===layer)&&(p.layer!=='air'||family==='voice'||family==='bars'||cutaway||explode>.1||layer==='air');}
      covers.forEach(c=>{c.visible=!cutaway;});
    },
    dispose(){
      const geometries=new Set<T.BufferGeometry>(), materials=new Set<T.Material>();
      root.traverse(o=>{if(o instanceof T.Mesh || o instanceof T.Line){geometries.add(o.geometry);for(const m of Array.isArray(o.material)?o.material:[o.material])materials.add(m);}});
      geometries.forEach(g=>g.dispose());materials.forEach(m=>m.dispose());Object.values(mats).forEach(m=>{if(!materials.has(m))m.dispose();});texture.dispose();root.clear();
    },
  };
}
