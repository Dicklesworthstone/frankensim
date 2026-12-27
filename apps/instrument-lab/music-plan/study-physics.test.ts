import assert from 'node:assert/strict';
import test from 'node:test';
import { readFileSync, existsSync } from 'node:fs';
import { computeLesson, defaults, besselJ0, TRACT, orthotropicModulus, replayDisplacement, replayProbe, type ReplayBody } from './study-physics.ts';
import { studies, familyFor } from './studies.ts';
import { instruments } from './content.ts';
import { resonator, bessel, excite, evaluateModes, modalEnergy, sonification, type ResonatorKind } from './resonance-physics.ts';
import {decodePressure,pressureMix,pressureRms,fixedPressureGain,type PressureMeta} from './pressure-physics.ts';
import {projectBeadUpdates,renderBeadText,IRP_EPIC,type BeadRecord} from './bead-updates.ts';

const near=(a:number,b:number,tolerance=1e-8):void=>assert.ok(Math.abs(a-b)<tolerance,`${a} != ${b}`);

test('published work refinements retain task changes and only blocking edges',()=>{
  const records:BeadRecord[]=[
    {id:IRP_EPIC+'.1',title:'[IRP] OD10 (owner decision, ask): approval',status:'open',updated_at:'2026-10-16T00:00:00Z'},
    {id:IRP_EPIC+'.8',title:'[IRP] F1: Revised title',status:'in_progress',updated_at:'2026-10-16T01:00:00Z',description:'## This work item\n**DONE-WHEN:** base\n\n**DONE-WHEN, tightened (polish r1):** stricter\n\n**Depends on:**\n- old prose\n\n## Module specification (plan §4)\nCopied plan\n\n## Tests (polish r1)\n### Native verification\n`test_named` with tolerance 1e-6',dependencies:[{depends_on_id:IRP_EPIC+'.1',type:'blocks'},{depends_on_id:IRP_EPIC,type:'parent-child'},{depends_on_id:'frankensim-other',type:'related'}]},
    {id:'another-epic.1',title:'[IRP] F1: unrelated',status:'closed',updated_at:'2026-10-17T00:00:00Z'},
  ];
  records[1]!.description+='\n\n## Experiment protocol rules (polish r1; shared by every X-* bead)\nFreeze inputs before the first decisive run. BLOCKED keeps the task open.';
  const snapshot=projectBeadUpdates(records,['F1']);
  assert.equal(snapshot.work.length,1);assert.equal(snapshot.work[0]!.status,'in_progress');assert.equal(snapshot.work[0]!.title,'Revised title');
  assert.deepEqual(snapshot.work[0]!.deps,['OD10']);assert.equal(snapshot.updatedAt,records[1]!.updated_at);
  assert.deepEqual(snapshot.work[0]!.sections.map(section=>section.title),['Tightened acceptance','Tests (polish r1)','Experiment protocol rules (polish r1; shared by every X-* bead)']);
  assert.ok(!JSON.stringify(snapshot).includes('Copied plan'));assert.ok(!JSON.stringify(snapshot).includes('old prose'));
  const followUp:BeadRecord={id:IRP_EPIC+'.8.1',title:'[IRP] Forced jet lands high: follow-up',status:'open',updated_at:'2026-10-26T00:00:00Z'};
  const blocked=projectBeadUpdates([records[0]!,{...records[1]!,dependencies:[{depends_on_id:followUp.id,type:'blocks'}]},followUp],['F1']);
  assert.equal(blocked.work.length,1);assert.deepEqual(blocked.work[0]!.deps,['bead:'+followUp.id.replace('frankensim-','')]);
  assert.throws(()=>projectBeadUpdates([{...records[1]!,title:'[IRP] F1b: renamed'}],['F1']),/missing work records/);
  assert.throws(()=>projectBeadUpdates(records,['F1','M1.1-W1a']),/missing work records/);
  assert.throws(()=>projectBeadUpdates([...records,records[1]!],['F1']),/Duplicate/);
  const html=renderBeadText('### A test\n\n**Safe** `a < b`\n\n<script>bad()</script>\n\n```sh\nrun <input>\n```');
  assert.match(html,/<h5>A test<\/h5>/);assert.match(html,/<strong>Safe<\/strong>/);assert.match(html,/a &lt; b/);assert.ok(!html.includes('<script>'));assert.match(html,/run &lt;input&gt;/);
  assert.equal(renderBeadText('`unclosed'),'<p>`unclosed</p>');
});

test('every published register row carries its current IRP refinements',()=>{
  const plan=readFileSync(new URL('../../../COMPREHENSIVE_PLAN_FOR_INDISTINGUISHABLE_INSTRUMENTS.md',import.meta.url),'utf8');
  const ids=plan.split('## Appendix E')[1]!.split('\n').filter(line=>/^\| .+ \| [SML] \| /.test(line)).map(line=>line.split('|')[1]!.trim());
  const records=readFileSync(new URL('../../../.beads/issues.jsonl',import.meta.url),'utf8').split('\n').filter(Boolean).map(line=>JSON.parse(line) as BeadRecord);
  const snapshot=projectBeadUpdates(records,ids);assert.equal(snapshot.work.length,ids.length);
  assert.ok(snapshot.work.every(row=>row.sections.some(section=>section.title==='Tests (polish r1)')));
  const byId=new Map(snapshot.work.map(row=>[row.id,row]));
  assert.ok(byId.get('X-Gt3')!.deps.includes('M7.1-W2'));
  const protocol=byId.get('X-Gt3')!.sections.find(section=>section.title.startsWith('Experiment protocol rules'));
  assert.ok(protocol?.text.includes('BLOCKED keeps it open')&&protocol.text.includes('Freeze first'));
  assert.ok(byId.get('M5.5-W2')!.sections.some(section=>section.text.includes('Inconclusive')&&section.text.includes('undercut')));
  assert.ok(byId.get('M0.2-W3')!.sections.some(section=>section.text.includes('Prony')));
});

test('native pressure archive is channel-major, signed, and keeps one gain across mixtures',()=>{
  const meta=JSON.parse(readFileSync(new URL('../public/data/soundboard-modes.json',import.meta.url),'utf8')) as PressureMeta;
  const file=readFileSync(new URL('../public/data/soundboard-modes.i16',import.meta.url));
  const bytes=file.buffer.slice(file.byteOffset,file.byteOffset+file.byteLength),channels=decodePressure(meta,bytes);
  assert.equal(channels.length,32);assert.equal(meta.total_modes,62);
  for(const c of [0,1,17,31])for(const f of [0,1234,42000,meta.frames-1])near(channels[c]![f]!,file.readInt16LE((c*meta.frames+f)*2)*meta.scales_pa[c]!/32767,1e-7);
  const all=pressureMix(channels,0,1),one=pressureMix(channels,0,0),half=pressureMix(channels,0,.5),gain=fixedPressureGain(channels);
  near(pressureRms(all),.2018030179,1e-8);
  near(all.reduce((peak,value)=>Math.max(peak,Math.abs(value)),0),1.7039732206,1e-6);
  for(let f=0;f<meta.frames;f++){
    near(one[f]!,channels[0]![f]!,1e-7);near(half[f]!,one[f]!*.5+all[f]!*.5,2e-7);
    assert.ok(Math.abs(all[f]!*gain)<=.400001);assert.ok(Math.abs(one[f]!*gain)<=.400001);
  }
  assert.throws(()=>decodePressure(meta,new ArrayBuffer(8)),RangeError);
});

test('native replay preserves vector shells, signed head normals and exact stored frames',()=>{
  const shell:ReplayBody={kind:'shell',modes:2,frequencies_hz:[1,2],nodes:new Float32Array([0,0,0]),shapes:new Float32Array([1,2,3,4,5,6]),tris:new Uint32Array(),q:new Float32Array([2,-1,3,4])};
  const delta=new Float32Array(3);replayDisplacement(shell,0,delta);assert.deepEqual([...delta],[-2,-1,0]);
  replayDisplacement(shell,1,delta,1);assert.deepEqual([...delta],[16,20,24]);
  replayDisplacement({...shell,frequencies_hz:[0,2]},1,delta,-2);assert.deepEqual([...delta],[16,20,24]);
  const head:ReplayBody={...shell,kind:'head',nodes:new Float32Array([0,0]),shapes:new Float32Array([2,3])};
  replayDisplacement(head,0,delta);assert.deepEqual([...delta],[0,0,-1]);
  assert.throws(()=>replayDisplacement(head,.5,delta),RangeError);assert.throws(()=>replayDisplacement(head,2,delta),RangeError);
  for(const name of ['cymbal-slowmo','drum-slowmo','snare','drum-hard','cymbal-ring']){
    const header=JSON.parse(readFileSync(new URL(`../public/viz/${name}.json`,import.meta.url),'utf8'));
    const file=readFileSync(new URL(`../public/viz/${name}.bin`,import.meta.url));
    const array=(ref:{offset:number;length:number},integer=false)=>{
      const values=Array.from({length:ref.length},(_,i)=>integer?file.readUInt32LE(ref.offset+i*4):file.readFloatLE(ref.offset+i*4));return integer?new Uint32Array(values):new Float32Array(values);
    };
    for(const b of header.bodies){
      const body:ReplayBody={...b,nodes:array(b.nodes),shapes:array(b.shapes),tris:array(b.tris,true),q:array(b.q)};
      const vertices=body.nodes.length/(body.kind==='head'?2:3),out=new Float32Array(vertices*3);
      // G3. The trace must agree with the moving marker, including when
      // rigid motion is omitted and when the nearest vertex is off-axis.
      const head = body.kind === 'head';
      const probe = replayProbe(body, head ? .06 : .068, head ? .01 : 0);
      assert.equal(probe.node, head ? 34 : 160);
      if (name === 'drum-slowmo') {
        near(probe.peak * header.dt_s, body.head ? .01698 : .00085);
        near(probe.values[probe.peak]!, body.head ? -.00178259 : -.00222016);
      }
      const alternate = replayProbe(body, head ? 0 : .1016, 0, !head);
      assert.equal(alternate.node, head ? 0 : 224);
      for (const f of [0, probe.peak, alternate.peak, header.frames - 1]) {
        replayDisplacement(body, f, out);
        assert.equal(probe.values[f], out[3 * probe.node + 2]);
        replayDisplacement(body, f, out, head ? -1 : -2);
        assert.equal(alternate.values[f], out[3 * alternate.node + 2]);
      }
      for(const frame of [0,750,header.frames-1]){
        replayDisplacement(body,frame,out);assert.ok(out.every(Number.isFinite));
        // Independently read the binary as little-endian scalars at one node.
        const node=7,components=body.kind==='head'?1:3;
        let expected=0;for(let k=0;k<body.modes;k++)expected+=file.readFloatLE(b.shapes.offset+((node*body.modes+k)*components+components-1)*4)*file.readFloatLE(b.q.offset+(frame*body.modes+k)*4);
        near(out[node*3+2]!,expected*(components===1?-1:1),Math.max(1e-10,Math.abs(expected)*1e-6));
      }
      assert.ok(body.tris.every(v=>v<vertices));
    }
  }
});

test('G0: directional compliance recovers material axes and isotropic invariance',()=>{
  const el=11.88e9,er=.078*el,g=.064*el,nu=.372;
  near(orthotropicModulus(0,el,er,g,nu)/el,1);
  near(orthotropicModulus(Math.PI/2,el,er,g,nu)/er,1);
  for(const theta of [0,.2,.7,1.1,Math.PI/2]){
    near(orthotropicModulus(theta,el,er,g,nu)/el,orthotropicModulus(theta+Math.PI,el,er,g,nu)/el);
    near(orthotropicModulus(theta,el,el,el/(2*(1+nu)),nu)/el,1);
  }
});

test('closed/open tube boundaries change both frequency and pressure nodes',()=>{
  const params={...defaults('reeds'),length:.343};
  const closed=computeLesson('reeds',params),open=computeLesson('reeds',{...params,closed:false});
  near(closed.frequency,250);near(open.frequency,500);
  near(closed.shape[0]!,1);near(closed.shape[96]!,0);
  near(open.shape[0]!,0);near(open.shape[96]!,0);
  near(computeLesson('reeds',{...params,mode:2}).frequency,750);
  near(computeLesson('jets',{...params,closed:false,mode:2}).frequency,1000);
});
test('string and beam obey their distinct length scaling',()=>{
  const string=computeLesson('piano',{...defaults('piano'),length:1});
  near(string.frequency,122.4744871391589);near(string.shape[0]!,0);near(string.shape[96]!,0);
  near(computeLesson('piano',{...defaults('piano'),length:2}).frequency,string.frequency/2);
  const beam=computeLesson('bars',defaults('bars'));
  near(beam.frequency,509.03435354,1e-6);
  near(computeLesson('bars',{...defaults('bars'),length:.7}).frequency,beam.frequency/4);
  near(beam.shape[0]!,1);near(beam.shape[96]!,1);
});
test('circular membrane has a stationary rim and a finite centre',()=>{
  near(besselJ0(0),1);near(besselJ0(2.4048255577),0);
  const state=computeLesson('percussion',defaults('percussion'));
  near(state.frequency,149.1394621382);near(state.shape[0]!,1);near(state.shape[96]!,0);
});
test('tract charts retain source dimensions and distinct passive resonances',()=>{
  near(TRACT.a.length,.164);near(TRACT.u.length,.174);near(TRACT.u.diameters[2],.004);
  const a=computeLesson('voice',defaults('voice')),u=computeLesson('voice',{...defaults('voice'),vowel:'u'});
  assert.ok(a.frequency>u.frequency*2);
  for(const state of [a,u]){assert.equal(state.secondary.length,3);assert.ok(state.secondary.every((f,i,list)=>f>0&&(i===0||f>list[i-1]!)));near(state.shape[96]!,0);assert.ok(state.shape.every(Number.isFinite));}
});
test('every instrument has a study; displayed source and work links resolve locally',()=>{
  const root=new URL('../../../',import.meta.url);
  const plan=readFileSync(new URL('COMPREHENSIVE_PLAN_FOR_INDISTINGUISHABLE_INSTRUMENTS.md',root),'utf8');
  const ids=new Set(plan.split('## Appendix E')[1]!.split('\n').filter(row=>row.startsWith('| ')).map(row=>row.split('|')[1]!.trim()));
  for(const instrument of instruments)assert.ok(studies[familyFor(instrument.id)]);
  for(const study of Object.values(studies)){
    for(const module of study.modules)assert.ok(existsSync(new URL(module.path,root)),module.path);
    for(const material of study.materials)if(material.pack)assert.ok(existsSync(new URL(material.pack+'/manifest.tsv',root)));
    for(const step of study.build)assert.ok(ids.has(step.id),step.id);
  }
  for(const kind of ['membrane','string','plate','air'] as const)assert.ok(ids.has(resonator(kind).plan));
});

test('G2: resonator frequencies recover independent canonical ratios and size scaling',()=>{
  const membrane=resonator('membrane');near(bessel(0,0),1);near(bessel(1,0),0);
  near(membrane.modes[0]!.frequency,149.1394621382);
  // Standard circular membrane ratios; paired angular orientations are degenerate.
  near(membrane.modes[1]!.frequency/membrane.modes[0]!.frequency,1.5933405057,1e-9);
  near(membrane.modes[3]!.frequency/membrane.modes[0]!.frequency,2.1355487866,1e-9);
  near(resonator('plate').modes[0]!.frequency,44.3047340793,1e-7);
  for(const kind of ['membrane','string','plate','air'] as const){
    const fixture=resonator(kind),larger=resonator(kind,1.25);
    near(larger.modes[0]!.frequency/fixture.modes[0]!.frequency,kind==='plate'?1/1.25**2:1/1.25);
    if(kind==='string'||kind==='air')for(let i=0;i<fixture.modes.length;i++)near(fixture.modes[i]!.frequency/fixture.modes[0]!.frequency,kind==='string'?i+1:2*i+1);
  }
});

test('G0: reference shapes satisfy their boundaries and membrane modal masses',()=>{
  const membrane=resonator('membrane');
  for(const m of membrane.modes){
    for(const theta of [0,.3,1.1,2,4])near(m.shape(Math.cos(theta),Math.sin(theta)),0,2e-11);
    // Independent midpoint area integral of sigma*phi², not the Bessel norm formula.
    let mass=0;const nr=160,nt=128,r=membrane.width/2;
    for(let j=0;j<nr;j++)for(let k=0;k<nt;k++){
      const radius=(j+.5)/nr,theta=(k+.5)*2*Math.PI/nt;
      mass+=.25*m.shape(radius*Math.cos(theta),radius*Math.sin(theta))**2*radius*r*r/nr*2*Math.PI/nt;
    }
    assert.ok(Math.abs(mass/m.mass-1)<.0003,m.label);
  }
  for(const kind of ['string','plate'] as const)for(const m of resonator(kind).modes){near(m.shape(-1,.3),0);near(m.shape(1,.3),0);if(kind==='plate'){near(m.shape(.2,-1),0);near(m.shape(.2,1),0);}}
  for(const m of resonator('air').modes){near(m.shape(-1,0),1);near(m.shape(1,0),0);}
  const centred=excite(membrane,0,0);
  membrane.modes.forEach((m,i)=>{if(!m.label.startsWith('0,'))near(centred[i]!,0);});
});

test('G0: impulse initial conditions, energy conservation and passive damping agree',()=>{
  for(const kind of ['membrane','string','plate','air'] as ResonatorKind[]){
    const fixture=resonator(kind),a=excite(fixture,.24,.16),p=a.slice(),v=a.slice(),initial=modalEnergy(fixture,a).reduce((x,y)=>x+y,0);
    evaluateModes(fixture,a,0,300,p,v);
    for(let i=0;i<a.length;i++){near(p[i]!,fixture.quantity==='pressure'?a[i]!:0);near(v[i]!,fixture.quantity==='pressure'?0:a[i]!);}
    const energy=()=>fixture.modes.reduce((sum,m,i)=>sum+.5*m.mass*(v[i]!**2+m.omega**2*p[i]!**2),0);
    evaluateModes(fixture,a,.017,Infinity,p,v);near(energy()/initial,1);
    let prior=initial;
    for(let i=0;i<=80;i++){evaluateModes(fixture,a,i*.0005,300,p,v);const now=energy();assert.ok(now<=prior*(1+1e-12));prior=now;}
    assert.ok(prior<initial*.98);
    evaluateModes(fixture,a,.01,300,p,v,2);for(let i=0;i<a.length;i++)if(i!==2){near(p[i]!,0);near(v[i]!,0);}
  }
});

test('sonification is finite, tapered and omits modes above the sample band',()=>{
  for(const kind of ['membrane','string','plate','air'] as const){
    const fixture=resonator(kind),a=excite(fixture,.24,.16),sound=sonification(fixture,a,300,8000);
    assert.equal(sound.length,14400);near(sound[0]!,0);near(sound.at(-1)!,0);
    assert.ok(sound.every(Number.isFinite));assert.ok(sound.some(x=>Math.abs(x)>.01));assert.ok(sound.every(x=>Math.abs(x)<=.2800001));
  }
  const air=resonator('air',.7),a=excite(air,.24,0),last=air.modes.length-1;
  assert.ok(air.modes[last]!.frequency>3600);assert.ok(sonification(air,a,300,8000,last).every(x=>x===0));
});
