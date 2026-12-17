// Mesh mode inside Observatory's existing run library, chart and export workflow.
import {MeshView} from './mesh-view.mjs';
import {canSection} from './mesh-section.mjs';
import {fieldValue,fieldExtrema,frameAt,probe,boundsOf,compareMeshField,cellCentre} from './mesh-data.mjs';
import {format,drawPlot,palette,nearest} from './visuals.mjs';
const $=id=>document.getElementById(id);
const node=(tag,text)=>{const e=document.createElement(tag);e.textContent=text;return e;};
// Small temperature gradients can disappear at the usual five digits.
// Keep a guard digit beyond the first significant digit of the spread.
function fieldLabels(values){
  const [low,high]=values;
  if(low===high||format(low,5)!==format(high,5))return values.map(v=>format(v,5));
  const magnitude=Math.max(Math.abs(low),Math.abs(high));
  const digits=Math.min(17,Math.max(5,2+Math.ceil(Math.log10(magnitude/(high-low)))));
  return values.map(v=>String(Number(v.toPrecision(digits))));
}
export class MeshWorkspace {
  constructor({notify,onBack,exportComparison,exportHistory,showGridStudy}) {
    this.notify=notify;this.active=false;this.frame=0;this.field=0;this.entity=0;this.component='magnitude';
    const inspector=document.createElement('div');inspector.id='mesh-inspector';
    // Static application markup only; all file-supplied labels use textContent.
    inspector.innerHTML=`<div class="panel-heading"><span class="eyebrow">01 / FIELD EXPLORER</span><span class="tag">RECORDED DATA</span></div>
      <h2>Inspect the continuum</h2><p class="small muted">One mesh. Every physical field.</p>
      <div id="mesh-duct" class="mesh-source-card" hidden>
        <span class="eyebrow" id="duct-origin"></span>
        <p id="fin-case" class="small" hidden></p>
        <button id="fin-table" type="button" class="small-button" hidden>Compare fin designs</button>
        <button id="grid-review" type="button" class="small-button" hidden>Compare three grids</button>
        <strong id="duct-peak"></strong>
        <p class="small" id="duct-air"></p>
        <p class="small" id="duct-balance"></p>
        <p class="small" id="cht-endpoint" hidden></p>
        <div id="board-junctions" hidden>
          <label for="board-junction">Package junction</label>
          <select id="board-junction"></select>
          <div id="board-paths" aria-live="polite"></div>
          <button id="board-locate" type="button" class="small-button">Locate junction</button>
          <p id="board-tie" class="small muted" hidden>Shared temperature. The field cannot distinguish these packages.</p>
        </div>
        <select id="cht-material" aria-label="Jump to a material's hottest cell" hidden></select>
        <p class="small" id="duct-change" hidden></p>
        <button id="duct-hotspot" class="small-button" type="button">Hottest solid</button>
        <button id="duct-fastest" class="small-button" type="button">Fastest air</button>
        <button id="wake-probe" class="small-button" type="button" hidden>Behind obstacle · X velocity</button>
      </div>
      <div id="mesh-cooling" class="mesh-source-card" hidden>
        <span class="eyebrow">COOLING REPORT · UNVERIFIED</span>
        <strong id="cooling-outcome"></strong>
        <p id="cooling-sizing" class="small" hidden></p>
        <p id="cooling-endpoint" class="small"></p>
        <p id="cooling-refinement" class="small" hidden></p>
        <p id="cooling-limit" class="small"></p>
        <p id="cooling-fan" class="small" hidden></p>
        <p id="cooling-radiation" class="small" hidden></p>
        <p id="cooling-trade" class="small" hidden></p>
        <p id="cooling-hotspot" class="small"></p>
        <div id="cooling-gaps" class="small"></div>
        <button id="cooling-peak" class="small-button" type="button"></button>
        <p class="small muted">Mesh counts and temperature extrema agree. File identity and compliance remain unverified.</p>
      </div>
      <div class="mesh-source-card"><span class="eyebrow">SOURCE MESH</span><strong id="mesh-size"></strong><p class="small muted">Surface geometry is displayed to scale. Changing the view leaves the solved values intact.</p></div>
      <div id="mesh-section-box"><label for="mesh-section">Geometry view</label><select id="mesh-section"><option value="">Exterior faces</option><option value="0">X section</option><option value="1">Y section</option><option value="2">Z section</option></select>
      <div id="mesh-section-position-box" hidden><label for="mesh-section-position">Reference plane position <span>m</span></label><input id="mesh-section-position" type="number" step="any" aria-describedby="mesh-section-hint"><label class="sr-only" for="mesh-section-slider">Move section plane in metres</label><input id="mesh-section-slider" type="range" step="any"></div>
      <p id="mesh-section-hint" class="small muted" role="status"></p></div>
      <label for="mesh-field">Physical field</label><select id="mesh-field"></select>
      <div id="mesh-component-box"><label for="mesh-component">Vector display</label><select id="mesh-component"><option value="magnitude">Magnitude |v|</option><option value="0">X component</option><option value="1">Y component</option><option value="2">Z component</option></select></div>
      <label for="mesh-entity" id="mesh-entity-label">Probe entity (zero-based)</label><input id="mesh-entity" type="number" min="0" step="1" value="0">
      <div class="mesh-source-card" id="mesh-change" hidden>
        <span class="eyebrow">CURRENT − PINNED</span>
        <strong id="mesh-change-value"></strong>
        <p id="mesh-pinned-value" class="small muted"></p>
        <label class="mesh-check"><input id="mesh-show-change" type="checkbox"> Color by change</label>
        <p class="small muted">Only the colors change. Metrics and probes keep the current run's values.</p>
        <button id="mesh-probe-change" class="small-button" type="button">Probe largest change</button>
        <p id="mesh-change-peak" class="small muted"></p>
        <button id="mesh-export-change" class="small-button" type="button">Export comparison CSV</button>
      </div>
      <div id="mesh-extrema">
        <label class="mesh-check" id="mesh-scope"><input id="mesh-all-frames" type="checkbox"> Search all frames</label>
        <div class="system-file-row">
          <button class="small-button" id="mesh-probe-min">Probe min</button>
          <button class="small-button" id="mesh-probe-max">Probe max</button>
        </div>
        <p class="small muted mesh-hint">Search all original entities, including those outside the visible section.</p>
      </div>
      <label class="mesh-check"><input id="mesh-wire" type="checkbox"> Show element edges</label>
      <div id="mesh-deformation-box"><label for="mesh-displacement-field">Displacement vector</label><select id="mesh-displacement-field"><option value="">Reference geometry only</option></select><label for="mesh-deformation">Displacement display multiplier <span>×</span></label><input id="mesh-deformation" type="number" min="0" max="100" step="any" value="0"><p class="small muted">0 = reference geometry. Scaling is a visual aid and never alters stored values.</p></div>
      <div class="mesh-source-card"><span class="eyebrow">TRUST THE SCALE</span><p class="small muted">Color limits span every recorded frame. Cell values stay discontinuous across material boundaries. Vertex colors use linear interpolation for display only.</p></div>
      <button id="mesh-new-experiment" class="button secondary">← New native experiment</button>`;
    document.querySelector('.inspector').append(inspector);
    const canvas=document.createElement('canvas');canvas.id='mesh-scene';canvas.tabIndex=0;
    canvas.setAttribute('aria-label','Recorded surface mesh. Drag to rotate, Shift-drag to pan, scroll to zoom. Click to probe; arrow keys rotate.');
    document.querySelector('.canvas-stage').prepend(canvas);
    const footer=document.createElement('div');footer.id='mesh-legend';
    footer.innerHTML='<div><strong id="mesh-field-caption"></strong><span id="mesh-association"></span></div><div class="mesh-scale"><div class="mesh-ramp"></div><div class="mesh-scale-labels"><span id="mesh-min"></span><span id="mesh-max"></span></div></div>';
    document.querySelector('.scene-footer').append(footer);
    const timeline=document.createElement('div');timeline.id='mesh-timeline';
    timeline.innerHTML=`<div class="mesh-transport"><button id="mesh-prev" class="small-button" aria-label="Previous recorded frame">|‹</button><button id="mesh-play" class="small-button" aria-label="Play recorded frames">▶ Play</button><button id="mesh-next" class="small-button" aria-label="Next recorded frame">›|</button><output id="mesh-clock"></output><label class="sr-only" for="mesh-speed">Playback speed</label><select id="mesh-speed"><option value="0.1">0.1×</option><option value="0.25">0.25×</option><option value="1" selected>1×</option><option value="2">2×</option></select></div><label class="sr-only" for="mesh-frame">Recorded frame</label><input id="mesh-frame" type="range" min="0" max="0" value="0"><span id="mesh-frame-note" class="small muted"></span>`;
    document.querySelector('.scene-panel').append(timeline);
    const link=document.createElement('link');link.rel='stylesheet';link.href='/mesh.css';document.head.append(link);
    this.originalEmpty=$('empty-chart').innerHTML;
    this.originalText=new Map();
    for(const selector of ['.metric>span','.metric>small','#signal-heading','#export-csv','.selection-card>.eyebrow']) for(const el of document.querySelectorAll(selector))this.originalText.set(el,el.textContent);
    this.view=new MeshView(canvas,{onPick:hit=>{const f=this.mesh.fields[this.field];this.entity=f?.association==='cell'?hit.cell:hit.point;$('mesh-entity').value=this.entity;this.render();},onError:m=>notify(m,true)});
    $('mesh-field').addEventListener('change',()=>{this.field=Number($('mesh-field').value);this.entity=0;this.component='magnitude';$('mesh-component').value='magnitude';this.render();});
    $('cooling-peak').addEventListener('click',()=>{
      const cooling=this.run.snapshot.cooling;
      this.field=cooling.field;this.entity=cooling.point;this.component='magnitude';this.render();
    });
    $('duct-hotspot').addEventListener('click',()=>this.ductProbe(false));
    $('board-junction').onchange=$('board-locate').onclick=()=>this.showJunction();
    $('grid-review').onclick=()=>{
      const {snapshot,origin,coolingFiles}=this.run;
      showGridStudy(snapshot.cht_report,snapshot.cht.study,origin==='Local engine',coolingFiles?.fins?.limit);
    };
    $('duct-fastest').addEventListener('click',()=>this.ductProbe(true));
    $('wake-probe').addEventListener('click',()=>{
      $('cht-channel').value='probe';
      this.ductProbe(true,this.wakeCell);
    });
    $('cht-channel').addEventListener('change',()=>this.drawProbe());
    $('cht-save').addEventListener('click',()=>exportHistory(this.history));
    $('cht-peak').addEventListener('click',()=>{
      $('cht-channel').selectedIndex=0;
      this.cursor(this.run.snapshot.cht.endpoint.highTime);
    });
    $('cht-material').addEventListener('change',event=>{
      if(event.target.value)this.ductProbe(false,Number(event.target.value));
      event.target.value='';
    });
    $('mesh-component').addEventListener('change',()=>{this.component=$('mesh-component').value;this.render();});
    $('mesh-show-change').addEventListener('change',()=>this.render());
    $('mesh-probe-change').addEventListener('click',()=>{
      const peak=this.comparison?.match?.peak;
      if(!peak)return;
      this.pause();this.entity=peak.entity;this.setFrame(peak.frame);
    });
    $('mesh-export-change').addEventListener('click',()=>{
      const match=this.comparison?.match;
      if(!match?.peak)return;
      const {time_s,series:[current]}=this.trace();
      const [pinned]=probe(this.comparison.other,match.pinned,this.entity,this.component).series;
      const difference=current.values.map((value,i)=>value-pinned.values[i]);
      exportComparison({time_s,series:[
        {...current,label:'current '+current.label},{...pinned,label:'pinned '+pinned.label},
        {...current,label:'difference '+current.label,values:difference},
      ]});
    });
    for(const which of ['min','max']) $('mesh-probe-'+which).addEventListener('click',()=>{
      this.pause();
      const extrema=$('mesh-all-frames').checked?this.view.sourceExtrema():this.frameExtrema;
      if(!extrema)return;
      const {frame,entity,value}=extrema[which],field=this.mesh.fields[this.field];
      this.entity=entity;
      this.setFrame(frame);
      const when=this.mesh.time_s.length>1?' · '+this.mesh.time_s[frame]+' s':'';
      this.notify(`${which==='min'?'Minimum':'Maximum'} · ${field.association} ${entity}${when} · ${value} ${field.unit}`);
    });
    $('mesh-section').addEventListener('change',()=>{
      const value=$('mesh-section').value,axis=Number(value);
      this.setSection(value===''?null:{axis,position:this.referenceBounds.center[axis]});
    });
    $('mesh-section-position').addEventListener('change',()=>{
      if(this.section)this.setSection({...this.section,position:$('mesh-section-position').valueAsNumber});
    });
    $('mesh-section-slider').addEventListener('input',()=>{
      if(this.section)this.setSection({...this.section,position:$('mesh-section-slider').valueAsNumber});
    });
    $('mesh-entity').addEventListener('change',()=>{
      const id=Number($('mesh-entity').value),count=this.mesh.fields[this.field]?.association==='cell'?this.mesh.cell_count:this.mesh.positions_m.length;
      if(!Number.isSafeInteger(id)||id<0||id>=count){notify(`Entity must be an integer from 0 to ${count-1}.`,true);$('mesh-entity').value=this.entity;return;}
      this.entity=id;this.render();
    });
    $('mesh-displacement-field').addEventListener('change',()=>{this.displacement=$('mesh-displacement-field').value===''?null:Number($('mesh-displacement-field').value);this.deform=0;$('mesh-deformation').value='0';this.render();});
    $('mesh-deformation').addEventListener('change',()=>{
      const value=Number($('mesh-deformation').value);if(!Number.isFinite(value)||value<0||value>100){$('mesh-deformation').value=this.deform;notify('Display multiplier must be between 0 and 100.',true);return;}
      const old=this.deform;this.deform=value;
      try{this.updateGPU();}catch(e){this.deform=old;$('mesh-deformation').value=old;notify(e.message,true);}this.render();
    });
    $('mesh-wire').addEventListener('change',()=>this.render());
    $('mesh-frame').addEventListener('input',()=>{this.pause();this.setFrame(Number($('mesh-frame').value));});
    $('mesh-prev').addEventListener('click',()=>{this.pause();this.setFrame(this.frame-1);});
    $('mesh-next').addEventListener('click',()=>{this.pause();this.setFrame(this.frame+1);});
    $('mesh-play').addEventListener('click',()=>this.playing?this.pause():this.play());
    $('mesh-speed').addEventListener('change',()=>{if(this.playing){this.pause();this.play();}});
    $('mesh-speed').prepend(new Option('0.005×','0.005'),new Option('0.01×','0.01'));
    $('mesh-speed').value='1';
    $('mesh-new-experiment').addEventListener('click',()=>{this.pause();onBack();});
    document.addEventListener('visibilitychange',()=>{if(document.hidden)this.pause();else this.view.invalidate();});
    window.addEventListener('pagehide',()=>this.pause());
    this.setVisible(false);
  }
  setVisible(active){this.active=active;document.body.classList.toggle('mesh-mode',active);for(const id of ['mesh-inspector','mesh-scene','mesh-legend','mesh-timeline'])$(id).hidden=!active;}
  airflow(snapshot){
    return snapshot?.cht?.frames?.[this.frame]??snapshot?.cht??snapshot?.duct;
  }
  // The tracked wakes enter along +X. Use the first fluid centre beyond
  // the final hot cell on its row, independent of the measured velocities.
  downstreamCell(){
    const [x,y,z]=cellCentre(this.mesh,this.run.snapshot.cht.point);
    const ids=this.mesh.fields.find(f=>f.label==='material').values[0];
    let nearestX=Infinity,point;
    for(let i=0;i<ids.length;i++){
      if(ids[i]!==0)continue;
      const [a,b,c]=cellCentre(this.mesh,i);
      if(b===y&&c===z&&a>x&&a<nearestX){nearestX=a;point=i;}
    }
    return point;
  }
  ductProbe(air,cell) {
    this.pause();
    const d=this.airflow(this.run.snapshot);
    this.field=this.mesh.fields.findIndex(f=>f.label===(air?'velocity_m_s':'temperature_k'));
    this.entity=cell??(air?d.speedPoint:d.point);
    this.component=air&&cell!=null?'0':'magnitude';
    // Cut through the original cell centre. A slice through a grid face
    // could show the adjacent cell instead of the selected air or metal.
    const axis=this.run.coolingFiles?.fins?0:(air||d.junctions)?2:1;
    const position=cellCentre(this.mesh,this.entity)[axis];
    this.section={axis,position};
    this.render();
  }
  enter(run,baseline) {
    this.setVisible(true);this.run=run;this.baseline=baseline;
    const changed=this.mesh!==run.snapshot.mesh;
    this.history=run.snapshot.cht?.history;
    this.linked=!!run.snapshot.cht?.frames;
    $('cht-history').hidden=!this.history;
    $('export-csv').textContent=this.history?'Probe CSV':this.originalText.get($('export-csv'));
    if(changed&&this.history){
      this.record=this.history.time_s.length-1;
      $('cht-channel').replaceChildren(...this.history.series.map(s=>new Option(s.label+' ('+s.unit+')')));
      $('cht-clock-note').textContent=this.linked?'Each sample selects its grid. Negative X velocity indicates flow against the inlet direction.':'The grid stays at the final time.';
      if(this.linked){
        $('cht-channel').add(new Option('Selected cell probe','probe'));
        $('cht-channel').value='probe';
      }
    }
    if(changed){
      if(this.linked)$('mesh-speed').value='0.005';
      else if(Number($('mesh-speed').value)<0.1)$('mesh-speed').value='1';
      this.pause();this.mesh=run.snapshot.mesh;this.frame=0;this.field=0;this.entity=0;this.component='magnitude';this.deform=0;this.comparison=null;
      this.section=null;this.referenceBounds=boundsOf(this.mesh.positions_m);
      $('mesh-all-frames').checked=false;
      this.displacement=this.mesh.displacement_field??null;
      $('mesh-displacement-field').replaceChildren();const reference=node('option','Reference geometry only');reference.value='';$('mesh-displacement-field').append(reference);
      this.mesh.fields.forEach((f,i)=>{if(f.association==='point'&&f.components===3&&f.unit==='m'){const option=node('option',f.label+' · m');option.value=i;$('mesh-displacement-field').append(option);}});
      $('mesh-displacement-field').value=this.displacement??'';
      $('mesh-deformation').value='0';$('mesh-component').value='magnitude';$('mesh-field').replaceChildren();
      this.mesh.fields.forEach((f,i)=>{const option=node('option',`${f.label} · ${f.unit} · ${f.association}`);option.value=i;$('mesh-field').append(option);});
      if(!this.mesh.fields.length)$('mesh-field').append(node('option','Geometry only · no fields'));
      const c=run.snapshot.cooling;
      $('mesh-cooling').hidden=!c;
      if(c){
        this.field=c.field;this.entity=c.point;
        $('cooling-outcome').textContent=`Reported ${c.outcome} · Estimated · ${c.region}`;
        const d=c.design, sizing=$('cooling-sizing');
        sizing.hidden=!d;
        if(d) sizing.textContent=(d.pulse
          ? `Nominal choice · ${run.coolingFiles ? d.value*20+' W for 0.25 s ('+d.value+'× the 20 W pulse)' : d.value+'× the original pulse'}. The ${d.caseName} case governed at ${d.peak.toFixed(6)} K after ${d.time} s. Synthetic heat capacity.`
          : d.fan
          ? `Nominal choice · ${d.value*100}% fan speed. The hotter case at this speed was ${d.caseName}.`
          : `Nominal choice · ${d.value} W delivered. The next tested power, ${d.value+d.width} W, exceeded ${d.limit} K.`) +
          ` See Evidence for all ${d.rows.length} evaluations.`;
        $('cooling-endpoint').hidden=!c.endpoint;
        if(c.endpoint){
          const error=c.endpoint.halfWidth==null?'unavailable (no resolved time difference)':`±${format(c.endpoint.halfWidth,5)} K`;
          $('cooling-endpoint').textContent=`Final field at ${c.endpoint.time} s only. Temporal error estimate ${error}.`;
        }
        $('cooling-limit').textContent=`${d?.pulse ? 'Final field · ' : ''}Peak ${c.peak} K · effective limit ${c.limit} K. Nominal margin ${c.margin} K, required ${c.required} K.`;
        const a=c.adaptive, refinement=$('cooling-refinement');
        refinement.hidden=!a;
        if(a) refinement.textContent=a.halfWidth==null
          ? `Adaptive refinement unresolved (${a.stop}). Meshes solved · ${a.meshes}. No mesh error estimate.`
          : `Adaptive · ${a.meshes} meshes solved. Estimated peak change ${format(a.change,5)} K within ${format(a.tolerance,5)} K tolerance. Mesh error allowance ±${a.halfWidth} K assumes at least first-order convergence.`;
        const budget=$('cooling-gaps');
        if(c.missing.length) {
          budget.textContent=`Unmeasured terms include ${c.missing.join(', ')}. Remaining headroom after measured terms and required margin is ${c.headroom} K.`;
        } else {
          const remaining=Number((c.margin-c.required-c.total).toFixed(6));
          const largest=c.terms.reduce((a,b)=>a.value>=b.value?a:b);
          budget.replaceChildren(node('strong',`After uncertainty and required margin ≈ ${remaining} K`),
            node('p',`All eight terms accounted for. Total uncertainty ±${c.total} K.`));
          if(largest.value>0) budget.append(node('p',`Largest term · ${largest.kind.replaceAll('-',' ')} ±${largest.value} K`));
        }
        $('cooling-peak').textContent=c.peakCount===1 ? `Probe hottest point · ${c.point}` : `Probe one maximum · ${c.point}`;
        $('cooling-fan').hidden=!c.fan;
        if(c.fan)$('cooling-fan').textContent=`Pressure drop ${c.fan.pressure} Pa · fan input ${c.fan.power} W`;
        const heat=$('cooling-radiation'),r=c.radiation;
        heat.hidden=!r;
        if(r) heat.textContent=(c.endpoint ? 'At '+c.endpoint.time+' s' : 'Steady')+
          (r.out<0 ? ' · inward radiation ' : ' · outward radiation ')+format(Math.abs(r.out),6)+' W · '+
          (r.convection<0 ? 'inward ' : r.convection>0 ? 'outward ' : '')+'convection '+format(Math.abs(r.convection),6)+' W.'+
          (r.share==null ? '' : ' Radiation accounts for '+format(100*r.share,4)+'% of the combined magnitudes.')+
          (c.endpoint ? ' Storage rate '+format(r.storage,6)+' W.' : '');
      }
    }
    const duct=run.snapshot.cht??run.snapshot.duct;
    const fins=run.coolingFiles?.fins;
    $('fin-case').hidden=$('fin-table').hidden=!fins;
    $('fin-case').textContent=fins?.caption??'';
    $('fin-table').onclick=fins?.open??null;
    $('grid-review').hidden=!duct?.study;
    $('mesh-duct').hidden=!duct;
    $('board-junctions').hidden=!duct?.junctions;
    if(duct && changed){
      this.wakeCell=this.linked?this.downstreamCell():undefined;
      $('wake-probe').hidden=this.wakeCell==null;
      if(duct.junctions){
        const menu=$('board-junction');
        menu.replaceChildren();
        let hottest=0;
        duct.junctions.forEach(({name,temperature},i)=>{
          menu.add(new Option(name+' · '+format(temperature,9)+' K',String(i)));
          if(temperature>duct.junctions[hottest].temperature)hottest=i;
        });
        menu.selectedIndex=hottest;
        this.showJunction();
      }else this.ductProbe(this.linked,this.wakeCell);
      if(fins)this.view.reset({alongX:true});
    }else this.render();
    // These compare the two reported maxima, independent of the selected probe.
    this.coolingComparison(run,baseline);
  }
  showJunction(){
    const {junctions,endpoint}=this.run.snapshot.cht;
    const part=junctions[$('board-junction').selectedIndex];
    const {name,power,board,casing,storage,point}=part;
    const mw=w=>format(1000*Math.abs(w),6)+' mW';
    const path=(label,w)=>node('p',(!w?label:w<0?label+' → '+name:name+' → '+label)+' · '+mw(w));
    const rows=$('board-paths');
    rows.replaceChildren(node('p',(endpoint?'At '+format(endpoint.time,6)+' s':'Steady')+' · '+mw(power)+' applied'),
      path('Board',board),path('Case',casing));
    if(endpoint)rows.append(node('strong',(storage>0?'Warming':storage<0?'Cooling':'No change')+' · '+mw(storage)));
    $('board-locate').hidden=point==null;
    $('board-tie').hidden=point!=null;
    if(point!=null)this.ductProbe(false,point);
    else this.render();
  }
  showAirflow(){
    const {run,baseline}=this,duct=this.airflow(run.snapshot);
    if(duct){
      $('duct-origin').textContent=run.origin==='Local engine'?'LOCAL CLI · ESTIMATED':'UNVERIFIED · REPORTED ESTIMATE';
      if(duct.model)$('duct-origin').textContent+=' · '+duct.model.toUpperCase()+' · EXPLORATION ONLY';
      const digits=duct.model?6:3;
      $('duct-peak').textContent='Solid peak '+duct.peak.toFixed(digits)+' K · '+duct.at.map(x=>Number((1000*x).toFixed(2))).join(', ')+' mm';
      $('duct-fastest').textContent=run.snapshot.duct?'Fastest air':'Fastest fluid';
      $('duct-air').textContent=(duct.inlet==null?'':duct.inlet+' m/s inlet · ')+duct.peakSpeed.toFixed(3)+' m/s peak · '+format(duct.flow*1000,5)+' L/s total inflow';
      $('duct-balance').textContent=format(duct.heat,6)+(run.snapshot.duct?' W chip':' W source')+' · '+format(duct.out,6)+' W leaving · relative heat imbalance '+duct.balance.toExponential(2)+
        (run.snapshot.duct?'. One 1 mm grid.':'.');
      const end=duct.endpoint;
      $('cht-endpoint').hidden=!end;
      if(end){
        const peak=run.snapshot.cht.endpoint;
        $('cht-endpoint').textContent=(this.linked?'Field at ':'Final field at ')+format(end.time,6)+' s · storage '+format(end.storage,6)+' W. Highest recorded solid temperature '+peak.high.toFixed(digits)+' K at '+format(peak.highTime,6)+' s.';
      }
      if(end?.unsampledPeak!=null)$('cht-endpoint').textContent+=' The solver reports a higher peak of '+end.unsampledPeak+' K outside the saved samples. Its time is unavailable.';
      const menu=$('cht-material');
      menu.hidden=duct.materials.length<2;
      if(!menu.hidden){
        menu.replaceChildren(new Option('Jump to material peak…',''));
        for(const row of duct.materials)menu.add(new Option(row.id+' · '+row.name+' · '+row.peak.toFixed(3)+' K',String(row.point)));
      }
      const prior=this.airflow(baseline?.snapshot), delta=$('duct-change');
      delta.hidden=!prior || !this.comparison.match?.peak;
      if(!delta.hidden)delta.textContent='Solid peak vs pinned '+(prior.inlet==null?baseline.snapshot.title:prior.heat+' W at '+prior.inlet+' m/s')+' · '+
        (duct.peak>prior.peak?'+':'')+(duct.peak-prior.peak).toFixed(digits)+' K';
    }
  }
  coolingComparison(run,baseline){
    const now=run.snapshot.cooling, before=baseline?.snapshot.cooling;
    const location=point=>this.mesh.positions_m[point].map(v=>format(1000*v,7)).join(', ');
    const hotspot=$('cooling-hotspot');
    if(now) hotspot.textContent=now.peakCount===1 ? 'Hottest vertex XYZ (mm) · '+location(now.point)
      : now.peakCount===this.mesh.positions_m.length ? `All ${now.peakCount} vertices share the same temperature.`
      : `${now.peakCount} vertices share the maximum temperature.`;
    const trade=$('cooling-trade');
    trade.hidden=true;
    if(now && before && baseline!==run && now.region===before.region &&
        now.endpoint?.time===before.endpoint?.time) {
      const match=this.field===now.field ? this.comparison.match
        : compareMeshField(this.mesh,baseline.snapshot.mesh,now.field);
      if(match?.peak) {
        if(now.peakCount===1 && before.peakCount===1 && now.point!==before.point)
          hotspot.textContent='Hottest vertex XYZ (mm) · '+location(before.point)+' → '+location(now.point);
        const change=(a,b)=>{const d=Number((a-b).toFixed(6));return d>0?'+'+d:String(d);};
        trade.textContent=`From pinned · peak ${change(now.peak,before.peak)} K`;
        if(now.fan && before.fan)
          trade.textContent+=` · pressure drop ${change(now.fan.pressure,before.fan.pressure)} Pa · fan input ${change(now.fan.power,before.fan.power)} W`;
        if(now.radiation && before.radiation)
          trade.textContent+=' · change in outward rates · radiation '+change(now.radiation.out,before.radiation.out)+
            ' W · convection '+change(now.radiation.convection,before.radiation.convection)+' W';
        if(now.outcome!==before.outcome)
          trade.textContent+=` · reported decision ${before.outcome} → ${now.outcome}`;
        trade.hidden=false;
      }
    }
  }
  exit(){if(!this.active)return;this.pause();this.setVisible(false);$('cht-history').hidden=true;this.view.set({mesh:null});for(const [el,text] of this.originalText)el.textContent=text;$('empty-chart').innerHTML=this.originalEmpty;}
  updateGPU(){
    const difference=$('mesh-show-change').checked?this.comparison?.difference:null;
    this.view.set({mesh:this.mesh,frame:this.frame,fieldIndex:this.field,component:this.component,
      deform:this.deform,displacementIndex:this.displacement,entity:this.entity,
      wire:$('mesh-wire').checked,section:this.section,difference});
  }
  setSection(section){
    if(section&&(!canSection(this.mesh)||!Number.isInteger(section.axis)||section.axis<0||section.axis>2
      ||!Number.isFinite(section.position)||section.position<this.referenceBounds.min[section.axis]||section.position>this.referenceBounds.max[section.axis])){
      this.sectionControls(true);this.notify('Choose a finite section position within the reference mesh bounds. Sections require original volume cells.',true);return;
    }
    const previous=this.section;this.section=section;
    try{this.updateGPU();}catch(e){
      this.section=previous;this.updateGPU();this.sectionControls(true);this.notify(e.message,true);return;
    }
    this.sectionControls(true);this.render();
  }
  sectionLabel(){return this.section?`${'XYZ'[this.section.axis]} = ${format(this.section.position,7)} m · reference section`:'Exterior faces';}
  sectionControls(restore=false){
    const supported=canSection(this.mesh),section=this.section;
    for(const option of $('mesh-section').options)option.disabled=option.value!==''&&!supported;
    $('mesh-section').value=section?String(section.axis):'';
    $('mesh-section-position-box').hidden=!section;
    if(section){
      for(const id of ['mesh-section-position','mesh-section-slider']){
        const input=$(id);input.min=this.referenceBounds.min[section.axis];input.max=this.referenceBounds.max[section.axis];
        // Playback must not overwrite a number the user is still typing.
        if(restore||id==='mesh-section-slider'||input!==document.activeElement)input.value=section.position;
      }
      $('mesh-section-slider').setAttribute('aria-valuetext',`${section.position} m`);
    }
    $('mesh-section-hint').textContent=!supported?'Sections require original tetrahedral or hexahedral volume cells. This mesh remains available as an exterior view.'
      :!section?'Choose an axis to inspect the volume interior. The plane is defined in the original reference coordinates.'
      :this.view.geometry?.triangles.length===0?'This plane intersects no cell area. Choose another position. Original fields and probes remain available.'
      :'The plane cuts the reference mesh. Displacement bends its display afterward. Colors interpolate only for display; probes retain original source samples.';
  }
  trace(){return this.mesh?probe(this.mesh,this.field,this.entity,this.component):null;}
  updateComparison(){
    const other=this.baseline?.snapshot?.mesh;
    if(this.comparison?.other!==other)$('mesh-show-change').checked=false;
    // Playback and probe changes reuse the same full-field search.
    const key=this.field+':'+this.component;
    if(this.comparison?.other===other&&this.comparison?.key===key)return;
    const match=other&&other!==this.mesh?compareMeshField(this.mesh,other,this.field,this.component):null;
    const difference=match?.peak?{field:other.fields[match.pinned],limit:Math.abs(match.peak.delta)}:null;
    this.comparison={other,key,match,difference};
    $('mesh-change').hidden=!difference;
    if(!difference)$('mesh-show-change').checked=false;
  }
  baselineTrace(trace){
    const {other,match}=this.comparison;
    if(!match)return null;
    const pinned=probe(other,match.pinned,this.entity,this.component);
    const peak=match.peak;
    if(peak){
      const field=this.mesh.fields[this.field],value=pinned.series[0].values[this.frame];
      const delta=trace.series[0].values[this.frame]-value;
      const time=this.mesh.time_s[peak.frame];
      const when=this.mesh.time_s.length>1||time>0?` at ${time} s`:'';
      $('mesh-change-value').textContent=`${delta} ${field.unit} · ${field.association} ${this.entity}`;
      $('mesh-pinned-value').textContent=`Pinned sample ${value} ${field.unit}`;
      $('mesh-change-peak').textContent=peak.delta===0?'All recorded samples agree.'
        :`Largest change by magnitude · ${peak.delta} ${field.unit} at ${field.association} ${peak.entity}${when}.`;
    }
    return pinned;
  }
  render(){
    if(!this.active)return;
    this.updateComparison();
    this.showAirflow();
    const m=this.mesh,f=m.fields[this.field],t=m.time_s[this.frame],bounds=this.referenceBounds;
    try{this.updateGPU();}catch(e){
      // A valid recorded field may exceed an exaggerated display scale in a later frame.
      // Fall back to undeformed geometry; never lose the selected field or its values.
      this.pause();this.deform=0;$('mesh-deformation').value='0';this.updateGPU();this.notify(e.message,true);
    }
    this.sectionControls();
    const endpoint=!this.linked && (this.run.snapshot.cooling?.endpoint??this.run.snapshot.cht?.endpoint);
    const state=endpoint?'FINAL FIELD':m.time_s.length>1?'RECORDED SEQUENCE':'STATIC SNAPSHOT';
    $('scene-heading').textContent='Recorded field explorer';$('scene-state').textContent=`${this.run.origin.toUpperCase()} · ${state}`;
    $('scene-caption').textContent=`${this.section?(this.view.geometry?.triangles.length===0?'EMPTY REFERENCE SECTION':'REFERENCE '+ 'XYZ'[this.section.axis]+' SECTION'):'GEOMETRY TO SCALE'} · ${this.view.gl?'ORIGINAL SOURCE PROBES':'SOFTWARE VIEWPORT · SOURCE PROBES'}`;
    $('scene-subtitle').textContent=`Drag to orbit · Shift-drag to pan · click to probe · ${this.sectionLabel()}${this.deform ? ` · displacement ×${this.deform} (visual only)` : ' · reference geometry'}`;
    $('mesh-scene').setAttribute('aria-label',`${this.sectionLabel()}. Drag to rotate, Shift-drag to pan, scroll to zoom. Click to probe original source entities; arrow keys rotate.`);
    $('mesh-size').textContent=`${m.positions_m.length.toLocaleString()} points / ${m.cell_count.toLocaleString()} cells`;
    $('mesh-field').disabled=!f;$('mesh-component-box').hidden=f?.components!==3;$('mesh-entity').disabled=!f;
    $('mesh-component').value=this.component;$('mesh-field').value=String(this.field);
    $('mesh-entity').value=this.entity;$('mesh-entity').max=(f?.association==='cell'?m.cell_count:m.positions_m.length)-1;
    $('mesh-entity-label').textContent=`Probe ${f?.association||'point'} index (zero-based)`;
    $('mesh-deformation-box').hidden=$('mesh-displacement-field').options.length<2;$('mesh-deformation').disabled=this.displacement==null;
    const range=fieldLabels(this.view.range());
    $('mesh-min').textContent=f?`${range[0]} ${f.unit}`:'—';$('mesh-max').textContent=f?`${range[1]} ${f.unit}`:'—';
    $('mesh-field-caption').textContent=f?(this.view.options.difference?'Δ '+f.label+' · current − pinned':f.label):'Geometry only';
    $('mesh-association').textContent=f?`${f.association} data · all-frame scale${f.components===3?' · '+(this.component==='magnitude'?'magnitude':'XYZ'[Number(this.component)]):''}`:'No physical values inferred';
    $('mesh-frame').max=m.time_s.length-1;$('mesh-frame').value=this.frame;$('mesh-frame').disabled=m.time_s.length===1;
    $('mesh-clock').textContent=this.linked?format(t*1000,6)+' ms':endpoint?`Final · ${t} s`:m.time_s.length===1?'Static snapshot':`${format(t,6)} s`;
    $('mesh-frame-note').textContent=`Frame ${this.frame+1} / ${m.time_s.length} · recorded samples only · no time interpolation`;
    $('mesh-play').disabled=m.time_s.length<2;$('mesh-prev').disabled=this.frame===0;$('mesh-next').disabled=this.frame===m.time_s.length-1;
    $('mesh-extrema').hidden=!f;
    $('mesh-scope').hidden=m.time_s.length===1;
    this.frameExtrema=f?(m.time_s.length===1?this.view.sourceExtrema():fieldExtrema(f,this.component,this.frame)):null;
    const metricValues=[this.frameExtrema?.min.value,this.frameExtrema?.max.value,f?fieldValue(f,this.frame,this.entity,this.component):null,endpoint||m.time_s.length>1?t:null];
    const names=['Field minimum','Field maximum','Probe value','Recorded time'];
    const notes=['All source entities · this frame','All source entities · this frame',`${f?.association||'Entity'} ${this.entity} · exact source sample`,endpoint?'Reported final time only':m.time_s.length>1?'Playback is a recorded-frame hold':'No solver time asserted'];
    const labels=fieldLabels(metricValues.slice(0,3));
    labels.push(format(metricValues[3],5));
    [...document.querySelectorAll('.metric')].forEach((card,i)=>{card.querySelector('span').textContent=names[i];const strong=card.querySelector('strong');strong.replaceChildren(node('span',labels[i]));if(metricValues[i]!=null)strong.append(node('em',i===3?'s':f.unit));card.querySelector('small').textContent=notes[i];});
    document.querySelector('.selection-card>.eyebrow').textContent='EXACT SOURCE PROBE';$('selected-layer').textContent=`${f?.association==='cell'?'Cell':'Point'} ${this.entity}`;
    const dl=$('layer-details');dl.replaceChildren();
    const rows=[['Association',f?.association||'No field'],['Field',f?.label||'Not supplied'],['Value',f?`${metricValues[2]} ${f.unit}`:'—'],['View',this.sectionLabel()],['Displayed triangles',String(this.view.geometry?.triangles.length??m.triangles.length)],['Reference extent (m)',bounds.max.map((v,i)=>format(v-bounds.min[i],5)).join(' × ')]];
    if(f?.association==='point')rows.splice(3,0,['Reference XYZ (m)',m.positions_m[this.entity].map(v=>format(v,7)).join(', ')]);
    const cht=this.run.snapshot.cht??this.run.snapshot.duct;
    if(cht){
      const id=m.fields.find(field=>field.label==='material').values[0][this.entity];
      const name=id===0?'Fluid':cht.materials.find(row=>row.id===id).name;
      const centre=cellCentre(m,this.entity);
      rows.splice(3,0,['Material',id+' · '+name],['Cell centre (m)',centre.map(v=>format(v,7)).join(', ')]);
    }
    if(f?.components===3)rows.splice(3,0,['Original XYZ components',f.values[this.frame].slice(this.entity*3,this.entity*3+3).map(v=>format(v,7)).join(', ')]);
    rows.push(['Source',this.run.snapshot.source.material]);for(const [k,v] of rows)dl.append(node('dt',k),node('dd',v));
    $('signal-heading').textContent='Probe history · recorded samples';$('export-csv').disabled=!f;$('export-json').disabled=false;
    $('listen-cold').disabled=true;$('listen-hot').disabled=true;this.drawProbe();
  }
  drawProbe(){
    if(!this.active)return;
    const trace=this.trace(),m=this.mesh,colors=palette(),lines=[];let unit='';
    if(trace&&m.time_s.length>1){const s=trace.series[0];unit=s.unit;lines.push({x:trace.time_s,y:s.values,color:colors[0]});}
    const comparison=this.baselineTrace(trace);if(comparison&&comparison.time_s.length>1&&m.time_s.length>1)lines.push({x:comparison.time_s,y:comparison.series[0].values,color:colors[2],dashed:true});
    if(this.history && $('cht-channel').value!=='probe'){
      const {time_s:t,series}=this.history,s=series[$('cht-channel').selectedIndex],i=this.linked?this.frame:this.record;
      $('signal-heading').textContent='Solver history · '+t.length+' recorded';
      this.plot=drawPlot($('trace'),[{x:t,y:s.values,color:colors[0]}],{
        range:[t.length===1?0:t[0],t.at(-1)],cursor:t[i],xunit:t.at(-1)<1?'ms':'s',
        yunit:s.unit,ydigits:s.unit==='K'?6:3});
      $('empty-chart').hidden=true;
      $('channels').replaceChildren(node('span','Record '+(i+1)+' · '+t[i]+' s · '+s.values[i]+' '+s.unit));
      return;
    }
    if(this.linked)$('signal-heading').textContent='Cell probe · '+m.time_s.length+' grids';
    const range=m.time_s.length>1?[m.time_s[0],m.time_s.at(-1)]:[0,1];
    this.plot=drawPlot($('trace'),lines,{range,cursor:m.time_s.length>1?m.time_s[this.frame]:null,
      xunit:this.linked?'ms':'s',yunit:unit,ydigits:this.linked&&unit==='K'?6:3});
    $('empty-chart').hidden=!!lines.length;
    $('empty-chart').textContent=!trace?'No field values supplied.':'One recorded snapshot. A time history is not inferred.';
    $('channels').replaceChildren();if(trace)$('channels').append(node('span',`${trace.series[0].label}: ${format(trace.series[0].values[this.frame],7)} ${trace.series[0].unit}`));
    if(this.baseline&&this.baseline!==this.run){
      const message=!comparison?'Pinned run requires matching geometry, field and declared units.'
        :this.comparison.match.peak?'Pinned run · same source geometry, field and times'
        :'Recorded times differ. No sample differences calculated.';
      $('channels').append(node('span',(lines.length>1?'┄ ':'')+message));
    }
  }
  setFrame(index){this.frame=Math.max(0,Math.min(this.mesh.time_s.length-1,index));this.render();}
  cursor(time){
    this.pause();
    if(this.linked)this.setFrame(nearest(this.mesh.time_s,time));
    else if(this.history){this.record=nearest(this.history.time_s,time);this.drawProbe();}
    else this.setFrame(frameAt(this.mesh.time_s,time));
  }
  step(direction){
    this.pause();
    if(this.history&&!this.linked){
      this.record=Math.max(0,Math.min(this.history.time_s.length-1,this.record+direction));
      this.drawProbe();
    }else this.setFrame(this.frame+direction);
  }
  play(){
    if(!this.active||this.mesh.time_s.length<2)return;
    if(this.frame===this.mesh.time_s.length-1)this.setFrame(0);
    const start=performance.now(),time=this.mesh.time_s[this.frame],speed=Number($('mesh-speed').value);
    this.playing=true;$('mesh-play').textContent='Ⅱ Pause';$('mesh-play').setAttribute('aria-label','Pause recorded frames');
    const tick=now=>{
      if(!this.playing)return;const target=time+(now-start)/1000*speed,index=frameAt(this.mesh.time_s,target);
      if(index!==this.frame)this.setFrame(index);
      if(target>=this.mesh.time_s.at(-1)){this.pause();return;}this.timer=requestAnimationFrame(tick);
    };this.timer=requestAnimationFrame(tick);
  }
  pause(){this.playing=false;if(this.timer)cancelAnimationFrame(this.timer);this.timer=null;if($('mesh-play')){$('mesh-play').textContent='▶ Play';$('mesh-play').setAttribute('aria-label','Play recorded frames');}}
  screenshot(download,name){
    const comparing=!!this.view.options.difference;
    this.view.draw();
    const source=this.view.canvas,canvas=document.createElement('canvas');
    const f=this.mesh.fields[this.field],range=fieldLabels(this.view.range());
    const label=comparing?`Δ current − pinned · ${f.label}`:f?.label;
    const component=f?.components===3?' · '+(this.component==='magnitude'?'magnitude':'XYZ'[Number(this.component)]):'';
    const time=this.run.snapshot.cooling?.endpoint || this.run.snapshot.cht?.endpoint ? $('mesh-clock').textContent : this.mesh.time_s.length>1?this.mesh.time_s[this.frame]+' s':'static';
    const captions=[
      `${this.run.origin} · ${this.run.snapshot.title}`,
      f?`${label} (${f.unit}) · ${f.association}${component} · color scale ${range[0]} to ${range[1]}`:'Geometry only',
      `Frame ${this.frame+1}/${this.mesh.time_s.length} · ${time} · displacement ×${this.deform} (display only)`,
      `${this.sectionLabel()}${this.section&&this.view.geometry?.triangles.length===0?' · no cell area at this plane':''}`,
    ];
    if(comparing)captions.push(`Pinned · ${this.baseline.snapshot.title}`);
    // Keep the scale and units readable even on a phone-width canvas.
    canvas.width=Math.max(320,source.width);
    const c=canvas.getContext('2d'),css=getComputedStyle(document.documentElement);
    const width=canvas.width-32,lines=[],font='14px monospace';
    c.font=font;
    for(const caption of captions){
      let line='';
      for(const word of caption.split(/\s+/)){
        const next=line?line+' '+word:word;
        if(line && c.measureText(next).width>width){lines.push(line);line=word;}
        else line=next;
      }
      lines.push(line);
    }
    canvas.height=source.height+24+lines.length*25;
    c.fillStyle=css.getPropertyValue('--panel');c.fillRect(0,0,canvas.width,canvas.height);
    c.drawImage(source,Math.floor((canvas.width-source.width)/2),0);
    c.fillStyle=css.getPropertyValue('--text');c.font=font;
    lines.forEach((line,i)=>c.fillText(line,16,source.height+24+25*i,width));
    canvas.toBlob(blob=>{if(blob)download(blob,'image/png',name);});
  }
}
