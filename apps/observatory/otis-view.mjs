// Orthographic cutaway of the gallery mechanism. Coordinates are millimetres,
// x along the pin, z up. The solver supplies every position and reaction.
const el = (tag, text, style) => {
  const n = document.createElement(tag);
  if (text) n.textContent = text;
  if (style) n.className = style;
  return n;
};

function geometry(source) {
  const vector = (part, field) => {
    const start = source.indexOf(part);
    const block = source.slice(start, source.indexOf('\n  (', start + 1));
    const at = block.indexOf(field);
    const v = block.slice(at + field.length).split(')')[0].split(' ').map(s => 1000 * Number(s.slice(0, -1)));
    if (start < 0 || at < 0 || v.length !== 3 || !v.every(Number.isFinite))
      throw new Error('The tracked elevator geometry changed.');
    return v;
  };
  const tie = vector('(interface "rope"', ':point (');
  if (!source.includes('(part "pawl"')) return {plates:[], tie};
  const plates = [0, 1, 2, 3].map(i => {
    const part = '(part "plate' + i + '"';
    return {center: vector(part, ':position ('), size: vector(part, ':geometry (box ')};
  });
  return {plates, tie, tip:vector('(interface "plate0"', ':point (')};
}

function draw(canvas, model, data, i, yaw) {
  const ctx = canvas.getContext('2d');
  ctx.setTransform(2, 0, 0, 2, 0, 0);
  ctx.fillStyle = '#0b131f'; ctx.fillRect(0, 0, 310, 284);
  const s = Math.sin(yaw), c = Math.cos(yaw), drop = data.fall[i] * 1000;
  const project = ([x,y,z]) => [158 + 8 * (y*c - x*s), 34 - 8 * (z*.98 - (x*c+y*s)*.2)];
  const line = (a,b,color,width) => {
    ctx.beginPath(); ctx.moveTo(...a); ctx.lineTo(...b);
    ctx.strokeStyle = color; ctx.lineWidth = width; ctx.stroke();
  };
  for (let n=-15; n<=15; n+=5) {
    line(project([0,n,3]),project([0,n,-30]),'#182739',1);
    line(project([0,-15,n-15]),project([0,15,n-15]),'#182739',1);
  }
  // The front face is +x for this camera. Draw the far side first.
  const face = (vertices, color) => {
    ctx.beginPath();
    for (const v of vertices) ctx.lineTo(...project(v));
    ctx.closePath(); ctx.fillStyle = color; ctx.fill();
    ctx.strokeStyle = '#cbe4fa55'; ctx.lineWidth = .7; ctx.stroke();
  };
  const box = ([x,y,z], [w,h,d], colors) => {
    const v = (a,b,e) => [x+a*w/2, y+b*h/2, z+e*d/2], side = s < 0 ? -1 : 1;
    face([v(-1,side,1),v(1,side,1),v(1,side,-1),v(-1,side,-1)],colors[0]);
    face([v(1,-1,-1),v(1,1,-1),v(1,1,1),v(1,-1,1)],colors[1]);
    face([v(-1,-1,1),v(-1,1,1),v(1,1,1),v(1,-1,1)],colors[2]);
  };
  const steel = ['#34526c','#52768d','#89aec2'], loaded = ['#b05a29','#ea8742','#ffcf81'];
  const a = data.turn?.[i] ?? 0;
  const carried = ([x,y,z]) => project([x, y*Math.cos(a)-z*Math.sin(a), y*Math.sin(a)+z*Math.cos(a)-drop]);
  const pin = project([0,0,-drop]), tie = carried(model.tie);
  box([0,0,-drop],[6,22,1.6],steel);
  ctx.setLineDash(i && data.rope_N[i] === 0 ? [3,3] : []);
  line([tie[0],0],tie,'#81dfef',2);
  ctx.setLineDash([]);
  line(pin,tie,'#81dfef',2);
  ctx.font = '12px monospace';
  if (model.tip) {
    const tip = carried(model.tip);
    const touching = model.plates.some((_,k) => data['plate'+k+'_N'][i] > 0);
    model.plates.forEach(({center,size}, k) => {
      const load = data['plate'+k+'_N'][i];
      box(center,size,load > 0 ? loaded : steel);
      ctx.fillStyle = load > 0 ? '#ffbc78' : '#a6bdd0';
      ctx.fillText('P'+k,46,project(center)[1]+4);
    });
    // Show the attachment through the front of the rack. The point, not
    // the drawn link's thickness, is the Hertz contact geometry.
    line(pin,tip,'#5a321f',12); line(pin,tip,'#f7a560',8);
    for (const p of [pin,tip]) {
      ctx.beginPath(); ctx.arc(...p,5,0,2*Math.PI); ctx.fillStyle='#ffe2ae'; ctx.fill();
      ctx.strokeStyle='#482b20'; ctx.lineWidth=1.5; ctx.stroke();
    }
    if (touching) {
      ctx.beginPath(); ctx.arc(...tip,10,0,2*Math.PI); ctx.strokeStyle='#fff9d9'; ctx.stroke();
    }
  }
  line([35,265],[75,265],'#a6bdd0',2);
  ctx.fillStyle='#a6bdd0'; ctx.fillText('5 mm',84,269);
}

export function otisReplay(source) {
  const panel = el('section', null, 'otis-view');
  const message = el('p','Loading local WASM runtime…');
  const stop = el('button','Cancel replay','small-button');
  panel.append(message,stop);
  let frame, worker, timer;
  const close = () => { clearTimeout(timer); worker?.terminate(); cancelAnimationFrame(frame); };
  const fail = reason => { close(); message.textContent = reason; stop.remove(); };
  stop.onclick = () => fail('Replay cancelled.');
  try {
    const model = geometry(source);
    worker = new Worker('./otis-worker.mjs',{type:'module'});
    timer = setTimeout(() => fail('Replay exceeded 60 seconds.'),60000);
    worker.onerror = () => fail('The Otis worker could not start.');
    worker.onmessage = ({data}) => {
      if (data.error) return fail(data.error);
      if (data.progress != null) {
        message.textContent = 'Solving the assembly locally · '+Math.floor(data.progress*100)+'%';
        return;
      }
      close(); stop.remove();
      const f = data.frames, last = f.time.length-1;
      const scene = el('div', null, 'otis-scene');
      const canvas = el('canvas'); canvas.width = 620; canvas.height = 568;
      canvas.setAttribute('aria-label','3D cutaway of the platform and safety catch');
      const readings = el('div',null,'otis-loads');
      scene.append(canvas,readings);
      const values = new Map();
      const reading = (name,channel) => {
        const value = el('strong');
        const line = el('div');
        line.append(el('span',name),value); readings.append(line); values.set(channel,value);
      };
      reading('Rope tension','rope_N');
      model.plates.forEach((_,k) => reading('Plate P'+k,'plate'+k+'_N'));
      if (!model.plates.length) readings.append(el('p','Pawl and rack removed'));
      readings.append(el('p','A dashed line marks a slack rope.'));
      const slider = el('input'); slider.type='range'; slider.min=0; slider.max=last;
      slider.setAttribute('aria-label','Recorded solver step');
      const row = el('div',null,'system-file-row');
      const play = el('button','Play','small-button'), peak = el('button','Peak load','small-button');
      const orbit = el('input'); orbit.type='range'; orbit.min=-60; orbit.max=60; orbit.value=28;
      orbit.setAttribute('aria-label','Camera azimuth');
      row.append(play,peak,el('span','Rotate'),orbit);
      const position = el('output');
      let max=0, at=0, plate=0;
      model.plates.forEach((_,k) => f['plate'+k+'_N'].forEach((load,j) => {
        if (load > max) { max=load; at=j; plate=k; }
      }));
      peak.disabled = max === 0;
      slider.value = max ? at : last;
      message.textContent = (max ? 'Peak load '+ max.toFixed(2)+' N on P'+plate : 'No plate load') +
        ' · Maximum fall '+(1000*Math.max(...f.fall)).toFixed(4)+' mm · Local WASM';
      const show = () => {
        const i = Number(slider.value);
        draw(canvas,model,f,i,Number(orbit.value)*Math.PI/180);
        for (const [key, value] of values) {
          value.textContent = i ? f[key][i].toFixed(2)+' N' : '—';
          value.parentNode.classList.toggle('loaded',f[key][i] > 0);
        }
        position.textContent = (1000*f.time[i]).toFixed(4)+' ms · Fall '+(1000*f.fall[i]).toFixed(4)+
          ' mm · Downward velocity '+f.platform_down[i].toFixed(4)+' m/s';
      };
      const pause = () => { cancelAnimationFrame(frame); frame=null; play.textContent='Play'; };
      peak.onclick = () => {pause(); slider.value=at; show();};
      slider.oninput = () => {pause(); show();}; orbit.oninput=show;
      play.onclick = () => {
        if (frame) return pause();
        if (Number(slider.value) === last || Number(slider.value) === at) slider.value=0;
        const start = performance.now(), from = Number(slider.value);
        play.textContent='Pause';
        const tick = now => {
          slider.value = Math.min(last, from+Math.floor((now-start)*last/8000)); show();
          if (Number(slider.value) >= last) pause(); else frame=requestAnimationFrame(tick);
        };
        frame=requestAnimationFrame(tick);
      };
      panel.append(scene,position,slider,row); show();
    };
    worker.postMessage(source);
  } catch (err) { fail(err.message); }
  return {panel, close};
}
