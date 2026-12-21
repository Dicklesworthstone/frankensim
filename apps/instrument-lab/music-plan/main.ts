/// <reference types="vite/client" />
import './styles.css';
import './overture.css';
import './simulation-cinema.css';
import './listening-room.css';
import { instruments, stages, gates, type Instrument } from './content';
import type { Studio } from './studio';
import { mountMaterialLab } from './material-lab';
import {renderBeadText,type BeadUpdates,type WorkUpdate} from './bead-updates';

declare const __PLAN_HASH__: string;
declare const __PLAN_TEXT__: string;
declare const __BEAD_UPDATES_URL__:string;
declare const __BEAD_UPDATES_HASH__:string;
const plan = __PLAN_TEXT__;
mountMaterialLab();
const listeningObserver=new IntersectionObserver(entries=>{
  if(!entries.some(e=>e.isIntersecting))return;listeningObserver.disconnect();
  void import('./listening-room').then(({mountListeningRoom})=>mountListeningRoom()).catch(()=>{
    document.getElementById('listening-loading')!.textContent='The piano study could not load. The native motion archive and full research plan remain available below.';
  });
},{rootMargin:'200px'});
listeningObserver.observe(document.getElementById('listening-room')!);
const cinemaObserver=new IntersectionObserver(entries=>{
  if(!entries.some(e=>e.isIntersecting))return;cinemaObserver.disconnect();
  void import('./simulation-cinema').then(({mountCinema})=>mountCinema()).catch(()=>{
    document.getElementById('cinema-loading')!.textContent='The native replay could not load. The acquired geometry and full research plan remain available below.';
  });
},{rootMargin:'200px'});
cinemaObserver.observe(document.getElementById('motion')!);
// The first physical exhibit loads on approach; both exhibits use stage.ts.
const resonanceObserver=new IntersectionObserver(entries=>{
  if(!entries.some(e=>e.isIntersecting))return;resonanceObserver.disconnect();
  void import('./resonance').then(({mountResonance})=>mountResonance()).catch(()=>{
    document.getElementById('resonance-canvas')!.textContent='The interactive experiment could not load. The physical plan and instrument atlas remain available below.';
  });
},{rootMargin:'250px'});
resonanceObserver.observe(document.getElementById('resonance')!);
const $ = <T extends HTMLElement = HTMLElement>(id: string): T => {
  const node = document.getElementById(id);
  if (!node) throw new Error(`Missing page element: ${id}`);
  return node as T;
};
const escape = (text: string): string => text.replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]!));
const plain = (text: string): string => text.replace(/\*\*|`/g, '').replace(/\\\|/g, '|');
const motion = (): ScrollBehavior => matchMedia('(prefers-reduced-motion: reduce)').matches ? 'instant' : 'smooth';

type WorkItem = { id: string; title: string; size: string; deps: string[]; done: string; update?:WorkUpdate; searchText?:string };
// The plan supplies both readable atlas links and the authoritative register.
const appendix = plan.split('## Appendix E')[1];
if (!appendix) throw new Error('Technical plan has no authoritative Appendix E');
const work: WorkItem[] = appendix.split('\n').filter(line => line.startsWith('| ')).flatMap(line => {
  const cells = line.split(/(?<!\\)\|/).slice(1, -1).map(cell => cell.trim());
  if (cells.length !== 5 || !['S', 'M', 'L'].includes(cells[2] ?? '')) return [];
  return [{ id: cells[0]!, title: plain(cells[1]!), size: cells[2]!, deps: cells[3]!.split(',').map(s => s.trim()).filter(s => s && s !== '—' && s !== '–'), done: plain(cells[4]!) }];
});
if (!work.length || new Set(work.map(w => w.id)).size !== work.length) throw new Error('Technical plan register is empty or has duplicate IDs');
const byId = new Map(work.map(item => [item.id, item]));

const menu = $<HTMLDetailsElement>('section-menu');
menu.addEventListener('keydown', event => {
  if (event.key === 'Escape' && menu.open) {
    menu.open = false;
    menu.querySelector('summary')?.focus();
  }
});
document.addEventListener('click', event => {
  if (!(event.target instanceof Element)) return;
  if (!menu.contains(event.target) || event.target.closest('a')) menu.open = false;
});

const families = ['All instruments', ...new Set(instruments.map(i => i.family))];
let family = 'Strings';
let selected = instruments.find(i => i.id === 'violin')!;
let studio: Studio | undefined;

function detail(instrument: Instrument): void {
  selected = instrument;
  $('instrument-detail').innerHTML = `
    <span class="detail-motif" aria-hidden="true"></span>
    <a class="back-instruments" href="#family-filters">↑ Choose another instrument</a>
    <div class="detail-top"><p class="eyebrow">${escape(instrument.family)}</p><span class="detail-status ${instrument.page || instrument.available ? 'demo' : ''}">${instrument.page ? 'Has its own page' : instrument.available ? 'Demo available' : 'Planned target'}</span></div>
    <h3>${escape(instrument.name)}</h3><p class="instrument-character">${escape(instrument.character)}</p>
    ${studio ? '' : `<div class="detail-block"><h4>Where the sound comes from</h4><p>${escape(instrument.mechanism)}</p></div><div class="detail-block"><h4>The physical description</h4><p>${escape(instrument.geometry)}</p></div><div class="detail-block"><h4>${instrument.available ? 'Where it stands' : 'The work ahead'}</h4><p>${escape(instrument.challenge)}</p></div>`}
    <div class="detail-links">${instrument.page ? `<a href="https://frankensim.org/${escape(instrument.page)}">Play it at frankensim.org/${escape(instrument.page)} ↗</a>` : ''}${instrument.available ? '<a href="https://frankensim.org/music/">Hear the existing demo ↗</a>' : ''}${instrument.refs.map(id => `<a href="#work-${escape(id)}">${escape(byId.get(id)?.title ?? id)}<small>${escape(id)} ↗</small></a>`).join('')}</div>`;
  $('instrument-list').querySelectorAll<HTMLButtonElement>('button').forEach(button => button.setAttribute('aria-pressed', String(button.dataset.instrument === instrument.id)));
  studio?.select(instrument);
}

function instrumentList(): void {
  const visible = instruments.filter(i => family === 'All instruments' || i.family === family);
  if (!visible.includes(selected)) selected = visible[0]!;
  $('atlas-count').textContent = `${String(visible.length).padStart(2, '0')} entries / Select an instrument`;
  $('instrument-list').replaceChildren(...visible.map((instrument, index) => {
    const button = document.createElement('button');
    button.type = 'button';
    button.className = 'instrument-choice';
    button.dataset.instrument = instrument.id;
    button.setAttribute('aria-pressed', String(instrument === selected));
    button.setAttribute('aria-controls', 'instrument-detail');
    button.innerHTML = `<span class="choice-number" aria-hidden="true">${String(index + 1).padStart(2, '0')}</span><span class="choice-name">${escape(instrument.name)}</span><span class="choice-arrow" aria-hidden="true">↗</span>`;
    button.addEventListener('click', () => {
      detail(instrument);
      if (matchMedia('(max-width: 800px)').matches) {
        $('studio-figure').tabIndex = -1;
        $('studio-figure').focus({ preventScroll: true });
        $('studio-figure').scrollIntoView({ behavior: motion(), block: 'start' });
      }
    });
    return button;
  }));
  detail(selected);
}
$('family-filters').replaceChildren(...families.map(name => {
  const button = document.createElement('button');
  button.type = 'button'; button.textContent = name;
  button.setAttribute('aria-pressed', String(name === family));
  button.addEventListener('click', () => {
    family = name;
    $('family-filters').querySelectorAll('button').forEach(b => b.setAttribute('aria-pressed', String(b === button)));
    instrumentList();
  });
  return button;
}));
instrumentList();
const portraitObserver=new IntersectionObserver(entries=>{
  if(!entries.some(entry=>entry.isIntersecting))return;portraitObserver.disconnect();
  void import('./overture').then(({mountOverture})=>mountOverture()).catch(()=>{
    $('overture-state').textContent='Portrait view · interactive geometry unavailable';
  });
},{rootMargin:'300px'});
portraitObserver.observe($('overture-stage'));
// The page remains readable before WebGL loads. One shared studio is imported
// near the atlas. Both 3D exhibits share the stage factory and stop when idle.
const studioObserver = new IntersectionObserver(entries => {
  if (!entries.some(entry => entry.isIntersecting)) return;
  studioObserver.disconnect();
  void import('./studio').then(({ mountStudio }) => {
    studio = mountStudio(); detail(selected);
  }).catch(() => {
    $('studio-canvas').textContent = 'The 3D study could not load. The instrument description and full technical plan remain available.';
  });
}, { rootMargin: '400px' });
studioObserver.observe($('studio-figure'));

function stageDetail(index: number): void {
  const stage = stages[index]!;
  $('physics-number').textContent = String(index + 1).padStart(2, '0');
  $('physics-detail').innerHTML = `<h3>${escape(stage.title)}</h3><p>${escape(stage.text)}</p><details><summary>Inside the technical plan</summary><p>${escape(stage.technical)}</p><code>${escape(stage.refs)}</code></details>`;
  $('physics-chain').querySelectorAll('button').forEach((b, i) => b.setAttribute('aria-pressed', String(i === index)));
}
$('physics-chain').replaceChildren(...stages.map((stage, index) => {
  const button = document.createElement('button'); button.type = 'button';
  button.innerHTML = `<span aria-hidden="true">0${index + 1} ${index < 4 ? '→' : '↗'}</span><b>${escape(stage.name)}</b><small>${escape(stage.label)}</small>`;
  button.setAttribute('aria-controls', 'physics-detail');
  button.addEventListener('click', () => stageDetail(index));
  return button;
}));
stageDetail(0);

function gateDetail(index: number): void {
  const gate = gates[index]!;
  $('gate-detail').innerHTML = `<span class="gate-id" aria-hidden="true">${gate.id}</span><h3>${escape(gate.subtitle)}</h3><p>${escape(gate.text)}</p><div class="gate-evidence"><span class="eyebrow">What earns this gate</span><p>${escape(gate.evidence)}</p></div>`;
  $('gate-list').querySelectorAll('button').forEach((b, i) => b.setAttribute('aria-pressed', String(i === index)));
}
$('gate-list').replaceChildren(...gates.map((gate, index) => {
  const button = document.createElement('button'); button.type = 'button'; button.className = 'gate-choice';
  button.innerHTML = `<span class="gate-id">${gate.id}</span><b>${escape(gate.title)}</b><span aria-hidden="true">↗</span>`;
  button.setAttribute('aria-controls', 'gate-detail');
  button.addEventListener('click', () => gateDetail(index));
  return button;
}));
gateDetail(4);

const search = $<HTMLInputElement>('work-search');
const track = $<HTMLSelectElement>('work-track');
search.closest('form')!.addEventListener('submit', event => event.preventDefault());
let limit = 12;
let filtered = work;
$('work-total').textContent = `${work.length} defined work items`;
const sourceVersion = plan.match(/Status: \*\*(v\d+(?:\.\d+)?), (\d{4}-\d{2}-\d{2})/)?.slice(1).join(' · ') ?? 'Technical plan';
$('source-version').textContent = `${sourceVersion} · source ${__PLAN_HASH__.slice(0, 10)}`;
document.documentElement.dataset.planHash = __PLAN_HASH__;
const taskStates:Record<string,string>={open:'Open task',in_progress:'Task in progress',closed:'Closed task',blocked:'Blocked task',deferred:'Deferred task'};
const taskState=(state:string):string=>taskStates[state]??state.replaceAll('_',' ');

function renderWork(preserveExpanded = true): void {
  const expanded = new Map(preserveExpanded ? Array.from($('work-list').querySelectorAll<HTMLDetailsElement>('details.work-item'), node => [node.id, {open:node.open,notesOpen:!!node.querySelector('.bead-notes[open]')}] as const) : []);
  const query = search.value.trim().toLocaleLowerCase();
  filtered = work.filter(item => {
    const trackMatch = track.value === 'all' || (track.value === 'milestone' ? item.id.startsWith('M-') : track.value === 'experiment' ? !/^M\d|^M-/.test(item.id) : item.id.startsWith(`${track.value}.`) || item.id.startsWith(`${track.value}-`));
    return trackMatch && (!query || (item.searchText??`${item.id} ${item.title} ${item.done} ${item.deps.join(' ')}`.toLocaleLowerCase()).includes(query));
  });
  const exact=filtered.findIndex(item=>item.id.toLocaleLowerCase()===query||item.update?.beadId.toLocaleLowerCase()===query);
  if(exact>0)filtered.unshift(filtered.splice(exact,1)[0]!);
  const shown = filtered.slice(0, limit);
  $('work-count').textContent = `${shown.length} of ${filtered.length} ${query || track.value !== 'all' ? 'matching' : 'planned'} items`;
  $('work-list').replaceChildren(...shown.map(item => {
    const node = document.createElement('details'); node.className = 'work-item'; node.id = `work-${item.id}`;
    node.open = expanded.get(node.id)?.open ?? false;
    const dependents = work.filter(candidate => candidate.deps.includes(item.id));
    node.innerHTML = `<summary><span class="work-id">${escape(item.id)}</span><span class="work-title">${escape(item.title)}</span><span class="work-size" aria-label="Size ${escape(item.size)}">${escape(item.size)}</span><span class="expand-icon" aria-hidden="true">+</span></summary><div class="work-body"><h4>Done when</h4><p>${escape(item.done)}</p><h4>Depends on</h4><div class="work-deps">${item.deps.length ? item.deps.map(id => byId.has(id) ? `<a href="#work-${escape(id)}" title="${escape(byId.get(id)!.title)}">${escape(id)}</a>` : `<span>${escape(id)}</span>`).join('') : '<p>No register prerequisites.</p>'}</div>${dependents.length ? `<h4>Unblocks ${dependents.length} planned ${dependents.length === 1 ? 'item' : 'items'}</h4><div class="work-deps">${dependents.map(dependent => `<a href="#work-${escape(dependent.id)}" title="${escape(dependent.title)}">${escape(dependent.id)}</a>`).join('')}</div>` : ''}</div>`;
    if(item.update){
      const update=item.update,badge=document.createElement('span');badge.className='work-state';badge.textContent=taskState(update.status);node.querySelector('.work-title')!.append(badge);
      const mountNotes=()=>{
        if(!node.open||node.querySelector('.bead-update'))return;
        node.querySelector('.work-body')!.insertAdjacentHTML('beforeend',`<div class="bead-update"><p class="bead-record">${escape(update.beadId)}<br>Task record updated ${escape(update.updatedAt.replace('T',' ').replace(/\.\d+Z$/,' UTC'))}</p><details class="bead-notes"${expanded.get(node.id)?.notesOpen?' open':''}><summary>Acceptance, implementation & tests <span>${update.sections.length} sections <i aria-hidden="true">+</i></span></summary><div class="bead-prose">${update.sections.map(section=>`<section><h4>${escape(section.title)}</h4>${renderBeadText(section.text)}</section>`).join('')}</div></details></div>`);
      };
      node.addEventListener('toggle',mountNotes);mountNotes();
    }
    return node;
  }));
  if (!shown.length) $('work-list').innerHTML = '<p class="empty-state">No items match. Try a broader term or reset the filters.</p>';
  $('load-more').hidden = shown.length >= filtered.length;
}
search.addEventListener('input', () => { limit = 12; renderWork(); });
track.addEventListener('change', () => { limit = 12; renderWork(); });
$('reset-search').addEventListener('click', () => { search.value = ''; track.value = 'all'; limit = 12; renderWork(); search.focus(); });
$('load-more').addEventListener('click', () => {
  const previous = limit;
  limit += 24;
  renderWork();
  const firstNew = $('work-list').children[previous]?.querySelector('summary');
  if (firstNew instanceof HTMLElement) firstNew.focus({ preventScroll: true });
});
renderWork();

async function loadWorkUpdates():Promise<void>{
  try{
    const response=await fetch(__BEAD_UPDATES_URL__);if(!response.ok)throw new Error('Work updates unavailable');
    const updates=await response.json() as BeadUpdates;
    if(updates.work.length!==work.length||new Set(updates.work.map(row=>row.id)).size!==work.length||updates.work.some(row=>!byId.has(row.id)))throw new Error('Work snapshot mismatch');
    for(const update of updates.work){
      const item=byId.get(update.id)!;item.update=update;item.title=update.title;item.deps=[...new Set([...item.deps,...update.deps])];
      item.searchText=`${item.id} ${item.title} ${item.done} ${item.deps.join(' ')} ${update.beadId} ${update.sections.map(section=>section.text).join(' ')}`.toLocaleLowerCase();
    }
    const active=updates.work.filter(row=>row.status==='in_progress').length,closed=updates.work.filter(row=>row.status==='closed').length;
    $('work-beads-state').textContent=`${updates.work.length} task records · ${active} in progress · ${closed} closed. Task state does not establish instrument validation.`;
    $('work-beads-source').textContent=`Latest task update ${updates.updatedAt.replace('T',' ').replace(/\.\d+Z$/,' UTC')} · snapshot ${__BEAD_UPDATES_HASH__.slice(0,10)}`;
    document.documentElement.dataset.beadsHash=__BEAD_UPDATES_HASH__;$('roadmap').dataset.beadsReady='true';
    const focused=document.activeElement?.closest('.work-item')?.id;
    const anchorTop=focused?document.getElementById(focused)?.getBoundingClientRect().top:undefined;renderWork();
    if(focused){
      const anchor=document.getElementById(focused);anchor?.querySelector<HTMLElement>('summary')?.focus({preventScroll:true});
      if(anchor&&anchorTop!==undefined)window.scrollBy({top:anchor.getBoundingClientRect().top-anchorTop,behavior:'instant'});
    }
  }catch{
    $('roadmap').dataset.beadsReady='error';$('work-beads-state').textContent='Task updates could not load. The base plan remains available; download the task refinements below.';
  }
}
let workUpdatesPromise:Promise<void>|undefined;
const ensureWorkUpdates=():Promise<void>=>workUpdatesPromise??=loadWorkUpdates();
const workUpdatesObserver=new IntersectionObserver(entries=>{
  if(!entries.some(entry=>entry.isIntersecting))return;workUpdatesObserver.disconnect();void ensureWorkUpdates();
},{rootMargin:'700px'});
workUpdatesObserver.observe($('roadmap'));

function openWorkHash(): void {
  if (!location.hash.startsWith('#work-')) return;
  let id: string;
  try { id = decodeURIComponent(location.hash.slice(6)); } catch { return; }
  if (!byId.has(id)) return;
  // Resolve a direct task link after its status rows and added blockers arrive,
  // so the final layout is the one used to position and focus the destination.
  if(!$('roadmap').dataset.beadsReady){void ensureWorkUpdates().then(openWorkHash);return;}
  search.value = ''; track.value = 'all';
  limit = Math.max(12, work.findIndex(w => w.id === id) + 1);
  renderWork(false);
  const item = $<HTMLDetailsElement>(`work-${id}`);
  item.open = true;
  item.querySelector('summary')?.focus({ preventScroll: true });
  item.scrollIntoView({ behavior: motion(), block: 'start' });
}
window.addEventListener('hashchange', openWorkHash);
// Clicking an already-current anchor does not emit hashchange. Support it after
// a filter has removed its row, without intercepting ordinary section links.
document.addEventListener('click', event => {
  if (!(event.target instanceof Element)) return;
  const link = event.target.closest<HTMLAnchorElement>('a[href^="#work-"]');
  if (link && link.hash === location.hash && !event.ctrlKey && !event.metaKey && !event.shiftKey && !event.altKey) {
    event.preventDefault(); openWorkHash();
  }
});
openWorkHash();
