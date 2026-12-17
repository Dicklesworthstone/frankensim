// Only the public IRP work records are projected. Comments, assignees, local
// notes, unrelated programs and the epic's copied plan are never published.
export const IRP_EPIC='frankensim-irp-v5-instrument-realism-pexfp';
export type BeadRecord={id:string;title:string;description?:string;status:string;updated_at:string;acceptance_criteria?:string;dependencies?:{depends_on_id:string;type:string}[]};
export type WorkUpdate={id:string;beadId:string;title:string;status:string;updatedAt:string;deps:string[];sections:{title:string;text:string}[]};
export type BeadUpdates={updatedAt:string;work:WorkUpdate[]};

export function projectBeadUpdates(records:BeadRecord[],workIds:string[]):BeadUpdates {
  const ids=new Set(workIds),seen=new Set<string>(),work:WorkUpdate[]=[];
  // Labels only for plan rows and owner decisions; any other blocker shows its bead ID.
  const names=new Map(records.filter(record=>record.id.startsWith(IRP_EPIC+'.')).map(record=>{
    const name=record.title.match(/^\[IRP\]\s+([\w.-]+)/)?.[1];
    return [record.id,name!==undefined&&(ids.has(name)||/^OD\d+$/.test(name))?name:undefined];
  }));
  for(const record of records){
    if(!record.id.startsWith(IRP_EPIC+'.'))continue;
    const match=record.title.match(/^\[IRP\]\s+([^:]+):\s*(.+)$/);
    if(!match)continue;
    // Owner decisions and follow-ups filed after the plan have no Appendix E row.
    // A renamed or dropped plan row still fails the missing-records check below.
    if(!ids.has(match[1]!))continue;
    const id=match[1]!;
    if(seen.has(id))throw new Error(`Duplicate IRP work record: ${id}`);
    seen.add(id);
    const sections:WorkUpdate['sections']=[];
    if(record.acceptance_criteria?.trim())sections.push({title:'Current acceptance criteria',text:record.acceptance_criteria.trim()});
    const parts=(record.description??'').split(/^## /m);
    for(const part of parts){
      const newline=part.indexOf('\n');if(newline<0)continue;
      const title=part.slice(0,newline).trim(),text=part.slice(newline+1).trim();
      if(title==='This work item'){
        // The first DONE-WHEN is copied from Appendix E. Keep its stricter
        // successor, without the dependency prose or historical export note.
        const start=text.search(/^\*\*DONE-WHEN[^\n]*(?:tightened|polish)/im);
        if(start>=0)sections.push({title:'Tightened acceptance',text:text.slice(start).split(/^\*\*Depends on:/m)[0]!.split(/^> \*\*Polish/m)[0]!.trim()});
      }else if(/^(?:DONE-WHEN|Slice specification|Falsifier protocol|Experiment protocol rules|Implementation notes|Tests)\b/.test(title)&&/polish/i.test(title)){
        sections.push({title,text});
      }
    }
    const deps=(record.dependencies??[]).filter(edge=>edge.type==='blocks').map(edge=>names.get(edge.depends_on_id)??'bead:'+edge.depends_on_id.replace(/^frankensim-/,''));
    work.push({id,beadId:record.id,title:match[2]!,status:record.status,updatedAt:record.updated_at,deps,sections});
  }
  const missing=workIds.filter(id=>!seen.has(id));
  if(missing.length)throw new Error(`IRP export is missing work records: ${missing.join(', ')}`);
  work.sort((a,b)=>workIds.indexOf(a.id)-workIds.indexOf(b.id));
  return {updatedAt:work.reduce((latest,row)=>row.updatedAt>latest?row.updatedAt:latest,''),work};
}

const escape=(text:string):string=>text.replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]!));
const inline=(text:string):string=>text.split(/(`[^`]+`|\*\*[^*]+\*\*)/g).map(token=>/^`[^`]+`$/.test(token)?`<code>${escape(token.slice(1,-1))}</code>`:/^\*\*[^*]+\*\*$/.test(token)?`<strong>${escape(token.slice(2,-2))}</strong>`:escape(token)).join('');

// A small, deliberately non-executing renderer for task prose. Raw HTML and
// Markdown URLs remain text. Fenced commands are displayed, never run.
export function renderBeadText(text:string):string {
  return text.split(/(```[\s\S]*?```)/g).map(part=>{
    if(part.startsWith('```'))return `<pre><code>${escape(part.replace(/^```[^\n]*\n?/,'').replace(/```$/,''))}</code></pre>`;
    return part.split(/\n\s*\n/).filter(block=>block.trim()).map(block=>{
      const lines=block.trim().split('\n');
      if(lines.length===1&&/^#{1,6}\s/.test(block))return `<h5>${inline(block.replace(/^#{1,6}\s+/,''))}</h5>`;
      if(lines.every(line=>/^\s*[-*]\s/.test(line)))return `<ul>${lines.map(line=>`<li>${inline(line.replace(/^\s*[-*]\s+/,''))}</li>`).join('')}</ul>`;
      if(lines.every(line=>line.trim().startsWith('|')))return `<pre class="bead-table">${escape(block)}</pre>`;
      return `<p>${lines.map(line=>inline(line)).join('<br>')}</p>`;
    }).join('');
  }).join('');
}
