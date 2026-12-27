// The keyboard supplies a current knot. A recital may need to load a
// trace first. A second click while it loads can cancel the selection.
export function handView(change:()=>void){
  const root=document.getElementById('hand-view')!;
  const buttons=Array.from(root.querySelectorAll('button'));
  let selected=-1;
  function select(next:number){
    selected=next;
    buttons.forEach((b,j)=>b.setAttribute('aria-pressed',String(j===selected)));
  }
  buttons.forEach((button,i)=>button.onclick=()=>{
    select(selected===i?-1:i);
    change();
  });
  return {
    clear(){select(-1);},
    show(available:boolean){root.hidden=!available;},
    get active(){return !root.hidden&&selected>=0;},
    get cut(){return selected===1;},
    get region(){return root.hidden?undefined:(['mouth','lips','lungs'] as const)[selected-2];},
  };
}
