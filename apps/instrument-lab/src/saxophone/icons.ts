const paths:Record<string,string>={
  notes:"M8 16V5l12-2v11M8 9l12-2M8 16c0 4-7 5-7 2s7-5 7-2m12-2c0 4-7 5-7 2s7-5 7-2",
  play:"M6 4Q6 2 8 3L21 11Q22 12 21 13L8 21Q6 22 6 20Z",
  pause:"M5 4h5v16H5zM15 4h5v16h-5z",wave:"M2 10v4m4-8v12m4-15v18m4-14v10m4-12v14m4-9v4",
  piano:"M3 4h18q1 0 1 1v14q0 1-1 1H3q-1 0-1-1V5q0-1 1-1zM8.5 4v16M15.5 4v16M7 4v9h3V4m4 0v9h3V4",
  info:"M22 12a10 10 0 1 1-20 0 10 10 0 0 1 20 0M12 11v6m0-10v.3",
  expand:"M3 9V3h6m6 0h6v6m0 6v6h-6m-6 0H3v-6",close:"M5 5l14 14M5 19L19 5",
  mic:"M8 6a4 4 0 0 1 8 0v5a4 4 0 1 1-8 0zM5 10v1a7 7 0 1 0 14 0v-1M12 18v4M9 22h6",
  focus:"M2 8V3h5m10 0h5v5m0 8v5h-5m-10 0H2v-5M16 12a4 4 0 1 1-8 0 4 4 0 1 1 8 0",
  plus:"M4 12h16M12 4v16",minus:"M4 12h16",chevron:"M5 9l7 7 7-7",
  reset:"M4 4v6h6M4 10a8.5 8.5 0 1 1 1 7",start:"M3 5v5h5M3 10a9 9 0 1 1 2 8M12 7v5l3 2",
  rotate:"M7 11l4-3-4-3M20 10c4 2 3 6-2 7s-16 .7-16-4q0-5 9-5M12 13v9",
  arrow:"M4 12h16m-6-6 6 6-6 6",prev:"M5 5v14M19 5l-10 7 10 7z",next:"M19 5v14M5 5l10 7-10 7z",
  loop:"M17 2l4 4-4 4m4-4H8q-5 0-5 5v1m4 10-4-4 4-4m-4 4h13q5 0 5-5v-1",
  left:"M5 5v14M20 12H9l5-5M9 12l5 5",right:"M19 5v14M4 12h11l-5-5m5 5-5 5"
};
export function icon(el:HTMLElement,name:string){
  if(el.dataset.icon===name&&el.firstChild)return;
  el.dataset.icon=name;
  const ns="http://www.w3.org/2000/svg",svg=document.createElementNS(ns,"svg");
  svg.setAttribute("viewBox","0 0 24 24");svg.setAttribute("aria-hidden","true");
  const path=document.createElementNS(ns,"path");
  for(const [key,value] of Object.entries({d:paths[name]!,stroke:"currentColor",
    "stroke-linecap":"round","stroke-linejoin":"round","stroke-width":"1.7",
    fill:["play","pause"].includes(name)?"currentColor":"none"}))path.setAttribute(key,value);
  svg.appendChild(path);el.replaceChildren(svg);
}
for(const el of document.querySelectorAll<HTMLElement>("i[data-icon]"))icon(el,el.dataset.icon!);
