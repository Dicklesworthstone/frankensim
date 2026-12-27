import type {Episode,performanceData} from "./take";

export type Lens = "organ"|"keys"|"wind"|"jet"|"bore"|"work"|"air"|"spectrum";
export type Moment={lens:Lens;episode:Episode;frame:number;companion?:Episode;layer:number;live?:false};
export type LivePipe=Pick<Episode,"take"|"key"|"i">&{read:(column:number,tick:number)=>number};
export type LiveFrame={lens:Lens;episode:LivePipe;frame:number;companion?:LivePipe;layer:0;live:true};
export type Display=Moment|LiveFrame;

// The overview records the END of each 10 ms interval. Tick 0 is rest.
// Keep its units and columns separate from the high-rate attack clock.
export function liveFrame({take,read}:Awaited<ReturnType<typeof performanceData>>,
                          lens:Lens,index:number,frame:number):LiveFrame {
  const pipe=(i:number):LivePipe=>({i,key:take.keys[i]!,take,read:(col,tick)=>read(i,col,tick-1)});
  const episode=pipe(index);
  const pair=lens==="bore"?take.keys.indexOf(String(+episode.key%384+(+episode.key<384?384:0))):-1;
  return {lens,episode,companion:pair<0?undefined:pipe(pair),frame,layer:0,live:true};
}

export function powerAt(pipe:LivePipe,k:number){
  const [,,width,,cut]=pipe.take.bank[pipe.key]![0];
  const flow=pipe.read(3,k),speed=flow/(width*cut);
  return {jet:pipe.read(5,k)*speed,loss:-pipe.read(6,k)*speed,bore:-pipe.read(8,k)*flow};
}
export const note=(n:number)=>["C","D♭","D","E♭","E","F","F♯","G","A♭","A","B♭","B"][n%12]!+(Math.floor(n/12)-1);
export const stops=["8′","8′","8′","2′","2′","4′","1⅓′"];
export const names=["Right · 8′","Left · 8′","Pedal · 8′","Right · 2′","Left · 2′","Pedal · 4′","Right · 1⅓′"];
export const bankOf=(k:string)=>Math.floor(+k/128);
export const pitch=(k:string)=>note(+k%128+[0,0,0,24,24,12,31][bankOf(k)]!);
export const signed=(n:number,dp=1)=>(n>0?"+":"")+n.toFixed(dp);
export const watt=(p:number)=>Math.abs(p)>=.001?signed(p*1000)+" mW":signed(p*1e6,0)+" μW";

export const colours = ["#c2acff", "#73dfca", "#ffc677"];
export const stopIds=["stop0","stop1","stop2","stop3","stop4","flute","larigot"];
const auditions:Record<string,number[]>={
  right:[0,3,6],left:[1,4],pedal:[2,5],octaves:[3,4],foundation:[0,1,2],trio:[0,1,2,3,4]
};
export function soundingRanks(mic:string){
  const single=stopIds.indexOf(mic);
  return single>=0?[single]:auditions[mic];
}
