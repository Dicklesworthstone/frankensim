// This worker owns one persistent solver. An audio block contains the axial
// microphone, inlet and tip histories, plus a probe row from the final frame.
type Solver = {
  memory:WebAssembly.Memory
  duduk_open():number
  duduk_play(mask:number,pressure:number,opening:number,support:number,tongue:number,shade:number):number
}
let voice:Solver|undefined
const worker=self as unknown as {postMessage(data:unknown,transfer?:Transferable[]):void}
self.onmessage=async e=>{
  try{
    if(e.data.module){
      const {instance}=await WebAssembly.instantiate(e.data.module as ArrayBuffer)
      voice=instance.exports as unknown as Solver
      if(voice.duduk_open()!==128)throw Error('Cannot open the reed model')
      worker.postMessage({ready:true})
      return
    }
    if(!voice)return
    const {mask,pressure,gap,lip,shade}=e.data
    const t=performance.now(),samples=128,blocks=12,count=blocks*samples
    const out=new Float32Array(count*3+102)
    for(let j=0;j<blocks;j++){
      const ptr=voice.duduk_play(mask,pressure,gap,lip,0,shade)
      if(!ptr)throw Error('Wind solver refused this gesture')
      const v=new Float32Array(voice.memory.buffer,ptr,3*samples+102)
      for(let ch=0;ch<3;ch++)
        out.set(v.subarray(ch*samples,(ch+1)*samples),count*ch+j*samples)
      if(j+1===blocks)out.set(v.subarray(3*samples),3*count)
    }
    worker.postMessage({out,elapsed:performance.now()-t},[out.buffer])
  }catch(err){worker.postMessage({error:String(err)})}
}
export {}
