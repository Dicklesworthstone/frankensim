// Keep a browser test silent on the machine running it. Chromium has --mute-audio; Playwright's
// WebKit has no such switch, so a page test there plays through the speakers (owner, 2026-12-20
// 22:35 UTC, while a WebKit run recorded a public performance: "stop playing it audibly on this
// machine"). Install before any page script runs:
//
//   import {silenceSpeakers} from "./silent-speakers.mjs";
//   await page.addInitScript(silenceSpeakers);       // or context.addInitScript
//
// Every connection to a real-time context's output then passes through one gain of 0 for that
// context. The graph, its worklets and every analyser or recorder tap upstream run as before; only
// the speakers get nothing. connect() still returns the destination, and disconnect(destination)
// still works. Offline contexts render as before: their destination is a buffer, not a speaker.
// An <audio> or <video> element (the duduk, violin and cello pages use new Audio()) plays muted
// unless a context takes it with createMediaElementSource; then its sound is in the graph, gated
// above, and an element this muted is unmuted so the graph still receives it.
export function silenceSpeakers(){
  const connect=AudioNode.prototype.connect,disconnect=AudioNode.prototype.disconnect;
  const gates=new WeakMap();
  const speaker=node=>node instanceof AudioDestinationNode&&
    !(typeof OfflineAudioContext!=="undefined"&&node.context instanceof OfflineAudioContext);
  const gate=dest=>{
    let g=gates.get(dest);
    if(!g){
      g=dest.context.createGain();
      g.gain.value=0;
      connect.call(g,dest);
      gates.set(dest,g);
    }
    return g;
  };
  AudioNode.prototype.connect=function(target,...rest){
    if(!speaker(target))return connect.call(this,target,...rest);
    connect.call(this,gate(target),...rest);
    return target;
  };
  AudioNode.prototype.disconnect=function(target,...rest){
    if(!speaker(target))return disconnect.call(this,target,...rest);
    return disconnect.call(this,gate(target),...rest);
  };
  const routed=new WeakSet(),mutedHere=new WeakSet();
  const route=el=>{
    routed.add(el);
    if(mutedHere.delete(el))el.muted=false;
  };
  const take=AudioContext.prototype.createMediaElementSource;
  AudioContext.prototype.createMediaElementSource=function(el){
    route(el);
    return take.call(this,el);
  };
  const Source=window.MediaElementAudioSourceNode;
  if(Source)window.MediaElementAudioSourceNode=class extends Source{
    constructor(context,options){
      if(options?.mediaElement)route(options.mediaElement);
      super(context,options);
    }
  };
  const play=HTMLMediaElement.prototype.play;
  HTMLMediaElement.prototype.play=function(...args){
    if(!routed.has(this)&&!this.muted){
      this.muted=true;
      mutedHere.add(this);
    }
    return play.apply(this,args);
  };
  window.speakersSilenced=true;
}
