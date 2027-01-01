// The hands, lips and tongue move in continuous time. The 1 ms knots
// are interpolated across render calls, including partial quanta.
const ease = x => x <= 0 ? 0 : x >= 1 ? 1 : x*x*(3-2*x);
const mix = (a,b,t) => a+(b-a)*t;
const tapMs = 96;
// In Legato, keep blowing briefly while the hand moves between keys.
// Count on the 1 ms player clock, including in the buffered transport.
const joinMs = 60;
// Slow the inward stream before rebuilding upstream pressure. The
// fingers can prepare the next note throughout this turnaround.
const turnMs = 22;
const easeOffMs = 44;
// B to C sharp on the foot, the two trill levers and the gizmo
// require an actual move between buttons by one or more digits.
const sideKey = key => key<62||key>=94;

// Support a short broad jet over the upper vents, bringing both
// lips forward. A stationary fingering needs a little more roll.
function advanceJet(u,amount,roll){
  u[0]*=(1+.12*amount)**2;
  u[1]*=1-.20*amount;
  u[2]*=1+.06*amount;
  u[3]*=1+.30*amount;
  u[4]*=1-roll*amount;
}

export class Flutist {
  constructor(module, card) {
    const x=this.x=new WebAssembly.Instance(module).exports;
    new Float64Array(x.memory.buffer,x.buffer(0),208).set(card.device);
    if(card.geometry.ventCover){
      const address=x.buffer(14);
      if(!address)throw Error('Rebuild the flute engine for the moving vent covers');
      new Float64Array(x.memory.buffer,address,2).set(card.geometry.ventCover);
    }
    new Float64Array(x.memory.buffer,x.buffer(9),16).set(card.body);
    new Float64Array(x.memory.buffer,x.buffer(11),47).set(card.tract);
    if(!x.setup()) throw Error('Flute geometry refused');
    this.input=new Float64Array(x.memory.buffer,x.buffer(1),128*21);
    this.audio=new Float32Array(x.memory.buffer,x.buffer(2),128*2);
    this.probes=new Float32Array(x.memory.buffer,x.buffer(3),160);
    this.inlet=new Float32Array(x.memory.buffer,x.buffer(4),128);
    this.oral=new Float32Array(x.memory.buffer,x.buffer(10),16);
    this.lips=new Float64Array(x.memory.buffer,x.buffer(12),48);
    this.inspired=new Float64Array(x.memory.buffer,x.buffer(13),128);
    this.reserve=card.body[1];
    this.restVolume=card.body[2];
    this.breathBreak=0;
    this.lastSupport=0;
    this.refill=false;
    this.turn=0;
    this.effort=0;
    this.releaseBreath=Infinity;
    this.head=0;
    this.pause=0;
    this.positions=card.positions;
    this.first=card.first;
    this.key=69;
    this.down=false;
    this.releaseAt=Infinity;
    this.time=0;
    this.age=1000;
    this.airAge=0;
    this.pulse=card.pulse;
    this.upperUntil=0;
    this.level=this.breath=1;
    this.vibrato=this.depth=.5;
    this.brush=0;
    this.tongueHeld=false;
    this.stroke=0;
    this.strokeUntil=0;
    this.relaxAt=0;
    this.strokeRate=0;
    this.strokePhase=0;
    this.strokeBrush=0;
    this.lifted=-Infinity;
    this.afresh=false;
    this.air=this.airGoal=1;
    this.bend=this.bendGoal=this.roll=this.rollGoal=0;
    this.releaseMs=easeOffMs;
    const p=this.positions[this.key-this.first];
    this.next=new Float64Array(x.memory.buffer,x.buffer(6),21);
    this.next.set(p.attack);
    this.next.set(p.pads,5);
    this.next[0]=0;
    this.moving=x.touch();
    this.opening=this.next[2];
    // Prepare the blade against the ridge before the first key.
    for(let i=0;i<20;i++){
      if(!x.breathe(1))throw Error('Invalid airway card');
    }
    this.prev=this.next.slice();
    this.from=this.next.slice();
  }

  gesture(key,breath,vibrato,overlap=false,articulation='auto',restrike=false,brush=0) {
    this.breath=breath;
    this.depth=vibrato;
    // A tap can begin and end inside one audio quantum. Let the tube
    // speak before closing the tongue, unless another key takes over.
    if(!key){
      // A slider update while lifting the finger cannot extend the hold.
      if(this.down)this.releaseAt=Math.min(this.releaseAt,this.age+(articulation==='legato'?joinMs:0));
      return;
    }
    if(this.down&&key===this.key){
      if(this.releaseAt===Infinity&&!restrike)return;
      // A second press before the tongue opens belongs to the same
      // attack. Any pressure still falling here is from the previous note.
      if(!this.slur&&this.age<=this.lead){
        this.releaseAt=Infinity;
        return;
      }
    }
    // Leave the diaphragm clock running on a slur. A new attack on
    // the same key still needs a consonant, even inside the join time.
    const legato=articulation==='legato';
    const connect=legato ? this.age<=this.releaseAt :
      articulation==='auto'&&overlap&&this.releaseAt===Infinity;
    // A second change of mind need not involve a side key itself.
    // A finger can still be on its way back from the previous one.
    this.exchange=key!==this.key&&(sideKey(key)||sideKey(this.key)||
      (this.moving&&this.exchange&&this.age<=this.lead));
    // The fingerings of E♭6 to F♯6 still carry the note a third or a fourth
    // above them. A slur, or a short consonant, leaves that one sounding.
    // Stop the air, let the pressure go and start the lower note afresh.
    this.afresh=this.next[0]>0&&key!==this.key&&(this.key===93 ? key>=88&&key<=90 :
      this.key===91||this.key===92 ? key===87 :
      this.afresh&&this.age<=this.lead&&key>=87&&key<=90);
    this.slur=connect&&this.down&&this.next[0]>0&&key!==this.key&&!this.exchange&&!this.afresh&&
      (key>62||(legato&&this.time>=this.upperUntil))&&Math.abs(this.key-key)<=(legato?7:5);
    if(key!==this.key)this.moving=true;
    // The tongue can interrupt a sustained air supply without resetting
    // the embouchure or the phase of the player's diaphragm.
    this.repeat=key===this.key&&this.next[0]>0;
    if(!this.slur&&!this.repeat)this.airAge=0;
    const prepared=this.down&&this.land ? this.age : 0;
    this.releaseAt=Infinity;
    this.from.set(this.next);
    this.from[0]=this.head;
    this.from[2]=this.opening;
    this.age=0;
    this.strokePhase=0;
    this.lifted=-Infinity;
    this.down=true;
    const blowing=this.from[0]>0;
    this.leap=blowing&&Math.abs(this.key-key)>5;
    this.deepDrop=blowing&&key>=62&&key<=66&&this.key-key>=22;
    this.footAttack=key<62||(key===62&&this.exchange)||this.deepDrop;
    // A light da grazes the ridge. Keep the complete seal when
    // clearing a distant register, even after a very gentle strike.
    this.brush=this.leap||this.exchange?0:brush;
    // An intervening key during a slide does not instantly silence
    // the high mode. Allow one minimum tap for the lower note to settle.
    if(blowing&&this.key>=71)this.upperUntil=this.time+tapMs*48;
    const dropping=this.time<this.upperUntil;
    // A wide drop into the bottom five notes can trap a higher mode
    // before the next note, even when the bass is only a passing tone.
    const bottom=key<=62, drop=this.key-key;
    this.land=bottom ? !this.repeat&&(!blowing||dropping) :
      blowing ? key<=66&&drop>=9 : key<=64;
    this.octave=this.land&&blowing&&(drop===12||(bottom&&drop===13));
    // Include vented E♭5. A slow release from low D can spend most
    // of a short note on the intervening resonance.
    this.rise=blowing&&this.key<74&&key>=75;
    // Unchanged keys leave the previous oscillation undisturbed.
    // Give a repeated consonant longer to interrupt that oscillation.
    this.lead=this.repeat?Math.round(20-3*this.brush):blowing?13:0;
    // The index finger vents E flat. Allow the pad to lift before
    // sounding a tongued ascent, especially out of the bottom octave.
    if(this.rise&&!this.slur&&key===75)this.lead=26;
    // Off C the index is already down. Off D, start closing the
    // index vent before the tongue opens or the right hand lifts.
    this.risingG=blowing&&key===79&&(this.key===72||this.key===74);
    if(this.risingG&&!this.slur)this.lead=this.key===72?8:20;
    this.vent=this.rise&&(key===76||key===77);
    if(this.land){
      // A slide through a low fingering already started clearing the
      // upper mode. Still allow a full key stroke on the way to D4.
      this.lead=bottom&&this.octave ? 50 : dropping ? Math.max(16,18-prepared) : 22;
    }
    // A third-register oscillation can survive even after the
    // pads have seated. Leave it time to decay under the tongue.
    if(this.deepDrop)this.lead=66;
    if(this.afresh)this.lead=Math.max(this.lead,52);
    if(!this.breathBreak&&(this.refill||this.turn)){
      if(this.refill){
        this.refill=false;
        this.turn=turnMs;
      }
      this.lead=Math.max(this.lead,this.turn+10);
    }
    this.departing=this.key;
    this.key=key;
  }

  knot(){
    // On a low D landing the tongue may still be closed for the
    // first 50 ms. Count the minimum tap from when it opens.
    if(this.age>=this.releaseAt&&(this.breathBreak||this.age>=tapMs+(this.land||this.exchange||this.afresh?this.lead:0))){
      this.releaseAt=Infinity;
      this.down=false;
      this.breathBreak=0;
      this.from.set(this.next);
      this.from[0]=this.head;
      this.from[2]=this.opening;
      this.age=0;
    }
    // A held pedal or uninterrupted slur can last longer than one
    // breath. Release at the chest's resting volume. Take back half
    // the playing reserve before tonguing the current fingering.
    // Neither the note clock nor an assumed flow can fill the lungs.
    const held=this.down&&this.releaseAt===Infinity&&this.airGoal>0;
    if(this.breathBreak){
      this.breathBreak++;
      if(held&&this.oral[8]>=(this.reserve+this.restVolume)/2){
        this.breathBreak=0;
        this.down=false;
        this.gesture(this.key,this.breath,this.depth,false,'tongued',false,this.brush);
      }
    }else if(held&&!this.turn&&this.oral[8]<=this.restVolume){
      this.breathBreak=1;
      this.lastSupport=this.head;
    }
    const u=this.next, t=++this.age;
    this.prev.set(u);
    this.level+=.055*(this.breath-this.level);
    this.vibrato+=.04*(this.depth-this.vibrato);
    if(!this.down){
      u[0]=this.from[0]*(1-ease(t/this.releaseMs));
      u[2]=this.opening;
      return;
    }
    // Wait for the previous button to unload and the new one to
    // seat, even if MIDI sent the note off in the same quantum.
    if(this.exchange&&this.moving&&t===Math.max(1,this.lead))this.lead=t+1;
    const p=this.positions[this.key-this.first], a=t-this.lead;
    // The recital's measured pressure gesture develops over the first
    // second. Carry its three uneven cycles through slurs and strokes,
    // joining at falling zero crossings. The slider sets the excursion
    // of the muscles and lips. The column still determines the pitch.
    const air=++this.airAge;
    const {start,end,knots}=this.pulse;
    const at=(air<end?air:start+(air-end)%(end-start))/10, i=Math.floor(at);
    const pulse=this.vibrato*ease((air-110)/160)*mix(knots[i],knots[i+1],at-i);
    // Low D and the foot use the gentler sustained setting. The other
    // bass notes meet their ordinary fingering at the end of the attack.
    const bottom=this.key<=62;
    if(this.land&&(bottom||a<100)){
      // Close the long tube under the tongue, including a first attack
      // on E flat or E from silence. Clear it with the lips
      // still forward, then increase the supply and reach together.
      // Coming off the octave, allow the ringing second mode to decay
      // and retard the jet a little more before drawing the lips back.
      // From rest there's no preceding mode to clear. Hold a broader
      // sheet a little longer, then draw it back as the tube fills.
      // A thin sheet here can let the high partials speak first.
      const fresh=this.from[0]===0;
      const set=ease(t/this.lead), settle=fresh?ease((a-30)/70):ease((a-15)/85);
      const level=this.level, relax=bottom?ease((a-18)/68):0;
      const blow=mix(p.attack[0]*.64**2,p.sustain[0]*(bottom ? .95**2 : 1),settle)*
          (level*(1-.04*relax))**2*(1+.10*pulse);
      u[0]=mix(this.from[0],blow,set);
      const distance=mix(p.attack[1]*(this.octave ? .72 : fresh ? .61 : .64),p.sustain[1],settle);
      u[1]=mix(this.from[1],Math.min(.009874,level*distance*(1+.015*relax)*(1-.009*pulse)),set);
      u[2]=mix(this.from[2],level*mix(p.attack[2]*(fresh?1.72:1.1),p.sustain[2]*(bottom ? .86 : 1),settle),set);
      u[3]=mix(this.from[3],level*mix(p.attack[3]*(fresh?1.23:1.25),p.sustain[3],settle),set);
      u[4]=mix(this.from[4],level*p.sustain[4]*(bottom ? .7 : 1)*(fresh?.4+.6*settle:settle),set);
      if(this.departing>=70&&this.lead<30){
        // Seat the bass on a broad, shallow sheet while the upper
        // note dies away. Keep the area as the corners move outward.
        const focus=ease(t/15)*ease((115-t)/60);
        const aspect=1-.10*focus;
        u[2]*=aspect;
        u[3]/=aspect;
        u[4]*=aspect;
        u[0]*=(1+.04*focus)**2;
      }
      if(this.footAttack){
        // For a long tube, part the lips as the blade comes away.
        // The opening and the width still have to travel through
        // their mechanical bounds before the air reaches the edge.
        const vowel=ease((a+13)/14)*ease((40-a)/21);
        u[2]*=1+.51*vowel;
        u[3]=Math.min(.0118488,u[3]*(1+.4*vowel));
      }
      if(this.deepDrop)u[2]*=1+.46*set*ease((90-a)/56);
      if(this.deepDrop&&bottom){
        // A D after two octaves of descent needs a closer, more
        // open vowel to carry the fundamental over the fifth partial.
        const close=ease((a-32)/64);
        u[1]*=1-.14*close;
        u[2]*=1+.10*close;
        u[4]*=1+.10*close;
      }else if(this.key<62){
        // Once the long tube is speaking, draw the lips together
        // and roll out. A centred sheet can keep a high partial
        // ringing after a large downward leap.
        const close=ease((a-(this.key===59?61:33))/64);
        u[0]*=(1-.05*close)**2;
        u[1]*=1-(this.key===59?.11:.19)*close;
        u[2]*=1-.17*close;
        u[4]=u[4]*(1-.17*close)+.18*u[2]*close;
      }
      return;
    }
    // Support a wide leap gently while the previous mode decays.
    // Scale lip reach and speed together so the flight phase is retained.
    const body=this.repeat?1:ease((a-15)/78);
    let support=this.leap
      ? mix(this.level,Math.min(this.level,.9),ease(t/8)*ease((125-t)/90))
      : this.level;
    if(this.risingG)support=mix(support,Math.max(support,1),ease(t/13)*ease((125-t)/72));
    const reach=support*(1-.009*pulse);
    const pressure=mix(p.attack[0],p.sustain[0],body)*support**2*(1+.10*pulse);
    const move=ease(t/(this.lead+6));
    for(let j=1;j<5;j++){
      let d=mix(p.attack[j],p.sustain[j],body)*reach;
      if(j===1)d=Math.min(d,.009874);
      if(j===4)d+=.000055*pulse;
      u[j]=mix(this.from[j],d,move);
    }
    const drop=this.departing-this.key;
    const focus=ease((t-2)/18)*ease((130-t)/67);
    if(this.risingG){
      // Off C, move forward and narrow at constant area to keep
      // jet growth while shortening the flight. Off vented D a
      // shorter movement avoids catching the third resonance.
      const lift=ease(t/10)*ease((120-t)/62);
      if(this.departing===72){
        const ratio=1-.2*lift;
        u[1]*=ratio;
        u[2]*=ratio;
        u[3]/=ratio;
        u[4]*=ratio*(1-.55*lift);
      }else{
        u[1]*=1-.04*lift;
        u[4]*=1-.8*lift;
      }
    }
    const advance=this.risingG&&this.departing===72;
    const rise=this.risingG?ease(t/15)*ease((132-t)/70):0;
    if(this.slur){
      u[0]=mix(this.from[0],pressure,ease(t/16));
      if(advance)u[0]*=(1+.08*rise)**2;
      // Without the tongue the old oscillation is still strong. Roll
      // toward the edge on the climb. Coming off high D, draw back
      // to give the longer air column time to capture the jet.
      if(this.key===75&&drop>=4){
        // Spread the slot over vented E flat as the fingers exchange.
        u[1]=Math.min(.009874,u[1]*(1+.06*focus));
        u[2]*=1-.35*focus;
        u[3]*=1+.35*focus;
        u[4]*=1-.75*focus;
      }else if(this.departing===86&&drop>=6){
        u[1]=Math.min(.009874,u[1]*(1+.12*focus));
        u[4]*=1-.85*focus;
      }else if((this.rise&&this.key===77)||(this.key===86&&drop<=-6)){
        u[4]*=1-.85*focus;
      }
      return;
    }
    // Across the break, leave the low-speed regime promptly and
    // support the upper mode until the column takes over.
    const attack=this.rise?1+.18*ease(1-a/64):1;
    u[0]=mix(this.from[0],pressure*attack,ease(t/Math.max(14,this.lead)));
    // Full pressure waiting behind the tongue catches a lower mode of
    // these short tubes. Let it rise with the tongue, as it does from rest.
    if(this.afresh)u[0]=a>0?pressure*ease(a/14):this.from[0]*Math.max(.001,1-ease(t/12));
    if(this.risingG){
      // Keep the roll a little farther forward under the tongue.
      // Carry less of the extra support than on the slurred fifth.
      if(advance)u[0]*=(1+.08*rise)**2;
      u[0]*=(1-.04*rise)**2;
      u[1]*=1-.02*rise;
    }
    if(this.key>=94&&!this.repeat){
      // A short, broad jet catches the upper mode before the
      // longer one takes the stream. Time the retreat from the
      // release, since a trill lever can take longer than a cup.
      advanceJet(u,ease(t/14)*ease((90-a)/56),.40);
    }
    // Centre the jet on the edge as the tongue lifts, then return to
    // the sustained angle. A fresh air column has little initial motion.
    if(a>0&&!this.repeat)u[4]*=1-.7*ease(a/7)*ease(1-a/72);
    if(this.key<=62&&a>0){
      u[0]*=(.86+.09*ease((a-50)/100))**2;
      u[2]*=1-.14*ease(a/16);
      u[4]*=1-.3*ease(a/16);
    }
  }

  articulate(brush){
    // To interrupt a narrow upper slot with a da, leave less clearance
    // under the blade. The tongue still has to travel to the ridge.
    this.stroke=1-(.022-.0087*ease((this.key-64)/8))*brush;
    this.strokeUntil=this.time+18*48;
    this.relaxAt=this.strokeUntil;
  }

  breathe(){
    // Keep the braced gap and supply separate from the solved jet.
    // Feeding recoil back as the next command would ratchet the lips shut.
    const u=this.next;
    this.opening=u[2];
    if(this.breathBreak)u[0]=this.lastSupport*(1-ease(this.breathBreak/easeOffMs));
    this.pause=u[0]>0?0:this.pause+1;
    let blade=1;
    const blowing=this.down&&!this.breathBreak&&this.air>0;
    if(this.refill&&blowing){
      // Breath-controller expression can return on a held key.
      this.refill=false;
      this.turn=turnMs;
    }
    if(blowing){
      const early=this.risingG&&this.departing===74?3:0;
      if(this.footAttack&&!this.slur&&!this.brush){
        // Release the drive sharply, then return to the ordinary
        // vowel. Tissue relaxation opens the airway.
        const a=this.age-this.lead;
        blade=1-ease(a/2)+.63*ease((a-29)/16);
      }else{
        const lift=this.slur?1:ease((this.age-this.lead+early)/(8+5*this.brush));
        blade=mix(this.land?1:1-.022*this.brush,.63,lift);
      }
    }else if(u[0]>0){
      // Let the blade approach the ridge as support falls away.
      // Release velocity determines both motions.
      const progress=this.breathBreak?this.breathBreak/(easeOffMs*.55):this.age/(this.releaseMs*.55);
      blade=.63+.37*ease(progress);
    }else if(!this.refill&&!this.turn&&this.pause>32&&this.oral[8]<this.reserve-.00015){
      this.refill=true;
      this.releaseBreath=Infinity;
    }
    if(this.turn>0){
      const rest=ease(--this.turn/turnMs);
      u[0]=this.effort*rest**2;
      blade=1-rest;
      if(!this.turn)this.turn=-10;
    }else if(this.turn<0){
      // The jaw can still be open when the inward stream stops. For
      // a full ta, wait for actual blade contact before building
      // pressure behind it. A da is allowed to leave a small gap.
      if(this.turn===-10&&blowing&&!this.brush&&!this.slur&&this.oral[4]===0){
        u[0]=0;
        blade=1;
        this.lead++;
      }else u[0]*=ease(1+(++this.turn)/10);
    }else if(this.refill){
      // Let go of the tongue and draw air through the corners during a
      // rest. A new key can interrupt the intake at any point.
      if(this.oral[8]>=this.reserve-.00010&&this.releaseBreath===Infinity)
        this.releaseBreath=this.pause+50;
      if(this.pause>=this.releaseBreath)this.refill=false;
      else{
        blade=0;
        u[0]=-950*ease((this.pause-32)/43)*ease((this.releaseBreath-this.pause)/50);
        this.effort=u[0];
      }
    }
    // An independent consonant can interrupt a held fingering. Keep
    // pressure behind the tongue and let the blade solve the closure.
    // Never oppose the jaw during an intake or its turnaround.
    if(!this.down&&u[0]<=0){
      // Keep the seal through the decay. After that a new stroke owns
      // its own strength, even if the old finger came up before V did.
      this.tongueHeld=false;
      this.stroke=0;
    }
    // A repeated consonant is the same blade movement as a tap. Start
    // afresh after a deliberate stop or a breath. Changing the rate
    // during a phrase must not reset the phase or restrike a key.
    if(!this.strokeRate||this.tongueHeld||this.releaseAt!==Infinity||
       (this.exchange&&this.age<=this.lead)||
       !blowing||this.turn||this.refill||u[0]<=0){
      this.strokePhase=0;
    }else{
      this.strokePhase+=this.strokeRate;
      if(this.strokePhase>=1000){
        this.strokePhase-=1000;
        this.articulate(this.strokeBrush);
      }
    }
    if(this.stroke&&u[0]>0&&!this.turn&&!this.refill){
      const opening=this.tongueHeld?0:ease((this.time-this.strokeUntil)/(8*48));
      if(opening===1)this.stroke=0;
      else{
        // Relax a sustained brush after its consonant. A thin stream
        // held too long can start the lower resonance of a shared tube.
        // Keep that position at lift. Pressing back down on release
        // would make a second, unintended consonant.
        const relax=ease((this.time-this.relaxAt)/(18*48));
        const rest=this.key>=76?.966:.978;
        const touch=this.stroke===1?1:mix(this.stroke,rest,relax);
        blade=Math.max(blade,mix(touch,.63,opening));
      }
    }
    // Forte, modulation and a raised pitch wheel can together ask
    // for more effort than FreeBreath's 2.5 kPa expiratory limit.
    u[0]=Math.min(2500,u[0]);
    this.head=Math.max(0,u[0]);
    if(!this.x.breathe(blade))throw Error('Invalid breath or lip contact');
  }

  prepare(frames){
    for(let i=0;i<frames;i++){
      const sub=this.time++%48;
      if(!sub){
        this.knot();
        if(this.down){
          // Slew expression on the same millisecond clock as the
          // tongue. Aim relative to the moving slot, then let the lip
          // mechanics resolve the motion. Never retune the resonator.
          const u=this.next;
          // Once the note speaks, support a wider dynamic range. Keep
          // jet travel time nearly constant by moving back as speed
          // increases. Spread and lower the jet a little on a forte.
          // All five commands are new each knot, before lip recoil.
          let weight=ease((this.age-this.lead-58)/123)*(this.level-1)*(this.level<1?1.68:1);
          // At piano the upper resonances need the same supported
          // attack after a tongue stop as after a finger change.
          if(this.key>=87){
            if(this.stroke)this.lifted=this.tongueHeld?this.time:this.strokeUntil;
            const since=(this.time-this.lifted)/48;
            const reset=ease((since+18)/18)*ease((145-since)/85);
            if(this.level<1)weight=mix(weight,1/this.level-1,reset);
            if(this.key===96){
              // Without a finger change this fingering can fall all
              // the way back to C5. Bring the jet forward as on entry.
              advanceJet(u,reset,.50);
            }
          }
          const scale=1+weight;
          u[0]*=scale*scale;
          u[1]=Math.min(.009874,u[1]*scale);
          u[2]*=scale;
          u[3]=Math.min(.0118488,u[3]*scale*(1+.38*weight));
          u[4]=u[4]*scale-.04*weight*u[2];
          this.air+=.09*(this.airGoal-this.air);
          this.bend+=.04*(this.bendGoal-this.bend);
          this.roll+=.04*(this.rollGoal-this.roll);
          if(this.airGoal===0&&this.air<.001)this.air=0;
          u[0]*=this.air**2;
          if(this.bend||this.roll){
            // Bend only once the mode has captured the jet. A sharper
            // gesture too early can overblow a low fingering. Narrow
            // the slot as speed increases, to conserve the air supply.
            const bend=this.bend*ease((this.age-this.lead-112)/95);
            const bass=this.key<70;
            const support=bend*(bass ? .019 : this.key<74 ? .056 : .09);
            u[1]=Math.min(.009874,u[1]*(1-(bass ? .043 : .065)*bend));
            u[0]*=(1+support)**2;
            u[2]*=1-support;
            u[3]*=1-.4*support;
            const body=ease((this.age-this.lead-30)/75);
            u[4]=Math.max(-.01*u[2],Math.min(.49*u[2],u[4]+.14*this.roll*body*u[2]));
          }
        }
        // The fingering is a command. A new note never resets the
        // tendon, fingertip, key or lip velocities in the Wasm player.
        const closeIndex=this.down&&this.risingG&&this.departing===74&&this.slur&&this.age<=7;
        const fingers=closeIndex?this.departing:this.key;
        this.next.set(this.positions[fingers-this.first].pads,5);
        if(closeIndex)this.next[7]=0;
        // E and F share the lower octave's fingering. Briefly release
        // the left index near the second mode's pressure node to bleed
        // off the first mode. The spring and finger solve the actual
        // opening. Start closing ten ms after the tongue lifts.
        if(this.down&&this.vent&&this.age<=this.lead+10)this.next[7]=1;
        this.moving=this.x.touch();
        this.breathe();
      }
      this.inspired[i]=this.lips[sub];
      for(let j=0;j<21;j++)this.input[i*21+j]=mix(this.prev[j],this.next[j],sub/48);
    }
  }

  sound(frames,observe){
    if(!this.x.render(frames,Number(observe)))throw Error('Invalid flute pressure');
  }

  render(frames,observe){
    this.prepare(frames);
    this.sound(frames,observe);
  }
}

// Both transports run exactly the same voice, including its free decay.
// A packet carries stereo, four room sends and an occasional exposure.
export const packetSize=951+9+50+16+3; // loads, ten levers, free breath, lateral travel
export class LiveVoice extends Flutist {
  constructor(module,card){
    super(module,card);
    this.sources=new Float32Array(this.x.memory.buffer,this.x.buffer(5),512);
    this.loads=new Float32Array(this.x.memory.buffer,this.x.buffer(7),9);
    this.posture=new Float32Array(this.x.memory.buffer,this.x.buffer(8),50);
    this.travel=new Float32Array(this.x.memory.buffer,this.x.buffer(15),3);
    this.controls=this.input.subarray(127*21);
    this.resting=true;
    this.remaining=0;
    this.block=0;
  }
  play({key,breath,vibrato,overlap,articulation,restrike,brush=0,bend=0,roll=0,air=1,releaseMs=44,tongue,strokeRate=0}){
    if(key&&!this.down)this.air=air;
    if(!key&&this.down&&this.releaseAt===Infinity)this.releaseMs=releaseMs;
    this.gesture(key,breath,vibrato,overlap,articulation,restrike,brush);
    if(key){
      this.strokeRate=strokeRate;
      this.strokeBrush=brush;
      // A press and release may arrive together. Give even a tap the
      // same travel time as a repeated note, on the solver clock.
      if(tongue&&!this.tongueHeld){
        this.articulate(tongue==='da'?1:0);
      }else if(!tongue&&this.tongueHeld){
        this.strokeUntil=Math.max(this.strokeUntil,this.time);
      }
      this.tongueHeld=!!tongue;
      this.bendGoal=bend;
      this.rollGoal=roll;
      this.airGoal=air;
      this.resting=false;
      this.remaining=128*94;
    }
  }
  fill(packet){
    this.prepare(128);
    if(!this.down){
      this.remaining-=128;
      this.resting=this.remaining<=0&&!this.refill&&this.oral[5]<.0001;
    }
    // An intake can outlast the nominal decay by hundreds of blocks.
    // Publish at the normal cadence through the intake, and always send
    // one last snapshot of the actual settling block before going idle.
    const block=this.block++;
    const inspect=this.resting||block%(this.moving?2:6)===0;
    this.sound(128,inspect);
    packet.set(this.audio);
    packet.set(this.sources,256);
    if(inspect){
      packet.set(this.controls,768);
      packet.set(this.probes,789);
      packet.set(this.loads,951);
      packet.set(this.posture,960);
      packet.set(this.oral,1010);
      packet.set(this.travel,1026);
      packet[949]=this.time;
    }else packet[949]=0;
    packet[950]=Number(this.resting);
  }
}
