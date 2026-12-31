// The live trumpet's Worker. Keys arrive with the time at which they went down, the live player turns
// them into orders for a body, and FrankenSim's engine (crates/fs-valve-column-live) solves what the
// lips and the tube make of them, 128 frames at a time. What leaves the bell goes straight to the sink.
//
// The engine's own frames are the clock. A key takes effect a fixed time after it was pressed, the
// length of the queue, whatever block is being solved: two keys 11 ms apart are heard 11 ms apart.
import {RingWriter} from '../live/ring'
import {LivePlayer, BLOCK, DRIVES, FULL_SCALE_PA, LIMBS, PAST, PICTURE, PROBES, RATE, SNAP, STILL, type Ask} from './livePlayer'

type Engine = {
  memory: WebAssembly.Memory
  text(length: number): number; build(linear: number): number
  rows(count: number): number; run(orders: number): number; frames(): number
  watch(count: number, every: number): number; seen(): number
  body(): number; drive(): number; places(): number; reset(): void
}
export type Gesture =
  | {press: Ask} | {release: true} | {strength: number} | {bend: number} | {vibrato: number} | {open: number} | {air: number}
/** `linear`: air in which every pressure travels at one speed. */
type Start = {module: WebAssembly.Module, card: string, linear: boolean, sink: MessagePort | SharedArrayBuffer}
export type ToWind =
  | {start: Start}
  /** Places in the tube to look at, by the engine's numbers, and how many ways its wall moves. */
  | {watch: {nodes: Uint32Array, walls: number}}
  /** `time` is the audio context's, in seconds. */
  | {gesture: Gesture, time: number}
  | {silence: true}
export type FromWind =
  /** First node and the one after the last, of every duct and chamber as the engine built them. */
  | {ready: {places: Float64Array, solve_ms: number}}
  | {seen: Seen}
  /** The engine frame at which the player is told of a note, or of no more note. */
  | {played: {note?: number, frame: number}}
  /** Engine frame that sounds at `time`, and how the solve keeps up: part of real time it needs, and the queue. */
  | {clock: {frame: number, time: number, load: number, slowest_ms: number, queue_ms: number, gaps: number}}
  | {asleep: true}
  | {failed: string}

/** One picture, from engine frame `frame` on. `air` holds the watched places in Pa and then the wall in nm, every `SNAP` frames. */
export type Seen = {frame: number, probes: Float32Array, air: Int16Array, body: Float32Array, drive: Float32Array}

// 19 ms, because a Worker of Firefox is now and then held up for 10. A browser that has no use for them gives them back after a phrase.
const FIRST = 7 * BLOCK, MOST = 32 * BLOCK
const worker = self as unknown as {postMessage(data: FromWind, transfer?: Transferable[]): void}

// Where the sound goes: into memory shared with the sound thread, or to it by messages where a page may not share memory.
let engine: Engine | undefined, ring: RingWriter | undefined, sink: MessagePort | undefined, nodes = 0, walls = 0
let player = new LivePlayer()
let queue = FIRST           // frames kept ready: one more block after every gap, fewer again when a phrase left some over
let spare = MOST            // fewest frames that were still waiting in shared memory in this epoch
let sent = 0                // frames given to the sink in this epoch
let before = 0              // engine frames of earlier epochs
let busy = 0, resting = false   // the last engine frame at which the player did something, and whether that is a second ago
let received = 0            // the sink's count when this epoch began
let epoch = 0, awake = false, gaps = 0, full = 0
let playing: {frame: number, at: number} | undefined   // engine frame `frame` leaves the sink at context frame `at`
let last: [number, number] = [0, 0]
let picture: {probes: Float32Array, air: Int16Array}[] = []
const spent: number[] = []

type View<T> = new (buffer: ArrayBuffer, at: number, length: number) => T
/** The engine's own numbers from address `at` on. Asking for an address can make the engine's memory grow, which empties every view
 *  taken before: so the address is an argument here, and the memory is looked up last. */
const held = <T,>(Kind: View<T>, x: Engine, at: number, length: number) => new Kind(x.memory.buffer, at, length)

const failed = (e: unknown) => { engine = undefined; awake = false; worker.postMessage({failed: e instanceof Error ? e.message : String(e)}) }

function solve(x: Engine, frames: number) {
  const rows = player.rows(frames), at = x.rows(rows.length)
  held(Float64Array, x, at, rows.length).set(rows)
  if (x.run(1) !== frames) throw Error('The engine refused an order.')
  return held(Float32Array, x, x.frames(), frames * PROBES)
}

function block(x: Engine) {
  const from = performance.now(), first = player.now, out = solve(x, BLOCK).slice()
  spent.push(performance.now() - from)
  if (spent.length > 750) spent.shift()
  // Sound far from the bell follows the rate at which its flow changes.
  const sound = new Float32Array(BLOCK), scale = .5 * RATE * 1e-6 / FULL_SCALE_PA
  let [a, b] = last
  for (let i = 0; i < BLOCK; i++) { const q = out[i * PROBES]!; sound[i] = scale * (q - a); a = b; b = q }
  last = [a, b]
  const wide = nodes + walls, air = new Int16Array(BLOCK / SNAP * wide), noted = held(Float32Array, x, x.seen(), air.length)
  for (let i = 0; i < air.length; i++) air[i] = Math.max(-32767, Math.min(32767, Math.round(i % wide < nodes ? noted[i]! : 1000 * noted[i]!)))
  picture.push({probes: out, air})
  if (awake) {
    if (ring) ring.write(sound)
    else sink!.postMessage({type: 'audio', channels: [sound]}, [sound.buffer])
    sent += BLOCK
  }
  if (picture.length * BLOCK < PICTURE) return
  const probes = new Float32Array(PICTURE * PROBES), whole = new Int16Array(PICTURE / SNAP * wide)
  picture.forEach((p, i) => { probes.set(p.probes, i * p.probes.length); whole.set(p.air, i * p.air.length) })
  picture = []
  const body = held(Float32Array, x, x.body(), LIMBS).slice(), drive = held(Float32Array, x, x.drive(), DRIVES).slice()
  const lungs = body[0]! + body[1]!
  full = Math.max(full, lungs)
  player.filled(full ? lungs / full : 1)
  worker.postMessage({seen: {frame: first + BLOCK - PICTURE, probes, air: whole, body, drive}}, [probes.buffer, whole.buffer, body.buffer, drive.buffer])
}

/** Solve until the queue is full. `waiting` is what the sink still holds or has not been told of. */
function fill(waiting: number) {
  if (!engine || !awake) return
  try {
    for (; waiting < queue; waiting += BLOCK) block(engine)
  } catch (e) { failed(e) }
}

/** Begin again with a key pressed at `time`. Until the sink says where it is, the first frame is taken to sound after a full queue. */
function wake(time: number) {
  if (!engine || awake) return
  awake = true; epoch++; gaps = 0; spare = MOST
  before = busy = player.now; resting = false; sent = 0
  playing = {frame: before, at: Math.round(time * RATE) + queue + 2 * BLOCK}
  // The key itself is still on its way when its strength wakes the engine: the first turn comes after it.
  if (ring) { ring.hold(); setTimeout(turn) }
  else sink!.postMessage({type: 'flush', epoch, primeFrames: queue})
  tellTime(playing)
}

function tellTime({frame, at}: {frame: number, at: number}) {
  const s = [...spent].sort((a, b) => a - b), mean = s.reduce((q, v) => q + v, 0) / Math.max(s.length, 1)
  worker.postMessage({clock: {frame, time: at / RATE, load: mean / (1000 * BLOCK / RATE),
    slowest_ms: s[Math.floor(.99 * (s.length - 1))] ?? 0, queue_ms: queue * 1000 / RATE, gaps}})
}

type Level = {type: string, epoch: number, queuedFrames: number, receivedFrames: number, playedFrames: number, underruns: number, currentFrame: number}
function level(l: Level) {
  if (l.type !== 'level' || !awake || l.epoch !== epoch) return
  if (!sent) received = l.receivedFrames
  heard(l.queuedFrames + sent - (l.receivedFrames - received), l.playedFrames, l.currentFrame + BLOCK, l.underruns)
}

function turn() {
  if (!ring || !awake) return
  try {
    const {waiting, played, at, late} = ring.look()
    if (played) spare = Math.min(spare, waiting)
    heard(waiting, played, at, late)
    // A block's wake-up may itself be late, so 4 ms are the longest rest.
    if (awake) { ring.play(); void ring.next(4).then(turn) } else ring.drain()
  } catch (e) { failed(e) }
}

/** How the sound gets on: frames not played yet, frames played in this epoch, the context's frame after them, blocks that came too late. */
function heard(waiting: number, played: number, at: number, late: number) {
  if (played) playing = {frame: before + played, at}
  if (late > gaps) { gaps = late; queue = Math.min(MOST, queue + BLOCK) }
  fill(waiting)
  if (playing && player.now % (32 * BLOCK) < BLOCK) tellTime(playing)
  // Nothing has sounded for as long as the slow curves show, and nothing is planned: let the processor rest until the next key. Its first
  // picture then follows the last one, and what the curves show before it is a rest that was as long as they say.
  if (!player.idle) { busy = player.now; resting = false }
  else if (!resting && player.now - busy > RATE) {
    resting = true
    // Give up half of what the phrase never needed beyond two blocks. Reports by message come too late to tell.
    if (ring && spare < MOST) queue -= BLOCK * Math.max(0, Math.floor(spare / (2 * BLOCK)) - 1)
    spare = MOST
  } else if (player.now - busy > PAST * RATE && Math.abs(last[0] - last[1]) < 1e-3) {
    awake = false
    worker.postMessage({asleep: true})
  }
}

/** The engine frame at which a key pressed at `time` takes effect. */
function frameOf(time: number) {
  if (!playing) return player.now
  return playing.frame + Math.round(time * RATE) - playing.at + queue + 2 * BLOCK
}

function start({module, card, linear, sink: to}: Start) {
  const x = new WebAssembly.Instance(module, {}).exports as unknown as Engine
  const text = new TextEncoder().encode(card)
  held(Uint8Array, x, x.text(text.length), text.length).set(text)
  const wrong = x.build(linear ? 1 : 0)
  if (wrong) throw Error(new TextDecoder().decode(held(Uint8Array, x, x.text(wrong), wrong)))
  // A body at rest for a fifth of a second: the fingers settle on the buttons, the solver's code gets compiled.
  player = new LivePlayer()
  const from = performance.now()
  for (let i = 0; i < 75; i++) solve(x, BLOCK)
  const solve_ms = (performance.now() - from) / 75
  const head = held(Float64Array, x, x.places(), 1)[0]!
  const places = held(Float64Array, x, x.places(), 1 + 2 * head).slice(1)
  engine = x; awake = false; queue = FIRST; spent.length = 0; last = [0, 0]; full = 0; nodes = walls = 0
  if (to instanceof MessagePort) {
    sink = to
    to.onmessage = ({data}: MessageEvent<Level>) => { try { level(data) } catch (e) { failed(e) } }
  } else ring = new RingWriter(to)
  worker.postMessage({ready: {places, solve_ms}})
}

function watch(x: Engine, wanted: {nodes: Uint32Array, walls: number}) {
  nodes = wanted.nodes.length; walls = wanted.walls; picture = []
  held(Uint32Array, x, x.watch(nodes, SNAP), nodes).set(wanted.nodes)
  // Every view shows the player at rest until the first key.
  if (!awake) for (let i = 0; i < STILL; i += BLOCK) block(x)
}

self.onmessage = ({data}: MessageEvent<ToWind>) => {
  try {
    if ('start' in data) start(data.start)
    else if (!engine) return
    else if ('watch' in data) watch(engine, data.watch)
    else if ('silence' in data) player.tell({at: player.now, release: true})
    else {
      wake(data.time)
      const {gesture} = data, at = frameOf(data.time)
      player.tell({at, ...gesture})
      if ('press' in gesture) worker.postMessage({played: {note: gesture.press.note, frame: at}})
      else if ('release' in gesture) worker.postMessage({played: {frame: at}})
    }
  } catch (e) { failed(e) }
}
