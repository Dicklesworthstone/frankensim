"""Left-hand positions and prescribed reaches for the offline player.

Millisecond score times, SI geometry. Finger numbers 1–4 run from index to
little finger. Zero is an open string. No recording enters the search.
"""
from dataclasses import dataclass
from functools import lru_cache
from itertools import groupby, product

import numpy as np


@dataclass(frozen=True)
class Fingering:
    wire: int
    finger: int
    stop: float       # m from nut
    position: float   # palm centre on the same axis


# Author's playing posture. MCP centres are about 20 mm apart. Spread
# increases at the fingertips, especially between digits 1 and 2 in an
# extension. The final reach and reaction are solved from the actual bones.
OFFSETS = np.array([-.045, -.013, .017, .045])
EXTENSION = np.array([.021, .016, .016, .018])
CENTRES = np.arange(5, 41)*.010


def phrases(notes):
    """Indices of all sounding voices at each attack, low to high.

    Include a held voice when a new one comes in above it, including
    each change of the trill over the long B-flat in bar 81.
    """
    held = []
    for a, fresh in groupby(range(len(notes)), lambda i: notes[i][0]):
        held = [j for j in held if notes[j][1] > a] + list(fresh)
        yield a, tuple(sorted(held, key=lambda j: notes[j][3]))


def fingering(notes, strokes, wires, tuning):
    """Shortest path through reachable stops. Keep a sounding finger down.

    A bow contacting two strings must bear on neighbours. Two adjacent
    strings can share a flat finger in a fifth. The cost penalises string
    skips, particularly within one bow, and uses the time available to
    prepare a shift. All costs describe the player, never sound levels.
    """
    @lru_cache(None)
    def options(pitches, written):
        pose, cost, fingers, strings, stops = [], [], [], [], []
        for first in range(5-len(pitches)):
            ids = tuple(range(first, first+len(pitches)))
            steps = [note-tuning[i] for i,note in zip(ids,pitches)]
            if min(steps) < 0 or max(steps) > 15:
                continue
            distance = np.array([wires[i,0]*(1-2**(-step/12))
                                 for i,step in zip(ids,steps)])
            choices = [range(1,5) if s else [0] for s in steps]
            for digits in product(*choices):
                if len(digits)==2 and all(digits):
                    # Adjacent strings at a common stop share one pad.
                    same = steps[0] == steps[1]
                    if same != (digits[0] == digits[1]):
                        continue
                    if not same and (digits[1]-digits[0])*(steps[1]-steps[0]) <= 0:
                        continue
                stretch = np.zeros(len(CENTRES))
                for j, s in zip(digits, distance):
                    if j:
                        error = abs(s-CENTRES-OFFSETS[j-1])/EXTENSION[j-1]
                        stretch += np.where(error<=1, error**2, np.inf)
                for k in np.flatnonzero(np.isfinite(stretch)):
                    pose.append(CENTRES[k])
                    # Prefer the nut end. Playing well beyond the heel
                    # needs a change of thumb position.
                    cost.append(.24*stretch[k] + .16*sum(abs(i-j) for i,j in zip(ids,written))
                                + .16*(CENTRES[k]/.24)**3 + .36*(CENTRES[k]>.275))
                    fingers.append(digits)
                    strings.append(ids)
                    stops.append(distance)
        if not pose:
            raise ValueError(f"No finger position for {pitches} with tuning {tuning}")
        return tuple(map(np.asarray, (pose,cost,fingers,strings,stops)))

    changes = set(strokes)
    track = []
    for a, group in phrases(notes):
        row = options(tuple(notes[i][3] for i in group), tuple(notes[i][2] for i in group))
        centre, cost, digits, ids, distance = row
        if not track:
            parent = None
            total = cost.copy()
        else:
            prev, old, (c, _, f, w, d), _ = track[-1]
            elapsed = max(.001, (a-prev)*.001)
            shift = abs(centre[None,:]-c[:,None])
            roll = abs(w.mean(axis=1)[:,None]-ids.mean(axis=1)[None,:])
            step = .78*(shift>0) + 12*shift + (shift/(.19*elapsed))**2
            step += (.28 if a in changes else .68)*roll**2
            step[shift > min(.33,.95*elapsed)] = np.inf
            for ix,i in enumerate(old):
                if i in group:
                    jx = group.index(i)
                    step[(w[:,ix,None]!=ids[None,:,jx]) |
                         (f[:,ix,None]!=digits[None,:,jx]) | (shift>0)] = np.inf
                    continue
                for jx,j in enumerate(group):
                    moving = ((w[:,ix,None]!=ids[None,:,jx]) |
                              (d[:,ix,None]!=distance[None,:,jx]))
                    repeat = (digits[None,:,jx]==f[:,ix,None]) & (f[:,ix,None]!=0) & moving
                    step[repeat] += 1.4 + (.14/elapsed)**2
                    if elapsed < .16:
                        step[repeat] = np.inf
                    if notes[i][3]==notes[j][3] and notes[i][1]==a:
                        step[moving] += 1.4
            step += total[:,None]
            parent = step.argmin(axis=0)
            total = cost + step.min(axis=0)
            if not np.isfinite(total).any():
                raise ValueError(f"Unreachable change at {a} ms, {old} to {group}")
        track.append((a,group,row,parent))
    choice = total.argmin()
    result = [None]*len(notes)
    for _,group,(centre,_,digits,ids,distance),parent in reversed(track):
        for i, j in enumerate(group):
            stop = Fingering(int(ids[choice,i]), int(digits[choice,i]),
                             float(distance[choice,i]), float(centre[choice]))
            if result[j] is not None and result[j] != stop:
                raise ValueError("A sustained voice moved during a crossing")
            result[j] = stop
        if parent is not None:
            choice = parent[choice]
    return result
