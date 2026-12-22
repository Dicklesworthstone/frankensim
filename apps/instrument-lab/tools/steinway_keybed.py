"""Offline description of the action frame and concert keybed.

Troy University's Steinway Model D specification gives a 44.5 mm
quarter-sawn spruce bed. See "Keybed" at
https://www.troy.edu/student-life-resources/arts-culture/davis-theatre/technical-details/steinway-sons-concert-grand-model-d.html
Treat the mortised planks as a continuous plate with grain along the
keyboard. Estimate the framed edges and rail sections from the case
drawing. No slippage, crown prestress or feedback to the keys. The
receiver sees only the exposed underside and its room paths.
"""
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
from baffled_radiation import BaffledSurface
from modal_response import MotionSampler
from orthotropic_panel import Collar, Rail, Sheet, reduce_panel
from radiating_surface import radiation_loss
from steinway_fingering import BLACK, key_x
from steinway_trace import HZ, LIMB

CENTRE = np.array([.675, .364-.580, -.168-.118])
WIDTH, DEPTH = 1.531, .682  # steinwayCabinet, metres
TRIPLES = 6  # per action sample, at 12 kHz in concert_action --loads


class Underside(BaffledSurface):
    def ray(self, p, reflected, **kwargs):
        if self.side(p) < 0:
            return super().ray(p, reflected, **kwargs)
        return None


def _wood(rho, e, r, shear, nu, along, across, torsion):
    # Loss stiffness (equivalently viscosity at 1 rad/s). Convert to
    # viscous rates at each mode's own frequency below.
    d = 1-nu*nu*r/e
    return Sheet(rho, e, r, nu, shear, (along*e/d, across*r/d, nu*across*r/d, torsion*shear))


@dataclass(frozen=True)
class Keybed:
    surface: Underside
    modes: np.ndarray
    ports: np.ndarray

    @classmethod
    def prepare(cls, rho, speed):
        # Sitka estimates from FPL GTR-282 and the same loss shares as
        # the board. Estimate the hardwood frame as maple throughout.
        spruce = _wood(448, 11.8807e9, .926695e9, .76037e9, .372, .01424, .0194, .0153)
        maple = _wood(648, 10.18e9, 1.132e9, .73e9, .35, .014, .014, .0153)
        a, b = 40, 22
        x, y = np.mgrid[:a+1, :b+1].reshape(2, -1)
        p = np.column_stack(((x/a-.5)*WIDTH, (y/b-.5)*DEPTH, np.zeros_like(x)))
        i = np.flatnonzero((x<a) & (y<b))
        j = i+b+1
        faces = np.stack([np.column_stack(t) for t in ((i,j,j+1), (i,j+1,i+1))]).reshape(-1,3)
        thickness = p[[0,b,-b-1,-1]].copy()
        thickness[:,2] = .0445
        edge = Collar(maple, .043, 648, .016, .017, lambda x: np.full_like(x, .117),
                      lambda xy: (np.abs(xy[:,0]) > WIDTH/2-1e-5) | (xy[:,1] > DEPTH/2-1e-5))
        keys = np.arange(21, 109)
        centres = .001*np.array([key_x(k) for k in keys])
        bars, payload = [], []
        # Front, balance, action. Approximate the stationary key payload
        # by a uniform .49 m stick with I = .0017 kg m² about the centre.
        for at, w, h, mass in ((.052,.043,.023,0.), (.246,.049,.028,.0017*12/.49**2),
                                (.506,.063,.040,.011)):
            d = at-.364
            nodes = np.array([[-.611,d,0],[.611,d,0],[.611,d,h],[-.611,d,h]])
            bars.append(Rail(str(at), maple, nodes, np.array([[0,1,2],[0,2,3]]), w, 1, 4, False))
            if mass:
                payload.extend((x,d,mass) for x in centres)
        # Match the front, pivot and rear stations of the action description.
        xy = [(x, at-.364) for k,x in zip(keys,centres,strict=True)
              for at in (.064 if k%12 in BLACK else .022, .246, .426)]
        panel = reduce_panel(p, faces, thickness, spruce, edge, bars, centre=[0,0],
                             radii=[WIDTH/2, DEPTH/2], degree=14, membrane=8, retained=70,
                             port_xy=np.array(xy), lever_y=0, payload=payload)
        n = np.count_nonzero(panel.squared < (2*np.pi*2600)**2)
        w = np.sqrt(panel.squared[:n])
        shape = panel.shapes[:,:n]
        loss = np.diag(panel.damping)[:n]/w
        # Both faces load the bed. The keys and action obscure the top.
        gas = SimpleNamespace(speed=speed, density=rho)
        drag = loss + 2*radiation_loss(w, p, shape*panel.weights[:,None], rays=320, fluid=gas)
        table = np.column_stack((p+CENTRE, panel.weights, shape))
        return cls(Underside(table, rho, speed, HZ, centre=CENTRE),
                   np.column_stack((w,drag,np.eye(n))), panel.ports[:len(xy),:n].reshape(88,3,n))

    def solve(self, action, frames, out):
        """Generalized velocities for the shared room receiver, in bounded blocks."""
        raw = np.memmap(action.path/"loads.f32", dtype="<f4", mode="r").reshape(-1, TRIPLES, 3)
        if len(raw) != action.offset[len(action.notes)]:
            raise ValueError("rail loads and key motion have different clocks")
        strokes = []
        for i, key, start, stop in action.key_spans():
            if start < frames:
                loads = raw[action.offset[i]:action.offset[i+1]].reshape(-1,3)
                # In the stationary-pivot reduction the signed rail loads
                # must sum to the finger force at every common sample.
                total = loads[::TRIPLES].astype(float).sum(axis=1)
                if not np.allclose(total, action[i][:,4], atol=1e-4, rtol=1e-6):
                    raise ValueError(f"stroke {i} does not match its rail loads")
                strokes.append((start,stop,loads,self.ports[key-21]))
        with out.open("xb") as dst:
            solver = MotionSampler(self.modes, HZ)
            for lo in range(0, frames, HZ):
                hi = min(lo+HZ, frames)
                force = np.zeros((hi-lo, len(self.modes)), np.float32)
                for start, stop, loads, ports in strokes:
                    a,b = max(lo,start), min(hi,stop)
                    if a < b:
                        t = np.arange(a-start, b-start)
                        samples = np.arange(len(loads))*(LIMB//TRIPLES)
                        # Positive action load is downward. The plate's normal is up.
                        force[a-lo:b-lo] -= np.column_stack([np.interp(t,samples,f) for f in loads.T]) @ ports
                _, velocity, _, _ = solver.sample(force, 1)
                velocity.astype("<f4").tofile(dst)
        return np.memmap(out, dtype="<f4", mode="r", shape=(frames,len(self.modes)))
