"""First-order sound diffraction from thin rigid screens (SI).

Noise barriers, suspended ceiling reflectors and a machine guard above a
vibrating deck. Treat each straight portion as a finite edge of a Neumann
half-plane. No interaction between edges, corner correction, finite thickness
or return load. Source strength is rho * volume acceleration / (4 pi) in
free space. Unit strength gives direct pressure delta(t-r/c)/r.
"""
import numpy as np


def _branch(taps, step, start, stop, apex, c1, c2, offset):
    """Accumulate one monotone piece of the broken ray in 1/m.

    Svensson, Fred & Vanderkooy, JASA 106 (1999), eqs. 2-4, 9, 14-16
    https://user.faktiskt.io/svante/JASA106_2331_Svensson.pdf#page=4

    For length p and apex distance a let v=sqrt(p^2-a^2). At wedge
    index 1/2 the four directivity terms pair up. With C equal to
    2 sqrt(rs rr) cos((theta_s +/- theta_r)/2), each pair contributes
    -C dv / (2 pi (v^2+C^2) p). Integrate this and its first moment
    analytically. There is no sampling of the singular density at the
    shortest path. Linear interpolation deposits both moments exactly.
    """
    ix = np.flatnonzero(stop > start)
    if not len(ix):
        return
    first = np.floor(start[ix]/step).astype(int)
    width = int(np.ceil((stop[ix]/step-first).max()))
    j = first[:, None]+np.arange(width+1)
    p = np.clip(j*step, start[ix,None], stop[ix,None])
    a = apex[ix,None]
    v = np.sqrt(np.maximum(0., (p-a)*(p+a)))
    mass = np.zeros_like(v)
    moment = np.zeros_like(v)
    for c in (c1, c2):
        q = c[ix,None]
        r = np.sqrt(np.maximum(0., (a-q)*(a+q)))
        # At exact grazing take the symmetric limit (geometric edge
        # hits have half weight). A coincident image has a regular limit.
        w = -np.sign(q)/(2*np.pi)
        d = np.abs(q)
        ratio = v / np.where(d>0, p*d, 1.)
        alpha = np.arctan(r*ratio)
        mass += w * np.divide(alpha, r, out=ratio, where=r>0)
        moment += w * np.arctan2(v, d)
    m = np.diff(mass)
    upper = np.diff(moment)/step - j[:,:-1]*m
    # Padded columns beyond each interval all have zero mass. Reserve
    # one extra slot there so repeated advanced indices never alias a
    # genuine arrival from a shorter branch.
    index = np.minimum(j-offset, taps.shape[1]-1)
    taps[ix[:,None], index[:,:-1]] += m-upper
    taps[ix[:,None], index[:,1:]] += upper


def _edge(taps, step, a, b, normal, src, mic, offset):
    axis = b-a
    length = np.linalg.norm(axis)
    if length == 0 or abs(axis@normal) > 1e-10*length:
        raise ValueError("Expected a nonempty edge in the screen plane")
    axis /= length
    inward = np.cross(normal, axis)

    def cylinder(source):
        d = source-a
        h, x = d@(-normal), d@inward
        return d@axis, np.hypot(h,x), np.arctan2(h,x)%(2*np.pi)

    zs, rs, ts = cylinder(src)
    zr, rr, tr = cylinder(mic)
    if rr<=0 or np.any(rs<=0):
        raise ValueError('Source or receiver on edge axis')
    apex = np.hypot(rs+rr, zs-zr)
    root = 2*np.sqrt(rs*rr)

    def coefficient(angle):
        factor = np.cos(angle/2)
        return root*np.where(abs(factor) < 8*np.finfo(float).eps, 0., factor)

    c1, c2 = coefficient(ts+tr), coefficient(ts-tr)
    ends = np.hypot(zs,rs)+np.hypot(zr,rr), np.hypot(zs-length,rs)+np.hypot(zr-length,rr)
    z = (zs*rr+zr*rs)/(rs+rr)
    near, far = np.minimum(*ends), np.maximum(*ends)
    inside = (z>0)&(z<length)
    _branch(taps, step, np.where(inside,apex,near), far, apex, c1,c2,offset)
    _branch(taps, step, apex, np.where(inside,near,apex), apex, c1,c2,offset)


def diffracted(sources, receiver, path, normal, step):
    """Return delay offset and diffracted FIR rows in 1/m per source.

    All positions in m. Segments follow consecutive vertices. Repeat
    the first vertex to close a polygon. normal (unit vector) crossed
    into the edge points into the sheet. step is wave speed / sample
    rate in m. Add to the direct and specular geometric arrivals.
    """
    src, mic, vertices, n = (np.asarray(v, dtype=float)
                             for v in (sources, receiver, path, normal))
    if (src.ndim != 2 or not len(src) or src.shape[1] != 3
            or vertices.ndim != 2 or len(vertices) < 2 or vertices.shape[1] != 3
            or mic.shape != (3,) or n.shape != (3,) or abs(n@n-1.) > 1.e-10
            or not all(np.isfinite(v).all() for v in (src, mic, vertices, n, step))
            or step <= 0):
        raise ValueError("Invalid edge geometry or propagation step")
    start = int(np.floor(np.linalg.norm(src-mic, axis=1).min()/step))
    # Broken distance is convex on each segment. Its maximum is at
    # an endpoint. The same bound applies when interchanging the ports.
    last = max(np.linalg.norm(src-v, axis=1).max()+np.linalg.norm(v-mic)
               for v in vertices)
    size = int(np.ceil(last/step)) + 1 - start
    taps = np.zeros((len(src), size+1))
    for a, b in zip(vertices[:-1], vertices[1:], strict=True):
        _edge(taps, step, a, b, n, src, mic, start)
    return start, taps[:, :size]
