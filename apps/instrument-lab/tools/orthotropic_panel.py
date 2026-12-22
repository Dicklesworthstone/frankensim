"""Offline Ritz reduction of a bonded, shallow orthotropic panel in SI units.

The same description covers a stiffened hatch, a ribbed heat shield or a
cambered sandwich skin. The return ports use transverse displacement and
the rotation at a caller-specified offset. In-plane inertia, shear lag and
delamination are outside the kinematic model.
"""
from dataclasses import dataclass
from typing import Callable, NamedTuple

import numpy as np
from numpy.polynomial.legendre import legvander, legder
from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator
from scipy.linalg import eigh

from elastic_attachment import rectangular_torsion


@dataclass(frozen=True)
class Sheet:
    density: float
    longitudinal: float
    transverse: float
    poisson: float
    shear: float
    viscosity: tuple[float, float, float, float] | None = None  # 11,22,12,66 in Pa s

    def __post_init__(self):
        rho, e, f, nu, g = self.elastic()
        if (not np.all(np.isfinite([rho,e,f,nu,g])) or min(rho,e,f,g) <= 0
                or not e > nu*nu*f):
            raise ValueError("Indefinite orthotropic sheet")
        if self.viscosity is not None:
            a,b,c,d = self.viscosity
            if not np.all(np.isfinite(self.viscosity)) or min(a,b,d) < 0 or a*b < c*c:
                raise ValueError("Dissipation form is not positive semidefinite")

    @classmethod
    def zener(cls, card, poisson, frequency, reference):
        """Freeze the two-exponent modulus at frequency (Hz). Store
        loss stiffness divided by the panel reference frequency (rad/s)
        for constant structural loss. See fs-material/visco/modified_zener.
        """
        e0, scale, a, b, tau = (card[k] for k in ('e0','einf','alpha','beta','tau'))
        if not (np.isfinite([scale,tau,frequency,reference]).all()
                and 0 < e0 < scale and 0 < b <= a <= 1 and tau > 0
                and -1 < poisson < .5 and frequency > 0 and reference > 0):
            raise ValueError("Invalid fractional coating")
        z = 2j*np.pi*frequency*tau
        modulus = e0+(scale-e0)*z**a/(1+z**b)
        shear = modulus.real/(2*(1+poisson))
        q = modulus.imag/((1-poisson**2)*reference)
        return cls(card['density'],modulus.real,modulus.real,poisson,shear,
                   (q,q,poisson*q,(1-poisson)*q/2))

    def elastic(self):
        return self.density, self.longitudinal, self.transverse, self.poisson, self.shear


@dataclass(frozen=True)
class SheetPatch:
    """Bonded doubler with its own area quadrature in panel axes.

    Suitable for an inspection opening, a flanged tank vent or a
    reinforcement around a load port. Points must lie over the parent
    sheet. The patch follows its curvature with no interfacial slip.
    """
    sheet: Sheet
    xy: np.ndarray      # m
    area: np.ndarray    # m² per point
    thickness: float    # m
    sign: int           # outer +1, inner -1

    def __post_init__(self):
        if (self.sign not in (-1,1) or not np.isfinite(self.thickness)
                or self.thickness<=0 or self.xy.shape!=(self.area.size,2)
                or self.area.ndim!=1 or not self.area.size
                or not np.isfinite(self.xy).all() or not np.isfinite(self.area).all()
                or np.any(self.area<=0)):
            raise ValueError("Invalid bonded patch")

    @classmethod
    def annulus(cls,sheet,centre,inner,outer,thickness,sign,*,radial,segments):
        if (not np.isfinite([inner,outer]).all() or not 0<=inner<outer
                or np.shape(centre)!=(2,) or radial<1 or segments<3):
            raise ValueError("Invalid annulus")
        u,w=np.polynomial.legendre.leggauss(radial)
        half=(outer-inner)/2
        r=u*half+(inner+outer)/2
        angle=np.arange(segments)*2*np.pi/segments
        axes=np.stack([np.cos(angle),np.sin(angle)],axis=1)
        xy=(centre+r[:,None,None]*axes).reshape(-1,2)
        area=np.repeat(r*w*half*2*np.pi/segments,segments)
        return cls(sheet,xy,area,thickness,sign)


@dataclass(frozen=True)
class Collar:
    wall: Sheet
    gauge: float
    lining_density: float
    width: float
    depth: float
    free_span: Callable  # x-axis positions -> flexible wall length to the fixed hoop
    supported: Callable  # ordered outer boundary vertices -> Boolean mask


@dataclass(frozen=True)
class Rail:
    label: str
    sheet: Sheet
    points: np.ndarray
    faces: np.ndarray
    width: float
    sign: int           # outward +1 or inward -1, measured from the midsurface
    across: int         # integration points across the bond
    broad: bool         # include transverse stiffness
    profile: Callable | None = None  # span and width -> x, weights, areas, moments
    intervals: int = 64
    torsion_series: bool = True


class Reduction(NamedTuple):
    xyz: np.ndarray
    faces: np.ndarray
    weights: np.ndarray
    shapes: np.ndarray
    damping: np.ndarray
    squared: np.ndarray
    ports: np.ndarray
    members: list


def section_integral(sections, step):
    """Integrate successive constant sections without straddling discontinuities."""
    rows = []
    start = 0.
    for span, area, inertia in sections:
        if not min(span, area, inertia, step) > 0:
            raise ValueError("Invalid section or quadrature spacing")
        u,w = np.polynomial.legendre.leggauss(max(4, int(np.ceil(span/step))))
        rows.extend((start+(1+a)*span/2,b*span/2,area,inertia) for a,b in zip(u,w))
        start += span
    return np.array(rows).T


def legendre_patch(xy, degree, centre, radii):
    # Orthogonal polynomials over the bounding rectangle. Trim the unused
    # exterior by integrating over plan triangles only, including the hole.
    a,b=np.triu_indices(degree+1)
    b=degree-b
    def basis(x,scale,index):
        poly=legvander(x,degree)
        return [(poly[:,:degree+1-i]@legder(np.eye(degree+1),m=i,scl=1/scale))[:,index] for i in range(3)]
    if min(radii) <= 0 or degree < 2:
        raise ValueError("A bending basis needs nonzero spans and degree >= 2")
    X=basis((xy[:,0]-centre[0])/radii[0],radii[0],a)
    Y=basis((xy[:,1]-centre[1])/radii[1],radii[1],b)
    return [X[i]*Y[j] for i,j in [(0,0),(2,0),(0,2),(1,1),(1,0),(0,1)]]

def gram(x,w,y=None):
    return x.T@(w[:,None]*(x if y is None else y))


def reduce_panel(xyz, faces, samples, sheet, collar, rails, *,
                 centre, radii, degree, membrane, retained,
                 port_xy, lever_y, curvature_y=0., slope_x=None, payload=None, film=None,
                 height_x=None, patches=()):
    """Eliminate membrane coordinates at zero in-plane acceleration.

    samples contains (x, y, thickness) in metres. The local section is
    interpolated in the sample hull and continued by the nearest point.
    curvature_y is the coefficient of y² relative to the supplied mesh.
    film is an optional (Sheet, thickness in m) bonded to the outside,
    as on painted cladding, an enamelled lid or a laminated hatch.
    A zero thickness at a node leaves that patch bare.
    Patches integrate local layers on either face without snapping
    their edges to the panel nodes. Each bonds directly to the sheet.
    Optional payload rows (x, y, kg) follow the local transverse motion
    without stiffening the skin. Examples include rivet heads, a sensor
    on a hatch or a loose insert held against a cover under preload.
    """
    if retained < 1 or not np.all(samples[:,2] > 0):
        raise ValueError("Invalid retained dimension or thickness")
    def functions(points, order):
        return legendre_patch(points, order, centre, radii)
    interp=LinearNDInterpolator(samples[:,:2],samples[:,2])
    nearest=NearestNDInterpolator(samples[:,:2],samples[:,2])
    def gauge(points):
        z=interp(points[:,:2])
        far=np.isnan(z)
        z[far]=nearest(points[far,:2])
        return z
    thickness=gauge(xyz)
    # Lump quadrature weights on the actual printed outline.
    a,b,c=xyz[faces].transpose(1,0,2)
    area=np.linalg.norm(np.cross(b-a,c-a),axis=1)/2
    weights=np.bincount(faces.ravel(),weights=np.repeat(area/3,3))
    # Remove the area mean of the added camber to conserve volume.
    arch=curvature_y
    if arch:
        xyz=xyz.copy()
        y2=xyz[:,1]**2
        xyz[:,2]+=arch*(y2-np.average(y2,weights=weights))
    phi,xx,yy,xy,dx,dy=functions(xyz,degree)
    rho,E,F,nu,G=sheet.elastic()
    den=1-nu**2*F/E
    mass=gram(phi,weights*thickness*rho)
    if payload is not None:
        load=np.asarray(payload,dtype=float)
        if (load.ndim!=2 or load.shape[1]!=3 or not np.isfinite(load).all()
                or np.any(load[:,2]<=0)):
            raise ValueError("Expected finite (x, y, kg) with positive mass")
        # Project the inertia before solving the eigenproblem. These
        # attachments contribute neither panel area nor displaced air.
        mass+=gram(functions(load[:,:2],degree)[0],load[:,2])
    def bending(ex,ey,coupling,shear,moment=weights*thickness**3/12,curves=(xx,yy,xy)):
        xx,yy,xy=curves
        cross=gram(xx,moment,yy)
        return ex*gram(xx,moment)+ey*gram(yy,moment)+coupling*(cross+cross.T)+4*shear*gram(xy,moment)
    stiff=bending(E/den,F/den,nu*F/den,G)
    visc=stiff*0 if sheet.viscosity is None else bending(*sheet.viscosity)
    # The plate and every eccentric stiffener share ONE membrane.
    # Small-slope strains with a positive outward normal.
    def strains(points,wx,wy):
        ux,uy=functions(points,membrane)[4:]
        zero=np.zeros_like(ux)
        sx=0. if slope_x is None else slope_x(points[:,0,None])
        sy=-2*arch*points[:,1,None]
        return (np.hstack([ux,zero,sx*wx]),
                np.hstack([zero,uy,sy*wy]),
                np.hstack([uy,ux,sx*wy+sy*wx]))
    ex,ey,exy=strains(xyz,dx,dy)
    def stretch(q11,q22,q12,q66,volume=weights*thickness,axes=(ex,ey,exy)):
        ex,ey,exy=axes
        cross=gram(ex,volume,ey)
        return (q11*gram(ex,volume)+q22*gram(ey,volume)
                +q12*(cross+cross.T)+q66*gram(exy,volume))
    elastic_sheet=stretch(E/den,F/den,nu*F/den,G)
    cut=elastic_sheet.shape[0]-phi.shape[1]
    viscous_sheet=np.zeros_like(elastic_sheet) if sheet.viscosity is None else stretch(*sheet.viscosity)
    def laminate(coat,h,offset,area,shape,layer,curves):
        # Integrate strain about the layer's centroid *before*
        # eliminating membrane motion. Its centroidal moment is
        # additional to the parallel-axis term in the extension.
        nonlocal mass
        density,young,transverse,poisson,shear=coat.elastic()
        mass+=gram(shape,area*h*density)
        xx,yy,xy=curves
        for strain,curve in zip(layer,(xx,yy,2*xy)):
            strain[:,cut:]-=offset[:,None]*curve
        def bond(form, tensor):
            form+=stretch(*tensor,volume=area*h,axes=layer)
            form[cut:,cut:]+=bending(*tensor,moment=area*h**3/12,curves=curves)
        den=1-poisson**2*transverse/young
        bond(elastic_sheet,(young/den,transverse/den,poisson*transverse/den,shear))
        if coat.viscosity is not None:
            bond(viscous_sheet,coat.viscosity)
    if film is not None:
        coat,height=film
        h=np.broadcast_to(height,thickness.shape)
        if not np.isfinite(h).all() or np.any(h<0):
            raise ValueError("Invalid film thickness")
        laminate(coat,h,(thickness+h)*.5,weights,phi,
                 [field.copy() for field in (ex,ey,exy)],(xx,yy,xy))
    for patch in patches:
        points,h=patch.xy,patch.thickness
        shape,dxx,dyy,dxy,wx,wy=functions(points,degree)
        offset=(gauge(points)+h)*(.5*patch.sign)
        laminate(patch.sheet,h,offset,patch.area,shape,
                 strains(points,wx,wy),(dxx,dyy,dxy))
    # The flexible side wall ends at a fixed hoop.
    edges=np.sort(np.concatenate([faces[:,[i,(i+1)%3]] for i in range(3)]),axis=1)
    e,n=np.unique(edges,axis=0,return_counts=True)
    outside=e[(n==1)&collar.supported(xyz[e[:,0],:2])]
    u,v=outside.T
    tangent=xyz[v,:2]-xyz[u,:2]
    ds=np.linalg.norm(tangent,axis=1)
    normal=tangent[:,::-1]*[1,-1]/ds[:,None]
    rib,rh=collar.wall,collar.gauge
    rr,along,er,*_=rib.elastic()
    rot=normal[:,0,None]*(dx[u]+dx[v])/2+normal[:,1,None]*(dy[u]+dy[v])/2
    boundary=(phi[u]+phi[v])/2
    width,depth=collar.width,collar.depth
    x=.5*(xyz[u,0]+xyz[v,0])
    free=collar.free_span(x)
    if not (len(free) and np.all(free>0) and np.all(ds>0) and rh>0):
        raise ValueError("Degenerate side wall or unsupported rim")
    axial=gram(boundary,er*rh*ds/free)
    stiff+=axial
    # The lining moves as a rigid corner. Continue its radial shift and
    # rotation to zero at the mid-height hoop with cubic Hermite shapes.
    # For end values r, theta the integral of curvature squared is
    # (theta^2 + 12 (r/L + theta/2)^2) / L.
    rim=functions((xyz[u]+xyz[v])/2,membrane)[0]
    shift=np.hstack([normal[:,0,None]*rim,normal[:,1,None]*rim,depth*rot])
    slope=np.pad(rot,((0,0),(2*rim.shape[1],0)))
    flex=er*rh**3*ds/(12*free)
    radial=gram(slope,flex)+gram(shift/free[:,None]+.5*slope,12*flex)
    # The same rotation stretches the grain along the curved side.
    # Below the collar integrate (H00*(strain+d*bend)+L*H10*bend)^2.
    tx,ty=(tangent/ds[:,None]).T
    def along_edge(xx,yy,shear):
        return sum((e[u]+e[v])*(.5*f[:,None]) for e,f in
                   [(xx,tx**2),(yy,ty**2),(shear,tx*ty)])
    strain=along_edge(ex,ey,exy)
    curve=np.pad(along_edge(xx,yy,2*xy),((0,0),(2*rim.shape[1],0)))
    a0=depth+13*free/35
    a1=depth**2/2+13*free*depth/35+11*free**2/210
    a2=depth**3/3+13*free*depth**2/35+11*free**2*depth/105+free**3/105
    hoop=gram(strain+(a1/a0)[:,None]*curve,along*rh*ds*a0)
    hoop+=gram(curve,along*rh*ds*(a2-a1*a1/a0))
    elastic_sheet+=radial+hoop
    lining=collar.lining_density
    mass+=gram(boundary,(rr*rh*(free/3+depth)+lining*width*depth)*ds)
    if rib.viscosity is not None:
        visc+=axial*rib.viscosity[1]/er
        viscous_sheet+=radial*rib.viscosity[1]/er
        viscous_sheet+=hoop*rib.viscosity[0]/along
    bars=[]
    for rail in rails:
        name,width,pts,tri=rail.label,rail.width,rail.points,rail.faces
        if width<=0 or rail.sign not in (-1,1) or rail.intervals<1 or rail.across<1:
            raise ValueError(f"Invalid member {name}")
        # Separate the beam axis and through-height coordinate even on
        # the curved back.
        _,_,vt=np.linalg.svd(pts[:,:2]-pts[:,:2].mean(0),full_matrices=False)
        axis=vt[0]
        p=pts[:,:2]@axis
        ends=pts[[p.argmin(),p.argmax()],:2]
        l=p.max()-p.min()
        if not l > 0:
            raise ValueError(f"Zero axial length for {name}")
        if rail.profile is not None:
            nodes,ds,section,inertia=rail.profile(l,width)
            height=section@ds/(l*width)
        else:
            volume=np.linalg.norm(np.cross(pts[tri[:,1]]-pts[tri[:,0]],pts[tri[:,2]]-pts[tri[:,0]]),axis=1).sum()*width/2
            height=volume/(l*width)
            nodes=(np.arange(rail.intervals)+.5)*l/rail.intervals
            ds,section,inertia=np.full(rail.intervals,l/rail.intervals),width*height,width*height**3/12
        bars.append([name,*ends.ravel(),width,height])
        # Distribute the bonded contact across the foot of each bar.
        across,rw=np.polynomial.legendre.leggauss(rail.across)
        a,b=axis
        sample=ends[0]+axis*nodes[:,None]+(across[:,None,None]*width/2)*[-b,a]
        sample=sample.reshape(-1,2)
        ds=rw[:,None]*ds/2
        section,inertia=[np.broadcast_to(t,ds.shape).ravel()
                         for t in (section,inertia)]
        ds=ds.ravel()
        y,dxx,dyy,dxy,wx,wy=functions(sample,degree)
        bend=dxx*axis[0]**2+dyy*axis[1]**2+2*dxy*np.prod(axis)
        density,mod,transverse,poisson,shear=rail.sheet.elastic()
        loss=rail.sheet.viscosity
        mass+=density*gram(y,section*ds)
        # Axial strain on the beam centre line, including bending about
        # the plate midsurface. The mounting side sets the sign.
        depth=section/width
        sx,sy,sxy=strains(sample,wx,wy)
        extension=a*a*sx+b*b*sy+a*b*sxy
        offset=(depth+gauge(sample))*(.5*rail.sign)
        extension[:,-bend.shape[1]:]-=offset[:,None]*bend
        k=gram(bend,mod*inertia*ds)
        if rail.broad:
            # A broad bonded pad also resists transverse bending.
            cross=b*b*dxx+a*a*dyy-2*a*b*dxy
            lateral=b*b*sx+a*a*sy-a*b*sxy
            lateral[:,-bend.shape[1]:]-=offset[:,None]*cross
            ky=transverse/(1-poisson**2*transverse/mod)
            ks=gram(lateral+poisson*extension,ky*section*ds)
            ks[cut:,cut:]+=gram(cross+poisson*bend,ky*inertia*ds)
            elastic_sheet+=ks
            if loss is not None:
                viscous_sheet+=ks*loss[1]/transverse
        ke=gram(extension,mod*section*ds)
        elastic_sheet+=ke
        # Twist is the change of cross-slope along the brace. Use the
        # Saint-Venant rectangular section approximation and the same
        # equivalent depth as for the offset of its centre of mass.
        twist=(dyy-dxx)*a*b+dxy*(a*a-b*b)
        torsion=rectangular_torsion(width,depth,series=rail.torsion_series)
        kt=gram(twist,shear*torsion*ds)
        stiff+=k+kt
        if loss is not None:
            viscous_sheet+=ke*loss[0]/mod
            visc+=k*loss[0]/mod
            visc+=kt*loss[3]/shear
    # Minimise the strain energy for each transverse displacement.
    # Discard near-null directions of the in-plane energy.
    # Neglect in-plane inertia and retain the same browser state size.
    mu,U=eigh(elastic_sheet[:cut,:cut])
    Q=U[:,mu>mu[-1]*1e-12]/np.sqrt(mu[mu>mu[-1]*1e-12])
    lift=np.vstack([-Q@(Q.T@elastic_sheet[:cut,cut:]),np.eye(phi.shape[1])])
    stiff+=lift.T@elastic_sheet@lift
    visc+=lift.T@viscous_sheet@lift
    m,q=eigh(mass)
    active=m>m[-1]*1e-10
    basis=q[:,active]/np.sqrt(m[active])
    w2,modes=eigh(basis.T@stiff@basis)
    if not w2[0]>0:
        raise ValueError("Panel has an unconstrained or unstable mode")
    shape=basis@modes[:,:retained]
    ports=functions(port_xy,degree)
    foot=np.vstack([ports[0],lever_y*ports[5]])@shape
    if height_x is not None:
        # A stay, belt or tensioned web can pull an offset lug toward
        # negative x. Its travel in that direction is h*w_x - u_x,
        # including the statically condensed in-plane displacement.
        membrane_x=functions(port_xy,membrane)[0]@lift[:cut//2]
        foot=np.vstack([foot,(height_x*ports[4]-membrane_x)@shape])
    return Reduction(xyz,faces,weights,phi@shape,shape.T@visc@shape,w2[:shape.shape[1]],foot,bars)
