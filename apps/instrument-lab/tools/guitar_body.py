"""Project an Esteso shell onto real mass-normalised mechanical ports.
Development-only assembly. Inputs are measured plan, cards and player intentions.
The browser and offline renderer both advance the Rust bank, including the air.
"""
from pathlib import Path
import json
import itertools
import sys
import numpy as np
from numpy.polynomial.legendre import legvander, legder
from scipy.linalg import eigh, block_diag
from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator
from scipy.spatial import cKDTree
from cello_receiver import C, RHO, RATE, LAB
from cello_alloy import yellow_gold
from cello_shell import (geometry, patches, standing_waves, wall_forms, wall_loss,
                         bore_loss, radiation_loss, CAVITY_LIMIT)
from radiating_surface import Exterior, half_space_inertance
from guitar_player import OPEN, EXTRA, performance

DATA = LAB.parents[1]/"data"
PLAN = DATA/"instruments/geometry/guitar-esteso-1964-zimmer2024"
MESH = PLAN/"shell-assembly-h12-bridge-plan-drawn.tsv"
CARDS = DATA/"instruments/descriptions/guitar"
MOUTH = np.array([.149695,-.000284,0])
R = .043509214
AREA = np.pi*R**2
VOLUME = .013035685
SADDLE = .33734-.014+.0035+.0012
STATIONS = np.linspace(-.02925,.02925,6)
WIDE = .0117*(np.r_[0:6,-1:-5:-1]-.5)
METAL = yellow_gold()

def scalars(path):
    return {r[1]:float(r[4]) for r in (l.split('\t') for l in path.read_text().splitlines()) if r[0]=='scalar'}

def woods():
    return {name:scalars(next((DATA/"matdb/seed-v1").glob('guitar-'+name+'-*shell/properties.tsv')))
            for name in ['spruce','rosewood','cedar']}

def instrument():
    parts = {}
    for line in MESH.read_text().splitlines():
        row=line.split()
        if row[0]=='component':
            name=row[1]
            points,faces=[],[]
            parts[name]=(row[2],float(row[3]),points,faces)
        if row[0]=='node':
            points.append(list(map(float,row[1:4])))
        if row[0]=='tri':
            faces.append(list(map(int,row[1:4])))
    return {k:(m,h,np.array(x),np.array(t)) for k,(m,h,x,t) in parts.items()}

# La Bella 10MT, published gauges (mm) and loads (kgf) for the
# four re-entrant basses. Borrow wound-core bending and loss from the
# nearest documented construction. Scale EI as d^4 at fixed core ratio.
BASSES = [(1.32,6.12,'e2'),(.89,7.82,'a2'),(1.02,7.90,'a2'),(1.07,7.52,'e2')]

def wires(gold,extended=False):
    result=[]
    wound=scalars(CARDS/"wound-basses.tsv")
    tags=["e2","a2","d3","g3","b3","e4"]
    if extended:
        tags.extend(b[2] for b in BASSES)
    length=.65
    for i,tag in enumerate(tags):
        note=(OPEN+EXTRA)[i]-12*gold
        if i<3 or i>=6:
            mu,ei,eta,loss,drag=[wound[k+'-'+tag] for k in
                                ['linear-density','bending-stiffness','eta-b','eta-f','eta-a']]
            diameter=wound['diameter-ej46-'+tag]
            if i>=6:
                mm,kg,_=BASSES[i-6]
                ei*=(mm*.001/diameter)**4
                diameter=mm*.001
                mu=(kg*9.80665+ei*(np.pi/length)**2)/(2*length*440*2**((note-69)/12))**2
        else:
            card=scalars(CARDS/f'nylon-{tag}.tsv')
            row=next(l.split() for l in (CARDS/f'esteso-{tag}.material-strings').read_text().splitlines() if l.startswith('string '))
            diameter=2*float(row[3])
            mu=card['density']*np.pi*diameter**2/4
            ei=card['young_modulus']*np.pi*diameter**4/64
            eta=.25e9/card['young_modulus']
            drag=loss=0.
        if gold:
            _,tension,mu,ei,*_=METAL.wire(length,diameter,note,0)
            eta,loss,drag=METAL.loss,0,0
        else:
            tension=mu*(2*length*440*2**((note-69)/12))**2-ei*(np.pi/length)**2
        # Setup, not a measurement of this surviving instrument. Specify
        # the underside of each string at frets 1 and 12, in metres.
        low=1-i/5 if i<6 else 1.
        first=.0006+.0002*low
        octave=.0031+.0009*low
        nut=octave-(octave-first)/((2**(-1/12)-.5)*2)
        result.append([length,tension,mu,ei,eta,loss,drag,diameter,nut,2*octave-nut])
    return result

def functions(xy,degree):
    # Orthogonal polynomials over the bounding rectangle. Trim the unused
    # exterior by integrating over plan triangles only, including the hole.
    a,b=np.triu_indices(degree+1)
    b=degree-b
    def basis(x,scale,index):
        poly=legvander(x,degree)
        return [(poly[:,:degree+1-i]@legder(np.eye(degree+1),m=i,scl=1/scale))[:,index] for i in range(3)]
    X=basis((xy[:,0]-.245)/.246,.246,a)
    Y=basis(xy[:,1]/.185,.185,b)
    return [X[i]*Y[j] for i,j in [(0,0),(2,0),(0,2),(1,1),(1,0),(0,1)]]

def gram(x,w,y=None):
    return x.T@(w[:,None]*(x if y is None else y))

def bridge_sections(length, width, stations):
    """Integrate the tie block, wings and chamfers separately.

    Areas and centroidal moments from the bridge_model note in the
    Zimmer plan mesh, with the saddle slot empty. The ten-string tie
    block extends over the extra string spacing as in guitar-luthier.
    Keep the same outer length, leaving shorter wings on either end.
    """
    block = np.ptp(stations) + .0223
    tip = .006
    wing = (length-block)/2 - tip
    if wing <= 0:
        raise ValueError("Saddle exceeds bridge wings")
    # Only the volume is known at the chamfer. Use a rectangle of
    # equal area there and equivalent wall heights for centroid offsets.
    end = 308.7e-9 / tip
    edge = (tip, end, end**3 / (12*width**2))
    side = (wing, 85.8e-6, 120e-12)
    centre = (block, 185.9e-6, 1032e-12)
    rows = []
    start = 0.
    for span, area, inertia in (edge, side, centre, side, edge):
        u,w = np.polynomial.legendre.leggauss(max(4, int(np.ceil(span/.003))))
        rows.extend((start+(1+a)*span/2,b*span/2,area,inertia) for a,b in zip(u,w))
        start += span
    return np.array(rows).T

def plate(parts,front,gold,degree,stations=STATIONS,membrane=14):
    tags=woods()
    face='top' if front else 'back'
    tag,h,xyz,faces=parts[face]
    # Thickness is printed at 54 points on the top and 55 on the back.
    # Interpolate within their hull. At the rim use the closest sample.
    samples=np.loadtxt(PLAN/(face+'-thickness.tsv'),skiprows=2,usecols=(1,2,3))*.001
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
    # The drawn 4 mm camber at the last 366 mm back bar is missing
    # from the cylindrical mesh. Use its shallow parabola across the
    # back, retaining the integrated cavity volume of the shell table.
    arch=0. if front else .004/.183**2
    if not front:
        xyz=xyz.copy()
        y2=xyz[:,1]**2
        xyz[:,2]+=arch*(y2-np.average(y2,weights=weights))
    phi,xx,yy,xy,dx,dy=functions(xyz,degree)
    def elastic(key):
        if gold:
            return METAL.density,METAL.young,METAL.young,METAL.poisson,METAL.shear
        return [tags[key][k] for k in ['density','young_modulus_1','young_modulus_2','poisson_ratio_12','shear_modulus_12']]
    rho,E,F,nu,G=elastic(tag)
    den=1-nu**2*F/E
    mass=gram(phi,weights*thickness*rho)
    def bending(ex,ey,coupling,shear):
        moment=weights*thickness**3/12
        cross=gram(xx,moment,yy)
        return ex*gram(xx,moment)+ey*gram(yy,moment)+coupling*(cross+cross.T)+4*shear*gram(xy,moment)
    stiff=bending(E/den,F/den,nu*F/den,G)
    visc=stiff*0 if gold else bending(*(tags[tag]['plane_stress_viscosity_'+k] for k in ['11','22','12','66']))
    # The plate and every eccentric stiffener share ONE membrane.
    # Small-slope strains of the Zimmer shell, positive normal outwards.
    # The top has no documented arch. The back follows the rib profile.
    def strains(points,wx,wy):
        ux,uy=functions(points,membrane)[4:]
        zero=np.zeros_like(ux)
        sx=0. if front else .0555805-.185633*points[:,0,None]
        sy=-2*arch*points[:,1,None]
        return (np.hstack([ux,zero,sx*wx]),
                np.hstack([zero,uy,sy*wy]),
                np.hstack([uy,ux,sx*wy+sy*wx]))
    ex,ey,exy=strains(xyz,dx,dy)
    def stretch(q11,q22,q12,q66):
        volume=weights*thickness
        cross=gram(ex,volume,ey)
        return (q11*gram(ex,volume)+q22*gram(ey,volume)
                +q12*(cross+cross.T)+q66*gram(exy,volume))
    elastic_sheet=stretch(E/den,F/den,nu*F/den,G)
    cut=elastic_sheet.shape[0]-phi.shape[1]
    viscous_sheet=np.zeros_like(elastic_sheet) if gold else stretch(
        *(tags[tag]['plane_stress_viscosity_'+k] for k in ['11','22','12','66']))
    # Each half-rib runs to a fixed middle hoop. The glued lining
    # shortens the free span. Dimensions from the Zimmer lining detail.
    edges=np.sort(np.concatenate([faces[:,[i,(i+1)%3]] for i in range(3)]),axis=1)
    e,n=np.unique(edges,axis=0,return_counts=True)
    outside=e[(n==1)&(np.linalg.norm(xyz[e[:,0],:2]-MOUTH[:2],axis=1)>.055)]
    u,v=outside.T
    tangent=xyz[v,:2]-xyz[u,:2]
    ds=np.linalg.norm(tangent,axis=1)
    normal=tangent[:,::-1]*[1,-1]/ds[:,None]
    rib,rh,*_=parts['rib-bass']
    rr,along,er,*_=elastic(rib)
    rot=normal[:,0,None]*(dx[u]+dx[v])/2+normal[:,1,None]*(dy[u]+dy[v])/2
    boundary=(phi[u]+phi[v])/2
    width,depth=(.009,.013) if front else (.003,.012)
    x=.5*(xyz[u,0]+xyz[v,0])
    free=.5*(.094025+.0555805*x-.0928165*x*x)-h-depth
    assert np.all(free>0)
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
    lining=elastic('spruce')[0]  # spruce proxy for the back lining too
    mass+=gram(boundary,(rr*rh*(free/3+depth)+lining*width*depth)*ds)
    if not gold:
        visc+=axial*tags[rib]['plane_stress_viscosity_22']/er
        viscous_sheet+=radial*tags[rib]['plane_stress_viscosity_22']/er
        viscous_sheet+=hoop*tags[rib]['plane_stress_viscosity_11']/along
    bars=[]
    for name,(wood,width,pts,tri) in parts.items():
        if not (name.startswith('brace-') or name=='bridge' if front else name.startswith('bar-')):
            continue
        # Separate the beam axis and through-height coordinate even on
        # the curved back.
        _,_,vt=np.linalg.svd(pts[:,:2]-pts[:,:2].mean(0),full_matrices=False)
        axis=vt[0]
        p=pts[:,:2]@axis
        ends=pts[[p.argmin(),p.argmax()],:2]
        l=p.max()-p.min()
        volume=np.linalg.norm(np.cross(pts[tri[:,1]]-pts[tri[:,0]],pts[tri[:,2]]-pts[tri[:,0]]),axis=1).sum()*width/2
        height=volume/(l*width)
        if name=='bridge':
            width=.028  # real footprint, not the equivalent 22 mm wall
            nodes,ds,section,inertia=bridge_sections(l,width,stations)
            height=section@ds/(l*width)
        else:
            nodes=(np.arange(64)+.5)*l/64
            ds,section,inertia=np.full(64,l/64),width*height,width*height**3/12
        bars.append([name,*ends.ravel(),width,height])
        # Distribute the bonded contact across the foot of each bar.
        across,rw=np.polynomial.legendre.leggauss(6 if name=='bridge' else 3)
        a,b=axis
        sample=ends[0]+axis*nodes[:,None]+(across[:,None,None]*width/2)*[-b,a]
        sample=sample.reshape(-1,2)
        ds=rw[:,None]*ds/2
        section,inertia=[np.broadcast_to(t,ds.shape).ravel()
                         for t in (section,inertia)]
        ds=ds.ravel()
        y,dxx,dyy,dxy,wx,wy=functions(sample,degree)
        bend=dxx*axis[0]**2+dyy*axis[1]**2+2*dxy*np.prod(axis)
        density,mod,transverse,poisson,shear=elastic(wood)
        mass+=density*gram(y,section*ds)
        # Axial strain on the beam centre line, including bending about
        # the plate midsurface. Only the bridge is outside the box.
        depth=section/width
        sx,sy,sxy=strains(sample,wx,wy)
        extension=a*a*sx+b*b*sy+a*b*sxy
        offset=(depth+gauge(sample))*(.5 if name=='bridge' else -.5)
        extension[:,-bend.shape[1]:]-=offset[:,None]*bend
        k=gram(bend,mod*inertia*ds)
        if name=='bridge':
            # The broad tie block also resists bending across the grain.
            cross=b*b*dxx+a*a*dyy-2*a*b*dxy
            lateral=b*b*sx+a*a*sy-a*b*sxy
            lateral[:,-bend.shape[1]:]-=offset[:,None]*cross
            ky=transverse/(1-poisson**2*transverse/mod)
            ks=gram(lateral+poisson*extension,ky*section*ds)
            ks[cut:,cut:]+=gram(cross+poisson*bend,ky*inertia*ds)
            elastic_sheet+=ks
            if not gold:
                viscous_sheet+=ks*tags[wood]['plane_stress_viscosity_22']/transverse
        ke=gram(extension,mod*section*ds)
        elastic_sheet+=ke
        # Twist is the change of cross-slope along the brace. Use the
        # Saint-Venant rectangular section approximation and the same
        # equivalent depth as for the offset of its centre of mass.
        twist=(dyy-dxx)*a*b+dxy*(a*a-b*b)
        short=np.minimum(width,depth)
        long=np.maximum(width,depth)
        ratio=short/long
        torsion=long*short**3/3*(1-.63*ratio*(1-ratio**4/12))
        kt=gram(twist,shear*torsion*ds)
        stiff+=k+kt
        if not gold:
            viscous_sheet+=ke*tags[wood]['plane_stress_viscosity_11']/mod
            visc+=k*tags[wood]['plane_stress_viscosity_11']/mod
            visc+=kt*tags[wood]['plane_stress_viscosity_66']/shear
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
    assert w2[0]>0
    shape=basis@modes[:,:155]
    ports=functions(np.c_[np.full(len(stations),SADDLE),stations],degree)
    foot=np.vstack([ports[0],-.011*ports[5]])@shape
    return (xyz,faces,weights,phi@shape,shape.T@visc@shape,w2[:shape.shape[1]],foot,bars)

def enclosure(parts,back):
    """Use the cello's air operators on the guitar outline and single mouth."""
    walls,points,normals=[],[],[]
    for name,nodes,faces,outside in geometry(MESH.read_bytes()):
        if not outside:
            continue
        if name=='back':
            nodes[:,:3]=back[0]
        if name.startswith('rib-'):
            # Carry the back arch to the rib, with the top held fixed.
            x,y,z=nodes[:,:3].T
            floor=-.094025-.0555805*x+.0928165*x*x
            arch=.004/.183**2*(y*y-np.average(back[0][:,1]**2,weights=back[2]))
            top_h,bottom_h=parts['top'][1],parts['back'][1]
            fraction=(-top_h/2-z)/(-floor-top_h-bottom_h)
            z[:]=fraction*(floor+arch+(top_h+bottom_h)/2)
        walls.append(faces+sum(map(len,points)))
        points.append(nodes[:,:3])
        normals.append(patches(nodes,faces))
    # Close the mouth with a piston having uniform normal velocity.
    r,w=np.polynomial.legendre.leggauss(6)
    theta=np.pi*np.arange(24)/12
    xy=MOUTH[:2]+np.sqrt((r+1)/2)[:,None,None]*R*np.stack([np.cos(theta),np.sin(theta)],axis=1)
    shares=np.repeat(.5*w/len(theta),len(theta))
    hole=np.column_stack((xy.reshape(-1,2),np.zeros(len(shares))))
    xyz=np.vstack([*points,hole])
    areas=np.vstack([*normals,AREA*shares[:,None]*[0,0,1]])
    # Five slices between the plates, integrated on the closed footprint.
    x,y,z=back[0].T
    t,w=np.polynomial.legendre.leggauss(5)
    q=np.column_stack((x.repeat(5),y.repeat(5),np.outer(z,(t+1)/2).ravel()))
    volume=np.outer(-z*back[2],w/2).ravel()
    # The shared basis expects the shortest coordinate in the middle.
    omega,psi=standing_waves(q[:,[1,2,0]],volume,xyz[:,[1,2,0]],matched=True)
    forms=wall_forms(xyz,np.vstack(walls),np.vstack([np.ones(len(xyz)),psi]))
    inside=half_space_inertance(hole[:,:2],shares,RHO,CAVITY_LIMIT)
    # Interior poles for the exterior potential, away from the skin.
    grid=np.mgrid[0:.49:.035,-.18:.18:.035].reshape(2,-1).T
    grid=grid[cKDTree(back[0][:,:2]).query(grid)[0]<.012]
    poles=np.vstack([np.column_stack([grid,np.full(len(grid),h)]) for h in (-.032,-.064)])
    poles=poles[cKDTree(xyz).query(poles)[0]>.028]
    return xyz,Exterior(xyz,areas,poles,C),omega,psi,forms,shares,inside
def assemble(parts,gold,degree,extended=False):
    stations=WIDE if extended else STATIONS
    top,back=(plate(parts,face,gold,degree,stations) for face in [True,False])
    xyz,surface,acoustic,trace,forms,shares,inside=enclosure(parts,back)
    xyz[:,0]-=SADDLE
    mass=RHO*AREA*(parts['top'][1]+16*R/(3*np.pi))-AREA**2*inside
    assert mass>0
    flux=block_diag(top[2][:,None]*top[3],back[2][:,None]*back[3])
    skin=len(flux)
    flux=np.pad(flux,((0,len(xyz)-skin),(0,1)))
    flux[-len(shares):,-1]=AREA*shares/np.sqrt(mass)
    # At each nonuniform pressure mode the swept volume of the walls
    # and aperture works against a mass-normalised air displacement.
    v=flux.sum(0)
    dry=np.diag(np.r_[top[5],back[5],0,np.zeros_like(acoustic)])
    spring=RHO*C*C/VOLUME
    strain=np.hstack([(trace@flux)*np.sqrt(spring),np.diag(acoustic)])
    stiffness=dry+strain.T@strain
    stiffness[:len(v),:len(v)]+=spring*np.outer(v,v)
    eig,turn=eigh(stiffness)
    # Modes beyond the shell cards' stated 2 kHz are an extrapolation.
    # Retain low cavity and paired plate modes explicitly. At higher
    # frequencies preserve the largest residues in the saddle mobility,
    # including torsion, rather than spending the budget on dark back modes.
    mobility=top[6]@turn[:len(top[5])]
    candidates=np.flatnonzero((np.arange(len(eig))>=24)&(eig<(2*np.pi*5500)**2))
    order=np.argsort(np.sum(mobility[:,candidates]**2,axis=0))
    keep=np.r_[np.arange(24),np.sort(candidates[order[-72:]])]
    assert len(keep)==96
    turn=turn[:,keep]
    flow=flux@turn[:len(v)]
    # The hole mass already includes its exterior end correction. Only
    # the plate inertia and mutual terms remain to be accounted for.
    plug=flow.copy()
    plug[:skin]=0
    w=np.sqrt(eig[keep])
    inertia=np.eye(len(w))+surface.mass_form(w,flow,RHO)-surface.mass_form(w,plug,RHO)
    values,rotation=eigh(np.diag(w*w),inertia)
    turn=turn@rotation
    wall=turn[:len(v)]
    w=np.sqrt(values)
    loss=block_diag(top[4],back[4],[[0]])
    damping=np.sum(wall*(loss@wall),axis=0)
    if gold:
        damping+=METAL.loss*np.diag(turn.T@dry@turn)/w
    else:
        # Each shell card encodes eta_ij * Q_ij / omega_ref. Recover
        # the measured, nearly frequency-independent structural loss.
        reference={c['constant_loss_reference_omega'] for c in woods().values()}
        assert len(reference)==1
        damping*=reference.pop()/w
    pressure=np.vstack([np.sqrt(spring)*(v@wall),strain@turn])
    rates=wall_loss(w,pressure,*forms,VOLUME)
    rates+=bore_loss(w,wall[-1]*AREA/np.sqrt(mass),parts['top'][1],[(2*np.pi*R,AREA,1)])
    assert np.all((rates>=0)&(rates<.05*w))
    damping+=rates
    w-=rates/2
    flow=flux@wall
    damping+=radiation_loss(w,xyz,flow,surface=surface)
    # The same two outgoing layers at the three pressure probes, with
    # the common one-metre propagation delay removed.
    boundary=surface.trace.T@flow/(surface.values[:,None]+1j*w/C)
    def project(ray):
        delta=ray-xyz
        dist=np.linalg.norm(delta,axis=1)
        cosine=np.sum(delta*surface.normals,axis=1)/dist
        phase=np.exp(-1j*(dist[:,None]-np.linalg.norm(ray))*w/C)/dist[:,None]
        layer=cosine[:,None]*(1/dist[:,None]+1j*w/C)*phase
        return np.sum(phase*flow,axis=0)+np.sum((surface.trace.T@layer)*boundary,axis=0)
    channels=[]
    for angle in [-45,0,45]:
        rad=np.deg2rad(angle)
        q=project(np.array([0,np.sin(rad),np.cos(rad)]))*RHO/(4*np.pi)
        channels.extend([q.real,q.imag])
    coeff=np.stack([w,damping,*(top[6]@turn[:len(top[5])]),*channels,spring*(v@wall)/w,wall[-1]/np.sqrt(mass)])
    print('gold' if gold else 'wood', 'first poles Hz',np.round(w[:10]/(2*np.pi),1),'upper Hz',round(w[-1]/(2*np.pi)))
    # Compression is positive. The first sixteen coupled coordinates
    # are already available to the viewer at the exact audio sample.
    air=-np.sqrt(spring)*(pressure[0,:16]+trace[:,:len(top[0])].T@pressure[1:,:16])
    return dict(wires=wires(gold,extended),modes=coeff.T.tolist(),
                air=np.rint(air.T).astype(int).tolist(),
                shapes=np.round((top[3]@turn[:len(top[5]),:16]).T,5).tolist(),
                bars=top[7]+back[7])

def images(size, source, absorption):
    """Specular paths of orders one and two. Center receiver, 1 m in front.
    Broad-band energy absorption per pair of faces. Coefficients include
    conversion from the second derivative of compression to volume source.
    """
    target=np.array(source)+[0,1,0]
    paths=[]
    for key in itertools.product(range(-2,3),repeat=3):
        if not 0<sum(map(abs,key))<=2:
            continue
        reflection=1.
        image=[]
        for k,l,x,(a,b) in zip(key,size,source,absorption):
            image.append(l*(k+k%2)+(-1)**k*x)
            for i in range(abs(k)):
                reflection*=np.sqrt(1-(b if (k>0) != (i>0) else a))
        d=np.linalg.norm(target-image)
        paths.append([(d-1)*RATE/C,reflection*VOLUME/(4*np.pi*C*C*d)])
    assert len(paths)==24
    return paths

def build(degree=25):
    parts=instrument()
    _,_,x,t=parts['top']
    # The first perimeter is the outer boundary, in order in this source.
    return dict(player=performance(),wood=assemble(parts,False,degree),gold=assemble(parts,True,degree),
                ten=dict(player=performance(True),stations=WIDE.tolist(),
                         wood=assemble(parts,False,degree,True),gold=assemble(parts,True,degree,True)),
                vertices=x[:,:2].tolist(),faces=t.tolist(),outline=x[:133,:2].tolist(),
                saddle=SADDLE,stations=STATIONS.tolist(),mouth=[*MOUTH[:2],R],rate=RATE,
                rooms=[images([4.8,5.6,3.1],[2.1,1.9,1.12],[(.55,.52),(.48,.7),(.12,.65)]),
                       images([7.5,9.2,4.8],[3.55,3.1,1.12],[(.23,.23),(.25,.42),(.12,.24)])])

if __name__=='__main__':
    assembly=build()
    with Path(sys.argv[1]).open('x') as out:
        json.dump(assembly,out,allow_nan=False,separators=(',',':'))
