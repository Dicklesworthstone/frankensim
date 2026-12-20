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
from cello_receiver import C, RHO, RATE, LAB
from cello_alloy import yellow_gold
from guitar_player import OPEN, EXTRA, performance

DATA = LAB.parents[1]/"data"
PLAN = DATA/"instruments/geometry/guitar-esteso-1964-zimmer2024"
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
    for line in (PLAN/"shell-assembly-h12-bridge-plan-drawn.tsv").read_text().splitlines():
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

def plate(parts,front,gold,degree,stations=STATIONS):
    tags=woods()
    tag,h,xyz,faces=parts['top' if front else 'back']
    # Lump quadrature weights on the actual printed outline.
    a,b,c=xyz[faces].transpose(1,0,2)
    area=np.linalg.norm(np.cross(b-a,c-a),axis=1)/2
    weights=np.bincount(faces.ravel(),weights=np.repeat(area/3,3))
    phi,xx,yy,xy,dx,dy=functions(xyz,degree)
    def elastic(key):
        if gold:
            return METAL.density,METAL.young,METAL.young,METAL.poisson,METAL.shear
        return [tags[key][k] for k in ['density','young_modulus_1','young_modulus_2','poisson_ratio_12','shear_modulus_12']]
    rho,E,F,nu,G=elastic(tag)
    den=1-nu**2*F/E
    mass=gram(phi,weights*h*rho)
    def bending(ex,ey,coupling,shear):
        cross=gram(xx,weights,yy)
        return (ex*gram(xx,weights)+ey*gram(yy,weights)+coupling*(cross+cross.T)+4*shear*gram(xy,weights))*h**3/12
    stiff=bending(E/den,F/den,nu*F/den,G)
    visc=stiff*0 if gold else bending(*(tags[tag]['plane_stress_viscosity_'+k] for k in ['11','22','12','66']))
    # A rib acts as an axial restraint and a bending spring at the lining.
    edges=np.sort(np.concatenate([faces[:,[i,(i+1)%3]] for i in range(3)]),axis=1)
    e,n=np.unique(edges,axis=0,return_counts=True)
    outside=e[(n==1)&(np.linalg.norm(xyz[e[:,0],:2]-MOUTH[:2],axis=1)>.055)]
    u,v=outside.T
    tangent=xyz[v,:2]-xyz[u,:2]
    ds=np.linalg.norm(tangent,axis=1)
    normal=tangent[:,::-1]*[1,-1]/ds[:,None]
    rib,rh,*_=parts['rib-bass']
    rr,_,er,*_=elastic(rib)
    rot=normal[:,0,None]*(dx[u]+dx[v])/2+normal[:,1,None]*(dy[u]+dy[v])/2
    boundary=(phi[u]+phi[v])/2
    stiff+=gram(boundary,er*rh*ds/.05)+gram(rot,er*rh**3*ds/(12*.05))
    mass+=gram(boundary,rr*rh*ds*.05/3)
    bars=[]
    for name,(wood,width,pts,tri) in parts.items():
        if not (name.startswith('brace-') or name=='bridge' if front else name.startswith('bar-')):
            continue
        # Separate the beam axis and through-height coordinate even on
        # the curved back. Linear interpolation of the measured sections.
        _,_,vt=np.linalg.svd(pts[:,:2]-pts[:,:2].mean(0),full_matrices=False)
        axis=vt[0]
        p=pts[:,:2]@axis
        ends=pts[[p.argmin(),p.argmax()],:2]
        l=p.max()-p.min()
        volume=np.linalg.norm(np.cross(pts[tri[:,1]]-pts[tri[:,0]],pts[tri[:,2]]-pts[tri[:,0]]),axis=1).sum()*width/2
        height=volume/(l*width)
        bars.append([name,*ends.ravel(),width,height])
        n=64
        sample=ends[0]+axis*(np.arange(n)+.5)[:,None]*l/n
        y,dxx,dyy,dxy,*_=functions(sample,degree)
        bend=dxx*axis[0]**2+dyy*axis[1]**2+2*dxy*np.prod(axis)
        density,mod,*_=elastic(wood)
        mass+=density*volume/n*(y.T@y)
        # Composite section: local neutral axis of the beam and a strip
        # of plate extending by one beam height on each side.
        base=E*h*(width+2*height)
        beam=mod*width*height
        rigidity=beam*height**2/12+(base*beam/(base+beam))*((height+h)/2)**2
        k=rigidity*l/n*(bend.T@bend)
        stiff+=k
        if not gold:
            visc+=k*tags[wood]['plane_stress_viscosity_11']/mod
    m,q=eigh(mass)
    active=m>m[-1]*1e-10
    basis=q[:,active]/np.sqrt(m[active])
    w2,modes=eigh(basis.T@stiff@basis)
    assert w2[0]>0
    shape=basis@modes[:,:155]
    ports=functions(np.c_[np.full(len(stations),SADDLE),stations],degree)
    foot=np.vstack([ports[0],-.011*ports[5]])@shape
    return (xyz,faces,weights,phi@shape,shape.T@visc@shape,w2[:shape.shape[1]],foot,bars)

def assemble(parts,gold,degree,extended=False):
    stations=WIDE if extended else STATIONS
    top,back=(plate(parts,face,gold,degree,stations) for face in [True,False])
    # The exterior normal is positive on each plate and at the aperture.
    # One air spring couples all three. Include both flanged end corrections.
    mass=RHO*AREA*(parts['top'][1]+16*R/(3*np.pi))
    xyz=np.vstack([top[0],back[0],MOUTH])
    xyz[:,0]-=SADDLE
    flux=block_diag(top[2][:,None]*top[3],back[2][:,None]*back[3],[[AREA/mass**.5]])
    v=flux.sum(0)
    dry=np.diag(np.r_[top[5],back[5],0])
    spring=RHO*C*C/VOLUME
    eig,turn=eigh(dry+spring*np.outer(v,v))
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
    w=eig[keep]**.5
    loss=block_diag(top[4],back[4],[[0]])
    damping=np.sum(turn*(loss@turn),axis=0)
    if gold:
        damping+=METAL.loss*np.diag(turn.T@dry@turn)/w
    else:
        # Each shell card encodes eta_ij * Q_ij / omega_ref. Recover
        # the measured, nearly frequency-independent structural loss.
        reference={c['constant_loss_reference_omega'] for c in woods().values()}
        assert len(reference)==1
        damping*=reference.pop()/w
    flow=flux@turn
    # Project outgoing spherical waves onto each mode at its own pole.
    # The radiation resistance comes from the same flux integrated over
    # directions. No measured audio enters either operator.
    def project(ray):
        dist=np.linalg.norm(xyz-ray,axis=1)
        return np.sum(flow*np.exp(-1j*(dist[:,None]-np.linalg.norm(ray))*w/C)/dist[:,None],axis=0)
    rays=[]
    for j in range(40):
        z=2*(j+.5)/40-1
        t=np.pi*(3-5**.5)*j
        rays.append([np.sqrt(1-z*z)*np.cos(t),np.sqrt(1-z*z)*np.sin(t),z])
    damping+=RHO*w*w/(4*np.pi*C)*np.mean([abs(12*project(np.array(r)*12))**2 for r in rays],axis=0)
    # Viscous boundary layer of the circular throat.
    damping+=turn[-1]**2*np.sqrt(2*1.81e-5*w/RHO)/R
    channels=[]
    for angle in [-45,0,45]:
        rad=np.deg2rad(angle)
        q=project(np.array([0,np.sin(rad),np.cos(rad)]))*RHO/(4*np.pi)
        channels.extend([q.real,q.imag])
    coeff=np.stack([w,damping,*(top[6]@turn[:len(top[5])]),*channels,spring*(v@turn)/w,turn[-1]/np.sqrt(mass)])
    print('gold' if gold else 'wood', 'first poles Hz',np.round(w[:10]/(2*np.pi),1),'upper Hz',round(w[-1]/(2*np.pi)))
    return dict(wires=wires(gold,extended),modes=coeff.T.tolist(),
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
